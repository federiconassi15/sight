"""Live OpenCV controls. Inference jobs never write into the display image."""

from collections import deque
from hashlib import sha256
from time import monotonic

import cv2 as cv
import numpy as np

import acceleration as gpu
import autocal
import depth
import digits
import gaze
import geometry
import holding
import people
import pointing as pt
import posture
import sharp
from aim import Aim
from display import LABELS, UNKNOWN, View, boxes, inside, side_width
from motion import Motion
from overlay import CYAN, GOLD, INK, MINT, tag
from palms import attach, palm_span
from runtime import Job, pull
from scene import Scene, segment
from tracking import overlap
from vision import distance, gesture


def segment_target(frame, item, box):
    return item, box, segment(frame, box)


ARM = "arm"  # Stands for the hand when a whole arm points.
STAYS = 0.25  # Seconds before a stretched arm counts as pointing.
ARM_ONLY = 1.5  # How much surer an object must be without a finger to see.
LOOKED = 3.0  # Seconds a look at something counts.
CLOSE = 0.06  # Smaller things, in picture heights, are not worth a close look.


class Console:
    def __init__(self, args):
        self.args = args
        self.stats = False
        self.flags = [True] * 4 + [False, False]
        self.view = View()
        self.pointer = None
        self.away = None
        self.pointed = {}
        self.out = None
        self.limit = 0
        self.help = False
        self.pin = None
        self.aiming = False
        self.caption = ""
        self.note = ""
        self.changed = 0
        self.details = None
        camera = str(getattr(args, "camera", "auto"))
        key = sha256(camera.encode()).hexdigest()[:16]
        self.camera_key = key
        self.lens = getattr(args, "lens", None) or geometry.Lens(
            pt.HOME / f"lens-{key}.npz"
        )
        self.screen, self.eye = geometry.settings(pt.HOME)
        self.profiles = [Aim(pt.HOME / f"point-v6-{key}-{i}.npz") for i in (0, 1)]
        self.monitors = Job()
        self.screens = None
        self.layout = None
        self.next_layout = 0
        self.habit = autocal.Habit(pt.HOME / f"habit-{key}.npz")
        self.set_prior()
        self.side = 1
        self.aim = self.profiles[self.side]
        self.direct = False
        self.frozen_side = None
        self.arm_poses = []
        self.pinch_started = None
        self.pinch_used = False
        self.last_target = None
        self.last_target_time = -1
        self.target_uid = None
        self.hand_ids = []
        self.point_uid = None
        self.switch_side = None
        self.switch_since = 0
        self.last_aim_time = -1
        self.accelerated = gpu.use_gpu(args) if hasattr(args, "cpu") else False
        self.editor = None
        self.open_pose = None
        self.input_text = ""
        self.second_help = False
        self.aim_only = True
        self.hand_stamp = None
        self.scene = Scene()
        self.gallery = people.Gallery()
        self.open_samples = deque(maxlen=15)
        self.identity = Job()
        self.mask = Job()
        self.range = Job()
        self.watch = Job()
        self.gaze = gaze.Gaze()
        self.inspect = Job()
        self.holding = holding.Holding()
        self.held = None
        self.depth = depth.Depth()
        self.room = depth.Room()
        self.on_screen = False
        self.map = None
        self.map_time = 0
        self.pending = False
        self.reference = None
        self.borrowed = False  # Direction taken from the arm.
        self.holders = []
        self.reacher = depth.Sight3D()
        self.style = posture.Style(pt.HOME / "style.json")
        self.ranges = None, {}
        self.update = Job()
        self.faces = people.Faces(self.accelerated)
        self.motion = Motion()
        self.face_since = 0
        self.portraits = float("-inf"), []
        self.message = ""
        self.focus = self.frame = None

        self.enroll = None
        self.confirm = self.delete = 0
        self.last_wrist = None
        self.last_ray = 0
        self.hot = False

    def set_prior(self):
        for aim in self.profiles:
            if self.screen is not None or self.layout is None:
                prior = geometry.screen_prior(self.screen)
            else:
                prior = self.layout
            aim.prior = self.habit.apply(prior)

    def locate(self, window, size, now):
        """Follow the monitor size and window position. Called by the display loop."""
        if now < self.next_layout or self.aim.samples is not None:
            return
        self.next_layout = now + 1.5
        if self.monitors.result:
            _, self.screens = self.monitors.result
            self.monitors.result = None
        self.monitors.start(30, autocal.monitors)
        layout = autocal.window_prior(
            window, size, side_width(size[1]), self.screens or []
        )
        if layout is not None and (
            self.layout is None or np.abs(layout - self.layout).max() > 0.004
        ):
            self.layout = layout
            self.set_prior()

    def type_key(self, key):
        if key == 27:
            self.editor = None
        elif key in (8, 127):
            self.input_text = self.input_text[:-1]
        elif key in (10, 13) and self.input_text.strip():
            value = self.input_text.strip()
            try:
                import json

                values = value.replace(",", " ").split()
                screen = np.array([float(v) for v in values[:5]])
                eye = values[5].lower()
                if (
                    not np.isfinite(screen).all()
                    or min(screen[0], screen[1], screen[4]) <= 1
                    or eye not in ("left", "right")
                ):
                    return
                settings = dict(
                    zip(
                        [
                            "width_mm",
                            "height_mm",
                            "camera_right_mm",
                            "camera_down_mm",
                            "finger_distance_mm",
                        ],
                        screen.tolist(),
                    )
                )
                settings["eye"] = eye
                (pt.HOME / "monitor.json").write_text(json.dumps(settings, indent=2))
                self.screen, self.eye = screen, eye
                self.set_prior()
                self.message = "Geometry saved   Run P again"
            except (ValueError, IndexError, OSError):
                return
            self.editor = None
        elif 32 <= key < 127 and len(self.input_text) < 55:
            self.input_text += chr(key)

    def click(self, event, x, y, *_):
        if self.editor is not None or self.lens.active:
            return
        if (
            event not in (cv.EVENT_LBUTTONDOWN, cv.EVENT_RBUTTONDOWN)
            or self.frame is None
        ):
            return
        _h, w = self.frame.shape[:2]
        if self.aim.samples is not None:
            return
        if x >= w:
            key = self.view.hit(x, y)
            if key == "update":
                if monotonic() < self.confirm:
                    self.update.start(1, pull)
                    self.confirm = 0
                else:
                    self.confirm = monotonic() + 4
            elif key is not None:
                self.key(key)
            return
        if event == cv.EVENT_LBUTTONDOWN and _ and _[0] & cv.EVENT_FLAG_SHIFTKEY:
            if (
                self.aim_only
                and not self.direct
                and monotonic() - self.last_aim_time < 0.45
            ):
                self.message = self.aim.correct(np.array([x, y]))
            else:
                self.message = "Point in calibrated screen mode first"
            return
        if self.help:
            self.help = False
            return
        if event == cv.EVENT_RBUTTONDOWN:
            self.pin = pt.target(
                [o for o in self.scene.visible if pt.eligible(o, (w, _h))], (x, y)
            )
            self.message = "Target locked   C releases" if self.pin else "No target"

    def key(self, key):
        if self.lens.active:
            if key == ord("l"):
                self.lens.active = False
                self.message = "Lens setup cancelled"
            if key == 32 and self.frame is not None:
                try:
                    self.message = self.lens.capture(self.frame)
                except (OSError, cv.error) as exc:
                    self.message = str(exc)[:65]
                    self.lens.active = False
            return
        if (
            self.aim.samples is not None
            and key == 32
            and (self.hand_stamp is None or self.last_ray != self.hand_stamp)
        ):
            self.message = "Hold steady with a visible index"
            return
        if self.aim.samples is not None and key in (8, 127):
            self.message = self.aim.undo()
            self.changed = monotonic()
            return
        if self.aim.samples is not None and key not in (32, ord("p")):
            return
        now = monotonic()
        if key == ord("0"):
            if self.frame is None or not self.aim.compatible(self.frame.shape[1::-1]):
                self.message = "Press P to calibrate this hand first"
                return
            self.flags[0] = self.flags[1] = self.flags[3] = True
            self.direct = self.help = False
            self.aim_only = True
            self.aim.check()
            return
        if key == ord("u"):
            self.editor = "screen"
            self.input_text = ""
        if key == ord("w"):
            self.message = (
                digits.calibrate([p for _, _, p in self.open_samples])
                if len(self.open_samples) >= 6
                else "Hold one open hand steady, then press W"
            )
        if key == ord("l"):
            geometry.board(pt.HOME / "checkerboard.png")
            self.lens.points = []
            self.lens.active = True
            self.message = (
                "Lens setup   10 x 7 checkerboard   Space captures   L cancels"
            )
        if key in b"[]":
            self.frozen_side = 0 if key == 91 else 1
            self.side = self.frozen_side
            self.aim = self.profiles[self.side]
            self.aim.reset()
            self.message = (
                "Left" if self.side == 0 else "Right"
            ) + r" profile   P calibrates   \ auto"
        if key == 92:
            self.frozen_side = None
            self.message = "Automatic hand selection"
        if key == ord("j"):
            self.direct = not self.direct
            self.aim_only = True
            self.aim.reset()
            self.message = "Fingertip cursor" if self.direct else "Screen pointing"
        if key == ord("s"):
            self.stats = not self.stats
        if key == ord("h"):
            self.help = not self.help
            self.second_help = False
        if key == 9 and self.help:
            self.second_help = not self.second_help
        if key == ord("v"):
            self.direct = False
            self.aim.reset()
            self.aim_only = not self.aim_only
            self.message = (
                "Screen aiming"
                if self.aim_only
                else "Room pointing only   V returns to screen"
            )
        if key == ord("b"):
            self.limit = {3: 0, 0: 8, 8: 3}[self.limit]
            self.message = f"Object limit {self.limit}" if self.limit else "Focus only"
        if key in b"123456":
            i = key - 49
            self.flags[i] = not self.flags[i]
            if self.flags[i]:
                if i == 3:
                    self.flags[0] = True
            elif i == 0:
                self.flags[3] = False
            elif i == 2:
                self.args.instances = (0, [])
            if i in (0, 3):
                self.target_uid = self.last_target = self.pinch_started = None
                self.aim.samples = None
                self.aim.reset()
            if i == 5:
                self.motion = Motion()
            if i == 4:
                self.face_since = now
                self.enroll = self.identity.result = None
                self.identity.error = ""
            if i == 2:
                self.pin = self.focus = None
                self.scene = Scene()
            self.message = LABELS[i] + (" ON" if self.flags[i] else " OFF")
            if self.flags[i] and i >= 3:
                self.message += [
                    "   P calibrates",
                    "   E enrolls",
                    "   Keep the camera still",
                ][i - 3]
        if key == ord("d"):
            self.args.detail = not getattr(self.args, "detail", False)
            self.message = "Detail ON" if self.args.detail else "Detail OFF"
        if key == ord("p"):
            self.flags[0] = self.flags[1] = self.flags[3] = True
            self.direct = False
            self.help = False
            self.pin = None
            self.aim.start()
            self.message = (
                "Aim at marker, SPACE to sample / P cancels"
                if self.aim.samples is not None
                else ""
            )
        if key == 32 and self.aim.samples is not None:
            self.message = self.aim.save()
            self.changed = now
            if self.message.startswith("Calibrated"):
                self.aim_only = True
        if key == ord("e"):
            if (
                self.flags[4]
                and self.enroll is not None
                and now - self.enroll[0] < 0.65
            ):
                v = self.enroll[1]
                self.message = (
                    self.gallery.enroll(v)
                    if self.gallery.match(v) == "Unknown"
                    else "Already enrolled"
                )
            else:
                self.message = "Enable 5, show one clear consenting face"
        if key == ord("x"):
            if now < self.delete:
                self.gallery.clear()
                self.delete = 0
                self.message = "Face profiles erased"
            else:
                self.message = "X again to erase all face profiles"
                self.delete = now + 3
        if key == ord("c"):
            self.pin = self.last_target = self.target_uid = None
            self.message = ""

    def point(self, im, hands, world, now):
        size = np.array(im.shape[1::-1])
        self.aiming = False
        objects = [o for o in self.scene.visible if pt.eligible(o, size)]
        if self.pin not in self.scene.tracks:
            self.pin = None
        if self.pin:
            objects = [self.pin] if self.pin in self.scene.visible else []
        focus = None
        calibrating = self.aim.samples is not None
        stamp = self.hand_stamp if self.hand_stamp is not None else now
        candidates = []
        pinched = False
        for index, (p, s, bits) in enumerate(hands):
            if self.target_uid is None or now - self.last_target_time > 0.48:
                continue
            if index >= len(self.hand_ids) or self.hand_ids[index] != self.target_uid:
                continue
            length = max(8, distance(p[0], p[9]))
            if (
                min(s[4], s[8]) > 0.38
                and (
                    index not in world
                    or distance(world[index][4], world[index][8])
                    < 0.31 * distance(world[index][0], world[index][9])
                )
                and distance(p[4], p[8]) < 0.24 * length
                and self.flags[3]
                and not calibrating
            ):
                pinched = True
        if pinched and not self.pinch_used:
            if self.pinch_started is None:
                self.pinch_started = stamp
                self.pinch_target = self.last_target
            if (
                stamp - self.pinch_started > 0.12
                and self.last_target is self.pinch_target
                and now - self.last_target_time < 0.48
                and self.last_target in self.scene.visible
            ):
                self.pin = self.last_target
                self.pinch_used = True
                self.message = "Pinch locked   C releases"
        elif not pinched:
            self.pinch_started = None
            self.pinch_used = False
        for i, (p, s, bits) in enumerate(hands):
            if not self.flags[3]:
                break
            hidden = getattr(hands, "hidden", [])
            if i < len(hidden) and hidden[i][[0, 5, 6, 7, 8]].any():
                continue
            xyz = world.get(i)
            signs = getattr(hands, "signs", [])
            sign = signs[i] if i < len(signs) else gesture(bits)
            if sign == "Middle finger":
                continue
            pointing = sign == "Pointing"
            # A held out arm does not stop pointing because one reading differs.
            uid = self.hand_ids[i] if i < len(self.hand_ids) else None
            if pointing:
                self.pointed[uid] = now
            elif (
                uid is not None
                and sign not in ("Open", "Fist", "Thumb")
                and "Pointing" not in signs
            ):
                pointing = now - self.pointed.get(uid, -9) < 0.8
            if (
                xyz is None
                and pointing
                and self.aim_only
                and not calibrating
                and self.direct
            ):
                candidates.append((p, None, i))
                continue
            if xyz is None:
                if pointing and not calibrating and self.limb(p, size) is not None:
                    # The arm tells the direction when the hand has no 3D joints.
                    if min(s[0], s[5], s[8]) > 0.28:
                        candidates.append((p, None, i))
                elif pointing:
                    self.caption = "Show wrist and index finger clearly"
                continue
            if not pointing and not (
                pt.extended(xyz) and (bits is None or sum(bits[2:]) == 0)
            ):
                continue
            if min(s[0], s[5], s[6], s[7], s[8]) <= 0.28 or not np.isfinite(xyz).all():
                continue
            candidates.append((p, xyz, i))
        by_arm = None
        if not candidates and not calibrating and self.aim_only and self.flags[3]:
            by_arm = self.arm_out(hands, stamp)
        else:
            self.out = None
        if by_arm is not None:
            hands = [*hands, (by_arm, np.ones(21), None)]
            candidates.append((by_arm, None, len(hands) - 1))
        if calibrating and len(candidates) != 1:
            candidates = []
        if candidates:
            self.aiming = True
            fresh = self.last_wrist is not None and stamp - self.last_ray < 0.23
            leads = {i: digits.ahead(q, hands[i][1]) for q, _, i in candidates}
            clear = max(leads.values()) > digits.STANDS_OUT

            def order(candidate):
                """The hand that points most clearly, or the one that did so before."""
                q, _, i = candidate
                known = i < len(self.hand_ids) and self.hand_ids[i] == self.point_uid
                signs = getattr(hands, "signs", [])
                return (
                    i < len(signs) and signs[i] != "Pointing",
                    clear and leads[i] < 0.15,
                    fresh and not known,
                    distance(q[0], self.last_wrist) if fresh else -leads[i],
                )

            candidates.sort(key=order)
            p, xyz, idx = candidates[0]
            uid = self.hand_ids[idx] if idx < len(self.hand_ids) else None
            if by_arm is not None:
                uid = ARM
            if uid != self.point_uid:
                self.switch_side = None
                self.aim.reset()
                # The same arm goes on pointing when its hand gets lost or found.
                near = max(palm_span(p), 0.05 * size[0])
                if (
                    ARM not in (uid, self.point_uid)
                    or self.last_wrist is None
                    or distance(self.last_wrist, p[0]) > near
                ):
                    self.reacher.reset()
                self.point_uid, self.reference = uid, None
            arm = geometry.match_arm(p, self.arm_poses)
            if (
                arm is not None
                and self.frozen_side is None
                and self.aim in self.profiles
                and not self.aim.testing
            ):
                side = arm[1]
                if side != self.switch_side:
                    self.switch_since = stamp
                    self.switch_side = side
                # A momentary crossed arm must never replace a calibrated profile.
                switch = (
                    calibrating
                    and not self.aim.samples
                    or (
                        not calibrating
                        and stamp - self.switch_since > 0.25
                        and (
                            self.profiles[side].compatible(size)
                            or not self.aim.compatible(size)
                        )
                    )
                )
                if side != self.side and switch:
                    if calibrating:
                        self.aim.start()
                    self.side = side
                    self.aim = self.profiles[side]
                    self.aim.reset()
                    if calibrating:
                        self.aim.start()
            if (
                calibrating
                and arm is not None
                and arm[1] != self.side
                and (self.aim.samples or self.aim.testing)
            ):
                self.aim.reset()
                self.caption = "Use the same hand for every marker"
                candidates = []
            signals, confidence = geometry.cues(p, arm, size, self.eye, partial=True)
            if (
                self.last_wrist is None
                or distance(self.last_wrist, p[0]) > max(90, distance(p[0], p[9]))
                or stamp - self.last_ray > 0.25
            ):
                self.aim.reset()
            self.last_wrist, self.last_ray = p[0], stamp
            d = getattr(hands, "rays", {}).get(idx)
            if d is None:
                d = pt.ray(xyz) if xyz is not None else np.array([0.0, 0.0, -1.0])
            approximate = not self.direct and not self.aim.compatible(size)
            metric = (
                geometry.metric_ray(p, xyz, d, size, self.lens.params)
                if xyz is not None
                else None
            )
            limb = self.limb(p, size)
            # Whatever else could hold something: other hands and wrists without one.
            self.holders = [q for k, (q, *_) in enumerate(hands) if k != idx]
            own = self.arm_near(p)
            arms = getattr(self.args, "arms", (0, []))[1]
            self.holders += [a[0] for a in arms if a is not own and not a[5]]
            self.borrowed = xyz is None and limb is not None and not self.direct
            if self.borrowed:
                metric = limb[0].borrow(limb[1], p[8], size, self.lens.params)
                d = metric[1]
            finger = metric[1] if metric is not None else None
            if self.borrowed:
                pass  # It already is the direction of the arm.
            elif metric is not None and limb is not None and not calibrating:
                reading, current = limb
                d = depth.fuse(
                    metric[1],
                    *reading.direction(current, size, self.lens.params),
                    palm_span(p),
                )
                metric = metric[0], d
            self.pending = (
                limb is None
                and self.depth.available
                and palm_span(p) < 0.08 * size[0]
                and self.arm_near(p) is not None
            )
            at_screen = self.direct or calibrating
            at_screen = at_screen or (xyz is None and not self.borrowed)
            if not at_screen and self.aim_only and not self.pending:
                plane = (
                    self.aim.prior
                    if approximate or self.aim.screen is None
                    else self.aim.screen
                )
                at_screen = depth.on_screen(
                    metric[1] if metric else d,
                    geometry.cast(plane, *metric)[0] if metric else np.full(2, 0.5),
                    self.on_screen,
                )
            self.on_screen = at_screen
            if at_screen:
                physical = (
                    geometry.screen_ray(p, d, size, self.screen, self.lens.params)
                    if self.screen is not None
                    else None
                )
                self.aim.direct = self.direct
                pos = self.aim.project(
                    p, d, size, stamp, signals, confidence, physical, metric
                )
                self.last_aim_time = stamp
                if not calibrating:
                    focus = pt.target(objects, pos, self.focus)
                    if approximate:
                        self.caption = "Auto aim"
                        if (
                            not self.borrowed
                            and metric
                            and self.habit.watch(
                                stamp, metric, self.aim.plain, objects, size
                            )
                        ):
                            self.set_prior()
                    elif self.direct:
                        self.caption = "J returns to 3D pointing"
            else:
                focus, pos = self.reach(objects, p, metric, finger, limb, size, stamp)
            if not calibrating:
                if (
                    pos is not None
                    and at_screen
                    and (np.any(pos < 0) or np.any(pos >= size))
                ):
                    self.caption = "Pointing outside the video"
                self.pointer = p[8].copy(), pos, d
            if (
                pos is not None
                and not calibrating
                and np.all(pos >= 0)
                and np.all(pos < size)
            ) and focus is not None:
                self.last_target, self.last_target_time = focus, stamp
                self.target_uid = uid
        elif calibrating or now - self.last_ray > 0.16:
            self.aim.reset()
        if calibrating:
            if not candidates:
                self.aim.reset()
            n = len(self.aim.samples)
            pos = np.int32(self.aim.targets[n] * size)
            # Keep all detection overlays out of the calibration view.
            color = MINT if self.aim.ready else GOLD
            cv.circle(im, tuple(pos), 24, INK, 5)
            cv.circle(im, tuple(pos), 24, color, 2)
            cv.drawMarker(im, tuple(pos), INK, cv.MARKER_CROSS, 36, 5)
            cv.drawMarker(im, tuple(pos), color, cv.MARKER_CROSS, 36, 2)
            step = f"Fit {n + 1}/9" if n < 9 else f"Check {n - 8}/3"
            if self.aim.testing:
                step = f"Test {n + 1}/5"
            action = (
                "SPACE"
                if self.aim.ready
                else "Hold steady"
                if candidates
                else self.caption or "Point with one hand"
            )
            name = "L" if self.side == 0 else "R"
            tag(im, 8, 8, name + "   " + step + "    " + action, INK, color, 0.58)
            self.focus = None
            self.args.focus = None
            return
        self.focus = focus or (self.pin if self.pin in self.scene.visible else None)
        self.args.focus = None
        self.args.focus_every = 0.62 if self.focus or self.aiming else 2.0
        self.args.focus_every *= getattr(self.args, "stretch", 1)
        if candidates and pos is not None and not self.on_screen:
            # Look closer at the spot the finger reaches, small things are named there.
            # Tight and wide looks take turns, one shows more detail, one misses less.
            turn = int(now / 0.65) % 4
            reach = (0.09 if turn in (0, 3) else 0.05) * size[0]
            spot = pos if self.reacher.spot is None else self.reacher.spot
            if self.focus and turn % 2:
                # Or at what stands on the furniture right there.
                left, top, right, bottom = self.focus.box
                if min(right - left, bottom - top) > 0.14 * size[0]:
                    spot = np.clip(spot[0], left, right), top - 0.4 * reach
            x, y = np.clip(spot, 0, size)
            self.args.focus = tuple(
                int(v) for v in (x - reach, y - reach, x + reach, y + reach)
            )
        elif self.focus:
            self.args.focus = self.focus.box
        elif hands and self.flags[2]:
            # Look for a held object now and then, more often while pointing.
            p = hands[0][0]
            self.args.focus = tuple(np.int32(np.r_[p.min(0), p.max(0)]))

    def arm_out(self, hands, stamp):
        """Joints for a stretched out arm whose hand cannot be read, or None."""
        when, arms = getattr(self.args, "arms", (0, []))
        if self.direct or self.held or monotonic() - when > 0.6:
            return None
        signs, counts = getattr(hands, "signs", []), getattr(hands, "counts", [])
        # A gesture without a sure finger count is a guess from a poor view.
        read = [
            attach(hand[0], arms)
            for hand, sign, n in zip(hands, signs, counts)
            if sign and n is not None
        ]
        arms = [a for a in arms if not any(a is r for r in read)]
        arm = max(arms, key=posture.held_out, default=None)
        if arm is None or not posture.held_out(arm):
            self.out = None
            return None
        # An arm swings past. One that shows something stays there.
        near = 0.5 * distance(arm[0], arm[1])
        if self.out is None or distance(self.out[0], arm[0]) > near:
            self.out = arm[0], stamp
        if stamp - self.out[1] < STAYS:
            return None
        self.out = arm[0], self.out[1]
        return posture.finger_of(arm)

    def arm_near(self, p):
        """Forearm that this hand belongs to, or None."""
        when, arms = getattr(self.args, "arms", (0, []))
        if monotonic() - when > 0.6:
            return None
        return attach(p, arms)

    def limb(self, p, size):
        """Measured arm of this hand with its present joints, or None."""
        arm = self.arm_near(p)
        if self.map is None or arm is None:
            return None
        # Match it with the same arm at the time of the depth map.
        old = min(
            self.map[2], key=lambda a: distance(a[0][0], arm[0]), default=(None, None)
        )
        if old[0] is None or distance(old[0][0], arm[0]) > 0.2 * size[0]:
            return None
        return old[1], arm

    def reach(self, objects, p, metric, finger, limb, size, stamp):
        """Follow the finger through the depth map until it touches something."""
        self.aim.reset()
        focus = pos = None
        if not self.depth.available:
            self.caption = "Run UPDATE to add room depth"
        elif (
            self.map is None
            or metric is None
            or limb is None
            and self.point_uid not in self.map[1]
        ):
            self.caption = "Measuring the room"
        else:
            room, seen, _, whole = self.map
            if self.point_uid == ARM:
                room = depth.clear(room, p, size)
            # Both the hand and the room are read from one map, so a wrong overall
            # scale cannot move one relative to the other.
            z = limb[0].hand if limb else None
            if self.point_uid in seen and not self.borrowed:
                z = seen[self.point_uid]
                if self.reference is None:
                    self.reference = metric[0][2]
                # Between two maps the hand itself tells how much closer it came.
                z *= np.clip(metric[0][2] / self.reference, 0.7, 1.4)
            tip = metric[0] * (z / metric[0][2])
            aim, weights = metric[1], None
            tips, rays = tip, depth.bundle(aim)
            guess = limb and posture.poses(
                limb[1],
                limb[0],
                p[8],
                finger,
                size,
                self.lens.params,
                self.style.share,
            )
            if guess:
                # Every arm pose that fits what is seen has its own say.
                tips, rays, weights = guess
                aim = posture.middle(rays, weights)
            elif limb is not None:
                aim = depth.sightline(aim, *limb, tip, size, self.lens.params)
                rays = depth.bundle(aim)
            if guess:
                top, shares = posture.likeliest(weights)
                spots, _ = depth.land(
                    room, tips[top], rays[top], size, self.lens.params
                )
            else:
                shares = None
                spots, _ = depth.land(room, tips, rays, size, self.lens.params)
                tips = np.tile(tips, (len(rays), 1))
                weights = np.full(len(rays), 1 / len(rays))
            # A box around the pointing hand is its own arm or sleeve, unless the other
            # hand holds that thing.
            shown = depth.held(objects, self.holders)
            for k in np.flatnonzero(shown):
                shown[k] = depth.solid(whole, objects[k], size)
            most = np.where(shown, 2, 0)
            grip = {o.id for o, v in zip(objects, shown) if v}
            ahead = [
                o
                for o, n in zip(objects, most)
                if (
                    sum(pt.contains(o.box, p[k]) for k in (0, 5, 9, 17)) <= n
                    or pt.behind(o, p)
                )
                and not (limb and pt.worn(o, limb[1]))
                and pt.area(o.box) < depth.LARGE * size[0] * size[1]
            ]
            fits = None
            if guess or shown.any():
                maps = [whole if o.id in grip else room for o in ahead]
                away = [self.away_from(o, m, size) for o, m in zip(ahead, maps)]
                chances, explains = depth.fit(
                    ahead, away, tips, rays, weights, size, self.lens.params
                )
                if guess:
                    lines = posture.lines(limb[1], p[5], p[8], self.style.share)
                else:
                    lines = [(p[5], p[8], 0.6), (p[0], p[8], 0.4)]
                near = depth.touching(ahead, away, p[8], tips, size, self.lens.params)
                near *= [o.id in grip for o in ahead]
                flat = depth.glance(
                    ahead,
                    away,
                    lines,
                    tips,
                    rays,
                    weights,
                    size,
                    self.lens.params,
                    near,
                    depth.sample(room, p[8], size, 2, 50),
                )
                fits = {o.id: v for o, *v in zip(ahead, chances, flat, near)}
            when, looks = getattr(self.args, "gaze", (0, []))
            look = None
            if stamp - when < LOOKED:
                look = gaze.of(looks, limb[1][6] if limb else None, p[8], size)
                look = look and (*look, stamp - when)
            self.reacher.strict = ARM_ONLY if self.point_uid == ARM else 1.0
            focus, pos = self.reacher.update(
                stamp, ahead, spots, size, shares, fits, look
            )
            if guess:
                best = max(self.reacher.votes, key=self.reacher.votes.get, default=None)
                self.style.watch(stamp, best, self.style.evidence(weights, explains))
            if focus is not None and pos is None:
                pos = np.array(focus.box, float).reshape(2, 2).mean(0)
            if focus is not None:
                x, y, r, b = focus.box
                pos = np.clip(pos, [x, y], [r - 1, b - 1])
                away = self.away_from(focus, whole if focus.id in grip else room, size)
                self.caption = f"{focus.name}   {away:.1f} m from camera"
                self.away = away
            elif pos is not None:
                self.caption = "Nothing I know is there"
            elif aim[2] > 0.1:
                self.caption = "Past the edge of the picture"
            else:
                self.caption = "Nothing in view that way"
        return focus, pos

    def away_from(self, item, room, size):
        """Distance of an object, measured once per depth map."""
        key = item.id, id(room), *(v // 8 for v in item.box)
        if self.ranges[0] is not self.map:
            self.ranges = self.map, {}
        known = self.ranges[1]
        if key not in known:
            known[key] = depth.distance(room, item, size)
        return known[key]

    def survey(self, frame, hands):
        """Refresh the depth map often while pointing and rarely otherwise."""
        result = self.range.result
        if result:
            self.range.result = None
            self.map = result[1]
            self.map_time = result[0]
            self.reference = None
        # Without targets the line still needs the room.
        needed = self.flags[3] and (self.flags[2] or self.aiming)
        if (hands or self.out) and needed and self.depth.available:
            wait = 0.5 if self.aiming and not self.on_screen else 2.0
            if self.aiming and (
                self.pending or self.map and self.point_uid not in self.map[1]
            ):
                wait = 0.1
            seen = {i: hands[k][0] for k, i in enumerate(self.hand_ids[: len(hands)])}
            arms = getattr(self.args, "arms", (0, []))[1]
            old = self.map[2] if self.map and monotonic() - self.map_time < 1.5 else []
            self.range.start(
                wait * max(2 if self.hot else 1, getattr(self.args, "stretch", 1)),
                self.scan,
                frame,
                seen,
                arms,
                old,
            )

    def follow_eyes(self, frame, now):
        """See now and then what everybody looks at, only while somebody points."""
        result = self.watch.result
        if result:
            self.watch.result = None
            self.args.gaze = result
        when, heads = getattr(self.args, "people", (0, []))
        if (
            self.gaze.available
            and self.aiming
            and not self.on_screen
            and not self.hot
            and heads
            and now - when < 0.5
        ):
            wait = self.gaze.rest * getattr(self.args, "stretch", 1)
            self.watch.start(wait, self.gaze, frame, heads)

    def examine(self, frame, items, hands, now):
        """Name what is held or pointed at with a close look, and read what it says."""
        result = self.inspect.result
        if result:
            self.inspect.result = None
            self.holding.learn(result[1], now)
        busy = self.point_uid if self.pointer is not None else None
        ids = [*self.hand_ids, *[None] * len(hands)]
        free = [p for (p, *_), uid in zip(hands, ids) if busy is None or uid != busy]
        size = np.array(frame.shape[1::-1])
        self.held = None
        if self.flags[2]:
            when, arms = getattr(self.args, "arms", (0, []))
            arms = [a for a in arms if now - when < 0.6 and not a[5]]
            if busy is not None:
                mine = [
                    attach(p, arms) for (p, *_), uid in zip(hands, ids) if uid == busy
                ]
                arms = [a for a in arms if all(a is not m for m in mine)]
            self.held = self.holding.follow(items, free, size, now, arms)
        if not self.holding.available:
            return
        wanted = None
        for item in (self.held, self.focus):
            if item is None or self.on_screen and item is not self.held:
                continue
            x, y, r, b = item.box
            if min(r - x, b - y) < CLOSE * size[1]:
                continue
            note = self.holding.note(item, now)
            item.title = note.title
            wanted = item, note
        if wanted and not self.hot:
            item, note = wanted
            wait = self.holding.rest(note) * getattr(self.args, "stretch", 1)
            full, share = sharp.detail(self.args, frame)
            box = sharp.grown(item.box, share)
            self.inspect.start(wait, self.holding.look, full, item, box)

    def scan(self, frame, seen, arms, old=()):
        # Only this job uses the room memory, so it needs no lock.
        room, scaled = self.room.update(self.depth(frame))
        size = np.array(frame.shape[1::-1])
        limbs = [(arm, depth.Limb(room, arm, size)) for arm in arms]
        for arm, limb in limbs:
            for before, known in old:
                if distance(before[0], arm[0]) < 0.08 * size[0]:
                    limb.settle(known, scaled=scaled)
                    break
        found = {}
        for i, p in seen.items():
            arm = attach(p, arms)
            limb = next((v for a, v in limbs if a is arm), None)
            found[i] = depth.at_hand(room, p, size, limb)
        # The finger must not run into its own hand. The other one may hold the target.
        mine = [p for i, p in seen.items() if i == self.point_uid] or seen.values()
        whole = room
        for p in mine:
            room = depth.clear(room, p, size)
            whole = depth.clear(whole, p, size, 0.06)
        return room, found, limbs, whole

    def analyze(self, im, frame, now):
        result = self.mask.result
        if result:
            self.mask.result = None
            when, (item, box, mask) = result
            if (
                item in self.scene.visible
                and when > item.scanned
                and now - when < 0.4
                and overlap(item.box, box) > 0.8
            ):
                item.mask, item.scanned = mask, when
        if self.focus and not self.hot and now - self.focus.scanned > 0.45:
            self.mask.start(0.35, segment_target, frame, self.focus, self.focus.box)
        self.enroll = None
        if not self.flags[4]:
            return
        self.identity.start(0.12 if not self.hot else 0.3, self.faces, frame)
        result = self.identity.result
        if result and result[1]:
            self.portraits = result
        # One missed face or a slow scan must not make the marks blink.
        when, faces = self.portraits
        if when < self.face_since or now - when > 0.65:
            return
        fresh = result is self.portraits and now - when <= 0.32
        for (x, y, w, h), vector in faces:
            cv.rectangle(im, (x, y), (x + w, y + h), CYAN, 1)
            tag(im, x, max(0, y - 23), self.gallery.match(vector), CYAN, INK)
            if fresh and len(faces) == 1 and min(w, h) >= 80:
                self.enroll = (when, vector)

    def draw(self, frame, data, status, fps, stamp, now):
        self.frame = frame
        if self.editor is not None or self.lens.active:
            self.focus = self.pointer = self.away = None
            self.caption = ""
        if self.editor is not None:
            tip = "mm   Width Height CameraX CameraY TipDistance Eye(left/right)"
            view = frame.copy()
            tag(view, 10, 140, tip)
            tag(view, 10, 170, self.input_text + "_", INK, MINT)
            lines = ["Typing", "Enter saves, Esc cancels"]
            return self.show(view, lines, now, fps=fps)
        self.arm_poses = (
            data.get("body", [])
            if abs(data.get("body_stamp", now) - data.get("hand_stamp", now))
            < getattr(self.args, "body_slack", 0.125)
            else []
        )
        if self.lens.active:
            return self.show(frame.copy(), self.message.split("   "), now, fps=fps)
        self.caption = ""
        data = dict(data)
        world = getattr(data.get("hands"), "world", {})
        self.hand_stamp = data.get("hand_stamp")
        self.open_pose = world.get(0) if len(data.get("hands", [])) == 1 else None
        raw_hands = data.get("hands")
        self.hand_ids = getattr(raw_hands, "ids", [])
        if (
            self.open_pose is None
            or not self.hand_ids
            or self.hand_stamp is None
            or raw_hands[0][2] != (True,) * 5
            or np.any(getattr(raw_hands, "hidden", []))
        ):
            self.open_samples.clear()
        else:
            if self.open_samples and (
                self.open_samples[-1][1] != self.hand_ids[0]
                or self.hand_stamp - self.open_samples[-1][0] > 0.15
            ):
                self.open_samples.clear()
            if not self.open_samples or self.open_samples[-1][0] != self.hand_stamp:
                self.open_samples.append(
                    (self.hand_stamp, self.hand_ids[0], self.open_pose)
                )
        if self.aim.samples is not None:
            self.pointer = self.away = None
            im = frame.copy()
            self.point(im, data.get("hands", []), world, now)
            info = "Space on green   Backspace repeats   P cancels"
            if (
                self.message.startswith(
                    ("Hold steady", "Check accuracy", "Repeat this")
                )
                and now - self.changed < 1.6
            ):
                info = self.message
            self.caption = self.caption or "Aim at the marker"
            hands, body = data.get("hands", []), data.get("body")
            return self.show(im, info.split("   "), now, hands, body, fps)

        items = self.scene.update(
            data.get("objects", []), stamp, getattr(self.args, "faint", ())
        )
        when, instances = getattr(self.args, "instances", (0, []))
        if now - when < 0.5:
            for o in items:
                mask = next(
                    (m for box, _, _, m in instances if overlap(o.box, box) > 0.66),
                    None,
                )
                if mask is not None:
                    o.mask = mask
                    o.scanned = when
        im = frame.copy()
        hands = data.get("hands", [])
        self.pointer = self.away = None
        if self.flags[5]:
            self.motion.update(frame, now)
            self.motion.draw(im)
        self.survey(frame, hands)
        self.follow_eyes(frame, now)
        self.point(im, hands, world, now)
        self.analyze(im, frame, now)
        self.examine(frame, items, hands, now)
        self.view.people(im, data, self.flags, now)
        if self.limit and not self.aiming and self.focus is None:
            boxes(im, items, self.limit)
        elif self.held is not None and self.held is not self.focus:
            boxes(im, [self.held], 1)
        self.view.pointer(im, self.pointer, self.focus, now)
        if self.note != self.message:
            self.changed = now
            self.note = self.message
        if now - self.changed >= 4:
            # The same words can be said again later.
            self.message = self.note = ""
        lines = self.message.split("   ") if self.message else []
        for job in (self.identity, self.mask, self.update, self.range, self.inspect):
            if job.error and (job is not self.identity or self.flags[4]):
                lines.append(job.error)
        details = status.split("   ")
        broken = [line for line in details if "ERROR" in line]
        loud = bool(lines or broken)
        if not self.stats:
            # Technical details only on request or when something is broken.
            self.details = None
            lines += broken
        else:
            if self.details is None or now - self.details[0] >= 0.5:
                self.details = now, details
            lines += self.details[1]
        return self.show(im, lines, now, hands, data.get("body"), fps, loud)

    def show(self, im, lines, now, hands=(), body=None, fps=None, loud=True):
        """Put the picture and the panel together."""
        focus, pointer = self.focus, self.pointer
        title, hint = None, self.caption or "Point at something"
        if focus is not None:
            title = focus.name
            hint = "Locked, C releases" if focus is self.pin else ""
        elif self.held is not None and pointer is None:
            title, hint = self.held.name, ""
        elif pointer is not None and inside(im, pointer[1]):
            title = UNKNOWN
        shown = focus or (self.held if title is not None and pointer is None else None)
        printed = self.holding.printed(shown)
        state = {
            "fps": fps,
            "held": shown is not None and shown is not focus,
            "printed": printed,
            "title": title,
            "hint": hint,
            "away": self.away and round(float(self.away), 1),
            "hands": self.view.fingers(hands, body, now),
            "lines": [line for line in lines if line],
            "loud": loud,
            "update": "Updating..."
            if self.update.busy
            else "Click again"
            if now < self.confirm
            else "Update",
        }
        page = 2 if self.help and self.second_help else int(self.help)
        return self.view.compose(im, self.flags, state, now, page)
