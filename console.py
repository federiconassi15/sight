"""Live OpenCV controls. Inference jobs never write into the display image."""

from collections import deque
from hashlib import sha256
from time import monotonic

import cv2 as cv
import numpy as np

import acceleration as gpu
import digits
import extras
import geometry
import people
import pointing as pt
import products
from aim import Aim
from display import FOOT, LABELS, boxes, panel, relative
from lab import inventory
from overlay import CYAN, GOLD, INK, MINT, render, tag
from reader import TextView
from runtime import Job, pull
from scene import Scene, inspect_crop, marking, segment
from tracking import overlap
from vision import distance, gesture


class Console:
    def __init__(self, args):
        self.args = args
        self.stats = False
        self.flags = [True] * 4 + [False] * 5
        self.limit = 3
        self.help = False
        self.tool = 0
        self.pin = None
        self.aiming = False
        self.caption = ""
        self.note = ""
        self.changed = 0
        camera = str(getattr(args, "camera", "auto"))
        key = sha256(camera.encode()).hexdigest()[:16]
        self.camera_key = key
        self.lens = getattr(args, "lens", None) or geometry.Lens(
            pt.HOME / f"lens-{key}.npz"
        )
        self.screen, self.eye = geometry.settings(pt.HOME)
        self.profiles = [Aim(pt.HOME / f"point-v5-{key}-{i}.npz") for i in (0, 1)]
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
        self.catalog = products.Catalog(self.accelerated)
        self.burst = products.Burst()
        self.editor = None
        self.learning = Job()
        self.saved_note = ""
        self.open_pose = None
        self.input_text = ""
        self.second_help = False
        self.aim_only = True
        self.hand_stamp = None
        self.scene = Scene()
        self.bodies = people.Bodies()
        self.gallery = people.Gallery()
        self.open_samples = deque(maxlen=15)
        self.reader = TextView()
        self.depth = Job()
        self.identity = Job()
        self.mask = Job()
        self.read = Job()
        self.update = Job()
        self.nets = {}
        self.message = ""
        self.focus = self.frame = None

        self.enroll = None
        self.confirm = self.delete = 0
        self.held = {}
        self.last_wrist = None
        self.last_ray = 0
        self.hot = False
        self.desk = []
        self.marking = False
        self.reference = None

    def model(self, key, *args):
        if key not in self.nets:
            self.nets[key] = {
                "depth": lambda: extras.Depth(self.accelerated),
                "face": lambda: extras.Face(self.accelerated),
            }[key]()
        if key == "face":
            return people.encode(self.nets[key], *args)
        return self.nets[key](*args)

    def inspect(self, o=None, manual=False):
        if self.read.busy or self.frame is None:
            if manual:
                self.message = "Scan in progress"
            return
        frame = self.frame
        box = tuple(o.box) if o else None
        if o:
            x, y, r, b = o.box
            frame = frame[max(0, y - 6) : b + 6, max(0, x - 6) : r + 6]
        if not frame.size:
            return

        frames = list(self.burst.frames) if o and self.burst.target is o else []

        def run():
            image = products.reconstruct(frames) if len(frames) >= 3 else frame
            known = (
                self.catalog.match(image, box) if o and not self.learning.busy else ""
            )
            if known:
                return o, (known, "Local visual match " + self.catalog.previous)
            views = [frames[0], frames[-1]] if len(frames) >= 3 else []
            detail, evidence = inspect_crop(image, self.args.llama, views)
            if (
                o
                and not marking(detail)
                and not evidence.startswith("Conflicting")
                and not self.hot
            ):
                brand = self.catalog.suggest(image)
                if brand:
                    evidence = f"Possible {brand} logo / " + evidence
            return o, (detail, evidence)

        if manual:
            self.read.next = 0
        self.read.start(2, run)
        if self.read.busy:
            if o:
                o.checked = monotonic()
            if manual:
                self.message = "Reading crop..."

    def edit(self, kind, obj=None):
        if self.learning.busy or self.read.busy and kind != "screen":
            self.message = "Wait for the current scan"
            return
        if kind == "screen":
            self.input_text = ""
            self.editor = (kind, None, None)
            return
        if obj is None or self.frame is None:
            self.message = "Right click a product first"
            return
        l, t, r, b = obj.box
        self.editor = (kind, obj, self.frame[max(t, 0) : b, max(l, 0) : r].copy())
        self.input_text = ""

    def type_key(self, key):
        kind, obj, crop = self.editor
        if key == 27:
            self.editor = None
        elif key in (8, 127):
            self.input_text = self.input_text[:-1]
        elif key in (10, 13) and self.input_text.strip():
            value = self.input_text.strip()
            if kind == "screen":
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
                    (pt.HOME / "monitor.json").write_text(
                        json.dumps(settings, indent=2)
                    )
                    self.screen, self.eye = screen, eye
                    self.message = "Geometry saved   Run P again"
                except (ValueError, IndexError, OSError):
                    return
            else:
                self.learning.start(
                    0, self.catalog.save, crop, value, obj.box, kind == "logo"
                )
                if kind == "product":
                    obj.detail = value
                    obj.evidence = "User correction"
                    obj.checked = monotonic()
                self.message = "Saving local reference..."
            self.editor = None
        elif 32 <= key < 127 and len(self.input_text) < 55:
            self.input_text += chr(key)

    def click(self, event, x, y, *_):
        if self.editor is not None or self.lens.active:
            return
        if self.reader.image is not None:
            self.reader.click(event, x, y, *_)
            return
        if (
            event not in (cv.EVENT_LBUTTONDOWN, cv.EVENT_RBUTTONDOWN)
            or self.frame is None
        ):
            return
        _h, w = self.frame.shape[:2]
        if self.aim.samples is not None:
            return
        if y >= _h:
            if y >= _h + 30 and y < _h + FOOT:
                self.key(49 + min(8, ((x + 1) * 9 - 1) // w))
            elif x > w - 105:
                self.key(ord("h"))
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
        if event == cv.EVENT_LBUTTONDOWN and w - 124 <= x < w - 6 and 44 <= y <= 77:
            if monotonic() < self.confirm:
                self.update.start(1, pull)
                self.confirm = 0
            else:
                self.confirm = monotonic() + 4
            return
        if event == cv.EVENT_LBUTTONDOWN and w - 124 <= x < w - 6 and 83 <= y <= 116:
            self.key(ord("o"))
            return
        if (
            event == cv.EVENT_LBUTTONDOWN
            and w - 124 <= x < w - 6
            and 122 <= y <= 155
            and self.aim.samples is None
            and self.flags[3]
            and self.aim_only
            and not self.aim.compatible((w, _h))
        ):
            self.key(ord("p"))
            return
        if self.marking:
            self.desk.append((x, y))
            if len(self.desk) == 2:
                self.marking = False
                self.message = "Desk zone set"
            return
        o = min(
            (
                o
                for o in self.scene.visible
                if o.label.lower() not in pt.IGNORE and pt.contains(o.box, (x, y))
            ),
            key=lambda o: pt.area(o.box),
            default=None,
        )
        if o:
            self.pin = o
            self.message = "Locked " + o.name + "   C releases"
            if event == cv.EVENT_LBUTTONDOWN:
                self.inspect(o, True)
            elif _ and _[0] & cv.EVENT_FLAG_CTRLKEY:
                self.edit("product", o)
        elif event == cv.EVENT_RBUTTONDOWN:
            self.pin = None
            self.message = "Target released"
        else:
            self.message = "No box here. Use I to read the whole image."

    def key(self, key):
        if self.reader.image is not None:
            self.reader.key(key)
            return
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
        if key == ord("o"):
            self.help = False
            self.reader.toggle(self.frame)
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
            self.edit("screen")
        if key == ord("n"):
            self.edit("product", self.pin or self.focus)
        if key == ord("y"):
            self.edit("logo", self.pin or self.focus)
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
                else "Sideways ray only   V returns to screen"
            )
        if key == ord("b"):
            self.limit = {3: 0, 0: 8, 8: 3}[self.limit]
            self.message = f"Object limit {self.limit}" if self.limit else "Focus only"
        if key == ord("t"):
            self.flags[8] = True
            self.tool = (self.tool + 1) % 3
            self.message = ["Tracking confidence", "Body metrics", "Inventory"][
                self.tool
            ]
        if key in b"123456789":
            i = key - 49
            self.flags[i] = not self.flags[i]
            if self.flags[i]:
                if i == 3:
                    self.flags[0] = True
                if i in (4, 5):
                    self.flags[1] = True
                if i == 6:
                    self.flags[2] = True
            elif i == 0:
                self.flags[3] = False
            elif i == 1:
                self.flags[4] = self.flags[5] = False
            elif i == 2:
                self.flags[6] = False
                self.args.instances = (0, [])
            if i in (0, 3):
                self.target_uid = self.last_target = self.pinch_started = None
                self.aim.samples = None
                self.aim.reset()
            if i in (1, 5):
                self.enroll = self.identity.result = None
            if i == 2:
                self.pin = self.focus = None
                self.scene = Scene()
                self.held.clear()
                self.reference = None
            self.message = LABELS[i] + (" ON" if self.flags[i] else " OFF")
            if self.flags[i] and i >= 3:
                self.message += [
                    "   P calibrates",
                    "   Visible movement cues",
                    "   E enrolls",
                    "   Click an item or hold it steady",
                    "   R reference   Z desk",
                    "   T cycles tools   H help",
                ][i - 3]
        if key == ord("z"):
            self.marking = not self.marking
            self.desk = []
            self.flags[7] = True
            self.message = "Click two opposite desk corners" if self.marking else ""
        if key == ord("r"):
            if self.focus:
                x, _y, r, _b = self.focus.box
                self.reference = (self.focus.id, r - x)
                self.message = "Reference distance = current object distance"
            else:
                self.message = "Point at the reference object first"
        if key == ord("d"):
            self.args.detail = not getattr(self.args, "detail", False)
            self.message = "Detail ON" if self.args.detail else "Detail OFF"
        if key == ord("i"):
            self.inspect(self.focus, True)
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
                self.flags[5]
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
                self.message = "Enable 2 and 6, show one clear consenting face"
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
        # Unknown products can still be scanned when gripped, but never attract the pointer.
        grip_candidates = [
            o
            for o in self.scene.visible
            if o.label.lower() not in pt.IGNORE and o.score >= 0.40
        ]
        if self.pin not in self.scene.tracks:
            self.pin = None
        if self.pin:
            objects = [self.pin] if self.pin in self.scene.visible else []
        held = {
            o
            for p, s, bits in hands
            if gesture(bits) != "Pointing"
            and min(s[4], s[8]) > 0.35
            and (o := pt.holding(grip_candidates, p, bits))
        }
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
                if pointing:
                    self.caption = "Show wrist and index finger clearly"
                continue
            if not pointing and not (
                pt.extended(xyz) and (bits is None or sum(bits[2:]) == 0)
            ):
                continue
            if min(s[0], s[5], s[6], s[7], s[8]) <= 0.28 or not np.isfinite(xyz).all():
                continue
            candidates.append((p, xyz, i))
        if calibrating and len(candidates) != 1:
            candidates = []
        if candidates:
            self.aiming = True
            if self.last_wrist is not None and stamp - self.last_ray < 0.23:
                candidates.sort(
                    key=lambda pair: (
                        pair[2] >= len(self.hand_ids)
                        or self.hand_ids[pair[2]] != self.point_uid,
                        distance(pair[0][0], self.last_wrist),
                    )
                )
            p, xyz, idx = candidates[0]
            uid = self.hand_ids[idx] if idx < len(self.hand_ids) else None
            if uid != self.point_uid:
                self.switch_side = None
                self.aim.reset()
                self.point_uid = uid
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
            d = pt.ray(xyz) if xyz is not None else np.array([0.0, 0.0, -1.0])
            approximate = not self.direct and not self.aim.compatible(size)
            lateral = approximate and d[2] > -0.28 and np.linalg.norm(d[:2]) > 0.42
            if (self.aim_only and not lateral) or calibrating:
                physical = (
                    geometry.screen_ray(p, d, size, self.screen, self.lens.params)
                    if self.screen is not None
                    else None
                )
                self.aim.direct = self.direct
                pos = self.aim.project(p, d, size, stamp, signals, confidence, physical)
                self.last_aim_time = stamp
                if not calibrating:
                    focus = pt.target(objects, pos, self.focus)
                    if approximate:
                        self.caption = "Estimated screen ray   P calibrates"
                    elif self.direct:
                        self.caption = "J returns to 3D pointing"
            else:
                ahead = [
                    o
                    for o in objects
                    if not any(pt.contains(o.box, p[k]) for k in (0, 5, 8, 9, 17))
                ]
                depth = (
                    self.depth.result[1]
                    if self.flags[7]
                    and not getattr(self.args, "moving", False)
                    and self.depth.result
                    and now - self.depth.result[0] < 1.4
                    else None
                )
                focus, pos = geometry.depth_hit(depth, p[8], d, size, ahead)
                if focus is None:
                    focus, pos = pt.side_hit(ahead, p[8], d)
                if pos is None and np.linalg.norm(d[:2]) > 0.1:
                    pos = p[8] + pt.unit(d[:2]) * max(100, 2.4 * distance(p[0], p[9]))
                    self.caption = "Side ray   No object hit"
            if not calibrating and not self.direct:
                if pos is not None:
                    if np.any(pos < 0) or np.any(pos >= size):
                        self.caption = "Outside view   P calibrates screen aim"
                    pt.beam(im, p[8], pos)
                pt.arrow(im, p[8], d, pos)
            if (
                pos is not None
                and not calibrating
                and np.all(pos >= 0)
                and np.all(pos < size)
            ):
                if focus is not None:
                    self.last_target, self.last_target_time = focus, stamp
                    self.target_uid = uid
                pt.ring(
                    im,
                    np.clip(pos, [0, 0], size - 1),
                    focus,
                    self.aim.uncertainty if self.aim_only else None,
                )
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
        for o in held:
            self.held.setdefault(o, stamp)
        self.held = {o: t for o, t in self.held.items() if o in held}
        grips = [o for o, t in self.held.items() if stamp - t > 0.14]
        self.scene.grips(grips)
        self.args.gripped = bool(grips)
        if grips:
            tag(
                im, 125, 44, "Holding?  " + " + ".join(o.name for o in grips), GOLD, INK
            )
        self.focus = (
            focus
            or (self.pin if self.pin in self.scene.visible else None)
            or (None if self.aiming else next(iter(grips), None))
        )
        self.args.focus = None
        if self.focus:
            self.args.focus = self.focus.box
        elif hands and self.flags[2]:
            p = hands[0][0]
            self.args.focus = tuple(np.int32(np.r_[p.min(0), p.max(0)]))

    def analyze(self, im, frame, now):
        items = self.scene.visible
        if self.learning.result:
            self.message = self.learning.result[1]
            self.learning.result = None
        if self.flags[6] and not self.hot and not self.read.busy:
            self.burst.add(self.focus, frame)
        else:
            self.burst.add(None, frame)
        if self.mask.result:
            started, (o, mask, original) = self.mask.result
            if (
                started > getattr(o, "neural", -1)
                and now - started < 0.5
                and o in items
                and overlap(original, o.box) > 0.75
            ):
                o.mask = mask
            self.mask.result = None
        if self.read.result:
            _, (o, (detail, text)) = self.read.result
            self.read.result = None
            if o in items and o.evidence != "User correction":
                if detail and (not marking(o.detail) or marking(detail)):
                    o.detail = detail
                o.evidence = text
            if o is None or self.focus is o:
                self.message = f"{detail or 'Scan'} / {text}"
        scan = self.flags[6]
        if self.read.busy:
            self.caption = "Reading product markings..."
        if self.focus:
            obj = self.focus
            if (
                self.aiming
                and now - obj.scanned > 0.45
                and not self.mask.busy
                and now - getattr(obj, "neural", -10) > 0.5
            ):
                box = obj.box
                self.mask.start(0.18, lambda: (obj, segment(frame, box), box))
                if self.mask.busy:
                    obj.scanned = now
            if (
                scan
                and now - obj.checked > (7 if marking(obj.detail) else 2.5)
                and obj.evidence != "User correction"
                and len(obj.votes) >= 3
                and not self.hot
                and not self.learning.busy
                and not self.read.result
            ):
                self.inspect(obj)
        depth = None
        if self.flags[7]:
            self.depth.start(2 if self.hot else 0.65, self.model, "depth", frame)
            if self.depth.result and now - self.depth.result[0] < 3:
                depth = self.depth.result[1]
        zone = None
        if self.flags[7] and len(self.desk) == 2:
            a, b = np.min(self.desk, axis=0)
            c, d = np.max(self.desk, axis=0)
            zone = (a, b, c, d)
            cv.rectangle(im, (a, b), (c, d), CYAN, 1)
        if self.flags[7] and not self.focus:
            self.caption = "Depth   Point or right click an object"
        if self.focus:
            o = self.focus
            x, y, r, b = o.box
            info = []
            if self.pin:
                info.append("Locked   C releases")
            if depth is not None:
                info.append(relative(depth, o.box, frame.shape))
                if zone and pt.contains(zone, ((x + r) / 2, (y + b) / 2)):
                    info.append(
                        "Desk " + pt.region(zone, np.array([(x + r) / 2, (y + b) / 2]))
                    )
            if self.flags[7] and self.reference and o.id == self.reference[0]:
                info.append(f"Distance ~{self.reference[1] / (r - x):.2f}x reference")
            if scan:
                scale = self.args.px_cm
                info.append(
                    f"{(r - x) / scale:.1f} x {(b - y) / scale:.1f} cm"
                    if scale
                    else f"{r - x} x {b - y} px"
                )
                if o.evidence:
                    info.append(o.evidence[:52])
            if info and not self.read.busy:
                self.caption = "   /   ".join(info)

    def draw(self, frame, data, status, fps, stamp, now):
        self.frame = frame
        if self.editor is not None:
            kind, _obj, crop = self.editor
            tip = (
                "mm   Width Height CameraX CameraY TipDistance Eye(left/right)"
                if kind == "screen"
                else f"Save {kind} name   Enter confirms   Esc cancels"
            )
            view = frame.copy()
            if crop is not None and crop.size:
                view[:120, :160] = cv.resize(crop, (160, 120))
            tag(view, 10, 140, tip)
            tag(view, 10, 170, self.input_text + "_", INK, MINT)
            return panel(view, self.flags, "Typing   Enter saves, Esc cancels", False)
        self.arm_poses = (
            data.get("body", [])
            if abs(data.get("body_stamp", now) - data.get("hand_stamp", now)) < 0.125
            else []
        )
        if self.lens.active:
            return panel(frame, self.flags, self.message, False)
        if self.reader.image is not None:
            return panel(
                self.reader.draw(),
                self.flags,
                "Frozen for text selection    /    O returns to live",
                False,
            )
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
            return panel(im, self.flags, info, False)

        items = self.scene.update(data.get("objects", []), stamp)
        when, instances = getattr(self.args, "instances", (0, []))
        if now - when < 0.5:
            for o in items:
                mask = next(
                    (m for box, _, _, m in instances if overlap(o.box, box) > 0.66),
                    None,
                )
                if mask is not None:
                    o.mask = mask
                    o.neural = when
                    o.scanned = when
        data["objects"] = []
        im = render(frame, data, "", fps)
        hands = data.get("hands", [])
        names = {}
        self.enroll = None
        if (
            self.flags[5]
            and self.identity.result
            and now - self.identity.result[0] < 0.65
        ):
            when, vectors = self.identity.result
            names = {k: self.gallery.match(v) for k, v in vectors}
        faces = self.bodies.draw(
            im,
            data.get("body", []),
            now,
            self.flags[4],
            self.flags[8] and self.tool == 1,
            names,
        )
        if self.flags[5] and faces:
            self.identity.start(
                0.45 if self.hot else 0.21, self.model, "face", frame, faces
            )
            if (
                len(data.get("body", [])) == 1
                and len(faces) == len(names) == 1
                and faces[0][0] in names
            ):
                self.enroll = (when, vectors[0][1])
        self.point(im, hands, world, now)
        self.analyze(im, frame, now)
        if (
            self.focus
            and self.focus.mask is not None
            and self.flags[6]
            and not self.aiming
        ):
            l, t, r, b = self.focus.box
            mask = cv.resize(
                self.focus.mask.astype(np.uint8),
                (r - l, b - t),
                interpolation=cv.INTER_NEAREST,
            )
            contours = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[
                0
            ]
            cv.drawContours(im, contours, -1, MINT, 1, offset=(l, t))
        boxes(
            im,
            items,
            self.focus,
            self.limit,
            self.aiming or self.aim.samples is not None,
        )
        if self.flags[8]:
            if self.tool == 2:
                inventory(im, self.scene, now, self.focus)
            if self.tool == 0 and getattr(raw_hands, "ids", None):
                conf = " ".join(str(round(v * 100)) for v in raw_hands.confidence[0])
                self.caption = f"Hand {raw_hands.ids[0]}    Finger confidence %   {conf}    {raw_hands.motion[0]}"
        _h, w = im.shape[:2]
        cv.rectangle(im, (w - 124, 83), (w - 6, 116), INK, -1)
        cv.rectangle(im, (w - 124, 83), (w - 6, 116), CYAN, 1)
        tag(im, w - 119, 88, "O READ TEXT", INK, CYAN, 0.48)
        if self.flags[3] and self.aim_only and not self.aim.compatible((w, _h)):
            cv.rectangle(im, (w - 124, 122), (w - 6, 155), INK, -1)
            cv.rectangle(im, (w - 124, 122), (w - 6, 155), GOLD, 1)
            tag(im, w - 119, 127, "P CALIBRATE", INK, GOLD, 0.47)
        updating = self.update.busy
        cv.rectangle(im, (w - 124, 44), (w - 6, 77), INK, -1)
        cv.rectangle(im, (w - 124, 44), (w - 6, 77), GOLD, 1)
        tag(
            im,
            w - 116,
            49,
            "WAIT..." if updating else ("CONFIRM" if now < self.confirm else "UPDATE"),
            INK,
            GOLD,
            0.55,
        )
        for i, job in enumerate(
            [
                self.identity,
                self.depth,
                self.mask,
                self.read,
                self.update,
                self.learning,
            ]
        ):
            if job.error:
                tag(im, 130, 80 + 25 * i, job.error, INK, GOLD)
        if self.note != self.message:
            self.changed = now
            self.note = self.message
        info = self.message if self.message and now - self.changed < 4 else self.caption
        if "ERROR" in status or self.stats:
            info = status
        return panel(
            im,
            self.flags,
            info or status,
            2 if self.help and self.second_help else self.help,
        )
