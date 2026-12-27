"""Live OpenCV controls. Inference jobs never write into the display image."""

import shutil
from collections import deque
from time import monotonic

import cv2 as cv
import numpy as np

import extras
import people
import pointing as pt
from lab import Lab, inventory
from overlay import CYAN, GOLD, INK, MINT, WHITE, render, tag
from runtime import Job, pull
from scene import Scene, inspect_crop, segment
from vision import distance, gesture

LABELS = ["hands", "body", "objects", "aim", "faces", "ID", "scan", "depth", "lab"]


class Console:
    def __init__(self, args):
        self.args = args
        self.flags = [True] * 5 + [False, False, False, False]
        self.aim = pt.Aim()
        self.scene = Scene()
        self.bodies = people.Bodies()
        self.gallery = people.Gallery()
        self.lab = Lab()
        self.world = Job()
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
        self.directions = deque(maxlen=3)
        self.last_wrist = None
        self.last_ray = 0
        self.hot = False
        self.desk = []
        self.marking = False
        self.reference = None

    def model(self, key, *args):
        if key not in self.nets:
            self.nets[key] = {
                "hand": extras.World,
                "depth": extras.Depth,
                "face": lambda: cv.FaceRecognizerSF.create(
                    str(extras.ROOT / extras.FACE), ""
                ),
            }[key]()
        if key == "face":
            return people.encode(self.nets[key], *args)
        return self.nets[key](*args)

    def inspect(self, o=None, manual=False):
        if self.read.busy or self.frame is None:
            return
        frame = self.frame
        if o:
            x, y, r, b = o.box
            frame = frame[max(0, y - 6) : b + 6, max(0, x - 6) : r + 6]
        if not frame.size:
            return

        def run():
            return o, inspect_crop(frame, self.args.llama)

        if manual:
            self.read.next = 0
        self.read.start(2, run)
        if self.read.busy:
            if o:
                o.checked = monotonic()
            if manual:
                self.message = "Reading crop..."

    def click(self, event, x, y, *_):
        if event != cv.EVENT_LBUTTONDOWN or self.frame is None:
            return
        _h, w = self.frame.shape[:2]
        if w - 124 <= x < w - 6 and 44 <= y <= 77:
            if monotonic() < self.confirm:
                self.update.start(1, pull)
                self.confirm = 0
            else:
                self.confirm = monotonic() + 4
            return
        if self.marking:
            self.desk.append((x, y))
            if len(self.desk) == 2:
                self.marking = False
                self.message = "Desk zone set"
            return
        o = min(
            (o for o in self.scene.visible if pt.contains(o.box, (x, y))),
            key=lambda o: pt.area(o.box),
            default=None,
        )
        if o:
            self.inspect(o, True)

    def key(self, key):
        now = monotonic()
        if key in b"123456789":
            i = key - 49
            self.flags[i] = not self.flags[i]
            if i in (0, 3):
                self.aim.samples = None
                self.aim.cursor = None
                self.world.result = None
                self.directions.clear()
            if i in (1, 5):
                self.enroll = self.identity.result = None
            if i == 2:
                self.scene = Scene()
                self.reference = None
            if i in (0, 8):
                self.lab.mode = 0
            self.message = LABELS[i] + (" ON" if self.flags[i] else " OFF")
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
            self.args.detail = not self.args.detail
        if key == ord("i"):
            self.inspect(self.focus, True)
        if key == ord("p"):
            self.flags[0] = self.flags[3] = True
            self.aim.start()
            self.message = (
                "Aim at marker, SPACE to sample / P cancels"
                if self.aim.samples is not None
                else ""
            )
        if key == 32 and self.aim.samples is not None:
            self.message = self.aim.save()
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
        if key == ord("g") and self.flags[8]:
            self.message = self.lab.record()
        if key in b"akm" and self.flags[8]:
            mode = b"akm".index(key) + 1
            if mode == 3 and not shutil.which("xdotool"):
                self.message = "Mouse needs xdotool"
            else:
                self.lab.mode = 0 if self.lab.mode == mode else mode
        if key == ord("c"):
            self.lab.lines.clear()
            self.lab.typed = ""
            self.message = ""

    def skeletons(self, frame, data, now):
        hands = data.get("hands", [])
        matches = {}
        if hands and (self.flags[3] or self.flags[8]):

            def infer():
                return [
                    (p[0], self.model("hand", frame, p))
                    for p, s, b in hands
                    if np.mean(s) > 0.32
                ]

            self.world.start(0.075 if self.hot else 0.025, infer)
            if self.world.result and now - self.world.result[0] < 0.22:
                choices = self.world.result[1].copy()
                for i, (p, s, b) in enumerate(hands):
                    if not choices:
                        break
                    k = min(
                        range(len(choices)), key=lambda j: distance(choices[j][0], p[0])
                    )
                    wrist, xyz = choices[k]
                    if xyz is not None and distance(wrist, p[0]) < max(
                        40, distance(p[0], p[9]) * 0.9
                    ):
                        matches[i] = xyz
                        choices.pop(k)
                        if self.flags[3] and pt.extended(xyz):
                            hands[i] = (
                                p,
                                s,
                                (bool(b and b[0]), True, False, False, False),
                            )
        return matches

    def point(self, im, hands, world, now):
        objects = self.scene.visible
        size = np.array(im.shape[1::-1])
        held = {
            o
            for p, s, bits in hands
            if gesture(bits) != "Pointing"
            and min(s[4], s[8]) > 0.25
            and (o := pt.holding(objects, p, bits))
        }
        focus = None
        self.aim.sample = None
        for i, (p, s, bits) in enumerate(hands):
            if gesture(bits) != "Pointing":
                continue
            if not self.flags[3]:
                continue
            if i not in world:
                tag(
                    im,
                    *p[8],
                    "3D pending" if not self.world.error else "3D model unavailable",
                )
                continue
            xyz = world[i]
            d = pt.ray(xyz)
            if (
                self.last_wrist is None
                or distance(self.last_wrist, p[0]) > 90
                or now - self.last_ray > 0.22
            ):
                self.directions.clear()
            self.last_wrist, self.last_ray = p[0], now
            self.directions.append(d)
            d = pt.unit(np.mean(self.directions, axis=0))
            pt.arrow(im, p[8], d)
            if (
                d[2] < -0.27
                or self.aim.samples is not None
                or (self.aim.matrix is not None and d[2] < 0)
            ):
                pos = self.aim.project(p, d, size)
                focus = pt.target(objects, pos)
            else:
                focus, pos = pt.side_hit(objects, p[8], d)
            if pos is not None:
                pt.ring(im, pos, focus)
            break
        if self.aim.sample is None:
            self.aim.cursor = None
        if self.aim.samples is not None:
            pos = np.int32(pt.TARGETS[len(self.aim.samples)] * size)
            cv.drawMarker(im, tuple(pos), WHITE, cv.MARKER_CROSS, 42, 3)
            cv.circle(im, tuple(pos), 23, GOLD, 2)
            tag(im, *pos + [22, 10], f"{len(self.aim.samples) + 1}/5  SPACE")
        for o in held:
            self.held.setdefault(o, now)
        self.held = {o: t for o, t in self.held.items() if o in held}
        grips = [o for o, t in self.held.items() if now - t > 0.14]
        self.scene.grips(grips)
        if grips:
            tag(
                im, 125, 44, "Holding?  " + " + ".join(o.name for o in grips), GOLD, INK
            )
        self.focus = focus or next(iter(grips), None)
        self.args.focus = None
        if self.focus:
            self.args.focus = self.focus.box
        elif hands and self.flags[2]:
            p = hands[0][0]
            self.args.focus = tuple(np.int32(np.r_[p.min(0), p.max(0)]))

    def analyze(self, im, frame, now):
        items = self.scene.visible
        if self.mask.result:
            _, (o, mask) = self.mask.result
            o.mask = mask
            self.mask.result = None
        if self.read.result:
            _, (o, (detail, text)) = self.read.result
            self.read.result = None
            if o is None or o in items:
                if o:
                    o.detail, o.evidence = detail, text
                self.message = f"{detail or 'Inspection'} / {text}"
        scan = self.flags[6]
        candidates = [o for o in items if o.label.lower() not in pt.IGNORE]
        if scan and self.focus is None and candidates:
            self.focus = min(candidates, key=lambda o: o.checked)
        if self.focus:
            obj = self.focus
            if now - obj.scanned > 0.35 and not self.mask.busy:
                box = obj.box
                self.mask.start(0.18, lambda: (obj, segment(frame, box)))
                if self.mask.busy:
                    obj.scanned = now
            if scan and now - obj.checked > 12 and len(obj.votes) >= 2 and not self.hot:
                self.inspect(obj)
        depth = None
        if self.flags[7]:
            self.depth.start(2 if self.hot else 0.65, self.model, "depth", frame)
            if self.depth.result and now - self.depth.result[0] < 3:
                depth = self.depth.result[1]
                h, w = im.shape[:2]
                view = cv.applyColorMap(
                    cv.resize(depth, (w // 6, h // 6)), cv.COLORMAP_TURBO
                )
                im[h - h // 6 - 140 : h - 140, w - w // 6 :] = view
        zone = None
        if self.flags[7] and len(self.desk) == 2:
            a, b = np.min(self.desk, axis=0)
            c, d = np.max(self.desk, axis=0)
            zone = (a, b, c, d)
            cv.rectangle(im, (a, b), (c, d), CYAN, 1)
        for o in items:
            x, y, r, b = o.box
            if o.mask is not None and (scan or self.flags[3]):
                contours = cv.findContours(
                    o.mask.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
                )[0]
                cv.polylines(
                    im,
                    [
                        np.int32(
                            c * ([r - x, b - y] / np.array(o.mask.shape[::-1])) + [x, y]
                        )
                        for c in contours
                    ],
                    True,
                    CYAN,
                    1,
                )
            if not (scan or self.flags[7]):
                continue
            h, w = im.shape[:2]
            cx, cy = int((x + r) / 2), int((y + b) / 2)
            info = f"#{o.id} {pt.region((0, 0, w, h), np.array([cx, cy]))}"
            if zone and pt.contains(zone, (cx, cy)):
                info = f"#{o.id} desk " + pt.region(zone, np.array([cx, cy]))
            if self.reference and o.id == self.reference[0]:
                info += f" distance ~{self.reference[1] / (r - x):.2f}x"
            if scan:
                rgb = cv.mean(frame[y:b:4, x:r:4])[:3][::-1]
                info += " #{:02x}{:02x}{:02x}".format(*tuple(map(int, rgb)))
                scale = self.args.px_cm
                info += (
                    f" {(r - x) / scale:.1f}x{(b - y) / scale:.1f}cm"
                    if scale
                    else f" {r - x}x{b - y}px"
                )
            if depth is not None:
                value = depth[
                    min(depth.shape[0] - 1, cy * depth.shape[0] // h),
                    min(depth.shape[1] - 1, cx * depth.shape[1] // w),
                ]
                info += f" near {value / 255:.0%}"
            tag(im, x, b, info, scale=0.4)

    def draw(self, frame, data, status, fps, stamp, now):
        self.frame = frame
        data = dict(data)
        if "hands" in data:
            data["hands"] = list(data["hands"])
        world = self.skeletons(frame, data, now)
        items = self.scene.update(data.get("objects", []), stamp)
        data["objects"] = [
            (o.box, o.name, None if o.detail else o.score) for o in items
        ]
        im = render(frame, data, status, fps)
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
            im, data.get("body", []), now, self.flags[4], self.flags[8], names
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
        if self.flags[8]:
            inventory(im, self.scene, now, self.focus)
            self.lab.hands(im, hands, world.get(0), now)
        h, w = im.shape[:2]
        if self.message:
            tag(im, 10, h - 96, self.message, INK, GOLD, 0.52)
        for i, label in enumerate(LABELS):
            active = self.flags[i]
            tag(
                im,
                8 + i * (w - 12) // 9,
                h - 64,
                f"{i + 1} {label}",
                MINT if active else INK,
                INK if active else WHITE,
                min(0.47, w / 1720),
            )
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
            [self.world, self.identity, self.depth, self.mask, self.read, self.update]
        ):
            if job.error:
                tag(im, 130, 80 + 25 * i, job.error, INK, GOLD)
        return im
