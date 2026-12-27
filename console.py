"""Live OpenCV controls. Inference jobs never write into the display image."""

import shutil
from collections import deque
from time import monotonic

import cv2 as cv
import numpy as np

import extras
import people
import pointing as pt
from display import FOOT, LABELS, boxes, panel, relative
from lab import Lab, inventory
from overlay import CYAN, GOLD, INK, WHITE, render, tag
from reader import TextView
from runtime import Job, pull
from scene import Scene, inspect_crop, segment
from vision import distance, gesture


class Console:
    def __init__(self, args):
        self.args = args
        self.flags = [True] * 4 + [False] * 5
        self.limit = 3
        self.help = False
        self.tool = 0
        self.pin = None
        self.aiming = False
        self.caption = ""
        self.note = ""
        self.changed = 0
        self.aim = pt.Aim()
        self.aim_only = self.aim.matrix is not None
        self.scene = Scene()
        self.bodies = people.Bodies()
        self.gallery = people.Gallery()
        self.lab = Lab()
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
            if manual:
                self.message = "Scan in progress"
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
        if self.reader.image is not None:
            self.reader.click(event, x, y, *_)
            return
        if (
            event not in (cv.EVENT_LBUTTONDOWN, cv.EVENT_RBUTTONDOWN)
            or self.frame is None
        ):
            return
        _h, w = self.frame.shape[:2]
        if y >= _h:
            if y >= _h + 30 and y < _h + FOOT:
                self.key(49 + min(8, ((x + 1) * 9 - 1) // w))
            elif x > w - 105:
                self.key(ord("h"))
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
        elif event == cv.EVENT_RBUTTONDOWN:
            self.pin = None
            self.message = "Target released"
        else:
            self.message = "No box here. Use I to read the whole image."

    def key(self, key):
        if self.reader.image is not None:
            self.reader.key(key)
            return
        if key == ord("o"):
            self.help = False
            self.reader.toggle(self.frame)
            return
        now = monotonic()
        if key == ord("h"):
            self.help = not self.help
        if key == ord("v"):
            self.aim_only = not self.aim_only
            self.message = "Screen only" if self.aim_only else "Screen and sideways"
        if key == ord("b"):
            self.limit = {3: 0, 0: 8, 8: 3}[self.limit]
            self.message = f"Object limit {self.limit}" if self.limit else "Focus only"
        if key == ord("t"):
            self.flags[8] = True
            self.tool = (self.tool + 1) % 3
            self.lab.mode = 0
            self.message = ["Gestures", "Body metrics", "Inventory"][self.tool]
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
            if i in (0, 3):
                self.aim.samples = None
                self.aim.cursor = None

                self.directions.clear()
            if i in (1, 5):
                self.enroll = self.identity.result = None
            if i == 2:
                self.pin = self.focus = None
                self.scene = Scene()
                self.reference = None
            if i in (0, 8):
                self.lab.mode = 0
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
            self.flags[0] = self.flags[3] = True
            self.aim.start()
            self.message = (
                "Aim at marker, SPACE to sample / P cancels"
                if self.aim.samples is not None
                else ""
            )
        if key == 32 and self.aim.samples is not None:
            self.message = self.aim.save()
            if self.message == "Aim calibrated":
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
        if key == ord("g") and self.flags[8]:
            self.message = self.lab.record()
        if key in b"akm" and self.flags[8]:
            self.tool = 0
            mode = b"akm".index(key) + 1
            if mode == 3 and not shutil.which("xdotool"):
                self.message = "Mouse needs xdotool"
            else:
                self.lab.mode = 0 if self.lab.mode == mode else mode
        if key == ord("c"):
            self.pin = None
            self.lab.lines.clear()
            self.lab.typed = ""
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
            and min(s[4], s[8]) > 0.25
            and (o := pt.holding(grip_candidates, p, bits))
        }
        focus = None
        self.aim.sample = None
        for i, (p, s, bits) in enumerate(hands):
            if gesture(bits) != "Pointing" and not (
                self.aim.samples is not None and i in world
            ):
                continue
            if not self.flags[3]:
                continue
            self.aiming = True
            if i not in world:
                self.caption = "Show wrist and index finger clearly"
                continue
            xyz = world[i]
            d = pt.ray(xyz)
            if (
                self.last_wrist is None
                or distance(self.last_wrist, p[0]) > 90
                or now - self.last_ray > 0.22
            ):
                self.directions.clear()
                self.aim.cursor = None
            self.last_wrist, self.last_ray = p[0], now
            self.directions.append(d)
            d = pt.unit(np.mean(self.directions, axis=0))
            pt.arrow(im, p[8], d)
            if (
                self.aim_only
                or d[2] < -0.27
                or self.aim.samples is not None
                or (self.aim.matrix is not None and d[2] < 0)
            ):
                pos = self.aim.project(p, d, size)
                focus = pt.target(objects, pos, self.focus)
            else:
                ahead = [
                    o
                    for o in objects
                    if not any(pt.contains(o.box, p[k]) for k in (0, 5, 8, 9, 17))
                ]
                focus, pos = pt.side_hit(ahead, p[8], d)
            if self.aim.samples is not None:
                focus = None
            if pos is not None and self.aim.samples is None:
                pt.ring(im, np.clip(pos, [0, 0], size - 1), focus)
            if self.aim.matrix is None and d[2] < -0.27:
                self.caption = "P calibrates screen pointing"
            break
        if self.aim.sample is None:
            self.aim.cursor = None
            self.aim.buffer.clear()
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
        if self.mask.result:
            _, (o, mask) = self.mask.result
            o.mask = mask
            self.mask.result = None
        if self.read.result:
            _, (o, (detail, text)) = self.read.result
            self.read.result = None
            if o in items:
                o.detail, o.evidence = detail, text
            if o is None or self.focus is o:
                self.message = f"{detail or 'Scan'} / {text}"
        scan = self.flags[6]
        if self.read.busy:
            self.caption = "Reading product markings..."
        if self.focus:
            obj = self.focus
            if self.aiming and now - obj.scanned > 0.45 and not self.mask.busy:
                box = obj.box
                self.mask.start(0.18, lambda: (obj, segment(frame, box)))
                if self.mask.busy:
                    obj.scanned = now
            if (
                scan
                and now - obj.checked > 7
                and len(obj.votes) >= 3
                and not self.hot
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
        if "hands" in data:
            data["hands"] = list(data["hands"])

        items = self.scene.update(data.get("objects", []), stamp)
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
            if self.tool == 0:
                self.lab.hands(im, hands, world.get(0), now)
        _h, w = im.shape[:2]
        cv.rectangle(im, (w - 124, 83), (w - 6, 116), INK, -1)
        cv.rectangle(im, (w - 124, 83), (w - 6, 116), CYAN, 1)
        tag(im, w - 119, 88, "O READ TEXT", INK, CYAN, 0.48)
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
            [self.identity, self.depth, self.mask, self.read, self.update]
        ):
            if job.error:
                tag(im, 130, 80 + 25 * i, job.error, INK, GOLD)
        if self.note != self.message:
            self.changed = now
            self.note = self.message
        info = self.message if self.message and now - self.changed < 4 else self.caption
        if self.aim.samples is not None:
            info = "Point at cross, hold steady and press Space. P cancels."
            if (
                self.message.startswith(("Hold steady", "Point with"))
                and now - self.changed < 2
            ):
                info = self.message
        if "ERROR" in status:
            info = status
        return panel(im, self.flags, info or status, self.help)
