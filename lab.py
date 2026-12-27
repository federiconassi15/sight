"""Optional hand measurements, air input and desktop tools."""

import subprocess
from collections import Counter, deque

import cv2 as cv
import numpy as np

from overlay import CYAN, GOLD, INK, tag
from pointing import HOME
from vision import angle, distance, gesture


class Lab:
    def __init__(self):
        self.trail = deque(maxlen=32)
        self.lines = deque(maxlen=5000)
        self.mode = 0
        self.pinched = False
        self.last_snap = 0
        self.last_click = 0
        self.typed = ""
        self.current = None
        self.path = HOME / "gestures.npy"
        try:
            self.templates = list(np.load(self.path))
        except (ValueError, OSError):
            self.templates = []

    def record(self):
        if self.current is None:
            return "Show a hand first"
        self.templates.append(self.current)
        HOME.mkdir(parents=True, exist_ok=True)
        np.save(self.path, self.templates)
        return f"Recorded pose {len(self.templates)}"

    def hands(self, im, hands, world, now):
        h, w = im.shape[:2]
        self.current = None
        if not hands:
            self.pinched = False
            self.trail.clear()
            return
        p, s, _bits = hands[0]
        q = world if world is not None else p
        palm = max(5, distance(p[0], p[9]))
        tip = p[8]
        point = tuple(np.int32(tip))
        if min(s[4], s[8]) < 0.3:
            self.pinched = False
            return
        bend = np.array(
            [
                np.clip((180 - angle(q[i], q[i + 1], q[i + 3])) / 1.3, 0, 100)
                for i in [1, 5, 9, 13, 17]
            ]
        )
        self.current = bend
        pinch = distance(p[4], tip) / palm
        down = pinch < (0.36 if self.pinched else 0.22)
        click = down and not self.pinched and now - self.last_click > 0.32
        if click:
            self.last_click = now
        speed = 0
        mid = distance(p[4], p[12]) / palm
        if self.trail:
            prev, xy, gap = self.trail[-1]
            speed = distance(tip, xy) / max(0.01, now - prev)
            if gap < 0.26 and mid > 0.52 and now - prev < 0.12:
                self.last_snap = now
            if down and self.pinched and self.mode == 1 and distance(tip, xy) < palm:
                self.lines.append((tuple(np.int32(xy)), point))
        self.trail.append((now, tip, mid))
        self.pinched = down
        cv.polylines(im, [np.int32([a[1] for a in self.trail])], False, GOLD, 1)
        for a, b in self.lines:
            cv.line(im, a, b, CYAN, 3)
        info = ["pinch" if down else "", "snap?" if now - self.last_snap < 0.4 else ""]
        if self.templates:
            errors = np.abs(np.array(self.templates) - bend).mean(1)
            if min(errors) < 10:
                info.append(f"pose {errors.argmin() + 1}")
        if len(hands) == 2:
            moves = [
                {"Fist": "rock", "Open": "paper", "V": "scissors"}.get(
                    gesture(b), gesture(b)
                )
                for _, _, b in hands
            ]
            info.append(" + ".join(moves))
            if distance(hands[1][0][8], tip) < palm * 0.4:
                info.append("tips together")
        wrist = np.degrees(np.arctan2(*(p[9] - p[0])[::-1]))
        normal = ""
        if world is not None:
            n = np.cross(q[5] - q[0], q[17] - q[0])
            normal = f" palm Z {n[2] / max(1e-8, np.linalg.norm(n)):+.2f}"
        tag(
            im,
            10,
            h - 129,
            f"{['trail', 'ink', 'keyboard', 'mouse'][self.mode]} {' '.join(info)} bend% {' '.join(map(str, bend.astype(int)))} wrist {wrist:.0f}{normal} {speed:.0f}px/s",
        )
        if self.mode == 2:
            for i, k in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"):
                x, y = i % 9 * w // 9, h // 2 + i // 9 * 40
                hit = x <= tip[0] < x + w // 9 and y <= tip[1] < y + 40
                tag(im, x, y, k, GOLD if hit else INK, scale=0.7)
                if hit and click:
                    self.typed = (self.typed + k)[-36:]
            tag(im, 10, h // 2 - 32, "Input   " + self.typed)
        if self.mode == 3 and now - getattr(self, "moved", 0) > 0.045:
            self.moved = now
            if not hasattr(self, "screen"):
                try:
                    self.screen = np.fromstring(
                        subprocess.check_output(
                            ["xdotool", "getdisplaygeometry"], timeout=0.5
                        ),
                        sep=" ",
                    )
                    if self.screen.size != 2:
                        raise ValueError
                except (OSError, ValueError, subprocess.SubprocessError):
                    self.mode = 0
                    return
            pos = np.int32(np.clip(tip / [w, h], 0, 0.999) * self.screen)
            subprocess.Popen(
                ["xdotool", "mousemove", *map(str, pos)]
                + (["click", "1"] if click else [])
            )


def inventory(im, scene, now, focus):
    h, w = im.shape[:2]
    counts = Counter(o.name for o in scene.visible)
    tag(
        im, 10, 102, "Inventory   " + "   ".join(f"{k} x{v}" for k, v in counts.items())
    )
    for i, line in enumerate(list(scene.history)[-4:]):
        tag(im, 10, 130 + i * 24, line)
    if focus is not None:
        x, y, r, b = focus.box
        t = now * 0.8
        points = []
        for z in (-1, 1):
            for a, c in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
                dx = a * (r - x) / max(1, b - y)
                points.append(
                    (
                        int(
                            w
                            - 120
                            + 40
                            * (np.clip(dx, -2, 2) * np.cos(t) + 0.5 * z * np.sin(t))
                        ),
                        int(h - 210 + 40 * c + z * 9),
                    )
                )
    for i in range(8) if focus is not None else []:
        cv.line(im, points[i], points[i // 4 * 4 + (i + 1) % 4], CYAN, 1)
        cv.line(im, points[i], points[i ^ 4], CYAN, 1)
