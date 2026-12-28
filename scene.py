"""Short-lived pointing targets and OpenCV foreground masks."""

from collections import defaultdict, deque
from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

from tracking import overlap


def segment(frame, box):
    x, y, r, b = box
    if min(r - x, b - y) < 15:
        return None
    # Use context outside the proposal as definite background.
    h, w = frame.shape[:2]
    a, t, c, d = (
        max(0, x - (r - x) // 7),
        max(0, y - (b - y) // 7),
        min(w, r + (r - x) // 7),
        min(h, b + (b - y) // 7),
    )
    img = cv.resize(frame[t:d, a:c], (112, 112))
    i, j = (
        max(1, round((x - a) * 112 / (c - a))),
        max(1, round((y - t) * 112 / (d - t))),
    )
    k, l = (
        min(111, round((r - a) * 112 / (c - a))),
        min(111, round((b - t) * 112 / (d - t))),
    )
    mask = np.zeros((112, 112), np.uint8)
    cv.grabCut(img, mask, (i, j, k - i, l - j), None, None, 2, cv.GC_INIT_WITH_RECT)
    fg = mask[j:l, i:k] % 2
    return fg.astype(bool) if 0.15 < fg.mean() < 0.985 else None


@dataclass(eq=False)
class Item:
    id: int
    box: tuple
    label: str
    score: float
    seen: float
    votes: deque = field(default_factory=lambda: deque(maxlen=6))
    mask: object = None
    scanned: float = -100

    @property
    def name(self):
        if self.label.lower() in {"gadget", "device", "thing", "object", "equipment"}:
            return "unidentified"
        if self.score < 0.47 or (
            self.label.lower() in {"boxing glove", "firecracker"} and self.score < 0.78
        ):
            return "uncertain"
        return self.label

    def on_surface(self, pt):
        if self.mask is None:
            return True
        x, y, r, b = self.box
        h, w = self.mask.shape
        return bool(
            self.mask[int((pt[1] - y) * h / (b - y)), int((pt[0] - x) * w / (r - x))]
        )


class Scene:
    def __init__(self):
        self.tracks = []
        self.serial = 0

        self.last = None
        self.visible = []

    def update(self, rows, stamp):
        if stamp == self.last:
            return self.visible
        self.last = stamp
        available = self.tracks.copy()
        self.visible = []
        for box, label, score in rows:
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            old = max(available, key=lambda o: overlap(o.box, box), default=None)
            if (
                old is not None
                and overlap(old.box, box) > 0.34
                and 0 <= stamp - old.seen < 0.7
            ):
                o = old
                available.remove(o)
                if (
                    overlap(box, o.box) < 0.75
                    or stamp - getattr(o, "scanned", -1) > 0.65
                ):
                    o.mask = None
                o.box, o.seen = box, stamp
            else:
                self.serial += 1
                o = Item(self.serial, box, label, score, stamp)

            o.votes.append((label, score))
            votes = defaultdict(float)
            for word, conf in o.votes:
                votes[word] += conf**2
            winner = max(votes, key=votes.get)
            o.label = winner
            o.score = max(v for k, v in o.votes if k == winner)
            self.visible.append(o)
        self.tracks = self.visible.copy()
        for o in available:
            if stamp - o.seen < 0.7:
                self.tracks.append(o)
        return self.visible
