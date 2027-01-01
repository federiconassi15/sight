"""Short-lived pointing targets and OpenCV foreground masks."""

from collections import defaultdict, deque
from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

from evidence import SURE, overlap
from vocabulary import PLAIN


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
    votes: deque = field(default_factory=lambda: deque(maxlen=20))
    mask: object = None
    scanned: float = -100
    velocity: object = None
    title: str | None = None  # The better name after a close look.
    faint: bool = False  # Only seen in a close look that nobody asked for.

    def predicted(self, stamp):
        """Box moved along its recent path, never by more than half its size."""
        if self.velocity is None or stamp <= self.seen:
            return self.box
        x, y, r, b = self.box
        reach = np.array([r - x, b - y]) * 0.5
        step = np.clip(self.velocity * (stamp - self.seen), -reach, reach)
        dx, dy = np.rint(step).astype(int)
        return (int(x + dx), int(y + dy), int(r + dx), int(b + dy))

    @property
    def name(self):
        if self.title:
            return self.title
        if self.label.lower() in {"gadget", "device", "thing", "object", "equipment"}:
            return "unidentified"
        if self.score < 0.40 or (
            self.label.lower() in {"boxing glove", "firecracker"} and self.score < 0.78
        ):
            return PLAIN.get(self.label, self.label) + "?"
        return PLAIN.get(self.label, self.label)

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

    def match(self, rows, stamp):
        """Pair boxes and tracks best first, so neighbours cannot steal an ID."""
        pairs = []
        for i, (box, label, score) in enumerate(rows):
            size = np.array([box[2] - box[0], box[3] - box[1]], float)
            center = np.array([box[0] + box[2], box[1] + box[3]]) / 2
            for o in self.tracks:
                if not 0 <= stamp - o.seen < 0.7:
                    continue
                guess = o.predicted(stamp)
                iou = max(overlap(guess, box), overlap(o.box, box))
                same = label == o.label
                quality = iou + 0.15 * same
                if iou <= (0.2 if same else 0.34):
                    # A quick move can leave no overlap. Accept a near twin instead.
                    old = np.array([guess[2] - guess[0], guess[3] - guess[1]], float)
                    offset = (
                        center
                        - np.array([guess[0] + guess[2], guess[1] + guess[3]]) / 2
                    )
                    if (
                        not same
                        or np.any(np.abs(offset) > 0.8 * np.maximum(size, old))
                        or np.max(np.abs(np.log(size / np.maximum(old, 1)))) > 0.35
                    ):
                        continue
                    quality = 0.1
                pairs.append((quality, i, o))
        matches, taken = {}, set()
        for _, i, o in sorted(pairs, key=lambda v: -v[0]):
            if i not in matches and o.id not in taken:
                matches[i] = o
                taken.add(o.id)
        return matches

    def update(self, rows, stamp, faint=()):
        if stamp == self.last:
            return self.visible
        self.last = stamp
        rows = [r for r in rows if r[0][2] > r[0][0] and r[0][3] > r[0][1]]
        matches = self.match(rows, stamp)
        matched = {o.id for o in matches.values()}
        available = [o for o in self.tracks if o.id not in matched]
        self.visible = []
        for i, (box, label, score) in enumerate(rows):
            o = matches.get(i)
            if o is None and score < SURE:
                continue
            if o is not None:
                if (
                    overlap(box, o.box) < 0.75
                    or stamp - getattr(o, "scanned", -1) > 0.65
                ):
                    o.mask = None
                dt = stamp - o.seen
                if dt > 0:
                    move = np.array(
                        [
                            box[0] + box[2] - o.box[0] - o.box[2],
                            box[1] + box[3] - o.box[1] - o.box[3],
                        ]
                    ) / (2 * dt)
                    o.velocity = (
                        move if o.velocity is None else 0.5 * o.velocity + 0.5 * move
                    )
                o.box, o.seen = box, stamp
            else:
                self.serial += 1
                o = Item(self.serial, box, label, score, stamp)

            o.votes.append((label, score))
            votes = defaultdict(float)
            for age, (word, conf) in enumerate(reversed(o.votes)):
                votes[word] += conf**2 * 0.88**age
            winner = max(votes, key=votes.get)
            # Similar words take turns for some things. Change only with a clear lead.
            if votes[winner] < 1.3 * votes.get(o.label, 0):
                winner = o.label
            o.label = winner
            o.score = max(v for k, v in o.votes if k == winner)
            o.faint = any(overlap(box, known) > 0.6 for known in faint)
            self.visible.append(o)
        self.tracks = self.visible.copy()
        for o in available:
            if stamp - o.seen < 0.7:
                self.tracks.append(o)
                # Bridge brief misses of an established object instead of flickering.
                if (
                    stamp - o.seen < 0.3
                    and len(o.votes) >= 3
                    and all(overlap(o.box, v.box) < 0.5 for v in self.visible)
                ):
                    self.visible.append(o)
        return self.visible
