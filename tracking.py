"""Short optical-flow updates between neural keyframes."""

from time import monotonic

import cv2 as cv
import numpy as np


def follow(previous, gray, points):
    points = np.asarray(points, np.float32)
    moved, ok, err = cv.calcOpticalFlowPyrLK(
        previous, gray, points, None, winSize=(17, 17), maxLevel=2
    )
    if moved is None:
        return None
    back, valid, _ = cv.calcOpticalFlowPyrLK(
        gray, previous, moved, None, winSize=(17, 17), maxLevel=2
    )
    if back is None:
        return None
    good = (
        (ok.ravel() > 0)
        & (valid.ravel() > 0)
        & (err.ravel() < 22)
        & (np.linalg.norm(back - points, axis=1) < 2)
    )
    return moved, good


class TrackedPose:
    def __init__(self, model, limit):
        self.model = model
        self.limit = limit
        self.gray = None
        self.poses = []
        self.steps = 0
        self.last = 0

    def __call__(self, frame):
        now = monotonic()
        gray = (
            cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            if isinstance(frame, np.ndarray)
            else None
        )
        updated = []
        if (
            self.gray is not None
            and gray.shape == self.gray.shape
            and self.steps < 3
            and now - self.last < 0.22
        ):
            for p, s in self.poses:
                tracked = follow(self.gray, gray, p)
                if tracked is None:
                    break
                moved, good = tracked
                visible = s > 0.32
                if visible.sum() < 5 or good[visible].mean() < 0.8:
                    break
                if len(s) == 21 and not good[[0, 4, 8, 12, 16, 20]].all():
                    break
                updated.append((moved, s * good))
        if not updated or len(updated) != len(self.poses):
            boxes = self.model.det_model(frame)
            updated = (
                list(zip(*self.model.pose_model(frame, bboxes=boxes[: self.limit])))
                if len(boxes)
                else []
            )
            self.last = monotonic()
            self.steps = 0
        else:
            self.steps += 1
        self.gray = gray
        self.poses = updated
        return updated


def overlap(a, b):
    x, y, r, d = a
    u, v, w, h = b
    intersection = max(0, min(r, w) - max(x, u)) * max(0, min(d, h) - max(y, v))
    return intersection / max(1, (r - x) * (d - y) + (w - u) * (h - v) - intersection)


def clean(boxes):
    result = []
    for box, label, score in sorted(boxes, key=lambda row: -row[2]):
        if label in {
            "squeeze",
            "darkness",
            "sew",
            "applause",
            "lightness",
            "night sky",
            "indoors",
            "outdoors",
            "daytime",
            "close-up",
        }:
            continue
        if any(overlap(box, b) > 0.82 for b, _, _ in result):
            continue
        result.append((box, label, score))
    return result


def shift_boxes(before, after, boxes):
    """Update boxes with coherent local motion. Reject cuts and deformations."""
    updated = []
    h, w = after.shape
    for (x, y, r, d), label, score in boxes:
        if min(r - x, d - y) < 18:
            return None
        points = np.array(
            [
                (a, b)
                for a in np.linspace(x, r, 5)[1:4]
                for b in np.linspace(y, d, 5)[1:4]
            ],
            np.float32,
        )
        tracked = follow(before, after, points)
        if tracked is None:
            return None
        moved, good = tracked
        if good.sum() < 5:
            return None
        shifts = (moved - points)[good]
        delta = np.median(shifts, axis=0)
        if np.max(np.linalg.norm(shifts - delta, axis=1)) > 5:
            return None
        dx, dy = map(int, np.rint(delta))
        if abs(dx) > min(90, (r - x) * 0.35) or abs(dy) > min(90, (d - y) * 0.35):
            return None
        updated.append(
            (
                (max(0, x + dx), max(0, y + dy), min(w, r + dx), min(h, d + dy)),
                label,
                score,
            )
        )
    return updated


class Objects:
    def __init__(self, predict, args):
        self.args = args
        self.key = None
        self.last = 0
        self.reused = False
        self.predict = predict
        self.previous = []

    def __call__(self, frame):
        small = cv.resize(frame, (160, 96), interpolation=cv.INTER_LINEAR)
        detail = getattr(self.args, "detail", False)
        self.reused = False
        if (
            self.key is not None
            and detail == self.detail
            and monotonic() - self.last < 0.38
        ):
            delta = cv.absdiff(small, self.key)
            if np.mean(delta) < 3 and np.count_nonzero(delta > 25) < 40:
                self.reused = True
                return self.previous
            if (
                self.previous
                and self.steps < 2
                and not detail
                and frame.shape == self.ref.shape
            ):
                shifted = shift_boxes(
                    cv.cvtColor(self.ref, cv.COLOR_BGR2GRAY),
                    cv.cvtColor(frame, cv.COLOR_BGR2GRAY),
                    self.previous,
                )
                if shifted is not None:
                    self.reused = True
                    self.steps += 1
                    return shifted
        self.steps = 0
        self.ref = frame
        self.key = small
        self.detail = detail
        out = []
        for box, label, score in clean(self.predict(frame)):
            old = max(
                (b for b in self.previous if b[1] == label),
                key=lambda b: overlap(b[0], box),
                default=None,
            )
            if old and overlap(old[0], box) > 0.65:
                box = tuple(round(0.7 * a + 0.3 * b) for a, b in zip(box, old[0]))
            out.append((box, label, score))
        self.last = monotonic()
        self.previous = out
        return out
