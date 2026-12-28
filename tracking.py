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
        self.boxes = []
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
        if self.limit == 3 and gray is not None:
            # Body crops live only in this worker. Refresh neural joints on
            # every update rather than propagating hands/face with optical flow.
            if (
                self.gray is None
                or not len(self.boxes)
                or self.steps >= 3
                or now - self.last > 0.17
                or self.gray.shape != gray.shape
            ):
                self.boxes = self.model.det_model(frame)[: self.limit]
                self.steps = 0
                self.last = now
            self.gray = gray
            self.steps += 1
            self.poses = (
                list(zip(*self.model.pose_model(frame, bboxes=self.boxes)))
                if len(self.boxes)
                else []
            )
            self.poses = [
                (p, np.clip(s / 6 if np.max(s) > 2 else s, 0, 1)) for p, s in self.poses
            ]
            # A large hand can trigger a person proposal with only a wrist and
            # elbow. Require evidence outside the arms before emitting a body.
            self.poses = [
                (p, s)
                for p, s in self.poses
                if np.isfinite(p).all()
                and (
                    np.sum(s[:7] > 0.35) >= 3
                    or np.sum(s[[5, 6, 11, 12, 13, 14]] > 0.35) >= 3
                )
            ]
            if not self.poses or any(np.sum(s[:17] > 0.35) < 5 for _, s in self.poses):
                self.steps = 3
            return self.poses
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
                # Do not let one bad flow vector enlarge the next neural crop.
                if not good.all():
                    moved[~good] = p[~good] + np.median(moved[good] - p[good], axis=0)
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


class SteadyBody:
    """Give bodies lasting IDs and remove joint jitter without adding visible lag."""

    def __init__(self, predict):
        self.predict = predict
        self.tracks = []

    def __call__(self, frame):
        poses = self.predict(frame)
        now = monotonic()
        self.tracks = [t for t in self.tracks if now - t["seen"] < 0.5]
        free = self.tracks.copy()
        result = []
        for p, s in poses:
            torso = p[5:13][s[5:13] > 0.35]
            size = max(20.0, float(np.ptp(torso, axis=0).max()) if len(torso) else 0.0)

            def gap(t, p=p, s=s, size=size):
                both = (s[:17] > 0.35) & (t["s"][:17] > 0.35)
                if both.sum() < 3:
                    return np.inf
                d = np.linalg.norm(p[:17][both] - t["raw"][:17][both], axis=1)
                return float(np.median(d)) / size

            track = min(free, key=gap, default=None)
            if track is None or gap(track) > 0.8:
                track = {"p": p, "v": np.zeros_like(p, float), "seen": None}
                self.tracks.append(track)
            else:
                free = [t for t in free if t is not track]
            if track["seen"] is not None and now > track["seen"]:
                # Vectorized One Euro filter in units of body size.
                dt = now - track["seen"]
                rate = 1 / (1 + 1 / (2 * np.pi * 1.5 * dt))
                speed = (p - track["raw"]) / dt / size
                track["v"] += rate * (speed - track["v"])
                cutoff = 2.5 + 8 * np.abs(track["v"])
                alpha = 1 / (1 + 1 / (2 * np.pi * cutoff * dt))
                fresh = (track["s"] <= 0.32) & (s > 0.32)
                alpha[fresh] = 1
                smooth = track["p"] + alpha * (p - track["p"])
            else:
                smooth = p
            track.update(p=smooth, raw=p, s=s, seen=now)
            result.append((smooth, s))
        return result


def overlap(a, b):
    x, y, r, d = a
    u, v, w, h = b
    intersection = max(0, min(r, w) - max(x, u)) * max(0, min(d, h) - max(y, v))
    return intersection / max(1, (r - x) * (d - y) + (w - u) * (h - v) - intersection)


SURE = 0.35  # Shown and allowed to start a track.
KEEP = 0.18  # Only allowed to continue one.


def clean(boxes):
    result = []
    for box, label, score in sorted(boxes, key=lambda row: -row[2]):
        if label.lower() in {
            "fashion model",
            "fashion girl",
            "brunette",
            "blond",
            "human",
            "gesture",
            "human face",
            "human body",
            "photography",
            "portrait",
            "product",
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
        if any(overlap(box, b) > 0.72 for b, _, _ in result):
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


def rescan(frame, focus, predict, base):
    """Run the same detector on the original pixels around the hand or selected box."""
    h, w = frame.shape[:2]
    x, y, r, b = focus
    width = max(144, max(r - x, b - y) * 1.75)
    a, t = max(0, int((x + r - width) / 2)), max(0, int((y + b - width) / 2))
    c, d = min(w, int((x + r + width) / 2)), min(h, int((y + b + width) / 2))
    if min(c - a, d - t) < 60 or (c - a) * (d - t) > h * w * 0.62:
        return base
    found = list(base)
    for (i, j, k, l), word, conf in clean(predict(frame[t:d, a:c])):
        if (
            word.lower()
            in {
                "person",
                "hand",
                "face",
                "gadget",
                "thing",
                "object",
                "human hand",
                "device",
            }
            or conf < 0.45
        ):
            continue
        box = (i + a, j + t, k + a, l + t)
        if (k - i) * (l - j) > 0.91 * (c - a) * (d - t):
            continue
        old = max(found, key=lambda row: overlap(row[0], box), default=None)
        if old is not None and overlap(old[0], box) > 0.48:
            if (
                old[1].lower() in {"gadget", "thing", "object", "device", "equipment"}
                or conf > old[2]
            ):
                found.remove(old)
            else:
                continue
        found.append((box, word, conf))
    return found


def looks_same(before, after, box):
    """Whether the picture inside a box has stayed as it was."""
    x, y, r, b = (int(v) for v in box)
    old, new = before[y:b, x:r], after[y:b, x:r]
    if old.shape != new.shape or min(old.shape[:2]) < 4:
        return False
    old, new = (cv.resize(v, (16, 16), interpolation=cv.INTER_AREA) for v in (old, new))
    return float(np.mean(cv.absdiff(old, new))) < 9


class Objects:
    def __init__(self, predict, args):
        self.close = (0, None, [])
        self.args = args
        self.key = None
        self.last = 0
        self.reused = False
        self.predict = predict
        self.previous = []
        self.zoom = 0

    def __call__(self, frame):
        small = cv.resize(frame, (160, 96), interpolation=cv.INTER_LINEAR)
        detail = getattr(self.args, "detail", False)
        self.reused = False
        focus = getattr(self.args, "focus", None)
        zoom = (
            focus is not None
            and monotonic() > self.zoom
            and not getattr(self.args, "hot", False)
        )
        if (
            not zoom
            and self.key is not None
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
        detected = self.predict(frame)
        if zoom:
            wide = detected
            detected = rescan(
                frame, focus, getattr(self.predict, "primary", self.predict), wide
            )
            fresh = [row for row in detected if row not in wide]
            self.close = (monotonic(), frame, fresh)
            self.zoom = monotonic() + getattr(self.args, "focus_every", 0.62)
        elif monotonic() - self.close[0] < 1.6:
            # Things only seen up close stay while the picture there is unchanged.
            detected = list(detected) + [
                row
                for row in self.close[2]
                if all(overlap(row[0], other[0]) < 0.45 for other in detected)
                and looks_same(self.close[1], frame, row[0])
            ]
        for box, label, score in clean(detected):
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
