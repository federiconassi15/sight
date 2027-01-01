"""Short optical-flow updates between neural keyframes."""

from time import monotonic

import cv2 as cv
import numpy as np

import evidence
import sharp
from evidence import overlap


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


SURE, KEEP = evidence.SURE, evidence.KEEP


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


VAGUE = {"gadget", "thing", "object", "device", "equipment"}
# Close looks that together cover the picture. Each is enlarged for the detectors, so the
# smaller they are the smaller the things they find, and the longer a round takes.
COLUMNS, ROWS = 5, 3
TILE = 0.25, 0.4  # Share of the width and height seen in one of them.
REMEMBER = 60  # Seconds a small find stays while the picture there is unchanged.
RECENT = 12  # The same for the careful detectors.


def merge(found, row, sure=0.0):
    """Add a close-up result unless the same thing is known at least as well."""
    box, _, conf = row
    old = max(found, key=lambda other: overlap(other[0], box), default=None)
    if old is not None and overlap(old[0], box) > 0.48:
        if old[1].lower() not in VAGUE and conf <= old[2] + sure:
            return False
        found.remove(old)
    found.append(row)
    return True


def closeup(frame, crop, predict, full=None):
    """Things the detector finds in one part of the picture at full resolution."""
    if full is not None and full is not frame:
        # The camera saw more than the picture everything else runs on.
        share = full.shape[1] / frame.shape[1]
        rows = closeup(full, sharp.grown(crop, share), predict)
        return [(sharp.grown(box, 1 / share), word, conf) for box, word, conf in rows]
    h, w = frame.shape[:2]
    a, t, c, d = crop
    rows = []
    for (i, j, k, l), word, conf in clean(predict(frame[t:d, a:c])):
        if word.lower() in VAGUE | {"person", "hand", "face", "human hand"}:
            continue
        if conf < 0.3 or (k - i) * (l - j) > 0.91 * (c - a) * (d - t):
            continue
        # Things cut off by the crop have a wrong shape and often a wrong name.
        if (
            (i < 4 and a > 0)
            or (j < 4 and t > 0)
            or (k > c - a - 4 and c < w)
            or (l > d - t - 4 and d < h)
        ):
            continue
        rows.append(((i + a, j + t, k + a, l + t), word, conf))
    return rows


def cut(box, crop, shape):
    """Whether a part of the picture shows this box incompletely."""
    h, w = shape[:2]
    return (
        (box[0] < crop[0] + 4 and crop[0] > 0)
        or (box[1] < crop[1] + 4 and crop[1] > 0)
        or (box[2] > crop[2] - 4 and crop[2] < w)
        or (box[3] > crop[3] - 4 and crop[3] < h)
    )


def around(focus, shape):
    """Crop around the hand or selected box, None when a closer look is pointless."""
    h, w = shape[:2]
    x, y, r, b = focus
    width = max(144, max(r - x, b - y) * 1.75)
    a, t = max(0, int((x + r - width) / 2)), max(0, int((y + b - width) / 2))
    c, d = min(w, int((x + r + width) / 2)), min(h, int((y + b + width) / 2))
    if min(c - a, d - t) < 60 or (c - a) * (d - t) > h * w * 0.62:
        return None
    return a, t, c, d


def small_thing(box, shape):
    """Whether something is small enough to be missed in the whole picture."""
    return max(box[2] - box[0], box[3] - box[1]) < 0.2 * shape[1]


def corner(turn, shape):
    """One of the overlapping parts that together cover the picture."""
    h, w = shape[:2]
    # Steps of 7 jump around the picture and still reach all of the parts.
    part = turn * 7 % (COLUMNS * ROWS)
    x, y = part % COLUMNS / (COLUMNS - 1), part // COLUMNS / (ROWS - 1)
    a, t = int(x * (1 - TILE[0]) * w), int(y * (1 - TILE[1]) * h)
    return a, t, min(w, a + int(TILE[0] * w) + 1), min(h, t + int(TILE[1] * h) + 1)


def quarter(turn, shape):
    """One of four larger parts, for the careful detectors."""
    h, w = shape[:2]
    x, y = ((0, 0), (1, 1), (1, 0), (0, 1))[turn % 4]
    a, t = int(x * 0.42 * w), int(y * 0.42 * h)
    return a, t, min(w, a + int(0.58 * w) + 1), min(h, t + int(0.58 * h) + 1)


def stamp_of(frame, box):
    """A tiny copy of what is inside a box, or None when it is too small."""
    x, y, r, b = (max(0, int(v)) for v in box)
    part = frame[y:b, x:r]
    if min(part.shape[:2]) < 4:
        return None
    return part.shape, cv.resize(part, (16, 16), interpolation=cv.INTER_AREA)


def looks_same(before, after):
    """Whether two such copies show the same."""
    if before is None or after is None or before[0] != after[0]:
        return False
    return float(np.mean(cv.absdiff(before[1], after[1]))) < 9


def shrink(frame):
    h, w = frame.shape[:2]
    return cv.resize(
        frame, (max(1, w // 4), max(1, h // 4)), interpolation=cv.INTER_AREA
    )


class Change:
    """How much the picture changed inside any box since an earlier one."""

    def __init__(self, before, after):
        change = cv.absdiff(before, after)
        self.sums = cv.integral(cv.transform(change, np.full((1, 3), 1 / 3)))

    def __call__(self, box):
        h, w = self.sums.shape
        x, y = min(w - 2, int(box[0]) // 4), min(h - 2, int(box[1]) // 4)
        r, b = min(w - 1, -(-int(box[2]) // 4)), min(h - 1, -(-int(box[3]) // 4))
        r, b = max(x + 1, r), max(y + 1, b)
        s = self.sums.item
        return (s(b, r) - s(y, r) - s(b, x) + s(y, x)) / ((r - x) * (b - y))


class Objects:
    def __init__(self, predict, args, names=None):
        self.looks = {}  # The last careful look at each part of the picture.
        self.names = names
        self.votes = {}
        # Time, tiny picture, row and whether somebody pointed there, of things only
        # seen up close.
        self.close = []
        self.faint = []  # Boxes that nobody pointed at and the whole picture misses.
        self.sweep = None
        self.turn = 0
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
        if self.sweep is None:
            self.sweep = monotonic() + 0.7
        cool = not getattr(self.args, "hot", False)
        zoom = cool and focus is not None and monotonic() > self.zoom
        # Otherwise small things are looked for in one part of the picture at a time.
        sweep = cool and not zoom and monotonic() > self.sweep
        if (
            not zoom
            and not sweep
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
        if getattr(self.predict, "careful", None):
            detected = self.joined(frame, focus if zoom else None, sweep)
        else:
            detected = self.simple(frame, focus if zoom else None, sweep)
        if self.names is not None:
            detected = self.names(frame, detected, focus, self.votes)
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

    def simple(self, frame, focus, sweep):
        """Rows of the fast detectors, with small things found in close looks."""
        full, _ = sharp.detail(self.args, frame)
        detected = list(self.predict(frame))
        zoom = focus is not None
        crop = around(focus, frame.shape) if zoom else None
        if sweep:
            crop = corner(self.turn, frame.shape)
            self.turn += 1
        now = monotonic()
        fresh = []
        if crop is not None:
            fresh = [
                row
                for row in closeup(
                    frame, crop, getattr(self.predict, "both", self.predict), full
                )
                if (zoom or small_thing(row[0], frame.shape))
                and row[2] > 0.45
                or any(overlap(row[0], old[2][0]) > 0.5 for old in self.close)
            ]
        sure = [old[2][0] for old in self.close if old[3]]
        took = monotonic() - now
        now += took
        if zoom:
            self.zoom = now + getattr(self.args, "focus_every", 0.62)
        if zoom or sweep:
            # The first round is quicker, to know the room soon.
            first = self.turn < COLUMNS * ROWS
            self.sweep = now + (0.35 + 3 * took if first else 0.7 + 5 * took)
        a, t, c, d = crop or (0, 0, 0, 0)
        self.close = [
            (stamp, known, row, asked)
            for stamp, known, row, asked in self.close
            if now - stamp < REMEMBER
            and not (  # Looked at again just now.
                row[0][0] >= a and row[0][1] >= t and row[0][2] <= c and row[0][3] <= d
            )
            and looks_same(known, stamp_of(frame, row[0]))
        ] + [
            (
                now,
                stamp_of(frame, row[0]),
                row,
                zoom or any(overlap(row[0], box) > 0.5 for box in sure),
            )
            for row in fresh
        ]
        self.faint = []
        for _, _, row, asked in self.close:
            # The whole picture names what it sees clearly. Close looks add the rest.
            alone = all(overlap(row[0], other[0]) <= 0.48 for other in detected)
            if merge(detected, row, 0.25) and alone and not asked:
                self.faint.append(row[0])
        self.args.faint = self.faint
        return detected

    def joined(self, frame, focus, sweep):
        """Every look of the last seconds weighed together, see evidence.py."""
        h, w = frame.shape[:2]
        now, small = monotonic(), shrink(frame)
        rows = [
            (box, word, score, evidence.FAST, everyday)
            for box, word, score, everyday in self.predict.look(frame)
        ]
        crop = around(focus, frame.shape) if focus is not None else None
        spot = "focus"
        if sweep:
            spot = self.turn % 5
            self.turn += 1
            crop = quarter(spot - 1, frame.shape) if spot else (0, 0, w, h)
        if crop is not None:
            took = monotonic()
            a, t, c, d = crop
            found = [
                ((i + a, j + t, k + a, l + t), word, score, everyday)
                for (i, j, k, l), word, score, everyday in self.predict.careful(
                    frame[t:d, a:c]
                )
            ]
            kind = evidence.PART if spot else evidence.WHOLE
            self.looks[spot] = (now, small, crop, kind, found)
            now = monotonic()
            took = now - took
            self.sweep = now + 0.7 + 5 * took
            if focus is not None:
                self.zoom = now + getattr(self.args, "focus_every", 0.62)
        elif focus is not None:
            self.zoom = now + getattr(self.args, "focus_every", 0.62)
        self.looks = {
            key: look
            for key, look in self.looks.items()
            if now - look[0] < RECENT and look[1].shape == small.shape
        }

        change = {key: Change(look[1], small) for key, look in self.looks.items()}

        def holds(key, box):
            """Whether a look saw this box whole and the picture there is the same."""
            _, _, crop, kind, _ = self.looks[key]
            whole = kind == evidence.WHOLE or not cut(box, crop, frame.shape)
            return whole and change[key](box) < 9

        for key, (_, _, _, kind, found) in self.looks.items():
            rows += [
                (box, word, score, kind, everyday)
                for box, word, score, everyday in found
                if holds(key, box)
            ]

        def seen(box):
            kinds = {evidence.FAST}
            for key, look in self.looks.items():
                if look[3] not in kinds and holds(key, box):
                    kinds.add(look[3])
            return tuple(sorted(kinds))

        result, self.votes = evidence.judge(
            rows, seen, getattr(self.args, "conf", 0.36)
        )
        return result
