"""Camera-coordinate hand rays, screen calibration and surface highlights."""

from pathlib import Path

import cv2 as cv
import numpy as np

from overlay import GOLD, INK, MINT, tag
from vision import angle, distance

HOME = Path.home() / ".local" / "share" / "sight"
TARGETS = np.array([[0.12, 0.15], [0.88, 0.15], [0.88, 0.83], [0.12, 0.83], [0.5, 0.5]])
IGNORE = {
    "person",
    "wall",
    "floor",
    "ceiling",
    "room",
    "building",
    "sky",
    "furniture",
    "desk",
    "table",
    "clothing",
    "shirt",
    "sleeve",
    "skin",
    "hair",
    "head",
    "palm",
    "wrist",
    "body part",
    "people",
    "man",
    "woman",
    "hand",
    "human hand",
    "face",
    "human face",
    "arm",
    "finger",
    "body",
    "boy",
    "girl",
}


def unit(v):
    return v / max(1e-8, np.linalg.norm(v))


def ray(xyz):
    # Fit the principal direction of the four index joints.
    axis = np.array([-3, -1, 1, 3]) @ xyz[5:9]
    return unit(axis)


def extended(xyz):
    return (
        angle(xyz[5], xyz[6], xyz[8]) > 144
        and sum(angle(xyz[i], xyz[i + 1], xyz[i + 3]) < 135 for i in [9, 13, 17]) >= 2
    )


def features(p, d, size):
    # Project the forward ray onto a virtual plane near the camera. The five
    # calibration targets absorb field of view, hand bias and camera mounting.
    return p[8] / size + 0.56 * d[:2] / max(0.28, -d[2])


class Aim:
    def __init__(self, path=HOME / "aim.npy"):
        self.path = path
        self.matrix = None
        self.samples = None
        self.cursor = None
        self.sample = None
        self.buffer = []
        try:
            m = np.load(path)
            if m.shape == (3, 2) and np.isfinite(m).all():
                self.matrix = m
        except (OSError, ValueError):
            pass

    def start(self):
        self.samples = [] if self.samples is None else None
        self.cursor = None
        self.buffer.clear()

    def save(self):
        if self.samples is None or self.sample is None:
            return "Point with one visible hand first"
        if self.buffer and (
            len(self.buffer) < 4 or np.max(np.std(self.buffer, axis=0)) > 0.085
        ):
            return "Hold steady on the cross, then Space"
        self.samples.append(
            np.median(self.buffer, axis=0) if self.buffer else self.sample.copy()
        )
        self.buffer.clear()
        self.cursor = None
        if len(self.samples) == len(TARGETS):
            a = np.column_stack((self.samples, np.ones(len(TARGETS))))
            self.samples = None
            m, _, rank, _ = np.linalg.lstsq(a, TARGETS, rcond=None)
            if rank < 3 or np.max(np.linalg.norm(a @ m - TARGETS, axis=1)) > 0.23:
                return "Inconsistent aim - retry P"
            self.path.parent.mkdir(parents=True, exist_ok=True)
            np.save(self.path, m)
            self.matrix = m
            return "Aim calibrated"
        return "Next marker"

    def project(self, p, d, size):
        raw = features(p, d, size)
        self.sample = raw if self.cursor is None else 0.45 * self.cursor + 0.55 * raw
        predicted = (
            self.sample
            if self.cursor is None
            else self.sample
            + np.clip((self.sample - self.cursor) * 0.32, -0.025, 0.025)
        )
        if self.samples is not None:
            self.buffer = (self.buffer + [raw])[-9:]
        self.cursor = self.sample
        uv = np.r_[predicted, 1] @ self.matrix if self.matrix is not None else predicted
        return uv * size


def region(box, pt):
    x, y, r, b = box
    i, j = np.clip(
        ((pt - np.array([x, y])) * 3 / [max(1, r - x), max(1, b - y)]).astype(int), 0, 2
    )
    return [
        ["top left", "top", "top right"],
        ["left", "middle", "right"],
        ["bottom left", "bottom", "bottom right"],
    ][j][i]


def contains(box, pt):
    x, y, r, b = box
    return x <= pt[0] < r and y <= pt[1] < b


def area(box):
    x, y, r, b = box
    return (r - x) * (b - y)


def eligible(o, size):
    if o.label.lower() in IGNORE or o.name in ("unidentified", "uncertain"):
        return False
    fraction = area(o.box) / max(1, size[0] * size[1])
    return (
        0.001 <= fraction <= 0.78
        and (o.score >= 0.53 or o.detail)
        and (len(o.votes) >= 2 or o.score >= 0.78)
    )


def target(objects, pt, previous=None):
    return min(
        (
            o
            for o in objects
            if o.label.lower() not in IGNORE
            and contains(o.box, pt)
            and o.on_surface(pt)
        ),
        key=lambda o: (
            0 if o is previous else 1,
            area(o.box) ** 0.5 / (max(0.1, o.score) ** 2),
        ),
        default=None,
    )


def side_hit(objects, tip, d):
    # For sideways gestures use the middle of the visible ray chord.
    hits = []
    for o in objects:
        if o.label.lower() in IGNORE or contains(o.box, tip):
            continue
        x, y, r, b = o.box
        ok, a, z = cv.clipLine(
            (x, y, r - x, b - y),
            tuple(tip.astype(int)),
            tuple((tip + unit(d[:2]) * 4096).astype(int)),
        )
        if ok:
            for t in (0.5, 0.3, 0.7, 0.1, 0.9):
                pt = np.array(a) * (1 - t) + np.array(z) * t
                if o.on_surface(pt):
                    hits.append((distance(tip, a) / max(0.2, o.score), o, pt))
                    break
    return min(hits, key=lambda h: h[0])[1:] if hits else (None, None)


def holding(objects, p, bits):
    palm = max(10, distance(p[0], p[9]))
    if bits and sum(bits) >= 4:
        return None
    choices = []
    for o in objects:
        x, y, r, b = o.box
        if o.label.lower() in IGNORE or area(o.box) > 18 * palm**2:
            continue
        contacts = p[[4, 8, 12, 16, 20, 5, 9, 13]]
        delta = (
            np.linalg.norm(contacts - np.clip(contacts, [x, y], [r, b]), axis=1) / palm
        )
        if delta[0] < 0.35 and min(delta[1:5]) < 0.28 and (delta < 0.32).sum() >= 3:
            choices.append((delta.mean() + area(o.box) / palm**2 * 0.025, o))
    return min(choices, key=lambda a: a[0])[1] if choices else None


def ring(im, pt, obj=None):
    # Clip the entire glow and circumference to the selected foreground.
    h, w = im.shape[:2]
    x, y = map(round, pt)
    radius = 12 if obj is None else int(np.clip(np.sqrt(area(obj.box)) * 0.095, 9, 42))
    a, b, c, e = (0, 0, w, h) if obj is None else obj.box
    l, t = max(0, a, x - radius - 4), max(0, b, y - radius - 4)
    r, s = min(w, c, x + radius + 5), min(h, e, y + radius + 5)
    if l >= r or t >= s:
        return
    roi = im[t:s, l:r]
    overlay = roi.copy()
    center = (x - l, y - t)
    color = MINT if obj else GOLD
    cv.circle(overlay, center, radius, color, -1, cv.LINE_AA)
    cv.addWeighted(overlay, 0.32, roi, 0.68, 0, overlay)
    for rad, col, width in [
        (radius, INK, 4),
        (radius, color, 2),
        (3, (255, 255, 255), -1),
    ]:
        cv.circle(overlay, center, rad, col, width, cv.LINE_AA)
    if obj is not None and obj.mask is not None:
        yy, xx = np.mgrid[t:s, l:r]
        mask = obj.mask[
            (yy - b) * obj.mask.shape[0] // (e - b),
            (xx - a) * obj.mask.shape[1] // (c - a),
        ]
        roi[mask] = overlay[mask]
    else:
        roi[:] = overlay
    if obj:
        tag(
            im, x + radius + 5, y - 12, f"{obj.name} / {region(obj.box, pt)}", MINT, INK
        )


def arrow(im, p, d):
    # Perspective projection of a shaft and cone in camera space.
    u = unit(np.cross(d, [0, 1, 0] if abs(d[1]) < 0.9 else [1, 0, 0]))
    v = np.cross(d, u)
    turns = np.arange(16) * np.pi / 8
    rim = 0.68 * d + 0.112 * (np.outer(np.cos(turns), u) + np.outer(np.sin(turns), v))

    def project(q):
        return np.int32(p + 95 * q[..., :2] / (1 + 0.26 * q[..., 2:]))

    base = project(rim)
    tip = project(d)
    cv.line(im, tuple(np.int32(p)), tuple(project(0.7 * d)), GOLD, 4)
    for i in range(len(base)):
        cv.fillConvexPoly(
            im, np.array([base[i - 1], base[i], tip]), (30, 130 + i * 6, 245)
        )
    cv.polylines(im, [base], True, INK, 1)
    cv.circle(im, tuple(tip), 3, (255, 255, 255) if d[2] < 0 else INK, -1)
