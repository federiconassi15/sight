"""Camera-coordinate hand rays, screen calibration and surface highlights."""

from pathlib import Path

import cv2 as cv
import numpy as np

from overlay import GOLD, INK, MINT, tag
from vision import angle, distance

HOME = Path.home() / ".local" / "share" / "sight"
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
    # Long chords are less sensitive to an inaccurate distal joint. Reject
    # directions which disagree with both proximal and full-finger evidence.
    chords = xyz[[7, 8, 8, 6]] - xyz[[5, 5, 6, 5]]
    lengths = np.linalg.norm(chords, axis=1)
    directions = chords / np.maximum(lengths[:, None], 1e-8)
    agreement = np.maximum(0, directions @ directions.T).sum(1)
    return unit((agreement**2 * lengths) @ directions)


def extended(xyz):
    return (
        angle(xyz[5], xyz[6], xyz[8]) > 144
        and sum(angle(xyz[i], xyz[i + 1], xyz[i + 3]) < 135 for i in [9, 13, 17]) >= 2
    )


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
        if o.mask is not None:
            inside = [v for v in contacts if contains(o.box, v)]
            if inside and not any(o.on_surface(v) for v in inside):
                continue
        if delta[0] < 0.35 and min(delta[1:5]) < 0.28 and (delta < 0.32).sum() >= 3:
            choices.append((delta.mean() + area(o.box) / palm**2 * 0.025, o))
    return min(choices, key=lambda a: a[0])[1] if choices else None


def ring(im, pt, obj=None, uncertainty=None):
    # Clip the entire glow and circumference to the selected foreground.
    h, w = im.shape[:2]
    x, y = map(round, pt)
    radius = 12 if obj is None else int(np.clip(np.sqrt(area(obj.box)) * 0.095, 9, 42))
    if uncertainty is not None:
        radius = int(np.clip(uncertainty * np.hypot(w, h), 8, 42))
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


def beam(im, origin, target):
    # A thin dashed guide joins the projected cone to the actual hit.
    step = target - origin
    length = np.linalg.norm(step)
    if length < 35:
        return
    direction = step / length
    for start in range(18, int(min(length - 16, 2 * max(im.shape))), 18):
        cv.line(
            im,
            tuple(np.int32(origin + direction * start)),
            tuple(np.int32(origin + direction * (start + 7))),
            GOLD,
            1,
            cv.LINE_AA,
        )


def arrow(im, p, d, target=None):
    if target is not None:
        # Project the 3-D direction in the calibrated display basis. Limit
        # foreshortening so head-on shots still have a visible direction.
        delta = target - p
        if np.linalg.norm(delta) > 4:
            d = unit(np.r_[unit(delta) * max(0.72, np.linalg.norm(d[:2])), d[2]])
    # Perspective projection of a shaft and cone in camera space.
    u = unit(np.cross(d, [0, 1, 0] if abs(d[1]) < 0.9 else [1, 0, 0]))
    v = np.cross(d, u)
    turns = np.arange(16) * np.pi / 8
    rim = 0.59 * d + 0.099 * (np.outer(np.cos(turns), u) + np.outer(np.sin(turns), v))

    length = (
        95 if target is None else min(115, max(22, np.linalg.norm(target - p) * 0.67))
    )

    def project(q):
        return np.int32(p + length * q[..., :2] / (1 + 0.26 * q[..., 2:]))

    base = project(rim)
    tip = project(d)
    start, end = tuple(np.int32(p)), tuple(project(0.62 * d))
    cv.line(im, start, end, INK, 7, cv.LINE_AA)
    cv.line(im, start, end, GOLD, 4, cv.LINE_AA)
    hull = cv.convexHull(np.vstack([base, tip]))
    cv.polylines(im, [hull], True, INK, 3, cv.LINE_AA)
    for i in np.argsort(-rim[:, 2]):
        cv.fillConvexPoly(
            im,
            np.array([base[i - 1], base[i], tip]),
            (35, int(165 + 65 * np.cos(turns[i])), 250),
            cv.LINE_AA,
        )
    cv.polylines(im, [base], True, INK, 1, cv.LINE_AA)
    cv.circle(im, tuple(tip), 3, (255, 255, 255) if d[2] < 0 else INK, -1)
