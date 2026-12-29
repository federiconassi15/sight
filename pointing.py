"""Camera-coordinate hand rays, screen calibration and surface highlights."""

from pathlib import Path

import numpy as np

from hand3d import chord as ray  # noqa: F401 - shared with the 3D correction
from vision import angle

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
    "dining table",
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


# The last word of things people wear.
WORN = (
    "apron belt beanie blouse boot bracelet buckle button cap cape cardigan coat collar "
    "dress earring glasses glove goggles hat headscarf helmet hoodie jacket jeans jumpsuit "
    "mask miniskirt necklace overcoat pant pants pantyhose pocket raincoat ring robe "
    "sandal scarf shirt shoe shoes shorts skirt sleeve sneaker sock suit sunglasses "
    "sweater sweatshirt t-shirt tie uniform vest watch wetsuit wig zipper"
)


def worn(o, arm):
    """Whether something is part of the clothes of the person who points."""
    shoulder, trunk = arm[3], arm[4]
    if o.label.lower().split()[-1] not in WORN.split() or shoulder is None or not trunk:
        return False
    x, y, r, b = o.box
    return np.linalg.norm([(x + r) / 2 - shoulder[0], (y + b) / 2 - shoulder[1]]) < (
        1.6 * trunk
    )


SMALL = 0.0002  # Share of the picture, about a phone four meters away.


def eligible(o, size):
    if o.label.lower() in IGNORE or o.name == "unidentified":
        return False
    fraction = area(o.box) / max(1, size[0] * size[1])
    return (
        SMALL <= fraction <= 0.78
        and o.score >= 0.42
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
