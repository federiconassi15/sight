"""Score pointing at held up and at small things, through the whole pointing code.

held: the other hand holds something up near the camera and the finger is close to it.
close: the same without an elbow in the picture.
small: a phone stands on a chest of drawers below a picture on the wall.
Run from the project folder: python loop/desk_room.py [trials] [seed]
"""

import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import aim_room as rooms
from aim_room import ball, pixel, unit

import console
import vision

rooms.SIZE = SIZE = np.array([960, 720])
rooms.F, rooms.C, rooms.MAP = 960.0, SIZE / 2, (216, 288)
CLOCK = [100.0]
console.monotonic = lambda: CLOCK[0]


def hand(tip, finger, rng, size=1.0, curl=True):
    """21 joints in meters of a hand that points along the finger."""
    side = np.cross(finger, unit(rng.normal(size=3)))
    side = unit(side)
    palm = np.cross(side, finger)
    q = np.zeros((21, 3))
    for k, across in zip((5, 9, 13, 17), (0.025, 0.003, -0.018, -0.037)):
        q[k] = 0.09 * finger + across * side
        if k == 5 or not curl:
            steps = [(0.043, 0), (0.068, 0), (0.09, 0)]
        else:
            steps = [(0.02, 0.036), (-0.004, 0.044), (-0.018, 0.028)]
        for n, (a, b) in enumerate(steps, 1):
            q[k + n] = q[k] + a * finger + b * palm
    for n, (a, b, c) in enumerate(
        ((0.02, 0.03, 0.01), (0.05, 0.04, 0.025), (0.07, 0.025, 0.04), (0.08, 0, 0.05)),
        1,
    ):
        q[n] = a * finger + b * side + c * palm
    return tip + size * (q - q[8])


def put(items, room, p, wide, high, label, box=None):
    """An upright thing in the room and in the list of detections."""
    f, c = rooms.F * rooms.SCALE, rooms.C * rooms.SCALE
    half = np.r_[wide, high] / 2 / p[2] * f
    a, b = p[:2] / p[2] * f + c - half, p[:2] / p[2] * f + c + half
    x, y, r, d = (round(v) for v in (*a, *b))
    x, y = max(0, x), max(0, y)
    r, d = max(x + 1, r), max(y + 1, d)
    room[y:d, x:r] = np.minimum(room[y:d, x:r], p[2])
    box = tuple(int(v / rooms.SCALE) for v in (*a, *b))
    o = rooms.scene.Item(len(items) + 100, box, label, 0.8, 1)
    o.votes.extend([(label, 0.8)] * 5)
    o.true = p
    items.append(o)
    return o


def body(rng, target, tip, finger, wrist):
    """COCO joints and scores of someone sitting or standing behind the hand."""
    t = rng.uniform(0.85, 1.1)
    side = 1 if tip[0] > 0 else -1
    neck = np.array([tip[0] - side * 0.25, rng.uniform(0, 0.15), tip[2] + 0.35])
    q, s = np.zeros((17, 3)), np.full(17, 0.9)
    q[:5] = neck + [0, -0.24 * t, -0.08]
    q[[5, 6]] = neck + np.array([[side, 0, 0], [-side, 0, 0]]) * 0.18 * t
    q[[11, 12]] = q[[5, 6]] + [0, 0.5 * t, 0]
    q[9] = wrist
    middle = (q[5] + wrist) / 2
    q[7] = middle + [side * 0.05, 0.12 * t, 0.03]
    q[8] = q[6] + [-side * 0.05, 0.28 * t, -0.05]
    q[10] = q[8] + [side * 0.1, -0.1, -0.22 * t]
    q[13:] = q[[11, 12, 11, 12]] + [0, 0.4, 0]
    return q, s, neck, t


def trial(rng, kind):
    room, items, _ = rooms.furnish(rng)
    size = rng.uniform(0.85, 1.1)
    if kind != "small":
        goal = np.array([*rng.uniform([-0.2, -0.17], [0.2, 0.12]), 1]) * rng.uniform(
            0.4, 0.8
        )
        wide, high = rng.uniform(0.05, 0.16, 2)
        # From the side, from below or a little from behind, as one shows a thing.
        away = unit(rng.normal(size=3) * [1, 0.6, 0.6] + [0, 0.2, 0.25])
        gap = rng.uniform(0.02, 0.2) + max(wide, high) / 2
        tip = goal + gap * away
        finger = unit(goal + rng.normal(0, 0.15, 3) * [wide, high, 0.05] - tip)
    else:
        z = rng.uniform(1.8, 3.6)
        x = rng.uniform(-0.3, 0.3) * z
        top = rng.uniform(-0.1, 0.25)
        put(
            items,
            room,
            np.array([x, top + 0.4, z]),
            rng.uniform(0.6, 1),
            0.8,
            "drawers",
        )
        put(items, room, np.array([x + 0.1, top - 0.45, z + 0.2]), 0.5, 0.4, "picture")
        wide, high = (0.05, 0.11) if rng.uniform() < 0.6 else (0.11, 0.04)
        goal = np.array([x + rng.uniform(-0.25, 0.25), top - high / 2, z])
        eye = np.array([*(rng.uniform([-0.3, -0.2], [0.3, 0]) * 0.9), 0.9])
        if goal[2] - eye[2] < 0.7:
            return None
        line = unit(unit(goal - eye) + rng.normal(0, np.radians(2.0), 3))
        tip = eye + line * rng.uniform(0.45, 0.62)
        finger = unit(line + [0, -0.12, 0] + rng.normal(0, 0.05, 3))
    q = hand(tip, finger, rng, size)
    mark = pixel(q)
    if q[:, 2].min() < 0.2 or (mark < 4).any() or (mark > SIZE - 4).any():
        return None
    target = put(items, room, goal, wide, high, "cell phone")
    if (np.array(target.box) < 0).any() or (np.array(target.box[2:]) > SIZE).any():
        return None
    x, y, r, b = target.box
    if (
        kind == "small"
        and ((mark > [x - 6, y - 6]) & (mark < [r + 6, b + 6])).all(1).any()
    ):
        return None
    # Things hidden behind the hands or the target are not detected.
    items = [
        o
        for o in items
        if o is target
        or not (x < (o.box[0] + o.box[2]) / 2 < r and y < (o.box[1] + o.box[3]) / 2 < b)
    ]
    joints, s, neck, tall = body(rng, goal, tip, finger, q[0])
    if kind == "small":
        shift = eye - joints[:3].mean(0)
        joints[[0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16]] += shift
        neck = neck + shift
        joints[7] = (joints[5] + joints[9]) / 2 + [0, 0.05, 0]
    hands, noise = [q], lambda n: rng.normal(0, 1.5, (n, 2))
    if kind != "small":
        # The fingers lie on it or just behind its lower half.
        hold = goal + [rng.uniform(-0.02, 0.02), high * rng.uniform(0, 0.4), 0.01]
        other = hand(hold, unit(rng.normal(size=3) * 0.4 + [0, -1, 0]), rng, size)
        hands.append(other)
        joints[10] = other[0]
        joints[8] = (joints[6] + other[0]) / 2 + [0, 0.12, 0.03]
    for a, b_, w in (
        (5, 11, 0.1),
        (6, 12, 0.1),
        (5, 7, 0.05),
        (7, 9, 0.04),
        (6, 8, 0.05),
        (8, 10, 0.04),
    ):
        for v in np.linspace(0, 1, 14):
            p = joints[a] + v * (joints[b_] - joints[a])
            if p[2] > 0.15:
                ball(room, p, w * tall)
    ball(room, neck + [0, -0.24 * tall, 0], 0.115 * tall)
    for h in hands:
        for p in h:
            ball(room, p, 0.012)
    # What a network makes of the room: scale, waves and flattened near things.
    wave = cv.resize(
        np.float32(rng.normal(0, 0.03, (5, 8))),
        rooms.MAP[::-1],
        interpolation=cv.INTER_CUBIC,
    )
    seen = cv.GaussianBlur(
        np.float32(np.exp(np.log(room) + wave + rng.normal(0, 0.12))), (3, 3), 0
    )
    flat = pixel(np.maximum(joints, [-9, -9, 0.15]))
    s = np.where(((flat > 0) & (flat < SIZE)).all(1), s, 0.1)
    if kind == "close":
        s[7:11] = 0.1  # So close that the elbows are out of view.
    poses = [(flat + noise(17), s)]
    arms = vision.forearms(poses)
    args = SimpleNamespace(arms=(0, arms), heads=(0, []), focus=None)
    ui = console.Console(args)
    ui.depth = type(
        "Fake", (), {"available": True, "__call__": lambda _, im: seen.copy()}
    )()
    ui.scene.visible = ui.scene.tracks = items
    ui.arm_poses, ui.aim_only = poses, True
    f = finger
    across = unit(np.array([-f[1], f[0], 1e-6]))
    up = np.cross(f, across)
    wrong = np.radians(rng.standard_t(4, 2) * np.array(rooms.HAND) * 0.75)
    ray = unit(f + np.tan(wrong[0]) * across + np.tan(wrong[1]) * up)
    im = np.zeros((*SIZE[::-1], 3), np.uint8)
    names = []
    for _ in range(12):
        CLOCK[0] += 0.05
        args.arms = CLOCK[0], arms
        frame = vision.HandFrames()
        for k, h in enumerate(hands):
            p = pixel(h) + noise(21)
            frame.append((p, np.full(21, 0.9), (False, k == 0, False, False, False)))
            frame.ids.append(k)
            frame.world[k] = h - h.mean(0)
            frame.rays[k] = ray if k == 0 else unit(h[8] - h[5])
            frame.hidden.append(np.zeros(21, bool))
            frame.behind.append(np.zeros(21, bool))
            frame.confidence.append(0.9)
            frame.counts.append(1)
            frame.signs.append("Pointing" if k == 0 else "")
        ui.hand_ids, ui.hand_stamp = frame.ids, CLOCK[0]
        ui.map = ui.scan(im, {k: p for k, (p, *_) in enumerate(frame)}, arms)
        ui.reference, ui.caption = None, ""
        ui.point(im, frame, frame.world, CLOCK[0])
        names.append(ui.focus)
    got = ui.focus
    if got is target:
        return "right"
    if got is not None:
        return f"wrong {got.label}"
    if not ui.aiming:
        return "nothing, not pointing"
    if ui.on_screen:
        return "nothing, taken for the screen"
    if target not in [o for o in items if console.pt.eligible(o, SIZE)]:
        return "nothing, too small"
    return "nothing, unsure" + (
        "" if any(a[3] is not None for a in arms) else " without arm"
    )


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    for kind in sys.argv[3:] or ("held", "close", "small"):
        found = Counter()
        for i in range(count):
            CLOCK[0] += 100
            got = trial(np.random.default_rng([seed, i, kind != "small"]), kind)
            found[got] += got is not None
        n = max(1, found.total())
        text = "  ".join(f"{k} {v / n:.2f}" for k, v in found.most_common() if k)
        print(f"{kind:6s} n {n}  {text}", flush=True)


if __name__ == "__main__":
    main()
