"""Score 3D pointing with a simulated person in simulated rooms.

A complete body points at a known object. The joints and the distance map get the
errors measured on real pictures, then the code of the app decides what is aimed at.
Run from the project folder: python loop/aim_room.py [trials] [seed]
"""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import depth
import posture
import scene

SIZE = np.array([1280, 720])
F, C = 1280.0, SIZE / 2
SCALE = 0.3  # Distance map pixels per picture pixel.
MAP = (216, 384)


def unit(v):
    return v / max(1e-9, np.linalg.norm(v))


def pixel(p):
    return p[..., :2] / p[..., 2:] * F + C


def ball(room, point, radius):
    """Draw a sphere into the distance map."""
    x, y = pixel(point) * SCALE
    r = radius / point[2] * F * SCALE
    a, b = max(0, int(x - r)), min(MAP[1], int(x + r) + 2)
    c, d = max(0, int(y - r)), min(MAP[0], int(y + r) + 2)
    if a >= b or c >= d:
        return
    yy, xx = np.mgrid[c:d, a:b]
    bulge = 1 - ((xx - x) ** 2 + (yy - y) ** 2) / max(r, 0.7) ** 2
    near = point[2] - radius * np.sqrt(np.maximum(bulge, 0))
    part = room[c:d, a:b]
    part[:] = np.where(bulge > 0, np.minimum(part, near), part)


def furnish(rng):
    """A room with a wall, a floor and objects on or in front of the wall."""
    wall = rng.uniform(2.4, 5.0)
    yy, xx = np.mgrid[: MAP[0], : MAP[1]]
    f, c = F * SCALE, C * SCALE
    room = wall + rng.uniform(-0.3, 0.3) * (xx - c[0]) / c[0]
    floor = np.where(yy > c[1], 1.1 * f / np.maximum(yy - c[1], 1), 99)
    room = np.minimum(room, floor)
    items = []
    for k in range(int(rng.integers(6, 16))):
        z = wall - rng.uniform(0.03, 0.4)
        if rng.uniform() < 0.3:
            z = rng.uniform(1.2, wall - 0.3)
        w, h = rng.uniform(0.07, 0.4, 2)
        p = np.array([rng.uniform(-0.46, 0.46) * z, rng.uniform(-0.25, 0.22) * z, z])
        half = np.r_[w, h] / 2 / z * f
        x, y = p[:2] / z * f + c - half
        r, b = p[:2] / z * f + c + half
        x, y, r, b = (round(v) for v in (x, y, r, b))
        if min(r - x, b - y) < 4 or x < 1 or y < 1 or r > MAP[1] - 2 or b > MAP[0] - 2:
            continue
        boxes = [o.cell for o in items]
        if any(not (r < o[0] or x > o[2] or b < o[1] or y > o[3]) for o in boxes):
            continue
        room[y:b, x:r] = z
        box = tuple(int(v / SCALE) for v in (x, y, r, b))
        o = scene.Item(k, box, "cup", 0.8, 1)
        o.votes.extend([("cup", 0.8)] * 3)
        o.true, o.cell = p, (x, y, r, b)
        items.append(o)
    return room, items, wall


class Person:
    """Shoulders, eye and both pointing styles that studies describe."""

    def __init__(self, rng, target, wall, style):
        self.tall = rng.uniform(0.75, 1.12)
        z = rng.uniform(1.1, min(3.0, wall - 0.5))
        x = rng.uniform(-0.42, 0.42) * z
        y = rng.uniform(-0.16, 0.08) * z
        turn = rng.uniform(-0.9, 0.9)
        across = np.array([np.cos(turn), 0, np.sin(turn)])
        side = 1 if target[0] > x else -1
        side = side if rng.uniform() < 0.8 else -side
        t = self.tall
        middle = np.array([x, y, z])
        self.shoulder = middle + 0.18 * t * side * across
        self.other = middle - 0.18 * t * side * across
        self.hip = self.shoulder + np.array([0, 0.5 * t, 0]) - 0.05 * t * side * across
        self.far_hip = self.other + np.array([0, 0.5 * t, 0])
        look = unit(target - middle)
        self.eye = middle + np.array([0, -0.24 * t, 0]) + 0.08 * t * look
        self.neck = middle
        # People differ in proportions, by about 6 percent for every bone.
        upper, fore, hand = np.array([0.29, 0.26, 0.18]) * t * rng.normal(1, 0.06, 3)
        reach = (upper + fore + hand) * rng.uniform(0.84, 0.985)
        goal = target
        if style == "eye":
            # The fingertip hides the target, with the spread found in studies.
            line = unit(target - self.eye)
            line = unit(line + rng.normal(0, np.radians(2.5), 3))
            a = self.eye - self.shoulder
            b = a @ line
            root = b * b - a @ a + reach**2
            self.tip = self.eye + (-b + np.sqrt(max(root, 0.0))) * line
            finger = unit(unit(self.tip - self.shoulder) + 0.5 * line)
        else:
            line = unit(goal - self.shoulder)
            line = unit(line + rng.normal(0, np.radians(2.5), 3))
            self.tip = self.shoulder + reach * line
            finger = line
        self.finger = finger
        self.wrist = self.tip - hand * unit(finger + rng.normal(0, 0.12, 3))
        # Two bones between shoulder and wrist, the elbow drops down.
        gap = self.wrist - self.shoulder
        d = np.linalg.norm(gap)
        u, v = upper, fore
        if d > 0.999 * (u + v):
            self.wrist = self.shoulder + gap / d * 0.999 * (u + v)
            gap, d = self.wrist - self.shoulder, 0.999 * (u + v)
        along = (u * u - v * v + d * d) / (2 * d)
        drop = np.array([0, 1.0, 0]) - unit(gap) * unit(gap)[1]
        self.elbow = self.shoulder + unit(gap) * along
        self.elbow = self.elbow + unit(drop) * np.sqrt(max(0, u * u - along**2))

    def draw(self, room):
        t = self.tall
        head = self.neck + np.array([0, -0.24 * t, 0])
        ball(room, head, 0.115 * t)
        for a, b, r, n in (
            (self.shoulder, self.hip, 0.11, 12),
            (self.other, self.far_hip, 0.11, 12),
            (self.neck, (self.hip + self.far_hip) / 2, 0.12, 12),
            (self.shoulder, self.elbow, 0.05, 14),
            (self.elbow, self.wrist, 0.04, 14),
            (self.wrist, self.tip, 0.03, 8),
        ):
            for s in np.linspace(0, 1, n):
                ball(room, a + s * (b - a), r * t)


def measure(rng, room, empty, person):
    """Distance map as a network sees it: wrong scale, flat limbs, missed hands."""
    seen = np.log(room)
    body = room < empty - 1e-6
    flat = rng.uniform(0, 0.35)
    seen[body] = (1 - flat) * seen[body] + flat * np.log(person.neck[2])
    if rng.uniform() < 0.5:
        x, y = pixel(person.tip - 0.07 * person.finger) * SCALE
        r = max(2, 0.09 * person.tall / person.tip[2] * F * SCALE)
        spot = np.zeros(MAP, np.uint8)
        cv.circle(spot, (int(x), int(y)), int(r), 1, -1)
        seen[spot > 0] = np.log(empty[spot > 0])
    wave = cv.resize(
        rng.normal(0, 0.04, (5, 8)).astype(np.float32),
        MAP[::-1],
        interpolation=cv.INTER_CUBIC,
    )
    seen = np.exp(seen + wave + rng.normal(0, 0.12))
    return cv.GaussianBlur(np.float32(seen), (3, 3), 0)


# Errors of the finger direction measured on labelled hands: degrees across, along.
HAND = (7.0, 11.0)


def trial(rng, style, aim=None, gone=False, habit=None):
    """One person pointing at one object. None if the pose cannot be seen.

    With gone the target is something beside the picture, so any name is wrong.
    """
    empty, items, wall = furnish(rng)
    if len(items) < 2:
        return None
    target = items[int(rng.integers(len(items)))]
    goal = target.true
    if gone:
        far = rng.uniform(0.6, wall)
        side = (far * SIZE[0] / 2 / F + rng.uniform(0.6, 2.5)) * rng.choice([-1, 1])
        goal = np.array([side, rng.uniform(-0.6, 0.9), far])
    person = Person(rng, goal, wall, style)
    marks = pixel(np.array([person.tip, person.wrist, person.elbow, person.shoulder]))
    if np.any(marks < 5) or np.any(marks > SIZE - 5) or person.tip[2] < 0.5:
        return None
    if person.eye[2] < 0.4 or np.any(pixel(person.eye) < 2):
        return None
    if np.linalg.norm(goal - person.tip) < 0.35:
        return None
    if unit(goal - person.tip)[2] < (-0.9 if gone else -0.3):
        return None
    room = empty.copy()
    person.draw(room)
    x, y, r, b = target.cell
    if np.mean(room[y:b, x:r] < empty[y:b, x:r] - 1e-6) > 0.3 and not gone:
        return None  # The person hides the target.
    noise = 0.012 * person.tall / person.neck[2] * F
    see = lambda p: pixel(p) + rng.normal(0, noise, 2)
    trunk = np.linalg.norm(pixel(person.shoulder) - pixel(person.hip))
    arm = (
        see(person.wrist),
        see(person.elbow),
        1.0,
        see(person.shoulder),
        float(trunk) * rng.uniform(0.93, 1.07),
        False,
        see(person.eye),
    )
    f = person.finger
    side = unit(np.array([-f[1], f[0], 0]) if np.hypot(*f[:2]) > 0.05 else np.eye(3)[0])
    up = np.cross(f, side)
    wrong = np.radians(rng.standard_t(4, 2) * np.array(HAND) * 0.75)
    ray = unit(f + np.tan(wrong[0]) * side + np.tan(wrong[1]) * up)
    span = 0.09 * person.tall / person.tip[2] * F
    back = np.linspace(0, 1, 21)[:, None]
    hand = pixel(person.tip) + back * (pixel(person.wrist) - pixel(person.tip))
    joints = hand[::-1].copy()
    joints[8] = see(person.tip)
    seen = measure(rng, room, empty, person)
    limb = depth.Limb(seen, arm, SIZE)
    away = depth.at_hand(seen, joints, SIZE, limb)
    clean = depth.clear(seen, joints, SIZE)
    tip = np.r_[(joints[8] - C) / F * away, away]
    fused = depth.fuse(ray, *limb.direction(arm, SIZE), span)
    sight = depth.Sight3D()
    if aim is None:
        tips, rays, weights = posture.poses(
            arm, limb, joints[8], ray, SIZE, share=habit and habit.share
        )
        line = posture.middle(rays, weights)
        top, shares = posture.likeliest(weights)
        spots, _ = depth.land(clean, tips[top], rays[top], SIZE)
        away = [depth.distance(clean, o, SIZE) for o in items]
        chances, explains = depth.fit(items, away, tips, rays, weights, SIZE)
        if habit:
            habit.learn(habit.evidence(weights, explains))
        # The finger as the picture shows it, from the measured direction.
        base = pixel(tip - 0.08 * ray)
        flat = posture.lines(arm, base, joints[8], habit and habit.share)
        flat = depth.glance(items, away, flat, tips, rays, weights, SIZE)
        fits = {o.id: (v, w, 0.0) for o, v, w in zip(items, chances, flat)}
        got, spot = sight.update(0, items, spots, SIZE, shares, fits)
    else:
        line = aim(fused, limb, arm, tip, SIZE)
        for n in range(8):
            shake = unit(line + rng.normal(0, 0.02, 3))
            spots, _ = depth.land(clean, tip, depth.bundle(shake), SIZE)
            got, spot = sight.update(n / 25, items, spots, SIZE)
    truth = unit(goal - person.tip)
    error = np.degrees(np.arccos(np.clip(line @ truth, -1, 1)))
    miss = np.linalg.norm(spot - pixel(target.true)) if spot is not None else np.nan
    right = got is target and not gone
    return right, got is not None and not right, error, miss


def one(job):
    """Every trial has its own seed, so all versions see the same scenes."""
    seed, style, name = job
    gone = style == "gone"
    rng = np.random.default_rng([seed, style != "finger", *([1] if gone else [])])
    return trial(rng, "eye" if gone else style, AIMS[name], gone)


AIMS = {
    "finger only": lambda ray, *_: ray,
    "eye line": depth.sightline,
    "app": None,
}
# Studies of pointing find that most people aim by eye. The share is an assumption.
SHARE = {"eye": 0.75, "finger": 0.25}


def user(job):
    """One simulated user whose way of aiming is learned from gesture to gesture."""
    seed, style = job
    habit = posture.Style()
    rng = np.random.default_rng([seed, 5])
    rows = []
    while len(rows) < 24:
        row = trial(rng, style, habit=habit)
        if row:
            rows.append(row)
    return np.array(rows, float)


def learned(users, seed, pool):
    """Scores of the first gestures and after about ten of them."""
    for style in SHARE:
        jobs = [(seed * 100_000 + i, style) for i in range(users)]
        rows = np.array(pool.map(user, jobs, 2))
        for name, part in (("first 4", rows[:, :4]), ("after 10", rows[:, 10:])):
            right, wrong, aim, _ = np.moveaxis(part, 2, 0)
            print(
                f"{name:12s} aims by {style:6s}  n {right.size}  right {right.mean():.2f}"
                f"  wrong {wrong.mean():.2f}  aim_deg {np.median(aim):.2f}",
                flush=True,
            )


def run(trials=600, seed=0, name="app", pool=None):
    out = {}
    for style in (*SHARE, "gone"):
        jobs = [(seed * 100_000 + i, style, name) for i in range(trials)]
        rows = pool.map(one, jobs, 25) if pool else map(one, jobs)
        rows = np.array([r for r in rows if r], float)
        out[style] = {
            "n": len(rows),
            "right": rows[:, 0].mean(),
            "wrong": rows[:, 1].mean(),
            "aim_deg": np.median(rows[:, 2]),
            "spot_px": np.nanmedian(rows[:, 3]),
        }
    out["mixed"] = {k: sum(out[s][k] * SHARE[s] for s in SHARE) for k in out["eye"]}
    return out


def main():
    from multiprocessing import Pool

    count = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    with Pool(2) as pool:
        if sys.argv[3:] in ([], ["learned"]):
            learned(max(4, count // 15), seed, pool)
        if sys.argv[3:] == ["learned"]:
            return
        for name in sys.argv[3:] or AIMS:
            for style, row in run(count, seed, name, pool).items():
                text = "  ".join(f"{k} {v:.2f}" for k, v in row.items())
                print(f"{name:12s} aims by {style:6s}  {text}", flush=True)


if __name__ == "__main__":
    main()
