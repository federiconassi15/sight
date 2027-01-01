"""Room depth and 3D selection of real objects along the finger."""

import cv2 as cv
import numpy as np

import gaze
import geometry
import pointing
from extras import ROOT, Runner

FILE = "yolo26s-depth.onnx"
SIDE = 384
# Median ratio to Kinect distances at this input size (NYUv2 rooms).
SCALE = 1.12


class Depth:
    """Distance map in meters. Loaded on first use inside a background job."""

    def __init__(self):
        self.model = None
        self.available = (ROOT / FILE).is_file()

    def __call__(self, frame):
        if self.model is None:
            self.model = Runner("depth384", FILE, False, threads=2)
        rgb = cv.resize(frame, (SIDE, SIDE), interpolation=cv.INTER_AREA)[:, :, ::-1]
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], np.float32) / 255
        raw = np.asarray(self.model(blob)[0], np.float32).squeeze() / SCALE
        if raw.ndim != 2 or not np.isfinite(raw).all():
            raise ValueError("Unexpected depth output")
        return raw


class Room:
    """Average the maps of a camera that stands still.

    Every map comes with its own overall scale and wobbles by some percent. What did
    not change is averaged, and everything is brought to the scale of that average.
    """

    KEEP = 24  # Number of maps the average reaches back.

    def __init__(self):
        self.mean = self.count = self.other = None

    def update(self, room):
        new = np.log(np.maximum(room, 0.05))
        if self.mean is None or self.mean.shape != new.shape:
            return self.restart(new, room)
        gap = new - self.mean
        shift = float(np.median(gap))
        for _ in range(4):
            # People who move must not decide about the scale.
            same = np.abs(gap - shift) < 0.12
            if same.mean() < 0.35:
                return self.restart(new, room)
            shift = float(np.mean(gap[same]))
        new = new - shift
        gap = new - self.mean
        same = np.abs(gap) < 0.12
        self.count = np.where(same, np.minimum(self.count + 1, self.KEEP), self.count)
        self.mean = np.where(same, self.mean + gap / self.count, self.mean)
        # What stays changed for several maps was moved and is learned anew.
        steady = ~same & (np.abs(new - self.other[0]) < 0.08)
        since = np.where(steady, self.other[1] + 1, 0)
        moved = since >= 8
        self.mean = np.where(moved, new, self.mean)
        self.count = np.where(moved, 1, self.count)
        self.other = new, np.where(moved, 0, since)
        return np.exp(np.where(same, self.mean, new)).astype(np.float32), True

    def restart(self, new, room):
        self.mean, self.count = new, np.ones(new.shape)
        self.other = new, np.zeros(new.shape)
        return room, False


def distance(depth, item, size):
    """Median distance of an object's own pixels."""
    h, w = depth.shape
    x, y, r, b = item.box
    gx = np.linspace(x, r, 13)[1:-1:1]
    gy = np.linspace(y, b, 13)[1:-1:1]
    points = np.array([(a, c) for c in gy for a in gx])
    inside = np.array([item.on_surface(p) for p in points])
    if inside.sum() < 8:
        # Without a mask the middle of a box is least likely to be background.
        inside = np.max(np.abs(points - [(x + r) / 2, (y + b) / 2]), axis=1) >= 0
        inside &= (np.abs(points[:, 0] - (x + r) / 2) < (r - x) / 4) & (
            np.abs(points[:, 1] - (y + b) / 2) < (b - y) / 4
        )
    cells = (points[inside] * [w, h] / size).astype(int)
    cells = np.clip(cells, 0, [w - 1, h - 1])
    return float(np.median(depth[cells[:, 1], cells[:, 0]]))


def solid(depth, item, size):
    """Whether a thing is seen whole, rather than a piece of furniture behind an arm."""
    h, w = depth.shape
    x, y, r, b = item.box
    points = np.stack(
        np.meshgrid(np.linspace(x, r, 9)[1:-1], np.linspace(y, b, 9)[1:-1])
    )
    a, c = np.clip(
        (points.reshape(2, -1).T * [w, h] / size).astype(int), 0, [w - 1, h - 1]
    ).T
    near, far = np.percentile(depth[c, a], [20, 80])
    return far < 1.35 * near


def clear(depth, joints, size, margin=0.35):
    """Remove the pointing hand from the map by filling in what surrounds it."""
    h, w = depth.shape
    scale = np.array([w, h]) / size
    span = max(1.5, float(np.ptp(joints * scale, axis=0).max()) * margin)
    hull = cv.convexHull(np.float32(joints * scale))
    inside = np.zeros((h, w), np.uint8)
    cv.fillConvexPoly(inside, np.int32(np.rint(hull)), 1)
    cell = int(np.ceil(span)) * 2 + 1
    inside = cv.dilate(inside, np.ones((cell, cell), np.uint8))
    ring = cv.dilate(inside, np.ones((cell + 2, cell + 2), np.uint8)) - inside
    around = depth[ring > 0]
    if not len(around):
        return depth
    # The background lies behind the hand, the sleeve is as close as the hand.
    result = depth.copy()
    result[inside > 0] = np.percentile(around, 65)
    return result


def sample(depth, point, size, reach=2, share=25):
    """Distance at a pixel, preferring the near side where an outline is mixed."""
    h, w = depth.shape
    x, y = np.clip((np.asarray(point) * [w, h] / size).astype(int), 0, [w - 1, h - 1])
    part = depth[max(0, y - reach) : y + reach + 1, max(0, x - reach) : x + reach + 1]
    return float(np.percentile(part, share))


class Limb:
    """Distances along an arm. They reveal whether it reaches into the room."""

    def __init__(self, depth, arm, size):
        wrist, elbow, _, shoulder = arm[:4]
        # Just before the wrist, where the sleeve is still wide enough to be measured.
        self.wrist = sample(depth, elbow + 0.88 * (wrist - elbow), size)
        self.elbow = sample(depth, elbow, size)
        self.shoulder = None if shoulder is None else sample(depth, shoulder, size)
        eye = arm[6] if len(arm) > 6 else None
        self.head = None if eye is None else sample(depth, eye, size, 3, 50)
        # The forearm continues into the hand at its own slope.
        slope = np.clip((self.wrist - self.elbow) / 0.88, -0.3, 0.3)
        self.hand = self.wrist + 0.4 * slope

    def settle(self, old, share=0.5, scaled=False):
        """Average the arm over consecutive maps, only its shape if scales differ."""
        wrist = self.wrist
        for name in ("elbow", "hand", "shoulder", "head", "wrist"):
            now, before = getattr(self, name), getattr(old, name)
            if now is None or before is None:
                continue
            if not scaled:
                before = before / old.wrist * wrist
            setattr(self, name, (1 - share) * now + share * before)

    def direction(self, arm, size, lens=None):
        """Unit vector along the arm, and how far the arm is from being bent."""
        focal, center = geometry.intrinsics(size, lens)
        wrist, elbow, _, shoulder = arm[:4]

        def place(p, z):
            return np.r_[(p - center) / focal * z, z]

        end = place(elbow + 0.88 * (wrist - elbow), self.wrist)
        joint = place(elbow, self.elbow)
        fore = end - joint
        fore /= max(1e-6, np.linalg.norm(fore))
        if shoulder is None or self.shoulder is None:
            return fore, 0.6
        whole = end - place(shoulder, self.shoulder)
        whole /= max(1e-6, np.linalg.norm(whole))
        straight = float(fore @ whole)
        # The whole arm is the longer and therefore steadier lever when straight.
        share = np.clip((straight - 0.7) / 0.2, 0, 1) * 0.6
        mixed = (1 - share) * fore + share * whole
        mixed = self.foreshorten(mixed / np.linalg.norm(mixed), arm)
        return mixed, float(np.clip(straight, 0.3, 1))

    def borrow(self, arm, tip, size, lens=None):
        """Fingertip and direction for a hand without 3D joints.

        The picture shows the way from wrist to fingertip, the arm its slope.
        """
        focal, center = geometry.intrinsics(size, lens)
        spot = np.r_[(tip - center) / focal, 1.0] * self.hand
        flat = (tip - arm[0]) / focal
        flat = flat / max(1e-9, np.linalg.norm(flat))
        slope = self.direction(arm, size, lens)[0][2]
        return spot, np.r_[flat * np.sqrt(max(0.0, 1 - slope**2)), slope]

    def foreshorten(self, ray, arm):
        """Steepen the slope when the arm looks shorter than the body allows.

        Depth models flatten thin limbs. Compared with shoulder to hip, an upper arm
        measures about 0.65 and a forearm 0.5, so a shorter look means it is tilted.
        """
        wrist, elbow, _, shoulder, *rest = arm
        trunk = rest[0] if rest else None
        slope = float(np.arcsin(np.clip(ray[2], -1, 1)))
        flat = np.linalg.norm(ray[:2])
        # The sign is only known from the depth map.
        if not trunk or trunk < 40 or abs(slope) < 0.1 or flat < 0.2:
            return ray
        upper = np.linalg.norm(elbow - shoulder) * (self.shoulder + self.elbow) / 2
        fore = np.linalg.norm(wrist - elbow) * (self.elbow + self.wrist) / 2
        seen = (upper + fore) / (1.12 * trunk * self.shoulder)
        tilt = float(np.arccos(np.clip(seen, 0.3, 1)))
        share = 0.6 * np.sin(tilt)
        if tilt > abs(slope):
            slope = np.sign(slope) * ((1 - share) * abs(slope) + share * tilt)
        return np.r_[ray[:2] / flat * np.cos(slope), np.sin(slope)]


def fuse(ray, limb, trust, span):
    """Correct the finger's slope in depth with the arm behind it.

    A small hand shows its direction across the picture well, but hardly whether it
    points away from the camera or toward it. The arm is a much longer lever.
    """
    ray = ray / max(1e-9, np.linalg.norm(ray))
    share = float(np.clip((95 - span) / 50, 0.15, 1.0)) * min(1.0, trust + 0.1)
    a, b = np.linalg.norm(ray[:2]), np.linalg.norm(limb[:2])
    if a > 0.4 and b > 0.4:
        along = float(ray[:2] @ limb[:2]) / (a * b)
        if along < 0.3:
            return ray  # The wrist is bent, so the arm tells little.
        slope = (1 - share) * np.arcsin(ray[2]) + share * np.arcsin(limb[2])
        return np.r_[ray[:2] / a * np.cos(slope), np.sin(slope)]
    mixed = (1 - share) * ray + share * limb
    length = np.linalg.norm(mixed)
    return ray if length < 0.3 else mixed / length


def sightline(ray, limb, arm, tip, size, lens=None):
    """Turn the finger direction toward the line from the eye through the fingertip.

    People put the fingertip on the line between their eye and the target. The finger
    and the arm themselves aim above it, so following them lands too high.
    """
    eye = arm[6] if len(arm) > 6 else None
    # The arm seen now may lack a shoulder that the distance map still had.
    if eye is None or arm[3] is None or limb.head is None or limb.shoulder is None:
        return ray
    focal, center = geometry.intrinsics(size, lens)
    # The head sits above the shoulders, whatever the map says about hair or a wall.
    away = np.clip(limb.head, 0.88 * limb.shoulder, 1.08 * limb.shoulder)
    line = tip - np.r_[(eye - center) / focal * away, away]
    reach = np.linalg.norm(line)
    wrist, elbow, shoulder = arm[0], arm[1], arm[3]
    bones = np.linalg.norm(elbow - shoulder) + np.linalg.norm(wrist - elbow)
    stretch = np.linalg.norm(wrist - shoulder) / max(1.0, bones)
    if reach < 0.25:
        return ray
    line /= reach
    share = SIGHT * np.clip((stretch - 0.6) / 0.25, 0, 1)
    # A finger that points somewhere else entirely is not aimed by eye.
    share *= np.clip((float(ray @ line) - 0.64) / 0.13, 0, 1)
    mixed = (1 - share) * ray + share * line
    return mixed / np.linalg.norm(mixed)


SIGHT = 0.8  # Trust in the line of sight with a stretched arm.


def at_hand(depth, joints, size, limb=None):
    """Distance of the hand in the map's own scale."""
    points = [joints[[0, 5, 9, 13, 17]].mean(0), *joints[[0, 5, 9]]]
    near = min(sample(depth, p, size, 1, 40) for p in points)
    # The map often misses a small hand and shows what lies behind it instead.
    if limb is not None and abs(near - limb.hand) > 0.12 * limb.hand:
        return limb.hand
    return near


STEPS = np.geomspace(0.06, 7.0, 90)
RNG = np.random.default_rng(0)
# Unit offsets of the finger directions that are tried around the measured one.
CONE = np.vstack([[0, 0], RNG.normal(size=(40, 2)).clip(-2, 2)])
# Remaining error of the finger direction in degrees, across and along the view.
ACROSS, ALONG = 3.0, 8.0


def bundle(ray):
    ray = ray / max(1e-9, np.linalg.norm(ray))
    side = np.array([-ray[1], ray[0], 0.0])
    if np.linalg.norm(side) < 0.15:
        side = np.array([1.0, 0.0, 0.0])
        spread = (ACROSS + ALONG) / 2, (ACROSS + ALONG) / 2
    else:
        spread = ACROSS, ALONG
    side = side - (side @ ray) * ray
    side /= np.linalg.norm(side)
    tilt = np.cross(ray, side)
    a, b = np.radians(CONE * spread).T
    rays = ray + np.outer(np.tan(a), side) + np.outer(np.tan(b), tilt)
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def land(depth, tip, rays, size, lens=None):
    """Walk along the rays from one or many fingertips until they pass a surface.

    Returns the pixel each ray lands on and its distance from the finger, NaN where a
    ray leaves the picture or never touches anything.
    """
    h, w = depth.shape
    focal, center = geometry.intrinsics(size, lens)
    start = np.broadcast_to(tip, rays.shape)
    points = start[:, None] + rays[:, None] * STEPS[None, :, None]
    z = points[..., 2]
    ahead = z > 0.12
    pixels = points[..., :2] / np.maximum(z, 0.12)[..., None] * focal + center
    cells = np.floor(pixels * [w, h] / size).astype(int)
    seen = ahead & np.all((cells >= 0) & (cells < [w, h]), axis=2)
    # Nothing is known once a ray has left the picture.
    seen = np.logical_and.accumulate(seen, axis=1)
    surface = depth[np.clip(cells[..., 1], 0, h - 1), np.clip(cells[..., 0], 0, w - 1)]
    gap = z - surface
    crossed = np.zeros_like(seen)
    # From in front of the surface to just behind it. A larger jump means the ray
    # passed behind a nearer object and may still land further on.
    limit = 0.12 + 1.5 * np.diff(STEPS)
    # A hand close to its target can already measure slightly behind the surface.
    gap[:, 0] = np.where(
        (gap[:, 0] >= 0) & (gap[:, 0] < 0.12 * start[:, 2]), -1e-6, gap[:, 0]
    )
    crossed[:, 1:] = (
        seen[:, 1:] & (gap[:, :-1] < 0) & (gap[:, 1:] >= 0) & (gap[:, 1:] < limit)
    )
    first = np.argmax(crossed, axis=1)
    hit = crossed.any(axis=1)
    rows = np.arange(len(rays))
    spots = np.where(hit[:, None], pixels[rows, first], np.nan)
    return spots, np.where(hit, STEPS[first], np.nan)


def heard(objects):
    """What each object counts. People hardly ever mean what is barely visible."""
    return np.array([FAINT if getattr(o, "faint", False) else 1.0 for o in objects])


FAINT = 0.03  # What something counts that only a close look found, until asked for.


def nearness(objects, spots, size):
    """Share of landing pixels each object explains, fading with distance to its box."""
    shares = np.zeros((len(objects), len(spots)))
    for i, o in enumerate(objects):
        x, y, r, b = o.box
        out = np.maximum(0, np.maximum([x, y] - spots, spots - [r, b]))
        away = np.linalg.norm(out, axis=1) / (SNAP * size[0])
        # A small object is a more likely target than the furniture around it.
        prior = 1 / (0.05 + np.sqrt(pointing.area(o.box) / (size[0] * size[1])))
        shares[i] = prior * np.exp(-0.5 * away**2) * (away < 2)
    shares *= heard(objects)[:, None]
    return shares / np.maximum(4.0, shares.sum(0))


def fit(objects, away, tips, rays, weights, size, lens=None):
    """Probability of each object, and how well each pose explains the scene.

    Someone who means an object aims near its middle. Every distance in the map is
    uncertain, so each pose gets its own guess of how far away the objects are.
    """
    if not objects:
        return np.zeros(0), np.ones(len(rays))
    focal, middle = geometry.intrinsics(size, lens)
    boxes = np.array([o.box for o in objects], float)
    z = np.asarray(away, float)[:, None] * np.exp(MAPS * _far[: len(rays)])
    spot = (boxes[:, :2] + boxes[:, 2:]) / 2
    sight = np.c_[(spot - middle) / focal, np.ones(len(objects))]
    gap = z[..., None] * sight[:, None] - np.broadcast_to(tips, rays.shape)
    far = np.linalg.norm(gap, axis=2)
    # Compare points equally far along the ray, side by side and one above the other.
    miss = rays * far[..., None] - gap
    half = (boxes[:, 2:] - boxes[:, :2]) / 2 / focal
    half = np.c_[half, half.min(1)][:, None] * z[..., None]
    spread = (np.radians(AIMED) * far[..., None]) ** 2 + NEAR**2 + (WITHIN * half) ** 2
    # Seen from the fingertip a near object covers a wide angle.
    cover = np.sqrt(spread[..., 0] * spread[..., 1]) / np.maximum(far, 0.05) ** 2
    likely = np.exp(-0.5 * (miss**2 / spread).sum(2)) / cover
    likely *= heard(objects)[:, None]
    shares = likely @ weights
    nothing = 1 / np.radians(NOTHING) ** 2
    return shares / (shares.sum() + nothing), likely.sum(0) + nothing


_far = np.random.default_rng(7).normal(size=1000).clip(-2.5, 2.5)
MAPS = 0.05  # Relative error between the distances of two things in one map.
AIMED = 5.0  # Degrees by which a pose may miss the middle of its target.
NEAR = 0.03  # Meters by which finger and boxes are off, which matters up close.
WITHIN = 0.4  # Part of the target's own size that people spread their aim over.
NOTHING = 30.0  # Degrees. Larger makes naming an object more likely.


def held(objects, holders):
    """Whether another hand is at each object. Holders are joints or lone wrists."""
    found = np.zeros(len(objects), bool)
    for i, o in enumerate(objects):
        x, y, r, b = o.box
        for p in holders:
            p = np.atleast_2d(p)
            # Of an arm only the wrist is known, a hand length from what it holds.
            room = (0.6 if len(p) == 1 else 0.1) * max(r - x, b - y)
            on = (p > [x - room, y - room]) & (p < [r + room, b + room])
            found[i] |= on.all(1).sum() >= min(2, len(p))
    return found


def touching(objects, away, tip, tips, size, lens=None):
    """From 0 to 1 how close each object is to the fingertip."""
    if not objects:
        return np.zeros(0)
    focal = geometry.intrinsics(size, lens)[0]
    boxes = np.array([o.box for o in objects], float)
    z = float(np.median(tips[:, 2]))
    out = np.maximum(0, np.maximum(boxes[:, :2] - tip, tip - boxes[:, 2:]))
    gap = np.linalg.norm(out / focal, axis=1) * z
    apart = np.log(np.maximum(away, 0.05) / max(z, 0.05))
    return np.exp(-0.5 * (gap / ARM) ** 2 - 0.5 * (apart / SAME) ** 2)


def glance(
    objects, away, lines, tips, rays, weights, size, lens=None, shown=0.0, wall=None
):
    """Probability of each object from the lines in the picture.

    Lines are (start, end, share) in pixels, end being the fingertip. The picture shows
    them exactly, so it proposes, while distances only rule out what cannot be: a finger
    that lies flat never means something meters behind it.
    """
    if not objects or not lines:
        return np.zeros(len(objects))
    tip = np.asarray(lines[0][1], float)
    x, y, r, b = np.array([o.box for o in objects], float).T
    t = np.linspace(0, 1, 9)[:, None]
    edge = (
        np.concatenate(
            [
                np.stack([x + t * (r - x), y + 0 * t], 2),
                np.stack([x + t * (r - x), b + 0 * t], 2),
                np.stack([x + 0 * t, y + t * (b - y)], 2),
                np.stack([r + 0 * t, y + t * (b - y)], 2),
            ]
        )
        - tip
    )
    middle = np.c_[(x + r) / 2, (y + b) / 2] - tip
    inside = (x <= tip[0]) & (tip[0] <= r) & (y <= tip[1]) & (tip[1] <= b)
    gap = np.where(inside, 0, np.linalg.norm(edge, axis=2).min(0)) / size[0]
    main = np.arctan2(middle[:, 1], middle[:, 0])
    # How wide each object looks from the fingertip, in degrees around its middle.
    turn = np.degrees(np.angle(np.exp(1j * (np.arctan2(*edge.T[::-1]).T - main))))
    low, high = np.minimum(turn.min(0), -1), np.maximum(turn.max(0), 1)
    low, high = np.where(inside, -60, low), np.where(inside, 60, high)
    score = np.zeros(len(objects))
    for start, _, share in lines:
        line = tip - start
        off = np.degrees(np.angle(np.exp(1j * (np.arctan2(line[1], line[0]) - main))))
        near = 1 / (1 + np.exp((low - off) / BLUR)) - 1 / (
            1 + np.exp((high - off) / BLUR)
        )
        score += share * np.maximum(near, 0) / (high - low)
    score *= np.exp(-gap / NEXT)
    # A finger may touch a picture, a screen or a map at any angle. Then the thing behind
    # the fingertip is meant when it is as far away as the finger.
    apart = np.log(np.maximum(away, 0.05) / max(float(tips[:, 2] @ weights), 0.05))
    if wall is not None:
        # What is right behind the fingertip counts, not the middle of a large thing.
        spot = np.log(max(wall, 0.05) / max(float(tips[:, 2] @ weights), 0.05))
        apart = np.maximum(np.abs(apart) * FAR_SIDE, abs(spot))
    root = np.sqrt((r - x) * (b - y) / (size[0] * size[1]))
    touch = inside * np.exp(-0.5 * (apart / LEVEL) ** 2) * TOUCH / (0.05 + root)
    # Slope of the poses and of the way to each object, away from the camera.
    focal, center = geometry.intrinsics(size, lens)
    z = np.asarray(away, float)[:, None] * np.exp(LOOSE * _far[: len(rays)])
    spot = (np.c_[(x + r) / 2, (y + b) / 2] - center) / focal
    way = z[..., None] * np.c_[spot, np.ones(len(spot))][:, None] - tips
    way /= np.maximum(np.linalg.norm(way, axis=2, keepdims=True), 1e-6)
    sight = tips / np.linalg.norm(tips, axis=1, keepdims=True)
    have, need = (rays * sight).sum(1), (way * sight).sum(2)
    # Which way it tilts is often mistaken, how much is not. Small differences are
    # measuring errors, while a flat finger and a thing meters behind it never fit.
    same = np.exp(-0.5 * ((have - need) / SLOPE) ** 4)
    size_only = np.exp(-0.5 * ((np.abs(have) - np.abs(need)) / SLOPE) ** 4)
    score *= (0.5 * same + 0.5 * size_only) @ weights
    # Touching explains a finger only as far as nothing else lies along it: a hand held in
    # front of a cupboard points at the phone on top of it.
    others = score.sum() - score
    score += touch * EMPTY / (EMPTY + INSTEAD * others)
    # What the other hand holds up to the finger is hardly ever there by chance.
    score *= 1 + HELD * shown
    score *= heard(objects)
    return score / (score.sum() + EMPTY)


BLUR = 6.0  # Degrees by which a line in the picture may miss an object.
NEXT = 0.35  # Things further along the line are less likely, as a share of the width.
TOUCH = 0.004  # Chance that a finger in front of a thing touches it, by its size.
FAR_SIDE = 0.5  # What the distance of the whole thing counts then.
INSTEAD = 40.0  # What a thing along the finger takes away from touching another one.
LEVEL = 0.1  # Relative difference in distance within which that can be.
HELD = 200.0  # How much likelier something held up to the fingertip is.
ARM = 0.06  # Meters within which that counts.
SAME = 0.25  # Relative difference in distance within which it counts.
LOOSE = 0.15  # Relative error between the distances of finger and object.
SLOPE = 0.4  # Error of the slope of a pose.
EMPTY = 0.002  # Larger makes naming an object less likely.
FULL = 0.4  # Share of the poses in view from which the picture counts fully.
LEAST = 0.3  # What the picture counts when no pose stays in view.
PICTURE = 0.75  # Share of the picture lines in the final choice.


def center(spots, weights):
    """Weighted median of landing pixels."""
    result = np.empty(2)
    for k in (0, 1):
        order = np.argsort(spots[:, k])
        total = np.cumsum(weights[order])
        result[k] = spots[order[np.searchsorted(total, 0.5 * total[-1])], k]
    return result


SNAP = 0.05  # Snap distance as a share of the picture width.
LARGE = 0.45  # Anything filling more of the picture is background, not a target.


class Sight3D:
    """Collect evidence over time for what the finger is aimed at."""

    def __init__(self):
        self.strict = 1.0  # How many times surer it must be before it names something.
        self.reset()

    def reset(self):
        self.stamp = None
        self.votes = {}
        self.hits = 0.0
        self.spot = None

    def update(self, stamp, objects, spots, size, weights=None, fits=None, look=None):
        """Return the chosen object and landing pixel, or None for either."""
        keep = 0.0
        if self.stamp is not None and 0 <= stamp - self.stamp < 0.4:
            keep = float(np.exp(-(stamp - self.stamp) / 0.22))
        else:
            self.reset()
        self.stamp = stamp
        if weights is None:
            weights = np.full(len(spots), 1 / len(spots))
        landed = np.isfinite(spots[:, 0])
        # People mostly point at things in view, so of two poses that look the same
        # the one that reaches something is likelier.
        weights = weights * np.where(landed, 1, AWAY)
        weights = weights / weights.sum()
        good, weights = spots[landed], weights[landed]
        self.hits = keep * self.hits + (1 - keep) * weights.sum()
        objects = [
            o for o in objects if pointing.area(o.box) < LARGE * size[0] * size[1]
        ]
        shares = nearness(objects, good, size) @ weights
        if fits is not None:
            # Two views of the same poses: what they aim at and where they land.
            chances = np.array([fits[o.id] for o in objects]).reshape(-1, 3)
            shares = MIX * chances[:, 0] + (1 - MIX) * shares
            # The picture counts less when most poses lead out of the view.
            # Next to the fingertip it does not matter where the poses lead.
            inview = np.maximum(min(1.0, landed.mean() / FULL), chances[:, 2])
            trust = PICTURE * (LEAST + (1 - LEAST) * inview)
            shares = (1 - trust) * shares + trust * chances[:, 1]
        if look is not None and len(objects):
            more, none = gaze.favor(objects, look[:2], size, look[2])
            rest = max(0.0, 1 - shares.sum()) * none
            shares = shares * more / max(1e-9, (shares * more).sum() + rest)
        fresh = {o.id: v for o, v in zip(objects, shares)}
        self.votes = {
            k: keep * self.votes.get(k, 0) + (1 - keep) * v for k, v in fresh.items()
        }
        best = max(objects, key=lambda o: self.votes[o.id], default=None)
        lands = self.hits >= HITS and len(good) > 0
        if fits is not None:
            # A smaller chance is enough when nothing else comes close.
            lead = sorted(self.votes.values())[-2:]
            clear = len(lead) < 2 or lead[1] >= LEAD * lead[0]
            least = self.strict * (FAIR if clear else SURE)
            sure = best is not None and self.votes[best.id] >= least
        else:
            sure = lands and best and self.votes[best.id] >= CHOOSE * self.hits
        if not lands:
            # The best object may still be known while the exact spot is not.
            self.spot = None
            return (best, None) if sure else (None, None)
        middle = center(good, weights)
        near = self.spot is not None and np.linalg.norm(middle - self.spot) < 200
        self.spot = self.spot + (1 - keep) * (middle - self.spot) if near else middle
        return (best if sure else None), self.spot


HITS = 0.4  # Share of plausible directions that must reach a surface.
AWAY = 0.35  # Likelihood of a direction that reaches nothing in view.
MIX = 0.5  # Trust in the aim compared with the landing spot.
SURE = 0.3  # Probability from which an object is named.
FAIR = 0.25  # The same when it is far ahead of all others.
LEAD = 3.0  # How many times likelier it is than the next one then.
CHOOSE = 0.2  # Evidence needed to name an object rather than show only the spot.


def on_screen(ray, uv, was=False):
    """Whether a finger aims at the monitor rather than something in the room."""
    toward = -ray[2] / max(1e-9, np.linalg.norm(ray))
    margin = 0.35 if was else 0.25
    return (
        toward > (0.32 if was else 0.44)
        and bool(np.all(uv > -margin))
        and bool(np.all(uv < 1 + margin))
    )
