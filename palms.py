"""Palm-first tracking. No body landmarks or labels enter the hand model."""

from time import monotonic

import cv2 as cv
import numpy as np

from extras import PALM, Runner
from sharp import grown


def palm_span(p):
    """Palm size in pixels that survives a hand pointing toward the camera."""
    return max(
        np.linalg.norm(p[9] - p[0]),
        np.linalg.norm(p[5] - p[17]),
        np.linalg.norm(p[17] - p[0]),
    )


def same_hand(p, q, limit=0.42):
    """Two estimates of one hand share a wrist or have most joints together."""
    span = max(palm_span(p), palm_span(q))
    return (
        np.linalg.norm(p[0] - q[0]) < limit * span
        or np.median(np.linalg.norm(p - q, axis=1)) < 0.5 * span
    )


def attach(p, arms):
    """Forearm that a hand belongs to, or None.

    The body model places the wrist at the cuff, which can be half a palm away.
    """
    options = []
    for arm in arms:
        wrist, elbow = arm[:2]
        fore = np.linalg.norm(wrist - elbow)
        limit = 1.1 * palm_span(p) + 0.3 * fore
        away = np.linalg.norm(p[0] - wrist)
        # Measured from the elbow, the hand lies about one forearm out.
        if away < limit and np.linalg.norm(p[9] - elbow) > 0.6 * fore:
            options.append((away / limit, arm))
    return min(options, key=lambda o: o[0])[1] if options else None


def anchors():
    grids = []
    for n, count in ((24, 2), (12, 6)):
        xy = np.indices((n, n))[::-1].reshape(2, -1).T
        grids.append(np.repeat((xy + 0.5) * 192 / n, count, axis=0))
    return np.vstack(grids).astype(np.float32)


CENTERS = anchors()


def decode(outputs, scale, pad, least=0.55):
    offsets, logits = sorted(outputs, key=lambda a: -a.shape[-1])
    score = 1 / (1 + np.exp(-np.clip(logits.reshape(-1), -50, 50)))
    ids = np.flatnonzero(score > least)
    if not len(ids):
        return []
    raw = offsets[0, ids]
    origin = CENTERS[ids] - pad
    boxes = raw[:, :4].copy()
    boxes[:, :2] += origin - boxes[:, 2:] * 0.5
    keep = cv.dnn.NMSBoxes(boxes.tolist(), score[ids].tolist(), least, 0.29)
    points = (raw[:, 4:].reshape(-1, 7, 2) + origin[:, None]) / scale
    return [points[i] for i in np.asarray(keep).ravel()[:2]]


# Palm points of an open hand reaching up, in hand lengths from the wrist.
TEMPLATE = np.array(
    [
        [0, 0],
        [-0.12, -0.46],
        [0, -0.5],
        [0.1, -0.47],
        [0.2, -0.42],
        [-0.15, -0.1],
        [-0.27, -0.25],
    ]
)


def around(p):
    """Center and half side of a square with some room around the joints."""
    low, high = p.min(0), p.max(0)
    return (low + high) / 2, 0.65 * max(24, *(high - low))


def arm_view(arm, shape):
    """Square around the hand expected at the end of a forearm, and a rough palm."""
    wrist, elbow, size = arm[:3]
    along = wrist - elbow
    length = max(1.0, np.linalg.norm(along))
    # A forearm reaching toward or away from the camera looks short.
    hand = max(0.5 * length, 0.2 * size, 20.0)
    side = max(72.0, 3 * hand)
    center = wrist + along / length * 0.5 * hand
    h, w = shape[:2]
    a, b = np.clip(center - side / 2, 0, [w - 1, h - 1]).astype(int)
    c, d = np.clip(center + side / 2, 1, [w, h]).astype(int)
    u = -along / length
    turn = np.array([[-u[1], u[0]], [u[0], u[1]]]).T
    return (a, b, c, d), wrist + hand * TEMPLATE @ turn.T


# Other crops of the same hand. A hand seen from its edge or a small blurred one is
# often recognized in only a few of them.
VIEWS = [
    (0.0, 1.0),
    (-0.44, 1.1),
    (0.44, 1.1),
    (0.0, 1.3),
    (-0.75, 1.2),
    (0.75, 1.2),
]
HOLD = 0.35  # Seconds a hand may be carried without readable joints.
COASTING = 0.5  # Confidence of such joints.
ALONE = 0.34  # Mean score at which the second joint model needs no confirmation.
KEPT = 0.27  # The same for a hand it is already following.
STATE = ("refined", "confidence", "label", "extra")


def look(world, frame, seed, initial, views, enough=0.86):
    """Best answer of the joint model over several crops. Stops once it is sure."""
    best = None
    for turn, zoom in views:
        # The plain first crop keeps the call compatible with simple models.
        xyz = world(frame, seed, initial, *((turn, zoom) if turn or zoom != 1 else ()))
        if xyz is None:
            continue
        if best is None or world.confidence > best[1][1]:
            best = xyz, [getattr(world, k, None) for k in STATE]
        if best[1][1] >= enough:
            break
    if best is None:
        return None
    for k, value in zip(STATE, best[1]):
        setattr(world, k, value)
    return best[0]


class Palms:
    full = None  # The same picture with all the detail the camera has.

    def __init__(self, accelerated):
        self.det = Runner("palm", PALM, accelerated)
        self.last = []
        self.good = []
        self.before = []
        self.refreshed = -1
        self.stamp = -1
        self.tile = 0
        self.next_tile = 0
        self.turn = 0
        self.next_arm = 0
        self.loose = []  # Hands that only the second joint model could read.
        self.pose = None  # Second joint model, called with a frame and boxes.

    def detect(self, frame, least=0.55):
        h, w = frame.shape[:2]
        ratio = 192 / max(h, w)
        dims = np.maximum(1, np.rint([w * ratio, h * ratio]).astype(int))
        x, y = (192 - dims) // 2
        rgb = np.zeros((192, 192, 3), np.uint8)
        rgb[y : y + dims[1], x : x + dims[0]] = cv.resize(
            frame,
            tuple(dims),
            interpolation=cv.INTER_AREA if ratio < 1 else cv.INTER_LINEAR,
        )[:, :, ::-1]
        return decode(
            self.det(rgb[None].astype(np.float32) / 255), ratio, np.array([x, y]), least
        )

    def ahead(self, p, now):
        """Where a tracked hand should be by now, continuing its last movement."""
        when, poses = self.before or (0, [])
        gap = self.stamp - when
        if not 0.004 < gap < 0.14 or not poses:
            return p
        moves = [np.median(p - q, axis=0) for q in poses]
        move = min(moves, key=np.linalg.norm)
        span = palm_span(p)
        if not 0.08 * span < np.linalg.norm(move) < 2.5 * span:
            return p
        return p + move * min(1.5, (now - self.stamp) / gap)

    def detailed(self, frame):
        """Best picture of this frame, and how many times larger it is."""
        if self.full is None:
            return frame, 1.0
        return self.full, self.full.shape[1] / frame.shape[1]

    def second(self, frame, middle, reach, looks=1):
        """Joints of the second model in a square, centered again for another look."""
        frame, share = self.detailed(frame)
        for _ in range(looks):
            box = np.r_[middle - reach, middle + reach] * share
            points, scores = self.pose(frame, bboxes=[box])
            p, s = np.asarray(points[0], float) / share, np.clip(scores[0], 0, 1)
            middle, reach = around(p)
        return p, s

    def trust(self, frame, world, known, arm, results):
        """Take a hand from the body model, too small or odd for the other models."""
        p, s = known
        if self.pose:
            q, t = self.second(frame, *around(p))
            if t.mean() > ALONE and same_hand(q, p, 0.5):
                p, s = q, np.maximum(s, t)
        if attach(p, [arm]) is None or any(same_hand(p, old) for old, *_ in results):
            return
        results.append((p, s, None, (0, 0.0), world.picture(frame, p)))

    def coast(self, seed, arm, now, results):
        """Carry a hand along with its palm while the joints are briefly unreadable."""
        for _, (p, _, xyz, label, extra) in reversed(self.good):
            move = seed[[0, 1, 2, 3, 4]].mean(0) - p[[0, 5, 9, 13, 17]].mean(0)
            moved = p + move
            if (
                np.linalg.norm(move) > 1.5 * palm_span(p)
                or attach(moved, [arm]) is None
            ):
                continue
            if any(same_hand(moved, old) for old, *_ in results):
                continue
            # The old picture is no new evidence about the fingers.
            extra = extra and (*extra[:2], None)
            results.append((moved, np.full(21, COASTING), xyz, label, extra))
            return

    def run(self, frame, world, arms=()):
        now = monotonic()
        tracked = self.last if now - self.stamp < 0.14 else []
        refresh = not tracked or now - self.refreshed > 0.14
        results = []

        def estimate(points, initial, least=0.74, views=VIEWS[:1]):
            for seed in points:
                xyz = look(world, frame, seed, initial, views)
                if xyz is None:
                    continue
                if world.confidence < 0.9:
                    # A second crop centered on the new joints settles weak starts,
                    # other angles rescue a hand that is about to be lost.
                    first = xyz, [getattr(world, k, None) for k in STATE]
                    again = None
                    if initial:
                        again = look(world, frame, world.refined, False, VIEWS[:1])
                    elif world.confidence < 0.75:
                        again = look(world, frame, seed, False, VIEWS[1:3])
                    if again is not None and world.confidence >= first[1][1]:
                        xyz = again
                    else:
                        for k, value in zip(STATE, first[1]):
                            setattr(world, k, value)
                # Starting needs more evidence than keeping a hand. Dropping and
                # finding it again makes every joint jump.
                if world.confidence < (least if initial else 0.55):
                    continue
                p = world.refined
                span = palm_span(p)
                if span < 10 or np.max(np.linalg.norm(p - p[0], axis=1)) > 5.5 * span:
                    continue
                if any(same_hand(p, old) for old, *_ in results):
                    continue
                extra = getattr(world, "extra", None)
                results.append(
                    (p, np.full(21, world.confidence), xyz, world.label, extra)
                )
                if len(results) == 2:
                    break

        for p in tracked:
            count = len(results)
            guess = self.ahead(p, now)
            estimate([guess], False)
            if len(results) == count:
                # It stopped or turned. Look around where it was last seen.
                loose = self.pose and any(p is q for q in self.loose)
                views = VIEWS[:1] if loose else VIEWS
                estimate([p], False, views=views[guess is p : 5])
                if len(results) == count and loose:
                    q, s = self.second(frame, *around(guess))
                    if s.mean() > KEPT and same_hand(q, guess, 1.0):
                        s = s * max(1.0, 0.33 / s.mean())
                        extra = world.picture(frame, q)
                        results.append((q, s, None, (0, 0.0), extra))
        if (refresh or len(results) < len(tracked)) and len(results) < 2:
            fresh = self.detect(frame)
            self.refreshed = now
            estimate(
                [
                    a
                    for a in fresh
                    if not any(
                        np.linalg.norm(a[0] - p[0]) < 0.52 * palm_span(p)
                        for p, *_ in results
                    )
                ],
                True,
            )
        # Far hands are too small for the whole picture. The body shows where to zoom.
        lost = [arm for arm in arms if not any(attach(p, [arm]) for p, *_ in results)]
        if lost and len(results) < 2 and (self.good or now >= self.next_arm):
            self.turn += 1
            arm = lost[self.turn % len(lost)]
            # First where a hand was a moment ago, otherwise the arms take turns.
            for _, hand in self.good:
                arm = attach(hand[0], lost) or arm
            (a, b, c, d), rough = arm_view(arm, frame.shape)
            count = len(results)
            known = arm[7] if len(arm) > 7 else None
            if known is not None:
                # The body model saw this hand, so the joints start from there.
                estimate([known[0]], False, views=VIEWS[:1])
                if len(results) == count:
                    self.trust(frame, world, known, arm, results)
            if len(results) == count and min(c - a, d - b) > 24:
                hand = np.linalg.norm(rough[2] - rough[0]) * 2
                # At the end of an arm even a weak response is a hand.
                full, share = self.detailed(frame)
                left, top, right, low = grown((a, b, c, d), share)
                near = self.detect(full[top:low, left:right], 0.12)
                seeds = [(q + [left, top]) / share for q in near]
                seeds = [q for q in seeds if np.linalg.norm(q[0] - arm[0]) < hand]
                count = len(results)
                views = VIEWS[:3] if self.pose and seeds else VIEWS
                estimate(seeds[:1] or [rough], True, 0.6, views if seeds else VIEWS[:2])
                if len(results) == count and self.pose:
                    # A hand holding something has no visible palm to detect, but the
                    # second joint model can still place it.
                    size = 2.2 * np.linalg.norm(rough[2] - rough[0])
                    p, s = self.second(frame, rough[2], size, 2)
                    estimate([p], False, views=VIEWS[:1])
                    if (
                        len(results) == count
                        and s.mean() > ALONE
                        and attach(p, [arm]) is not None
                        and not any(same_hand(p, old) for old, *_ in results)
                    ):
                        extra = world.picture(frame, p)
                        results.append((p, s, None, (0, 0.0), extra))
                if len(results) == count and seeds:
                    self.coast(seeds[0], arm, now, results)
                if len(results) == count:
                    # Hidden hands need no search on every frame.
                    self.next_arm = now + 0.09
        # A small hand may cover only a few cells of the full-frame detector.
        # Alternate overlapping tiles while looking for an absent second hand.
        if len(results) < 2 and now >= self.next_tile and max(frame.shape[:2]) >= 600:
            h, w = frame.shape[:2]
            side = min(min(h, w), round(max(h, w) * 0.62))
            left = round((w - side) * (self.tile % 3) / 2)
            top = round((h - side) * (self.tile % 3) / 2)
            self.tile += 1
            self.next_tile = now + (0.16 if results else 0.045)
            seeds = self.detect(frame[top : top + side, left : left + side])
            estimate(
                [
                    a + [left, top]
                    for a in seeds
                    if not any(
                        np.linalg.norm(a[0] + [left, top] - p[0]) < 0.52 * palm_span(p)
                        for p, *_ in results
                    )
                ],
                True,
            )
        for hand in results:
            if hand[1][0] > COASTING and hand[2] is not None:
                self.good = [g for g in self.good if not same_hand(g[1][0], hand[0])]
                self.good.append((now, hand))
        self.good = [g for g in self.good if now - g[0] < HOLD]
        self.before = self.stamp, self.last
        self.stamp = now
        self.last = [p for p, *_ in results]
        self.loose = [p for p, _, xyz, *_ in results if xyz is None]
        return results


def behind(p, xyz):
    """Compare projected finger depth with the interpolated wrist/knuckle surface."""
    mask = np.zeros(21, bool)
    span = np.linalg.norm(xyz[0] - xyz[9])
    if span < 1e-6:
        return mask
    tips = np.array([3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20])
    for a, b in ((5, 9), (9, 13), (13, 17)):
        u, v = p[a] - p[0], p[b] - p[0]
        det = u[0] * v[1] - u[1] * v[0]
        if abs(det) < 4:
            continue
        rel = p[tips] - p[0]
        i = (rel[:, 0] * v[1] - rel[:, 1] * v[0]) / det
        j = (rel[:, 1] * u[0] - rel[:, 0] * u[1]) / det
        plane = xyz[0, 2] + i * (xyz[a, 2] - xyz[0, 2]) + j * (xyz[b, 2] - xyz[0, 2])
        mask[tips] |= (
            (i >= -0.05)
            & (j >= -0.05)
            & (i + j <= 1.05)
            & (xyz[tips, 2] > plane + 0.055 * span)
        )
    # Also mark distal links blocked by a nearer segment of the same curled finger.
    width = 0.13 * np.linalg.norm(p[9] - p[0])
    for k in (1, 5, 9, 13, 17):
        axis = p[k + 1] - p[k]
        distal = p[k + 2 : k + 4] - p[k]
        t = np.clip(distal @ axis / max(1.0, axis @ axis), 0.0, 1.0)
        depth = xyz[k, 2] + t * (xyz[k + 1, 2] - xyz[k, 2])
        mask[k + 2 : k + 4] |= (
            np.linalg.norm(distal - t[:, None] * axis, axis=1) < width
        ) & (xyz[k + 2 : k + 4, 2] > depth + 0.05 * span)
    return mask
