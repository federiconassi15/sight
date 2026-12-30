"""Likely 3D poses of a pointing arm and the directions they aim in.

One camera sees where joints are in the picture but hardly how far away they are. The
bones have known lengths compared with the torso, so every joint can only lie at one
of two distances. Many such poses are tried and weighed by the distance map and by the
direction of the finger. What most of the good poses aim at is the target.
"""

import json

import numpy as np

import geometry

COUNT = 600
# Lengths as a share of body scale, where shoulder to hip measures 0.5.
UPPER, FORE, HAND, TRUNK = 0.29, 0.26, 0.18, 0.5
BY_EYE = 0.75  # How often people put the fingertip on the line from eye to target.
OWN = 2.5  # Degrees by which people themselves miss.
DEPTHS = 0.09  # Relative error of measured distances along the arm.
LEVER = 0.5  # Share of the whole arm in the aim of people who do not aim by eye.
FINGER = 12.0  # Degrees of error of the measured finger direction.

_rng = np.random.default_rng(4)
_noise = _rng.normal(size=(12, COUNT)).clip(-2.5, 2.5)
_signs = np.where(_rng.uniform(size=(3, COUNT)) < 0.5, -1.0, 1.0)
# Half of the poses aim along the line of sight, the others along the finger.
BY_SIGHT = np.arange(COUNT) % 2 == 0


def tail(z):
    """Log weight of an error in standard deviations, forgiving large mistakes."""
    return -2.5 * np.log1p(z * z / 4)


def joint(before, sight, length, sign):
    """Points on lines of sight at a given bone length from the joint before."""
    along = before @ sight
    square = sight @ sight
    root = along**2 - square * ((before**2).sum(1) - length**2)
    # A bone that looks too long for its length lies flat to the camera.
    lack = np.sqrt(np.maximum(-root, 0) / square) / length
    z = (along + sign * np.sqrt(np.maximum(root, 0))) / square
    return np.maximum(z, 0.05)[:, None] * sight, lack


def poses(arm, limb, tip, ray, size, lens=None, share=None):
    """Fingertips, directions and weights of likely poses, or None if unknown."""
    wrist, elbow, _, shoulder, trunk = arm[:5]
    if shoulder is None or limb.shoulder is None:
        return None
    eye = arm[6] if len(arm) > 6 else None
    focal, center = geometry.intrinsics(size, lens)

    def sight(p):
        return np.r_[(np.asarray(p, float) - center) / focal, 1.0]

    n = _noise
    z = limb.shoulder * np.exp(0.04 * n[0])
    if trunk:
        scale = trunk / focal[1] * z / TRUNK * np.exp(0.07 * n[1])
        scale = np.clip(scale, 0.45, 1.6)
    else:
        scale = 0.93 * np.exp(0.13 * n[1])
    a = z[:, None] * sight(shoulder)
    b, lack1 = joint(a, sight(elbow), UPPER * scale * np.exp(0.06 * n[2]), _signs[0])
    c, lack2 = joint(b, sight(wrist), FORE * scale * np.exp(0.06 * n[3]), _signs[1])
    d, lack3 = joint(c, sight(tip), HAND * scale * np.exp(0.09 * n[4]), _signs[2])
    score = tail(lack1 / 0.25) + tail(lack2 / 0.25) + tail(lack3 / 0.4)
    score += tail(np.log(b[:, 2] / limb.elbow) / DEPTHS)
    score += tail(np.log(c[:, 2] / limb.wrist) / DEPTHS)
    finger = d - c
    finger /= np.linalg.norm(finger, axis=1, keepdims=True)
    angle = np.degrees(np.arccos(np.clip(finger @ ray, -1, 1)))
    score += 1.4 * tail(angle / FINGER)
    # Arms are mostly stretched while pointing.
    whole = np.linalg.norm(c - a, axis=1) / ((UPPER + FORE) * scale)
    score += tail((1 - np.minimum(whole, 1)) / 0.15)
    # A stretched arm is a longer and steadier pointer than the finger alone.
    lever = d - a
    lever /= np.linalg.norm(lever, axis=1, keepdims=True)
    straight = np.clip((np.minimum(whole, 1) - 0.8) / 0.15, 0, 1)[:, None] * LEVER
    aim = (1 - straight) * finger + straight * lever
    aim /= np.linalg.norm(aim, axis=1, keepdims=True)
    if eye is not None:
        e = (z + scale * (0.1 * n[5] - 0.03))[:, None] * sight(eye)
        if limb.head is not None:
            score += tail(np.log(e[:, 2] / limb.head) / 0.08)
        line = d - e
        line /= np.linalg.norm(line, axis=1, keepdims=True)
        by_eye = BY_SIGHT
        aim[by_eye] = line[by_eye]
        # Nobody aims by eye with a finger that points somewhere else.
        apart = np.degrees(np.arccos(np.clip((finger * line).sum(1), -1, 1)))
        score += np.where(by_eye, tail(np.maximum(apart - 25, 0) / 12), 0)
        share = BY_EYE if share is None else share
        score += np.log(np.where(by_eye, share, 1 - share))
    aim = aim + np.radians(OWN) * n[6:9].T
    aim /= np.linalg.norm(aim, axis=1, keepdims=True)
    weight = np.exp(score - score.max())
    return d, aim, weight / weight.sum()


def held_out(arm):
    """How clearly an arm is stretched out to show something, 0 if it is not.

    An arm that hangs down or is bent does something else. This tells where people point
    when the hand is too small, too blurred or turned the wrong way to be read.
    """
    wrist, elbow, size, shoulder, _, rests = arm[:6]
    if shoulder is None or rests:
        return 0.0
    upper, fore = elbow - shoulder, wrist - elbow
    length = np.linalg.norm(upper) + np.linalg.norm(fore)
    if length < SHORT * size or np.linalg.norm(fore) < 0.25 * length:
        return 0.0  # It points at the camera or away from it, the picture tells little.
    straight = np.linalg.norm(wrist - shoulder) / length
    raised = np.degrees(np.arctan2(abs(fore[0]), fore[1]))
    if straight < STRAIGHT or raised < RAISED:
        return 0.0
    return float(straight)


def finger_of(arm):
    """Hand joints where a stretched arm must have them, the index finger in line."""
    wrist, elbow = arm[:2]
    p = wrist + np.linspace(0, 1, 21)[:, None] * PAST * (wrist - elbow)
    p[8] = wrist + PAST * (wrist - elbow)
    for i, share in ((5, 0.5), (9, 0.5), (17, 0.45)):
        p[i] = wrist + share * PAST * (wrist - elbow)
    return p


SHORT = 0.5  # Shortest arm by the size of the body in the picture.
STRAIGHT = 0.84  # Distance from shoulder to wrist by the length of the arm.
RAISED = 60  # Degrees between the forearm and straight down.
PAST = 0.62  # Length of hand and finger by that of the forearm.


def lines(arm, knuckle, tip, share=None):
    """Lines in the picture that end at the fingertip, with their shares."""
    share = BY_EYE if share is None else share
    eye = arm[6] if len(arm) > 6 else None
    rest = [np.asarray(knuckle, float), np.asarray(arm[3], float)]
    if eye is None:
        share = 0
    found = [(v, tip, (1 - share) / 2) for v in rest]
    return found + ([(np.asarray(eye, float), tip, share)] if share else [])


def likeliest(weights, count=120):
    """The few poses that matter, enough to find the exact spot quickly."""
    top = np.argpartition(-weights, count)[:count]
    return top, weights[top] / weights[top].sum()


def middle(rays, weights):
    """Direction in the thick of the likely ones."""
    ray = weights @ rays
    for _ in range(3):
        ray = ray / max(1e-9, np.linalg.norm(ray))
        near = weights * np.exp(-(1 - rays @ ray) / 0.03)
        if near.sum() < 1e-6:
            break
        ray = near @ rays
    return ray / max(1e-9, np.linalg.norm(ray))


class Style:
    """Learn whether this person aims by eye or along the finger.

    Every time a finger rests on something, one of the two explains better why. The
    evidence adds up over days, and slowly fades in case somebody else takes over.
    """

    START = float(np.log(BY_EYE / (1 - BY_EYE)))

    def __init__(self, path=None):
        self.path, self.odds = path, self.START
        self.key, self.since, self.done, self.values = None, 0.0, False, []
        try:
            self.odds = float(np.clip(json.loads(path.read_text())["odds"], -3, 3))
        except (AttributeError, OSError, ValueError, KeyError, TypeError):
            pass

    @property
    def share(self):
        """Probability that the next gesture is aimed by eye."""
        return float(np.clip(1 / (1 + np.exp(-self.odds)), 0.05, 0.95))

    def evidence(self, weights, explains):
        """How much better the scene is explained by aiming by eye."""
        parts = [
            (weights[m] @ explains[m]) / max(1e-9, weights[m].sum())
            for m in (BY_SIGHT, ~BY_SIGHT)
        ]
        return float(np.log(max(1e-9, parts[0]) / max(1e-9, parts[1])))

    def watch(self, stamp, key, value):
        """Count every rest of the finger once. Returns True when it was counted."""
        if key != self.key or self.values and stamp - self.last > 0.4:
            self.key, self.since, self.done, self.values = key, stamp, False, []
        self.last = stamp
        self.values.append(value)
        if self.done or key is None or stamp - self.since < 0.6:
            return False
        self.done = True
        self.learn(float(np.median(self.values)))
        return True

    def learn(self, value):
        self.odds = 0.985 * self.odds + float(np.clip(value, -1.5, 1.5))
        self.odds = float(np.clip(self.odds, -3, 3))
        if self.path is not None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps({"odds": round(self.odds, 3)}))
            except OSError:
                pass  # Without a place to store it the next start begins anew.
