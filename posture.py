"""Likely 3D poses of a pointing arm and the directions they aim in.

One camera sees where joints are in the picture but hardly how far away they are. The
bones have known lengths compared with the torso, so every joint can only lie at one
of two distances. Many such poses are tried and weighed by the distance map and by the
direction of the finger. What most of the good poses aim at is the target.
"""

import numpy as np

import geometry

COUNT = 600
# Lengths as a share of body scale, where shoulder to hip measures 0.5.
UPPER, FORE, HAND, TRUNK = 0.29, 0.26, 0.18, 0.5
BY_EYE = 0.75  # How often people put the fingertip on the line from eye to target.
OWN = 2.5  # Degrees by which people themselves miss.
DEPTHS = 0.09  # Relative error of measured distances along the arm.
FINGER = 12.0  # Degrees of error of the measured finger direction.

_rng = np.random.default_rng(4)
_noise = _rng.normal(size=(12, COUNT)).clip(-2.5, 2.5)
_signs = np.where(_rng.uniform(size=(3, COUNT)) < 0.5, -1.0, 1.0)
_style = (np.arange(COUNT) + 0.5) / COUNT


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


def poses(arm, limb, tip, ray, size, lens=None):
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
    aim = finger.copy()
    if eye is not None:
        e = (z + scale * (0.1 * n[5] - 0.03))[:, None] * sight(eye)
        if limb.head is not None:
            score += tail(np.log(e[:, 2] / limb.head) / 0.08)
        line = d - e
        line /= np.linalg.norm(line, axis=1, keepdims=True)
        by_eye = _style < BY_EYE
        aim[by_eye] = line[by_eye]
        # Nobody aims by eye with a finger that points somewhere else.
        apart = np.degrees(np.arccos(np.clip((finger * line).sum(1), -1, 1)))
        score += np.where(by_eye, tail(np.maximum(apart - 25, 0) / 12), 0)
    aim = aim + np.radians(OWN) * n[6:9].T
    aim /= np.linalg.norm(aim, axis=1, keepdims=True)
    weight = np.exp(score - score.max())
    return d, aim, weight / weight.sum()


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
