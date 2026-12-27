"""Five independent neural extension scores, anatomical checks and short hand tracks."""

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

WEIGHTS = [
    np.asarray(a)
    for a in json.loads(Path(__file__).with_name("digits.json").read_text())
]
PROFILE = Path.home() / ".local/share/sight/open-hand.npy"


def geometry(q):
    palm = max(1e-6, np.linalg.norm(q[9] - q[0]))
    bones = np.diff(q[1:].reshape(5, 4, 3), axis=1)
    lengths = np.linalg.norm(bones, axis=2) / palm
    direction = bones / np.maximum(np.linalg.norm(bones, axis=2, keepdims=True), 1e-7)
    cos = np.sum(direction[:, :2] * direction[:, 1:], axis=2)
    reach = (
        np.linalg.norm(bones.sum(1), axis=1) / palm / np.maximum(lengths.sum(1), 1e-6)
    )
    radial = np.linalg.norm(q[4::4] - q[0], axis=1) / palm
    spread = np.zeros(5)
    spread[0] = np.linalg.norm(q[4] - q[5]) / palm
    return np.column_stack([cos, reach, radial, spread, [1, 0, 0, 0, 0]]), lengths


def calibrate(q):
    features, lengths = geometry(q)
    if (
        min(features[1:, 2]) < 0.8
        or min(features[1:, 3]) < 1.24
        or features[0, 4] < 0.38
    ):
        return "Open all fingers and spread thumb"
    PROFILE.parent.mkdir(parents=True, exist_ok=True)
    np.save(PROFILE, np.column_stack([lengths, features[:, 3:5]]))
    return "Hand proportions saved"


def scores(q, profile=None):
    x, lengths = geometry(q)
    reliable = (
        (lengths.min(1) > 0.035) & (lengths.max(1) < 0.89) & (x[:, :2].min(1) > -0.87)
    )
    if profile is not None:
        ratio = lengths / np.maximum(profile[:, :3], 0.01)
        reliable &= (ratio.min(1) > 0.45) & (ratio.max(1) < 1.9)
        x[:, 3] *= np.clip([1.32, 1.8, 1.9, 1.8, 1.62] / profile[:, 3], 0.83, 1.18)
        x[0, 4] *= np.clip(0.65 / profile[0, 4], 0.75, 1.35)
    a, b, c, d = WEIGHTS
    probability = 1 / (1 + np.exp(-(np.tanh(x @ a + b) @ c + d).ravel()))
    return probability, reliable


@dataclass
class Track:
    uid: int
    p: np.ndarray
    stamp: float
    v: np.ndarray = field(default_factory=lambda: np.zeros(2))
    history: deque = field(default_factory=lambda: deque(maxlen=3))
    trail: deque = field(default_factory=lambda: deque(maxlen=32))
    last_valid: object = None

    def update(self, p, s, now):
        dt = now - self.stamp
        delta = p[0] - self.p[0]
        if 0.003 < dt < 0.2:
            self.v = 0.55 * self.v + 0.45 * delta / dt
        if self.last_valid is None:
            self.last_valid = np.full(21, -100.0)
        seen = s > 0.28
        self.last_valid[seen] = now
        hidden = (~seen) & (now - self.last_valid < 0.105)
        if hidden.any() and seen[0]:
            p, s = p.copy(), s.copy()
            p[hidden] = self.p[hidden] + delta
            s[hidden] = 0.33
        self.stamp, self.p = now, p.copy()
        self.trail.append((now, p[8].copy()))
        return p, s, hidden

    def motion(self, scale):
        pts = [p for t, p in self.trail if self.stamp - t < 0.32]
        if len(pts) < 4:
            return ""
        dx, dy = (pts[-1] - pts[0]) / scale
        if abs(dx) > 1.4 and abs(dx) > abs(dy) * 2:
            return "Swipe right" if dx > 0 else "Swipe left"
        if abs(dy) > 1.4 and abs(dy) > abs(dx) * 2:
            return "Swipe down" if dy > 0 else "Swipe up"
        return ""


def associate(poses, tracks, now):
    # Compare predicted wrists and all five knuckles. Match each track at most once.
    candidates = []
    for i, (p, s) in enumerate(poses):
        for t in tracks:
            dt = now - t.stamp
            if dt > 0.32:
                continue
            palm = max(40, np.linalg.norm(p[9] - p[0]))
            joints = [0, 5, 9, 13, 17]
            residual = p[joints] - t.p[joints] - t.v * min(dt, 0.1)
            cost = np.median(np.linalg.norm(residual, axis=1)) / palm
            if cost < 1.35:
                candidates.append((cost, i, t.uid, t))
    matches = {}
    taken = set()
    for _, i, uid, t in sorted(candidates):
        if i not in matches and uid not in taken:
            matches[i] = t
            taken.add(uid)
    return matches
