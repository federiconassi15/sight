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
    samples = np.asarray(q).reshape(-1, 21, 3)
    measurements = [geometry(v) for v in samples]
    features, lengths = (np.median(x, axis=0) for x in zip(*measurements))
    if not np.isfinite(samples).all() or lengths.min() < 0.035 or lengths.max() > 0.89:
        return "Show the entire hand clearly"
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


PALM = np.array([0, 5, 9, 13, 17])
MEMORY = 0.065  # Seconds over which finger evidence adds up.
LIMIT = 4.0  # One frame counts no more than this, in log odds.
CLEAR = 1.3  # Log odds that a finger needs before the reading changes.
SETTLE = 0.1  # Seconds a change waits for the fingers that are still undecided.


def transport(old, new, visible):
    # Similarity fit in the palm plane. Reject flips, extreme zoom and poor fits.
    ids = PALM[visible[PALM]]
    if len(ids) < 3 or 0 not in ids:
        return None
    a, b = old[ids] - old[0], new[ids] - new[0]
    denom = float((a * a).sum())
    if denom < 64:
        return None
    x = float((a * b).sum()) / denom
    y = float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()) / denom
    if not 0.64 < x * x + y * y < 1.56:
        return None
    guess = (old - old[0]) @ np.array([[x, y], [-y, x]]) + new[0]
    if (
        np.max(np.linalg.norm(guess[ids] - new[ids], axis=1))
        > 0.21 * np.linalg.norm(b, axis=1).max()
    ):
        return None
    return guess


def reconcile(p, s, refined, quality):
    """Use a fresh independent crop prediction only when palm anchors agree."""
    palm = max(9, np.linalg.norm(p[9] - p[0]))
    err = np.linalg.norm(refined - p, axis=1) / palm
    anchors = PALM[s[PALM] > 0.32]
    if (
        quality < 0.85
        or len(anchors) < 3
        or not np.isfinite(err).all()
        or np.median(err[anchors]) > 0.17
    ):
        return p, s
    weight = (err < 0.32) * np.clip(0.68 - s, 0, 0.52)
    # Downweight missing joints even for a confident whole-hand prediction.
    recover = (s <= 0.28) & (np.arange(21) % 4 != 1) & (np.arange(21) > 0)
    for k in range(2, 21):
        if recover[k] and (
            s[k - 1] <= 0.28
            and not recover[k - 1]
            or np.linalg.norm(refined[k] - refined[k - 1]) > 0.83 * palm
        ):
            recover[k] = False
    weight[recover] = 1
    return p + weight[:, None] * (refined - p), np.where(recover, 0.34, s)


def ahead(p, s):
    """How far the index fingertip reaches past the others, in palm lengths.

    People point with the other fingers half curled, which looks open to a finger
    counter. The index finger that stands out tells pointing apart.
    """
    palm = max(1e-6, np.linalg.norm(p[9] - p[0]), np.linalg.norm(p[17] - p[5]))
    length = np.linalg.norm(np.diff(p[5:9], axis=0), axis=1).sum()
    if min(s[0], s[5], s[8]) < 0.28 or np.linalg.norm(p[8] - p[5]) < 0.95 * length:
        return 0.0
    reach = np.linalg.norm(p[[8, 12, 16, 20]] - p[0], axis=1) / palm
    return float(reach[0] - reach[1:].max())


STANDS_OUT = 0.4  # From here on a hand points. Other gestures hardly ever get there.
LEADS = 1.0  # Log odds from which the picture shows a pointing hand.
OPEN = -2.5  # Below this the picture clearly shows something else.


def together(straight, odds):
    """Chances that four fingers are stretched, from the joints and from the picture."""
    if straight is None:
        return 1 / (1 + np.exp(-odds))
    joints = np.clip(np.asarray(straight, float), 0.01, 0.99)
    joints = np.log(joints / (1 - joints))
    mixed = 0.6 * joints + 0.4 * np.clip(odds, -LIMIT, LIMIT)
    return 1 / (1 + np.exp(-mixed))


@dataclass
class Track:
    uid: int
    p: np.ndarray
    stamp: float
    v: np.ndarray = field(default_factory=lambda: np.zeros(2))
    history: deque = field(default_factory=lambda: deque(maxlen=3))
    last_valid: object = None

    filters: dict = field(default_factory=dict)
    ray: object = None
    straight: object = None
    pointing: float = -1.0
    evidence: object = None
    reading: object = None
    pending: tuple = (None, 0.0)
    lead: object = None

    def read(self, odds, now):
        """Fingers that are open, from the log odds of the last few frames.

        A finger changes only on clear evidence. While any finger is in between, the
        change waits a moment, so opening a hand does not count through 2, 3 and 4.
        """
        last, value = self.evidence or (-1, None)
        dt = now - last
        if odds is not None:
            fresh = np.clip(np.asarray(odds, float), -LIMIT, LIMIT)
            if value is None or not 0 < dt < 0.3:
                value, self.reading = fresh, None
            else:
                value = value + (1 - np.exp(-dt / MEMORY)) * (fresh - value)
            self.evidence = now, value
        elif value is None or dt > 0.3:
            return None
        clear, open_ = abs(value) > CLEAR, value > 0
        if self.reading is None:
            self.reading = tuple(map(bool, open_))
        # An undecided finger stays as it was.
        found = tuple(map(bool, np.where(clear, open_, self.reading)))
        if found != self.pending[0]:
            self.pending = found, now
        if clear.all() or now - self.pending[1] > SETTLE:
            self.reading = found
        return self.reading

    def leads(self, odds, now):
        """Steady log odds that the index finger stands out, None when unknown."""
        last, value = self.lead or (-1, None)
        dt = now - last
        if odds is not None and len(odds) > 5:
            fresh = float(np.clip(odds[5], -LIMIT, LIMIT))
            if value is None or not 0 < dt < 0.3:
                value = fresh
            else:
                value += (1 - np.exp(-dt / MEMORY)) * (fresh - value)
            self.lead = now, value
        elif value is None or dt > 0.3:
            return None
        return value

    @property
    def others(self):
        """Whether the picture clearly shows a second open finger, the thumb aside."""
        return self.evidence is not None and bool((self.evidence[1][2:] > CLEAR).any())

    def points(self, straight, now, spread=False):
        """Steady decision whether only the index finger is stretched out."""
        fresh = np.asarray(straight, float)
        last, value = self.straight or (-1, fresh)
        dt = now - last
        rate = 1 - np.exp(-dt / 0.12) if 0 < dt < 0.3 else 1.0
        value = value + rate * (fresh - value)
        self.straight = now, value
        index, others = value[0], np.sort(value[1:])
        clear = index > 0.55 and others[1] < 0.5 and others[2] < 0.7
        # Keep pointing through short misreadings unless the hand really changes.
        held = 0 < now - self.pointing < 0.6 and index > 0.35 and others[1] < 0.75
        if clear:
            self.pointing = now
        return bool(clear or (held and not spread))

    def smooth(self, points, valid, now):
        """Keep 2D and wrist-relative 3D filters local to this hand."""
        dim = points.shape[1]
        scale = max(
            1e-6,
            float(np.linalg.norm(points[9] - points[0])),
            float(np.linalg.norm(points[5] - points[17])),
        )
        if not valid[[0, 5, 9, 17]].all() or not np.isfinite(points).all():
            self.filters.pop(dim, None)
            return points
        previous, bank = self.filters.get(dim, (-1, None))
        dt = now - previous
        if bank is None or not 0 < dt <= 0.16:
            bank = {
                "on": np.zeros(22, bool),
                "x": np.zeros((22, dim)),
                "raw": np.zeros((22, dim)),
                "v": np.zeros((22, dim)),
                "scale": scale,
            }
            dt = 1 / 45
        self.filters[dim] = (now, bank)
        # The palm average is steadier than the wrist, which every joint would copy.
        # It moves in fixed units and the joints around it in palm lengths.
        anchor = valid & np.isin(np.arange(21), PALM)
        root = points[anchor].mean(0)
        if not np.array_equal(anchor, bank.get("anchor", anchor)):
            bank["on"][:] = False
        bank["anchor"] = anchor
        bank["scale"] += 0.25 * (scale - bank["scale"])
        reach = bank["scale"]
        middle = root / (100.0 if dim == 2 else 0.1)
        raw = np.vstack([(points - root) / reach, middle])
        # Joints of a folded finger hide behind each other and are partly guessed.
        # They cannot travel far, so steady them more until the finger opens.
        folded = np.zeros(22, bool)
        for k in range(5, 21, 4):
            folded[k + 1 : k + 4] = np.linalg.norm(raw[k + 3] - raw[k]) < 0.55
        folded[2:5] = folded[5:21].sum() >= 9 and np.linalg.norm(raw[4] - raw[5]) < 0.6
        low = np.where(folded, 0.9, 2.2)[:, None]
        gain = np.where(folded, 1.6, 5.0)[:, None]
        rate = 1 / (1 + 1 / (2 * np.pi * 2.0 * dt))
        bank["v"] += rate * ((raw - bank["raw"]) / dt - bank["v"])
        alpha = 1 / (1 + 1 / (2 * np.pi * (low + gain * abs(bank["v"])) * dt))
        known = np.r_[valid, True]
        fresh = known & ~bank["on"]
        bank["v"][fresh] = 0
        alpha[fresh] = 1
        bank["x"] += alpha * (raw - bank["x"])
        bank["raw"], bank["on"] = raw, known
        steady = bank["x"][:21] * reach + bank["x"][21] * (100.0 if dim == 2 else 0.1)
        return np.where(valid[:, None], steady, points)

    def steady_ray(self, ray, now):
        """One Euro filter on the pointing direction. Fast turns pass unfiltered."""
        last, value, speed = self.ray or (-1, None, 0.0)
        dt = now - last
        if value is None or not 0 < dt <= 0.16:
            self.ray = now, ray, 0.0
            return ray
        turn = float(np.linalg.norm(ray - value)) / dt
        speed += (turn - speed) / (1 + 1 / (2 * np.pi * 2.0 * dt))
        alpha = 1 / (1 + 1 / (2 * np.pi * (1.5 + 3.0 * speed) * dt))
        value = value + alpha * (ray - value)
        value = value / max(1e-8, np.linalg.norm(value))
        self.ray = now, value, speed
        return value

    def update(self, p, s, now, measured=None):
        dt = now - self.stamp
        delta = p[0] - self.p[0]
        if 0.003 < dt < 0.2:
            self.v = 0.55 * self.v + 0.45 * delta / dt
        if self.last_valid is None:
            self.last_valid = np.full(21, -100.0)
        if dt > 0.16:
            self.history.clear()
        seen = (s if measured is None else measured) > 0.28
        guessed = (~seen) & (s > 0.28)
        hidden = (s <= 0.28) & (now - self.last_valid < 0.105)
        if hidden.any():
            estimate = transport(
                self.p, p, seen & (self.last_valid >= self.stamp - 0.105)
            )
            if estimate is None:
                hidden[:] = False
            else:
                p, s = p.copy(), s.copy()
                for k in np.flatnonzero(hidden):
                    # Attach a missing distal chain to its moving visible parent.
                    offset = (
                        p[k - 1] - estimate[k - 1]
                        if k % 4 != 1 and k > 0 and s[k - 1] > 0.28
                        else 0
                    )
                    p[k] = estimate[k] + offset
                    s[k] = 0.33
        self.last_valid[seen] = now
        hidden |= guessed
        self.stamp, self.p = now, p.copy()
        return p, s, hidden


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
