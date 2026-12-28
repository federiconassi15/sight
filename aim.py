"""Per-camera pointing calibration. All outputs live in video coordinates."""

import tempfile
from collections import deque
from pathlib import Path

import numpy as np

# Follow a serpentine path. Three extra targets are never used for fitting.
GRID = np.array(
    [
        [x, y]
        for j, y in enumerate((0.14, 0.50, 0.86))
        for x in ((0.12, 0.5, 0.88) if j != 1 else (0.88, 0.5, 0.12))
    ]
)
CHECKS = np.array([[0.32, 0.68], [0.69, 0.31], [0.46, 0.39]])
TARGETS = np.vstack((GRID, CHECKS))
DEFAULT = Path.home() / ".local" / "share" / "sight" / "point-v3.npz"


def features(p, d, size):
    # The fingertip can move even at constant angle. Preserve origin, direction
    # and foreshortening separately until we have observed the user's motion.
    tip = p[8] / size
    palm = max(8.0, np.linalg.norm(p[9] - p[0]), np.linalg.norm(p[5] - p[17]))
    offset = (p[8] - p[5]) / palm
    slope = d[:2] / max(0.38, -float(d[2]))
    return np.concatenate([tip, d[:2], slope, offset, p[0] / size])


def fit(groups):
    """Select a predictor per axis by held-out target error plus within-hold noise."""
    centers = np.array([np.median(g, axis=0) for g in groups])
    cols = centers.shape[1]
    if len(centers) != len(GRID) or not np.isfinite(centers).all():
        return None
    scale = centers.std(0)
    mean = centers.mean(0)
    z = (centers - mean) / np.maximum(scale, 0.001)
    spread = np.vstack([g - c for g, c in zip(groups, centers)])
    # Ridge candidates include direct image alignment for those who sight
    # along their finger, angular aiming and combined position/angle models.
    subsets = [
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),
        (8, 9),
        (0, 1, 2, 3),
        (0, 1, 4, 5),
        (0, 1, 6, 7),
        (6, 7, 8, 9),
        tuple(range(cols)),
    ]
    for k in range(10, cols, 2):
        subsets.extend(
            [(k, k + 1), (0, 1, k, k + 1), (2, 3, k, k + 1), (6, 7, k, k + 1)]
        )
    options = []
    for ids in subsets:
        if max(ids) >= cols or np.any(scale[list(ids)] < 0.008):
            continue
        x = z[:, ids]
        for penalty in (0.001, 0.35, 2.0):
            transform = np.linalg.solve(x.T @ x + np.eye(len(ids)) * penalty, x.T)
            weights = np.zeros((cols, 2))
            weights[list(ids)] = (transform @ (GRID - 0.5)) / scale[list(ids), None]
            intercept = 0.5 - mean @ weights
            leverage = np.diag(x @ transform) + 1 / len(GRID)
            residual = (centers @ weights + intercept - GRID) / np.maximum(
                0.02, 1 - leverage[:, None]
            )
            jitter = np.percentile(np.abs(spread @ weights), 80, axis=0)
            score = np.sqrt(np.mean(residual**2, axis=0)) + jitter + len(ids) * 0.001
            if np.isfinite(score).all():
                options.append((score, np.vstack([weights, intercept])))
    if not options:
        return None
    matrix = []
    for axis in range(2):
        ranked = sorted(options, key=lambda o: o[0][axis])
        best = ranked[0][0][axis]
        if best > 0.135:
            return None
        close = [o for o in ranked[:4] if o[0][axis] <= best + 0.012]
        matrix.append(
            np.average(
                [m[:, axis] for _, m in close],
                axis=0,
                weights=[1 / (s[axis] + 0.003) ** 2 for s, _ in close],
            )
        )
    result = np.column_stack(matrix)
    if (
        np.max(np.abs(np.column_stack([centers, np.ones(len(GRID))]) @ result - GRID))
        > 0.125
    ):
        return None
    return result


class Kalman:
    """Independent constant-velocity axes with shared motion uncertainty."""

    def __init__(self):
        self.x = None
        self.P = np.diag([0.001, 0.3])
        self.sigma = 0.02

    def update(self, observation, dt, noise):
        if self.x is None:
            self.x = np.array([observation, np.zeros(2)])
            return observation
        dt = float(np.clip(dt, 0.005, 0.12))
        f = np.array([[1.0, dt], [0.0, 0.70]])
        self.x = f @ self.x
        delta = observation - self.x[0]
        motion = min(1.0, np.linalg.norm(delta) / 0.09)
        q = (0.001 + motion**2 * 0.09) ** 2
        pred = f @ self.P @ f.T + np.diag([q, q / dt**2])
        gain = pred[:, 0] / (pred[0, 0] + noise**2)
        self.x += np.outer(gain, delta)
        self.P = pred - np.outer(gain, pred[0])
        self.sigma = np.sqrt(max(0, self.P[0, 0])) + min(
            0.04, float(np.linalg.norm(delta)) * 0.22
        )
        return self.x[0].copy()


def blend(hand, other, confidence):
    discrepancy = np.linalg.norm(hand - other)
    weight = min(0.8, confidence) * max(0.0, 1 - discrepancy / 0.24)
    return hand + weight * (other - hand), weight


class Aim:
    def __init__(self, path=DEFAULT):
        self.path = Path(path)
        self.matrix = None
        self.body_matrix = None
        self.corrections = np.empty((0, 4))
        self.testing = False
        self.targets = TARGETS
        self.quality = 0.0
        self.bias = np.zeros(2)
        self.uncertainty = 0.025
        self.error = None
        self.samples = None
        self.candidate = None
        self.errors = []
        self.weights = []
        self.aspect = None
        self.size = None
        self.reset()
        try:
            with np.load(path, allow_pickle=False) as data:
                m = data["matrix"]
                if m.shape == (11, 2) and np.isfinite(m).all():
                    self.error = float(data["error"])
                    self.aspect = float(data["aspect"])
                    self.matrix = m
                    if "body" in data and data["body"].shape == (23, 2):
                        self.body_matrix = data["body"]
                    if "bias" in data:
                        self.bias = data["bias"]
                    if "local" in data:
                        self.corrections = data["local"]
        except (OSError, KeyError, ValueError, TypeError):
            pass

    def reset(self):
        self.buffer = deque(maxlen=36)
        self.recent = deque(maxlen=3)
        self.cursor = None
        self.filter = Kalman()
        self.stamp = None
        self.skip_until = 0

    @property
    def ready(self):
        if len(self.buffer) < 6 or self.buffer[-1][0] - self.buffer[0][0] < 0.16:
            return False
        group = np.array([v for _, v, _ in self.buffer])
        group = group[:, :4]
        noise = np.percentile(abs(group - np.median(group, 0)), 80, axis=0)
        return bool(noise[:2].max() < 0.025 and noise[2:4].max() < 0.085)

    def check(self):
        self.start()
        self.testing = True
        self.targets = np.array(
            [[0.25, 0.25], [0.75, 0.75], [0.25, 0.75], [0.75, 0.25], [0.5, 0.5]]
        ) + np.random.default_rng().uniform(-0.105, 0.105, (5, 2))

    def start(self):
        self.testing = False
        self.targets = TARGETS
        self.samples = [] if self.samples is None else None
        self.reset()
        self.candidate = None
        self.errors = []
        self.weights = []

    def undo(self):
        if not self.samples:
            return "At first marker"
        self.samples.pop()
        self.weights.pop()
        if self.errors:
            self.errors.pop()
        if len(self.samples) < len(GRID):
            self.candidate = None
        self.reset()
        return "Repeat this marker"

    def compatible(self, size):
        return self.matrix is not None and abs(size[0] / size[1] - self.aspect) < 0.025

    def persist(self, matrix, error, aspect, body, bias, local=()):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.path.parent) as temp:
            file = Path(temp) / "aim.npz"
            np.savez(
                file,
                matrix=matrix,
                error=error,
                aspect=aspect,
                body=body if body is not None else [],
                bias=bias,
                local=np.asarray(local).reshape(-1, 4),
            )
            file.replace(self.path)

    def adjustment(self, uv):
        if not len(self.corrections):
            return self.bias
        offsets = self.corrections[:, :2] - uv
        w = np.exp(-np.sum(offsets**2, axis=1) / 0.046)
        return w @ self.corrections[:, 2:] / max(1.0, w.sum())

    def correct(self, xy):
        if self.cursor is None or not self.compatible(self.size):
            return "Calibrate P and point first"
        delta = xy / self.size - self.cursor
        if np.linalg.norm(delta) > 0.23:
            return "Large error. Recalibrate P"
        center = self.cursor - self.adjustment(self.cursor)
        bias = np.clip(self.adjustment(center) + 0.55 * delta, -0.14, 0.14)
        keep = np.linalg.norm(self.corrections[:, :2] - center, axis=1) > 0.055
        local = np.vstack([self.corrections[keep][-23:], np.r_[center, bias]])
        try:
            self.persist(
                self.matrix, self.error, self.aspect, self.body_matrix, bias, local
            )
        except OSError:
            return "Could not save correction"
        self.bias = bias
        self.corrections = local
        self.reset()
        return "Aim correction saved"

    def project(self, p, d, size, stamp, body=None, confidence=0.0, screen=None):
        if self.stamp == stamp and self.cursor is not None:
            return self.cursor * size
        if self.stamp is not None and stamp - self.stamp > 0.25:
            self.reset()
        dt = 0.04 if self.stamp is None else np.clip(stamp - self.stamp, 0.005, 0.12)
        self.stamp = stamp
        self.size = size
        raw = features(p, d, size)
        extra = np.full(12, np.nan)
        if body is not None and confidence > 0.18:
            extra[:10] = body
        if screen is not None:
            extra[10:] = screen
        full = np.r_[raw, extra]
        self.quality = 0.0
        if self.samples is not None and stamp >= self.skip_until:
            self.buffer.append((stamp, full, confidence))
            while len(self.buffer) > 6 and stamp - self.buffer[0][0] > 0.40:
                self.buffer.popleft()
        if self.compatible(size) and not getattr(self, "direct", False):
            uv = np.r_[raw, 1] @ self.matrix
            if self.body_matrix is not None:
                used = np.any(self.body_matrix[:-1] != 0, axis=1)
                if np.isfinite(full[used]).all():
                    fused = np.r_[np.nan_to_num(full), 1] @ self.body_matrix
                    uv, self.quality = blend(
                        uv, fused, confidence if used[10:20].any() else 0.8
                    )
            uv += self.adjustment(uv)
        else:
            # Direct cursor mode is predictable without a measured screen mapping.
            uv = raw[:2].copy()
        self.recent.append(uv)
        goal = np.median(self.recent, axis=0) if len(self.recent) == 3 else uv
        noise = 0.011 + min(0.025, self.error or 0.02) * 0.32
        self.cursor = self.filter.update(goal, dt, noise)
        self.uncertainty = float(
            np.clip(self.filter.sigma + (self.error or 0.025) * 0.45, 0.007, 0.055)
        )
        return self.cursor * size

    def save(self):
        if self.samples is None or not self.ready:
            return "Hold steady until the cross turns green"
        block = np.array([v for _, v, _ in self.buffer])
        self.weights.append(float(np.median([w for _, _, w in self.buffer])))
        self.buffer.clear()
        self.skip_until = self.stamp + 0.18
        self.samples.append(block)
        n = len(self.samples)
        if self.testing:
            # Score the actual displayed estimate including smoothing and local corrections.
            self.errors.append(
                float(np.linalg.norm((self.cursor - self.targets[n - 1]) * self.size))
            )
            if n < len(self.targets):
                self.reset()
                return "Next marker"
            self.samples = None
            self.testing = False
            self.reset()
            return f"5 targets   mean {np.mean(self.errors):.1f} px   worst {max(self.errors):.1f} px"
        if n == len(GRID):
            self.candidate = fit([v[:, :10] for v in self.samples])
            if self.candidate is None:
                self.samples = None
                return "Inconsistent aim. Press P to retry"
            return "Check accuracy on three new targets"
        if n > len(GRID):
            guess = np.r_[np.median(block[:, :10], 0), 1] @ self.candidate
            err = np.linalg.norm((guess - TARGETS[n - 1]) * self.size) / np.linalg.norm(
                self.size
            )
            self.errors.append(float(err))
        if n < len(TARGETS):
            return "Next marker"
        holds = self.samples
        self.samples = None
        error = float(np.mean(self.errors))
        if error > 0.055 or max(self.errors) > 0.09:
            return f"Miss {error:.1%} of diagonal. Not saved. P to retry"
        aspect = self.size[0] / self.size[1]
        body = None
        worst = max(self.errors)
        # Compare eye, arm, physical projection and joint fits independently.
        # Missing eyes must not invalidate an otherwise useful arm measurement.
        for extra in (
            (10, 11, 18, 19),
            tuple(range(12, 18)),
            (20, 21),
            tuple(range(10, 20)),
            tuple(range(10, 22)),
        ):
            ids = list(range(10)) + list(extra)
            groups = [g[:, ids][np.isfinite(g[:, ids]).all(1)] for g in holds]
            if min(map(len, groups)) < 3:
                continue
            choice = fit(groups[: len(GRID)])
            if choice is None or not np.any(choice[10:-1]):
                continue
            mapped = np.zeros((23, 2))
            mapped[ids + [22]] = choice
            misses = []
            for g, t, conf in zip(
                groups[len(GRID) :], CHECKS, self.weights[len(GRID) :]
            ):
                x = np.r_[np.median(g, 0), 1]
                estimate, _ = blend(
                    np.r_[x[:10], 1] @ self.candidate,
                    x @ choice,
                    conf if mapped[10:20].any() else 0.8,
                )
                misses.append(
                    np.linalg.norm((estimate - t) * self.size)
                    / np.linalg.norm(self.size)
                )
            if np.mean(misses) + 0.001 < error and max(misses) <= worst:
                body = mapped
                error = float(np.mean(misses))
                worst = max(misses)
        try:
            self.persist(self.candidate, error, aspect, body, np.zeros(2))
        except OSError:
            return "Could not save aim profile"
        self.corrections = np.empty((0, 4))
        self.matrix = self.candidate
        self.body_matrix = body
        self.bias = np.zeros(2)
        self.error = error
        self.aspect = aspect
        self.reset()
        mode = "hand + body" if body is not None else "hand"
        return f"Calibrated {mode}   mean miss {error:.1%} of video diagonal"
