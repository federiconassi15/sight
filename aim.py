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


class Aim:
    def __init__(self, path=DEFAULT):
        self.path = Path(path)
        self.matrix = None
        self.error = None
        self.samples = None
        self.candidate = None
        self.errors = []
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
        except (OSError, KeyError, ValueError, TypeError):
            pass

    def reset(self):
        self.buffer = deque(maxlen=36)
        self.recent = deque(maxlen=3)
        self.cursor = None
        self.stamp = None
        self.skip_until = 0

    @property
    def ready(self):
        if len(self.buffer) < 6 or self.buffer[-1][0] - self.buffer[0][0] < 0.16:
            return False
        group = np.array([v for _, v in self.buffer])
        noise = np.percentile(abs(group - np.median(group, 0)), 80, axis=0)
        return bool(noise[:2].max() < 0.025 and noise[2:4].max() < 0.085)

    def start(self):
        self.samples = [] if self.samples is None else None
        self.reset()
        self.candidate = None
        self.errors = []

    def undo(self):
        if not self.samples:
            return "At first marker"
        self.samples.pop()
        if self.errors:
            self.errors.pop()
        if len(self.samples) < len(GRID):
            self.candidate = None
        self.reset()
        return "Repeat this marker"

    def compatible(self, size):
        return self.matrix is not None and abs(size[0] / size[1] - self.aspect) < 0.025

    def project(self, p, d, size, stamp):
        if self.stamp == stamp and self.cursor is not None:
            return self.cursor * size
        if self.stamp is not None and stamp - self.stamp > 0.25:
            self.reset()
        dt = 0.04 if self.stamp is None else np.clip(stamp - self.stamp, 0.005, 0.12)
        self.stamp = stamp
        self.size = size
        raw = features(p, d, size)
        if self.samples is not None and stamp >= self.skip_until:
            self.buffer.append((stamp, raw))
            while len(self.buffer) > 6 and stamp - self.buffer[0][0] > 0.40:
                self.buffer.popleft()
        if self.compatible(size):
            uv = np.r_[raw, 1] @ self.matrix
        else:
            # Approximate centered webcam. Mirror horizontal motion towards the display.
            uv = raw[:2] + 0.32 * raw[4:6]
            uv[0] = 1 - uv[0]
        self.recent.append(uv)
        if self.cursor is None:
            self.cursor = uv
        else:
            # Reject isolated spikes, damp small tremors and follow deliberate moves.
            goal = np.median(self.recent, axis=0) if len(self.recent) == 3 else uv
            delta = np.linalg.norm(goal - self.cursor)
            cutoff = 1.35 + min(18, delta * 150)
            self.cursor = self.cursor + (1 - np.exp(-2 * np.pi * dt * cutoff)) * (
                goal - self.cursor
            )
        return self.cursor * size

    def save(self):
        if self.samples is None or not self.ready:
            return "Hold steady until the cross turns green"
        block = np.array([v for _, v in self.buffer])
        self.buffer.clear()
        self.skip_until = self.stamp + 0.18
        self.samples.append(block)
        n = len(self.samples)
        if n == len(GRID):
            self.candidate = fit(self.samples)
            if self.candidate is None:
                self.samples = None
                return "Inconsistent aim. Press P to retry"
            return "Check accuracy on three new targets"
        if n > len(GRID):
            guess = np.r_[np.median(block, 0), 1] @ self.candidate
            err = np.linalg.norm((guess - TARGETS[n - 1]) * self.size) / np.linalg.norm(
                self.size
            )
            self.errors.append(float(err))
        if n < len(TARGETS):
            return "Next marker"
        self.samples = None
        error = float(np.mean(self.errors))
        if error > 0.055 or max(self.errors) > 0.09:
            return f"Miss {error:.1%} of diagonal. Not saved. P to retry"
        aspect = self.size[0] / self.size[1]
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self.path.parent) as temp:
                file = Path(temp) / "aim.npz"
                np.savez(file, matrix=self.candidate, error=error, aspect=aspect)
                file.replace(self.path)
        except OSError:
            return "Could not save aim profile"
        self.matrix = self.candidate
        self.error = error
        self.aspect = aspect
        self.reset()
        return f"Calibrated   mean miss {error:.1%} of video diagonal"
