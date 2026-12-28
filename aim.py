"""Per-camera pointing calibration. All outputs live in video coordinates."""

import tempfile
from collections import deque
from pathlib import Path

import cv2 as cv
import numpy as np
from OneEuroFilter import OneEuroFilter

import geometry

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
DEFAULT = Path.home() / ".local" / "share" / "sight" / "point-v6.npz"


def features(p, d, size):
    """Project the index line to a virtual camera plane. Learn actual screen alignment."""
    palm = max(8.0, np.linalg.norm(p[9] - p[0]), np.linalg.norm(p[5] - p[17]))
    slope = d[:2] / max(0.24, -float(d[2]))
    tip = p[8] / size
    plane = tip + slope * max(size) / size
    return np.r_[tip, slope, plane, (p[8] - p[5]) / palm, p[0] / size]


def fit(groups):
    """Fit 2-D mappings as pairs, penalizing noise amplification on actual holds."""
    if len(groups) != 9:
        return None
    x = np.array([np.median(g, 0) for g in groups])
    if not np.isfinite(x).all():
        return None
    width = x.shape[1]
    variations = np.vstack([g - c for g, c in zip(groups, x)])
    best = 0.135
    result = None
    for start in range(0, width, 2):
        for extra in ([], [0, 1], [2, 3], [8, 9]):
            cols = list(dict.fromkeys([start, start + 1, *extra]))
            if start < 10 and width > 10:
                continue
            center = x[:, cols].mean(0)
            X = x[:, cols] - center
            scale = X.std(0)
            if np.any(scale < 0.004):
                continue
            X /= scale
            # Total within-hold covariance discourages unstable ray dimensions.
            noise = variations[:, cols] / scale
            stability = noise.T @ noise / len(noise)
            for reg in (0.0002, 0.045, 0.45):
                projection = np.linalg.solve(
                    X.T @ X + reg * np.eye(len(cols)) + 9 * stability, X.T
                )
                coef = projection @ (GRID - 0.5)
                residual = (X @ coef + 0.5 - GRID) / np.maximum(
                    0.02, 1 - 1 / 9 - np.diag(X @ projection)
                )[:, None]
                error = np.linalg.norm(residual, axis=1)
                jitter = np.linalg.norm(noise @ coef, axis=1)
                loss = (
                    0.6 * error.mean()
                    + 0.4 * error.max()
                    + np.quantile(jitter, 0.85)
                    + 0.001 * len(cols)
                )
                if loss < best:
                    best = loss
                    result = np.zeros((width + 1, 2))
                    result[cols] = coef / scale[:, None]
                    result[-1] = 0.5 - center @ result[cols]
    return result


TRIANGLES = np.array(
    [
        [0, 1, 4],
        [0, 4, 5],
        [1, 2, 4],
        [2, 3, 4],
        [3, 8, 4],
        [8, 7, 4],
        [7, 6, 4],
        [6, 5, 4],
    ]
)


def warp(uv, mesh):
    """Piecewise affine inversion of the measured grid, including mirrored cameras."""
    if mesh is None:
        return uv
    tri = mesh[TRIANGLES]
    if any(cv.contourArea(np.float32(t), oriented=True) < 0.012 for t in tri):
        return uv
    # OpenCV computes the local coordinates in each calibration triangle.
    basis = np.float32([[0, 0], [1, 0], [0, 1]])
    matrices = np.array([cv.getAffineTransform(np.float32(t), basis) for t in tri])
    local = matrices @ np.r_[uv, 1.0]
    weights = np.column_stack([1 - local.sum(1), local])
    k = np.argmax(weights.min(1))
    return weights[k] @ GRID[TRIANGLES[k]] if weights[k].min() > -0.45 else uv


class Cursor:
    def __init__(self):
        self.pos = None
        self.sigma = 0.01
        self.prev = None
        self.axes = [
            OneEuroFilter(45.0, mincutoff=1.0, beta=12.0, dcutoff=1.5) for _ in range(2)
        ]
        self.clock = 1.0

    def update(self, point, dt, noise):
        if self.pos is None:
            self.pos = point.copy()
        delta = point - self.pos
        dist = np.linalg.norm(delta)
        # Reject a single isolated jump but pass a confirmed movement immediately.
        jump = dist > max(0.055, 3 * noise)
        self.clock += dt
        if not (
            jump and self.prev is not None and np.linalg.norm(point - self.prev) > 0.07
        ):
            self.pos = np.array(
                [f(float(x), self.clock) for f, x in zip(self.axes, point)]
            )
        self.prev = point.copy()
        self.sigma = 0.8 * self.sigma + 0.2 * min(0.065, dist)
        return self.pos.copy()


def blend(hand, other, confidence):
    discrepancy = np.linalg.norm(hand - other)
    weight = min(0.8, confidence) * max(0.0, 1 - discrepancy / 0.24)
    return hand + weight * (other - hand), weight


class Aim:
    def __init__(self, path=DEFAULT):
        self.path = Path(path)
        self.matrix = None
        self.mesh = None
        self.body_matrix = None
        self.screen = None
        self.prior = geometry.screen_prior()
        self.corrections = np.empty((0, 4))
        self.testing = False
        self.targets = TARGETS
        self.quality = 0.0
        self.plain = None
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
                    if "mesh" in data and data["mesh"].shape == (9, 2):
                        self.mesh = data["mesh"]
                    if "body" in data and data["body"].shape == (23, 2):
                        self.body_matrix = data["body"]
                    if "screen" in data and data["screen"].shape == (9,):
                        self.screen = data["screen"]
                    if "bias" in data:
                        self.bias = data["bias"]
                    if "local" in data:
                        self.corrections = data["local"]
        except (OSError, KeyError, ValueError, TypeError):
            pass

    def reset(self):
        self.buffer = deque(maxlen=60)
        self.cursor = None
        self.filter = Cursor()
        self.stamp = None
        self.skip_until = 0

    def hold(self):
        """A short still hold, or a longer shaky one whose average is not drifting."""
        for window, drifting in ((0.40, False), (0.90, True)):
            block = [
                row for row in self.buffer if self.buffer[-1][0] - row[0] <= window
            ]
            if len(block) < 6 or block[-1][0] - block[0][0] < (
                0.45 if drifting else 0.16
            ):
                continue
            group = np.array([v[:4] for _, v, _ in block])
            noise = np.percentile(abs(group - np.median(group, 0)), 80, axis=0)
            if noise[:2].max() < 0.025 and noise[2:4].max() < 0.085:
                return block
            if not drifting or len(block) < 10:
                continue
            thirds = np.array_split(group, 3)
            medians = np.array([np.median(v, 0) for v in thirds])
            drift = np.ptp(medians, axis=0)
            if (
                noise[:2].max() < 0.035
                and noise[2:4].max() < 0.25
                and drift[:2].max() < 0.025
                and drift[2:4].max() < 0.12
            ):
                return block
        return None

    @property
    def ready(self):
        return bool(self.buffer) and self.hold() is not None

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

    def persist(
        self, matrix, error, aspect, body, bias, local=(), mesh=None, screen=None
    ):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.path.parent) as temp:
            file = Path(temp) / "aim.npz"
            np.savez(
                file,
                matrix=matrix,
                mesh=[] if mesh is None else mesh,
                error=error,
                aspect=aspect,
                body=body if body is not None else [],
                screen=screen if screen is not None else [],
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
                self.matrix,
                self.error,
                self.aspect,
                self.body_matrix,
                bias,
                local,
                self.mesh,
                self.screen,
            )
        except OSError:
            return "Could not save correction"
        self.bias = bias
        self.corrections = local
        self.reset()
        return "Aim correction saved"

    def project(
        self,
        p,
        d,
        size,
        stamp,
        body=None,
        confidence=0.0,
        screen=None,
        metric=None,
    ):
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
        if metric is None:
            # Estimate distance from apparent palm width using an 8 cm hand span.
            span = max(np.linalg.norm(p[5] - p[17]), np.linalg.norm(p[0] - p[9]), 10.0)
            depth = np.clip(0.08 * max(size) / span, 0.20, 0.95)
            metric = np.r_[(p[8] - 0.5 * size) / max(size), 1.0] * depth, d
        full = np.r_[raw, extra, metric[0], metric[1]]
        self.quality = 0.0
        if self.samples is not None and stamp >= self.skip_until:
            self.buffer.append((stamp, full, confidence))
            while len(self.buffer) > 6 and stamp - self.buffer[0][0] > 0.95:
                self.buffer.popleft()
        if getattr(self, "direct", False):
            uv = raw[:2].copy()
        elif self.compatible(size) and self.screen is not None:
            uv = geometry.cast(self.screen, *metric)[0]
            uv = uv + self.adjustment(uv)
        elif self.compatible(size):
            uv = warp(np.r_[raw, 1] @ self.matrix, self.mesh)
            if self.body_matrix is not None:
                used = np.any(self.body_matrix[:-1] != 0, axis=1)
                if np.isfinite(full[:22][used]).all():
                    fused = np.r_[np.nan_to_num(full[:22]), 1] @ self.body_matrix
                    uv, self.quality = blend(
                        uv, fused, confidence if used[10:20].any() else 0.8
                    )
            uv += self.adjustment(uv)
        else:
            uv = geometry.cast(self.prior, *metric)[0]
        self.plain = uv
        goal = uv
        noise = 0.011 + min(0.025, self.error or 0.02) * 0.32
        self.cursor = self.filter.update(goal, dt, noise)
        self.uncertainty = float(
            np.clip(self.filter.sigma + (self.error or 0.025) * 0.45, 0.007, 0.055)
        )
        return self.cursor * size

    def save(self):
        if self.samples is None or not self.ready:
            return "Hold steady until the cross turns green"
        rows = self.hold()
        block = np.array([v for _, v, _ in rows])
        self.weights.append(float(np.median([w for _, _, w in rows])))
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
            self.plane = self.fit_plane(self.samples, GRID)
            if self.candidate is None and self.plane is None:
                self.samples = None
                return "Inconsistent aim. Press P to retry"
            return "Check accuracy on three new targets"
        if n > len(GRID):
            err = np.inf
            if self.candidate is not None:
                guess = np.r_[np.median(block[:, :10], 0), 1] @ self.candidate
                err = self.miss(guess, TARGETS[n - 1])
            self.errors.append(float(err))
        if n < len(TARGETS):
            return "Next marker"
        holds = self.samples
        self.samples = None
        error = float(np.mean(self.errors))
        if self.plane is not None:
            misses = [
                self.miss(guess, target)
                for guess, target in zip(
                    self.plane_points(self.plane, holds[9:]), CHECKS
                )
            ]
            # A real screen plane keeps working after the hand or chair moves, so
            # prefer it unless the position-bound fit is clearly more accurate.
            if (
                np.mean(misses) <= 0.055
                and max(misses) <= 0.09
                and np.mean(misses) <= max(1.25 * error, error + 0.006)
            ):
                plane = self.fit_plane(holds, TARGETS)
                return self.finish(
                    self.candidate if self.candidate is not None else np.zeros((11, 2)),
                    float(np.mean(misses)),
                    None,
                    None,
                    self.plane if plane is None else plane,
                )
        if self.candidate is None:
            return "Inconsistent aim. Press P to retry"
        mesh = np.array(
            [np.r_[np.median(g[:, :10], 0), 1] @ self.candidate for g in holds[:9]]
        )
        checks = np.array(
            [np.r_[np.median(g[:, :10], 0), 1] @ self.candidate for g in holds[9:]]
        )
        warped = np.array([warp(x, mesh) for x in checks])
        errors = np.linalg.norm((warped - CHECKS) * self.size, axis=1) / np.linalg.norm(
            self.size
        )
        if errors.mean() + 0.0005 < error and errors.max() <= max(self.errors):
            self.errors = list(errors)
            error = errors.mean()
        else:
            mesh = None
        if error > 0.055 or max(self.errors) > 0.09:
            return f"Miss {error:.1%} of diagonal. Not saved. P to retry"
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
                    warp(np.r_[x[:10], 1] @ self.candidate, mesh),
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
        return self.finish(self.candidate, error, body, mesh, None)

    def miss(self, guess, target):
        return float(
            np.linalg.norm((guess - target) * self.size) / np.linalg.norm(self.size)
        )

    @staticmethod
    def plane_points(plane, holds):
        rows = np.array([np.median(g[:, 22:28], 0) for g in holds])
        return geometry.cast(plane, rows[:, :3], rows[:, 3:])

    def fit_plane(self, holds, targets):
        rows = np.array([np.median(g[:, 22:28], 0) for g in holds])
        if not np.isfinite(rows).all():
            return None
        try:
            plane = geometry.fit_screen(rows[:, :3], rows[:, 3:], targets, self.prior)
        except np.linalg.LinAlgError:
            return None
        errors = [
            self.miss(a, b) for a, b in zip(self.plane_points(plane, holds), targets)
        ]
        return plane if np.mean(errors) < 0.08 else None

    def finish(self, matrix, error, body, mesh, screen):
        aspect = self.size[0] / self.size[1]
        try:
            self.persist(
                matrix, error, aspect, body, np.zeros(2), mesh=mesh, screen=screen
            )
        except OSError:
            return "Could not save aim profile"
        self.corrections = np.empty((0, 4))
        self.mesh, self.matrix, self.body_matrix = mesh, matrix, body
        self.screen = screen
        self.bias = np.zeros(2)
        self.error = error
        self.aspect = aspect
        self.reset()
        mode = "screen plane" if screen is not None else "hand"
        if body is not None:
            mode = "hand + body"
        return f"Calibrated {mode}   mean miss {error:.1%} of video diagonal"
