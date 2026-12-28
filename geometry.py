"""Camera, monitor and body geometry for a single USB webcam."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np


def match_arm(p, poses):
    """RTMW indices are anatomical left/right. Reject ambiguous wrist matches."""
    options = []
    length = max(20, np.linalg.norm(p[9] - p[0]))
    for joints, s in poses:
        for i in (0, 1):
            if len(joints) < 11 or min(s[[5 + i, 7 + i, 9 + i]]) < 0.35:
                continue
            dist = np.linalg.norm(joints[9 + i] - p[0]) / length
            if dist < 0.94:
                options.append((dist, i, joints, s))
    options.sort(key=lambda t: t[0])
    if not options or len(options) > 1 and options[1][0] - options[0][0] < 0.16:
        return None
    return options[0]


def cues(p, arm, size, eye, partial=False):
    if arm is None:
        return None, 0.0
    dist, i, joints, s = arm
    side = 1 if eye == "left" else 2
    if (
        min(s[5], s[6]) < 0.4
        or (not partial and s[side] < 0.4)
        or not np.isfinite(joints[:11]).all()
    ):
        return None, 0.0
    shoulder, elbow, wrist = joints[[5 + i, 7 + i, 9 + i]]
    origin = joints[side] if s[side] >= 0.4 else np.full(2, np.nan)
    lids = np.arange(65, 71) if side == 1 else np.arange(59, 65)
    if len(joints) >= 91 and min(s[lids]) > 0.55:
        candidate = np.mean(joints[lids], axis=0)
        if np.linalg.norm(candidate - origin) < 0.15 * np.linalg.norm(
            joints[5] - joints[6]
        ):
            origin = candidate
    scale = max(30, np.linalg.norm(joints[5] - joints[6]))
    # Perspective proxies, fitted independently rather than treating pixel slopes as 3D.
    signals = np.concatenate(
        [
            (p[8] - origin) / scale,
            (p[8] - elbow) / scale,
            (wrist - shoulder) / scale,
            (wrist - elbow) / scale,
            origin / size,
        ]
    )
    confidence = min(
        s[side] if s[side] >= 0.4 else 0.7, s[5 + i], s[7 + i], s[9 + i]
    ) * (1 - 0.65 * dist)
    return signals, float(np.clip(confidence, 0, 1))


def screen_ray(p, d, size, screen, lens=None):
    if d[2] >= -0.15:
        return None
    center_px = 0.5 * size
    focal = max(size)
    if lens is not None and np.array_equal(lens[2], size):
        k = lens[0]
        center_px = k[:2, 2]
        focal = np.diag(k)[:2]
    # Camera coordinates, x right in the raw image. Screen is seen from the user side.
    width, height, offset_x, offset_y, distance = screen
    center = np.array([0.5 + offset_x / width, 0.5 + offset_y / height])
    scale = distance / np.array([width, height])
    return center + np.array([-1, 1]) * scale * (
        (p[8] - center_px) / focal + d[:2] / -d[2]
    )


# Screen center x, y, z in camera meters, width, height, pitch, yaw, ray bias x, y.
# The camera sits on top of a 53 x 30 cm monitor unless U supplies measurements.
SCREEN = np.array([0.0, 0.165, 0.0, 0.53, 0.30, 0.0, 0.0, 0.0, 0.0])
SPREAD = np.array([0.12, 0.12, 0.08, 0.12, 0.08, 0.2, 0.2, 0.25, 0.25])


def screen_prior(settings=None):
    prior = SCREEN.copy()
    if settings is not None:
        width, height, right, down = np.asarray(settings[:4], float) / 1000
        prior[:5] = [right, -down, 0.0, width, height]
    return prior


def intrinsics(size, lens=None):
    if lens is not None and np.array_equal(lens[2], size):
        return np.diag(lens[0])[:2].astype(float), lens[0][:2, 2].astype(float)
    return np.full(2, float(max(size))), 0.5 * np.asarray(size, float)


def metric_ray(p, xyz, d, size, lens=None):
    """Fingertip in camera meters and the ray corrected for off-axis viewing.

    Comparing image joints with metric joints gives distance even when the palm is
    foreshortened. The landmark model only sees a crop, so its directions are
    relative to the line of sight through the hand rather than the camera axis.
    """
    focal, center = intrinsics(size, lens)
    ids = [0, 1, 5, 6, 7, 8, 9, 13, 17]
    a = (p[ids] - p[ids].mean(0)) / focal
    b = xyz[ids] - xyz[ids].mean(0)
    power = float((b[:, :2] ** 2).sum())
    inverse = float((a * b[:, :2]).sum()) / power if power > 1e-6 else 0.0
    if not 0.08 < inverse < 9.0:
        return None
    middle = (p[ids].mean(0) - center) / focal
    view = np.r_[middle, 1.0] / np.sqrt(1 + middle @ middle)
    axis = np.array([-view[1], view[0], 0.0])
    turned = np.cross(axis, d)
    ray = d + turned + np.cross(axis, turned) / (1 + view[2])
    depth = max(0.1, 1 / inverse + b[5, 2])
    return np.r_[(p[8] - center) / focal * depth, depth], ray


def cast(screen, tips, rays):
    """Intersect rays with the screen plane. Returns video fractions."""
    tips, rays = np.atleast_2d(tips), np.atleast_2d(rays)
    x, y, z, width, height, pitch, yaw, bias_x, bias_y = screen
    cp, sp, cy, sy = np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    right = -np.array([cy, 0.0, -sy])
    down = np.array([sy * sp, cp, cy * sp])
    normal = np.array([sy * cp, -sp, cy * cp])
    rays = rays + np.cross([bias_x, bias_y, 0.0], rays)
    toward = np.minimum(rays @ normal, -0.2)
    center = np.array([x, y, z])
    hit = tips + rays * (((center - tips) @ normal) / toward)[:, None] - center
    return 0.5 + np.column_stack([hit @ right / width, hit @ down / height])


def fit_screen(tips, rays, targets, prior):
    """Levenberg-Marquardt fit of the screen plane, held near plausible geometry."""

    def cost(v):
        error = (cast(v, tips, rays) - targets).ravel() / 0.03
        return np.r_[error, (v - prior) / SPREAD]

    best = prior.copy()
    residual = cost(best)
    damping = 1e-2
    for _ in range(40):
        jac = np.column_stack(
            [(cost(best + 1e-5 * e) - residual) / 1e-5 for e in np.eye(9)]
        )
        normal = jac.T @ jac
        step = np.linalg.solve(
            normal + damping * np.diag(np.diag(normal)), -jac.T @ residual
        )
        trial = best + step
        fresh = cost(trial) if trial[3:5].min() > 0.05 else np.array([np.inf])
        if fresh @ fresh < residual @ residual:
            gain = residual @ residual - fresh @ fresh
            best, residual, damping = trial, fresh, damping * 0.3
            if gain < 1e-6:
                break
        else:
            damping *= 5
    return best


class Lens:
    """Collect ten distinct views of a planar board. Only store coefficients."""

    def __init__(self, path):
        self.path = Path(path)
        self.points = []
        self.maps = None
        self.active = False
        self.params = None
        try:
            with np.load(path) as a:
                self.params = a["K"], a["dist"], a["size"]
        except (ValueError, OSError, KeyError):
            pass

    def correct(self, frame):
        if self.params is None or self.active:
            return frame
        k, dist, size = self.params
        h, w = frame.shape[:2]
        if (w, h) != tuple(size):
            return frame
        if self.maps is None:
            self.maps = cv.initUndistortRectifyMap(
                k, dist, None, k, (w, h), cv.CV_16SC2
            )
        return cv.remap(frame, *self.maps, cv.INTER_LINEAR)

    def capture(self, frame):
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        ok, corners = cv.findChessboardCornersSB(gray, (9, 6))
        if not ok:
            return "Show the entire 10 x 7 checkerboard"
        if any(
            np.mean(np.linalg.norm(corners - a, axis=2)) < 0.035 * gray.shape[1]
            for a in self.points
        ):
            return "Move or tilt board more"
        self.points.append(corners)
        if len(self.points) < 10:
            return f"Lens {len(self.points)}/10   Move board and press Space"
        coords = np.zeros((54, 3), np.float32)
        coords[:, :2] = np.mgrid[:9, :6].T.reshape(-1, 2)
        size = gray.shape[::-1]
        rms, k, dist, rotations, translations = cv.calibrateCamera(
            [coords] * 10, self.points, size, None, None
        )
        errors = [
            np.sqrt(
                np.mean(
                    np.sum(
                        (cv.projectPoints(coords, r, t, k, dist)[0] - a) ** 2, axis=2
                    )
                )
            )
            for a, r, t in zip(self.points, rotations, translations)
        ]
        if max(errors) > 1.6:
            self.points.pop(int(np.argmax(errors)))
            return "Rejected blurry view. Move board and repeat Space"
        self.active = False
        if (
            not np.isfinite(dist).all()
            or not np.isfinite(k).all()
            or not 0.75 < k[0, 0] / max(k[1, 1], 1) < 1.33
            or not np.all(np.abs(k[:2, 2] / size - 0.5) < 0.3)
            or not np.isfinite(rms)
            or rms > 1.3
            or not 0.3 * size[0] < k[0, 0] < 4 * size[0]
        ):
            return "Poor lens fit. Retry L at different angles"
        self.params = k, dist, size
        self.maps = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.path, K=k, dist=dist, size=size)
        return f"Lens error {rms:.2f} px   P to recalibrate aim"


def board(path):
    img = np.full((990, 1320), 255, np.uint8)
    for y in range(7):
        for x in range(10):
            if (x + y) % 2 == 0:
                img[110 * (y + 1) : 110 * (y + 2), 110 * (x + 1) : 110 * (x + 2)] = 0
    if not cv.imwrite(str(path), img):
        raise OSError(str(path))


def settings(root):
    root.mkdir(parents=True, exist_ok=True)
    file = root / "monitor.json"
    default = {
        "width_mm": 530,
        "height_mm": 300,
        "camera_right_mm": 0,
        "camera_down_mm": -165,
        "finger_distance_mm": 380,
        "eye": "right",
    }

    try:
        values = json.loads(file.read_text())
        dims = np.array([float(values[key]) for key in list(default)[:5]])
        if np.all(np.isfinite(dims)) and min(dims[0], dims[1], dims[-1]) > 1:
            return dims, values["eye"]
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None, "right"
