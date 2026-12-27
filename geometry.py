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


def cues(p, arm, size, eye):
    if arm is None:
        return None, 0.0
    dist, i, joints, s = arm
    side = 1 if eye == "left" else 2
    if min(s[side], s[5], s[6]) < 0.4 or not np.isfinite(joints[:11]).all():
        return None, 0.0
    shoulder, elbow, wrist = joints[[5 + i, 7 + i, 9 + i]]
    origin = joints[side]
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
    confidence = min(s[side], s[5 + i], s[7 + i], s[9 + i]) * (1 - 0.65 * dist)
    return signals, float(np.clip(confidence, 0, 1))


def screen_ray(p, d, size, screen):
    # Camera coordinates, x right in the raw image. Screen is seen from the user side.
    width, height, offset_x, offset_y, distance = screen
    center = np.array([0.5 + offset_x / width, 0.5 + offset_y / height])
    scale = distance / np.array([width, height])
    return center + np.array([-1, 1]) * scale * (
        (p[8] - 0.5 * size) / max(size) + d[:2] / max(0.38, -d[2])
    )


def depth_hit(depth, tip, d, size, items):
    """Intersect the finger ray with a relative-depth height field, in image space."""
    if depth is None or not items or np.linalg.norm(d[:2]) < 0.15:
        return None, None
    h, w = depth.shape
    scale = np.array([w, h]) / size
    start = tip * scale
    x, y = np.int32(np.clip(start, 0, [w - 1, h - 1]))
    z = float(np.median(depth[max(y - 2, 0) : y + 3, max(x - 2, 0) : x + 3]))
    direction = d[:2] / np.linalg.norm(d[:2])
    lengths = np.arange(12, max(size) * 1.3, 4)
    line = tip + lengths[:, None] * direction
    predicted = z - 255 * lengths / max(size) * d[2] / np.linalg.norm(d[:2])
    for xy, estimated in zip(line, predicted):
        x, y = np.int32(xy * scale)
        if not (0 <= x < w and 0 <= y < h):
            break
        if abs(float(depth[y, x]) - estimated) > 36:
            continue
        for o in items:
            l, t, r, b = o.box
            if l <= xy[0] < r and t <= xy[1] < b and o.on_surface(xy):
                return o, xy
    return None, None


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
        rms, k, dist, *_ = cv.calibrateCamera(
            [coords] * 10, self.points, size, None, None
        )
        self.active = False
        if (
            not np.isfinite(rms)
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
