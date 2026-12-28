"""Room depth and 3D selection of real objects along the finger."""

import cv2 as cv
import numpy as np

import geometry
from extras import ROOT, Runner

FILE = "yolo26s-depth.onnx"
SIDE = 384
# Median ratio to Kinect distances at this input size (NYUv2 rooms).
SCALE = 1.12
# How far, in degrees, a true target may lie from the measured finger direction.
# One camera sees left/right/up/down well and toward/away poorly.
ACROSS, ALONG = 11.0, 27.0


class Depth:
    """Distance map in meters. Loaded on first use inside a background job."""

    def __init__(self):
        self.model = None
        self.available = (ROOT / FILE).is_file()

    def __call__(self, frame):
        if self.model is None:
            self.model = Runner("depth384", FILE, False, threads=2)
        rgb = cv.resize(frame, (SIDE, SIDE), interpolation=cv.INTER_AREA)[:, :, ::-1]
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], np.float32) / 255
        raw = np.asarray(self.model(blob)[0], np.float32).squeeze() / SCALE
        if raw.ndim != 2 or not np.isfinite(raw).all():
            raise ValueError("Unexpected depth output")
        return raw


def distance(depth, item, size):
    """Median distance of an object's own pixels."""
    h, w = depth.shape
    x, y, r, b = item.box
    gx = np.linspace(x, r, 13)[1:-1:1]
    gy = np.linspace(y, b, 13)[1:-1:1]
    points = np.array([(a, c) for c in gy for a in gx])
    inside = np.array([item.on_surface(p) for p in points])
    if inside.sum() < 8:
        # Without a mask the middle of a box is least likely to be background.
        inside = np.max(np.abs(points - [(x + r) / 2, (y + b) / 2]), axis=1) >= 0
        inside &= (np.abs(points[:, 0] - (x + r) / 2) < (r - x) / 4) & (
            np.abs(points[:, 1] - (y + b) / 2) < (b - y) / 4
        )
    cells = (points[inside] * [w, h] / size).astype(int)
    cells = np.clip(cells, 0, [w - 1, h - 1])
    return float(np.median(depth[cells[:, 1], cells[:, 0]]))


def measure(depth, objects, size):
    for o in objects:
        z = distance(depth, o, size)
        if 0.1 < z < 30:
            o.depth = z if o.depth is None else 0.5 * o.depth + 0.5 * z


def deviation(ray, offsets):
    """Angles between the ray and points, across the image and in depth."""
    ray = ray / max(1e-9, np.linalg.norm(ray))
    side = np.array([-ray[1], ray[0], 0.0])
    length = np.linalg.norm(side)
    # Looking straight along the camera axis both directions are measured alike.
    side = side / length if length > 0.15 else np.array([1.0, 0.0, 0.0])
    side = side - (side @ ray) * ray
    side /= np.linalg.norm(side)
    tilt = np.cross(ray, side)
    offsets = offsets / np.maximum(1e-9, np.linalg.norm(offsets, axis=1, keepdims=True))
    ahead = offsets @ ray
    across = np.degrees(np.arctan2(np.abs(offsets @ side), ahead))
    along = np.degrees(np.arctan2(np.abs(offsets @ tilt), ahead))
    limit = ACROSS if length > 0.15 else (ACROSS + ALONG) / 2
    return across / limit, along / ALONG, ahead > 0


def hit(objects, tip, ray, size, lens=None, previous=None):
    """The object the finger really points at in the room, or None.

    Every candidate is placed at its own distance. An object that only lines up with
    the finger in the flat picture is far off the ray in 3D and is not selected.
    """
    focal, center = geometry.intrinsics(size, lens)
    best = None
    for o in objects:
        if o.depth is None:
            continue
        x, y, r, b = o.box
        grid = np.array(
            [
                (a, c)
                for a in np.linspace(x, r, 7)[1:-1]
                for c in np.linspace(y, b, 7)[1:-1]
            ]
        )
        grid = np.array([p for p in grid if o.on_surface(p)])
        if not len(grid):
            continue
        # The tip or hand itself is never a target.
        points = np.column_stack([(grid - center) / focal, np.ones(len(grid))])
        offsets = points * o.depth - tip
        reach = np.linalg.norm(offsets, axis=1)
        across, along, ahead = deviation(ray, offsets)
        cost = np.where(ahead & (reach > 0.03), across**2 + along**2, np.inf)
        k = int(np.argmin(cost))
        # Prefer the middle of the object among nearly equal candidates.
        value = float(cost[k])
        limit = 1.5 if o is previous else 1.0
        if value > limit:
            continue
        middle = np.array([(x + r) / 2, (y + b) / 2])
        centered = deviation(
            ray,
            (np.r_[(middle - center) / focal, 1.0] * o.depth - tip)[None],
        )
        value += 0.25 * min(4.0, float(centered[0][0] ** 2 + centered[1][0] ** 2))
        if o is previous:
            value *= 0.6
        if best is None or value < best[0]:
            best = value, o, grid[k]
    return (best[1], best[2]) if best else (None, None)


def on_screen(ray, uv, was=False):
    """Whether a finger aims at the monitor rather than something in the room."""
    toward = -ray[2] / max(1e-9, np.linalg.norm(ray))
    margin = 0.35 if was else 0.25
    return (
        toward > (0.32 if was else 0.44)
        and bool(np.all(uv > -margin))
        and bool(np.all(uv < 1 + margin))
    )
