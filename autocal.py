"""Screen aim without a calibration step.

The monitor's reported size and the window position give the geometry. A lasting
personal offset of the finger direction is learned from what the user dwells on.
"""

import re
import subprocess
from collections import deque

import numpy as np

import geometry

# Webcams sit about this far above the visible picture when clipped on a monitor.
CLIP = 0.02
MODE = re.compile(r" connected.*? (\d+)x(\d+)\+(\d+)\+(\d+).*? (\d+)mm x (\d+)mm")


def monitors():
    """Pixel rectangle and size in meters of every connected monitor."""
    try:
        text = subprocess.check_output(
            ["xrandr", "--current"], stderr=subprocess.DEVNULL, timeout=3, text=True
        )
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    for line in text.splitlines():
        match = MODE.search(line)
        if match:
            w, h, x, y, wide, high = map(int, match.groups())
            # Some televisions report a placeholder size or none at all.
            if 150 <= wide <= 2500 and 0.75 < (wide / w) / max(1e-6, high / h) < 1.33:
                found.append(((x, y, w, h), (wide / 1000, high / 1000)))
    return found


def window_prior(window, size, foot, screens):
    """Screen parameters of the video picture inside its window, or None."""
    x, y, w, h = window
    if min(w, h) < 50 or not screens:
        return None
    # The whole view keeps its proportions, centered in the window. The video is its
    # upper part, above the row of buttons.
    scale = min(w / size[0], h / (size[1] + foot))
    top = y + (h - scale * (size[1] + foot)) / 2
    middle = np.array([x + w / 2, top + scale * size[1] / 2])
    w, h = scale * size[0], scale * size[1]
    for (left, above, wide, high), (across, down) in screens:
        if left <= middle[0] < left + wide and above <= middle[1] < above + high:
            break
    else:
        return None
    prior = geometry.SCREEN.copy()
    # The camera looks back at the user, so its right is the left of the screen.
    prior[0] = -(middle[0] - left - wide / 2) * across / wide
    prior[1] = CLIP + (middle[1] - above) * down / high
    prior[3:5] = w * across / wide, h * down / high
    return prior


class Habit:
    """Find the constant angular offset that explains where the user keeps pointing.

    One dwell says little, because the nearest object may be the wrong one. Wrong
    guesses scatter while the true offset makes many dwells land on objects.
    """

    GRID = np.radians(np.arange(-9.0, 9.1, 0.75))

    def __init__(self, path):
        self.path = path
        self.dwells = deque(maxlen=40)
        self.offset = np.zeros(2)
        self.recent = deque(maxlen=40)
        self.last = None
        try:
            with np.load(path, allow_pickle=False) as data:
                for row, count in zip(data["rows"], data["counts"]):
                    self.dwells.append((row[:6], row[6 : 6 + 2 * count].reshape(-1, 2)))
            self.learn()
        except (OSError, KeyError, ValueError):
            pass

    def watch(self, stamp, metric, uv, objects, size):
        """Record a dwell when the finger has been held still. Returns True if so."""
        if self.recent and stamp - self.recent[-1][0] > 0.2:
            self.recent.clear()
        self.recent.append((stamp, np.r_[metric[0], metric[1]], np.array(uv)))
        while stamp - self.recent[0][0] > 0.75:
            self.recent.popleft()
        spots = np.array([v for _, _, v in self.recent])
        still = np.linalg.norm(np.std(spots, axis=0)) < 0.02
        if stamp - self.recent[0][0] < 0.6 or not still:
            return False
        middle = np.median(spots, axis=0)
        if self.last is not None and np.linalg.norm(middle - self.last) < 0.08:
            return False
        centers = [
            [(o.box[0] + o.box[2]) / 2 / size[0], (o.box[1] + o.box[3]) / 2 / size[1]]
            for o in objects
            if max(o.box[2] - o.box[0], o.box[3] - o.box[1]) < 0.35 * size[0]
        ][:12]
        self.last = middle
        if not centers:
            return False
        row = np.median([v for _, v, _ in self.recent], axis=0)
        self.dwells.append((row, np.array(centers)))
        self.learn()
        self.save()
        return True

    def learn(self, prior=None):
        if len(self.dwells) < 6:
            self.offset = np.zeros(2)
            return
        prior = geometry.SCREEN if prior is None else prior
        a, b = (v.ravel() for v in np.meshgrid(self.GRID, self.GRID))
        score = np.zeros(len(a))
        tips = np.array([row[:3] for row, _ in self.dwells])
        rays = np.array([row[3:] for row, _ in self.dwells])
        for i, offset in enumerate(np.column_stack([a, b])):
            spots = geometry.cast(np.r_[prior[:7], offset], tips, rays)
            for spot, (_, centers) in zip(spots, self.dwells):
                gap = np.min(np.sum((centers - spot) ** 2, axis=1))
                score[i] += np.exp(-gap / (2 * 0.05**2)) / np.sqrt(len(centers))
        # Without clear evidence stay near no correction.
        score = score / len(self.dwells) - 0.12 * (a**2 + b**2) / self.GRID[-1] ** 2
        share = np.exp((score - score.max()) * len(self.dwells) * 1.5)
        self.offset = np.array([share @ a, share @ b]) / share.sum()

    def save(self):
        rows = np.zeros((len(self.dwells), 30))
        counts = []
        for i, (row, centers) in enumerate(self.dwells):
            rows[i, : 6 + centers.size] = np.r_[row, centers.ravel()]
            counts.append(len(centers))
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(self.path, rows=rows, counts=counts)
        except OSError:
            pass

    def apply(self, prior):
        prior = prior.copy()
        prior[7:9] += self.offset
        return prior
