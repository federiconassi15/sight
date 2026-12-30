"""What the person in view looks at. People look at the things they point at.

The model is Gaze-LLE (Ryan et al., CVPR 2025) in the small version that Katsuya Hyodo
trained, https://github.com/PINTO0309/gazelle-dinov3, both under the MIT license.
"""

from time import monotonic

import cv2 as cv
import numpy as np

from extras import GAZE, ROOT, session

SIDE = 640
MOST = 3  # People looked at in one picture.
SOONEST = 0.6
LONGEST = 4.0
BUSY = 3.0


class Gaze:
    """Heat map of the spots each head looks at. Loaded on first use."""

    def __init__(self):
        self.net = None
        self.took = 0.5
        self.available = (ROOT / GAZE).is_file()

    @property
    def rest(self):
        """Seconds between two starts, so that it never takes much computing time."""
        return min(LONGEST, max(SOONEST, BUSY * self.took))

    def __call__(self, frame, heads):
        """List of head center, heat map and how likely the spot is in the picture."""
        size = np.array(frame.shape[1::-1], float)
        heads = heads[:MOST]
        if not heads:
            return []
        if self.net is None:
            self.net = session(GAZE, 1)
        began = monotonic()
        half = np.array([[r, 1.25 * r] for _, r in heads])
        middle = np.array([c for c, _ in heads], float)
        boxes = np.hstack([middle - half, middle + half]) / np.tile(size, 2)
        blob = cv.resize(frame, (SIDE, SIDE), interpolation=cv.INTER_AREA)
        feed = (
            np.ascontiguousarray(blob.transpose(2, 0, 1)[None], np.float32),
            np.clip(boxes, 0, 1)[None].astype(np.float32),
        )
        heat, inside = self.net.run(
            None, {i.name: v for i, v in zip(self.net.get_inputs(), feed)}
        )
        self.took = monotonic() - began
        heat = np.asarray(heat, float).reshape(len(heads), *heat.shape[-2:])
        inside = np.asarray(inside, float).reshape(len(heads))
        return [(c, h, float(v)) for c, h, v in zip(middle, heat, inside)]


def people(poses):
    """Center and radius of every head, whoever raises an arm first."""
    found = []
    for p, s in poses:
        seen = p[:5][s[:5] > 0.3]
        if len(seen) < 2:
            continue
        shoulders = np.linalg.norm(p[5] - p[6]) if min(s[5], s[6]) > 0.3 else 0
        trunk = 0.0
        if min(s[5], s[6], s[11], s[12]) > 0.3:
            trunk = np.linalg.norm(p[5:7].mean(0) - p[11:13].mean(0))
        radius = max(np.ptp(seen, axis=0).max() * 0.85, 0.3 * shoulders, 0.22 * trunk)
        raised = any(
            min(s[7 + i], s[9 + i]) > 0.4 and p[9 + i][1] < p[7 + i][1] + 0.5 * trunk
            for i in (0, 1)
        )
        found.append((not raised, -radius, seen.mean(0), float(radius)))
    return [(c, r) for *_, c, r in sorted(found, key=lambda f: f[:2])]


def of(looks, eye, hand, size):
    """Heat map and certainty of the person whose hand points, or None."""
    if not looks:
        return None
    # Without a known eye it is the closest head.
    away = [np.linalg.norm(c - (hand if eye is None else eye)) for c, *_ in looks]
    k = int(np.argmin(away))
    return (
        looks[k][1:] if away[k] < (REACH if eye is None else NEAR) * size[0] else None
    )


def favor(objects, look, size, age=0.0):
    """How much likelier the look makes each object, and naming none of them."""
    heat, inside = look
    h, w = heat.shape
    peak = max(float(heat.max()), 1e-6)
    found = []
    for o in objects:
        x, y, r, b = np.array(o.box, float) / np.tile(size, 2) * [w, h, w, h]
        x, y = max(0, int(x)), max(0, int(y))
        part = heat[y : max(y + 1, int(np.ceil(b))), x : max(x + 1, int(np.ceil(r)))]
        found.append(float(part.max()) / peak if part.size else 0.0)
    # Eyes move on quickly.
    trust = TRUST * inside * np.exp(-max(0.0, age) / FADE)
    return 1 - trust + trust * STRONG * np.array(
        found
    ) ** SHARP, 1 - trust + trust * NONE


NEAR = 0.12  # Distance between head and eye of one person, by picture width.
REACH = 0.6  # The same between head and hand.
TRUST = 0.8  # Share of pointing people who look at the target.
STRONG = 10.0  # How much likelier an object at the center of the look is.
SHARP = 2.0
FADE = 2.0  # Seconds.
NONE = 1.0  # The same for none of the objects.
