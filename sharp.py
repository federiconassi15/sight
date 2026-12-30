"""The full camera picture behind the smaller one that everything runs on.

Small things and small print are worth the detail, the rest would only get slower.
"""

from collections import deque

import cv2 as cv
import numpy as np

SIZE = (1280, 720)


class Sharp:
    """Remembers for the last few pictures what the camera really saw."""

    def __init__(self):
        self.pairs = deque(maxlen=4)

    def shrink(self, full):
        """Picture of ordinary size. The full one stays at hand."""
        h, w = full.shape[:2]
        share = min(SIZE[0] / w, SIZE[1] / h)
        if share > 0.99:
            return full
        size = round(w * share), round(h * share)
        frame = cv.resize(full, size, interpolation=cv.INTER_LINEAR)
        self.pairs.append((frame, full))
        return frame

    def of(self, frame):
        """The full picture that belongs to a frame, or the frame itself."""
        for small, full in list(self.pairs):
            if small is frame:
                return full
        return frame


def detail(args, frame):
    """Best picture there is of a frame, and how many times larger it is."""
    known = getattr(args, "sharp", None)
    full = known.of(frame) if known is not None else frame
    return full, full.shape[1] / frame.shape[1]


def grown(box, share):
    return tuple(int(v) for v in np.rint(np.multiply(box, share)))
