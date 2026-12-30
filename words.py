"""Compares a picture with words, for a second opinion on what the detectors say.

The picture model is SigLIP 2 (Apache 2.0). The words were turned into vectors before,
see names.npz. Together with the detectors it knows much better when a name is unsure.
"""

from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np

HERE = Path(__file__).parent
SIDE = 256
MARGIN = 0.08
BONUS = 4.0  # Log odds that a full vote of the detectors adds to its word.
CLEAR = 0.4  # A word this likely is said, otherwise the plain word of its family.
UNSURE = 0.2  # Below this nothing is said.
NOTHING = frozenset(
    ("part of a wall", "floor", "blurry background")
    + ("human hand", "human arm", "human face", "human hair")
)


def families(path=HERE / "alike.txt"):
    """Lines of words that may stand for the same thing, the plain word first."""
    alike, heads = defaultdict(set), {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        words = [w.strip() for w in line.replace(":", ",").split(",") if w.strip()]
        for word in words:
            alike[word].add(number)
        if words:
            heads[number] = words[0]
    return dict(alike), heads


def picture(frame, box):
    """The thing with a small margin as model input."""
    h, w = frame.shape[:2]
    x, y, r, b = box
    dx, dy = MARGIN * (r - x), MARGIN * (b - y)
    x, y = int(max(0, x - dx)), int(max(0, y - dy))
    r, b = int(min(w, r + dx + 1)), int(min(h, b + dy + 1))
    crop = frame[y:b, x:r]
    how = cv.INTER_AREA if min(crop.shape[:2]) > SIDE else cv.INTER_LINEAR
    return cv.dnn.blobFromImage(
        cv.resize(crop, (SIDE, SIDE), interpolation=how),
        1 / 127.5,
        mean=(127.5,) * 3,
        swapRB=True,
    )


class Words:
    def __init__(self, path=HERE / "names.npz"):
        with np.load(path) as data:
            self.words = [str(w) for w in data["words"]]
            vectors = data["vectors"].astype(np.float32)
        self.vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        self.index = {w: i for i, w in enumerate(self.words)}
        self.alike, self.heads = families()

    def __call__(self, vector, votes):
        """The most exact name that is likely enough, and how likely it is.

        vector: what the picture model says. votes: scores of the detectors by word.
        """
        odds = 100 * (self.vectors @ (vector / np.linalg.norm(vector)))
        for word, score in votes.items():
            if word in self.index:
                odds[self.index[word]] += BONUS * min(1.5, score)
        p = np.exp(odds - odds.max())
        p /= p.sum()
        top = int(p.argmax())
        if self.words[top] in NOTHING:
            return None, 0.0
        if p[top] >= CLEAR:
            return self.words[top], float(p[top])
        shared = defaultdict(float)
        for i in np.flatnonzero(p > 1e-3):
            for family in self.alike.get(self.words[i], ()):
                shared[family] += float(p[i])
        family = max(shared, key=shared.get, default=None)
        if family is not None and shared[family] >= max(UNSURE, p[top]):
            return self.heads[family], min(1.0, shared[family])
        return (self.words[top] if p[top] >= UNSURE else None), float(p[top])
