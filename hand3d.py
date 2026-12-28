"""Correct the landmark model's 3D output for pointing and finger counting.

One small network turns the 21 joints into the index direction and another into four
"finger is straight" scores. They were trained on FreiHAND, where real hands were
measured with several cameras. See train_hand3d.py.
"""

from pathlib import Path

import numpy as np

FILE = Path(__file__).with_name("hand3d.npz")


def chord(xyz):
    """Index direction from long chords, which tolerate one inaccurate joint."""
    chords = xyz[[7, 8, 8, 6]] - xyz[[5, 5, 6, 5]]
    lengths = np.linalg.norm(chords, axis=1)
    directions = chords / np.maximum(lengths[:, None], 1e-8)
    agreement = np.maximum(0, directions @ directions.T).sum(1)
    total = (agreement**2 * lengths) @ directions
    return total / max(1e-8, np.linalg.norm(total))


def centered(q):
    size = np.linalg.norm(q[9] - q[0]) + np.linalg.norm(q[5] - q[17])
    return (q - q[0]) / max(1e-6, size)


def inputs(raw, confidence, side, world):
    """Network inputs in the rotated crop, where fingers point up."""
    world = centered(world.reshape(21, 3))
    image = centered(raw.reshape(21, 3) / 224)
    base = chord(world)
    return np.concatenate([world.ravel(), image.ravel(), [confidence, side], base])


class Hand3D:
    def __init__(self, path=FILE):
        with np.load(path, allow_pickle=False) as data:
            self.data = {k: data[k] for k in data.files}

    def net(self, name, x):
        for i in range(3):
            x = x @ self.data[f"{name}{i}w"] + self.data[f"{name}{i}b"]
            if i < 2:
                x = x / (1 + np.exp(-np.clip(x, -50, 50)))
        return x

    def __call__(self, raw, confidence, side, world):
        x = inputs(raw, confidence, side, world)
        z = (x - self.data["mean"]) / self.data["scale"]
        ray = x[-3:] + self.net("ray", z)
        logits = np.clip(self.net("bit", z), -50, 50)
        return ray / max(1e-8, np.linalg.norm(ray)), 1 / (1 + np.exp(-logits))
