"""Reproduce the tiny finger-state network. Development only, no camera or training at install."""

import json
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier


def train():
    rng = np.random.default_rng(42)
    n = 16000
    up = rng.random(n) > 0.5
    thumb = rng.random(n) < 0.2
    # Bend and segment-length distributions for three phalanges, plus tracker noise.
    flex = rng.normal(np.where(up, 0.21, np.where(thumb, 0.9, 1.52)), 0.29)
    tilt = np.stack([np.zeros(n), flex, flex + rng.normal(0.55 * flex, 0.24)], 1)
    folded = thumb & ~up
    tilt[folded, 1] = rng.normal(0.36, 0.3, folded.sum())
    tilt[folded, 2] = tilt[folded, 1] + rng.normal(1.05, 0.34, folded.sum())
    lengths = np.array([0.45, 0.31, 0.24]) * rng.uniform(0.82, 1.18, (n, 3))
    bones = lengths[:, :, None] * np.stack(
        [np.cos(tilt), np.sin(tilt)], 2
    ) + rng.normal(0, 0.026, (n, 3, 2))
    directions = bones / np.linalg.norm(bones, axis=2, keepdims=True)
    cos = np.sum(directions[:, :2] * directions[:, 1:], axis=2)
    reach = np.linalg.norm(bones.sum(1), axis=1) / np.linalg.norm(bones, axis=2).sum(1)
    radial = rng.normal(np.where(up, np.where(thumb, 1.31, 1.83), 0.91), 0.22)
    spread = rng.normal(np.where(up, 0.69, 0.38), 0.17) * thumb
    x = np.column_stack([cos, reach, radial, spread, thumb])
    net = MLPClassifier(
        (10,), activation="tanh", random_state=21, max_iter=180, early_stopping=True
    ).fit(x, up)
    weights = [
        v.round(6).tolist()
        for v in [net.coefs_[0], net.intercepts_[0], net.coefs_[1], net.intercepts_[1]]
    ]
    Path(__file__).with_name("digits.json").write_text(json.dumps(weights) + "\n")


if __name__ == "__main__":
    train()
