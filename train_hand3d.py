"""Reproduce hand3d.npz from FreiHAND. Development only, never run at install.

Usage: .venv/bin/python train_hand3d.py FOLDER
FOLDER holds training/rgb, training_xyz.json and training_K.json from
https://lmb.informatik.uni-freiburg.de/projects/freihand/ (research use only).
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2 as cv
import numpy as np

import extras
from hand3d import FILE, inputs

DISTANT = 90000  # Extra copies that look like small, noisy, far away hands.
CHAINS = (5, 9, 13, 17)
NET = None


def start():
    global NET
    cv.setNumThreads(1)
    NET = extras.session(extras.HAND)


def distant(image, k, true, rng):
    """Shrink and degrade a photo the way a hand across the room looks."""
    if rng.uniform() < 0.2:
        return image, k
    size = np.exp(rng.uniform(np.log(24), np.log(150)))
    ratio = min(1, size / np.ptp(true, axis=0).max())
    low = cv.resize(image, None, fx=ratio, fy=ratio, interpolation=cv.INTER_AREA)
    if rng.uniform() < 0.35:
        low = cv.blur(low, (1 + int(rng.integers(0, 3)), 1 + int(rng.integers(0, 2))))
    noise = rng.normal(0, rng.uniform(1, 6), low.shape)
    low = np.clip(low * rng.uniform(0.6, 1.15) + noise, 0, 255).astype(np.uint8)
    quality = [cv.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 95))]
    low = cv.imdecode(cv.imencode(".jpg", low, quality)[1], 1)
    k = k.copy()
    k[0] *= low.shape[1] / image.shape[1]
    k[1] *= low.shape[0] / image.shape[0]
    return low, k


def sample(job):
    path, xyz, k, seed, flip, far = job
    rng = np.random.default_rng(seed)
    image, xyz, k = cv.imread(path), np.array(xyz), np.array(k)
    if flip:
        image = image[:, ::-1].copy()
        xyz[:, 0] *= -1
        k[0, 2] = image.shape[1] - 1 - k[0, 2]
    true = xyz @ k.T
    true = true[:, :2] / true[:, 2:]
    if far:
        image, k = distant(image, k, true, rng)
        true = xyz @ k.T
        true = true[:, :2] / true[:, 2:]
    p = true + rng.normal(0, 0.03 * np.linalg.norm(true[9] - true[0]) + 1, true.shape)
    for _ in range(2):
        data = extras.World.crop(image, p)
        if data is None:
            return None
        tensor, rotation, _local, center, scale = data
        raw, conf, side, world = NET.run(None, {"input_1": tensor})
        p = ((raw.reshape(-1, 3)[:, :2] - 112) / scale + center) @ rotation
    size = max(np.linalg.norm(true[9] - true[0]), np.linalg.norm(true[5] - true[17]))
    if conf.item() < 0.5 or np.median(np.linalg.norm(p - true, axis=1)) > 0.35 * size:
        return None
    # Express the true direction relative to the line of sight, in the crop frame.
    ids = [0, 1, 5, 6, 7, 8, 9, 13, 17]
    view = np.r_[(p[ids].mean(0) - k[:2, 2]) / np.diag(k)[:2], 1.0]
    view /= np.linalg.norm(view)
    axis = np.array([view[1], -view[0], 0.0])
    ray = xyz[8] - xyz[5]
    turned = np.cross(axis, ray)
    ray = ray + turned + np.cross(axis, turned) / (1 + view[2])
    ray[:2] = rotation @ ray[:2]
    reach = [
        np.linalg.norm(xyz[b + 3] - xyz[b])
        / np.linalg.norm(np.diff(xyz[b : b + 4], axis=0), axis=1).sum()
        for b in CHAINS
    ]
    x = inputs(raw, conf.item(), side.item(), world)
    return np.concatenate([x, ray / np.linalg.norm(ray), reach]).astype(np.float32)


def train(rows):
    import torch
    from torch import nn

    torch.manual_seed(0)
    count = rows.shape[1] - 7
    x, ray, reach = rows[:, :count], rows[:, count : count + 3], rows[:, count + 3 :]
    mean, scale = x.mean(0), x.std(0) + 1e-3
    z = torch.tensor((x - mean) / scale)
    base, ray = torch.tensor(x[:, -3:]), torch.tensor(ray)
    straight = torch.tensor((reach > 0.93).astype(np.float32))
    # Half-bent fingers have no clear answer and are left out.
    clear = torch.tensor(((reach > 0.93) | (reach < 0.75)).astype(np.float32))
    balance = (clear * (1 - straight)).sum() / (clear * straight).sum()
    # Pointing hands are rare in the set but matter most here.
    points = (reach[:, 0] > 0.93) & (reach[:, 1:] < 0.85).all(1)
    clear *= torch.tensor(np.where(points, 3.0, 1.0)[:, None].astype(np.float32))

    def turn(y, i):
        d = nn.functional.normalize(y + base[i], dim=1)
        cross = torch.linalg.norm(torch.linalg.cross(d, ray[i]), dim=1)
        return torch.atan2(cross, (d * ray[i]).sum(1)).mean()

    def bits(y, i):
        loss = nn.functional.binary_cross_entropy_with_logits(
            y, straight[i], reduction="none", pos_weight=balance
        )
        return (loss * clear[i]).sum() / clear[i].sum()

    result = {"mean": mean, "scale": scale}
    for name, loss, outputs, chosen in (
        ("ray", turn, 3, np.flatnonzero(reach[:, 0] > 0.93)),
        ("bit", bits, 4, np.arange(len(x))),
    ):
        net = nn.Sequential(
            *(nn.Linear(count, 128), nn.SiLU(), nn.Dropout(0.1)),
            *(nn.Linear(128, 128), nn.SiLU(), nn.Dropout(0.1)),
            nn.Linear(128, outputs),
        )
        chosen = torch.tensor(chosen)
        batches = len(chosen) // 512
        adam = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
        rate = torch.optim.lr_scheduler.OneCycleLR(adam, 5e-3, total_steps=32 * batches)
        for _ in range(32):
            order = chosen[torch.randperm(len(chosen))]
            for k in range(batches):
                i = order[k * 512 : k * 512 + 512]
                error = loss(net(z[i] + 0.01 * torch.randn_like(z[i])), i)
                adam.zero_grad()
                error.backward()
                adam.step()
                rate.step()
        for n, layer in enumerate((net[0], net[3], net[6])):
            result[f"{name}{n}w"] = layer.weight.detach().numpy().T
            result[f"{name}{n}b"] = layer.bias.detach().numpy()
    np.savez_compressed(FILE, **{k: np.float32(v) for k, v in result.items()})


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    joints = json.loads((folder / "training_xyz.json").read_text())
    cameras = json.loads((folder / "training_K.json").read_text())
    images = sorted((folder / "training/rgb").glob("*.jpg"))
    order = np.random.default_rng(0).permutation(len(images))
    # Every hand in the set is a right hand, so mirror half of them.
    work = [
        (
            str(images[i]),
            joints[i % len(joints)],
            cameras[i % len(joints)],
            int(i),
            bool((i // 7) % 2),
            far,
        )
        for far, part in ((False, order), (True, order[:DISTANT]))
        for i in part
    ]
    with Pool(4, start) as pool:
        found = [r for r in pool.imap_unordered(sample, work, 32) if r is not None]
    train(np.array(found))
