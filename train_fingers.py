"""Reproduce fingers.onnx. Development only, never run at install.

Usage: python train_fingers.py FOLDER WEIGHTS
Needs onnx and timm besides the packages of the app. FOLDER holds
  gestures/NAME/*.jpg   photos of HaGRIDv2 (https://github.com/hukenovs/hagrid), from its
                        training split only, whose people appear in no other split
  training/rgb, training_xyz.json, training_K.json   FreiHAND, see train_hand3d.py
WEIGHTS is mobilenetv4_conv_small_050.e3000_r224_in1k from the timm library.
"""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

import extras
from fingers import COUNT, FILE, SIDE
from hand3d import inputs

NONE = np.nan  # A finger that people hold either way in this gesture.
GESTURES = {
    "call": (1, 0, 0, 0, 1),
    "dislike": (1, 0, 0, 0, 0),
    "fist": (0, 0, 0, 0, 0),
    "four": (0, 1, 1, 1, 1),
    "like": (1, 0, 0, 0, 0),
    "little_finger": (0, 0, 0, 0, 1),
    "middle_finger": (NONE, 0, 1, 0, 0),
    "mute": (NONE, 1, 0, 0, 0),
    "ok": (NONE, 0, 1, 1, 1),
    "one": (0, 1, 0, 0, 0),
    "palm": (1, 1, 1, 1, 1),
    "peace": (0, 1, 1, 0, 0),
    "peace_inverted": (0, 1, 1, 0, 0),
    "point": (NONE, 1, 0, 0, 0),
    "rock": (NONE, 1, 0, 0, 1),
    "stop": (NONE, 1, 1, 1, 1),
    "stop_inverted": (NONE, 1, 1, 1, 1),
    "three": (0, 1, 1, 1, 0),
    "three2": (1, 1, 1, 0, 0),
    "three3": (0, 1, 1, 0, 1),
    "three_gun": (1, 1, 1, 0, 0),
    "thumb_index": (1, 1, 0, 0, 0),
    "thumb_index2": (1, 1, 0, 0, 0),
    "two_up": (0, 1, 1, 0, 0),
    "two_up_inverted": (0, 1, 1, 0, 0),
}


def outstanding(xyz):
    """Whether the index finger of a measured hand reaches past the others.

    People point with the others half bent, so this looks at lengths and not at bends.
    """
    palm = max(np.linalg.norm(xyz[9] - xyz[0]), np.linalg.norm(xyz[17] - xyz[5]))
    reach = np.linalg.norm(xyz[[8, 12, 16, 20]] - xyz[0], axis=1) / palm
    ahead = reach[0] - reach[1:].max()
    length = np.linalg.norm(np.diff(xyz[5:9], axis=0), axis=1).sum()
    straight = np.linalg.norm(xyz[8] - xyz[5]) / length
    if ahead > 0.3 and straight > 0.92:
        return 1
    return 0 if ahead < 0.12 or straight < 0.85 else NONE


COPIES = 4  # One clean and three spoiled versions of every gesture photo.
ROUNDS = 6
BATCH = 96


def extent(p):
    return float(np.ptp(p, axis=0).max())


def glove(image, p, rng):
    """Recolor the skin around the joints so the hand looks gloved."""
    h, w = image.shape[:2]
    span = max(np.linalg.norm(p[9] - p[0]), np.linalg.norm(p[5] - p[17]), 4)
    near = np.zeros((h, w), np.uint8)
    cv.fillConvexPoly(near, cv.convexHull(p.astype(np.float32)).astype(np.int32), 255)
    side = 2 * max(1, int(0.25 * span)) + 1
    near = cv.dilate(near, np.ones((side, side), np.uint8))
    lab = cv.cvtColor(image, cv.COLOR_BGR2LAB).astype(np.float32)
    x, y = np.clip(p[[0, 5, 9, 13, 17]].mean(0).astype(int), 0, [w - 1, h - 1])
    r = max(1, int(0.2 * span))
    patch = lab[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1]
    skin = np.median(patch.reshape(-1, 3), axis=0)
    away = np.hypot(lab[:, :, 1] - skin[1], lab[:, :, 2] - skin[2])
    mask = ((away < 14) & (near > 0)).astype(np.float32)
    mask = cv.blur(mask, (3, 3))[:, :, None]
    color = [rng.uniform(20, 220), rng.uniform(100, 156), rng.uniform(100, 156)]
    if rng.uniform() < 0.3:
        color = [rng.uniform(15, 60), 128, 128]
    fabric = color + (lab - skin) * [rng.uniform(0.4, 0.9), 0.3, 0.3]
    mixed = np.clip(lab * (1 - mask) + fabric * mask, 0, 255).astype(np.uint8)
    return cv.cvtColor(mixed, cv.COLOR_LAB2BGR)


def smear(image, length, rng):
    """Motion blur along a random direction."""
    n = int(np.ceil(length)) | 1
    kernel = np.zeros((n + 2, n + 2), np.float32)
    turn = rng.uniform(0, np.pi)
    half = np.array([np.cos(turn), np.sin(turn)]) * length / 2
    a, b = (np.rint(((n + 1) / 2 + d) * 16).astype(int).tolist() for d in (-half, half))
    cv.line(kernel, a, b, 1.0, 1, cv.LINE_AA, 4)
    return cv.filter2D(image, -1, kernel / kernel.sum())


def spoil(image, p, rng):
    """A photo the way a webcam sees a small, dark, moving or partly hidden hand."""
    p = p.copy()
    if rng.uniform() < 0.8:
        size = np.exp(rng.uniform(np.log(22), np.log(170)))
        ratio = min(1, size / max(1, extent(p)))
        h, w = image.shape[:2]
        image = cv.resize(image, None, fx=ratio, fy=ratio, interpolation=cv.INTER_AREA)
        p *= [image.shape[1] / w, image.shape[0] / h]
    span = extent(p)
    if rng.uniform() < 0.12:
        image = glove(image, p, rng)
    if rng.uniform() < 0.08:
        r = 2 * rng.uniform(0.12, 0.3) * span
        spot = tuple(map(float, p[rng.integers(21)]))
        box = spot, (r, r * rng.uniform(0.5, 2)), rng.uniform(0, 180)
        image = cv.ellipse(image.copy(), box, tuple(rng.uniform(0, 200, 3)), -1)
    kind = rng.uniform()
    if kind < 0.25:
        sigma = max(0.3, rng.uniform(0.01, 0.035) * span)
        image = cv.GaussianBlur(image, (0, 0), sigma)
    elif kind < 0.5:
        image = smear(image, max(1, rng.uniform(0.03, 0.16) * span), rng)
    x = image.astype(np.float32) / 255
    if rng.uniform() < 0.5:
        x = x ** rng.uniform(0.7, 1.6) * np.exp(rng.uniform(np.log(0.18), np.log(1.2)))
    if rng.uniform() < 0.3:
        x = x * rng.uniform(0.8, 1.2, 3)
    if rng.uniform() < 0.1:
        x = np.repeat(x.mean(2, keepdims=True), 3, 2)
    if rng.uniform() < 0.8:
        light = np.maximum(x, 0) * rng.uniform(0, 0.002)
        x = x + rng.normal(0, 1, x.shape) * np.sqrt(light + rng.uniform(0, 0.022) ** 2)
    image = np.clip(x * 255, 0, 255).astype(np.uint8)
    if rng.uniform() < 0.7:
        quality = [cv.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 95))]
        image = cv.imdecode(cv.imencode(".jpg", image, quality)[1], 1)
    return image, p


def sample(net, image, p, rng):
    """Real answers of the joint model for one hand, and the crop it looked at."""
    if rng.uniform() < 0.5:
        image = image[:, ::-1].copy()
        p = p * [-1, 1] + [image.shape[1] - 1, 0]
    span = max(np.linalg.norm(p[9] - p[0]), np.linalg.norm(p[5] - p[17]))
    turn = rng.normal(0, 0.12)
    c, s = np.cos(turn), np.sin(turn)
    guess = (p - p[0]) * rng.uniform(0.9, 1.1) @ np.array([[c, -s], [s, c]]) + p[0]
    guess = guess + rng.normal(0, 0.1 * span, 2)
    guess = guess + rng.normal(0, 0.05 * span + 0.3, p.shape)
    for _ in range(1 + int(rng.uniform() < 0.3)):
        data = extras.World.crop(image, guess)
        if data is None:
            return None
        tensor, rotation, _local, center, scale = data
        raw, conf, side, world = net.run(None, {"input_1": tensor})
        guess = ((raw.reshape(-1, 3)[:, :2] - 112) / scale + center) @ rotation
    wrong = np.median(np.linalg.norm(guess - p, axis=1))
    if conf.item() < 0.4 or wrong > 0.45 * span:
        return None
    crop = cv.resize(
        (tensor[0] * 255).astype(np.uint8), (112, 112), interpolation=cv.INTER_AREA
    )
    return crop, inputs(raw, conf.item(), side.item(), world).astype(np.float32)


def locate(tracker, image, clock):
    """Joints of the raised hand on the clean photo, by the app's own tracker."""
    from vision import Hands

    clock[0] += 9
    tracker.tracker, tracker.retry = Hands(), 1e18
    for _ in range(2):
        clock[0] += 0.05
        hands = sorted(tracker(image), key=lambda h: h[0][:, 1].mean())
    if not hands:
        return None
    p = hands[0][0].astype(float)
    # Two hands at one height leave open which of them makes the gesture.
    if len(hands) > 1 and hands[1][0][:, 1].mean() - p[:, 1].mean() < 0.6 * extent(p):
        return None
    return p


def cut(image, p):
    """The surroundings of the hand, which keeps spoiling a photo quick."""
    middle, reach = (p.min(0) + p.max(0)) / 2, 1.7 * max(40, extent(p))
    a = np.maximum(middle - reach, 0).astype(int)
    b = (middle + reach).astype(int) + 1
    return image[a[1] : b[1], a[0] : b[0]].copy(), p - a


def gestures(folder, net):
    from types import SimpleNamespace

    import palms
    import tracking
    import vision

    clock = [100.0]
    for module in (vision, palms, tracking):
        module.monotonic = lambda: clock[0]
    args = SimpleNamespace(cpu=True, weights=None, size=None)
    tracker = vision.load("hands", args)
    for name, fingers in GESTURES.items():
        points = float(fingers[1] == 1 and not any(fingers[2:]))
        for n, path in enumerate(sorted((folder / "gestures" / name).glob("*.jpg"))):
            image = cv.imread(str(path))
            p = locate(tracker, image, clock)
            if p is None:
                continue
            image, p = cut(image, p)
            for copy in range(COPIES):
                rng = np.random.default_rng([n, copy, len(name)])
                view = spoil(image, p, rng) if copy else (image, p)
                found = sample(net, *view, rng)
                if found:
                    yield *found, (*fingers, points), 1.0


def measured(folder, net, count=45000):
    """FreiHAND photos. Half-bent fingers have no clear answer and are left out."""
    joints = json.loads((folder / "training_xyz.json").read_text())
    cameras = json.loads((folder / "training_K.json").read_text())
    images = sorted((folder / "training/rgb").glob("*.jpg"))
    for n, i in enumerate(np.random.default_rng(1).permutation(len(images))[:count]):
        xyz = np.array(joints[i % len(joints)])
        p = xyz @ np.array(cameras[i % len(joints)]).T
        p = p[:, :2] / p[:, 2:]
        reach = [
            np.linalg.norm(xyz[b + 3] - xyz[b])
            / np.linalg.norm(np.diff(xyz[b : b + 4], axis=0), axis=1).sum()
            for b in (1, 5, 9, 13, 17)
        ]
        across = xyz[5] - xyz[17]
        outside = (xyz[4] - xyz[5]) @ across / (across @ across)
        palm = np.linalg.norm(xyz[9] - xyz[0])
        spread = np.linalg.norm(xyz[4] - xyz[5]) / palm
        thumb = NONE
        if reach[0] > 0.95 and (outside > 0.3 or spread > 0.65):
            thumb = 1
        elif outside < -0.1 or spread < 0.33 or reach[0] < 0.85:
            thumb = 0
        rest = [1 if r > 0.93 else 0 if r < 0.75 else NONE for r in reach[1:]]
        rng = np.random.default_rng([n, 77])
        image = cv.imread(str(images[i]))
        view = spoil(image, p, rng) if n % 4 else (image, p)
        found = sample(net, *view, rng)
        if found:
            yield *found, (thumb, *rest, outstanding(xyz)), 0.6


def vary(crop, rng):
    """Slightly different crop and light in every round."""
    scale, turn = SIDE / rng.uniform(90, 118), rng.normal(0, 0.1)
    c, s = scale * np.cos(turn), scale * np.sin(turn)
    matrix = np.array([[c, -s], [s, c]])
    shift = SIDE / 2 - matrix @ (56 + rng.uniform(-6, 6, 2))
    crop = cv.warpAffine(
        crop,
        np.column_stack([matrix, shift]),
        (SIDE, SIDE),
        borderMode=cv.BORDER_REPLICATE,
    )
    if rng.uniform() < 0.5:
        light = (crop - 128.0) * rng.uniform(0.7, 1.3) + 128 + rng.uniform(-25, 25)
        crop = np.clip(light, 0, 255).astype(np.uint8)
    return crop


def network(weights, joints):
    import timm
    import torch
    from safetensors.torch import load_file
    from torch import nn

    class Reader(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = timm.create_model("mobilenetv4_conv_small_050")
            self.body.load_state_dict(load_file(weights))
            self.body.reset_classifier(0)
            width = self.body.num_features
            self.norm = nn.BatchNorm1d(width)
            self.joints = nn.Sequential(nn.Linear(COUNT, 128), nn.SiLU())
            self.head = nn.Sequential(
                *(nn.Dropout(0.2), nn.Linear(width + 128, 128), nn.SiLU()),
                *(nn.Dropout(0.2), nn.Linear(128, 5)),
            )
            self.lead = nn.Sequential(
                *(nn.BatchNorm1d(width + 128), nn.Dropout(0.2)),
                *(nn.Linear(width + 128, 96), nn.SiLU()),
                *(nn.Dropout(0.3), nn.Linear(96, 1)),
            )
            self.register_buffer("mean", torch.tensor(joints.mean(0)))
            self.register_buffer("scale", torch.tensor(joints.std(0) + 1e-3))
            color = torch.tensor([[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]])
            self.register_buffer("color", color[:, None, :, None, None])

        def forward(self, picture, joints):
            # Zeros mean that the joints are unknown.
            unknown = (joints.abs().sum(1, keepdim=True) < 1e-6).float()
            joints = (joints - self.mean) / self.scale * (1 - unknown)
            picture = (picture / 255 - self.color[0]) / self.color[1]
            seen = self.norm(self.body.forward_features(picture).mean((2, 3)))
            both = torch.cat([seen, self.joints(joints)], 1)
            # Whether the index finger stands out is learned later, without a say
            # in what the rest of the network looks for.
            return torch.cat([self.head(both), self.lead(both.detach())], 1)

    return Reader()


def train(rows, weights):
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits

    torch.manual_seed(0)
    crops, joints, fingers, weight = (np.array(v) for v in zip(*rows))
    fingers = fingers.astype(np.float32)
    known = np.isfinite(fingers) * weight[:, None].astype(np.float32)
    # Pointing hands are rare. Both answers count the same in total.
    points = known[:, 5] * (fingers[:, 5] == 1)
    other = known[:, 5] - points
    balance = points / points.sum() + other / other.sum()
    known[:, 5] = balance * known[:, :5].sum() / 10
    truth = np.nan_to_num(fingers) * 0.96 + 0.02
    net = network(weights, joints)
    body = {id(p) for p in net.body.parameters()}
    rest = [p for p in net.parameters() if id(p) not in body]
    steps = ROUNDS * len(crops) // BATCH
    groups = [{"params": list(net.body.parameters())}, {"params": rest}]
    adam = torch.optim.AdamW(groups, 1e-3, weight_decay=0.02)
    rate = torch.optim.lr_scheduler.OneCycleLR(
        adam, [1e-3, 3e-3], total_steps=steps, pct_start=0.15
    )
    rng = np.random.default_rng(0)
    order = np.concatenate([rng.permutation(len(crops)) for _ in range(ROUNDS + 1)])
    for step in range(steps):
        i = order[step * BATCH : (step + 1) * BATCH]
        picture = np.array([vary(crops[k], rng) for k in i]).transpose(0, 3, 1, 2)
        noise = 0.03 * net.scale * torch.randn(len(i), COUNT)
        x = torch.tensor(joints[i]) + noise
        # Sometimes the picture has to be enough.
        x[torch.rand(len(i)) < 0.15] = 0
        odds = net(torch.tensor(picture).float(), x)
        loss = binary_cross_entropy_with_logits(
            odds, torch.tensor(truth[i]), reduction="none"
        )
        used = torch.tensor(known[i])
        loss = (loss * used).sum() / used.sum()
        adam.zero_grad()
        loss.backward()
        adam.step()
        rate.step()
        if step % 200 == 0:
            print(step, steps, round(loss.item(), 3), flush=True)
    return net.eval()


def save(net, path=FILE):
    """Write the network with half precision weights that widen when loaded."""
    import onnx
    import torch
    from onnx import TensorProto, helper, numpy_helper

    example = torch.rand(1, 3, SIDE, SIDE) * 255, torch.zeros(1, COUNT)
    torch.onnx.export(
        net,
        example,
        str(path),
        input_names=["picture", "joints"],
        output_names=["odds"],
        opset_version=17,
        dynamo=False,
    )
    model = onnx.load(str(path))
    graph = model.graph
    for tensor in list(graph.initializer):
        value = numpy_helper.to_array(tensor)
        if value.dtype == np.float32 and value.size > 64:
            short = tensor.name + "_half"
            graph.initializer.remove(tensor)
            graph.initializer.append(
                numpy_helper.from_array(value.astype(np.float16), short)
            )
            graph.node.insert(
                0,
                helper.make_node("Cast", [short], [tensor.name], to=TensorProto.FLOAT),
            )
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    joint_model = extras.session(extras.HAND)
    collected = [*gestures(root, joint_model), *measured(root, joint_model)]
    save(train(collected, sys.argv[2]))
