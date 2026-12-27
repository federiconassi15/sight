"""Model adapters and camera-independent finger geometry."""

from collections import deque

import numpy as np

import acceleration as gpu
from tracking import Objects, TrackedPose


def distance(a, b):
    return float(np.linalg.norm(a - b))


def angle(a, b, c):
    u, v = a - b, c - b
    cosine = np.dot(u, v) / max(1e-8, np.linalg.norm(u) * np.linalg.norm(v))
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def fingers(p):
    # Use palm-relative distances so turning the wrist doesn't flip the count.
    palm = distance(p[0], p[9])
    if palm < 5:
        return None
    thumb = (
        angle(p[2], p[3], p[4]) > 137
        and distance(p[4], p[17]) > 1.12 * palm
        and distance(p[4], p[9]) > 0.72 * palm
    )
    bits = [bool(thumb)]
    for i in (5, 9, 13, 17):
        bits.append(
            bool(
                angle(p[i], p[i + 1], p[i + 3]) > 140
                and distance(p[0], p[i + 3]) > distance(p[0], p[i + 1]) + 0.11 * palm
            )
        )
    return tuple(bits)


def gesture(bits):
    if bits and bits[1:] == (True, False, False, False):
        return "Pointing"
    if bits and bits[1:] == (False, True, False, False):
        return "Middle finger"
    return {
        (False, True, True, False, False): "V",
        (True,) * 5: "Open",
        (False,) * 5: "Fist",
        (True, False, False, False, False): "Thumb",
    }.get(bits, "")


def fused(bits, q, label):
    """Only override ambiguous 2D joints with decisive 3D or gesture evidence."""
    if q is None or bits is None:
        return bits
    angles = [angle(q[i], q[i + 1], q[i + 3]) for i in [1, 5, 9, 13, 17]]
    palm = distance(q[0], q[9])
    if palm < 1e-5:
        return bits
    out = list(bits)
    for j, i in enumerate((5, 9, 13, 17), 1):
        reach = distance(q[i], q[i + 3]) / max(
            1e-6, sum(distance(q[k], q[k + 1]) for k in range(i, i + 3))
        )
        if angles[j] > 143 and reach > 0.91:
            out[j] = True
        elif angles[j] < 98 or reach < 0.59:
            out[j] = False
    spread = distance(q[4], q[5]) / palm
    if angles[0] < 113 or spread < 0.36:
        out[0] = False
    elif angles[0] > 151 and spread > 0.64:
        out[0] = True
    # An open thumb can lie beside the index finger rather than splay out.
    if (
        all(out[1:])
        and spread > 0.38
        and distance(q[0], q[4]) > 1.16 * palm
        and angles[0] > 125
    ):
        out[0] = True
    kind, score = label
    if score >= 0.67:
        if kind == 1 and not any(out[1:]):
            out[0] = False
        if kind == 2 and all(out[1:]) and spread > 0.44:
            out[0] = True
        if kind in (4, 5) and not any(out[1:]):
            out[0] = True
        if kind == 3 and angles[1] > 126 and max(angles[2:]) < 123:
            out[1:] = [True, False, False, False]
        if kind == 6 and min(angles[1:3]) > 120 and max(angles[3:]) < 120:
            out[1:] = [True, True, False, False]
    return tuple(out)


class HandFrames(list):
    def __init__(self):
        super().__init__()
        self.world = {}


class HandPipeline:
    def __init__(self, predict, accelerated):
        self.predict = predict
        self.tracker = Hands()
        self.accelerated = accelerated
        self.model = None
        self.disabled = False

    def __call__(self, frame):
        poses = self.predict(frame)
        refinements = []
        for p, s in poses:
            xyz = None
            label = (0, 0.0)
            if not self.disabled and np.mean(s) > 0.32:
                try:
                    if self.model is None:
                        from extras import World

                        self.model = World(self.accelerated)
                    xyz = self.model(frame, p)
                    label = self.model.label
                except Exception as exc:  # noqa: BLE001 - keep basic tracking if optional model fails
                    print("3D hands unavailable:", exc, flush=True)
                    self.disabled = True
            refinements.append((xyz, label))
        return self.tracker.update(poses, refinements)


class Hands:
    def __init__(self):
        self.tracks = []

    def update(self, poses, refinements=None):
        old = self.tracks.copy()
        self.tracks = []
        result = HandFrames()
        for idx_pose, (p, s) in enumerate(poses):
            if np.mean(s) < 0.32:
                continue
            bits = fingers(p) if min(s[[0, 4, 8, 12, 16, 20]]) > 0.20 else None
            if refinements:
                xyz, label = refinements[idx_pose]
                if xyz is not None:
                    result.world[len(result)] = xyz
                    bits = fused(bits, xyz, label)
            history = deque(maxlen=3)
            if old:
                idx = min(range(len(old)), key=lambda i: distance(p[0], old[i][0]))
                if distance(p[0], old[idx][0]) < max(45, distance(p[0], p[9])):
                    history = old.pop(idx)[1]
            if (
                bits is not None
                and history
                and history[-1] is not None
                and sum(a != b for a, b in zip(bits, history[-1])) >= 2
            ):
                history.clear()
            history.append(bits)
            if bits is not None and len(history) == 3 and None not in history:
                bits = tuple(sum(v) >= 2 for v in zip(*history))
            self.tracks.append((p[0], history))
            result.append((p, s, bits))
        return result


def total(hands):
    if not hands or any(bits is None for _, _, bits in hands):
        return None
    return sum(sum(bits) for _, _, bits in hands)


def pose_adapter(model, limit):
    return TrackedPose(model, limit)


def load(kind, args):
    accelerated = gpu.use_gpu(args)
    if kind == "objects" and accelerated:
        if args.weights and args.weights != "yoloe-26s-seg-pf.pt":
            raise ValueError("GPU plans require the built-in YOLOE weights")
        if args.size not in (None, 512, 640):
            raise ValueError("GPU sizes are 512 or 640")
        return Objects(gpu.object_predictor(args), args)
    if kind == "objects":
        import torch
        from ultralytics import YOLOE

        torch.set_num_threads(2)
        device = "cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu"
        weights = args.weights or "yoloe-26s-seg-pf.pt"
        model = YOLOE(weights)
        print("Objects on", device, flush=True)

        def detect(frame):
            output = model.predict(
                frame,
                device=device,
                verbose=False,
                conf=args.conf,
                imgsz=640
                if getattr(args, "detail", False)
                else args.size or (384 if device == "cpu" else 512),
                quantize=16 if device != "cpu" else None,
                max_det=40,
            )[0]
            return [
                (tuple(map(int, row[:4])), output.names[int(row[-1])], float(row[-2]))
                for row in output.boxes.data.cpu().numpy()
            ]

        return Objects(detect, args)
    if accelerated:
        predict = pose_adapter(gpu.pose_models(kind), 3 if kind == "body" else 2)
        if kind == "body":
            return predict
        return HandPipeline(predict, True)
    import onnxruntime as ort
    from rtmlib import Hand, Wholebody

    # Avoid four independent pools each spinning on every Jetson CPU core.
    model = Wholebody(mode="lightweight") if kind == "body" else Hand()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    for part in (model.det_model, model.pose_model):
        path = getattr(part.session, "_model_path", None)
        if path:
            part.session = ort.InferenceSession(
                path, opts, providers=["CPUExecutionProvider"]
            )
    if kind == "body":
        return pose_adapter(model, 3)
    predict = pose_adapter(model, 2)
    return HandPipeline(predict, False)
