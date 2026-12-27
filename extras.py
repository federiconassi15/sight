"""Optional local models, loaded only by the associated analysis workers."""

import hashlib
import tempfile
from pathlib import Path
from urllib.request import urlopen

import cv2 as cv
import numpy as np

ROOT = Path.home() / ".cache" / "sight"
ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
HAND = "handpose_estimation_mediapipe_2023feb.onnx"
FACE = "face_recognition_sface_2021dec.onnx"
MODELS = {
    HAND: (
        ZOO + "handpose_estimation_mediapipe/" + HAND,
        "db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c",
    ),
    FACE: (
        ZOO + "face_recognition_sface/" + FACE,
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
    "depth.onnx": (
        "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx",
        "fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d",
    ),
}


def setup():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in MODELS.items():
        path = ROOT / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        print("Downloading", name, flush=True)
        try:
            with tempfile.TemporaryDirectory(dir=ROOT) as folder:
                tmp = Path(folder) / name
                with urlopen(url, timeout=60) as response:
                    tmp.write_bytes(response.read(64000000))
                if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
                    raise ValueError("checksum mismatch")
                tmp.replace(path)
        except (OSError, ValueError) as exc:
            print(name, exc, "Retry with .venv/bin/python extras.py")


def session(name):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(
        str(ROOT / name), opts, providers=["CPUExecutionProvider"]
    )


class World:
    def __init__(self):
        self.net = session(HAND)

    def __call__(self, frame, p):
        # Rotate the crop so fingers point up, then undo the rotation on all world landmarks.
        x, y = p[9] - p[0]
        radius = np.hypot(x, y)
        if radius < 9:
            return None
        rotation = np.array([[-y, x], [-x, -y]]) / radius
        local = p @ rotation.T
        scale = 224 / max(32, 1.52 * np.ptp(local, axis=0).max())
        center = (local.max(0) + local.min(0)) / 2
        matrix = np.column_stack((rotation * scale, 112 - center * scale))
        crop = cv.warpAffine(frame, matrix, (224, 224))
        raw, conf, _, world = self.net.run(
            None, {"input_1": crop[None, :, :, ::-1].astype(np.float32) / 255}
        )
        if conf.item() < 0.48 or not np.isfinite(world).all():
            return None
        delta = raw.reshape(-1, 3)[:, :2] - (local - center) * scale - 112
        if np.median(np.linalg.norm(delta, axis=1)) > 36:
            return None
        xyz = world.reshape(-1, 3)
        xyz[:, :2] = xyz[:, :2] @ rotation
        return xyz


class Depth:
    def __init__(self):
        self.net = session("depth.onnx")

    def __call__(self, frame):
        rgb = cv.resize(frame, (294, 196))[:, :, ::-1] / 255.0
        blob = ((rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(
            2, 0, 1
        )
        raw = self.net.run(
            None, {self.net.get_inputs()[0].name: blob[None].astype(np.float32)}
        )[0].squeeze()
        return cv.normalize(raw, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U)


if __name__ == "__main__":
    setup()
