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
    "gesture.task": (
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
        "97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482",
    ),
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


class Classifier:
    """MediaPipe pretrained embedding and gesture heads for image + metric joints."""

    def __init__(self):
        import io
        import zipfile

        from ai_edge_litert.interpreter import Interpreter

        with (
            zipfile.ZipFile(ROOT / "gesture.task") as bundle,
            zipfile.ZipFile(
                io.BytesIO(bundle.read("hand_gesture_recognizer.task"))
            ) as assets,
        ):
            self.embed = Interpreter(
                model_content=assets.read("gesture_embedder.tflite"), num_threads=1
            )
            self.classify = Interpreter(
                model_content=assets.read("canned_gesture_classifier.tflite"),
                num_threads=1,
            )
        for t in (self.embed, self.classify):
            t.allocate_tensors()
        self.inputs = {d["name"]: d["index"] for d in self.embed.get_input_details()}
        self.embedding = self.embed.get_output_details()[0]["index"]
        self.input = self.classify.get_input_details()[0]["index"]
        self.output = self.classify.get_output_details()[0]["index"]

    def __call__(self, coords, side, xyz):
        for name, value in [("hand", coords), ("world_hand", xyz)]:
            normalized = (value - value[0]) / max(
                1e-6, np.ptp(value[:, :2], axis=0).max()
            )
            self.embed.set_tensor(
                self.inputs[name], normalized[None].astype(np.float32)
            )
        self.embed.set_tensor(self.inputs["handedness"], side.astype(np.float32))
        self.embed.invoke()
        self.classify.set_tensor(self.input, self.embed.get_tensor(self.embedding))
        self.classify.invoke()
        scores = self.classify.get_tensor(self.output)[0]
        return int(scores.argmax()), float(scores.max())


class World:
    def __init__(self, accelerated=False):
        self.engine = None
        if accelerated:
            import acceleration as gpu

            if gpu.engine_path("hand3d").exists():
                try:
                    self.engine = gpu.Engine("hand3d")
                except RuntimeError as err:
                    print("Hand refinement", err)
        if self.engine is None:
            self.net = session(HAND)
        self.gesture = None
        try:
            if (ROOT / "gesture.task").exists():
                self.gesture = Classifier()
        except (RuntimeError, ImportError, ValueError, OSError) as exc:
            print("Gesture classifier unavailable", exc)
        self.label = (0, 0.0)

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
        tensor = np.ascontiguousarray(crop[None, :, :, ::-1], dtype=np.float32) / 255
        raw, conf, side, world = (
            self.engine.run(tensor)
            if self.engine
            else self.net.run(None, {"input_1": tensor})
        )
        if conf.item() < 0.48 or not np.isfinite(world).all():
            return None
        delta = raw.reshape(-1, 3)[:, :2] - (local - center) * scale - 112
        if np.median(np.linalg.norm(delta, axis=1)) > 36:
            return None
        xyz = world.reshape(-1, 3).copy()
        xyz[:, :2] = xyz[:, :2] @ rotation
        if self.gesture:
            coords = raw.reshape(-1, 3).copy()
            coords[:, :2] = (coords[:, :2] - 112) @ rotation
            self.label = self.gesture(coords, side, xyz)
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
