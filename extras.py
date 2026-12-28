"""Optional local models, loaded only by the associated analysis workers."""

import hashlib
import tempfile
from pathlib import Path
from urllib.request import urlopen

import cv2 as cv
import numpy as np

ROOT = Path.home() / ".cache" / "sight"
ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
PALM = "palm_detection_mediapipe_2023feb.onnx"
HAND = "handpose_estimation_mediapipe_2023feb.onnx"
FACE = "face_recognition_sface_2021dec.onnx"
CLIP_URL = "https://huggingface.co/Xenova/mobileclip_s0/resolve/757d59c9c6870a76a4b0306f05f5061bca15c39f/"
MODELS = {
    PALM: (
        ZOO + "palm_detection_mediapipe/" + PALM,
        "78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c",
    ),
    "mobileclip-LICENSE": (
        CLIP_URL + "LICENSE",
        "18e4e6b95d7272051fabdad125ba0467549c181ef20b7fa0eafbac3825471483",
    ),
    "clip-text.onnx": (
        CLIP_URL + "onnx/text_model_quantized.onnx",
        "b8557b10e5c23a0126c6d2e6eba48d240484979007917d128953b31618a04211",
    ),
    "clip-tokens.json": (
        CLIP_URL + "tokenizer.json",
        "72ed5c96db5729294468543e4bc75fce14ca63f58e37300290189ba1c1e52b85",
    ),
    "clip-image.onnx": (
        CLIP_URL + "onnx/vision_model.onnx",
        "17d3c037b1d488c10c50e09f6009ea5a198caef4e0e8f4ea5617b7cb2d067ac0",
    ),
    "yolo26n-seg.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt",
        "361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f",
    ),
    "mobile.onnx": (
        "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx",
        "c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5",
    ),
    "depth16.onnx": (
        "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_fp16.onnx",
        "2df6223f206b5164e21f664ace61dabeb9bb6a49b8b5a3e00510b4807d0f5b04",
    ),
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

    ort.disable_telemetry_events()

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


def lite():
    import io
    import zipfile

    from ai_edge_litert.interpreter import Interpreter

    with (
        zipfile.ZipFile(ROOT / "gesture.task") as task,
        zipfile.ZipFile(io.BytesIO(task.read("hand_landmarker.task"))) as bundle,
    ):
        net = Interpreter(
            model_content=bundle.read("hand_landmarks_detector.tflite"), num_threads=1
        )
    net.allocate_tensors()

    def run(x):
        net.set_tensor(net.get_input_details()[0]["index"], x)
        net.invoke()
        return [net.get_tensor(v["index"]) for v in net.get_output_details()]

    return run


class World:
    def __init__(self, accelerated=False):
        self.engine = None
        if accelerated:
            import acceleration as gpu

            for key in ("hand3d-pixels", "hand3d"):
                if gpu.engine_path(key).exists():
                    try:
                        self.engine = gpu.Engine(key)
                        break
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
        self.backup = None
        self.retry_after = 0

    @staticmethod
    def crop(frame, p, pixels=False, initial=False):
        # Rotate the crop so fingers point up, then undo the rotation on all world landmarks.
        x, y = p[2 if initial else 9] - p[0]
        radius = np.hypot(x, y)
        if radius < 9:
            return None
        rotation = np.array([[-y, x], [-x, -y]]) / radius
        local = p @ rotation.T
        scale = 224 / max(32, 1.52 * np.ptp(local, axis=0).max())
        center = (local.max(0) + local.min(0)) / 2
        if initial:
            center[1] -= 0.4 * np.ptp(local[:, 1])
            scale = 224 / max(32, 3 * np.ptp(local, axis=0).max())
        matrix = np.column_stack((rotation * scale, 112 - center * scale))
        if scale < 0.7:
            crop = cv.resize(
                cv.warpAffine(frame, matrix * 2, (448, 448)),
                (224, 224),
                interpolation=cv.INTER_AREA,
            )
        else:
            crop = cv.warpAffine(frame, matrix, (224, 224))
        tensor = (
            crop[None]
            if pixels
            else np.ascontiguousarray(crop[None, :, :, ::-1], dtype=np.float32) / 255
        )
        return tensor, rotation, local, center, scale

    def __call__(self, frame, p, initial=False):
        data = self.crop(
            frame,
            p,
            self.engine is not None and self.engine.key == "hand3d-pixels",
            initial,
        )
        if data is None:
            return None
        tensor, rotation, local, center, scale = data
        raw, conf, side, world = (
            self.engine.run(tensor)
            if self.engine
            else self.net.run(None, {"input_1": tensor})
        )
        # Run the alternate landmarker only on weak crops, with a bounded retry rate.
        from time import monotonic

        if conf.item() < 0.60 and monotonic() >= self.retry_after:
            self.retry_after = monotonic() + 0.16
            try:
                if self.backup is None:
                    self.backup = lite()
                x = (
                    tensor
                    if tensor.dtype != np.uint8
                    else tensor[:, :, :, ::-1].astype(np.float32) / 255
                )
                alternative = self.backup(x)
                if alternative[1].item() > 0.80:
                    raw, conf, side, world = alternative
            except (ValueError, RuntimeError, ImportError, KeyError, OSError) as exc:
                self.retry_after = float("inf")
                print("Alternate landmark model unavailable", exc)
        if (
            not 0.48 <= conf.item()
            or not np.isfinite(world).all()
            or not np.isfinite(raw).all()
        ):
            return None
        predicted = (raw.reshape(-1, 3)[:, :2] - 112) / scale + center
        anchors = predicted[[0, 5, 9, 13, 17, 1, 2]] if initial else predicted
        if np.median(np.linalg.norm(anchors - local, axis=1)) * scale > 42:
            return None
        self.refined = predicted @ rotation
        self.confidence = float(conf.item())
        xyz = world.reshape(-1, 3).copy()
        xyz[:, :2] = xyz[:, :2] @ rotation
        if self.gesture:
            coords = raw.reshape(-1, 3).copy()
            coords[:, :2] = (coords[:, :2] - 112) @ rotation
            self.label = self.gesture(coords, side, xyz)
        return xyz


class Runner:
    def __init__(self, key, file, accelerated):
        self.engine = None
        if accelerated:
            import acceleration as gpu

            if gpu.engine_path(key).exists():
                try:
                    self.engine = gpu.Engine(key)
                except RuntimeError as err:
                    print(key, err)
        if self.engine is None:
            self.net = session(file)

    def __call__(self, blob):
        if self.engine:
            return self.engine.run(blob)
        return self.net.run(None, {self.net.get_inputs()[0].name: blob})


class Face:
    def __init__(self, accelerated):
        self.base = cv.FaceRecognizerSF.create(str(ROOT / FACE), "")
        self.alignCrop = self.base.alignCrop
        self.engine = None
        if accelerated:
            import acceleration as gpu

            if gpu.engine_path("sface").exists():
                try:
                    self.engine = gpu.Engine("sface")
                except RuntimeError as err:
                    print(err)

    def feature(self, aligned):
        if self.engine:
            return self.engine.run(cv.dnn.blobFromImage(aligned, swapRB=True))[0].copy()
        return self.base.feature(aligned)


class Depth:
    def __init__(self, accelerated=False):
        self.net = Runner("depth16", "depth.onnx", accelerated)

    def __call__(self, frame):
        rgb = cv.resize(frame, (294, 196))[:, :, ::-1] / 255.0
        blob = ((rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(
            2, 0, 1
        )
        raw = self.net(blob[None].astype(np.float32))[0].squeeze()
        return cv.normalize(raw, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U)


if __name__ == "__main__":
    setup()
    pt = ROOT / "yolo26n-seg.pt"
    if (
        pt.is_file()
        and not pt.with_suffix(".onnx").exists()
        and hashlib.sha256(pt.read_bytes()).hexdigest() == MODELS[pt.name][1]
    ):
        import os
        import subprocess
        import sys

        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            temp = Path(folder) / pt.name
            temp.write_bytes(pt.read_bytes())
            cmd = "from ultralytics import YOLO;import sys;YOLO(sys.argv[1]).export(format='onnx',imgsz=384,simplify=False,opset=17,device='cpu')"
            if (
                subprocess.run(
                    [sys.executable, "-c", cmd, str(temp)],
                    env={**os.environ, "ULTRALYTICS_AUTOINSTALL": "false"},
                    check=False,
                ).returncode
                == 0
            ):
                temp.with_suffix(".onnx").replace(pt.with_suffix(".onnx"))
            else:
                print("Second detector unavailable. Keeping YOLOE.")
