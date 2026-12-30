"""Optional local models, loaded only by the associated analysis workers."""

import hashlib
import tempfile
from pathlib import Path
from time import sleep
from urllib.error import HTTPError
from urllib.request import urlopen

import cv2 as cv
import numpy as np

from fingers import view

ROOT = Path.home() / ".cache" / "sight"
ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
HUB = "https://huggingface.co/onnx-community/siglip2-base-patch32-256-ONNX/"
PALM = "palm_detection_mediapipe_2023feb.onnx"
GAZE = "gazelle_dinov3_vit_tiny_inout_1x3x640x640_1xNx4.onnx"
SPOT, READ = "text-find.onnx", "text-read.onnx"
PADDLE = "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_{}_onnx/resolve/"
LOOK = "siglip2-b32-256-q4.onnx"
HAND = "handpose_estimation_mediapipe_2023feb.onnx"
FACE = "face_recognition_sface_2021dec.onnx"
YUNET = "face_detection_yunet_2023mar.onnx"
MODELS = {
    PALM: (
        ZOO + "palm_detection_mediapipe/" + PALM,
        "78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c",
    ),
    YUNET: (
        ZOO + "face_detection_yunet/" + YUNET,
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "yolo26s-seg.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-seg.pt",
        "3da1d83e31caec96f9300eb4064f4f62882c133c7c264d63dfe61a7c197837a4",
    ),
    "yolo26l.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l.pt",
        "9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26",
    ),
    "yoloe-26l-seg-pf.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26l-seg-pf.pt",
        "8b0ff5ecfd5baa0ebed509efb00aacff52faae2f6770e7ffa2a223231b9653c0",
    ),
    "siglip2-b32-256.onnx": (
        HUB
        + "resolve/7efccb86b5b6601bfe9e14326e1c11b40b68d44c/onnx/vision_model_fp16.onnx",
        "44fcd984cf4ac4baba5b4776192c0b141a120c6981df49732c681d4fe8ddc718",
    ),
    "yolo26s-depth.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-depth.pt",
        "0ab8fa24504a5efa8dd8dd46870c25146ebd22508c64f5e29656e17c59bc24dd",
    ),
    GAZE: (
        "https://github.com/PINTO0309/gazelle-dinov3/releases/download/weights/" + GAZE,
        "9f817ac801a4cf2844567d1298ca61d17cfe3389c78c32868d05a1376d57a0a3",
    ),
    SPOT: (
        PADDLE.format("det")
        + "28fe5895c24fd108c19eb3e8479f4ab385fbfc62/inference.onnx",
        "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e",
    ),
    READ: (
        PADDLE.format("rec")
        + "b8f84f0b80c529de40b4fbb3544b84fa7233a513/inference.onnx",
        "5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634",
    ),
    LOOK: (
        (
            "https://huggingface.co/onnx-community/siglip2-base-patch32-256-ONNX/resolve/"
            "7efccb86b5b6601bfe9e14326e1c11b40b68d44c/onnx/vision_model_q4f16.onnx"
        ),
        "2811fb7243e1036bec127236089ebde43942d446874e6a36715e4c9b268ffec4",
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
}


def fetch(url, waits=(5, 20)):
    """The file behind an address. Busy servers get a second and a third try."""
    for wait in (*waits, None):
        try:
            with urlopen(url, timeout=60) as response:
                return response.read(256000000)
        except HTTPError as exc:
            if wait is None or exc.code != 429 and exc.code < 500:
                raise
            sleep(wait)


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
                tmp.write_bytes(fetch(url))
                if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
                    raise ValueError("checksum mismatch")
                tmp.replace(path)
        except (OSError, ValueError) as exc:
            print(name, exc, "Retry with .venv/bin/python extras.py")


def export(pt, side):
    import os
    import subprocess
    import sys

    if (
        not pt.is_file()
        or pt.with_suffix(".onnx").exists()
        or hashlib.sha256(pt.read_bytes()).hexdigest() != MODELS[pt.name][1]
    ):
        return
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        temp = Path(folder) / pt.name
        temp.write_bytes(pt.read_bytes())
        cmd = "from ultralytics import YOLO;import sys;YOLO(sys.argv[1]).export(format='onnx',imgsz=int(sys.argv[2]),simplify=False,opset=17,device='cpu')"
        done = subprocess.run(
            [sys.executable, "-c", cmd, str(temp), str(side)],
            env={**os.environ, "ULTRALYTICS_AUTOINSTALL": "false"},
            check=False,
        )
        if done.returncode == 0:
            temp.with_suffix(".onnx").replace(pt.with_suffix(".onnx"))
        else:
            print(f"Could not prepare {pt.name}. Continuing without it.")


def open_names(pt):
    """The larger open detector as one graph that only knows things.txt."""
    import subprocess
    import sys

    from vocabulary import CAREFUL

    if (ROOT / CAREFUL).exists() or not pt.is_file():
        return
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        temp = Path(folder) / CAREFUL
        cmd = [sys.executable, "prepare_gpu.py", "open", str(pt), str(temp)]
        done = subprocess.run(cmd, cwd=Path(__file__).parent, check=False)
        if done.returncode == 0 and temp.exists():
            words = temp.with_suffix(".json")
            words.replace(ROOT / words.name)
            temp.replace(ROOT / CAREFUL)
        else:
            print("Could not prepare the careful names. Continuing without them.")
            return
    for old in ROOT.glob("careful-names-*"):
        if old.stem != Path(CAREFUL).stem:
            old.unlink()


def session(name, threads=1):
    import onnxruntime as ort

    ort.disable_telemetry_events()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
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
        # Corrected index direction, four finger scores and the crop for the finger
        # reader, when available.
        self.extra = None
        self.refine = None
        try:
            from hand3d import Hand3D

            self.refine = Hand3D()
        except (OSError, ValueError, KeyError) as exc:
            print("3D correction unavailable", exc)
        self.fingers = None
        try:
            from fingers import Fingers

            self.fingers = Fingers()
        except Exception as exc:  # noqa: BLE001 - the joints alone can be counted too
            print("Finger reader unavailable", exc)
        self.backup = None
        self.retry_after = 0

    @staticmethod
    def crop(frame, p, pixels=False, initial=False, turn=0.0, zoom=1.0):
        # Rotate the crop so fingers point up, then undo the rotation on all world landmarks.
        x, y = p[2 if initial else 9] - p[0]
        radius = np.hypot(x, y)
        if radius < 9:
            return None
        if turn:
            c, d = np.cos(turn), np.sin(turn)
            x, y = c * x - d * y, d * x + c * y
        rotation = np.array([[-y, x], [-x, -y]]) / radius
        local = p @ rotation.T
        center = (local.max(0) + local.min(0)) / 2
        if initial:
            center[1] -= 0.4 * np.ptp(local[:, 1])
            scale = 224 / max(32, 3 * np.ptp(local, axis=0).max())
        else:
            # Curled fingers hardly widen the joints, so a fist also needs room by
            # palm size. In a tighter crop the model loses it every few frames.
            palm = max(radius, np.hypot(*(p[5] - p[17])), np.hypot(*(p[17] - p[0])))
            scale = 224 / max(32, 1.6 * np.ptp(local, axis=0).max(), 2.2 * palm)
        scale *= zoom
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

    def picture(self, frame, p):
        """Evidence for the finger reader when only the second model has joints."""
        data = self.crop(frame, p) if self.fingers is not None else None
        return data and (None, None, view(data[0]))

    def __call__(self, frame, p, initial=False, turn=0.0, zoom=1.0):
        data = self.crop(
            frame,
            p,
            self.engine is not None and self.engine.key == "hand3d-pixels",
            initial,
            turn,
            zoom,
        )
        if data is None:
            return None
        tensor, rotation, local, center, scale = data
        raw, conf, side, world = (
            self.engine.run(tensor)
            if self.engine
            else self.net.run(None, {"input_1": tensor})
        )
        swapped = False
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
                    swapped = True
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
        self.extra = None
        if self.refine is not None and not swapped:
            ray, straight = self.refine(raw, conf.item(), side.item(), world)
            ray[:2] = ray[:2] @ rotation
            seen = None
            if self.fingers is not None:
                seen = view(tensor, (raw, conf.item(), side.item(), world))
            self.extra = ray, straight, seen
        xyz = world.reshape(-1, 3).copy()
        xyz[:, :2] = xyz[:, :2] @ rotation
        if self.gesture:
            coords = raw.reshape(-1, 3).copy()
            coords[:, :2] = (coords[:, :2] - 112) @ rotation
            self.label = self.gesture(coords, side, xyz)
        return xyz


class Runner:
    def __init__(self, key, file, accelerated, threads=1):
        self.engine = None
        if accelerated:
            import acceleration as gpu

            if gpu.engine_path(key).exists():
                try:
                    self.engine = gpu.Engine(key)
                except RuntimeError as err:
                    print(key, err)
        if self.engine is None:
            self.net = session(file, threads)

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


if __name__ == "__main__":
    setup()
    for name, side in (
        ("yolo26s-seg.pt", 640),
        ("yolo26s-depth.pt", 384),
        ("yolo26l.pt", 640),
    ):
        export(ROOT / name, side)
    open_names(ROOT / "yoloe-26l-seg-pf.pt")
