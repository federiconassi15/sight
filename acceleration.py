"""JetPack TensorRT backend. One CUDA stream and context per worker/model."""

import ctypes as ct
import os
from ctypes.util import find_library
from pathlib import Path

import cv2 as cv
import numpy as np

CACHE = Path.home() / ".cache" / "sight" / "trt-v1"


EXTRA = {
    "coco640": (640, 640),
    "sface": (112, 112),
    "naming": (256, 256),
}


def input_shape(key):
    if key == "palm":
        return (1, 192, 192, 3)
    if key.startswith("careful"):
        return (1, 3, 640, 640)
    if key in EXTRA:
        return (1, 3, *EXTRA[key])
    return (1, 224, 224, 3) if key.startswith("hand3d") else (1, 3, *SHAPES[key])


SHAPES = {
    "hands-det": (320, 320),
    "hands-pose": (256, 256),
    "body-det": (640, 640),
    "body-pose": (384, 288),
    "objects-512": (512, 512),
    "objects-640": (640, 640),
}


def jetson():
    return Path("/etc/nv_tegra_release").exists() or b"tegra" in (
        Path("/proc/device-tree/compatible").read_bytes()
        if Path("/proc/device-tree/compatible").exists()
        else b""
    )


def use_gpu(args):
    return not args.cpu and (getattr(args, "gpu", False) or jetson())


def engine_path(key):
    import tensorrt as trt

    if key.startswith("body-"):
        key = "xl384-" + key
    if key.startswith("objects-"):
        from vocabulary import LIST

        key = f"things-{LIST}-{key}"  # Built anew for every word list.
    return CACHE / f"{key}-{trt.__version__}.engine"


def usable_path(key):
    """The engine to load, an earlier build when the current one is missing."""
    path = engine_path(key)
    if path.exists() or not key.startswith("objects-"):
        return path
    older = [*path.parent.glob("*" + path.name[path.name.index(key) :])]
    return max(older, key=lambda p: p.stat().st_mtime, default=path)


def cuda_runtime():
    for name in (
        find_library("cudart"),
        "libcudart.so",
        "libcudart.so.13",
        "libcudart.so.12",
    ):
        if not name:
            continue
        try:
            return ct.CDLL(name)
        except OSError:
            continue
    raise RuntimeError("Missing CUDA runtime from JetPack")


def check(status):
    if status:
        raise RuntimeError(f"CUDA runtime returned error {status}")


def detector_rows(boxes, scores, iou):
    # The HumanArt detector's first category is person. Hand detector has one class.
    b = boxes[0].astype(np.float32)
    conf = scores[0, :, 0].astype(np.float32)
    xywh = b.copy()
    xywh[:, 2:] -= b[:, :2]
    ids = np.asarray(
        cv.dnn.NMSBoxes(xywh.tolist(), conf.tolist(), 0.3, iou), dtype=int
    ).reshape(-1)[:200]
    return np.column_stack((b[ids], conf[ids]))[None]


class Engine:
    def __init__(self, key):
        import tensorrt as trt

        self.key = key
        self.cuda = cuda_runtime()
        self.stream = ct.c_void_p()
        self.ptr = {}
        self.shared = {}
        check(self.cuda.cudaSetDevice(0))
        low, high = ct.c_int(), ct.c_int()
        check(self.cuda.cudaDeviceGetStreamPriorityRange(ct.byref(low), ct.byref(high)))
        priority = high.value if key.startswith(("hand", "palm")) else low.value
        check(
            self.cuda.cudaStreamCreateWithPriority(ct.byref(self.stream), 1, priority)
        )
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(
            usable_path(key).read_bytes()
        )
        if self.engine is None:
            raise RuntimeError("Cannot deserialize " + key)
        self.ctx = self.engine.create_execution_context()
        if self.ctx is None:
            raise RuntimeError("Cannot create execution context for " + key)
        names = [
            self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)
        ]
        (self.input,) = [
            n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT
        ]
        shape = input_shape(key)
        if -1 in self.engine.get_tensor_shape(
            self.input
        ) and not self.ctx.set_input_shape(self.input, shape):
            raise RuntimeError("Invalid input dimensions for " + key)
        self.host = {}
        for name in names:
            dims = tuple(self.ctx.get_tensor_shape(name))
            if min(dims) < 1:
                raise RuntimeError(f"Unexpected shape {name}: {dims}")
            a = np.empty(dims, dtype=trt.nptype(self.engine.get_tensor_dtype(name)))
            ptr = ct.c_void_p()
            # Mapped pinned buffers on integrated Jetson GPUs can avoid explicit
            # upload/download of small tensors. CUDA-owned storage for large tensors.
            mapped = False
            if (
                jetson()
                and a.nbytes <= 4 * 1024 * 1024
                and os.environ.get("SIGHT_MAPPED", "1") == "1"
            ):
                addr = ct.c_void_p()
                if (
                    self.cuda.cudaHostAlloc(ct.byref(addr), ct.c_size_t(a.nbytes), 2)
                    == 0
                ):
                    if self.cuda.cudaHostGetDevicePointer(ct.byref(ptr), addr, 0) == 0:
                        self.shared[name] = addr
                        buf = (ct.c_ubyte * a.nbytes).from_address(addr.value)
                        a = np.ndarray(a.shape, dtype=a.dtype, buffer=buf)
                        mapped = True
                    else:
                        self.cuda.cudaFreeHost(addr)
                if not mapped:
                    self.cuda.cudaGetLastError()
            if not mapped:
                check(self.cuda.cudaMalloc(ct.byref(ptr), ct.c_size_t(a.nbytes)))
            self.ptr[name] = ptr
            self.host[name] = a
            if not self.ctx.set_tensor_address(name, ptr.value):
                raise RuntimeError("Cannot bind " + name)
        if self.host[self.input].shape != shape:
            raise RuntimeError("Unexpected input shape")
        self.outputs = [n for n in names if n != self.input]
        if key == "coco640":
            self.outputs = ["output0", "output1"]
        if key.startswith("hand3d"):
            self.outputs = ["Identity", "Identity_1", "Identity_2", "Identity_3"]
        if key.endswith("-pose"):
            self.outputs = ["simcc_x", "simcc_y"]
        if key == "naming":
            self.outputs = ["pooler_output"]
        if key == "careful-everyday":
            self.outputs = ["output0"]
        if key.startswith(("objects", "careful-names")):
            self.outputs = ["xyxy", "confidence", "classes"]

    def run(self, array):
        src = self.host[self.input]
        if array.shape != src.shape:
            raise ValueError(f"{array.shape} vs {src.shape}")
        if src is not array:
            np.copyto(src, array, casting="same_kind")
        copy = self.cuda.cudaMemcpyAsync
        if self.input not in self.shared:
            check(
                copy(
                    self.ptr[self.input],
                    ct.c_void_p(src.ctypes.data),
                    ct.c_size_t(src.nbytes),
                    1,
                    self.stream,
                )
            )
        if not self.ctx.execute_async_v3(self.stream.value):
            raise RuntimeError("TensorRT failed on " + self.key)
        for n in self.outputs:
            if n in self.shared:
                continue
            out = self.host[n]
            check(
                copy(
                    ct.c_void_p(out.ctypes.data),
                    self.ptr[n],
                    ct.c_size_t(out.nbytes),
                    2,
                    self.stream,
                )
            )
        check(self.cuda.cudaStreamSynchronize(self.stream))
        return [self.host[n] for n in self.outputs]

    def inference(self, img):
        out = self.run(img.transpose(2, 0, 1)[None].astype(np.float32, copy=False))
        if self.key.endswith("-det"):
            boxes, scores = sorted(out, key=lambda a: a.shape[-1] != 4)
            return [
                detector_rows(boxes, scores, 0.65 if self.key == "body-det" else 0.6)
            ]
        return out

    def close(self):
        if self.stream.value:
            self.cuda.cudaStreamSynchronize(self.stream)
            for name, ptr in self.ptr.items():
                if name in self.shared:
                    self.cuda.cudaFreeHost(self.shared[name])
                else:
                    self.cuda.cudaFree(ptr)
            self.shared.clear()
            self.ptr.clear()
            self.cuda.cudaStreamDestroy(self.stream)
            self.stream = ct.c_void_p()

    def __del__(self):
        if getattr(self, "stream", None):
            self.close()


def build(key, path):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(Path(path).read_bytes()):
        raise RuntimeError(
            "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 << 20)
    if int(trt.__version__.split(".")[0]) < 11 and not key.startswith("hand3d-bench"):
        config.set_flag(trt.BuilderFlag.FP16)
    config.builder_optimization_level = 2
    inp = network.get_input(0)
    if -1 in inp.shape:
        profile = builder.create_optimization_profile()
        shape = input_shape(key)
        profile.set_shape(inp.name, shape, shape, shape)
        config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT build failed for " + key)
    dst = engine_path(key)
    tmp = dst.with_suffix(".tmp")
    tmp.write_bytes(bytes(plan))
    os.replace(tmp, dst)


def letterbox(frame, size, destination=None):
    h, w = frame.shape[:2]
    gain = size / max(h, w)
    rw, rh = max(1, round(w * gain)), max(1, round(h * gain))
    x, y = (size - rw) // 2, (size - rh) // 2
    im = np.full((size, size, 3), 114, np.uint8)
    im[y : y + rh, x : x + rw] = cv.resize(frame, (rw, rh))
    if destination is not None:
        np.multiply(
            im[:, :, ::-1].transpose(2, 0, 1), np.float32(1 / 255), out=destination[0]
        )
        return destination, gain, x, y
    return cv.dnn.blobFromImage(im, 1 / 255, swapRB=True), gain, x, y


def unpack(rows, names, shape, gain, x, y, threshold, most=40):
    h, w = shape[:2]
    result = []
    for row in rows[0]:
        if not np.isfinite(row[:6]).all() or row[4] < threshold:
            continue
        a, b, c, d = np.rint((row[:4] - [x, y, x, y]) / gain).astype(int)
        box = (max(0, int(a)), max(0, int(b)), min(w, int(c)), min(h, int(d)))
        if box[2] > box[0] and box[3] > box[1]:
            result.append((box, names[int(row[5])], float(row[4])))
        if len(result) >= most:
            break
    return result


def object_predictor(args):
    import json

    from vocabulary import THINGS

    names = json.loads((CACHE / "names.json").read_text())
    models = {}

    def predict(frame, least=None):
        size = 640 if getattr(args, "detail", False) or args.size == 640 else 512
        if size not in models:
            models.clear()
            models[size] = Engine(f"objects-{size}")
        engine = models[size]
        blob, gain, x, y = letterbox(frame, size, engine.host[engine.input])
        boxes, confidence, classes = models[size].run(blob)
        rows = decode_objects(
            boxes,
            confidence,
            classes,
            names,
            frame.shape,
            gain,
            x,
            y,
            args.conf if least is None else least,
        )
        return [row for row in rows if row[1] in THINGS]

    return predict


def decode_objects(boxes, confidence, classes, names, shape, gain, x, y, threshold):
    ids = np.flatnonzero(confidence[0, 0] >= threshold)
    ids = ids[np.argsort(-confidence[0, 0, ids])]
    rows = np.column_stack(
        (boxes[0][:, ids].T, confidence[0, 0, ids], classes[0, 0, ids])
    )
    most = 40 if threshold > 0.15 else 120
    return unpack(rows[None], names, shape, gain, x, y, threshold, most)


def pose_models(kind):
    """Reuse RTMLib coordinate transforms without allocating ORT sessions."""
    from types import SimpleNamespace

    detector_engine = Engine(kind + "-det")
    import onnxruntime as ort

    ort.disable_telemetry_events()
    from rtmlib.tools import YOLOX, RTMDet, RTMPose

    class Detector:
        def __init__(self):
            self.engine = detector_engine
            self.model_input_size = SHAPES[kind + "-det"][::-1]
            self.mean = (103.53, 116.28, 123.675)
            self.std = (57.375, 57.12, 58.395)

        def __call__(self, frame):
            cls = RTMDet if kind == "hands" else YOLOX
            img, ratio = cls.preprocess(self, frame)
            rows = self.engine.inference(img)[0]
            return rows[0, :, :4] / ratio

    class Pose:
        def __init__(self):
            self.engine = Engine(kind + "-pose")
            self.model_input_size = SHAPES[kind + "-pose"][::-1]
            self.mean = (123.675, 116.28, 103.53)
            self.std = (58.395, 57.12, 57.375)
            self.to_openpose = False

        preprocess = RTMPose.preprocess
        postprocess = RTMPose.postprocess
        __call__ = RTMPose.__call__

        def inference(self, img):
            return self.engine.inference(img)

    return SimpleNamespace(det_model=Detector(), pose_model=Pose())
