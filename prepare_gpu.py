"""Generate hardware-local TensorRT plans from Sight's pinned pretrained models."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from acceleration import (
    CACHE,
    SHAPES,
    Engine,
    build,
    engine_path,
    input_shape,
    usable_path,
)


def prune(model, outputs):
    import onnx

    needed = {o.name for o in outputs}
    nodes = []
    for node in reversed(model.graph.node):
        if needed.intersection(node.output):
            nodes.append(node)
            needed.update(node.input)
    graph = onnx.helper.make_graph(
        nodes[::-1],
        "Sight",
        list(model.graph.input),
        outputs,
        [v for v in model.graph.initializer if v.name in needed],
    )
    result = onnx.helper.make_model(
        graph, opset_imports=list(model.opset_import), ir_version=model.ir_version
    )
    onnx.checker.check_model(result)
    return result


def raw_detector(model):
    # Cut before the exporter-specific dynamic NMS and its redundant full-size sort.
    nodes = {out: node for node in model.graph.node for out in node.output}
    nms = next(n for n in model.graph.node if n.op_type == "NonMaxSuppression")
    box, score = nodes[nms.input[0]], nodes[nodes[nms.input[1]].input[0]]
    if box.op_type != "Gather" or score.op_type != "Gather":
        raise ValueError("Unknown RTMLib export")
    info = {v.name: v for v in model.graph.value_info}
    return prune(model, [info[box.input[0]], info[score.input[0]]])


def boxes_only(model, size):
    from onnx import TensorProto as T
    from onnx import helper as h

    # Pinned YOLOE-26 end-to-end head emits xyxy and sigmoid probabilities.
    nodes = {v: n for n in model.graph.node for v in n.output}
    concat = nodes[
        nodes[next(n for n in model.graph.node if n.op_type == "TopK").input[0]].input[
            0
        ]
    ]
    if concat.op_type != "Slice":
        raise ValueError("Expected YOLOE class slice")
    head = nodes[nodes[concat.input[0]].input[0]]
    if head.op_type != "Concat" or nodes[head.input[1]].op_type != "Sigmoid":
        raise ValueError("Unknown YOLOE head")
    boxes, scores = head.input[:2]
    count = sum((size // i) ** 2 for i in [8, 16, 32])
    model.graph.initializer.append(h.make_tensor("one", T.INT64, [1], [1]))
    model.graph.node.extend(
        [
            h.make_node("TopK", [scores, "one"], ["confidence", "idx64"], axis=1),
            h.make_node("Cast", ["idx64"], ["classes"], to=T.INT32),
            h.make_node("Identity", [boxes], ["xyxy"]),
        ]
    )
    return prune(
        model,
        [
            h.make_tensor_value_info(name, dtype, [1, n, count])
            for name, dtype, n in [
                ("xyxy", T.FLOAT, 4),
                ("confidence", T.FLOAT, 1),
                ("classes", T.INT32, 1),
            ]
        ],
    )


def open_graph(weights, size, path):
    """Save an open detector that only answers with things.txt. Returns all its words."""
    import shutil

    import onnx
    import torch
    from ultralytics import YOLOE

    from vocabulary import mute

    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(dir=Path(path).parent) as tmp:
        f = Path(tmp) / "sight.pt"
        shutil.copyfile(weights, f)
        quiet = YOLOE(str(f))
        names = [quiet.names[i] for i in range(len(quiet.names))]
        if len(names) != 4585:
            raise ValueError("Expected a prompt-free model")
        mute(quiet.model)
        filename = quiet.export(
            format="onnx", imgsz=size, opset=17, simplify=True, device="cpu", nms=False
        )
        graph = boxes_only(onnx.load(filename), size)
    onnx.save(graph, str(path))
    return names


def export(key, path):
    import onnx

    if key.startswith("objects"):
        names = open_graph("yoloe-26s-seg-pf.pt", SHAPES[key][0], path)
        (CACHE / "names.json").write_text(json.dumps(names))
        return
    else:
        import onnxruntime as ort

        ort.disable_telemetry_events()
        from rtmlib import Hand, Wholebody
        from rtmlib.tools.file import download_checkpoint

        kind, part = key.split("-")
        cls = Hand if kind == "hands" else Wholebody
        filename = download_checkpoint(
            cls.MODE["performance" if kind == "body" else "lightweight"][part]
        )
        if kind == "body":
            import hashlib

            expected = {
                "det": "3dea6513388889f0fff4b77bf7a26013600321b9eb9ceb0e9a400a82572f5f23",
                "pose": "bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054",
            }
            if (
                hashlib.sha256(Path(filename).read_bytes()).hexdigest()
                != expected[part]
            ):
                raise ValueError("Unexpected body weights: " + filename)
        result = onnx.load(filename)
        if part == "det":
            result = raw_detector(result)
    onnx.save(result, str(path))


def portable(weights, path):
    names = open_graph(weights, 640, path)
    Path(path).with_suffix(".json").write_text(json.dumps(names))


def verify(key):
    engine = Engine(key)
    out = engine.run(np.zeros(input_shape(key), engine.host[engine.input].dtype))
    if not all(np.isfinite(v).all() for v in out):
        raise RuntimeError("Nonfinite output from " + key)
    print("GPU inference passed:", key, flush=True)


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    for key in SHAPES:
        target = engine_path(key)
        cmd = [sys.executable, __file__]
        if (
            target.exists()
            and (not key.startswith("objects") or (CACHE / "names.json").is_file())
            and subprocess.run(cmd + ["verify", key], check=False).returncode == 0
        ):
            continue
        print(
            "Preparing",
            key,
            "on this GPU. First build may take several minutes.",
            flush=True,
        )
        try:
            with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
                path = str(Path(tmp) / "model.onnx")
                subprocess.run(cmd + ["export", key, path], check=True)
                subprocess.run(cmd + ["build", key, path], check=True)
                subprocess.run(cmd + ["verify", key], check=True)
        except (subprocess.CalledProcessError, OSError):
            target.unlink(missing_ok=True)
            if not usable_path(key).exists():
                raise
            print("Keeping the earlier engine for", key, flush=True)


def pixel_input(model):
    """Fold byte-to-float scaling and BGR conversion into the hand graph."""
    import onnx
    from onnx import TensorProto as T
    from onnx import helper as h

    graph = model.graph
    original = graph.input[0].name
    graph.input[0].CopyFrom(
        h.make_tensor_value_info("sight_bgr", T.UINT8, [1, 224, 224, 3])
    )
    graph.initializer.extend(
        [
            h.make_tensor("sight_channels", T.INT32, [3], [2, 1, 0]),
            h.make_tensor("sight_divisor", T.FLOAT, [1], [255.0]),
        ]
    )
    prefix = [
        h.make_node("Cast", ["sight_bgr"], ["sight_float"], to=T.FLOAT),
        h.make_node("Gather", ["sight_float", "sight_channels"], ["sight_rgb"], axis=3),
        h.make_node("Div", ["sight_rgb", "sight_divisor"], [original]),
    ]
    for node in reversed(prefix):
        graph.node.insert(0, node)
    onnx.checker.check_model(model)
    return model


def optional_hand():
    import hashlib

    from extras import HAND, MODELS, ROOT

    path = ROOT / HAND
    if (
        not path.exists()
        or hashlib.sha256(path.read_bytes()).hexdigest() != MODELS[HAND][1]
    ):
        return
    cmd = [sys.executable, __file__]
    key = "hand3d-pixels"
    try:
        if (
            not engine_path(key).exists()
            or subprocess.run(cmd + ["verify", key], check=False).returncode
        ):
            import onnx

            with tempfile.TemporaryDirectory(dir=CACHE) as folder:
                graph = Path(folder) / "pixels.onnx"
                onnx.save(pixel_input(onnx.load(path)), graph)
                subprocess.run(cmd + ["build", key, str(graph)], check=True)
                subprocess.run(cmd + ["verify", key], check=True)
        return
    except (subprocess.CalledProcessError, ValueError, RuntimeError, OSError) as exc:
        engine_path(key).unlink(missing_ok=True)
        print("Keeping standard hand inputs", exc)
    key = "hand3d"
    if (
        engine_path(key).exists()
        and subprocess.run(cmd + ["verify", key], check=False).returncode == 0
    ):
        return
    print("Preparing optimized 3D hand engine on Jetson", flush=True)
    subprocess.run(cmd + ["build", key, str(path)], check=True)
    subprocess.run(cmd + ["verify", key], check=True)


def optional_plans():
    import hashlib

    from extras import FACE, MODELS, PALM, ROOT, open_names
    from vocabulary import CAREFUL, LIST

    open_names(ROOT / "yoloe-26l-seg-pf.pt")
    for key, file in [
        ("palm", PALM),
        ("coco640", "yolo26s-seg.onnx"),
        ("careful-everyday", "yolo26l.onnx"),
        (f"careful-names-{LIST}", CAREFUL),
        ("naming", "siglip2-b32-256.onnx"),
        ("sface", FACE),
    ]:
        path = ROOT / file
        if not path.is_file():
            continue
        if (
            file in MODELS
            and hashlib.sha256(path.read_bytes()).hexdigest() != MODELS[file][1]
        ):
            continue
        cmd = [sys.executable, __file__]
        if (
            engine_path(key).exists()
            and subprocess.run(cmd + ["verify", key], check=False).returncode == 0
        ):
            continue
        print("Building optional TensorRT engine", key, flush=True)
        try:
            subprocess.run(cmd + ["build", key, str(path)], check=True)
            subprocess.run(cmd + ["verify", key], check=True)
        except subprocess.CalledProcessError:
            engine_path(key).unlink(missing_ok=True)
            print("Keeping portable backend for", key)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        prepare()
        optional_plans()
        try:
            optional_hand()
        except subprocess.CalledProcessError:
            engine_path("hand3d").unlink(missing_ok=True)
            print("3D hand engine unavailable, using ONNX for refinement")
    else:
        {"export": export, "build": build, "verify": verify, "open": portable}[
            sys.argv[1]
        ](*sys.argv[2:])
