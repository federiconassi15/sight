"""Offline evaluation on labeled webcam images. Bench plans never replace live engines."""

import argparse
import json
import tempfile
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

import acceleration as gpu
import digits
import vision
from console import Console
from extras import HAND, ROOT, World, lite
from tracking import SURE, overlap


def compare(found, truth):
    remaining = list(truth)
    hits = 0
    for box, label, _ in sorted(found, key=lambda row: -row[2]):
        valid = [v for v in remaining if v[0].casefold() == label.casefold()]
        if valid:
            match = max(valid, key=lambda v: overlap(v[1:], box))
            if overlap(match[1:], box) >= 0.5:
                hits += 1
                remaining.remove(match)
    return np.array([hits, len(found), len(truth)])


def variants(kind, path, train):
    import onnx

    if kind == "fp32":
        return ROOT / HAND
    if kind == "fp16":
        from onnxruntime.transformers.float16 import convert_float_to_float16

        model = convert_float_to_float16(onnx.load(ROOT / HAND), keep_io_types=True)
        onnx.save(model, path)
    else:
        from onnxruntime.quantization import (
            CalibrationDataReader,
            QuantFormat,
            QuantType,
            quantize_static,
        )

        class Reader(CalibrationDataReader):
            def __init__(self):
                self.data = iter(train)

            def get_next(self):
                return next(self.data, None)

        if not train:
            raise ValueError("Mark some separate images as calibration in the manifest")
        quantize_static(
            str(ROOT / HAND),
            str(path),
            Reader(),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["Conv"],
            per_channel=True,
            extra_options={"ActivationSymmetric": True},
        )
    return path


def evaluate(run, crops):
    times = []
    hits = valid = 0
    run(crops[0][0])
    for tensor, n in crops:
        start = perf_counter()
        _, conf, _, xyz = run(tensor)
        times.append(1000 * (perf_counter() - start))
        if conf.item() < 0.48 or not np.isfinite(xyz).all():
            continue
        scores, ok = digits.scores(xyz.reshape(21, 3))
        if ok.all():
            valid += 1
            hits += int((scores > 0.5).sum() == n)
    return f"count {hits}/{len(crops)} usable {valid} median {np.median(times):.2f} ms p95 {np.percentile(times, 95):.2f} ms"


def trials(crops, train, accelerated):
    import onnxruntime as ort

    ort.disable_telemetry_events()

    with tempfile.TemporaryDirectory() as folder:
        for kind in ("LiteRT", "fp32", "fp16", "int8"):
            try:
                if kind == "LiteRT":
                    print(kind, evaluate(lite(), crops))
                    continue
                model = variants(kind, Path(folder) / (kind + ".onnx"), train)
                if accelerated:
                    key = "hand3d-bench-" + kind
                    gpu.CACHE.mkdir(parents=True, exist_ok=True)
                    gpu.build(key, model)
                    engine = gpu.Engine(key)
                    try:
                        print("TensorRT", kind, evaluate(engine.run, crops))
                    finally:
                        engine.close()
                else:
                    opts = ort.SessionOptions()
                    opts.intra_op_num_threads = 2
                    net = ort.InferenceSession(
                        str(model), opts, providers=["CPUExecutionProvider"]
                    )
                    print(
                        "ORT CPU",
                        kind,
                        evaluate(
                            lambda x, model=net: model.run(None, {"input_1": x}), crops
                        ),
                    )
            except Exception as exc:  # noqa: BLE001 - unsupported precision is a benchmark result
                print(kind, "unavailable", str(exc)[:240])


def main(args):
    cv.setNumThreads(1)
    models = {}

    def infer(kind, frame):
        if kind not in models:
            models[kind] = vision.load(kind, args)
        model = models[kind]
        if kind == "hands":
            model.tracker = vision.Hands()
            model.predict.gray = None
            if model.palms is not None:
                model.palms.last = []
            model.retry = 0
        elif kind == "body":
            model.gray = None
        else:
            model.key = None
            model.previous = []
            model.predict.retry = 0
        return model(frame)

    ui = Console(args)
    crops, train, miss = [], [], []
    boxes = np.zeros(3, int)
    total = rtm = fused = aims = 0
    per_digit = np.zeros((5, 2), int)
    timings = []
    samples = json.loads(args.manifest.read_text())
    calibration = {v["image"] for v in samples if v.get("calibration")}
    for row in samples:
        image = row["image"]
        frame = cv.imread(str(args.manifest.parent / image))
        if frame is None:
            raise ValueError(image)
        frame = ui.lens.correct(frame)
        if image in calibration and not row.get("calibration"):
            raise ValueError("Calibration image reused in evaluation")
        if "fingers" in row or "aim" in row or row.get("calibration"):
            start = perf_counter()
            hands = infer("hands", frame)
            timings.append(1000 * (perf_counter() - start))
            if len(hands) == 1:
                data = World.crop(frame, hands[0][0])
                if data is not None:
                    if row.get("calibration"):
                        train.append({"input_1": data[0]})
                    elif "fingers" in row:
                        crops.append((data[0], row["fingers"]))
            if row.get("calibration"):
                continue
            if "fingers" in row:
                total += 1
                if "digits" in row:
                    expected = np.array(row["digits"])
                    if (
                        expected.shape != (5,)
                        or not np.isin(expected, [0, 1]).all()
                        or sum(expected) != row["fingers"]
                    ):
                        raise ValueError(
                            "digits must have five thumb-first bits matching fingers"
                        )
                    per_digit[:, 1] += 1
                    if len(hands) == 1 and hands[0][2] is not None:
                        per_digit[:, 0] += np.asarray(hands[0][2]) == expected
                # Run RTM independently so the palm path cannot contaminate the baseline.
                baseline = models["hands"].predict
                baseline.gray = None
                raw = [vision.fingers(p) for p, _ in baseline(frame)]
                rtm += int(
                    bool(raw)
                    and None not in raw
                    and sum(map(sum, raw)) == row["fingers"]
                )
                fused += int(vision.total(hands) == row["fingers"])
            if "aim" in row:
                aims += 1
                for a in ui.profiles:
                    a.reset()
                ui.last_wrist = None
                ui.hand_ids = hands.ids
                ui.arm_poses = infer("body", frame)
                ui.point(frame.copy(), hands, hands.world, perf_counter())
                size = np.array(frame.shape[1::-1])
                if ui.aim.compatible(size) and ui.aim.cursor is not None:
                    miss.append(np.linalg.norm(ui.aim.cursor * size - row["aim"]))
        if "objects" in row:
            boxes += compare(
                [v for v in infer("objects", frame) if v[2] >= SURE], row["objects"]
            )
    print(f"RTMPose counts {rtm}/{total}, fused {fused}/{total}")
    if per_digit[0, 1]:
        print(
            "Correct by digit (thumb first) / labeled", per_digit[:, 0], per_digit[0, 1]
        )
    if len(timings) > 1:
        print(
            "Cold frame excluded, hand pipeline ms median / p95",
            np.percentile(timings[1:], [50, 95]),
        )
    print("Objects matched / predicted / annotated", boxes)
    print(
        f"Calibrated aim {len(miss)}/{aims}",
        f"mean miss {np.mean(miss):.1f} px p95 {np.percentile(miss, 95):.1f} px"
        if miss
        else "",
    )
    if args.precision and crops:
        trials(crops, train, gpu.use_gpu(args))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--camera", default="auto")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--precision", action="store_true")
    parser.set_defaults(weights=None, size=None, conf=0.36, detail=False)
    main(parser.parse_args())
