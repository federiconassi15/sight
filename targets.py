"""YOLO26 segmentation masks for pointing targets."""

from time import monotonic

import cv2 as cv
import numpy as np

import acceleration as gpu
from extras import ROOT, Runner
from tracking import overlap

COCO = "person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl banana apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch potted_plant bed dining_table toilet tv laptop mouse remote keyboard cell_phone microwave oven toaster sink refrigerator book clock vase scissors teddy_bear hair_drier toothbrush".replace(
    "_", "-"
).split()


class Everyday:
    def __init__(self, accelerated):
        self.model = Runner("coco", "yolo26n-seg.onnx", accelerated)

    def __call__(self, frame):
        blob, gain, dx, dy = gpu.letterbox(frame, 384)
        rows, protos = self.model(blob)
        _h, _w = frame.shape[:2]
        if rows.shape[1] == 116:
            raw = rows[0].T
            scores = raw[:, 4:84].max(1)
            raw = raw[scores > 0.43]
            if not len(raw):
                return []
            scores = raw[:, 4:84].max(1)
            ids = raw[:, 4:84].argmax(1)
            rect = raw[:, :4].copy()
            rect[:, :2] -= 0.5 * rect[:, 2:]
            keep = np.asarray(
                cv.dnn.NMSBoxes(rect.tolist(), scores.tolist(), 0.43, 0.5), int
            ).ravel()
            rect[:, 2:] += rect[:, :2]
            rows = np.column_stack([rect, scores, ids, raw[:, 84:]])[keep]
        elif rows.shape[-1] == 38:
            rows = rows[0]
        else:
            raise ValueError("Unexpected segmentation output")
        found = []
        for row in rows[:16]:
            if row[4] < 0.43 or int(row[5]) == 0:
                continue
            box = gpu.unpack(row[None, None], COCO, frame.shape, gain, dx, dy, 0.43)
            if not box:
                continue
            (l, t, r, b), word, conf = box[0]
            if min(r - l, b - t) < 12:
                continue
            x, y, a, z = np.rint(
                (np.array([l, t, r, b]) * gain + [dx, dy, dx, dy]) / 4
            ).astype(int)
            crop = protos[0, :, y:z, x:a]
            if not crop.size:
                continue
            mask = np.einsum("i,ihw->hw", row[6:], crop) > 0
            if mask.mean() < 0.05:
                continue
            found.append(((l, t, r, b), word.replace("-", " "), conf, mask))
        return found


def combine(base, second):
    output = list(base)
    for box, label, score, _ in second:
        old = max(output, key=lambda v: overlap(v[0], box), default=None)
        if old is not None and overlap(old[0], box) > 0.42:
            generic = old[1].lower() in {
                "gadget",
                "device",
                "thing",
                "object",
                "equipment",
                "boxing glove",
                "firecracker",
            }
            if not generic and old[2] > score - 0.08:
                continue
            output.remove(old)
        if score >= 0.54 or old is not None and overlap(old[0], box) > 0.42:
            output.append((box, label, score))
    return output


class Dual:
    def __init__(self, primary, args, accelerated):
        self.primary, self.args, self.accelerated = primary, args, accelerated
        self.second = None
        self.last_frame = None
        self.next = 0
        self.enabled = (ROOT / "yolo26n-seg.onnx").is_file()

    def __call__(self, frame):
        base = self.primary(frame)
        if not self.enabled or getattr(self.args, "hot", False):
            return base
        if monotonic() < self.next:
            last, items = getattr(self.args, "instances", (0, []))
            if items and monotonic() - last < 0.35 and self.last_frame is not None:
                # Carry secondary labels only across nearly unchanged images.
                tiny = cv.resize(frame, (96, 64))
                if np.mean(cv.absdiff(tiny, self.last_frame)) < 2.5:
                    return combine(base, items)
            return base
        try:
            if self.second is None:
                self.second = Everyday(self.accelerated)
            found = self.second(frame)
            self.last_frame = cv.resize(frame, (96, 64))
            self.args.instances = (monotonic(), found)
            self.next = monotonic() + (0.18 if self.accelerated else 0.65)
            return combine(base, found)
        except Exception as exc:  # noqa: BLE001 - optional secondary model
            self.enabled = False
            print("Second detector disabled:", exc, flush=True)
            return base
