"""YOLO26 segmentation masks for pointing targets."""

from time import monotonic

import cv2 as cv
import numpy as np

import acceleration as gpu
from evidence import LEAST, SURE, overlap
from extras import ROOT, Runner
from tracking import KEEP
from vocabulary import CAREFUL, LIST, THINGS

COCO = "person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl banana apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch potted_plant bed dining_table toilet tv laptop mouse remote keyboard cell_phone microwave oven toaster sink refrigerator book clock vase scissors teddy_bear hair_drier toothbrush".replace(
    "_", "-"
).split()


class Everyday:
    def __init__(self, accelerated):
        self.model = Runner("coco640", "yolo26s-seg.onnx", accelerated, threads=2)

    def __call__(self, frame, least=KEEP):
        """Box, word, score and mask. Rows too weak for the tracker have no mask."""
        blob, gain, dx, dy = gpu.letterbox(frame, 640)
        rows, protos = self.model(blob)
        _h, _w = frame.shape[:2]
        if rows.shape[1] == 116:
            raw = rows[0].T
            scores = raw[:, 4:84].max(1)
            raw = raw[scores > least]
            if not len(raw):
                return []
            scores = raw[:, 4:84].max(1)
            ids = raw[:, 4:84].argmax(1)
            rect = raw[:, :4].copy()
            rect[:, :2] -= 0.5 * rect[:, 2:]
            keep = np.asarray(
                cv.dnn.NMSBoxes(rect.tolist(), scores.tolist(), least, 0.55), int
            ).ravel()
            rect[:, 2:] += rect[:, :2]
            rows = np.column_stack([rect, scores, ids, raw[:, 84:]])[keep]
        elif rows.shape[-1] == 38:
            rows = rows[0]
        else:
            raise ValueError("Unexpected segmentation output")
        found = []
        for row in rows[: 40 if least >= KEEP else 100]:
            if row[4] < least or int(row[5]) == 0:
                continue
            box = gpu.unpack(row[None, None], COCO, frame.shape, gain, dx, dy, least)
            if not box:
                continue
            (l, t, r, b), word, conf = box[0]
            if min(r - l, b - t) < 12:
                continue
            if conf < KEEP:
                found.append(((l, t, r, b), word.replace("-", " "), conf, None))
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
    """Trust the everyday detector for its 79 classes, YOLOE for everything else.

    Weak everyday boxes are kept for the tracker, which only uses them to hold on to
    an object it already knows.
    """
    output = [(box, label, score) for box, label, score, _ in second if score >= SURE]
    for part in (base, [row[:3] for row in second if row[2] < SURE]):
        solid = output.copy()
        output += [
            row for row in part if all(overlap(row[0], o[0]) < 0.55 for o in solid)
        ]
    return output


class Careful:
    """The two larger detectors for looks that are too slow for every picture."""

    def __init__(self, accelerated):
        import json

        if accelerated:
            for key in ("careful-everyday", f"careful-names-{LIST}"):
                if not gpu.engine_path(key).is_file():
                    raise FileNotFoundError(key)
        self.words = json.loads((ROOT / CAREFUL).with_suffix(".json").read_text())
        self.everyday = Runner("careful-everyday", "yolo26l.onnx", accelerated)
        self.names = Runner(f"careful-names-{LIST}", CAREFUL, accelerated)

    def __call__(self, frame):
        """Rows of box, word, score, everyday or not."""
        blob, gain, x, y = gpu.letterbox(frame, 640)
        place = frame.shape, gain, x, y
        open_rows = gpu.decode_objects(*self.names(blob), self.words, *place, LEAST)
        rows = [(*row, False) for row in open_rows if row[1] in THINGS]
        found = self.everyday(blob)[0]
        for box, word, score in gpu.unpack(found, COCO, *place, LEAST, most=100):
            if word != "person":
                rows.append((box, word.replace("-", " "), score, True))
        return rows


class Dual:
    def __init__(self, primary, args, accelerated):
        self.primary, self.args, self.accelerated = primary, args, accelerated
        self.second = None
        self.retry = 0
        self.enabled = (ROOT / "yolo26s-seg.onnx").is_file()
        self.careful = None
        if self.enabled and accelerated:
            try:
                self.careful = Careful(accelerated)
            except (OSError, ValueError, RuntimeError, ImportError) as exc:
                print("Close looks use the fast detectors:", exc, flush=True)

    def look(self, frame):
        """Everything both fast detectors see, weak rows included."""
        if self.second is None:
            self.second = Everyday(self.accelerated)
        found = self.second(frame, LEAST)
        self.args.instances = (monotonic(), [r for r in found if r[3] is not None])
        rows = [(*row[:3], True) for row in found]
        if not getattr(self.args, "hot", False):
            rows += [(*row, False) for row in self.primary(frame, LEAST)]
        return rows

    def __call__(self, frame):
        found = None
        if self.enabled and monotonic() >= self.retry:
            try:
                if self.second is None:
                    self.second = Everyday(self.accelerated)
                found = self.second(frame)
                self.args.instances = (monotonic(), found)
            except Exception as exc:  # noqa: BLE001 - optional secondary model
                self.retry = monotonic() + 10
                print("Everyday detector failed, retrying in 10 s:", exc, flush=True)
        if found is not None and getattr(self.args, "hot", False):
            return combine([], found)
        return combine(self.primary(frame), found or [])

    def both(self, crop):
        """Both detectors on a part, without touching the whole picture's masks."""
        return combine(self.primary(crop), self.second(crop) if self.second else [])
