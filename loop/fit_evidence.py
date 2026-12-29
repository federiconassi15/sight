"""Fits evidence.json: how far each detector and kind of look can be trusted.

python loop/fit_evidence.py COCO_FOLDER [pictures]

Needs annotations/instances_val2017.json and the pictures in val2017 there. Uses indoor
pictures only. Judge the result on pictures that were not used here.
"""

import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evidence

INDOOR = """chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote
keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors
teddy bear,hair drier,toothbrush,bottle,wine glass,cup,fork,knife,spoon,bowl,backpack
handbag,umbrella,tie,suitcase""".replace("\n", ",").split(",")


def logistic(x, y, damp=1e-2):
    mean, spread = x.mean(0), x.std(0) + 1e-9
    mean[0], spread[0] = 0, 1
    q, w = (x - mean) / spread, np.zeros(x.shape[1])
    ridge = damp * len(y) * np.r_[0, np.ones(len(w) - 1)]
    for _ in range(100):
        p = 1 / (1 + np.exp(-q @ w))
        slope = q.T @ (p - y) + ridge * w
        w -= np.linalg.solve((q.T * (p * (1 - p))) @ q + np.diag(ridge), slope)
    w /= spread
    w[0] -= w[1:] @ mean[1:]
    return w


def right(thing, truth, crowds):
    """Whether the name is right here. None when the labels cannot tell."""
    x, y, r, b = thing.box
    boxes = [box for box, name in truth if evidence.same(thing.word, name)]
    if any(evidence.overlap(thing.box, box) > 0.45 for box in boxes):
        return True
    for box, name in crowds:
        if evidence.same(thing.word, name):
            wide = min(r, box[2]) - max(x, box[0])
            high = min(b, box[3]) - max(y, box[1])
            if max(0, wide) * max(0, high) > 0.5 * (r - x) * (b - y):
                return None
    # One box around several books is no mistake.
    centers = [((v[0] + v[2]) / 2, (v[1] + v[3]) / 2) for v in boxes]
    return None if sum(x < p < r and y < q < b for p, q in centers) > 1 else False


def fit(pictures, limit=0.28):
    """pictures: rows as evidence.group takes them, true (box, class) pairs, crowds."""
    result = {"limit": limit}
    for more in range(3):
        for extra in combinations((evidence.PART, evidence.WHOLE), more):
            seen = (evidence.FAST, *extra)
            x, y = [], []
            for rows, truth, crowds in pictures:
                for thing in evidence.group([r for r in rows if r[3] in seen]):
                    if evidence.EVERYDAY.get(thing.word) not in INDOOR:
                        continue
                    answer = right(thing, truth, crowds)
                    if answer is not None:
                        x.append(evidence.features(thing, seen))
                        y.append(answer)
            w = logistic(np.array(x, float), np.array(y, float))
            result["".join(map(str, seen))] = [round(float(v), 4) for v in w]
    return result


def collect(folder, count):
    from types import SimpleNamespace

    import cv2 as cv

    import vision
    from targets import Careful
    from tracking import corner, cut

    data = json.loads((folder / "annotations/instances_val2017.json").read_text())
    names = {c["id"]: c["name"] for c in data["categories"]}
    truth, crowds = defaultdict(list), defaultdict(list)
    for a in data["annotations"]:
        x, y, w, h = a["bbox"]
        if names[a["category_id"]] in INDOOR:
            row = np.array([x, y, x + w, y + h]), names[a["category_id"]]
            (crowds if a["iscrowd"] else truth)[a["image_id"]].append(row)
    args = SimpleNamespace(
        cpu=True, weights=None, size=512, conf=0.36, detail=False, fps=30
    )
    fast, careful = vision.load("objects", args).predict, Careful(False)
    chosen = sorted(k for k, v in truth.items() if len(v) >= 4)
    for key in np.random.default_rng(1).permutation(chosen)[:count]:
        frame = cv.imread(str(folder / f"val2017/{key:012d}.jpg"))
        scale = 720 / frame.shape[0]
        frame = cv.resize(frame, None, fx=scale, fy=scale)
        rows = [(*r[:3], evidence.FAST, r[3]) for r in fast.look(frame)]
        parts = [(0, 0, frame.shape[1], frame.shape[0])]
        parts += [corner(k, frame.shape) for k in range(4)]
        for k, (a, t, c, d) in enumerate(parts):
            for (i, j, m, n), word, score, day in careful(frame[t:d, a:c]):
                box = (i + a, j + t, m + a, n + t)
                if not k or not cut(box, (a, t, c, d), frame.shape):
                    kind = evidence.PART if k else evidence.WHOLE
                    rows.append((box, word, score, kind, day))
        yield (
            rows,
            *([(tuple(b * scale), n) for b, n in v[key]] for v in (truth, crowds)),
        )


if __name__ == "__main__":
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    weights = fit(list(collect(Path(sys.argv[1]), count)))
    (evidence.HERE / "evidence.json").write_text(json.dumps(weights, indent=1) + "\n")
    print(weights)
