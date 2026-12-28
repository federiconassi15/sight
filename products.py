"""COCO safety net, local visual references and subpixel product crops."""

import os
import tempfile
from collections import deque
from pathlib import Path
from time import monotonic, time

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


class Burst:
    def __init__(self):
        self.frames = deque(maxlen=5)
        self.target = None

    def add(self, item, frame):
        if item is not self.target:
            self.frames.clear()
            self.target = item
        if item is None:
            return
        x, y, r, b = item.box
        crop = frame[max(0, y - 6) : b + 6, max(0, x - 6) : r + 6]
        if crop.size and max(crop.shape[:2]) <= 900:
            self.frames.append(crop.copy())


def reconstruct(frames):
    """Align sharp crops and iteratively back-project low-resolution observations."""
    if len(frames) < 2:
        return frames[-1]
    ref = frames[-1]
    h, w = ref.shape[:2]
    if min(h, w) < 24 or max(h, w) > 620:
        return ref
    ref = max(
        frames,
        key=lambda a: cv.Laplacian(cv.cvtColor(a, cv.COLOR_BGR2GRAY), cv.CV_32F).var(),
    )
    h, w = ref.shape[:2]
    gray = cv.cvtColor(ref, cv.COLOR_BGR2GRAY).astype(np.float32)
    aligned = [(ref.astype(np.float32), np.eye(2, 3, dtype=np.float32))]
    for im in frames:
        if im is ref:
            continue
        im = cv.resize(im, (w, h))
        plane = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype(np.float32)
        (dx, dy), score = cv.phaseCorrelate(gray, plane)
        if (
            not np.isfinite([score, dx, dy]).all()
            or score < 0.42
            or abs(dx) + abs(dy) > min(h, w) * 0.12
        ):
            continue
        warp = np.float32([[1, 0, dx * 2], [0, 1, dy * 2]])
        test = cv.warpAffine(
            plane,
            warp * 0.5 + np.float32([[0.5, 0, 0], [0, 0.5, 0]]),
            (w, h),
            flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
            borderMode=cv.BORDER_REFLECT,
        )
        if np.mean(abs(test - gray)) < 14:
            aligned.append((im.astype(np.float32), warp))
    if len(aligned) < 2:
        return ref
    shape = (2 * w, 2 * h)
    high = cv.resize(aligned[0][0], shape, interpolation=cv.INTER_CUBIC)
    for _ in range(3):
        for img, warp in aligned:
            expected = cv.resize(
                cv.warpAffine(high, warp, shape, borderMode=cv.BORDER_REFLECT),
                (w, h),
                interpolation=cv.INTER_AREA,
            )
            residual = cv.resize(img - expected, shape, interpolation=cv.INTER_CUBIC)
            high += 0.55 * cv.warpAffine(
                np.clip(residual, -24, 24),
                warp,
                shape,
                flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                borderMode=cv.BORDER_REFLECT,
            )
    return np.uint8(np.clip(high, 0, 255))


BRANDS = "Logitech Sony Dell HP Lenovo Apple Samsung ASUS Acer NVIDIA Intel Canon Nikon Microsoft Razer Anker Google JBL Espressif Arduino Corsair SanDisk Kingston Xiaomi Nintendo Panasonic Philips Bose Huawei SteelSeries MSI HyperX Epson LG BenQ Brother TP-Link Gigabyte AMD Beats Sennheiser Wacom D-Link Ugreen Aukey Alienware Elgato Seagate Fujifilm Motorola OnePlus OtterBox Garmin Cisco NETGEAR Belkin GoPro Casio Sharp Olympus Duracell Energizer".split()  # noqa: SIM905
BRANDS = list(dict.fromkeys(BRANDS)) + [
    "Raspberry Pi",
    "Western Digital",
    "Cooler Master",
]
NEGATIVE = [
    "an unbranded object",
    "a human hand",
    "text with no logo",
    "a plain surface",
    "an unfamiliar company logo",
    "a generic electronics device",
]


def normalize(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)


def consensus(scores):
    """Both views must beat competing brands and the no-logo prompts."""
    winners = scores.argmax(1)
    if winners[0] >= len(BRANDS) or len(set(winners)) != 1:
        return ""
    top = np.sort(scores, axis=1)[:, -2:]
    if (
        not np.isfinite(top).all()
        or top[:, 1].min() < 0.245
        or min(top[:, 1] - top[:, 0]) < 0.025
    ):
        return ""
    return BRANDS[winners[0]]


class Brand:
    def __init__(self, accelerated):
        from tokenizers import Tokenizer

        from extras import session

        tokenizer = Tokenizer.from_file(str(ROOT / "clip-tokens.json"))
        tokenizer.enable_padding(length=77, pad_id=0)
        tokenizer.enable_truncation(max_length=77)
        phrases = [f"a photo of the {brand} logo" for brand in BRANDS] + NEGATIVE
        inputs = np.array([v.ids for v in tokenizer.encode_batch(phrases)], np.int64)
        text = session("clip-text.onnx")
        self.labels = normalize(
            np.vstack(
                [
                    text.run(["text_embeds"], {"input_ids": inputs[k : k + 8]})[0]
                    for k in range(0, len(inputs), 8)
                ]
            )
        )
        self.vision = Runner("clip", "clip-image.onnx", accelerated)

    def guess(self, image):
        h, w = image.shape[:2]
        if min(h, w) < 64 or cv.cvtColor(image, cv.COLOR_BGR2GRAY).std() < 12:
            return ""
        scores = []
        for crop in [image, image[h // 8 : h - h // 8, w // 8 : w - w // 8]]:
            blob = cv.dnn.blobFromImage(crop, 1 / 255, (256, 256), swapRB=True)
            v = self.vision(blob)[0].reshape(-1).copy()
            scores.append(self.labels @ normalize(v))
        return consensus(np.array(scores))


def codes(image):
    try:
        import hashlib

        import zxingcpp

        # Keep only hashes of retail product codes, never arbitrary QR payloads.
        return {
            hashlib.sha256(v.text.encode()).hexdigest()
            for v in zxingcpp.read_barcodes(image)
            if v.text.isdigit()
            and len(v.text) in (8, 12, 13, 14)
            and str(v.format).replace("_", "").upper().startswith(("EAN", "UPC", "ITF"))
        }
    except (ImportError, RuntimeError, ValueError):
        return set()


class Catalog:
    """User-confirmed local references. Descriptors only, never raw frames."""

    def __init__(self, accelerated=False, path=None):
        self.path = path or Path.home() / ".local/share/sight/products"
        self.previous = ""
        self.accelerated = accelerated
        self.net = None
        self.brand = None
        self.brand_available = all(
            (ROOT / name).is_file()
            for name in ("clip-image.onnx", "clip-text.onnx", "clip-tokens.json")
        )
        self.orb = cv.ORB_create(450, edgeThreshold=8, fastThreshold=9)

    def suggest(self, crop):
        if not self.brand_available:
            return ""
        try:
            if self.brand is None:
                self.brand = Brand(self.accelerated)
            return self.brand.guess(crop)
        except Exception as exc:  # noqa: BLE001 - optional model runtime errors
            self.brand_available = False
            print("Visual brand suggestions unavailable", exc, flush=True)
            return ""

    def describe(self, crop):
        small = cv.resize(crop, (224, 224))
        points, desc = self.orb.detectAndCompute(
            cv.cvtColor(small, cv.COLOR_BGR2GRAY), None
        )
        vector = np.empty(0)
        if (ROOT / "mobile.onnx").exists():
            if self.net is None:
                self.net = Runner("descriptor", "mobile.onnx", self.accelerated)
            rgb = (small[:, :, ::-1] / 255.0 - [0.485, 0.456, 0.406]) / [
                0.229,
                0.224,
                0.225,
            ]
            v = self.net(np.float32(rgb.transpose(2, 0, 1)[None]))[0].ravel().copy()
            vector = v / max(1e-8, np.linalg.norm(v))
        return {
            "codes": np.array(sorted(codes(crop)), dtype="U64"),
            "vector": vector,
            "xy": np.float32([p.pt for p in points]),
            "orb": desc if desc is not None else np.empty((0, 32), np.uint8),
        }

    def save(self, crop, name, box, logo=False):
        self.path.mkdir(mode=0o700, parents=True, exist_ok=True)
        data = self.describe(crop)
        if logo and len(data["orb"]) < 12:
            return "Logo too plain. Select a sharper crop."
        with tempfile.NamedTemporaryFile(
            dir=self.path, suffix=".tmp", delete=False
        ) as f:
            np.savez(f, name=name, box=box, last=time(), logo=logo, **data)
        os.replace(f.name, Path(f.name).with_suffix(".npz"))
        return "Saved " + name

    def match(self, crop, box=None):
        self.previous = ""
        source = {}
        files = sorted(
            self.path.glob("*.npz"), key=lambda f: f.stat().st_mtime, reverse=True
        )[:96]
        if not files:
            return ""
        q = self.describe(crop)
        ranked = {}
        for file in files:
            try:
                with np.load(file) as data:
                    name = str(data["name"])
                    logo = bool(data["logo"])
                    if (
                        len(q["codes"]) == 1
                        and "codes" in data
                        and len(data["codes"]) == 1
                        and not logo
                    ):
                        if data["codes"][0] == q["codes"][0]:
                            source[name] = file
                            ranked[name] = 1000
                        continue
                    v = data["vector"]
                    sim = (
                        float(v @ q["vector"])
                        if v.size and v.shape == q["vector"].shape
                        else 0
                    )
                    inliers = 0
                    if len(data["orb"]) >= 12 and len(q["orb"]) >= 12:
                        pairs = cv.BFMatcher(cv.NORM_HAMMING).knnMatch(
                            data["orb"], q["orb"], k=2
                        )
                        good = [a for a, b in pairs if a.distance < 0.72 * b.distance]
                        good = list(
                            {
                                m.trainIdx: m
                                for m in sorted(good, key=lambda m: -m.distance)
                            }.values()
                        )
                        if len(good) >= 9:
                            m, mask = cv.findHomography(
                                data["xy"][[a.queryIdx for a in good]],
                                q["xy"][[a.trainIdx for a in good]],
                                cv.RANSAC,
                                4,
                            )
                            if m is not None and mask.mean() > 0.45:
                                corners = np.float32(
                                    [[[0, 0], [224, 0], [224, 224], [0, 224]]]
                                )
                                quad = cv.perspectiveTransform(corners, m)[0]
                                if (
                                    cv.isContourConvex(quad)
                                    and 450 < cv.contourArea(quad) < 224**2 * 5
                                ):
                                    inliers = int(mask.sum())
                    if (
                        inliers >= 10 or (not logo and sim > 0.965 and inliers >= 4)
                    ) and inliers + sim * 4 > ranked.get(name, 0):
                        source[name] = file
                        ranked[name] = inliers + sim * 4
            except (OSError, ValueError, KeyError, cv.error):
                continue
        best = sorted(ranked, key=ranked.get, reverse=True)
        if len(best) > 1 and ranked[best[0]] < 1.2 * ranked[best[1]]:
            return ""
        if best and box is not None:
            file = source[best[0]]
            with np.load(file) as data:
                values = dict(data)
            x, y, r, b = values["box"]
            self.previous = f"previous center {(x + r) // 2},{(y + b) // 2}   {max(0, int(time() - values['last']))}s ago"
            values.update(box=box, last=time())
            with tempfile.NamedTemporaryFile(
                dir=self.path, suffix=".tmp", delete=False
            ) as f:
                np.savez(f, **values)
            os.replace(f.name, file)
        return best[0] if best else ""
