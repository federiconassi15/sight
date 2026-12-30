"""Reads the words printed on a thing.

Two small PaddleOCR networks (Apache 2.0): one finds lines of text, one spells them.
"""

import re
import unicodedata
from collections import namedtuple
from pathlib import Path

import cv2 as cv
import numpy as np

from extras import READ, ROOT, SPOT, session

LETTERS = Path(__file__).parent / "letters.txt"  # In the order of the speller.
MEAN = np.float32([0.485, 0.456, 0.406]) * 255
SPREAD = np.float32([0.229, 0.224, 0.225]) * 255
SIDE = 480  # Longest side when looking for text.
TALL = 48  # The speller wants lines of this height.
SMALL = 6  # Letters below this height in pixels cannot be read.
MOST = 8  # Lines spelled in one picture, the largest first.
BATCH = 6
HEAT, SOLID, GROW = 0.25, 0.45, 1.5
SURE = 0.9  # Letters this certain on average are shown.
LARGE = 0.5  # Lines this tall next to the tallest one are part of the headline.
HEADLINE = 4  # Lines of a headline.
LONGEST = 52  # Letters of a headline.

AMOUNT = re.compile(
    r"[\d.,x ]+(g|gr|grs|kg|mg|ml|cl|l|oz|cm|mm|%|pcs)?\.?", re.IGNORECASE
)

Line = namedtuple("Line", "text sure size x y")


def outlines(heat):
    """Turned boxes (x, y, width, height, degrees) around bright parts of a text map."""
    mask = (heat > HEAT).astype(np.uint8)
    found, _ = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    out = []
    for shape in sorted(found, key=cv.contourArea, reverse=True)[:40]:
        (cx, cy), (w, h), turn = cv.minAreaRect(shape)
        if min(w, h) < 3:
            continue
        x, y, bw, bh = cv.boundingRect(shape)
        part = np.zeros((bh, bw), np.uint8)
        cv.drawContours(part, [shape - (x, y)], -1, 1, -1)
        if cv.mean(heat[y : y + bh, x : x + bw], part)[0] < SOLID:
            continue
        more = w * h * GROW / (w + h)
        w, h = w + more, h + more
        if w < h:
            w, h, turn = h, w, turn + 90
        out.append((cx, cy, w, h, (turn + 90) % 180 - 90))
    return out


def corners(x, y, w, h, turn):
    a = np.deg2rad(turn)
    u = np.array([np.cos(a), np.sin(a)]) * w / 2
    v = np.array([-np.sin(a), np.cos(a)]) * h / 2
    return np.float32([(x, y) - u - v, (x, y) + u - v, (x, y) + u + v, (x, y) - u + v])


def cut(im, quad):
    """The line inside the corners, straightened to the height of the speller."""
    w = np.linalg.norm(quad[1] - quad[0])
    h = max(np.linalg.norm(quad[3] - quad[0]), 1)
    wide = int(np.clip(round(w * TALL / h), 16, 960))
    to = np.float32([[0, 0], [wide, 0], [wide, TALL], [0, TALL]])
    how = cv.INTER_LINEAR if h < 2 * TALL else cv.INTER_AREA
    m = cv.getPerspectiveTransform(quad, to)
    return cv.warpPerspective(
        im, m, (wide, TALL), flags=how, borderMode=cv.BORDER_REPLICATE
    )


class Reader:
    """Lines of text in a picture. Loaded on first use."""

    def __init__(self):
        self.available = all((ROOT / name).is_file() for name in (SPOT, READ))
        self.find = None

    def load(self):
        self.find, self.read = session(SPOT), session(READ)
        self.letters = ["", *LETTERS.read_text(encoding="utf-8"), " "]

    def boxes(self, im):
        h, w = im.shape[:2]
        k = SIDE / max(h, w)
        tall, wide = (max(32, round(v * k / 32) * 32) for v in (h, w))
        how = cv.INTER_AREA if k < 1 else cv.INTER_LINEAR
        x = cv.resize(im, (wide, tall), interpolation=how).astype(np.float32)
        x = ((x - MEAN) / SPREAD).transpose(2, 0, 1)[None]
        heat = self.find.run(None, {self.find.get_inputs()[0].name: x})[0][0, 0]
        out = []
        for box in outlines(heat):
            # Both sides are scaled a little differently, so go through the corners.
            quad = corners(*box) * (w / wide, h / tall)
            u, v = quad[1] - quad[0], quad[3] - quad[0]
            size = float(np.hypot(*v))
            if size >= SMALL:
                out.append((quad.astype(np.float32), float(np.hypot(*u)), size))
        out.sort(key=lambda b: -b[2] * min(b[1], 8 * b[2]) ** 0.5)
        return out[:MOST]

    def spell(self, cuts):
        """Text and mean certainty of every cut."""
        out = [("", 0.0)] * len(cuts)
        order = sorted(range(len(cuts)), key=lambda i: cuts[i].shape[1])
        for start in range(0, len(order), BATCH):
            ids = order[start : start + BATCH]
            wide = (max(cuts[ids[-1]].shape[1], 64) + 31) // 32 * 32
            x = np.zeros((len(ids), 3, TALL, wide), np.float32)
            for j, i in enumerate(ids):
                part = cuts[i].astype(np.float32) / 127.5 - 1
                x[j, :, :, : part.shape[1]] = part.transpose(2, 0, 1)
            y = self.read.run(None, {self.read.get_inputs()[0].name: x})[0]
            best, sure = y.argmax(2), y.max(2)
            for j, i in enumerate(ids):
                use = (best[j] > 0) & np.r_[True, best[j][1:] != best[j][:-1]]
                if use.any():
                    text = "".join(self.letters[k] for k in best[j][use]).strip()
                    out[i] = text, float(sure[j][use].mean())
        return out

    def __call__(self, im):
        """Every readable line, the right way up."""
        if self.find is None:
            self.load()
        boxes = self.boxes(im)
        cuts = [cut(im, quad) for quad, *_ in boxes]
        read = self.spell(cuts)
        # What reads badly may stand on its head.
        doubt = [i for i, (_, sure) in enumerate(read) if sure < 0.85][:4]
        for i, other in zip(doubt, self.spell([cuts[i][::-1, ::-1] for i in doubt])):
            if other[1] > read[i][1] + 0.1:
                read[i] = other
        return [
            Line(text, sure, size, *map(float, quad.mean(0)))
            for (quad, _, size), (text, sure) in zip(boxes, read)
            if text
        ]


def plain(text):
    """Small letters and digits only, to compare what was read twice."""
    text = unicodedata.normalize("NFKD", text.lower())
    return re.sub(
        r"[\W_]+", "", "".join(c for c in text if not unicodedata.combining(c))
    )


def useful(line):
    """Read well, no mere amount, and in an alphabet that the picture can show."""
    return (
        line.sure >= SURE
        and len(plain(line.text)) >= 3
        and not AMOUNT.fullmatch(line.text.strip())
        and all(ord(c) < 0x530 or 0x1E00 <= ord(c) < 0x2100 for c in line.text)
    )


def alike(a, b):
    """Same words but for a few wrong letters."""
    if a == b or min(len(a), len(b)) > 4 and (a in b or b in a):
        return True
    if abs(len(a) - len(b)) > 0.25 * max(len(a), len(b)):
        return False
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1] <= 0.25 * max(len(a), len(b))


def headline(looks):
    """The large words that at least two looks agree on, top to bottom."""
    if len(looks) < 2:
        return ""
    good = [[v for v in look if useful(v)] for look in looks]
    for now in range(len(good) - 1, -1, -1):
        others = [
            plain(v.text) for i, look in enumerate(good) if i != now for v in look
        ]
        lines = [v for v in good[now] if any(alike(plain(v.text), o) for o in others)]
        if not lines:
            continue
        top = max(v.size for v in lines)
        lines = [v for v in lines if v.size >= LARGE * top]
        lines = sorted(lines, key=lambda v: -v.size)[:HEADLINE]
        words, length = [], 0
        for v in lines:
            if any(alike(plain(v.text), plain(w.text)) for w in words):
                continue
            if length + len(v.text) <= LONGEST or not words:
                words.append(v)
                length += len(v.text) + 1
        return " ".join(v.text for v in sorted(words, key=lambda v: v.y))
    return ""
