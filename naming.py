"""A second opinion on names, from a model that compares a picture with words.

The open detector often picks an odd word for things it was not trained on. This model
looks at one thing at a time. Together they name such things right far more often, and
know when they do not, see loop/STATE.md.
"""

from time import monotonic

import cv2 as cv
import numpy as np

from evidence import ALIKE, EVERYDAY, HERE, SURE, overlap, same

FILE = "siglip2-b32-256.onnx"
SIDE = 256
MARGIN = 0.08
BONUS = 2.0  # Log odds that a full vote of the detector adds to its word.
CLEAR = 0.4  # A word this likely is said, otherwise the plain word of its family.
CONFIRM = 0.4  # Agreement that brings back a name the detectors alone did not prove.
UNSURE = 0.2  # Below this nothing is said.
NOTHING = frozenset(
    ("part of a wall", "floor", "blurry background")
    + ("human hand", "human arm", "human face", "human hair")
)
PEOPLE = frozenset(("person", "man", "woman", "boy", "girl", "child", "baby"))
QUICK = 0.03  # Seconds of looking per call, at least one thing.
KEEP_NOTE = 4.0  # Seconds a note outlives the thing it is about.
AGAIN = 1.5  # Seconds until a thing is looked at once more, up to LOOKS times.
LOOKS = 4


def picture(frame, box):
    """The thing with a small margin as model input."""
    h, w = frame.shape[:2]
    x, y, r, b = box
    dx, dy = MARGIN * (r - x), MARGIN * (b - y)
    x, y = int(max(0, x - dx)), int(max(0, y - dy))
    r, b = int(min(w, r + dx + 1)), int(min(h, b + dy + 1))
    crop = frame[y:b, x:r]
    how = cv.INTER_AREA if min(crop.shape[:2]) > SIDE else cv.INTER_LINEAR
    return cv.dnn.blobFromImage(
        cv.resize(crop, (SIDE, SIDE), interpolation=how),
        1 / 127.5,
        mean=(127.5,) * 3,
        swapRB=True,
    )


class Words:
    def __init__(self, path=HERE / "names.npz"):
        with np.load(path) as data:
            self.words = [str(w) for w in data["words"]]
            vectors = data["vectors"].astype(np.float32)
        self.vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        self.index = {w: i for i, w in enumerate(self.words)}
        self.heads, self.like = {}, {}
        lines = (HERE / "alike.txt").read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines):
            self.heads[number] = line.replace(":", ",").split(",")[0].strip()

    def odds(self, vector):
        return 100 * (self.vectors @ (vector / np.linalg.norm(vector)))

    def chances(self, odds, votes):
        """Probability of every word from the picture and the detector's votes."""
        odds = odds.copy()
        for word, score in votes.items():
            if word in self.index:
                odds[self.index[word]] += BONUS * min(1.5, score)
        p = np.exp(odds - odds.max())
        return p / p.sum()

    def agree(self, odds, votes, word):
        """How likely it is a kind of the thing this word names."""
        if word not in self.like:
            self.like[word] = [i for i, w in enumerate(self.words) if same(word, w)]
        return float(self.chances(odds, votes)[self.like[word]].sum())

    def __call__(self, odds, votes):
        """The most exact name that is likely enough, and how likely it is."""
        p = self.chances(odds, votes)
        top = int(p.argmax())
        if self.words[top] in NOTHING:
            return None, 0.0
        if p[top] >= CLEAR:
            return self.words[top], float(p[top])
        shared = {}
        for i in np.flatnonzero(p > 1e-3):
            for family in ALIKE.get(self.words[i], ()):
                shared[family] = shared.get(family, 0) + float(p[i])
        family = max(shared, key=shared.get, default=None)
        if family is not None and shared[family] >= max(UNSURE, p[top]):
            return self.heads[family], shared[family]
        return (self.words[top] if p[top] >= UNSURE else None), float(p[top])


def thumb(frame, box):
    x, y, r, b = box
    return cv.resize(frame[y:b, x:r], (16, 16), interpolation=cv.INTER_AREA)


class Names:
    """Looks at a few things per second and remembers what they are."""

    def __init__(self, model):
        self.model = model
        self.words = Words()
        self.notes = []
        self.next = 0
        self.took = 1.0

    def note(self, frame, box):
        """What is known about the thing in this box, and whether it stayed there."""
        near = [(overlap(n["box"], box), n["seen"], n) for n in self.notes]
        for share, _, note in sorted(near, key=lambda v: v[:2], reverse=True):
            if share < 0.6:
                break
            if max(abs(a - b) for a, b in zip(note["box"], box)) > 6:
                return note, False
            # A thing that stays in place must also look the same.
            change = np.mean(cv.absdiff(thumb(frame, note["box"]), note["thumb"]))
            if change < 9:
                return note, True
        return None, False

    def __call__(self, frame, rows, focus=None, votes=None):
        """Rows with better names. votes: words and scores by box, when known."""
        now = monotonic()
        self.notes = [n for n in self.notes if now - n["used"] < KEEP_NOTE]
        wanted, result = [], []
        for box, word, score in rows:
            doubt = score < SURE
            if (
                (word in EVERYDAY and not doubt)
                or word in PEOPLE
                or word not in self.words.index
                or min(box[2] - box[0], box[3] - box[1]) < 8
            ):
                result.append((box, word, score))
                continue
            said = (votes or {}).get(box) or {word: score}
            note, still = self.note(frame, box)
            if note is None:
                wanted.append((LOOKS * doubt, box, said, score, None))
                # Do not show an odd word when the better one is about to come.
                hide = self.took < QUICK and not doubt
                result.append((box, "object" if hide else word, score))
                continue
            note["used"] = now
            if now - note["seen"] > AGAIN and not (still and note["looks"] >= LOOKS):
                wanted.append((note["looks"], box, said, score, note))
            all_said = {w: max(said.get(w, 0), v) for w, v in note["votes"].items()}
            all_said = {**said, **all_said}
            if doubt:
                sure = self.words.agree(note["odds"], all_said, word)
                result.append((box, word, sure if sure >= CONFIRM else score))
            else:
                name, sure = self.words(note["odds"], all_said)
                result.append(
                    (box, "object", score)
                    if name is None
                    else (box, name, max(SURE, sure))
                )
        # What the finger points at comes first, then what was never looked at.
        wanted.sort(
            key=lambda v: (-overlap(focus, v[1]) if focus else 0, v[0], -v[3]),
        )
        start = monotonic()
        if start >= self.next:
            for _, box, said, _, note in wanted:
                self.look(frame, box, said, note)
                if monotonic() - start > QUICK:
                    break
            # A slow machine must not spend more than a tenth of its time here.
            end = monotonic()
            self.next = end + 9 * (end - start)
        return result

    def look(self, frame, box, said, note):
        now = monotonic()
        vector = np.asarray(self.model(picture(frame, box))[-1], np.float32).ravel()
        vector = vector / np.linalg.norm(vector)
        if note is None:
            note = {"vector": 0, "votes": {}, "looks": 0}
            self.notes.append(note)
        # Older looks fade, so a new thing in the same hand gets its own name.
        note["vector"] = 0.6 * note["vector"] + vector
        note["odds"] = self.words.odds(note["vector"])
        old = {w: 0.7 * v for w, v in note["votes"].items() if v > 0.1}
        note["votes"] = {**said, **{w: max(v, said.get(w, 0)) for w, v in old.items()}}
        note["looks"] += 1
        note.update(box=box, thumb=thumb(frame, box), seen=now, used=now)
        self.took = monotonic() - now


def load(accelerated):
    """The second opinion, or None when its files are missing."""
    from extras import ROOT, Runner

    if not (ROOT / FILE).is_file():
        return None
    try:
        return Names(Runner("naming", FILE, accelerated))
    except Exception as exc:  # noqa: BLE001 - optional model
        print("No second opinion on names:", exc, flush=True)
        return None
