"""What somebody holds up, its name with a second opinion, and what is printed on it."""

from collections import deque
from dataclasses import dataclass, field
from time import monotonic

import numpy as np

import pointing as pt
from extras import LOOK, ROOT, session
from reader import Reader, headline
from tracking import overlap
from vocabulary import PLAIN
from words import Words, families, picture

NEAR = 0.15  # Hand lengths between a joint and a box that still count as touching.
JOINTS = 6  # Joints of 21 that must touch.
TIPS = 2  # And tips of five.
LEAST, MOST = 0.004, 0.4  # Share of the picture.
LARGE = 9  # Hand lengths.
ALONG = 0.35  # The palm lies this far behind the wrist, in forearms.
ARM_NEAR, ARM_LARGE, ARM_LEAST = 0.1, 4.0, 0.04
FRONT = 0.08  # Share of the picture of something held right into the camera.
USUAL = 8.0  # Seconds after which a thing in one place belongs to the room.
FORGET = 60.0
STILL = 4.0  # Seconds without any tremble until it counts as put down.
MOVED = 3  # So many large new things at once mean that the camera moved.
SETTLE, LINGER = 0.25, 0.6  # Seconds until something is held, and until it is not.
SOONEST, LONGEST, BUSY = 0.4, 6.0, 3.0
LOOKS = 4  # After these a thing is known and looked at less often.
REST = 3.0
SURE = 0.7  # Names below this get a question mark.
OTHER = 0.68  # Pictures of one thing are more alike than this.
KEEP = 1.5  # Seconds a thing is remembered when its track breaks.
NOT = frozenset(
    # Furniture and clothes that hands rest on.
    [
        "chair",
        "couch",
        "bed",
        "bench",
        "sofa",
        "seat",
        "armchair",
        "loveseat",
        "futon",
        "mattress",
        "headboard",
        "bedding",
        "bedcover",
        "desk",
        "table",
        "counter",
        "door",
        "drawer",
        "window",
        "wall",
        "floor",
        "curtain",
        "cabinet",
        "dresser",
        "shelf",
        "railing",
        "balustrade",
        "stair",
        "fence",
        "tree",
        "car",
        "bus",
        "truck",
        "van",
        "bicycle",
        "motorcycle",
        "horse",
        "elephant",
        "suit",
        "shirt",
        "shorts",
        "skirt",
        "sleeve",
        "sneaker",
        "sock",
        "stocking",
        "sweater",
        "sweatshirt",
        "swimwear",
        "t-shirt",
        "tights",
        "tie",
        "trousers",
        "tuxedo",
        "underclothes",
        "underwear",
        "uniform",
        "veil",
        "vest",
        "visor",
        "watch",
        "wig",
        "wristband",
        "hanfu",
        "jersey",
        "neck",
        "bandeau",
        "top",
        "mirror",
        "sink",
        "toilet",
        "bathtub",
        "refrigerator",
        "fridge",
        "oven",
        "stove",
        "washer",
        "fireplace",
        "radiator",
        "playpen",
        "carpet",
        "rug",
        "mat",
        "blanket",
        "underdrawers",
        "tablecloth",
    ]
)
# Never taken for something held into the camera without a hand to prove it.
ALIVE = [
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
]
LARGE_THINGS = ["tv", "television", "monitor", "screen", "safe", "luggage", "pillow"]


@dataclass
class Note:
    """What the looks at one thing said."""

    box: tuple
    seen: float
    vector: object = None
    lines: deque = field(default_factory=lambda: deque(maxlen=4))
    looks: int = 0
    name: str | None = None
    sure: float = 0.0
    printed: str = ""

    @property
    def title(self):
        if self.name is None:
            return None
        return PLAIN.get(self.name, self.name) + ("" if self.sure >= SURE else "?")


def holdable(o, size):
    word = o.label.lower()
    share = pt.area(o.box) / max(1, size[0] * size[1])
    return (
        LEAST <= share <= MOST
        and word not in pt.IGNORE
        and word.split()[-1] not in NOT
        and word.split()[-1] not in pt.WORN.split()
    )


def grip(p, box):
    """From 0 to 1 how well a hand holds what is in the box."""
    span = max(8.0, float(np.linalg.norm(p[9] - p[0])))
    x, y, r, b = box
    away = np.maximum(0, np.maximum([x, y] - p, p - [r, b]))
    touch = np.linalg.norm(away, axis=1) < NEAR * span
    length = max(r - x, b - y) / span
    if touch.sum() < JOINTS or touch[4::4].sum() < TIPS or not 0.5 <= length <= LARGE:
        return 0.0
    return touch.mean() / max(1, length / 4)


def reach(arm, box, size):
    """The same for an arm whose hand is hidden, often by the thing itself."""
    wrist, elbow = arm[:2]
    length = float(np.linalg.norm(wrist - elbow))
    if length < ARM_LEAST * size[0]:
        return 0.0
    palm = wrist + ALONG * (wrist - elbow)
    x, y, r, b = box
    away = np.linalg.norm(np.maximum(0, np.maximum([x, y] - palm, palm - [r, b])))
    if away > ARM_NEAR * length or not 0.25 <= max(r - x, b - y) / length <= ARM_LARGE:
        return 0.0
    return 0.5 / (1 + np.linalg.norm([(x + r) / 2, (y + b) / 2] - palm) / length)


def pick(objects, hands, size, known=None, arms=()):
    """The thing that a hand holds most clearly, or an arm without a visible hand."""
    lone = [
        a
        for a in arms
        if all(
            np.linalg.norm(p.mean(0) - a[0]) > np.linalg.norm(a[0] - a[1])
            for p in hands
        )
    ]
    best = 0.0, None
    for o in objects:
        if not holdable(o, size):
            continue
        hold = [grip(p, o.box) for p in hands] + [reach(a, o.box, size) for a in lone]
        value = max(hold, default=0) * o.score**0.5 * (1.3 if o is known else 1)
        if value > best[0]:
            best = value, o
    return best[1]


class Room:
    """Remembers large things that stay in place, to notice one held into the camera."""

    def __init__(self):
        self.places = []
        self.began = None
        self.rest = None  # Box and time since the held thing last moved.
        alike, _ = families()
        self.never = set(LARGE_THINGS)
        self.never |= {w for w in alike if any(alike[w] & alike[v] for v in ALIVE)}

    def shown(self, o, size):
        """Whether it could be something held up, by its place and kind."""
        x, _, r, _ = o.box
        return (
            holdable(o, size)
            and o.label not in self.never
            and 0.15 < (x + r) / 2 / size[0] < 0.85
        )

    def new(self, objects, size, now, known=None):
        """The largest thing in front that was not in this room before."""
        if self.began is None:
            self.began = now
        self.places = [p for p in self.places if now - p[2] < FORGET]
        fresh = []
        for o in objects:
            share = pt.area(o.box) / max(1, size[0] * size[1])
            if share < FRONT or o is known:
                continue
            place = max(self.places, key=lambda p: overlap(p[0], o.box), default=None)
            if place is None or overlap(place[0], o.box) < 0.5:
                place = [o.box, now, now]
                self.places.append(place)
            place[2] = now
            known_place = now - place[1] >= USUAL
            if not known_place and self.shown(o, size) and len(o.votes) >= 3:
                fresh.append((share * o.score, -o.id, o))
        if now - self.began < USUAL or len(fresh) >= MOVED:
            for place in self.places:
                place[1] = float("-inf")
            return None
        if known is not None and known in objects:
            if self.rest is None or overlap(self.rest[0], known.box) < 0.9:
                self.rest = known.box, now
            if now - self.rest[1] < STILL:
                return known
            # Nobody holds a thing this still, it was put down.
            self.places.append([known.box, float("-inf"), now])
            return None
        self.rest = None
        return max(fresh)[2] if fresh else None


class Holding:
    """Follows the held thing and keeps a note about everything looked at closely."""

    def __init__(self):
        self.item = None
        self.front = None  # The held thing when neither hand nor arm shows it.
        self.room = Room()
        self.since = self.last = 0.0
        self.notes = {}
        self.model = None
        self.words = None
        self.reader = Reader()
        self.available = (ROOT / LOOK).is_file()
        self.took = 0.5

    def follow(self, objects, hands, size, now, arms=()):
        """The thing held for a moment already, or None."""
        found = pick(objects, hands, size, self.item, arms)
        self.front = self.room.new(objects, size, now, self.front)
        if found is None:
            found = self.front
        sudden = found is not None and found is self.front
        if found is not None:
            if found is not self.item:
                self.item, self.since = found, now + sudden * SETTLE
            self.last = now
        elif now - self.last > LINGER or self.item not in objects:
            self.item = None
        return self.item if self.item and now - self.since >= SETTLE else None

    def note(self, item, now):
        """The note about this thing, also after its track broke for a moment."""
        note = self.notes.get(item.id)
        if note is None:
            near = [
                (overlap(n.box, item.box), key)
                for key, n in self.notes.items()
                if now - n.seen < KEEP
            ]
            share, key = max(near, default=(0, None))
            note = self.notes.pop(key) if share > 0.3 else Note(item.box, now)
            self.notes[item.id] = note
        note.box, note.seen = item.box, now
        for key in [k for k, n in self.notes.items() if now - n.seen > KEEP]:
            del self.notes[key]
        return note

    def printed(self, item):
        """The words on this thing, or nothing."""
        note = self.notes.get(item.id) if item is not None else None
        return note.printed if note else ""

    def rest(self, note):
        """Seconds between two looks, so that they never take much computing time."""
        wait = min(LONGEST, max(SOONEST, BUSY * self.took))
        return wait if note.looks < LOOKS else max(REST, wait)

    def look(self, frame, item, box):
        """Runs in the background: the picture as a vector, and its lines of text."""
        began = monotonic()
        if self.model is None:
            self.words = Words()
            self.model = session(LOOK, 1)
        feed = {self.model.get_inputs()[0].name: picture(frame, box)}
        vector = np.asarray(self.model.run(None, feed)[-1], np.float32).ravel()
        vector /= np.linalg.norm(vector)
        x, y, r, b = (max(0, int(v)) for v in box)
        part = frame[y:b, x:r]
        lines = self.reader(part) if self.reader.available and part.size else []
        self.took = monotonic() - began
        return item, vector, lines

    def learn(self, result, now):
        """Take over what a look found."""
        item, vector, lines = result
        note = self.notes.get(item.id)
        if note is None:
            return
        if note.vector is not None:
            known = note.vector / np.linalg.norm(note.vector)
            if float(known @ vector) < OTHER:
                # Something else is in the hand now.
                note.vector, note.looks, note.printed = None, 0, ""
                note.lines.clear()
        note.vector = vector if note.vector is None else 0.6 * note.vector + vector
        note.looks += 1
        note.lines.append(lines)
        note.printed = headline(note.lines) or note.printed
        votes = {}
        for word, score in item.votes:
            votes[word] = votes.get(word, 0) + score / len(item.votes)
        note.name, note.sure = self.words(note.vector, votes)
        if note.name is None:
            note.name = item.label
