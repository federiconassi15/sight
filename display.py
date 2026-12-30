"""The window: a clean camera picture with one calm panel beside it.

Results of the networks come and go from frame to frame. Nothing here follows them
directly. Text changes only once a new value has lasted, and marks fade and glide.
"""

import cv2 as cv
import numpy as np

import pointing as pt
from overlay import BODY as BONES
from overlay import CYAN, DIM, GOLD, INK, MINT, WHITE, blend, skeleton, tag
from overlay import HAND as FINGERS
from tracking import overlap

LABELS = ["Hands", "Body", "Targets", "Point", "Face ID", "Motion"]
HELP = [
    "1 Hands     Finger counts and joints",
    "2 Body      Body skeletons",
    "3 Targets   B cycles 3 boxes / focus only / 8 boxes",
    "4 Point     Aim calibrates itself   J fingertip",
    "5 Face ID   E enroll one face, X twice erases all",
    "6 Motion    Track moving regions with short trails",
    "Right click locks a target   Pinch locks   C clears",
    "D detail   F full   S timings   Tab more   Q quit",
]
MORE = [
    "P calibrate by hand   Space sample   V side aim",
    "Shift + click intended spot to correct small misses",
    "0 check pointing error   W save open hand",
    "[ left hand     ] right hand     Backslash auto",
    "U screen dimensions and dominant eye   L lens",
    "Tab previous page   H close",
]
CARD = (46, 38, 33)
UNKNOWN = "Unknown object"
SIDE = 4 / 9  # Panel width as a share of the picture height, 16:9 with a 4:3 camera.


def side_width(height):
    return round(height * SIDE)


def inside(im, spot):
    """Whether a spot lies in the picture."""
    h, w = im.shape[:2]
    return spot is not None and 0 <= spot[0] < w and 0 <= spot[1] < h


def measure(msg, scale):
    return cv.getTextSize(msg, 0, scale, 1)[0][0]


def text(im, x, y, msg, width, color=WHITE, scale=0.48):
    if not msg:
        return
    while scale > 0.27 and measure(msg, scale) > width:
        scale -= 0.025
    while msg and measure(msg, scale) > width:
        msg = msg[:-1]
    cv.putText(im, msg, (int(x), int(y)), 0, scale, color, 1, cv.LINE_AA)


def rounded(im, x, y, r, b, color, radius=10):
    """Filled rectangle with round corners."""
    radius = int(max(1, min(radius, (r - x) // 2, (b - y) // 2)))
    cv.rectangle(im, (x + radius, y), (r - radius, b), color, -1)
    cv.rectangle(im, (x, y + radius), (r, b - radius), color, -1)
    for a in (x + radius, r - radius):
        for c in (y + radius, b - radius):
            cv.circle(im, (a, c), radius, color, -1, cv.LINE_AA)


class Steady:
    """Show a value only after it has lasted, and keep it through short gaps."""

    def __init__(self, delay=0.25, hold=0.7, value=None):
        self.delay, self.hold = delay, hold
        self.value = self.next = value
        self.since = self.seen = -100.0

    def update(self, value, now, empty=None):
        """Empty values wait longer, so a short gap is not shown."""
        empty = value is None if empty is None else empty
        if value == self.value:
            self.seen, self.next = now, value
            return self.value
        if value != self.next:
            self.next, self.since = value, now
        wait = self.hold if empty else self.delay
        # Readings that never rest must not keep a value that is long gone.
        gone = now - self.seen >= self.hold + self.delay
        first = self.value is None and value is not None
        if gone or first or now - self.since >= wait:
            self.value, self.seen = value, now
        return self.value


class Glide:
    """Points that follow calmly: slow for trembling, fast for real moves."""

    def __init__(self, size, slow=2.5, fast=13.0):
        self.size, self.slow, self.fast = size, slow, fast
        self.value, self.last = None, 0.0

    def update(self, target, now):
        target = np.asarray(target, float)
        dt = now - self.last
        self.last = now
        if self.value is None or not 0 <= dt <= 0.6:
            self.value = target
            return self.value
        away = np.abs(target - self.value).max(axis=-1, keepdims=True) / self.size
        rate = self.slow + (self.fast - self.slow) * np.clip((away - 0.01) / 0.09, 0, 1)
        self.value = self.value + (1 - np.exp(-dt * rate)) * (target - self.value)
        return self.value


class Fade:
    """Opacity that rises and falls instead of blinking."""

    def __init__(self, rise=0.12, fall=0.25):
        self.rise, self.fall = rise, fall
        self.value, self.last = 0.0, None

    def update(self, on, now):
        dt = 0.03 if self.last is None else float(np.clip(now - self.last, 0, 0.2))
        self.last = now
        step = dt / self.rise if on else -dt / self.fall
        self.value = float(np.clip(self.value + step, 0, 1))
        return self.value


class View:
    """Everything visible. It keeps its own calm copy of what was last shown."""

    def __init__(self):
        self.hits = []
        self.hands = {
            side: (Steady(0.1, 0.8), Steady(0.1, 0.8)) for side in ("Left", "Right")
        }
        self.sides = {}
        self.answer = Steady(0.25, 0.9, (None, "", False))
        self.away = self.fps = None
        self.key = self.picture = None
        self.line = Fade()
        self.start = self.end = None
        self.box = None
        self.box_fade = Fade()
        self.box_name = ""
        self.bodies, self.limbs = [], []

    # Picture ---------------------------------------------------------------

    def people(self, im, data, flags, now):
        """Skeletons, kept for a moment when one of them is missing."""
        size = im.shape[1]
        body, hands = data.get("body"), data.get("hands")
        self.bodies = follow(self.bodies, body, 9, size, now, 5.0, 16.0)
        self.limbs = follow(self.limbs, hands, 0, size, now, 7.0, 30.0)
        for found, links, color, on in (
            (self.bodies, BONES, CYAN, flags[1]),
            (self.limbs, FINGERS, WHITE, flags[0]),
        ):
            for glide, s, when in found:
                strength = float(np.clip(1.6 - (now - when) / 0.3, 0, 1))
                if not on or strength <= 0:
                    continue
                points = glide.value[:23] if links is BONES else glide.value
                skeleton(im, points, s[: len(points)], links, color, strength)

    def pointer(self, im, aim, focus, now):
        """A line from the fingertip to a reticle, and the outline of the target."""
        h, w = im.shape[:2]
        if aim is not None:
            tip, spot, ray = aim
            if self.start is None or self.line.value == 0:
                self.start, self.end = Glide(w), Glide(w)
            start = self.start.update(tip, now)
            if spot is None:
                # Nothing is reached: a short line that only shows the direction.
                spot = tip + 0.09 * w * np.asarray(ray[:2])
            end = self.end.update(np.clip(spot, 0, [w - 1, h - 1]), now)
        elif self.start is not None:
            start, end = self.start.value, self.end.value
        strength = self.line.update(aim is not None, now)
        reached = aim is not None and inside(im, aim[1])
        found = self.box_fade.update(focus is not None, now)
        if focus is not None:
            if (
                self.box is None
                or found < 0.2
                or overlap(self.box.value, focus.box) < 0.2
            ):
                self.box = Glide(w)
            self.box.update(focus.box, now)
        if self.box is not None and found > 0:
            x, y, r, b = (round(v) for v in self.box.value)
            with blend(im, (x - 4, y - 4, r + 4, b + 4), 0.9 * found) as part:
                corners(part.image, *part.move(x, y), *part.move(r, b), MINT)
        if self.start is None or strength <= 0:
            return
        color = MINT if focus is not None else GOLD if reached else DIM
        a, b = np.minimum(start, end) - 24, np.maximum(start, end) + 24
        with blend(im, (*a, *b), strength) as part:
            u, v = part.move(*start), part.move(*end)
            cv.line(part.image, u, v, INK, 6, cv.LINE_AA)
            cv.line(part.image, u, v, color, 2, cv.LINE_AA)
            cv.circle(part.image, u, 5, color, -1, cv.LINE_AA)
            if reached or focus is not None:
                cv.circle(part.image, v, 13, INK, 5, cv.LINE_AA)
                cv.circle(part.image, v, 13, color, 2, cv.LINE_AA)
                cv.circle(part.image, v, 3, WHITE, -1, cv.LINE_AA)

    # Panel -----------------------------------------------------------------

    def fingers(self, hands, body, now):
        """Count and gesture per side, steady while single readings differ."""
        fresh = {}
        ids = getattr(hands, "ids", [])
        signs = getattr(hands, "signs", [])
        wrists = [
            (p[i], name)
            for p, s in body or []
            for i, name in ((9, "Left"), (10, "Right"))
            if s[i] > 0.32
        ]
        names = []
        for i, (p, *_) in enumerate(hands or []):
            uid = ids[i] if i < len(ids) else None
            span = max(45.0, float(np.linalg.norm(p[9] - p[0])) * 1.5)
            near = min(wrists, key=lambda v: np.linalg.norm(v[0] - p[0]), default=None)
            if near is not None and np.linalg.norm(near[0] - p[0]) < span:
                self.sides[uid] = near[1]
            side = self.sides.get(uid)
            names.append((side is None, p[0][0], i, side))
        # Without a body the hand further left is taken for the right one. The order
        # of the readings changes and must not decide.
        for *_, i, side in sorted(names, key=lambda v: v[:3]):
            bits = hands[i][2]
            if side is None or side in fresh:
                side = next((n for n in ("Right", "Left") if n not in fresh), None)
            if side is None:
                continue
            sign = signs[i] if i < len(signs) else ""
            count = sum(bits) if bits is not None else 1 if sign == "Pointing" else None
            fresh[side] = count, sign or ("Hand" if count is None else f"{count} up")
        if len(self.sides) > 60:
            self.sides.clear()
        shown = {}
        for side, (count, word) in self.hands.items():
            number, sign = fresh.get(side, (None, None))
            # An unreadable hand keeps its number, only a missing hand clears it.
            if sign is not None and number is None:
                number = count.value
            shown[side] = count.update(number, now), word.update(sign, now)
        return shown

    def settle(self, state, now):
        """Replace the raw readings by the steady ones that are shown."""
        # Name and explanation change together, so they never contradict each other.
        away = state["away"]
        hint = state["hint"] if away is None else None
        if state.get("printed"):
            hint = f'"{state["printed"]}"'
        held = bool(state.get("held"))
        title, hint, held = self.answer.update(
            (state["title"], hint, held), now, state["title"] is None
        )
        # The distance moves in steps, so its digits do not flicker.
        if away is not None and (self.away is None or abs(self.away - away) > 0.15):
            self.away = away
        if hint is None:
            hint = f"about {self.away:.1f} m from the camera"
        fps = state["fps"]
        if fps is not None and (self.fps is None or abs(self.fps - fps) > 1.2):
            self.fps = fps
        speed = None if fps is None else round(self.fps)
        lines = tuple(state["lines"][:7])
        return state | {
            "title": title,
            "hint": hint,
            "held": held,
            "fps": speed,
            "lines": lines,
        }

    def panel(self, out, flags, state):
        left = 0
        h, right = out.shape[0], out.shape[1]
        unit = h / 720

        def at(v):
            return round(v * unit)

        a, b = left + at(16), right - at(16)
        width = b - a
        text(out, a, at(38), "Sight", width, WHITE, 0.85 * unit)
        live = state["fps"] is not None
        cv.circle(
            out, (b - at(5), at(31)), at(5), MINT if live else DIM, -1, cv.LINE_AA
        )
        if live:
            speed = f"{state['fps']:.0f} fps"
            text(out, b - at(68), at(36), speed, at(56), DIM, 0.42 * unit)

        rounded(out, a, at(58), b, at(206), CARD, at(12))
        what = "HOLDING" if state.get("held") else "POINTING AT"
        text(out, a + at(16), at(86), what, width, DIM, 0.42 * unit)
        title, hint = state["title"], state["hint"]
        name = title is not None and title != UNKNOWN
        color = MINT if name else WHITE if title else DIM
        title = title or "Nothing"
        text(out, a + at(16), at(134), title, width - at(32), color, 1.05 * unit)
        text(out, a + at(16), at(178), hint, width - at(32), DIM, 0.46 * unit)

        middle = (a + b) // 2
        for side, x, r in (("Left", a, middle - at(5)), ("Right", middle + at(5), b)):
            rounded(out, x, at(218), r, at(352), CARD, at(12))
            count, sign = state["hands"].get(side, (None, None))
            text(out, x + at(14), at(244), side.upper(), at(110), DIM, 0.42 * unit)
            number = "-" if count is None else str(count)
            text(
                out,
                x + at(14),
                at(306),
                number,
                at(110),
                GOLD if count is not None else DIM,
                1.7 * unit,
            )
            text(
                out, x + at(14), at(338), sign or "Not seen", at(112), DIM, 0.46 * unit
            )

        for i, (label, on) in enumerate(zip(LABELS, flags)):
            row, column = divmod(i, 2)
            x = a if column == 0 else middle + at(5)
            y = at(366 + 48 * row)
            r, e = x + (width // 2 - at(5)), y + at(40)
            rounded(out, x, y, r, e, CARD, at(10))
            text(
                out,
                x + at(12),
                y + at(26),
                label,
                at(84),
                WHITE if on else DIM,
                0.48 * unit,
            )
            knob = r - at(12) if on else r - at(26)
            rounded(
                out,
                r - at(36),
                y + at(12),
                r - at(4),
                y + at(28),
                MINT if on else (84, 74, 67),
                at(8),
            )
            cv.circle(out, (knob, y + at(20)), at(6), WHITE, -1, cv.LINE_AA)
            self.hits.append(((x, y, r, e), ord("1") + i))

        for k, line in enumerate(state["lines"]):
            text(
                out,
                a,
                at(528 + 19 * k),
                line,
                width,
                GOLD if state["loud"] else DIM,
                0.42 * unit,
            )

        for x, r, label, key, color in (
            (a, middle - at(5), state["update"], "update", GOLD),
            (middle + at(5), b, "Help", ord("h"), WHITE),
        ):
            rounded(out, x, at(666), r, at(704), CARD, at(10))
            shift = max(0, (r - x - measure(label, 0.5 * unit)) // 2)
            text(out, x + shift, at(691), label, r - x - at(8), color, 0.5 * unit)
            self.hits.append(((x, at(666), r, at(704)), key))

    def compose(self, im, flags, state, now, page=0):
        """Picture and panel side by side."""
        h, w = im.shape[:2]
        state = self.settle(state, now)
        key = h, w, tuple(flags), repr(state)
        if key != self.key:
            # Text is slow to draw and rarely changes.
            self.key, self.hits = key, []
            self.picture = np.full((h, side_width(h), 3), INK, np.uint8)
            self.panel(self.picture, flags, state)
            self.hits = [((a + w, b, c + w, d), k) for (a, b, c, d), k in self.hits]
        out = np.hstack([im, self.picture])
        if page:
            guide(out[:, :w], MORE if page == 2 else HELP)
        return out

    def hit(self, x, y):
        """Key of the control under the mouse."""
        for (a, b, c, d), key in self.hits:
            if a <= x <= c and b <= y <= d:
                return key
        return None


def follow(known, found, anchor, size, now, slow, fast):
    """Carry the shown skeletons over to the newest ones and move them closer."""
    known, result = [k for k in known if now - k[2] < 0.48], []
    missing = len(known) - len(found or [])
    for p, s, *_ in found or []:
        near = min(
            range(len(known)),
            key=lambda k: np.linalg.norm(known[k][0].value[anchor] - p[anchor]),
            default=None,
        )
        glide = None
        if near is not None:
            candidate = known[near][0]
            if np.linalg.norm(candidate.value[anchor] - p[anchor]) < 0.2 * size:
                glide = known.pop(near)[0]
        glide = glide or Glide(size, slow, fast)
        glide.update(np.nan_to_num(p), now)
        result.append((glide, s, now))
    # What is missing stays for a moment, unless something else took its place.
    known.sort(key=lambda k: -k[2])
    return result + known[: max(0, missing)]


def corners(im, a, b, c, d, color):
    k = max(4, min(22, (c - a) // 3, (d - b) // 3))
    for x, y, i, j in ((a, b, 1, 1), (c, b, -1, 1), (a, d, 1, -1), (c, d, -1, -1)):
        for thick, tint in ((5, INK), (2, color)):
            cv.line(im, (x, y), (x + i * k, y), tint, thick, cv.LINE_AA)
            cv.line(im, (x, y), (x, y + j * k), tint, thick, cv.LINE_AA)


def guide(im, lines):
    h, w = im.shape[:2]
    a, b = max(0, (w - 560) // 2), max(0, (h - 330) // 2)
    rounded(im, a, b, w - a, b + min(h - 1, 330), INK, 14)
    step = min(34, h // 10)
    for i, line in enumerate(lines):
        text(im, a + 18, b + 14 + step * (i + 1), line, w - 2 * a - 36)


def boxes(im, items, limit):
    """Names of the surest objects while nobody points."""
    h, w = im.shape[:2]
    used = []
    for o in sorted(items, key=lambda o: -o.score):
        if len(used) >= limit:
            break
        if not pt.eligible(o, (w, h)) or len(o.votes) < 4:
            continue
        x, y, r, b = o.box
        label = o.name[:26]
        length = measure(label, 0.46) + 16
        left, top = min(x, w - length), y - 24 if y >= 24 else y
        rect = (left, top, left + length, top + 24)
        if any(overlap(rect, t) > 0 for t in used):
            continue
        used.append(rect)
        corners(im, x, y, r, b, MINT)
        tag(im, left, top, label, INK, MINT, 0.46)
