"""OpenCV drawing, shared by live view and offline checks."""

import cv2 as cv

from tracking import SURE
from vision import distance, gesture, total

INK = (28, 23, 19)
WHITE = (250, 247, 241)
MINT = (146, 240, 98)
CYAN = (248, 204, 62)
GOLD = (57, 181, 255)
BODY = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (15, 17),
    (15, 18),
    (15, 19),
    (16, 20),
    (16, 21),
    (16, 22),
]
HAND = (
    [(0, i) for i in (1, 5, 9, 13, 17)]
    + [(i, i + 1) for i in range(1, 20) if i % 4]
    + [(5, 9), (9, 13), (13, 17)]
)


def tag(im, x, y, msg, color=INK, fg=WHITE, scale=0.51):
    font = cv.FONT_HERSHEY_SIMPLEX
    w, h = cv.getTextSize(msg, font, 1, 1)[0]
    scale = min(scale, (im.shape[1] - 16) / max(w, 1))
    w, h = cv.getTextSize(msg, font, scale, 1)[0]
    x = max(0, min(int(x), im.shape[1] - w - 14))
    y = max(0, min(int(y), im.shape[0] - h - 13))
    cv.rectangle(im, (x, y), (x + w + 13, y + h + 12), color, -1)
    cv.putText(im, msg, (x + 6, y + h + 5), font, scale, fg, 1, cv.LINE_AA)


def skeleton(im, p, s, links, color, hidden=None):
    points = p.astype(int)
    for i, j in links:
        if min(s[i], s[j]) > 0.32:
            inferred = hidden is not None and (hidden[i] or hidden[j])
            cv.line(
                im,
                tuple(points[i]),
                tuple(points[j]),
                CYAN if inferred else color,
                3 if inferred else 2,
                cv.LINE_AA,
            )
    for k, (pt, score) in enumerate(zip(points, s)):
        if score > 0.32:
            cv.circle(im, tuple(pt), 4, INK, -1, cv.LINE_AA)
            cv.circle(im, tuple(pt), 3, WHITE, -1, cv.LINE_AA)
            if hidden is not None and hidden[k]:
                cv.circle(im, tuple(pt), 5, CYAN, 2, cv.LINE_AA)


def render(frame, data, status, fps, note=""):
    im = frame.copy()
    for (x, y, r, b), label, score in data.get("objects", []):
        if score is not None and score < SURE:
            continue
        cv.rectangle(im, (x, y), (r, b), MINT, 2)
        tag(
            im,
            x,
            y - 25,
            label if score is None else f"{label}  {score:.0%}",
            MINT,
            INK,
        )
    wrists = []
    for p, s in data.get("body", []):
        skeleton(im, p[:23], s[:23], BODY, CYAN)
        for i, name in ((9, "L"), (10, "R")):
            if s[i] > 0.32:
                wrists.append((p[i], name))
    hands = data.get("hands", [])
    for i, (p, s, bits) in enumerate(hands):
        hidden = hands.hidden[i] if i < len(getattr(hands, "hidden", [])) else None
        behind = hands.behind[i] if i < len(getattr(hands, "behind", [])) else None
        if behind is not None and behind.any():
            hidden = behind if hidden is None else hidden | behind
        skeleton(im, p, s, HAND, GOLD, hidden)
        side = "Hand"
        if wrists:
            nearest = min(wrists, key=lambda item: distance(p[0], item[0]))
            if distance(p[0], nearest[0]) < max(45, distance(p[0], p[9])):
                side = nearest[1]
                wrists = [w for w in wrists if w is not nearest]
        sign = hands.signs[i] if i < len(getattr(hands, "signs", [])) else gesture(bits)
        label = ("?" if bits is None else str(sum(bits))) + " " + sign
        if hidden is not None and hidden.any() and bits is not None:
            label = "~" + label
        # Keep the wrist label away from the curled digits and palm.
        y = int(p[:, 1].max() + 5 if p[0, 1] > p[9, 1] else p[:, 1].min() - 32)
        tag(im, p[0, 0], y, f"{side}  {label}".strip(), GOLD, INK, 0.65)
    count = total(hands)
    if "hands" in data:
        value = str(count) if count is not None else ("?" if hands else "--")
        cv.rectangle(im, (10, 10), (114, 91), INK, -1)
        cv.putText(
            im,
            value,
            (62 - 19 * len(value), 60),
            cv.FONT_HERSHEY_DUPLEX,
            1.9,
            GOLD,
            2,
            cv.LINE_AA,
        )
        tag(im, 19, 64, "FINGERS" if hands else "NO HANDS", INK, WHITE, 0.49)
    if fps is not None:
        tag(im, im.shape[1] - 115, 10, f"{fps:.1f} FPS")
    if status:
        tag(im, 10, im.shape[0] - 34, status)
    if note:
        tag(im, 10, im.shape[0] - 68, note, INK, GOLD, 0.62)
    return im
