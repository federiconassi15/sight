"""One set of controls shared by mouse, keyboard and help."""

import cv2 as cv
import numpy as np

import pointing as pt
from overlay import CYAN, GOLD, INK, MINT, WHITE, tag
from tracking import overlap

LABELS = [
    "Hands",
    "Body",
    "Objects",
    "Point",
    "Expression",
    "Face ID",
    "Product",
    "Depth",
    "Tools",
]
HELP = [
    "1 Hands     Finger counts and joints",
    "2 Body      Body skeletons",
    "3 Objects   B cycles 3 boxes / focus only / 8 boxes",
    "4 Point     P calibrate, Space sample, V side aim",
    "5 Expression   Visible face movements",
    "6 Face ID   E enroll one face, X twice erases all",
    "7 Product   Click an item or hold it steady",
    "8 Depth     Z desk corners, R set distance reference",
    "9 Tools     T cycles gestures / body / inventory",
    "A draw   K keyboard   M mouse   G save hand pose",
    "Right click locks a target   C clears   I inspect",
    "O text   D detail   F full   Tab more   Q quit",
]
MORE = [
    "Point at screen   P calibrates   J fingertip mode",
    "Shift + click intended spot to correct small misses",
    "Pinch locks last target   C releases",
    "[ left hand     ] right hand     Backslash auto",
    "U screen dimensions and dominant eye   L lens",
    "W save open-hand proportions",
    "Right click item then N name or Y learn logo",
    "Ctrl + right click to correct an object",
    "S camera, preview and model timings",
    "Tab previous page   H close",
]
FOOT = 74


def text(im, x, y, msg, width, color=WHITE, scale=0.48):
    if not msg:
        return
    while scale > 0.27 and cv.getTextSize(msg, 0, scale, 1)[0][0] > width:
        scale -= 0.025
    while msg and cv.getTextSize(msg, 0, scale, 1)[0][0] > width:
        msg = msg[:-1]
    cv.putText(im, msg, (int(x), int(y)), 0, scale, color, 1, cv.LINE_AA)


def panel(im, flags, message, help_open):
    h, w = im.shape[:2]
    out = cv.copyMakeBorder(im, 0, FOOT, 0, 0, cv.BORDER_CONSTANT, value=INK)
    text(out, 10, h + 20, message, w - 115, GOLD)
    text(out, w - 88, h + 20, "H   HELP", 84, CYAN)
    for i, (label, state) in enumerate(zip(LABELS, flags)):
        a, b = i * w // 9, (i + 1) * w // 9
        cv.rectangle(
            out, (a + 3, h + 30), (b - 3, h + 68), MINT if state else (68, 61, 55), -1
        )
        text(out, a + 5, h + 54, f"{i + 1} {label}", b - a - 9, INK if state else WHITE)
    if help_open:
        a = max(0, (w - 520) // 2)
        b = max(0, (h - 352) // 2)
        cv.rectangle(out, (a, b), (w - a, b + min(h, 352)), INK, -1)
        step = min(27, h // 13)
        for i, line in enumerate(MORE if help_open == 2 else HELP):
            text(out, a + 12, b + step * (i + 1), line, w - 2 * a - 24)
    return out


def boxes(im, items, focus, limit, aiming):
    h, w = im.shape[:2]
    if focus is not None:
        x, y, r, b = focus.box
        cv.rectangle(im, (x, y), (r, b), MINT, 2)
        if not aiming:
            tag(im, x, max(0, y - 24), focus.name[:38], MINT, INK)
        return
    if aiming or not limit:
        return
    used = []
    for o in sorted(items, key=lambda o: -o.score):
        if not pt.eligible(o, (w, h)) or len(o.votes) < 2:
            continue
        x, y, r, b = o.box
        label = o.name[:26]
        length = cv.getTextSize(label, 0, 0.46, 1)[0][0] + 16
        left = min(x, w - length)
        top = y - 24 if y >= 24 else y
        rect = (left, top, left + length, top + 24)
        if left < 119 and top < 94 or rect[2] > w - 126 and top < 119:
            continue
        if any(overlap(rect, t) > 0 for t in used):
            continue
        used.append(rect)
        for a, c, i, j in [(x, y, 1, 1), (r, y, -1, 1), (x, b, 1, -1), (r, b, -1, -1)]:
            k = min(16, (r - x) // 3, (b - y) // 3)
            cv.line(im, (a, c), (a + i * k, c), MINT, 2)
            cv.line(im, (a, c), (a, c + j * k), MINT, 2)
        tag(im, left, top, label, INK, MINT, 0.46)
        if len(used) >= limit:
            break


def relative(depth, box, shape):
    h, w = shape[:2]
    x, y, r, b = np.int32(
        np.array(box) * ([depth.shape[1] / w, depth.shape[0] / h] * 2)
    )
    dx, dy = (r - x) // 4, (b - y) // 4
    local = depth[y + dy : b - dy, x + dx : r - dx]
    if not local.size:
        return ""
    low, high = np.percentile(depth[::4, ::4], [10, 90])
    if high - low < 20:
        return "Depth unclear"
    val = (float(np.median(local)) - low) / (high - low)
    return "Near" if val > 0.66 else "Far" if val < 0.33 else "Mid-range"
