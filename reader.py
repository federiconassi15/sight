"""One-frame offline reading. Keep the selected image fixed while drawing a crop."""

import os
import shutil
import subprocess
import textwrap

import cv2 as cv

from display import text
from overlay import GOLD, INK, MINT, WHITE
from runtime import Job
from scene import neural_text


def recognize(image):
    result = neural_text(image, lines=True)
    if result.strip():
        return result
    if not shutil.which("tesseract"):
        return ""
    try:
        proc = subprocess.run(
            ["tesseract", "stdin", "stdout", "--psm", "6"],
            input=cv.imencode(".png", image)[1].tobytes(),
            capture_output=True,
            timeout=8,
            check=True,
        )
        return proc.stdout.decode(errors="replace").strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def copy_text(value):
    choices = []
    if os.environ.get("WAYLAND_DISPLAY"):
        choices.append(["wl-copy"])
    choices.extend(
        [["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]]
    )
    for cmd in choices:
        if not shutil.which(cmd[0]):
            continue
        try:
            subprocess.run(cmd, input=value.encode(), timeout=2, check=True)
            return "Copied"
        except (OSError, subprocess.SubprocessError):
            continue
    print(value, flush=True)
    return "Clipboard unavailable. Text printed in terminal"


class TextView:
    def __init__(self):
        self.job = Job()
        self.image = None
        self.origin = self.end = None
        self.value = ""
        self.note = ""
        self.offset = 0
        self.maximum = 0

    def toggle(self, frame):
        self.image = frame.copy() if self.image is None and frame is not None else None
        self.origin = self.end = None
        self.offset = 0
        self.value = self.note = ""
        self.job.result = None
        if self.job.busy:
            self.ignore = True

    def start(self, crop):
        if self.job.busy or not crop.size:
            return
        self.ignore = False
        self.origin = self.end = None
        self.value = self.note = ""
        self.offset = 0
        self.job.result = None
        self.job.next = 0
        self.job.start(0, recognize, crop.copy())

    def key(self, key):
        if key in (ord("c"), ord("o"), 27):
            self.toggle(None)
        elif key == 32:
            self.start(self.image)
        elif key == ord("y") and self.value:
            self.note = copy_text(self.value)
        elif key == ord("j"):
            self.offset = min(self.maximum, self.offset + 1)
        elif key == ord("k"):
            self.offset = max(0, self.offset - 1)
        elif key == ord("r"):
            self.value = self.note = ""

    def click(self, event, x, y, flags=0, *_):
        h, w = self.image.shape[:2]
        if event == cv.EVENT_MOUSEWHEEL:
            self.key(ord("k") if 0 < (flags >> 16) < 32768 else ord("j"))
        elif event == cv.EVENT_LBUTTONDOWN:
            if y >= h - 36:
                self.key(ord("o") if x > w - 100 else ord("y") if self.value else 32)
            elif not self.value and not self.job.busy:
                self.origin = self.end = (x, y)
        elif self.origin is not None and event in (
            cv.EVENT_MOUSEMOVE,
            cv.EVENT_LBUTTONUP,
        ):
            self.end = (min(w, max(0, x)), min(h, max(0, y)))
            if event == cv.EVENT_LBUTTONUP:
                l, r = sorted([self.origin[0], self.end[0]])
                t, b = sorted([self.origin[1], self.end[1]])
                self.origin = None
                if min(b - t, r - l) > 9:
                    self.start(self.image[t:b, l:r])

    def draw(self):
        im = self.image.copy()
        h, w = im.shape[:2]
        if self.job.result:
            if not self.ignore:
                self.value = self.job.result[1]
                if not self.value:
                    self.note = "No text found. Move closer and try again."
            self.job.result = None
        if self.origin is not None:
            cv.rectangle(im, self.origin, self.end, MINT, 2)
        if self.value:
            lines = [
                v
                for line in self.value.splitlines()
                for v in textwrap.wrap(line, max(10, (w - 54) // 12))
            ]
            count = max(1, (h - 100) // 25)
            self.maximum = max(0, len(lines) - count)
            cv.rectangle(im, (8, 8), (w - 8, h - 43), INK, -1)
            text(
                im,
                22,
                34,
                self.note
                or f"TEXT   {self.offset + 1} / {len(lines)}   J K scroll    R reselect",
                w - 48,
                GOLD,
            )
            for i, line in enumerate(lines[self.offset : self.offset + count]):
                text(im, 22, 65 + 25 * i, line, w - 46, WHITE, 0.55)
        cv.rectangle(im, (0, h - 36), (w, h), INK, -1)
        msg = (
            "Reading locally..."
            if self.job.busy
            else (
                "Y  COPY TEXT"
                if self.value
                else self.note or "Drag across text   /   Space reads full frame"
            )
        )
        text(im, 12, h - 12, msg, w - 130, MINT)
        text(im, w - 96, h - 12, "O  CLOSE", 94, GOLD)
        return im
