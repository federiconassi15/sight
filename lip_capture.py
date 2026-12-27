"""Opt-in short, silent mouth crops. No audio or video files."""

import subprocess
import sys
import threading
from time import monotonic

import cv2 as cv
import numpy as np

from lips import SOURCE, WEIGHTS
from overlay import GOLD, tag


def resample(samples):
    if len(samples) < 38 or samples[-1][0] - samples[0][0] < 2.6:
        return None
    stamps = np.array([t for t, _ in samples])
    if np.diff(stamps).max() > 0.23:
        return None
    indices = np.abs(stamps[:, None] - np.linspace(stamps[0], stamps[-1], 75)).argmin(
        axis=0
    )
    frames = np.stack([samples[i][1] for i in indices])
    center = frames[:, 28:60, 12:76].astype(np.float32)
    if center.std(axis=0).mean() < 4 or center.std() < 10:
        return None
    return frames


def transcribe(clip):
    result = subprocess.run(
        [sys.executable, "lips.py"],
        input=clip.tobytes(),
        stdout=subprocess.PIPE,
        timeout=100,
        check=True,
    )
    return result.stdout.decode().split("SIGHT_RESULT=")[-1].strip()


class LipClip:
    def __init__(self):
        self.samples = []
        self.started = None
        self.message = ""
        self.busy = False

    def toggle(self):
        if self.busy:
            return
        if self.started is not None:
            self.samples.clear()
            self.started = None
            self.message = ""
        elif WEIGHTS.exists() and SOURCE.exists():
            self.message = ""
            self.started = monotonic()
        else:
            self.message = "Install first: .venv/bin/python lips.py --setup"

    def read(self, clip):
        try:
            self.message = "Lip guess: " + (transcribe(clip) or "unclear")[:100]
        except (OSError, subprocess.SubprocessError) as exc:
            print(exc)
            self.message = "Lip decoder failed - see terminal"
        finally:
            self.busy = False

    def draw(self, im, frame, now):
        if self.started is None:
            if self.message:
                tag(im, 10, im.shape[0] - 100, self.message, scale=0.65)
            return
        elapsed = now - self.started
        h, w = frame.shape[:2]
        r = min(w, h) // 7
        x, y = w // 2, h // 2
        cv.rectangle(im, (x - r, y - r), (x + r, y + r), GOLD, 2)
        cv.line(im, (x - r // 2, y), (x + r // 2, y), GOLD, 1)
        if elapsed < 2:
            tag(im, 10, 105, "Center lips on line, fill half box width. L cancels")
            return
        tag(im, 10, 105, f"Speak now   {max(0, 5 - elapsed):.1f}s")
        if not self.samples or now - self.samples[-1][0] >= 0.025:
            crop = cv.resize(frame[y - r : y + r, x - r : x + r], (96, 96))
            self.samples.append((now, cv.cvtColor(crop, cv.COLOR_BGR2GRAY)[4:92, 4:92]))
        if elapsed >= 5:
            self.started = None
            clip = resample(self.samples)
            self.samples.clear()
            if clip is None:
                self.message = "Clip too still or low FPS - retry"
                return
            self.message = "Reading lips..."
            self.busy = True
            threading.Thread(target=self.read, args=(clip,), daemon=True).start()
