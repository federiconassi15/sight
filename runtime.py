"""Single-flight background operations and camera capture."""

import subprocess
import threading
import traceback
from pathlib import Path
from time import monotonic

import cv2 as cv


class Job:
    def __init__(self):
        self.busy = False
        self.next = 0
        self.result = None
        self.error = ""

    def start(self, interval, func, *args):
        if self.busy or monotonic() < self.next:
            return
        self.busy = True
        stamp = monotonic()

        def task():
            try:
                self.result = (stamp, func(*args))
                self.error = ""
            except Exception as exc:  # noqa: BLE001 - isolate optional features
                self.error = str(exc)[:65]
                traceback.print_exc()
                self.next = monotonic() + 10
            finally:
                self.next = max(self.next, stamp + interval)
                self.busy = False

        self.thread = threading.Thread(target=task, daemon=True)
        self.thread.start()


def negotiate(cap, fps):
    # Ask the driver for discrete modes, prefer resolution once target rate is met.
    cap.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*"MJPG"))

    def mode(width, height, rate):
        cap.set(cv.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv.CAP_PROP_FPS, rate)
        return (
            cap.get(cv.CAP_PROP_FPS),
            cap.get(cv.CAP_PROP_FRAME_WIDTH),
            cap.get(cv.CAP_PROP_FRAME_HEIGHT),
        )

    choices = []
    for width, height in [(1280, 720), (960, 540), (640, 480)]:
        for rate in dict.fromkeys([fps, 60, 30]):
            actual, w, h = mode(width, height, rate)
            if actual >= fps and w >= 640:
                return
            if w >= 640 and 0 < actual <= 240:
                choices.append((actual, w * h, width, height, rate))
    if choices:
        mode(*max(choices)[2:])
    else:
        mode(1280, 720, fps)


def open_camera(source, fps):
    devices = [source] if source != "auto" else sorted(Path("/dev").glob("video*"))
    for dev in map(str, devices):
        cap = cv.VideoCapture(int(dev) if dev.isdigit() else dev)
        if cap.isOpened():
            cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
            if dev.isdigit() or dev.startswith("/dev/"):
                negotiate(cap, fps)
            if cap.read()[0]:
                print(
                    "Sight camera",
                    dev,
                    "reported FPS",
                    cap.get(cv.CAP_PROP_FPS),
                    flush=True,
                )
                return cap
        cap.release()


class Camera(threading.Thread):
    def __init__(self, source, fps):
        super().__init__(daemon=True)
        self.source, self.fps = source, fps
        self.latest = None
        self.rate = 0
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            cap = open_camera(self.source, self.fps)
            if cap:
                start = monotonic()
                count = 0
                try:
                    while not self.stop.is_set():
                        ok, frame = cap.read()
                        if not ok:
                            break
                        now = monotonic()
                        self.latest = (now, frame)
                        count += 1
                        if now - start >= 1:
                            self.rate = count / (now - start)
                            count = 0
                            start = now
                finally:
                    cap.release()
            self.latest = None
            self.stop.wait(1)


def pressure():
    for path in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        try:
            if int(path.read_text()) >= 82000:
                return True
        except (OSError, ValueError):
            pass
    for path in Path("/sys/devices/platform").glob("*gpu*/load"):
        try:
            if int(path.read_text()) > 940:
                return True
        except (OSError, ValueError):
            pass
    return False


def pull():
    def git(*args):
        return subprocess.check_output(
            ["git", *args], stderr=subprocess.STDOUT, timeout=60, text=True
        ).strip()

    if git("branch", "--show-current") != "main" or git(
        "status", "--porcelain", "--untracked-files=no"
    ):
        return "Need clean main checkout"
    remote = git("remote", "get-url", "origin").removesuffix(".git").lower()
    if remote not in (
        "https://github.com/federiconassi15/sight",
        "git@github.com:federiconassi15/sight",
    ):
        return "Check origin URL"
    before = git("rev-parse", "HEAD")
    git("pull", "--ff-only", "origin", "main")
    return "restart" if before != git("rev-parse", "HEAD") else "Already up to date"
