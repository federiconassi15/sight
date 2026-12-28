"""Single-flight background operations and camera capture."""

import os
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
        self.began = float("-inf")
        self.result = None
        self.error = ""

    def start(self, interval, func, *args):
        # The interval may shorten between calls, so it is judged now.
        stamp = monotonic()
        if self.busy or stamp < max(self.next, self.began + interval):
            return
        self.busy = True
        self.began = stamp

        def task():
            try:
                self.result = (stamp, func(*args))
                self.error = ""
            except Exception as exc:  # noqa: BLE001 - isolate optional features
                self.error = str(exc)[:65]
                traceback.print_exc()
                self.next = monotonic() + 10
            finally:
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
    for width, height in [(1280, 720), (960, 540), (848, 480), (640, 480), (640, 360)]:
        for rate in dict.fromkeys([fps, 60, 90, 120, 30]):
            actual, w, h = mode(width, height, rate)
            if actual >= fps and w >= 640:
                return
            if w >= 640 and 0 < actual <= 240:
                choices.append((actual, w * h, width, height, rate))
    if choices:
        mode(*max(choices)[2:])
    else:
        mode(1280, 720, fps)


def tune(cap):
    before = {}
    for prop, value in [
        (cv.CAP_PROP_AUTOFOCUS, 1),
        (cv.CAP_PROP_AUTO_WB, 1),
        (cv.CAP_PROP_AUTO_EXPOSURE, 3),
    ]:
        old = cap.get(prop)
        if old != value and cap.set(prop, value):
            before[prop] = old
    return before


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
                restore = (
                    tune(cap)
                    if self.source == "auto"
                    or self.source.isdigit()
                    or self.source.startswith("/dev/")
                    else {}
                )
                print(
                    "Actual capture mode",
                    int(cap.get(cv.CAP_PROP_FRAME_WIDTH)),
                    "x",
                    int(cap.get(cv.CAP_PROP_FRAME_HEIGHT)),
                    "requested",
                    self.fps,
                    "FPS",
                    flush=True,
                )
                start = monotonic()
                count = 0
                try:
                    while not self.stop.is_set():
                        ok, frame = cap.read()
                        if not ok:
                            break
                        now = monotonic()
                        if hasattr(self, "lens"):
                            frame = self.lens.correct(frame)
                        self.latest = (now, frame)
                        count += 1
                        if now - start >= 1:
                            self.rate = count / (now - start)
                            count = 0
                            start = now
                finally:
                    for key, value in restore.items():
                        cap.set(key, value)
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


class Heartbeat:
    """Tell starter.py once a second whether pictures and networks work."""

    def __init__(self):
        self.fd = None
        self.next = 0
        try:
            fd = int(os.environ["SIGHT_BEAT_FD"])
            os.set_inheritable(fd, False)
            os.set_blocking(fd, False)
            self.fd = fd
        except (KeyError, ValueError, OSError):
            pass

    def __call__(self, state, now=None):
        """+ for working networks, . for a picture without them, c for no camera.

        Sent once a second. At the end q for quit or r for restart with an update.
        """
        if self.fd is None or now is not None and now < self.next:
            return
        self.next = (now or 0) + 1
        try:
            os.write(self.fd, state)
        except OSError:
            pass  # starter.py is gone or busy.


def pull():
    if "SIGHT_BEAT_FD" in os.environ:
        # starter.py installs it after this window has closed.
        from starter import look

        return look()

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
