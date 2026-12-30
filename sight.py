"""Sight desktop camera."""

import argparse
import os
import queue
import sys
import threading
import traceback
from time import monotonic, sleep

import cv2 as cv
import numpy as np

import acceleration as gpu
import gaze
import vision
from console import Console
from overlay import render, tag
from pace import Pace
from runtime import Camera, Heartbeat, pressure

KINDS = ("hands", "body", "objects")


def cadence(kind, args):
    """Seconds between starts without a GPU. With one, pace.py decides.

    Running body and objects without a pause kept a Jetson at its power limit, which
    slowed the hands down as well.
    """
    fps = getattr(args, "fps", 45)
    if kind == "hands":
        return 1 / fps
    pressure = max(1.0, min(2.0, getattr(args, "hand_latency", 0) * fps / 1.35))
    if getattr(args, "hot", False):
        pressure = max(pressure, 1.8)
    if kind == "body":
        # With the overlay off it only tells the hands where the arms are.
        return (0.066 if getattr(args, "body_shown", True) else 0.2) * pressure
    return (0.16 if getattr(args, "moving", False) else 0.22) * pressure


class Worker(threading.Thread):
    """One running frame and one replacement, never an unbounded backlog."""

    def __init__(self, kind, args):
        super().__init__(daemon=True)
        self.kind, self.args = kind, args
        self.pace = getattr(args, "pace", None)
        self.pending = queue.Queue(1)
        self.latest = (0, [], "loading")
        self.finished = 0
        self.active = True
        self.rate = 0.0

    def submit(self, item):
        if not self.active:
            return
        try:
            self.pending.get_nowait()
        except queue.Empty:
            pass
        self.pending.put_nowait(item)

    def run(self):
        try:
            predict = vision.load(self.kind, self.args)
            window = monotonic()
            completed = 0
            while True:
                timestamp, frame = self.pending.get()
                if frame is None:
                    return
                if self.pace:
                    self.pace.enter(self.kind)
                    try:
                        # A newer picture may have come while waiting for the turn.
                        timestamp, frame = self.pending.get_nowait()
                    except queue.Empty:
                        pass
                    if frame is None:
                        self.pace.leave(self.kind)
                        return
                started = monotonic()
                done = None
                try:
                    result = predict(frame)
                    done = timestamp
                finally:
                    if self.pace:
                        self.pace.leave(self.kind, done)
                self.finished = monotonic()
                if self.pace and self.kind == "hands":
                    self.pace.see_hands(result, timestamp)
                if self.pace and self.kind == "body":
                    self.pace.see_body(result, timestamp)
                if self.kind == "body":
                    self.args.arms = (timestamp, vision.forearms(result))
                    self.args.heads = (timestamp, vision.heads(result))
                    self.args.people = (timestamp, gaze.people(result))
                completed += 1
                if self.finished - window >= 1:
                    self.rate = completed / (self.finished - window)
                    window, completed = self.finished, 0
                backend = "TRT" if gpu.use_gpu(self.args) else ""

                cached = getattr(predict, "reused", False)
                self.latest = (
                    timestamp,
                    result,
                    (
                        backend
                        + " "
                        + (
                            "tracked"
                            if cached
                            else f"{(monotonic() - started) * 1000:.0f}ms"
                        )
                    ).strip(),
                )
                if self.kind == "hands":
                    elapsed = self.finished - timestamp
                    self.args.hand_latency = (
                        0.8 * getattr(self.args, "hand_latency", elapsed)
                        + 0.2 * elapsed
                    )
                if self.pace and self.kind != "hands":
                    continue
                interval = cadence(self.kind, self.args)
                if not result:
                    interval = max(interval, 0.05)
                # Wait for the next capture during the remaining budget.
                # An early wake avoids missing the next frame by one scheduler tick.
                sleep(max(0, interval - monotonic() + started - 0.0015))
        except Exception:  # noqa: BLE001 - isolate optional model failures
            traceback.print_exc()
            self.latest = (0, [], "ERROR - see terminal")


def show(im, before, resize=True):
    """Put a picture into the window, and give both the same proportions."""
    cv.imshow("Sight", im)
    if resize and im.shape != before:
        cv.resizeWindow("Sight", 1120, round(1120 * im.shape[0] / im.shape[1]))
    return im.shape


def main(args):
    cv.setNumThreads(1)
    if args.check:
        frame = (
            cv.imread(args.check)
            if args.check != "blank"
            else np.zeros((480, 640, 3), np.uint8)
        )
        if frame is None:
            raise SystemExit("Could not read image")
        models = {k: vision.load(k, args) for k in KINDS}
        data = {k: m(frame) for k, m in models.items()}
        print(
            {k: len(v) for k, v in data.items()}, "fingers", vision.total(data["hands"])
        )
        if args.output and not cv.imwrite(
            args.output, render(frame, data, "Sight   /   image check", None)
        ):
            raise SystemExit("Cannot save image")
        return
    # The expanded Qt window opens a menu on right click, which stops the picture.
    cv.namedWindow(
        "Sight", cv.WINDOW_NORMAL | cv.WINDOW_KEEPRATIO | cv.WINDOW_GUI_NORMAL
    )
    cv.resizeWindow("Sight", 1120, 630)
    # Networks on separate CPU cores need no turns.
    args.pace = Pace(args) if gpu.use_gpu(args) else None
    workers = [Worker(k, args) for k in KINDS]
    for worker in workers:
        worker.start()
    ui = Console(args)
    ui.message = os.environ.get("SIGHT_NOTE", "")
    beat = Heartbeat()
    camera = Camera(args.camera, args.fps)
    camera.lens = ui.lens
    args.sharp = getattr(camera, "sharp", None)
    camera.start()
    cv.setMouseCallback("Sight", ui.click)
    last = fps = next_pressure = next_frame = 0
    count = 0
    start = monotonic()
    previous = None
    motion_until = 0
    full = restart = False
    waiting = False
    shape = None
    try:
        while True:
            now = monotonic()
            latest = camera.latest
            if args.pace:
                args.hot = ui.hot = args.pace.adjust(now)
            elif now >= next_pressure:
                args.hot = ui.hot = pressure()
                next_pressure = now + 2
            if latest is not None and now - latest[0] < 1:
                stamp, frame = latest
                if stamp != last and now >= next_frame:
                    next_frame = max(next_frame + 1 / args.fps, now + 0.25 / args.fps)
                    waiting = False
                    count += 1
                    if now - start >= 1:
                        fps = count / (now - start)
                        count, start = 0, now
                    last = stamp
                    args.aiming = ui.aiming
                    tiny = cv.resize(frame, (64, 36))
                    if previous is not None and np.mean(cv.absdiff(tiny, previous)) > 8:
                        motion_until = now + 0.2
                    previous = tiny
                    args.moving = now < motion_until
                    data = {}
                    status = [
                        f"Camera {camera.rate:.0f} fps"
                        if camera.rate
                        else "Camera starting"
                    ]
                    object_stamp = stamp
                    well = True
                    for i, w in enumerate(workers):
                        ts = 0
                        if (
                            w.active
                            and (i <= 1 or ui.aim.samples is None)
                            and not ui.lens.active
                        ):
                            w.submit((stamp, frame))
                            well &= (
                                w.finished > max(0, now - 30)
                                and "ERROR" not in w.latest[2]
                            )
                            ts, items, state = w.latest
                            fresh = ts and (
                                now - ts
                                < (
                                    min(0.16, args.expire)
                                    if w.kind == "hands"
                                    else min(args.expire, 0.32 if args.moving else 0.75)
                                )
                                or (
                                    w.kind == "objects"
                                    and now - w.finished < args.expire
                                    and now - ts < (0.35 if args.moving else 0.8)
                                )
                            )
                            if not ui.flags[i]:
                                state = "off"
                            elif ts and not fresh:
                                state = "lag"
                            # A hidden body still tells left from right.
                            if fresh and (ui.flags[i] or w.kind == "body"):
                                data[w.kind] = items
                                if w.kind == "body":
                                    data["body_stamp"] = ts
                                if w.kind == "hands":
                                    data["hand_stamp"] = ts
                                if i == 2:
                                    object_stamp = ts
                        else:
                            state = "off"
                        if ui.stats and ui.flags[i] and w.rate and ts:
                            state += f" {w.rate:.0f}Hz"
                        status.append(f"{i + 1} {w.kind} {state}")
                    if ui.stats:
                        status.insert(
                            1,
                            f"View {fps:.1f} fps   Frame {(monotonic() - stamp) * 1000:.0f}ms",
                        )
                        if "hand_stamp" in data:
                            status.append(
                                f"Hand age {(now - data['hand_stamp']) * 1000:.0f}ms"
                            )
                    if camera.rate and camera.rate < args.fps * 0.8:
                        status[0] += " (below target)"
                    if args.detail:
                        status.append("DETAIL")
                    if ui.hot:
                        status.append("LOAD LIMIT")
                    im = ui.draw(
                        frame, data, "   ".join(status), fps, object_stamp, now
                    )
                    shape = show(im, shape, not full)
                    beat(b"+" if well else b".", now)
                    if now >= ui.next_layout:
                        ui.locate(
                            cv.getWindowImageRect("Sight"), frame.shape[1::-1], now
                        )
            elif not waiting:
                ui.frame = None
                waiting = True
                im = np.zeros(shape or (720, 1600, 3), np.uint8)
                tag(
                    im,
                    40,
                    320,
                    "Waiting for camera   /   reconnecting   /   Q to quit",
                    scale=0.9,
                )
                shape = show(im, shape, not full)
            if waiting:
                beat(b"c", now)
            if ui.update.result:
                _, ui.message = ui.update.result
                ui.update.result = None
                if ui.message == "restart":
                    restart = True
                    break
            key = cv.waitKey(15 if waiting else 1) & 255
            if ui.editor is not None and key != 255:
                ui.type_key(key)
                continue
            if (
                key in (27, ord("q"))
                or cv.getWindowProperty("Sight", cv.WND_PROP_VISIBLE) < 1
            ):
                break
            if key == ord("f"):
                full = not full
                cv.setWindowProperty(
                    "Sight",
                    cv.WND_PROP_FULLSCREEN,
                    cv.WINDOW_FULLSCREEN if full else cv.WINDOW_NORMAL,
                )
            if key != 255:
                ui.key(key)
            args.body_shown = ui.flags[1]
            # Hands and pointing need the arms even while the skeleton is hidden.
            wanted = [ui.flags[0], ui.flags[0] or ui.flags[1], ui.flags[2]]
            for w, enabled in zip(workers, wanted):
                if w.active != enabled:
                    w.latest = (0, [], "resuming")
                w.active = enabled
        beat(b"r" if restart else b"q")
    finally:
        for job in (
            ui.identity,
            ui.mask,
            ui.update,
            ui.range,
        ):
            if job.busy:
                job.thread.join(timeout=2)
        camera.stop.set()
        camera.join(timeout=1)
        cv.destroyAllWindows()
        for w in workers:
            w.active = True
            w.submit((0, None))
        for w in workers:
            w.join()
    if restart and beat.fd is None:  # Otherwise starter.py does it and can go back.
        os.execvp(
            "bash",
            [
                "bash",
                "update.sh",
                *(["--gpu"] if gpu.use_gpu(args) else []),
                "--resume",
                *sys.argv[1:],
            ],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", metavar="IMAGE", help="Test all models with a photo or 'blank'"
    )
    parser.add_argument("--output", help="Save annotated check image")
    parser.add_argument("--camera", default="auto")
    parser.add_argument("--size", default=None, type=int)
    parser.add_argument("--expire", default=1.5, type=float)
    parser.add_argument("--conf", default=0.36, type=float)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu", action="store_true")
    mode.add_argument("--gpu", action="store_true")
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--weights", default="yoloe-26s-seg-pf.pt")
    parser.add_argument(
        "--fps", type=int, default=45, choices=range(1, 121), metavar="1-120"
    )
    parser.add_argument(
        "--no-update",
        action="store_true",
        help="Start without looking for a newer version. Same as SIGHT_UPDATE=0",
    )
    # Accept legacy launch arguments on the first in-place upgrade.
    parser.add_argument("--px-cm", help=argparse.SUPPRESS)
    parser.add_argument("--second", help=argparse.SUPPRESS)
    parser.add_argument("--llama", action="store_true", help=argparse.SUPPRESS)
    main(parser.parse_args())
