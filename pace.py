"""Share one GPU between the workers: hands first, then body, then objects."""

import threading
from collections import deque
from pathlib import Path
from time import monotonic

import numpy as np

BACK = ("body", "objects")
BUDGET = 0.92  # Share of the GPU planned for. The rest keeps the clock from dropping.
BUDGET_HOT = 0.62
STUCK = 0.4  # Seconds after which a slow job no longer keeps the other one waiting.
PATIENCE = 0.045  # Longest wait for the hands to finish first.
SWIFT = 3.0  # Hand lengths per second.
STILL = 0.25  # Body sizes per second.


class Gauge:
    """Temperature and load of the GPU, averaged so one busy moment means nothing."""

    def __init__(self, root="/sys"):
        root = Path(root)
        self.zones = list(root.glob("class/thermal/thermal_zone*/temp"))
        self.loads = list(root.glob("devices/platform/*gpu*/load"))
        self.load = None
        self.warm = False
        self.next = self.next_zone = 0

    @staticmethod
    def highest(paths):
        values = []
        for path in paths:
            try:
                values.append(int(path.read_text()))
            except (OSError, ValueError):
                pass
        return max(values, default=None)

    def read(self, now):
        if now >= self.next:
            self.next = now + 0.2
            load = self.highest(self.loads)
            if load is not None:
                old = load / 1000 if self.load is None else self.load
                self.load = old + 0.08 * (load / 1000 - old)
        if now >= self.next_zone:
            self.next_zone = now + 2
            heat = self.highest(self.zones)
            if heat is not None:
                self.warm = heat >= (78000 if self.warm else 82000)


class Pace:
    """Decide when body and objects may start. Every method takes the time in seconds.

    Two networks on one GPU slow each other down, so body and objects take turns and
    start right after the hands are done with a frame.
    """

    def __init__(self, args):
        self.args = args
        self.turn = threading.Condition()
        self.running = {}
        self.work = {}
        self.cost = {"hands": 0.015, "body": 0.045, "objects": 0.045}
        self.late = {"body": 0.06, "objects": 0.08}
        self.began = dict.fromkeys(BACK, -10.0)
        self.waiting = {}
        self.mark = 0.0
        self.frames = deque(maxlen=12)
        self.lag = None
        self.strain = 1.0
        self.gauge = Gauge()
        self.next = 0
        self.hot = False
        self.hand = self.pose = None
        self.swift_until = 0
        self.restless_until = 0
        self.people = 0
        self.focus = None
        self.settled_at = 0
        args.stretch, args.body_slack = 1.0, 0.125

    # What happens in front of the camera.

    def see_hands(self, hands, stamp):
        """Notice a hand that moves fast."""
        now = [(p[9].copy(), np.linalg.norm(p[9] - p[0])) for p, *_ in hands]
        if self.hand and stamp > self.hand[0]:
            gone = stamp - self.hand[0]
            for middle, size in now:
                step = min(
                    (np.linalg.norm(middle - old) for old, _ in self.hand[1]),
                    default=0,
                )
                # A larger jump is another hand and not a movement.
                if step < 4 * size and step > SWIFT * max(size, 8) * gone:
                    self.swift_until = stamp + 0.3
                    self.restless_until = max(self.restless_until, stamp + 0.5)
        self.hand = stamp, now

    def see_body(self, poses, stamp):
        """Notice whether anybody moves."""
        if self.pose and stamp > self.pose[0]:
            gone, old = stamp - self.pose[0], self.pose[1]
            calm = len(old) == len(poses)
            for (p, s), (q, t) in zip(poses, old):
                both = (s[:17] > 0.35) & (t[:17] > 0.35)
                if not both.any():
                    calm = False
                    continue
                size = max(20.0, np.ptp(p[:17][both], axis=0).max())
                step = np.linalg.norm(p[:17][both] - q[:17][both], axis=1).max()
                calm &= bool(step < max(0.012, STILL * gone) * size)
            if not calm:
                self.restless_until = stamp + 1.2
        else:
            self.restless_until = stamp + 1.2
        self.people = len(poses)
        self.pose = stamp, [(p.copy(), s.copy()) for p, s in poses]

    def see_focus(self, focus, now):
        """Notice a finger that stays on the spot it was on."""
        if focus is None or self.focus is None:
            moved = focus is not self.focus
        else:
            size = max(focus[2] - focus[0], focus[3] - focus[1], 40)
            moved = np.abs(np.subtract(focus, self.focus)).max() > 0.35 * size
        if moved:
            self.focus, self.settled_at = focus, now + 1.5

    # How often everything runs.

    def interval(self, kind, now):
        """Seconds between two starts of a worker."""
        args = self.args
        if kind == "hands":
            return 1 / getattr(args, "fps", 45)
        moving = getattr(args, "moving", False)
        aiming = getattr(args, "aiming", False)
        swift = now < self.swift_until
        still = now >= self.restless_until
        body = 0.1 if getattr(args, "body_shown", True) or aiming else 0.2
        body *= 2 if still or not self.people else 1
        things = 0.16 if moving else 0.22
        things *= 2 if swift or aiming and now >= self.settled_at else 1
        spare = BUDGET_HOT if self.hot else BUDGET
        spare = max(0.2, spare - self.cost["hands"] * self.rate(now))
        need = self.cost["body"] / body + self.cost["objects"] / things
        squeeze = max(1.0, need / spare) * self.strain
        # A result that comes later than this is no longer shown or used.
        if kind == "body":
            want, limit = body * squeeze**0.4, 0.3 if moving else 0.45
        else:
            want, limit = things * squeeze**1.6, 0.33 if moving else 0.7
        # Hurrying does not help when the device cannot keep up with that at all.
        return min(want, max(limit - self.late[kind], 0.22))

    def rate(self, now):
        """Frames per second the hands work on, 0 when they are off."""
        if len(self.frames) < 3 or now - self.frames[-1] > 0.5:
            return 0.0
        return (len(self.frames) - 1) / max(0.01, self.frames[-1] - self.frames[0])

    # Taking turns.

    def wait(self, kind, now):
        """Seconds until this worker should ask again, 0 when it may start."""
        if kind == "hands":
            return 0
        due = self.began[kind] + self.interval(kind, now)
        if now < due:
            self.waiting.pop(kind, None)
            return due - now
        self.waiting[kind] = due, now
        other = BACK[kind == "body"]
        if now - self.running.get(other, -STUCK) < STUCK:
            return 0.02
        rival, asked = self.waiting.get(other, (0, -1))
        if now - asked < 0.15:
            # The body goes first unless the objects are clearly later.
            ahead = 0.05 if kind == "body" else -0.05
            if rival < due - ahead:
                return 0.004
        if now - due < PATIENCE and self.hands_near(now):
            return 0.004
        return 0

    def hands_near(self, now):
        """Whether the hands run or soon will, when the next picture arrives."""
        rate = self.rate(now)
        return "hands" in self.running or rate and now - self.frames[-1] > 0.6 / rate

    def begin(self, kind, now):
        self.tally(now)
        self.running[kind] = now
        self.work[kind] = 0.0
        self.waiting.pop(kind, None)
        if kind == "hands":
            self.frames.append(now)
        else:
            self.began[kind] = now

    def end(self, kind, now, stamp=None):
        """Stamp is the time of the picture, None when the worker gave up."""
        self.tally(now)
        self.running.pop(kind, None)
        work = self.work.pop(kind, 0.0)
        if stamp is None:
            return
        work = min(work, 0.3)  # The first run also loads the network.
        self.cost[kind] += 0.12 * (work - self.cost[kind])
        age = min(now - stamp, 0.5)
        if kind == "hands":
            self.lag = age if self.lag is None else self.lag + 0.1 * (age - self.lag)
        else:
            self.late[kind] += 0.1 * (age - self.late[kind])

    def tally(self, now):
        """Split the time since the last change among everything that ran."""
        for kind in self.running:
            self.work[kind] += (now - self.mark) / len(self.running)
        self.mark = now

    def enter(self, kind):
        """Block until the worker may start."""
        with self.turn:
            while (pause := self.wait(kind, monotonic())) > 0:
                self.turn.wait(min(pause, 0.05))
            self.begin(kind, monotonic())

    def leave(self, kind, stamp=None):
        with self.turn:
            self.end(kind, monotonic(), stamp)
            self.turn.notify_all()

    # Slow correction from what the device reports.

    def adjust(self, now):
        """Called for every frame. Returns whether optional work should stop."""
        self.gauge.read(now)
        self.see_focus(getattr(self.args, "focus", None), now)
        self.args.body_slack = 0.35 if now >= self.restless_until else 0.125
        if now < self.next:
            return self.hot
        self.next = now + 1
        load = self.gauge.load or 0
        alone, lag = self.cost["hands"], self.lag if self.rate(now) else None
        # Between both limits nothing changes, which keeps the pace from swinging.
        if load > 0.93 or lag is not None and lag > 2.4 * alone + 0.015:
            self.strain = min(2.0, self.strain * 1.2)
        elif load < 0.86 and (lag is None or lag < 2.0 * alone + 0.01):
            self.strain = max(1.0, self.strain * 0.95)
        full = self.strain > (1.3 if self.hot else 1.9) and load > 0.86
        self.hot = self.gauge.warm or full
        self.args.stretch = self.strain * (1.5 if self.gauge.warm else 1)
        return self.hot
