"""Simulate the three workers sharing one GPU, before and after pace.py.

The networks need about 15, 43 and 41 ms alone. Running together they slow each other
down, which gives the 15-53, 43-182 and 41-148 ms read from the screen of a Jetson.
Run from the project folder: python loop/speed.py [seconds] [seed]
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pace import Pace
from sight import cadence

STEP = 0.0005
KINDS = ("hands", "body", "objects")
SCENES = {
    # What the pace would see: moving picture, fast hand, still body, pointing, spot.
    "sitting still": lambda t: (False, False, True, False, None),
    "walking about": lambda t: (True, False, False, False, None),
    "waving": lambda t: (False, True, False, False, None),
    "pointing at new things": lambda t: (False, False, False, True, int(t / 1.5)),
    "pointing at one thing": lambda t: (False, False, True, True, 0),
}


class Device:
    """One GPU that splits its time evenly and slows down after constant load."""

    def __init__(self, throttle):
        self.jobs = {}
        self.throttle = throttle
        self.speed = 1.0
        self.load = self.short = self.busy = 0.0

    def step(self):
        on = bool(self.jobs)
        self.busy += on
        self.load += STEP / 3 * (on - self.load)
        self.short += STEP / 0.05 * (on - self.short)
        if self.throttle:
            self.speed += STEP * ((0.75 if self.load > 0.93 else 1.0) - self.speed)
        for kind in list(self.jobs):
            self.jobs[kind] -= STEP * self.speed / len(self.jobs)
        return [kind for kind, left in self.jobs.items() if left <= 0]


class Fake:
    """Stands in for the sensors of the board."""

    warm = False

    def __init__(self, device):
        self.device = device

    @property
    def load(self):
        return self.device.load

    def read(self, now):
        pass


def simulate(scene, paced, seconds=60, seed=0, fps=24, throttle=True, slow=1.0):
    rng = np.random.default_rng(seed)
    args = SimpleNamespace(fps=45, hand_latency=0, body_shown=True)
    gpu = Device(throttle)
    pace = Pace(args) if paced else None
    if paced:
        pace.gauge, pace.people = Fake(gpu), 1
    frame = drawn = frame_at = ready = next_hot = 0.0
    pending = dict.fromkeys(KINDS)
    state = {
        k: SimpleNamespace(wake=0.0, start=0.0, stamp=0.0, latest=0.0, zoom=0.0)
        for k in KINDS
    }
    took = {k: [] for k in KINDS}
    ages = {k: [] for k in KINDS}
    flips = draws = 0
    hot = False
    for tick in range(int(seconds / STEP)):
        now = tick * STEP
        moving, swift, still, aiming, spot = scene(now)
        args.moving, args.aiming = moving, aiming
        if now >= frame_at:
            frame = now
            frame_at = now + max(0.02, 1 / fps + rng.normal(0, 0.0015))
        # The display draws every new frame and hands it to the workers.
        if frame != drawn and now >= ready:
            drawn = frame
            draws += 1
            ready = now + 0.012 + 0.002 * len(gpu.jobs)
            for k in KINDS:
                pending[k] = frame
                if now > 2:
                    ages[k].append(now - state[k].latest)
            if paced:
                if swift:
                    pace.swift_until = now + 0.3
                if not still:
                    pace.restless_until = now + 1.2
                args.focus = None if spot is None else (400 * spot, 0, 400, 400)
                old = hot
                hot = args.hot = pace.adjust(now)
                flips += old != hot
        if not paced and now >= next_hot:
            flips += hot != (gpu.short > 0.94)
            hot = args.hot = gpu.short > 0.94
            next_hot = now + 2
        for k in gpu.step():
            del gpu.jobs[k]
            s = state[k]
            s.latest = s.stamp
            if now > 2:
                took[k].append(now - s.start)
            if k == "hands":
                args.hand_latency = 0.8 * args.hand_latency + 0.2 * (now - s.stamp)
            if paced:
                pace.end(k, now, s.stamp)
            if not paced or k == "hands":
                s.wake = max(now, s.start + cadence(k, args) - 0.0015)
        for k in KINDS:
            s = state[k]
            if k in gpu.jobs or pending[k] is None or now < s.wake:
                continue
            if paced:
                wait = pace.wait(k, now)
                if wait > 0:
                    s.wake = now + min(wait, 0.05)
                    continue
                pace.begin(k, now)
            s.start, s.stamp = now, pending[k]
            pending[k] = None
            busy = moving or swift or aiming
            gpu.jobs[k] = slow * cost(k, s, now, args, busy, rng)
    n = seconds - 2
    return {
        "display": draws / seconds,
        "load": gpu.busy * STEP / seconds,
        "flips": flips,
        **{k: summary(ages[k], took[k], len(took[k]) / n) for k in KINDS},
    }


def cost(kind, state, now, args, busy, rng):
    """Seconds of GPU time that one run needs alone."""
    if kind == "hands":
        return 0.015 + 0.008 * (rng.random() < 0.2)
    if kind == "body":
        return 0.043 + 0.012 * (rng.random() < 0.33)
    if not busy and now - state.zoom < 0.38:
        return 0.003  # Nothing changed, the last boxes are used again.
    work = 0.018 if args.hot else 0.041
    if not args.hot and now - state.zoom > 0.7:
        work *= 2
        state.zoom = now
    return work


def summary(ages, took, rate):
    ages, took = np.array(ages) * 1000, np.array(took) * 1000
    return {
        "age": np.mean(ages),
        "age95": np.percentile(ages, 95),
        "run": np.mean(took),
        "low": np.percentile(took, 2),
        "high": np.percentile(took, 98),
        "rate": rate,
    }


def main():
    seconds = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    for name, scene in SCENES.items():
        for paced in (False, True):
            row = simulate(scene, paced, seconds, seed)
            text = "  ".join(
                f"{k} age {v['age']:.0f}/{v['age95']:.0f} "
                f"run {v['low']:.0f}-{v['high']:.0f} ms {v['rate']:.1f}/s"
                for k, v in row.items()
                if k in KINDS
            )
            print(
                f"{name:23s} {'after ' if paced else 'before'}  "
                f"display {row['display']:.1f}  load {row['load']:.2f}  "
                f"limit flips {row['flips']}  {text}",
                flush=True,
            )


if __name__ == "__main__":
    main()
