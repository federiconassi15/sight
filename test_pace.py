"""Sharing the GPU between hands, body and objects."""

import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import sight
from loop.speed import KINDS, SCENES, simulate
from pace import Gauge, Pace


def make(**args):
    pace = Pace(SimpleNamespace(fps=45, **args))
    pace.gauge = SimpleNamespace(load=0.8, warm=False, read=lambda now: None)
    pace.people = 1
    return pace


class PaceTests(unittest.TestCase):
    def test_hands_never_wait(self):
        pace = make()
        pace.begin("body", 1.0)
        self.assertEqual(pace.wait("hands", 1.0), 0)

    def test_body_and_objects_take_turns(self):
        pace = make()
        self.assertEqual(pace.wait("objects", 1.0), 0)
        pace.begin("objects", 1.0)
        self.assertGreater(pace.wait("body", 1.05), 0)
        # A network that hangs or loads must not block the other one.
        self.assertEqual(pace.wait("body", 1.5), 0)
        pace.end("objects", 1.6, 1.0)
        pace.end("objects", 1.7)  # Giving up twice does no harm.

    def test_nobody_starves(self):
        pace, now, starts = make(moving=True), 0.0, {"body": [], "objects": []}
        running = {}
        for _ in range(20000):
            now += 0.001
            for kind, end in list(running.items()):
                if now >= end:
                    pace.end(kind, now, end - 0.12)
                    del running[kind]
            for kind, times in starts.items():
                if kind not in running and pace.wait(kind, now) == 0:
                    pace.begin(kind, now)
                    running[kind] = now + 0.12
                    times.append(now)
        for kind, times in starts.items():
            self.assertLess(np.diff(times).max(), 0.6, kind)
        self.assertGreaterEqual(len(starts["body"]), len(starts["objects"]))

    def test_start_after_the_hands(self):
        pace = make()
        pace.began["body"] = 0.9
        pace.begin("hands", 1.1)
        due = 0.9 + pace.interval("body", 1.1)
        self.assertGreater(pace.wait("body", due + 0.01), 0)
        self.assertEqual(pace.wait("body", due + 0.05), 0)

    def test_work_is_split_among_what_ran(self):
        pace = make()
        for turn in range(60):
            t = float(turn)
            pace.begin("hands", t)
            pace.begin("body", t)
            pace.end("hands", t + 0.03, t)
            pace.end("body", t + 0.07, t)
        self.assertAlmostEqual(pace.cost["hands"], 0.015, 3)
        self.assertAlmostEqual(pace.cost["body"], 0.055, 3)

    def test_scene(self):
        pace, now = make(aiming=True), 100.0
        pace.restless_until = now + 9
        pace.see_focus((0, 0, 100, 100), now)
        curious = pace.interval("objects", now)
        pace.see_focus((5, 0, 105, 100), now + 2)
        self.assertGreater(pace.interval("objects", now + 2), 1.4 * curious)
        pace.see_focus((300, 0, 400, 100), now + 3)
        self.assertAlmostEqual(pace.interval("objects", now + 3), curious)
        busy = pace.interval("body", now)
        pace.restless_until = 0
        self.assertGreater(pace.interval("body", now), 1.4 * busy)

    def test_fast_hand(self):
        def hand(x):
            p = np.zeros((21, 2))
            p[:, 0] = x
            p[9, 1] = 50
            return [(p, np.ones(21), None)]

        pace = make()
        for i in range(5):
            pace.see_hands(hand(100 + i), i * 0.04)
        self.assertEqual(pace.swift_until, 0)
        pace.see_hands(hand(120), 0.2)
        self.assertGreater(pace.swift_until, 0.2)
        # The other hand appearing is not a movement.
        pace = make()
        pace.see_hands(hand(100), 0)
        pace.see_hands(hand(900), 0.04)
        pace.see_hands([], 0.08)
        self.assertEqual(pace.swift_until, 0)

    def test_still_body(self):
        rng, pace = np.random.default_rng(3), make()
        p = rng.uniform(0, 400, (17, 2))
        for i in range(20):
            shake = p + rng.normal(0, 0.8, p.shape)
            pace.see_body([(shake, np.ones(17))], i * 0.1)
        self.assertLess(pace.restless_until, 1.9)
        pace.see_body([(p + 40, np.ones(17))], 2.0)
        self.assertGreater(pace.restless_until, 3)
        pace.see_body([], 2.1)
        self.assertEqual(pace.people, 0)

    def test_results_stay_on_screen(self):
        """A result is replaced before it is too old to be drawn."""
        for moving, shown in ((True, 0.35), (False, 0.8)):
            pace = make(moving=moving)
            pace.strain, pace.late["objects"] = 2.0, 0.11
            self.assertLess(pace.interval("objects", 5) + 0.11, shown)

    def test_no_flapping(self):
        """Load that swings around the limit neither stops nor restarts work."""
        pace, flips, strain = make(), 0, []
        old = False
        for i in range(400):
            pace.gauge.load = 0.9 + 0.025 * (-1) ** i
            hot = pace.adjust(float(i * 2))
            flips += hot != old
            old = hot
            strain.append(pace.strain)
        self.assertEqual((flips, max(strain)), (0, 1.0))
        pace.gauge.load = 0.99
        for i in range(10):
            pace.adjust(1000.0 + i * 2)
        self.assertTrue(pace.hot)
        self.assertEqual(pace.args.stretch, 2.0)
        pace.gauge.load = 0.7
        for i in range(20):
            pace.adjust(2000.0 + i * 2)
        self.assertEqual((pace.hot, pace.strain), (False, 1.0))

    def test_gauge(self):
        with tempfile.TemporaryDirectory() as folder:
            zone = Path(folder) / "class/thermal/thermal_zone0/temp"
            load = Path(folder) / "devices/platform/17000000.gpu/load"
            for path, text in ((zone, "70000"), (load, "500")):
                path.parent.mkdir(parents=True)
                path.write_text(text)
            gauge = Gauge(folder)
            gauge.read(1.0)
            self.assertEqual((gauge.load, gauge.warm), (0.5, False))
            load.write_text("1000")
            gauge.read(2.0)
            self.assertLess(gauge.load, 0.6)  # One full moment is not a full GPU.
            for heat, warm in ((82000, True), (80000, True), (77000, False)):
                zone.write_text(str(heat))
                gauge.read(gauge.next_zone)
                self.assertEqual(gauge.warm, warm)
            zone.unlink()
            load.write_text("?")
            gauge.read(99.0)
        self.assertIsNone(Gauge("/nowhere").load)


class SimulationTests(unittest.TestCase):
    def test_better_than_fixed_intervals(self):
        for name, scene in SCENES.items():
            with self.subTest(name):
                old, new = (simulate(scene, paced, 15) for paced in (False, True))
                self.assertLess(new["hands"]["age"], 0.9 * old["hands"]["age"])
                self.assertLess(new["hands"]["high"], 0.8 * old["hands"]["high"])
                if name != "sitting still" and "one" not in name:
                    self.assertLess(new["body"]["age"], old["body"]["age"])
                self.assertGreater(new["display"], 23.3)
                self.assertGreater(new["hands"]["rate"], 23)
                self.assertLess(new["load"], old["load"])
                self.assertLessEqual(new["flips"], 1)
                self.assertLess(new["objects"]["age95"], 800)

    def test_slow_device(self):
        """At a lower clock the hands suffer least and nothing starves."""
        for name, scene in SCENES.items():
            with self.subTest(name):
                old, new = (simulate(scene, paced, 15, slow=1.5) for paced in (0, 1))
                self.assertLess(new["hands"]["age"], 0.95 * old["hands"]["age"])
                self.assertGreater(new["hands"]["rate"], old["hands"]["rate"])
                self.assertLessEqual(new["flips"], 2)
                self.assertLess(new["body"]["age95"], 750)
                self.assertLess(new["objects"]["age95"], 1200)


class WorkerTests(unittest.TestCase):
    def run_workers(self, predict, seconds=0.6):
        args = SimpleNamespace(cpu=False, gpu=True, fps=45)
        args.pace = Pace(args)
        with (
            patch.object(sight.vision, "load", lambda kind, _: predict(kind)),
            patch.object(sight.traceback, "print_exc"),
        ):
            workers = [sight.Worker(k, args) for k in KINDS]
            for w in workers:
                w.start()
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                for w in workers:
                    w.submit((time.monotonic(), "picture"))
                time.sleep(0.02)
            for w in workers:
                w.submit((0, None))
            for w in workers:
                w.join(3)
                self.assertFalse(w.is_alive())
        return workers

    def test_turns_in_threads(self):
        busy, both = set(), []
        guard = threading.Lock()

        def predict(kind):
            def call(_):
                with guard:
                    busy.add(kind)
                    both.append({"body", "objects"} <= busy)
                time.sleep(0.01)
                with guard:
                    busy.discard(kind)
                return []

            return call

        workers = self.run_workers(predict)
        self.assertFalse(any(both))
        self.assertTrue(all(w.finished for w in workers))

    def test_failed_network_frees_its_turn(self):
        def predict(kind):
            def call(_):
                if kind == "objects":
                    raise ValueError("broken")
                return []

            return call

        workers = self.run_workers(predict)
        self.assertIn("ERROR", workers[2].latest[2])
        self.assertEqual(workers[1].args.pace.running, {})
        self.assertGreater(workers[1].finished, 0)


if __name__ == "__main__":
    unittest.main()
