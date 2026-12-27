import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from aim import GRID, TARGETS, Aim
from console import Console
from pointing import unit
from scene import Item
from test_sight import pose
from vision import HandFrames


class PointingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.aim = Aim(Path(folder.name) / "test.npz")
        self.size = np.array([1280, 720])
        self.rng = np.random.default_rng(42)

    def geometry(self, target, noise=0):
        # Rotation in place, off-center lens with reversed X axis and roll.
        dx, dy = target - 0.5
        p, s = pose(1)
        p += np.array([644, 342]) - p[8] + self.rng.normal(0, noise * 650, 2)
        d = unit(
            np.array([-0.65 * dx + 0.15 * dy + 0.09, 0.08 * dx + 0.48 * dy - 0.07, -1])
            + self.rng.normal(0, noise, 3)
        )
        return p, s, d

    def calibrate(self, fail=False):
        self.aim.start()
        for i, target in enumerate(TARGETS):
            if fail and i >= len(GRID):
                target = 1.0 - target
            for k in range(15):
                p, _, d = self.geometry(target, 0.003)
                self.aim.project(p, d, self.size, i + 0.035 * k)
            self.assertTrue(self.aim.ready)
            msg = self.aim.save()
        return msg

    def test_new_positions(self):
        self.assertIn("Calibrated", self.calibrate())
        for i, target in enumerate(self.rng.uniform(0.15, 0.85, (40, 2))):
            p, _, d = self.geometry(target, 0.002)
            xy = self.aim.project(p, d, self.size, 20 + i)
            self.assertLess(np.linalg.norm(xy / self.size - target), 0.035)

    def test_bad_checks_leave_previous_profile(self):
        self.calibrate()
        saved = self.aim.path.read_bytes()
        self.assertIn("Not saved", self.calibrate(True))
        self.assertEqual(self.aim.path.read_bytes(), saved)
        self.assertFalse(self.aim.compatible([640, 480]))
        self.assertTrue(self.aim.compatible([1920, 1080]))

    def test_distinct_frames_and_unsteady_hold(self):
        self.aim.start()
        for _ in range(60):
            p, _, d = self.geometry(GRID[0])
            self.aim.project(p, d, self.size, 2.0)
        self.assertFalse(self.aim.ready)
        for k in range(20):
            p, _, d = self.geometry(GRID[k % 2])
            self.aim.project(p, d, self.size, 3 + k * 0.02)
        self.assertFalse(self.aim.ready)
        self.aim.save()
        self.assertEqual(len(self.aim.samples), 0)

    def test_repeat_and_cancel(self):
        self.aim.start()
        for idx, target in enumerate(TARGETS[:10]):
            p, _, d = self.geometry(target)
            for k in range(12):
                self.aim.project(p, d, self.size, idx + k * 0.03)
            self.aim.save()
        self.assertEqual(len(self.aim.errors), 1)
        self.aim.undo()
        self.assertFalse(self.aim.errors)
        self.assertEqual(len(self.aim.samples), 9)
        self.aim.undo()
        self.assertIsNone(self.aim.candidate)
        self.aim.start()
        self.assertIsNone(self.aim.samples)
        self.assertFalse(self.aim.path.exists())

    def test_tremor_spike_and_step(self):
        self.calibrate()
        center = np.array([0.50, 0.50])
        outputs = []
        raw = []
        for i in range(100):
            p, _, d = self.geometry(center, 0.006)
            xy = self.aim.project(p, d, self.size, 30 + i * 0.04) / self.size
            outputs.append(xy)
            from aim import features

            raw.append(np.r_[features(p, d, self.size), 1] @ self.aim.matrix)
        self.assertLess(
            np.std(outputs, axis=0).mean(), np.std(raw, axis=0).mean() * 0.8
        )
        p, _, d = self.geometry(np.array([0.85, 0.22]))
        spike = self.aim.project(p, d, self.size, 34) / self.size
        self.assertLess(np.linalg.norm(spike - center), 0.04)
        for i in range(1, 4):
            xy = self.aim.project(p, d, self.size, 34 + i * 0.04) / self.size
        self.assertLess(np.linalg.norm(xy - [0.85, 0.22]), 0.03)

    def test_object_does_not_change_position(self):
        self.calibrate()
        ui = Console(SimpleNamespace())
        ui.aim = self.aim
        p, s, d = self.geometry(np.array([0.5, 0.5]))
        hands = HandFrames()
        hands.append((p, s, (False, True, False, False, False)))
        xyz = np.zeros((21, 3))
        xyz[5:9] = np.arange(4)[:, None] * d
        hands.world = {0: xyz}
        im = np.zeros((720, 1280, 3), np.uint8)
        with patch("pointing.ring") as ring:
            for index in range(2):
                if index:
                    ui.scene.visible = [Item(1, (630, 340, 800, 550), "mug", 0.89, 1)]
                ui.point(im, hands, hands.world, 40 + index * 0.04)
            self.assertEqual(ring.call_count, 2)
            a, b = ring.call_args_list
            self.assertTrue(np.allclose(a.args[1], b.args[1]))

    def test_ui_calibration(self):
        ui = Console(SimpleNamespace())
        ui.aim = self.aim
        ui.key(ord("p"))
        im = np.zeros((720, 1280, 3), np.uint8)
        for i, target in enumerate(TARGETS):
            p, s, d = self.geometry(target)
            hands = HandFrames()
            hands.append((p, s, (False, True, False, False, False)))
            xyz = np.zeros((21, 3))
            xyz[5:9] = np.arange(4)[:, None] * d
            hands.world = {0: xyz}
            for k in range(10):
                t = i + k * 0.04
                ui.draw(im, {"hands": hands, "hand_stamp": t}, "", 30, t, t)
            ui.key(32)
        self.assertTrue(ui.aim_only)
        self.assertIn("Calibrated", ui.message)
