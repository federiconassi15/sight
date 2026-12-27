import tempfile
import unittest
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

import pointing as pt
from console import Console
from people import Gallery
from runtime import pull
from scene import Item, Scene, marking, specific
from test_sight import pose
from tracking import rescan


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.ui = Console(SimpleNamespace(px_cm=None, llama=False))
        self.box = Item(1, (100, 100, 400, 400), "monitor", 0.86, 1)
        self.frame = np.zeros((480, 640, 3), np.uint8)

    def test_toggles(self):
        for i, k in enumerate(b"123456789"):
            flags = self.ui.flags.copy()
            self.ui.key(k)
            flags[i] = not flags[i]
            self.assertEqual(flags, self.ui.flags)

    def test_regions(self):
        for xy, name in [
            ([200, 250], "middle"),
            ([110, 101], "top left"),
            ([360, 380], "bottom right"),
        ]:
            self.assertEqual(pt.region(self.box.box, np.array(xy)), name)

    def test_lens(self):
        p, s = pose(1)
        p += np.array([250, 50])
        p[8] = [250, 250]
        q = np.zeros((21, 3))
        q[8, 2] = -1
        self.assertTrue(np.allclose(pt.ray(q), [0, 0, -1]))
        self.ui.aim.matrix = None
        self.ui.scene.visible = [self.box]
        self.ui.point(
            self.frame, [(p, s, (False, True, False, False, False))], {0: q}, 1
        )
        self.assertIs(self.ui.focus, self.box)
        self.assertTrue(self.frame[250, 250].any())

    def test_mask(self):
        self.box.mask = np.ones((100, 100), bool)
        self.box.mask[:, 50:] = False
        pt.ring(self.frame, [248, 250], self.box)
        self.assertTrue(self.frame[250, 245].any())
        self.assertFalse(self.frame[250, 260].any())
        self.assertIsNone(pt.target([self.box], [300, 250]))

    def test_side(self):
        obj, pos = pt.side_hit(
            [self.box], np.array([0, 250]), np.array([1.0, 0.0, 0.0])
        )
        self.assertIs(obj, self.box)
        self.assertEqual(pt.region(obj.box, pos), "middle")

    def test_calibration(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calibration.npy"
            aim = pt.Aim(path)
            aim.start()
            for pt2 in pt.TARGETS:
                aim.sample = pt2 * [-1, 1] + [1, 0]
                aim.save()
            self.assertTrue(
                np.allclose([0.9, 0.45, 1] @ pt.Aim(path).matrix, [0.1, 0.45])
            )
            aim.start()
            for _ in range(5):
                aim.sample = np.zeros(2)
                result = aim.save()
            self.assertIn("retry", result)

    def test_holding(self):
        p, _s = pose(0)
        p += np.array([200, 75])
        self.assertIs(pt.holding([self.box], p, (False,) * 5), self.box)
        self.assertIsNone(pt.holding([self.box], p + 500, (False,) * 5))
        self.assertIsNone(pt.holding([self.box], p, (True,) * 5))

    def test_gallery(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "faces.npy"
            g = Gallery(path)
            a, b, c = np.eye(3)
            g.enroll(a)
            g.enroll(b)
            g = Gallery(path)
            self.assertEqual(g.match(b), "Person 2")
            self.assertEqual(g.match(c), "Unknown")
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            g.clear()
            self.assertFalse(path.exists())

    def test_markings(self):
        self.assertEqual(marking("Logitech Webcam C920"), "Logitech C920")
        self.assertEqual(marking("unknown 101"), "")

    def test_evidence(self):
        ans = {"kind": "webcam", "brand": "Logitech", "model": "C920"}
        self.assertEqual(specific(ans, "Logitech"), "Logitech webcam")
        self.assertEqual(specific(ans, "Logitech C920"), "Logitech C920 webcam")
        self.assertEqual(specific(ans, ""), "webcam")

    def test_rescan(self):
        result = rescan(
            self.frame,
            (200, 200, 280, 280),
            lambda _: [((32, 32, 112, 112), "mouse", 0.82)],
            [((200, 200, 280, 280), "gadget", 0.9)],
        )
        self.assertEqual(result, [((200, 200, 280, 280), "mouse", 0.82)])

    def test_votes(self):
        scene = Scene()
        for i, label in enumerate(["mouse", "mouse", "firecracker"]):
            result = scene.update([((10, 20, 90, 120), label, 0.7)], 1 + i * 0.08)
        self.assertEqual(result[0].name, "mouse")
        self.assertEqual(result[0].id, 1)

    def test_button(self):
        self.ui.frame = self.frame
        with patch.object(self.ui.update, "start") as start:
            self.ui.click(cv.EVENT_LBUTTONDOWN, 580, 60)
            start.assert_not_called()
            self.ui.click(cv.EVENT_LBUTTONDOWN, 580, 60)
            start.assert_called_once()

    def test_update_guard(self):
        with patch(
            "runtime.subprocess.check_output", side_effect=["main", "", "unrelated"]
        ) as git:
            self.assertIn("origin", pull())
            self.assertEqual(git.call_count, 3)

    def test_whole_window(self):
        now = monotonic()
        ui = self.ui
        ui.flags = [True] * 9
        for job in (ui.read, ui.mask, ui.world, ui.identity, ui.depth):
            job.next = float("inf")
        data = {
            "objects": [(self.box.box, "monitor", 0.95)],
            "hands": [(*pose(1), (False, True, False, False, False))],
        }
        self.assertTrue(ui.draw(self.frame, data, "ok", 45, now, now).any())
