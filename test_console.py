import tempfile
import unittest
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

import pointing as pt
from aim import TARGETS, Aim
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
            other = Console(self.ui.args)
            other.frame = self.frame
            self.ui.flags = [True] * 9
            other.flags = self.ui.flags.copy()
            other.click(cv.EVENT_LBUTTONDOWN, int((i + 0.5) * 640 / 9), 532)
            self.ui.key(k)
            self.assertFalse(self.ui.flags[i])
            self.assertEqual(self.ui.flags, other.flags)
            self.ui.key(k)
            self.assertTrue(self.ui.flags[i])

    def test_dependencies(self):
        self.ui.key(ord("1"))
        self.assertFalse(self.ui.flags[3])
        self.ui.key(ord("4"))
        self.assertTrue(self.ui.flags[0])

    def test_read_selection(self):
        self.ui.frame = self.frame
        self.ui.click(cv.EVENT_LBUTTONDOWN, 580, 89)
        self.assertIsNotNone(self.ui.reader.image)
        self.frame[:] = 255
        with patch.object(self.ui.reader, "start") as read:
            self.ui.click(cv.EVENT_LBUTTONDOWN, 130, 220)
            self.ui.click(cv.EVENT_LBUTTONUP, 50, 100)
            crop = read.call_args.args[0]
            self.assertEqual(crop.shape, (120, 80, 3))
            self.assertFalse(crop.any())
            self.ui.key(32)
            self.assertEqual(read.call_args.args[0].shape, self.frame.shape)
        self.ui.key(ord("o"))
        self.assertIsNone(self.ui.reader.image)

    def test_mode_negotiation(self):
        from runtime import negotiate

        class Camera:
            def __init__(self):
                self.values = {}

            def set(self, k, v):
                self.values[k] = v

            def get(self, k):
                if k == cv.CAP_PROP_FPS:
                    return 60 if self.values[cv.CAP_PROP_FRAME_WIDTH] == 960 else 24
                return self.values[k]

        cap = Camera()
        negotiate(cap, 45)
        self.assertEqual(cap.get(cv.CAP_PROP_FRAME_WIDTH), 960)

    def test_no_background_inspection(self):
        self.ui.flags[6] = True
        self.ui.scene.visible = [self.box]
        with patch.object(self.ui, "inspect") as inspect:
            self.ui.analyze(self.frame, self.frame, 1)
            inspect.assert_not_called()
        self.assertIsNone(self.ui.focus)

    def test_focus_filter(self):
        for label in ["wall", "person", "gadget", "table", "sleeve"]:
            self.box.label = label
            self.assertFalse(pt.eligible(self.box, (640, 480)))
        self.box.label = "monitor"
        self.assertTrue(pt.eligible(self.box, (640, 480)))
        other = Item(2, (110, 110, 220, 220), "cup", 0.95, 1)
        self.assertIs(pt.target([other, self.box], (160, 160), self.box), self.box)

    def test_depth_regions(self):
        from display import relative

        depth = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
        self.assertEqual(relative(depth, (0, 0, 50, 100), depth.shape), "Far")
        self.assertEqual(relative(depth, (200, 0, 255, 100), depth.shape), "Near")

    def test_hand_refinement(self):
        from vision import fused

        p, _ = pose(5)
        xyz = np.column_stack([p, np.zeros(len(p))])
        self.assertEqual(fused((False,) * 5, xyz, (2, 0.96)), (True,) * 5)
        self.assertIsNone(fused(None, xyz, (2, 0.96)))

    def test_reader_fallback(self):
        from reader import recognize

        with patch("reader.neural_text", return_value="Hello\nSight"):
            self.assertEqual(recognize(self.frame), "Hello\nSight")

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
            aim = Aim(path)
            aim.start()
            size = np.array([1280, 720])
            d = np.array([0.0, 0.0, -1.0])
            for i, pt2 in enumerate(TARGETS):
                p, _ = pose(1)
                p += size * (pt2 * [-1, 1] + [1, 0]) - p[8]
                for k in range(10):
                    aim.project(p, d, size, i + k * 0.04)
                result = aim.save()
            self.assertIn("Calibrated", result)
            loaded = Aim(path)
            p += size * [0.36, 0.06]
            self.assertTrue(
                np.allclose(
                    loaded.project(p, d, size, 20) / size, [0.1, 0.45], atol=0.004
                )
            )
            aim.start()
            for i in range(9):
                for k in range(10):
                    aim.project(p, d, size, i + k * 0.04)
                result = aim.save()
            self.assertIn("retry", result)
            self.assertTrue(np.array_equal(loaded.matrix, Aim(path).matrix))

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
        for job in (ui.read, ui.mask, ui.identity, ui.depth):
            job.next = float("inf")
        data = {
            "objects": [(self.box.box, "monitor", 0.95)],
            "hands": [(*pose(1), (False, True, False, False, False))],
        }
        self.assertTrue(ui.draw(self.frame, data, "ok", 45, now, now).any())
