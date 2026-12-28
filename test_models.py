"""Offline checks for isolated tracking, folded fingers and 3D target placement."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import acceleration
import aim
import overlay
import palms
import pointing
import scene
import vision
from console import Console
from test_sight import pose
from tracking import TrackedPose


class Models(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.frame = np.zeros((480, 640, 3), np.uint8)
        self.ui = Console(SimpleNamespace())
        self.ui.aim = aim.Aim(Path(tmp.name) / "test.npz")
        self.p, self.s = pose(1)
        self.p += [300, 160]

    def test_middle_with_hidden_thumb(self):
        p, s = pose(0)
        p[9:13] = pose(5)[0][9:13]
        s[4] = 0
        for sign in (-1, 1):
            h = vision.Hands().update([(p * sign, s)])
            self.assertEqual(len(h), 1)
            self.assertEqual(h.signs, ["Middle finger"])
            self.assertIsNone(vision.total(h))

    def test_behind_palm_depth_and_render(self):
        p, s = self.p, self.s
        p[12] = p[0] * 0.4 + p[9] * 0.3 + p[13] * 0.3
        q = np.column_stack([p, np.zeros(21)])
        q[12, 2] = 25
        self.assertTrue(palms.behind(p, q)[12])
        h = vision.Hands().update([(p, s)], [(q, (0, 0))])
        out = overlay.render(self.frame, {"hands": h}, "", None)
        x, y = np.int32(p[12])
        self.assertTrue(
            np.any((out[y - 7 : y + 7, x - 7 : x + 7] == overlay.CYAN).all(axis=2))
        )
        q[12, 2] = -25
        self.assertFalse(palms.behind(p, q)[12])

    def test_uncalibrated_ray_and_area(self):
        p, s = self.p, self.s
        q = np.zeros((21, 3))
        q[5:9] = np.arange(4)[:, None] * [0.20, -0.26, -1]
        with (
            patch("pointing.ring", wraps=pointing.ring) as ring,
            patch("pointing.arrow", wraps=pointing.arrow) as arrow,
        ):
            hands = [(p, s, vision.fingers(p))]
            self.ui.point(self.frame, hands, {0: q}, 1)
            hit = ring.call_args.args[1]
            self.assertGreater(np.linalg.norm(hit - p[8]), 60)
            np.testing.assert_allclose(arrow.call_args.args[3], hit)
            x, y = np.int32(hit)
            item = scene.Item(1, (x - 55, y - 55, x + 55, y + 55), "monitor", 0.92, 1)
            self.ui.scene.visible = [item]
            self.ui.point(self.frame, hands, {0: q}, 1.04)
            self.assertIs(self.ui.focus, item)
            self.assertEqual(pointing.region(item.box, hit), "middle")
            self.assertTrue(self.frame[y, x].any())

    def test_missing_world_never_fakes_ray(self):
        with patch("pointing.ring") as ring:
            self.ui.point(self.frame, [(self.p, self.s, vision.fingers(self.p))], {}, 1)
            ring.assert_not_called()

    def test_hand_fallback_and_second_hand(self):
        class Backup:
            def __call__(inner, frame):
                return [(self.p + 165, self.s)]

        h = vision.HandPipeline(Backup(), False)
        h.palms = SimpleNamespace(
            last=[], run=lambda *_: [(self.p, self.s, None, (0, 0))]
        )

        class Blank:
            label = (0, 0)

            def __call__(self, *args):
                return None

        h.model = Blank()
        with patch("pathlib.Path.is_file", return_value=True):
            self.assertEqual(len(h(self.frame)), 2)
            h.palms.run = lambda *_: []
            self.assertEqual(len(h(self.frame)), 1)

    def test_arm_only_false_body(self):
        points = np.zeros((133, 2))
        scores = np.full(133, 0.15)
        scores[7:11] = 0.85
        model = SimpleNamespace(
            det_model=lambda f: [[10, 10, 200, 300]],
            pose_model=lambda frame, bboxes: ([points], [scores]),
        )
        self.assertFalse(TrackedPose(model, 3)(self.frame))

    def test_palm_decode(self):
        regression = np.zeros((1, 2016, 18), np.float32)
        logits = np.full((1, 2016, 1), -10, np.float32)
        regression[0, 0, 2:4] = 30
        logits[0, 0] = 4.0
        result = palms.decode([logits, regression], 0.5, np.array([0, 2]))
        self.assertEqual(len(result), 1)
        np.testing.assert_allclose(result[0][0], [8, 4])
        self.assertEqual(acceleration.input_shape("palm"), (1, 192, 192, 3))
        self.assertEqual(acceleration.input_shape("body-pose"), (1, 3, 384, 288))

    def test_body_has_fresh_joints_without_flow(self):
        calls = []

        def joints(frame, bboxes):
            calls.append(1)
            return [np.full((133, 2), len(calls))], [np.full(133, 6.0)]

        worker = TrackedPose(
            SimpleNamespace(det_model=lambda f: [[0, 0, 300, 450]], pose_model=joints),
            3,
        )
        with patch("tracking.follow", side_effect=AssertionError):
            for i in range(3):
                data = worker(self.frame)
                self.assertEqual(data[0][0][0, 0], i + 1)
                self.assertAlmostEqual(data[0][1].max(), 1)

    def test_curved_grid(self):
        mesh = aim.GRID.copy()
        mesh[4] += [0.07, -0.04]
        for x, y in zip(mesh, aim.GRID):
            np.testing.assert_allclose(aim.warp(x, mesh), y, atol=1e-5)

    def test_product_identification(self):
        self.assertEqual(scene.marking("Logitech 1080p 30FPS C920"), "Logitech C920")
        self.assertEqual(scene.marking("HP EliteBook 640 G11"), "HP EliteBook 640 G11")
        self.assertEqual(
            scene.marking("Samsung Galaxy S24 Ultra"), "Samsung Galaxy S24 Ultra"
        )
        with (
            patch("scene.read_crop", return_value="Logitech C922"),
            patch("scene.neural_text", return_value="Logitech C920"),
        ):
            detail, text = scene.inspect_crop(
                self.frame, False, [self.frame, self.frame]
            )
            self.assertEqual(detail, "Logitech C920")
            detail, text = scene.inspect_crop(self.frame, False, [self.frame])
            self.assertNotIn("C920", detail)
            self.assertIn("Conflicting", text)
