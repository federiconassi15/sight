"""Offline checks for the finger reader and its memory over a few frames."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import digits
import extras
import fingers
import palms
import vision
from test_sight import pose

ONE = np.array([-5.0, 5, -5, -5, -5])
FOUR = np.array([-5.0, 5, 5, 5, 5])
STEP = 1 / 24


def track():
    return digits.Track(1, np.zeros((21, 2)), 0)


class FingerTests(unittest.TestCase):
    def test_network(self):
        net = fingers.Fingers()
        rng = np.random.default_rng(0)
        joints = rng.normal(size=63), 0.9, 0.8, rng.normal(size=63)
        for tensor in (
            rng.integers(0, 255, (1, 224, 224, 3), np.uint8),
            rng.uniform(0, 1, (1, 224, 224, 3)).astype(np.float32),
        ):
            for known in (joints, None):
                odds = net(fingers.view(tensor, known))
                self.assertEqual(odds.shape, (6,))
                self.assertTrue(np.isfinite(odds).all())
        self.assertLess(fingers.FILE.stat().st_size, 5_000_000)

    def test_pixel_and_float_crops_agree(self):
        crop = np.random.default_rng(1).integers(0, 255, (1, 224, 224, 3), np.uint8)
        real = crop[:, :, :, ::-1].astype(np.float32) / 255
        a, b = fingers.view(crop)[0], fingers.view(real)[0]
        self.assertLessEqual(np.abs(a.astype(int) - b).max(), 1)

    def test_one_wrong_frame_changes_nothing(self):
        t = track()
        for k in range(12):
            value = t.read(FOUR if k == 6 else ONE, 1 + k * STEP)
            self.assertEqual(value, (False, True, False, False, False))

    def test_real_change_is_quick_and_skips_half_ways(self):
        t = track()
        for k in range(12):
            t.read(ONE, 1 + k * STEP)
        # Each finger opens with a different certainty.
        shown = [
            t.read(np.array([-5.0, 5, 5, 3.4, 2.8]), 1.5 + k * STEP) for k in range(6)
        ]
        self.assertEqual({sum(v) for v in shown}, {1, 4})
        self.assertEqual(sum(shown[4]), 4)

    def test_unsure_frames_keep_the_reading(self):
        t = track()
        t.read(ONE, 1)
        for k in range(1, 12):
            self.assertEqual(sum(t.read(np.full(5, 0.1), 1 + k * STEP)), 1)
        self.assertEqual(sum(t.read(None, 1.6)), 1)
        self.assertIsNone(t.read(None, 2.5))

    def test_hand_uses_reader_and_falls_back(self):
        p, s = pose(1)
        xyz = np.column_stack([p, np.zeros(21)]) / 1000
        ray = np.array([0, -1.0, 0])
        extra = ray, np.array([0.9, 0.1, 0.1, 0.1]), FOUR
        hands = vision.Hands().update([(p, s)], [(xyz, (0, 0.0), extra)])
        self.assertEqual(vision.total(hands), 4)
        extra = ray, extra[1], None
        hands = vision.Hands().update([(p, s)], [(xyz, (0, 0.0), extra)])
        self.assertEqual(vision.total(hands), 1)

    def test_broken_reader_is_not_fatal(self):
        def broken(seen):
            raise RuntimeError("test")

        pipeline = vision.HandPipeline(lambda f: [], False)
        pipeline.model = SimpleNamespace(fingers=broken)
        extra = None, None, "crop"
        for _ in range(2):
            result = pipeline.read((None, (0, 0.0), extra))
            self.assertEqual(result[2], (None, None, None))

    def test_missing_file(self):
        world = extras.World.__new__(extras.World)
        with (
            patch.object(fingers, "FILE", Path("missing.onnx")),
            patch.object(
                fingers.Fingers.__init__, "__defaults__", (Path("missing.onnx"),)
            ),
            patch("extras.session"),
        ):
            world.__init__()
        self.assertIsNone(world.fingers)
        self.assertIsNone(world.picture(np.zeros((9, 9, 3), np.uint8), pose(1)[0]))

    def test_second_model_places_a_hand_at_the_arm(self):
        p, _ = pose(5)
        p = p * 0.4 + [300, 200]
        boxes = []

        def joints(frame, bboxes):
            boxes.append(bboxes[0])
            return p[None], np.full((1, 21), 0.5)

        search = palms.Palms.__new__(palms.Palms)
        search.pose = joints
        q, _ = search.second(None, p.mean(0), 80, 2)
        np.testing.assert_allclose(q, p)
        self.assertEqual(len(boxes), 2)
        low, high = np.array(boxes[1]).reshape(2, 2)
        self.assertTrue((low < p.min(0)).all() and (high > p.max(0)).all())

    def hand(self, *reach):
        """Straight fingers side by side, by their length in palms."""
        p = np.zeros((21, 2))
        for k, length in enumerate(reach):
            x = 30 * k - 45
            p[5 + 4 * k : 9 + 4 * k] = [
                (x, -100 - 100 * length * j / 3) for j in range(4)
            ]
        p[1:5] = [(-60, -20 * j) for j in range(1, 5)]
        return p

    def test_the_finger_that_stands_out_points(self):
        sure = np.ones(21)
        half_curled = digits.ahead(self.hand(1, 0.4, 0.4, 0.4), sure)
        self.assertGreater(half_curled, digits.STANDS_OUT)
        for other in ((0.95, 1, 0.95, 0.8), (1, 1.1, 0.2, 0.2), (0.2, 0.2, 0.2, 0.2)):
            got = digits.ahead(self.hand(*other), sure)
            self.assertLess(got, digits.STANDS_OUT, other)
        self.assertEqual(digits.ahead(self.hand(1, 0.4, 0.4, 0.4), 0 * sure), 0)

    def shown(self, *odds):
        p, s = pose(4)
        xyz = np.column_stack([p, np.zeros(21)]) / 1000
        extra = np.array([0, -1.0, 0]), np.array([0.5, 0.5, 0.5, 0.5]), np.array(odds)
        return vision.Hands().update([(p, s)], [(xyz, (0, 0.0), extra)])

    def test_a_finger_toward_the_camera_points(self):
        unsure = 0.1, 0.6, 0.3, 0.1, 0.1
        with patch.object(digits, "ahead", return_value=0.0):
            self.assertEqual(self.shown(*unsure, 2.5).signs, ["Pointing"])
            self.assertNotEqual(self.shown(*unsure, -1.0).signs, ["Pointing"])
        # Seen in full length and not longer than the others.
        with patch.object(digits, "ahead", return_value=-0.1):
            self.assertNotEqual(self.shown(*unsure, 2.5).signs, ["Pointing"])

    def test_an_open_hand_at_a_stretched_arm(self):
        with patch.object(vision, "reaching", return_value=True):
            self.assertNotEqual(self.shown(3, 4, 4, 4, 4, -3.5).signs, ["Pointing"])
            # Many people point with a hand that is almost open.
            self.assertEqual(self.shown(3, 2, 1, 2, 2, -1.5).signs, ["Pointing"])

    def test_joints_and_picture_decide_together(self):
        both = digits.together(np.array([0.9, 0.1, 0.1, 0.1]), np.array([4, -4, -4, 4]))
        self.assertGreater(both[0], 0.9)
        self.assertLess(both[1], 0.1)
        self.assertTrue(0.3 < both[3] < 0.7)
        alone = digits.together(None, np.array([4, -4, -4, -4]))
        self.assertGreater(alone[0], 0.9)


if __name__ == "__main__":
    unittest.main()
