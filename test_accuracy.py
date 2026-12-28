"""Regression cases for the live pipeline without a camera or a model download."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

import acceleration
import digits
import geometry
import products
import vision
from aim import Aim
from console import Console
from scene import Item, Scene
from sight import cadence
from test_sight import pose


class AccuracyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.frame = np.zeros((480, 640, 3), np.uint8)
        self.size = np.array([640, 480])
        self.aim = Aim(self.root / "aim.npz")
        self.aim.aspect = 640 / 480
        self.aim.error = 0.02
        self.aim.matrix = np.zeros((11, 2))
        self.aim.matrix[:2] = np.eye(2)

    def test_palm_motion_tracks_hidden_chain_then_expires(self):
        p, s = pose(1)
        t = digits.Track(1, p, 0)
        t.update(p, s, 0)
        moved = p @ np.array([[0.97, 0.35], [-0.35, 0.97]]) + [21, 6]
        damaged = moved.copy()
        damaged[6:9] = 0
        s[6:9] = 0
        q, _, mask = t.update(damaged, s, 0.05)
        np.testing.assert_allclose(q, moved, atol=1e-5)
        self.assertTrue(mask[6:9].all())
        self.assertFalse(t.update(damaged, s, 0.12)[2].any())

    def test_reject_inconsistent_palm(self):
        p, _ = pose(1)
        self.assertIsNone(digits.transport(p, p * 3, np.ones(21, bool)))
        self.assertIsNone(digits.transport(p, p, np.zeros(21, bool)))

    def test_crop_recovery_and_mismatch(self):
        p, s = pose(1)
        damaged = p.copy()
        damaged[8] = 0
        s[8] = 0.05
        q, r = digits.reconcile(damaged, s, p, 0.97)
        np.testing.assert_allclose(q, p)
        self.assertGreater(r[8], 0.32)
        self.assertIs(digits.reconcile(damaged, s, p + 100, 0.97)[0], damaged)
        self.assertIs(digits.reconcile(damaged, s, p, 0.7)[0], damaged)

    def test_duplicate_hand(self):
        p, s = pose(1)
        keep = vision.distinct([(p + 1, s * 0.6), (p, s), (p + 120, s)])
        self.assertEqual(len(keep), 2)
        self.assertIs(keep[0][0], p)

    def test_hidden_index_never_locks_or_calibrates(self):
        ui = Console(SimpleNamespace())
        ui.aim = self.aim
        h = vision.HandFrames()
        p, s = pose(1)
        h.append((p + 220, s, vision.fingers(p)))
        h.hidden.append(np.arange(21) == 8)
        ui.point(self.frame, h, {0: np.column_stack([p, np.zeros(21)])}, 1)
        self.assertFalse(ui.aiming)
        self.assertIsNone(ui.aim.cursor)

    def test_hand_stays_counted_while_occluded(self):
        model = vision.Hands()
        p, s = pose(2)
        with patch("vision.monotonic", side_effect=[1, 1.04, 1.18]):
            model.update([(p, s)])
            s[12] = 0
            h = model.update([(p, s)])
            self.assertTrue(h.hidden[0][12])
            self.assertEqual(vision.total(h), 2)
            self.assertLess(h.confidence[0][2], 0.4)
            self.assertIsNone(vision.total(model.update([(p, s)])))

    def test_local_feedback_and_reload(self):
        self.aim.size = self.size
        self.aim.cursor = np.array([0.15, 0.15])
        self.aim.correct(np.array([0.20, 0.15]) * self.size)
        saved = Aim(self.aim.path)
        self.assertGreater(saved.adjustment(np.array([0.15, 0.15]))[0], 0.02)
        self.assertLess(saved.adjustment(np.array([0.85, 0.85]))[0], 1e-6)

    def test_interactive_unseen_checks_do_not_train(self):
        ui = Console(SimpleNamespace())
        ui.frame = self.frame
        ui.aim = self.aim
        ui.key(ord("0"))
        self.assertTrue(ui.aim.testing)
        for i, t in enumerate(self.aim.targets):
            p, s = pose(1)
            p += t * self.size - p[8]
            xyz = np.zeros((21, 3))
            xyz[5:9, 2] = -np.arange(4)
            for k in range(10):
                ui.hand_stamp = 1 + i + 0.03 * k
                ui.point(
                    self.frame, [(p, s, vision.fingers(p))], {0: xyz}, ui.hand_stamp
                )
            ui.key(32)
        self.assertIn("worst 0.0 px", ui.message)
        self.assertFalse(self.aim.path.exists())
        self.assertIsNone(self.aim.samples)

    def test_physical_screen_uses_intrinsics(self):
        p, _ = pose(1)
        p[8] = [360, 180]
        lens = (np.array([[400, 0, 320], [0, 400, 180], [0, 0, 1]]), None, self.size)
        dims = [500, 300, 0, 0, 500]
        np.testing.assert_allclose(
            geometry.screen_ray(p, np.array([0, 0, -1]), self.size, dims, lens),
            [0.4, 0.5],
        )
        self.assertIsNone(
            geometry.screen_ray(p, np.array([0, 0, 1]), self.size, dims, lens)
        )

    def test_arm_without_eye(self):
        p, s = pose(1)
        s[1] = 0
        signals, confidence = geometry.cues(
            p, (0, 0, p, s), self.size, "left", partial=True
        )
        self.assertTrue(np.isnan(signals[:2]).all())
        self.assertTrue(np.isfinite(signals[2:8]).all())
        self.assertGreater(confidence, 0.18)

    def test_double_pinch(self):
        p, s = pose(1)
        track = digits.Track(1, p, 0)
        for k, closed in enumerate([False, True, False, True]):
            q = p.copy()
            if closed:
                q[4] = q[8]
            track.update(q, s, k * 0.09)
        self.assertEqual(track.motion(100), "Double pinch")

    def test_lock_requires_same_hand_and_real_time(self):
        ui = Console(SimpleNamespace())
        o = Item(1, (20, 20, 80, 80), "mug", 0.85, 1)
        ui.last_target = o
        ui.last_target_time = 1
        ui.scene.visible = ui.scene.tracks = [o]
        ui.target_uid = 3
        p, s = pose(0)
        p[4] = p[8]
        for uid, t in [(4, 1.02), (4, 1.18), (3, 1.20), (3, 1.20), (3, 1.35)]:
            ui.hand_ids = [uid]
            ui.hand_stamp = t
            ui.point(self.frame, [(p, s, vision.fingers(p))], {}, t)
            self.assertIs(ui.pin, o if t > 1.3 else None)

    def test_mapped_buffer_equivalence(self):
        im = np.random.default_rng(42).integers(0, 256, (150, 240, 3), np.uint8)
        a = acceleration.letterbox(im, 320)[0]
        dest = np.empty_like(a)
        b = acceleration.letterbox(im, 320, dest)[0]
        self.assertIs(dest, b)
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_camera_cadence_keeps_hands_first(self):
        args = SimpleNamespace(fps=45, aiming=True, hand_latency=0.08, hot=True)
        self.assertAlmostEqual(cadence("hands", args), 1 / 45)
        self.assertGreater(cadence("objects", args), cadence("body", args))

    def test_verified_code_and_conflict(self):
        cat = products.Catalog(path=self.root)
        with (
            patch.object(products, "ROOT", self.root),
            patch.object(products, "codes", return_value={"abc"}),
        ):
            cat.save(self.frame, "first", (0, 0, 100, 100))
            self.assertEqual(cat.match(self.frame), "first")
            cat.save(self.frame, "other", (0, 0, 100, 100))
            self.assertEqual(cat.match(self.frame), "")

    def test_logo_abstains(self):
        scores = np.zeros((2, len(products.BRANDS) + 6))
        scores[:, 0] = 0.33
        self.assertEqual(products.consensus(scores), "Logitech")
        scores[0, 1] = 0.32
        self.assertFalse(products.consensus(scores))
        scores[:, -1] = 0.45
        self.assertFalse(products.consensus(scores))

    def test_stale_mask_expires(self):
        scene = Scene()
        row = ((10, 20, 100, 130), "cup", 0.9)
        o = scene.update([row], 1)[0]
        o.mask = np.ones((10, 10), bool)
        o.scanned = 1
        scene.update([((40, 20, 130, 130), "cup", 0.9)], 1.2)
        self.assertIsNone(o.mask)

    def test_actual_button_restart_signal(self):
        ui = Console(SimpleNamespace())
        ui.frame = self.frame
        with patch(
            "runtime.subprocess.check_output",
            side_effect=[
                "main",
                "",
                "https://github.com/federiconassi15/sight.git",
                "old",
                "",
                "new",
            ],
        ) as call:
            for _ in range(2):
                ui.click(cv.EVENT_LBUTTONDOWN, 580, 60)
            ui.update.thread.join(1)
            self.assertEqual(ui.update.result[1], "restart")
            self.assertEqual(
                call.call_args_list[4].args[0],
                ["git", "pull", "--ff-only", "origin", "main"],
            )
