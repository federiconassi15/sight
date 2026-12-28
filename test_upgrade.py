"""Screen-plane pointing, foreshortened hands, sign conflicts and object tracking."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import aim
import geometry
import palms
import pointing
import targets
import vision
from scene import Item, Scene
from test_sight import pose
from tracking import SteadyBody

SIZE = np.array([1280, 720])


def unit(v):
    return v / np.linalg.norm(v)


def view(tip, target, focal=1280.0):
    """Project a rigid pointing hand and return joints as the hand model sees them."""
    d = unit(target - tip)
    x = unit(np.cross([0, 1, 0], d))
    y = np.cross(d, x)
    local = np.zeros((21, 3))
    for i, u, v, w in [
        (8, 0, 0, 0),
        (7, 0, 0, -0.022),
        (6, 0, 0, -0.045),
        (5, 0, 0, -0.085),
        (9, 0.022, 0.005, -0.083),
        (13, 0.042, 0.01, -0.08),
        (17, 0.06, 0.02, -0.073),
        (0, 0.03, 0.05, -0.16),
        (1, 0, 0.045, -0.14),
    ]:
        local[i] = u * x + v * y + w * d
    points = tip + local
    pixels = points[:, :2] / points[:, 2:] * focal + SIZE / 2
    # The landmark network reports directions relative to the line of sight.
    z = unit(points[9])
    axis = np.array([-z[1], z[0], 0])

    def seen(v):
        turned = np.cross(v, axis)
        return v + turned + np.cross(turned, axis) / (1 + z[2])

    return pixels, seen(local - local[0]), seen(d)


class PlaneTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.aim = aim.Aim(Path(folder.name) / "aim.npz")
        self.screen = np.array([0.03, 0.14, 0.02, 0.45, 0.26, 0.1, 0.05, 0.03, -0.04])

    def spot(self, uv, screen):
        x, y, z, w, h, pitch, yaw = screen[:7]
        cp, sp, cy, sy = np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
        right = -np.array([cy, 0, -sy])
        down = np.array([sy * sp, cp, cy * sp])
        return (
            np.array([x, y, z]) + (uv[0] - 0.5) * w * right + (uv[1] - 0.5) * h * down
        )

    def project(self, uv, tip, stamp):
        p, xyz, d = view(tip, self.spot(uv, self.screen))
        metric = geometry.metric_ray(p, xyz, d, SIZE)
        return self.aim.project(p, d, SIZE, stamp, metric=metric) / SIZE

    def test_metric_ray_recovers_off_axis_geometry(self):
        tip = np.array([0.18, 0.12, 0.5])
        target = np.array([-0.1, 0.2, 0.0])
        p, xyz, d = view(tip, target)
        found, ray = geometry.metric_ray(p, xyz, d, SIZE)
        np.testing.assert_allclose(found, tip, atol=0.03)
        self.assertGreater(ray @ unit(target - tip), 0.999)

    def test_top_camera_without_calibration(self):
        prior = geometry.screen_prior()
        for uv in ([0.5, 0.5], [0.2, 0.8], [0.8, 0.2]):
            spot = self.spot(uv, np.r_[prior])
            tip = np.array([0.02, 0.12, 0.5])
            np.testing.assert_allclose(
                geometry.cast(prior, tip, spot - tip)[0], uv, atol=1e-6
            )

    def test_calibration_survives_a_new_seat(self):
        self.aim.start()
        for i, uv in enumerate(aim.TARGETS):
            for k in range(12):
                self.project(uv, np.array([0.04, 0.13, 0.5]), i + 0.03 * k)
            message = self.aim.save()
        self.assertIn("screen plane", message)
        saved = aim.Aim(self.aim.path)
        np.testing.assert_array_equal(saved.screen, self.aim.screen)
        self.aim = saved
        for i, move in enumerate(([0, 0, 0], [0.09, 0.02, 0.1], [-0.08, 0, -0.06])):
            for j, uv in enumerate(([0.3, 0.3], [0.7, 0.75])):
                hit = self.project(
                    uv, np.array([0.04, 0.13, 0.5]) + move, 50 + 3 * i + j
                )
                self.assertLess(np.linalg.norm(hit - uv), 0.07)

    def test_shaky_but_centered_hold(self):
        rng = np.random.default_rng(3)
        p, _ = pose(1)
        p += SIZE / 2
        self.aim.start()
        for k in range(28):
            d = unit(np.r_[rng.normal(0, 0.08, 2), -1])
            self.aim.project(p, d, SIZE, 1 + 0.034 * k)
        self.assertTrue(self.aim.ready)
        self.aim.reset()
        for k in range(28):
            self.aim.project(p, unit(np.array([0.03 * k, 0, -1])), SIZE, 5 + 0.034 * k)
        self.assertFalse(self.aim.ready)


class HandTests(unittest.TestCase):
    def test_counted_fingers_veto_pointing(self):
        self.assertEqual(vision.name_sign((True,) * 5, "Pointing"), "Open")
        v = (False, True, True, False, False)
        self.assertEqual(vision.name_sign(v, "Pointing"), "V")
        self.assertEqual(vision.name_sign(None, "Pointing"), "Pointing")
        self.assertEqual(vision.name_sign((False,) * 5, "Pointing"), "Pointing")

    def test_thumb_beside_open_hand_and_folded(self):
        q = np.zeros((21, 3))
        for j, x in enumerate((0.03, 0.01, -0.01, -0.03)):
            for k in range(4):
                q[5 + 4 * j + k] = [x, 0.09 + 0.025 * k, 0]
        four = (False, True, True, True, True)
        q[1:5] = [
            [0.025, 0.02, 0],
            [0.035, 0.045, 0],
            [0.042, 0.065, 0],
            [0.05, 0.085, 0],
        ]
        self.assertTrue(vision.fused(four, q, (0, 0.0))[0])
        q[1:5] = [
            [0.02, 0.03, 0],
            [0.012, 0.045, 0],
            [0.003, 0.06, 0],
            [-0.008, 0.075, 0],
        ]
        self.assertFalse(vision.fused(four, q, (0, 0.0))[0])

    def test_foreshortened_hand_is_kept(self):
        p = np.zeros((21, 2))
        p[:, 0] = np.linspace(0, 60, 21)
        p[0], p[5], p[9], p[17] = [100, 100], [80, 95], [101, 96], [130, 98]
        p += 100
        model = SimpleNamespace(refined=p, confidence=0.97, label=(0, 0.0))

        class World:
            refined, confidence, label = model.refined, 0.97, (0, 0.0)

            def __call__(self, *_):
                return np.zeros((21, 3))

        tracker = palms.Palms.__new__(palms.Palms)
        tracker.last, tracker.refreshed, tracker.stamp = [], -1, -1
        tracker.good = []
        tracker.tile = tracker.next_tile = 0
        tracker.detect = lambda frame: [np.zeros((7, 2))]
        self.assertEqual(len(tracker.run(np.zeros((300, 300, 3)), World())), 1)

    def test_models_retry_after_a_failure(self):
        pause = vision.Backoff()
        with patch("vision.monotonic", return_value=10.0) as clock:
            pause.fail("Test model", "error")
            self.assertTrue(pause.active)
            clock.return_value = 12.1
            self.assertFalse(pause.active)

    def test_backup_search_is_rare_with_one_hand(self):
        calls = []
        p, s = pose(1)

        class Backup:
            def __call__(self, frame):
                calls.append(1)
                return []

        h = vision.HandPipeline(Backup(), False)
        h.model = SimpleNamespace(label=(0, 0))
        h.palms = SimpleNamespace(last=[], run=lambda *_: [(p + 200, s, None, (0, 0))])
        frame = np.zeros((480, 640, 3), np.uint8)
        with (
            patch("pathlib.Path.is_file", return_value=True),
            patch("vision.monotonic") as clock,
        ):
            for k in range(60):
                clock.return_value = 100 + k / 30
                h(frame)
        self.assertLessEqual(len(calls), 2)


class ObjectTests(unittest.TestCase):
    def test_dining_table_is_background(self):
        item = Item(1, (100, 100, 300, 300), "dining table", 0.9, 1)
        self.assertFalse(pointing.eligible(item, (640, 480)))

    def test_everyday_name_wins_and_weak_boxes_stay_weak(self):
        box = (10, 10, 100, 100)
        far = (200, 200, 300, 300)
        rows = targets.combine(
            [(box, "conch", 0.9), (far, "stapler", 0.6)],
            [(box, "apple", 0.5, None), (far, "mouse", 0.2, None)],
        )
        self.assertEqual([r[1] for r in rows], ["apple", "stapler"])

    def test_weak_boxes_only_continue_tracks(self):
        scene = Scene()
        box = (10, 10, 100, 100)
        self.assertFalse(scene.update([(box, "cup", 0.2)], 1))
        first = scene.update([(box, "cup", 0.8)], 1.1)[0]
        self.assertIs(scene.update([(box, "cup", 0.2)], 1.2)[0], first)

    def test_fast_object_keeps_id_and_bridges_a_miss(self):
        scene = Scene()
        for k, x in enumerate((0, 40, 110, 180, 250)):
            seen = scene.update([((x, 50, x + 60, 110), "cup", 0.8)], 1 + 0.1 * k)
            self.assertEqual(seen[0].id, 1)
        self.assertEqual(len(scene.update([], 1.5)), 1)
        self.assertFalse(scene.update([], 2.0))

    def test_neighbours_do_not_swap(self):
        scene = Scene()
        a, b = (0, 0, 100, 100), (60, 0, 160, 100)
        scene.update([(a, "cup", 0.8), (b, "cup", 0.8)], 1)
        out = scene.update(
            [((55, 0, 155, 100), "cup", 0.9), ((2, 0, 102, 100), "cup", 0.8)], 1.1
        )
        self.assertEqual([o.id for o in out], [2, 1])


class BodyTests(unittest.TestCase):
    def test_smoothing_reduces_noise_and_follows(self):
        rng = np.random.default_rng(1)
        base = np.random.default_rng(2).uniform(100, 400, (133, 2))
        s = np.ones(133)
        frames = [base + rng.normal(0, 3, base.shape) for _ in range(40)]
        frames += [base + 200] * 12
        source = iter(frames)
        body = SteadyBody(lambda _: [(next(source), s)])
        with patch("tracking.monotonic", side_effect=[1 + k / 30 for k in range(52)]):
            out = np.array([body(None)[0][0] for _ in range(52)])
        self.assertLess(
            out[10:40].std(0).mean(), np.array(frames[10:40]).std(0).mean() * 0.8
        )
        np.testing.assert_allclose(out[-1], base + 200, atol=3)

    def test_two_people_can_swap_detector_order(self):
        s = np.ones(133)
        a = np.random.default_rng(2).uniform(0, 200, (133, 2))
        order = iter([[(a, s), (a + 400, s)], [(a + 401, s), (a + 1, s)]])
        body = SteadyBody(lambda _: next(order))
        with patch("tracking.monotonic", side_effect=[1, 1.05]):
            body(None)
            first, second = body(None)
        self.assertLess(np.abs(first[0] - a - 400).max(), 1.5)
        self.assertLess(np.abs(second[0] - a).max(), 1.5)


if __name__ == "__main__":
    unittest.main()
