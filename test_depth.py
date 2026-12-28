"""Pointing at real objects with depth, trained 3D correction and steady fists."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import depth
import digits
import hand3d
from console import Console
from extras import World
from palms import palm_span, same_hand
from scene import Item
from test_sight import pose
from vision import HandFrames

SIZE = np.array([1280, 720])


def item(index, center, z, half=0.15):
    """An object of known size placed in camera meters."""
    x, y = np.array(center) / z * 1280 + SIZE / 2
    r = half / z * 1280
    o = Item(index, tuple(map(int, (x - r, y - r, x + r, y + r))), "cup", 0.9, 1)
    o.votes.extend([("cup", 0.9)] * 3)
    o.depth = z
    return o


class RoomTests(unittest.TestCase):
    def test_sideways_finger_ignores_far_object_behind_it(self):
        tip = np.array([-0.1, 0.0, 0.4])
        sideways = np.array([1.0, 0.0, 0.0])
        # In the flat picture the finger points exactly at this object 5 m away.
        far = item(1, (0.6, 0.0), 5.0)
        self.assertEqual(depth.hit([far], tip, sideways, SIZE), (None, None))
        near = item(2, (0.15, 0.0), 0.42, 0.05)
        self.assertIs(depth.hit([far, near], tip, sideways, SIZE)[0], near)

    def test_finger_into_the_room_reaches_far_object(self):
        tip = np.array([-0.1, 0.0, 0.4])
        far, other = item(1, (0.6, 0.0), 5.0), item(2, (-1.5, 0.0), 4.0)
        ray = np.array([0.6, 0.0, 5.0]) - tip
        found, spot = depth.hit([other, far], tip, ray, SIZE)
        self.assertIs(found, far)
        self.assertTrue(far.box[0] <= spot[0] <= far.box[2])
        self.assertIsNone(depth.hit([far], tip, -ray, SIZE)[0])

    def test_unknown_distance_is_never_guessed(self):
        o = item(1, (0.6, 0.0), 5.0)
        o.depth = None
        ray = np.array([0.7, 0.0, 4.6])
        self.assertIsNone(depth.hit([o], np.array([-0.1, 0, 0.4]), ray, SIZE)[0])

    def test_measure_uses_object_pixels(self):
        room = np.full((384, 384), 4.0, np.float32)
        room[192:, :] = 1.5
        o = Item(1, (400, 200, 600, 600), "cup", 0.9, 1)
        o.mask = np.zeros((100, 100), bool)
        o.mask[50:] = True
        depth.measure(room, [o], SIZE)
        self.assertAlmostEqual(o.depth, 1.5, places=2)

    def test_screen_or_room(self):
        middle = np.array([0.5, 0.5])
        self.assertTrue(depth.on_screen(np.array([0.1, 0, -1.0]), middle))
        self.assertFalse(depth.on_screen(np.array([1.0, 0, -0.1]), middle))
        self.assertFalse(depth.on_screen(np.array([0.1, 0, -1.0]), middle + 2))

    def test_console_never_selects_far_object_for_sideways_finger(self):
        ui = Console(SimpleNamespace())
        p, s = pose(1)
        q = np.column_stack([p - p[0], np.zeros(21)]) / 1000
        hands = HandFrames()
        hands.append((p, s, (False, True, False, False, False)))
        hands.world, hands.rays = {0: q}, {0: np.array([1.0, 0.0, 0.0])}
        x, y = p[8]
        o = Item(
            1, (int(x + 60), int(y - 60), int(x + 180), int(y + 60)), "cup", 0.9, 1
        )
        o.votes.extend([("cup", 0.9)] * 3)
        o.depth = 5.0
        ui.scene.visible = ui.scene.tracks = [o]
        frame = np.zeros((720, 1280, 3), np.uint8)
        for calibrated in (False, True):
            with patch.object(type(ui.aim), "compatible", return_value=calibrated):
                ui.point(frame, hands, hands.world, 1.0 + calibrated)
            self.assertIsNone(ui.focus)
            self.assertFalse(ui.on_screen)


class HandTests(unittest.TestCase):
    def test_fist_crop_keeps_room_for_the_palm(self):
        p, _ = pose(5)
        fist = p.copy()
        for k in (5, 9, 13, 17):
            fist[k + 1 : k + 4] = p[k] + (p[0] - p[k]) * 0.1
        fist[1:5] = p[5] + (p[0] - p[5]) * 0.3
        frame = np.zeros((720, 1280, 3), np.uint8)
        *_, scale = World.crop(frame, fist, pixels=True)
        self.assertLessEqual(scale * 2.19 * palm_span(fist), 224)

    def test_one_hand_is_not_counted_twice(self):
        p, _ = pose(5)
        skewed = p.copy()
        skewed[0] += [0.8 * palm_span(p), 0]
        self.assertTrue(same_hand(p, skewed))
        self.assertFalse(same_hand(p, p + [1.5 * palm_span(p), 0]))

    def test_crop_accepts_palm_detector_points(self):
        seed = np.array(
            [[0, 0], [30, -20], [0, -90], [20, -88], [40, -80], [5, -9], [9, 9]]
        )
        frame = np.zeros((720, 1280, 3), np.uint8)
        self.assertIsNotNone(World.crop(frame, seed + 300.0, initial=True))

    def test_folded_fingers_are_steadier_and_still_follow_the_hand(self):
        rng = np.random.default_rng(0)
        p, _ = pose(5)
        fist = p.copy()
        for k in (5, 9, 13, 17):
            fist[k + 1 : k + 4] = p[k] + (p[0] - p[k]) * 0.15
        track = digits.Track(1, fist.copy(), 0.0)
        seen, raw, visible = [], [], np.ones(21, bool)
        for n in range(60):
            q = fist + rng.normal(0, 3, fist.shape)
            raw.append(q)
            seen.append(track.smooth(q, visible, 1 + n / 30))
        jitter = [np.abs(np.diff(v[20:], axis=0)).mean() for v in (raw, seen)]
        self.assertLess(jitter[1], 0.4 * jitter[0])
        for n in range(60, 75):
            moved = track.smooth(fist + [150, 40], visible, 1 + n / 30)
        np.testing.assert_allclose(moved, fist + [150, 40], atol=8)

    def test_trained_correction_loads_and_returns_a_direction(self):
        net = hand3d.Hand3D()
        p, _ = pose(5)
        world = np.column_stack([p - p[0], np.zeros(21)]).astype(np.float32) / 1000
        raw = np.column_stack([p - p.mean(0) + 112, np.zeros(21)])
        ray, straight = net(raw, 0.99, 0.9, world)
        self.assertAlmostEqual(np.linalg.norm(ray), 1.0, places=5)
        self.assertEqual(straight.shape, (4,))


if __name__ == "__main__":
    unittest.main()
