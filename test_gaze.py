"""What people look at helps to tell what they point at."""

import unittest
from types import SimpleNamespace as N
from unittest.mock import patch

import numpy as np

import depth
import gaze
import palms
import vision
from console import Console
from scene import Item

SIZE = np.array([1280, 720])
CUP = Item(0, (900, 300, 1000, 400), "cup", 0.9, 0)
BOOK = Item(1, (300, 300, 400, 400), "book", 0.9, 0)


def heat(x, y):
    grid = np.zeros((64, 64))
    grid[int(y / 720 * 64), int(x / 1280 * 64)] = 0.5
    return grid


def body(raised=False, shift=0):
    p, s = np.zeros((133, 2)), np.full(133, 0.9)
    p[:5] = [(600, 200), (610, 190), (590, 190), (625, 195), (575, 195)]
    p[5:7], p[11:13] = [(680, 300), (520, 300)], [(650, 560), (550, 560)]
    p[7:9] = [(700, 420), (500, 420)]
    p[9:11] = [(800, 300) if raised else (700, 560), (500, 560)]
    p[91:112] = p[9] + np.random.default_rng(0).uniform(0, 40, (21, 2))
    return p + [shift, 0], s


class GazeTests(unittest.TestCase):
    def test_the_thing_looked_at_becomes_likelier(self):
        more, none = gaze.favor([CUP, BOOK], (heat(950, 350), 1.0), SIZE)
        self.assertGreater(more[0], 5 * none)
        self.assertLess(more[1], none)

    def test_eyes_on_the_screen_or_an_old_look_change_nothing(self):
        for look, age in ((0.0, 0), (1.0, 60)):
            more, none = gaze.favor([CUP, BOOK], (heat(950, 350), look), SIZE, age)
            np.testing.assert_allclose([*more, none], 1, atol=1e-3)

    def test_the_look_decides_between_neighbors(self):
        spots = np.full((9, 2), np.nan)
        fits = {0: (0.0, 0.3, 0.0), 1: (0.0, 0.3, 0.0)}
        for item, spot in ((CUP, (950, 350)), (BOOK, (350, 350))):
            got, _ = depth.Sight3D().update(
                1.0, [CUP, BOOK], spots, SIZE, None, fits, (heat(*spot), 1.0, 0.0)
            )
            self.assertIs(got, item)

    def test_the_look_belongs_to_the_one_who_points(self):
        looks = [
            (np.array([200.0, 200.0]), "left", 1),
            (np.array([900, 200]), "right", 1),
        ]
        hand = np.array([700.0, 400.0])
        self.assertEqual(
            gaze.of(looks, np.array([210.0, 205.0]), hand, SIZE)[0], "left"
        )
        self.assertEqual(gaze.of(looks, None, hand, SIZE)[0], "right")
        self.assertIsNone(gaze.of(looks, np.array([550.0, 600.0]), hand, SIZE))
        self.assertIsNone(gaze.of([], None, hand, SIZE))

    def test_whoever_raises_an_arm_comes_first(self):
        first, second = gaze.people([body(), body(True, 400)])
        self.assertGreater(first[0][0], second[0][0])
        self.assertEqual(gaze.people([(np.zeros((133, 2)), np.zeros(133))]), [])

    def test_it_only_runs_while_somebody_points(self):
        args = N(people=(10.0, [(np.array([600.0, 200.0]), 50.0)]))
        ui = Console(args)
        ui.gaze = N(available=True, rest=1.0)
        frame = np.zeros((720, 1280, 3), np.uint8)
        with patch.object(ui.watch, "start") as start:
            ui.follow_eyes(frame, 10.1)
            start.assert_not_called()
            ui.aiming = True
            ui.follow_eyes(frame, 10.1)
            start.assert_called_once()
            ui.follow_eyes(frame, 12.0)
            start.assert_called_once()
        ui.watch.result = (10.0, ["look"])
        ui.follow_eyes(frame, 12.0)
        self.assertEqual(args.gaze, (10.0, ["look"]))


class BodyHandTests(unittest.TestCase):
    def test_a_hand_seen_by_the_body_model_comes_with_its_arm(self):
        arms = vision.forearms([body(True)])
        joints, scores = arms[0][7]
        self.assertEqual(joints.shape, (21, 2))
        self.assertGreater(scores.mean(), vision.SEEN_HAND)
        p, s = body(True)
        s[91:] = 0.2
        self.assertIsNone(vision.forearms([(p, s)])[0][7])

    def test_it_is_used_when_nothing_else_finds_the_hand(self):
        search = palms.Palms.__new__(palms.Palms)
        search.pose = None
        world = N(picture=lambda *_: None)
        arm = vision.forearms([body(True)])[0]
        joints = np.zeros((21, 2)) + arm[0]
        joints[[5, 9, 13, 17]] += [(30, -30), (40, -10), (40, 10), (30, 30)]
        found = []
        for _ in range(2):
            search.trust(None, world, (joints, np.full(21, 0.9)), arm, found)
        self.assertEqual(len(found), 1)
        away = joints + 500
        search.trust(None, world, (away, np.full(21, 0.9)), arm, found)
        self.assertEqual(len(found), 1)


if __name__ == "__main__":
    unittest.main()
