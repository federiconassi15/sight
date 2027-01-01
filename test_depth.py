"""Pointing at real objects with depth, trained 3D correction and steady fists."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

import autocal
import depth
import digits
import geometry
import hand3d
import pointing
import posture
import vision
from console import Console
from extras import World
from palms import Palms, arm_view, palm_span, same_hand
from scene import Item, Scene
from test_sight import pose
from tracking import COLUMNS, ROWS, Objects, corner
from vision import HandFrames
from vocabulary import THINGS

SIZE = np.array([1280, 720])


def room(objects=(), wall=4.0):
    """Depth map of a wall with boxes (x, y, right, bottom, distance) before it."""
    result = np.full((216, 384), wall, np.float32)
    items = []
    for i, (x, y, r, b, z) in enumerate(objects):
        result[int(y * 0.3) : int(b * 0.3), int(x * 0.3) : int(r * 0.3)] = z
        o = Item(i + 1, (x, y, r, b), "cup", 0.9, 1)
        o.votes.extend([("cup", 0.9)] * 3)
        items.append(o)
    return result, items


def look(depths, items, tip, ray):
    spots, _ = depth.land(depths, np.array(tip), depth.bundle(np.array(ray)), SIZE)
    return depth.Sight3D().update(1.0, items, spots, SIZE)


class RoomTests(unittest.TestCase):
    def test_sideways_finger_selects_nothing_behind_it(self):
        # Seen flat, the finger runs straight through this object on the wall.
        depths, items = room([(800, 300, 900, 420, 3.9)])
        found, spot = look(depths, items, (-0.1, 0.0, 1.5), (1.0, 0.0, 0.0))
        self.assertIsNone(found)
        self.assertIsNone(spot)

    def test_finger_into_the_room_reaches_the_object_it_aims_at(self):
        boxes = [(800, 300, 900, 420, 3.9), (300, 300, 400, 420, 3.9)]
        depths, items = room(boxes)
        tip = np.array([0.0, 0.0, 1.5])
        for i, x in enumerate((850, 350)):
            target = np.array([(x - 640) / 1280 * 3.9, 0.0, 3.9])
            found, spot = look(depths, items, tip, target - tip)
            self.assertIs(found, items[i])
            self.assertLess(abs(spot[0] - x), 60)

    def test_pointing_at_the_camera_never_lands_in_the_room(self):
        depths, items = room([(600, 300, 700, 420, 3.9)])
        self.assertEqual(
            look(depths, items, (0.0, 0.0, 1.5), (0.0, 0.0, -1.0)), (None, None)
        )

    def test_unnamed_surface_still_gives_a_spot(self):
        depths, _ = room()
        found, spot = look(depths, [], (0.0, 0.0, 1.5), (0.1, 0.0, 1.0))
        self.assertIsNone(found)
        self.assertIsNotNone(spot)

    def test_huge_background_box_is_never_the_target(self):
        depths, items = room([(200, 20, 1270, 700, 3.9)])
        found, spot = look(depths, items, (0.0, 0.0, 1.5), (0.1, 0.0, 1.0))
        self.assertIsNone(found)
        self.assertIsNotNone(spot)

    def test_hand_is_removed_from_the_map(self):
        depths, _ = room()
        hand = np.array([600.0, 330.0]) + np.random.default_rng(0).random((21, 2)) * 60
        hand[1:5] = [[600, 330], [660, 330], [660, 390], [600, 390]]
        depths[97:119, 178:200] = 1.5
        self.assertAlmostEqual(depth.at_hand(depths, hand, SIZE), 1.5, places=3)
        self.assertGreater(depth.clear(depths, hand, SIZE)[97:119, 178:200].min(), 3.9)

    def test_arm_corrects_the_slope_of_a_small_hand(self):
        # The arm goes back into the room, the tiny hand seems to come forward.
        depths = np.full((216, 384), 3.5, np.float32)
        for x in range(90, 200):
            depths[100:116, x] = 1.5 + 0.5 * (x - 90) / 110
        arm = tuple(np.array([v, 360.0]) for v in (640.0, 500.0, 320.0))
        arm = (arm[0], arm[1], 300.0, arm[2])
        limb = depth.Limb(depths, arm, SIZE)
        self.assertGreater(limb.hand, limb.wrist)
        self.assertGreater(limb.wrist, limb.elbow)
        along, trust = limb.direction(arm, SIZE)
        self.assertGreater(along[2], 0.4)
        finger = np.array([0.9, 0.1, -0.42])
        small = depth.fuse(finger, along, trust, 35)
        self.assertGreater(small[2], 0.3)
        self.assertAlmostEqual(small[1] / small[0], 1 / 9, places=5)
        # A large hand is measured well enough by itself.
        self.assertLess(depth.fuse(finger, along, trust, 200)[2], -0.15)

    def test_screen_or_room(self):
        middle = np.array([0.5, 0.5])
        self.assertTrue(depth.on_screen(np.array([0.1, 0, -1.0]), middle))
        self.assertFalse(depth.on_screen(np.array([1.0, 0, -0.1]), middle))
        self.assertFalse(depth.on_screen(np.array([0.1, 0, -1.0]), middle + 2))

    def test_console_follows_the_finger_in_three_dimensions(self):
        depths, items = room([(800, 300, 900, 420, 3.9)])
        x = np.array([(850 - 640) / 1280 * 3.9, 0.0, 3.9]) - [0.0, 0.0, 1.5]
        for ray, wanted in (((1.0, 0.0, 0.0), None), (x, items[0])):
            ui = Console(SimpleNamespace())
            p, s = pose(1)
            p = (p - p[8]) * 0.3 + [640.0, 360.0]
            q = np.column_stack([p - p[0], np.zeros(21)]) / 1280 * 1.5
            hands = HandFrames()
            hands.append((p, s, (False, True, False, False, False)))
            hands.ids = [7]
            hands.world, hands.rays = {0: q}, {0: np.array(ray)}
            ui.hand_ids = [7]
            ui.scene.visible = ui.scene.tracks = items
            seen = depths.copy()
            low, high = (
                (p.min(0) * 0.3).astype(int) - 2,
                (p.max(0) * 0.3).astype(int) + 3,
            )
            seen[low[1] : high[1], low[0] : high[0]] = 1.5
            ui.map, ui.depth.available = (
                (depth.clear(seen, p, SIZE), {7: 1.5}, [], seen),
                True,
            )
            frame = np.zeros((720, 1280, 3), np.uint8)
            for calibrated in (False, True):
                with patch.object(type(ui.aim), "compatible", return_value=calibrated):
                    ui.point(frame, hands, hands.world, 1.0 + calibrated)
                self.assertIs(ui.focus, wanted)
                self.assertFalse(ui.on_screen)


class WordTests(unittest.TestCase):
    def test_vocabulary_keeps_things_and_drops_the_rest(self):
        self.assertGreater(len(THINGS), 2000)
        for word in ("book", "speaker", "stereo", "cup", "person", "picture frame"):
            self.assertIn(word, THINGS)
        for word in ("sound", "assemble", "weight", "library", "morning", "sew"):
            self.assertNotIn(word, THINGS)

    def test_things_seen_up_close_stay_while_unchanged(self):
        rng = np.random.default_rng(0)
        frame = cv.resize(rng.integers(0, 255, (24, 32, 3), np.uint8), (640, 480))
        far = (0, 0, 180, 300), "shelf", 0.9
        zoomed = iter([True])

        def predict(im):
            if im.shape != frame.shape:
                return [((40, 40, 90, 90), "cup", 0.8)] if next(zoomed, False) else []
            return [far]

        args = SimpleNamespace(focus=(200, 200, 260, 260), focus_every=9)
        found = Objects(predict, args)
        self.assertEqual([r[1] for r in found(frame)], ["shelf", "cup"])
        found.last = 0
        self.assertEqual([r[1] for r in found(frame)], ["shelf", "cup"])
        found.last, found.key = 0, None
        self.assertEqual([r[1] for r in found(255 - frame)], ["shelf"])


class SweepTests(unittest.TestCase):
    def test_small_things_are_found_part_by_part_and_remembered(self):
        clock = [10.0]
        frame = np.random.default_rng(1).integers(0, 255, (72, 128, 3), np.uint8)
        frame = cv.resize(frame, (1280, 720))
        small = [(100, 90, 130, 120), (1150, 600, 1190, 640), (600, 340, 640, 380)]

        def predict(im):
            if im.shape == frame.shape:
                return []
            rows = []
            for x, y, r, b in small:
                spot = cv.matchTemplate(im, frame[y:b, x:r], cv.TM_SQDIFF)
                worst, _, (i, j), _ = cv.minMaxLoc(spot)
                if worst < 1000:
                    rows.append(((i, j, i + r - x, j + b - y), "cup", 0.6))
            return rows

        with patch("tracking.monotonic", lambda: clock[0]):
            found = Objects(predict, SimpleNamespace())
            for _ in range(20):
                rows = found(frame)
                clock[0] += 0.8
            self.assertEqual(sorted(r[0] for r in rows), sorted(small))
            changed = frame.copy()
            changed[80:130, 90:140] = 0  # The first cup is taken away.
            rows = found(changed)
        self.assertEqual(sorted(r[0] for r in rows), sorted(small[1:]))

    def test_finds_keep_no_whole_pictures(self):
        clock = [10.0]
        with patch("tracking.monotonic", lambda: clock[0]):
            found = Objects(
                lambda im: [((50, 50, 90, 90), "cup", 0.6)], SimpleNamespace()
            )
            for _ in range(20):
                found(np.zeros((720, 1280, 3), np.uint8))
                clock[0] += 0.8
        self.assertTrue(found.close)
        self.assertLess(max(v[1][1].nbytes for v in found.close), 1000)

    def test_a_find_is_faint_until_somebody_points_there(self):
        clock, cup = [10.0], (100, 90, 130, 120)

        def predict(im):
            if im.shape[0] == 720:
                return []
            a, t = [int(v) for v in np.argwhere(im[:, :, 0] == 9)[0][::-1]]
            return [((a, t, a + 30, t + 30), "cup", 0.6)]

        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[90:120, 100:130] = 9
        args = SimpleNamespace(focus=None, focus_every=0.6)
        with patch("tracking.monotonic", lambda: clock[0]):
            found = Objects(lambda im: predict(im) if (im == 9).any() else [], args)
            for _ in range(20):
                rows = found(frame)
                clock[0] += 0.8
            self.assertEqual([r[0] for r in rows], [cup])
            self.assertEqual(args.faint, [cup])
            args.focus = (80, 70, 150, 140)
            found(frame)
            self.assertEqual(args.faint, [])
            # The next round over the picture does not forget that.
            args.focus = None
            for _ in range(20):
                clock[0] += 0.8
                rows = found(frame)
        self.assertEqual([r[0] for r in rows], [cup])
        self.assertEqual(args.faint, [])

    def test_faint_things_count_little_while_pointing(self):
        a = Item(1, (0, 0, 50, 50), "cup", 0.5, 0)
        b = Item(2, (30, 0, 80, 50), "box", 0.5, 0, faint=True)
        spots = np.array([[40.0, 25.0]])
        shares = depth.nearness([a, b], spots, np.array([1280, 720]))[:, 0]
        self.assertGreater(shares[0], 5 * shares[1])

    def test_corners_cover_the_picture(self):
        seen = np.zeros((720, 1280), bool)
        for turn in range(COLUMNS * ROWS):
            a, t, c, d = corner(turn, seen.shape)
            seen[t:d, a:c] = True
        self.assertTrue(seen.all())


class HipTests(unittest.TestCase):
    def test_hand_on_the_hip_is_at_rest_and_pointing_low_is_not(self):
        p, s = np.zeros((17, 2)), np.ones(17)
        p[[5, 6, 11, 12]] = (400, 200), (200, 200), (380, 500), (220, 500)
        p[7], p[9] = (560, 230), (720, 240)  # Stretched out.
        p[8], p[10] = (80, 360), (190, 490)  # On the hip.
        rest = [arm[5] for arm in vision.forearms([(p, s)])]
        self.assertEqual(rest, [False, True])
        p[8], p[10] = (215, 350), (190, 490)  # Hanging beside the body.
        self.assertFalse(vision.forearms([(p, s)])[1][5])


class NameTests(unittest.TestCase):
    def test_similar_words_do_not_take_turns(self):
        scene = Scene()
        box, seen = (100, 100, 200, 200), []
        for i in range(24):
            word = "radio" if i % 2 else "stereo"
            seen.append(scene.update([(box, word, 0.6)], 1 + i / 10)[0].label)
        self.assertEqual(set(seen), {"stereo"})
        for i in range(12):
            item = scene.update([(box, "radio", 0.8)], 4 + i / 10)[0]
        self.assertEqual(item.label, "radio")

    def test_failed_rebuild_keeps_the_earlier_engine(self):
        import subprocess

        import prepare_gpu

        with tempfile.TemporaryDirectory() as folder:
            new, old = Path(folder) / "new.engine", Path(folder) / "old.engine"
            failed = subprocess.CalledProcessError(1, "build")
            with (
                patch.object(prepare_gpu, "CACHE", Path(folder)),
                patch.object(prepare_gpu, "SHAPES", {"objects-512": (512, 512)}),
                patch.object(prepare_gpu, "engine_path", return_value=new),
                patch.object(prepare_gpu, "usable_path", return_value=old),
                patch.object(prepare_gpu.subprocess, "run", side_effect=failed),
            ):
                with self.assertRaises(subprocess.CalledProcessError):
                    prepare_gpu.prepare()
                old.touch()
                prepare_gpu.prepare()


class AutoTests(unittest.TestCase):
    def test_monitor_and_window_give_the_screen(self):
        text = "HDMI-0 connected primary 1920x1080+0+0 (normal left) 510mm x 290mm\n"
        with patch("subprocess.check_output", return_value=text):
            screens = autocal.monitors()
        self.assertEqual(screens, [((0, 0, 1920, 1080), (0.51, 0.29))])
        full = autocal.window_prior((0, 0, 1920, 1080), (1920, 1080), 0, screens)
        np.testing.assert_allclose(full[:5], [0, 0.165, 0, 0.51, 0.29], atol=1e-6)
        # A window on the right of the screen lies on the left seen by the camera.
        right = autocal.window_prior((960, 0, 960, 540), (1920, 1080), 0, screens)
        self.assertLess(right[0], -0.1)
        self.assertAlmostEqual(right[3], 0.255)
        self.assertIsNone(autocal.window_prior((0, 0, 900, 500), (16, 9), 0, []))

    def test_habit_learns_a_constant_offset(self):
        rng = np.random.default_rng(3)
        true = geometry.SCREEN.copy()
        true[7:9] = [0.08, -0.06]
        with tempfile.TemporaryDirectory() as folder:
            habit = autocal.Habit(Path(folder) / "habit.npz")
            for _ in range(20):
                tip = np.array([rng.uniform(-0.1, 0.1), 0.1, 0.5])
                ray = np.array([rng.uniform(-0.4, 0.4), rng.uniform(-0.1, 0.3), -1.0])
                spot = geometry.cast(true, tip, ray)[0]
                centers = np.vstack([spot, rng.uniform(0, 1, (3, 2))])
                habit.dwells.append((np.r_[tip, ray], centers))
            habit.learn()
            np.testing.assert_allclose(habit.offset, true[7:9], atol=0.025)
            habit.save()
            again = autocal.Habit(habit.path)
            np.testing.assert_allclose(again.offset, habit.offset)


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

    def test_arm_shows_where_to_look_for_a_far_hand(self):
        wrist, elbow = np.array([600.0, 300.0]), np.array([520.0, 300.0])
        (a, b, c, d), rough = arm_view((wrist, elbow, 80.0), (720, 1280))
        self.assertTrue(a < 600 < c and b < 300 < d and c - 600 > 600 - a)
        self.assertLess(c - a, 200)
        # The rough palm continues the forearm.
        self.assertGreater(rough[2][0], 615)
        self.assertAlmostEqual(rough[2][1], 300, delta=1)

    def test_hand_is_carried_through_an_unreadable_moment(self):
        p = np.zeros((21, 2)) + [600.0, 300.0]
        p[[5, 9, 13, 17, 8]] += [[40, -10], [42, 0], [40, 10], [36, 18], [90, -12]]
        arm = (np.array([590.0, 300.0]), np.array([480.0, 300.0]), 300.0, None)
        tracker = Palms.__new__(Palms)
        tracker.good = [(1.0, (p, np.ones(21), np.zeros((21, 3)), None, None))]
        seed = p[[0, 5, 9, 13, 17, 1, 2]] + [12.0, 4.0]
        results = []
        tracker.coast(seed, arm, 1.1, results)
        np.testing.assert_allclose(results[0][0], p + [12, 4])
        self.assertLess(results[0][1][0], 0.55)
        # Never onto a palm that is far from the arm.
        results = []
        tracker.coast(seed + [400, 0], arm, 1.1, results)
        self.assertEqual(results, [])

    def test_outstretched_arm_with_closed_fingers_points(self):
        p = np.zeros((21, 2)) + [600.0, 300.0]
        for k, y in zip((5, 9, 13, 17), (-4, 0, 4, 8)):
            p[k : k + 4] += [[40 + 14 * i, y] for i in range(4)]
        s = np.ones(21)
        out = (np.array([595.0, 300.0]), np.array([480.0, 300.0]), 300.0)
        arms = [(*out, np.array([370.0, 290.0]))]
        self.assertTrue(vision.reaching(p, s, arms))
        self.assertFalse(vision.reaching(p, s, []))
        bent = [(*out, np.array([560.0, 200.0]))]
        self.assertFalse(vision.reaching(p, s, bent))
        spread = p.copy()
        spread[17:] += [[0, 40], [-8, 60], [-10, 80], [-12, 100]]
        self.assertFalse(vision.reaching(spread, s, arms))

    def test_pointing_survives_short_misreadings(self):
        track = digits.Track(1, np.zeros((21, 2)), 0.0)
        point, blurred, opened = [0.9, 0.1, 0.1, 0.1], [0.6, 0.6, 0.5, 0.3], [1.0] * 4
        states = [track.points(point, 1 + i / 25) for i in range(5)]
        states += [track.points(blurred, 1.2 + i / 25) for i in range(5)]
        self.assertTrue(all(states))
        for i in range(15):
            last = track.points(opened, 1.4 + i / 25)
        self.assertFalse(last)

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


class GlanceTests(unittest.TestCase):
    """The line in the picture proposes, distances rule out."""

    SIZE = np.array([960, 720])

    def poses(self, tip, ray):
        rng = np.random.default_rng(0)
        rays = np.asarray(ray, float) + rng.normal(0, 0.05, (posture.COUNT, 3))
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        tips = np.tile(np.asarray(tip, float), (posture.COUNT, 1))
        return tips, rays, np.full(posture.COUNT, 1 / posture.COUNT)

    def look(self, away, ray=(1, 0, 0)):
        items = [
            Item(0, (640, 320, 720, 400), "cup", 0.9, 0),
            Item(1, (440, 60, 520, 140), "book", 0.9, 0),
        ]
        focal, middle = geometry.intrinsics(self.SIZE, None)
        end = np.array([420.0, 360.0])
        tip = np.r_[(end - middle) / focal, 1]
        lines = [(np.array([340.0, 360.0]), end, 1.0)]
        return depth.glance(items, away, lines, *self.poses(tip, ray), self.SIZE)

    def test_the_object_on_the_line_wins(self):
        got = self.look([1.0, 1.0])
        self.assertGreater(got[0], 0.8)
        self.assertLess(got[1], 0.05)

    def test_a_flat_finger_never_means_something_far_behind(self):
        near, far = self.look([1.0, 1.0])[0], self.look([5.0, 1.0])[0]
        self.assertGreater(near, 3 * far)
        self.assertLess(far, 0.02)

    def test_a_finger_into_the_room_reaches_it(self):
        self.assertGreater(self.look([5.0, 1.0], (0.2, 0, 1))[0], depth.SURE)

    def test_a_finger_on_a_poster_means_the_poster(self):
        # The fingertip is past the middle, so the line leads away from it.
        poster = Item(0, (300, 100, 460, 600), "poster", 0.9, 0)
        cup = Item(1, (700, 560, 760, 620), "cup", 0.9, 0)
        focal, middle = geometry.intrinsics(self.SIZE, None)
        end = np.array([440.0, 360.0])
        poses = self.poses(np.r_[(end - middle) / focal, 1], (1, 0, 0))
        lines = [(np.array([340.0, 360.0]), end, 1.0)]
        for far, wall in ((1.0, 1.0), (4.0, 4.0)):
            got = depth.glance(
                [poster, cup], [far, 1.0], lines, *poses, self.SIZE, wall=wall
            )
            self.assertEqual(got[0] > 0.6, far == 1.0, got)

    def test_a_thing_along_the_finger_beats_the_cupboard_behind_the_hand(self):
        cupboard = Item(0, (300, 330, 800, 700), "cupboard", 0.9, 0)
        phone = Item(1, (690, 290, 740, 335), "phone", 0.9, 0)
        focal, middle = geometry.intrinsics(self.SIZE, None)
        end = np.array([440.0, 360.0])
        poses = self.poses(np.r_[(end - middle) / focal, 1], (1, 0, 0))
        lines = [(np.array([340.0, 360.0]), end, 1.0)]
        away = [1.0, 1.0]
        got = depth.glance([cupboard, phone], away, lines, *poses, self.SIZE, wall=1.0)
        self.assertGreater(got[1], got[0], got)

    def test_only_large_things_lie_behind_a_hand(self):
        p = np.random.default_rng(0).uniform([400, 300], [460, 370], (21, 2))
        board = Item(0, (200, 100, 700, 500), "blackboard", 0.9, 0)
        self.assertTrue(pointing.behind(board, p))
        self.assertFalse(pointing.behind(Item(0, board.box, "coat", 0.9, 0), p))
        self.assertFalse(
            pointing.behind(Item(0, (390, 290, 470, 380), "toy", 0.9, 0), p)
        )

    def test_nothing_to_choose_from(self):
        poses = self.poses((0, 0, 1), (1, 0, 0))
        self.assertEqual(len(depth.glance([], [], [], *poses, self.SIZE)), 0)

    def test_own_clothes_are_no_target(self):
        arm = (None, None, 1.0, np.array([400.0, 300.0]), 200.0)
        belt = Item(0, (380, 480, 480, 510), "belt", 0.9, 0)
        self.assertTrue(pointing.worn(belt, arm))
        self.assertFalse(pointing.worn(Item(0, belt.box, "cup", 0.9, 0), arm))
        away = Item(0, (900, 480, 950, 510), "belt", 0.9, 0)
        self.assertFalse(pointing.worn(away, arm))


class ShownTests(unittest.TestCase):
    """Things held up with the other hand, and hands without 3D joints."""

    SIZE = np.array([960, 720])
    BOX = (400, 300, 480, 420)

    def test_only_another_hand_at_the_thing_holds_it(self):
        item = Item(0, self.BOX, "cup", 0.9, 0)
        at, away = np.full((21, 2), [440.0, 400.0]), np.full((21, 2), [800.0, 600.0])
        self.assertTrue(depth.held([item], [at])[0])
        self.assertFalse(depth.held([item], [away])[0])
        self.assertTrue(depth.held([item], [np.array([440.0, 460.0])])[0])
        self.assertFalse(depth.held([item], [])[0])

    def test_furniture_behind_an_arm_is_not_solid(self):
        item, room = (
            Item(0, self.BOX, "cup", 0.9, 0),
            np.full((72, 96), 3.0, np.float32),
        )
        self.assertTrue(depth.solid(room, item, self.SIZE))
        room[:, :44] = 0.9
        self.assertFalse(depth.solid(room, item, self.SIZE))

    def test_what_is_shown_to_the_finger_wins(self):
        glance = GlanceTests()
        plain = glance.look([1.0, 1.0], (0.8, 0, 0.6))
        self.assertGreater(plain[0], 0)
        items = [Item(k, self.BOX, "cup", 0.9, 0) for k in (0, 1)]
        tips = np.tile([0.0, 0.0, 0.6], (4, 1))
        near = depth.touching(items, [0.6, 3.0], (490, 360), tips, self.SIZE)
        self.assertGreater(near[0], 0.9)
        self.assertLess(near[1], 0.01)

    def test_the_arm_stands_in_for_missing_joints(self):
        room = np.full((72, 96), 1.5, np.float32)
        arm = (np.array([500.0, 360.0]), np.array([400.0, 360.0]), 100.0, None)
        limb = depth.Limb(room, arm, self.SIZE)
        spot, ray = limb.borrow(arm, np.array([560.0, 360.0]), self.SIZE)
        self.assertAlmostEqual(np.linalg.norm(ray), 1, places=6)
        self.assertGreater(ray[0], 0.95)
        self.assertAlmostEqual(spot[2], limb.hand)

    def test_small_things_can_be_meant(self):
        votes = [("phone", 0.8)] * 3
        tiny, dot = (
            Item(0, (400, 300, 413, 329), "phone", 0.8, 0),
            Item(1, (400, 300, 405, 306), "phone", 0.8, 0),
        )
        tiny.votes.extend(votes)
        dot.votes.extend(votes)
        self.assertTrue(pointing.eligible(tiny, self.SIZE))
        self.assertFalse(pointing.eligible(dot, self.SIZE))


class DeskTests(unittest.TestCase):
    def test_most_held_up_things_are_named(self):
        folder = str(Path(__file__).with_name("loop"))
        # Scenes in which the hand would be out of view give None.
        code = (
            "import desk_room as d; rng = d.np.random.default_rng;"
            "got = [d.trial(rng([0, i]), 'held') for i in range(40)];"
            "print(got.count('right') / (40 - got.count(None)))"
        )
        got = subprocess.run(
            [sys.executable, "-c", code],
            cwd=folder,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertGreater(float(got.stdout.split()[-1]), 0.6, got.stderr)


if __name__ == "__main__":
    unittest.main()
