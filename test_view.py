import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

import depth
import posture
import vision
from console import Console
from display import Glide, Steady, side_width
from scene import Item
from test_sight import pose
from vision import HandFrames

SIZE = np.array([1280, 720])


class Limb:
    """Measured distances of an arm that reaches into the room."""

    shoulder, elbow, wrist, hand, head = 2.0, 2.15, 2.3, 2.4, 2.0


class ViewTests(unittest.TestCase):
    def test_short_changes_are_not_shown(self):
        shown = Steady(delay=0.25, hold=0.7, value="1")
        shown.update("1", 0)
        for k in range(20):
            self.assertEqual(shown.update("12"[k % 2], k * 0.04), "1")
        self.assertEqual(shown.update(None, 1.0), "1")
        for k in range(10):
            last = shown.update("3", 1.1 + 0.04 * k)
        self.assertEqual(last, "3")
        for k in range(30):
            last = shown.update(None, 2 + 0.04 * k)
        self.assertIsNone(last)

    def test_restless_values_do_not_keep_an_old_one(self):
        shown = Steady(delay=0.25, hold=0.7, value="old")
        shown.update("old", 0)
        seen = [shown.update("ab"[k % 2], 0.04 * k) for k in range(1, 75)]
        self.assertNotIn("old", seen[45:])
        self.assertLess(np.count_nonzero(np.array(seen[1:]) != seen[:-1]), 4)
        gone = [shown.update((None, "x")[k % 2], 3 + 0.04 * k) for k in range(75)]
        self.assertNotIn(seen[-1], gone[45:])

    def test_glide_calms_trembling_and_follows_moves(self):
        rng = np.random.default_rng(1)
        glide = Glide(1000)
        raw = 500 + rng.normal(0, 4, (100, 2))
        calm = np.array([glide.update(p, k / 24) for k, p in enumerate(raw)])
        self.assertLess(np.diff(calm[20:], axis=0).std(), 0.3 * np.diff(raw).std())
        for k in range(12):
            value = glide.update([800, 500], (100 + k) / 24)
        self.assertLess(np.linalg.norm(value - [800, 500]), 40)

    def shown(self, ui, at=0.0, **data):
        """What the panel says once everything has settled."""
        told = {}
        ui.view.panel = lambda out, flags, state: told.update(state)
        for k in range(40):
            ui.show(np.zeros((480, 640, 3), np.uint8), [], at + k * 0.04, **data)
        return told

    def test_distance_belongs_to_the_object_that_was_measured(self):
        ui = Console(SimpleNamespace())
        ui.aiming, ui.pointer = True, (np.zeros(2), np.ones(2), np.ones(3))
        ui.focus, ui.away = Item(1, (9, 9, 99, 99), "cup", 0.9, 1), 2.0
        self.assertEqual(self.shown(ui)["hint"], "about 2.0 m from the camera")
        # On the screen nothing is measured.
        ui.focus, ui.away = Item(2, (9, 9, 99, 99), "book", 0.9, 1), None
        told = self.shown(ui, 2)
        self.assertEqual((told["title"], told["hint"]), ("book", ""))
        ui.pin, ui.aiming, ui.pointer = ui.focus, False, None
        self.assertEqual(self.shown(ui, 4)["hint"], "Locked, C releases")

    def test_unreadable_finger_is_explained(self):
        ui = Console(SimpleNamespace())
        ui.caption = "Show wrist and index finger clearly"
        self.assertEqual(self.shown(ui)["hint"], ui.caption)
        ui.caption = ""
        self.assertEqual(self.shown(ui, 2)["hint"], "Point at something")

    def test_setup_views_do_not_keep_an_old_target(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        for view in ("lens", "editor"):
            ui = Console(SimpleNamespace())
            ui.focus = Item(1, (9, 9, 99, 99), "cup", 0.9, 1)
            ui.pointer, ui.away = (np.zeros(2), np.ones(2), np.ones(3)), 2.0
            if view == "lens":
                ui.lens.active = True
            else:
                ui.editor = "screen"
            for k in range(40):
                ui.draw(frame, {}, "", 24, 1 + k * 0.04, 1 + k * 0.04)
            ui.lens.active = False
            self.assertEqual(ui.view.answer.value[0], None, view)

    def test_screen_aim_outside_the_picture_has_no_target_mark(self):
        ui = Console(SimpleNamespace())
        ui.aiming, ui.caption = True, "Pointing outside the video"
        ui.pointer = np.array([300.0, 200.0]), np.array([900.0, 200.0]), np.ones(3)
        told = self.shown(ui)
        self.assertEqual((told["title"], told["hint"]), (None, ui.caption))
        im = np.zeros((480, 640, 3), np.uint8)
        for k in range(20):
            im[:] = 0
            ui.view.pointer(im, ui.pointer, None, k * 0.04)
        self.assertEqual(im[185:195, 600:].max(), 0)

    def lines(self, ui, status="", now=1.0, data=None):
        """Small text under the switches for one frame."""
        told = {}
        ui.view.panel = lambda out, flags, state: told.update(state)
        ui.view.key = None
        ui.draw(np.zeros((480, 640, 3), np.uint8), data or {}, status, 24, now, now)
        return list(told["lines"])

    def test_setup_instructions_are_readable(self):
        with tempfile.TemporaryDirectory() as folder:
            ui = Console(SimpleNamespace())
            with patch("console.pt.HOME", Path(folder)):
                ui.key(ord("l"))
            self.assertIn("L cancels", self.lines(ui))

    def test_calibration_keeps_showing_hands_and_speed(self):
        ui = Console(SimpleNamespace())
        ui.key(ord("p"))
        p, s = pose(3)
        hands = [(p + 200, s, (False, True, True, True, False))]
        told = {}
        ui.view.panel = lambda out, flags, state: told.update(state)
        frame = np.zeros((480, 640, 3), np.uint8)
        ui.draw(frame, {"hands": hands}, "", 24, 1.0, 1.0)
        self.assertEqual(told["hands"]["Right"][0], 3)
        self.assertEqual(told["fps"], 24)

    def test_error_details_stay_still(self):
        """Only what is broken is named, not timings that change with every frame."""
        ui = Console(SimpleNamespace())
        told = [
            self.lines(ui, f"Camera 24 fps   1 hands {k}ms   2 body ERROR - see it", k)
            for k in range(3)
        ]
        self.assertEqual(told, [["2 body ERROR - see it"]] * 3)

    def test_timings_can_be_read(self):
        ui = Console(SimpleNamespace())
        ui.stats = True
        told = [self.lines(ui, f"{k} ms", 1 + 0.04 * k)[0] for k in range(50)]
        self.assertLess(len(set(told)), 6)
        ui.stats = False
        self.assertEqual(self.lines(ui, "9 ms", 4), [])
        ui.stats = True
        self.assertEqual(self.lines(ui, "8 ms", 4.1), ["8 ms"])

    def test_repeated_message_is_shown_again(self):
        ui = Console(SimpleNamespace())
        for now in (1, 9):
            ui.message = "No target"
            self.assertEqual(self.lines(ui, now=now), ["No target"])
            self.assertEqual(self.lines(ui, now=now + 5), [])

    def test_hands_without_a_body_do_not_change_sides(self):
        view = Console(SimpleNamespace()).view
        a, b = pose(5), pose(1)
        for p, _ in (a, b):
            p += 200
        b[0][:, 0] += 300
        one = [(True,) * 5, (False, True, False, False, False)]
        for k in range(40):
            hands = HandFrames()
            hands[:] = (*a, one[0]), (*b, one[1])
            hands.ids, hands.signs = [1, 2], ["Open", ""]
            if k % 2:
                hands[:] = hands[::-1]
                hands.ids, hands.signs = [2, 1], ["", "Open"]
            told = view.fingers(hands, None, k * 0.04)
            # The right hand of someone who faces the camera is on the left.
            self.assertEqual((told["Right"][0], told["Left"][0]), (5, 1))

    def test_second_hand_does_not_blink(self):
        """One missed reading must not switch off the skeleton of one of two hands."""
        ui = Console(SimpleNamespace())
        a, b = pose(5), pose(2)
        a[0][:] += 150
        b[0][:] += [450, 150]
        lit = []
        for k in range(12):
            im = np.zeros((480, 640, 3), np.uint8)
            hands = [(*a, None), (*b, None)][: 1 if k in (6, 7) else 2]
            ui.view.people(im, {"hands": hands}, [True] * 6, 1 + k * 0.04)
            lit.append(im[:, 330:].any())
        self.assertTrue(all(lit))
        for k in range(12, 40):
            im = np.zeros((480, 640, 3), np.uint8)
            ui.view.people(im, {"hands": [(*a, None)]}, [True] * 6, 1 + k * 0.04)
        self.assertFalse(im[:, 330:].any())
        self.assertTrue(im[:, :330].any())

    def test_layout_never_shifts(self):
        ui = Console(SimpleNamespace())
        im = np.zeros((720, 960, 3), np.uint8)
        shapes, hits = set(), []
        for k, lines in enumerate(([], ["Broken"], ["a"] * 20, [])):
            ui.focus = (
                None if k % 2 else Item(1, (9, 9, 99, 99), "a very long name", 1, 1)
            )
            out = ui.show(im, lines, k, fps=24)
            shapes.add(out.shape)
            hits.append(list(ui.view.hits))
        self.assertEqual(shapes, {(720, 960 + side_width(720), 3)})
        self.assertTrue(all(h == hits[0] for h in hits))
        self.assertEqual({k for _, k in hits[0]}, {*b"123456h", "update"})

    def test_technical_details_only_on_request(self):
        ui = Console(SimpleNamespace())
        im = np.zeros((480, 640, 3), np.uint8)
        status = "Camera 24 fps   1 hands 15ms"
        seen = []
        show = ui.show
        ui.show = lambda im, lines, *a: seen.append(lines) or show(im, lines, *a)
        ui.draw(im, {}, status, 24, 1.0, 1.0)
        ui.stats = True
        ui.draw(im, {}, status, 24, 1.1, 1.1)
        self.assertEqual(seen, [[], ["Camera 24 fps", "1 hands 15ms"]])


class PostureTests(unittest.TestCase):
    def arm(self, eye=(640, 180)):
        f = lambda *p: np.array(p, float)
        return f(860, 330), f(760, 310), 200.0, f(690, 290), 330.0, False, f(*eye)

    def test_far_arm_aims_into_the_room(self):
        ray = np.array([0.7, 0.2, 0.68])
        tips, rays, weights = posture.poses(
            self.arm(),
            Limb(),
            np.array([920.0, 345.0]),
            ray / np.linalg.norm(ray),
            SIZE,
        )
        self.assertAlmostEqual(weights.sum(), 1)
        self.assertTrue(np.isfinite(tips).all())
        np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1)
        self.assertGreater(posture.middle(rays, weights)[2], 0.2)

    def test_unknown_shoulder_has_no_poses(self):
        arm = list(self.arm())
        arm[3] = None
        self.assertIsNone(posture.poses(arm, Limb(), arm[0], np.eye(3)[2], SIZE))

    def test_weighted_center(self):
        spots = np.array([[0.0, 0.0], [10.0, 5.0], [900.0, 900.0]])
        np.testing.assert_allclose(
            depth.center(spots, np.array([0.2, 0.6, 0.2])), [10, 5]
        )

    def test_sideways_finger_names_nothing(self):
        sight = depth.Sight3D()
        spots = np.full((100, 2), np.nan)
        spots[:5] = 300
        item = Item(1, (250, 250, 350, 350), "cup", 0.9, 1)
        found, spot = sight.update(0, [item], spots, SIZE)
        self.assertIsNone(found)
        self.assertIsNone(spot)

    def test_console_uses_arm_poses(self):
        """The whole path from hand to target with a person in front of a wall."""
        ui = Console(SimpleNamespace())
        ui.depth.available = True
        arm = self.arm()
        room = np.full((216, 384), 3.0)
        ui.map = room, {None: 2.4}, [], room
        p = np.linspace(arm[0], [920, 345], 21)
        metric = np.array([0.5, 0.0, 2.4]), np.array([0.6, 0.15, 0.78])
        focus, pos = ui.reach([], p, metric, metric[1], (Limb(), arm), SIZE, 1.0)
        self.assertIsNone(focus)
        self.assertGreater(pos[0], 920)

    def test_a_stretched_arm_points_without_a_hand(self):
        f = lambda *p: np.array(p, float)
        out = f(400, 300), f(520, 300), 300.0, f(640, 300), 330.0, False, f(650, 180)
        down = f(640, 540), f(640, 420), *out[2:]
        bent = f(560, 200), *out[1:]
        rests = *out[:5], True, out[6]
        self.assertGreater(posture.held_out(out), 0.9)
        for arm in (down, bent, rests, (*out[:3], None, *out[4:])):
            self.assertEqual(posture.held_out(arm), 0)
        im = np.zeros((720, 1280, 3), np.uint8)
        with patch("console.monotonic", lambda: now):
            now, args = 10.0, SimpleNamespace(arms=(10.0, [down, out]))
            ui = Console(args)
            ui.point(im, [], {}, now)
            self.assertFalse(ui.aiming)  # It may only swing past.
            now, args.arms = 10.3, (10.3, [down, out])
            ui.point(im, [], {}, now)
            self.assertTrue(ui.aiming)
            np.testing.assert_allclose(ui.pointer[0], [400 - 0.62 * 120, 300])
            ui.held = Item(1, (300, 250, 400, 350), "racket", 0.9, 1)
            ui.point(im, [], {}, now)
            self.assertFalse(ui.aiming)
            # A hand that is clearly open does not point, whatever its arm does.
            ui.held, ui.out = None, (out[0], 9.0)
            hand = HandFrames()
            hand.append((posture.finger_of(out), np.ones(21), None))
            hand.signs, hand.counts = ["Open"], [5]
            ui.point(im, hand, {}, now)
            self.assertFalse(ui.aiming)
            hand.counts = [None]
            ui.out = out[0], 9.0
            ui.point(im, hand, {}, now)
            self.assertTrue(ui.aiming)

    def test_shoulder_can_vanish_after_the_map_was_made(self):
        ui = Console(SimpleNamespace())
        ui.depth.available = True
        arm = list(self.arm())
        arm[3] = None
        room = np.full((216, 384), 3.0)
        ui.map = room, {None: 2.4}, [], room
        p = np.linspace(arm[0], [920, 345], 21)
        metric = np.array([0.5, 0.0, 2.4]), np.array([0.6, 0.15, 0.78])
        _, pos = ui.reach([], p, metric, metric[1], (Limb(), arm), SIZE, 1.0)
        self.assertGreater(pos[0], 920)

    def test_fit_prefers_what_the_poses_hit(self):
        items = [
            Item(1, (600, 320, 680, 400), "cup", 0.9, 1),
            Item(2, (1000, 320, 1080, 400), "book", 0.9, 1),
        ]
        ray = np.array([0.45, 0.0, 1.0]) / np.linalg.norm([0.45, 0.0, 1.0])
        rays = np.tile(ray, (posture.COUNT, 1))
        weights = np.full(posture.COUNT, 1 / posture.COUNT)
        away = [3.0, 3.0]
        shares, _ = depth.fit(
            items, away, np.array([-0.1, 0, 1.0]), rays, weights, SIZE
        )
        self.assertGreater(shares[1], 0.8)
        self.assertLess(shares[0], 0.05)
        shares, _ = depth.fit(items, away, np.zeros(3), -rays, weights, SIZE)
        self.assertLess(shares.sum(), 0.05)

    def test_room_is_averaged_and_moved_things_are_learned(self):
        rng = np.random.default_rng(3)
        true = np.linspace(2, 4, 64 * 64).reshape(64, 64)
        noisy = lambda r: r * np.exp(rng.normal(0, 0.1) + rng.normal(0, 0.03, r.shape))
        shape = lambda r: np.log(r / true) - np.median(np.log(r / true))
        room = depth.Room()
        for _ in range(12):
            seen, scaled = room.update(noisy(true))
        self.assertTrue(scaled)
        self.assertLess(shape(seen).std(), 0.013)
        moved = true.copy()
        moved[10:20, 10:20] = 1.0
        seen, _ = room.update(noisy(moved))
        self.assertLess(np.median(seen[10:20, 10:20] / seen[30:40, 10:20]), 0.5)
        for _ in range(12):
            seen, _ = room.update(noisy(moved))
        self.assertLess(
            np.abs(np.diff(np.log(seen[10:20, 10:20]), axis=0)).mean(), 0.03
        )
        _, scaled = room.update(true[::-1, ::-1] ** 2)
        self.assertFalse(scaled)

    def test_style_is_learned_and_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "style.json"
            style = posture.Style(path)
            counted = 0
            for k in range(10):
                for n in range(30):
                    counted += style.watch(k * 5 + n / 24, k % 2, -1.0)
            self.assertEqual(counted, 10)
            self.assertLess(style.share, 0.2)
            self.assertLess(posture.Style(path).share, 0.2)
            path.write_text("broken")
            self.assertAlmostEqual(posture.Style(path).share, posture.BY_EYE)

    def test_eye_is_part_of_the_arm(self):
        p = np.zeros((133, 2))
        s = np.zeros(133)
        p[[1, 2]] = [[100, 50], [120, 50]]
        p[[5, 7, 9]] = [[90, 120], [60, 160], [40, 200]]
        s[[1, 2, 5, 7, 9]] = 0.9
        np.testing.assert_allclose(vision.forearms([(p, s)])[0][6], [110, 50])


if __name__ == "__main__":
    cv.setNumThreads(1)
    unittest.main()
