"""Detail of large camera pictures for small things."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

import runtime
import sharp
from palms import Palms
from runtime import Camera, negotiate
from tracking import closeup


class Webcam:
    """Offers some modes and falls back to the last one like a driver does."""

    def __init__(self, modes, size=(1920, 1080), pictures=0):
        self.modes, self.size, self.left = modes, size, pictures
        self.asked = {}
        self.released = False

    def set(self, key, value):
        self.asked[key] = value
        return True

    def get(self, key):
        want = tuple(
            int(self.asked.get(k, 0))
            for k in (cv.CAP_PROP_FRAME_WIDTH, cv.CAP_PROP_FRAME_HEIGHT)
        )
        size = want if want in self.modes else (640, 480)
        rate = self.modes.get(size, 30)
        return {
            cv.CAP_PROP_FRAME_WIDTH: size[0],
            cv.CAP_PROP_FRAME_HEIGHT: size[1],
            cv.CAP_PROP_FPS: rate,
        }.get(key, 0)

    def grab(self):
        self.left -= 1
        return self.left >= 0

    def retrieve(self):
        w, h = self.size
        return True, np.full((h, w, 3), self.left % 255, np.uint8)

    def release(self):
        self.released = True


class SharpTests(unittest.TestCase):
    def test_full_picture_is_found_for_its_frame(self):
        known = sharp.Sharp()
        full = np.random.default_rng(0).integers(0, 255, (1080, 1920, 3), np.uint8)
        frame = known.shrink(full)
        self.assertEqual(frame.shape, (720, 1280, 3))
        args = SimpleNamespace(sharp=known)
        got, share = sharp.detail(args, frame)
        self.assertIs(got, full)
        self.assertEqual(share, 1.5)
        # A corrected or older picture has none, and an ordinary one needs none.
        other = frame.copy()
        self.assertIs(sharp.detail(args, other)[0], other)
        self.assertIs(known.shrink(other), other)
        self.assertIs(sharp.detail(SimpleNamespace(), other)[0], other)
        for _ in range(4):
            known.shrink(full)
        self.assertIs(sharp.detail(args, frame)[0], frame)

    def test_other_shapes_keep_their_proportions(self):
        frame = sharp.Sharp().shrink(np.zeros((1200, 1600, 3), np.uint8))
        self.assertEqual(frame.shape, (720, 960, 3))

    def test_close_look_uses_it_and_answers_in_frame_pixels(self):
        full = np.zeros((1080, 1920, 3), np.uint8)
        frame = sharp.Sharp().shrink(full)
        seen = []

        def predict(part):
            seen.append(part.shape[:2])
            return [((30, 45, 90, 105), "phone", 0.9)]

        crop = 200, 100, 400, 300
        rows = closeup(frame, crop, predict, full)
        self.assertEqual(seen, [(300, 300)])
        self.assertEqual(rows, [((220, 130, 260, 170), "phone", 0.9)])
        self.assertEqual(closeup(frame, crop, predict, frame)[0][0][0], 230)

    def test_joints_found_in_the_full_picture_are_in_frame_pixels(self):
        rng = np.random.default_rng(0)
        full = rng.integers(0, 255, (1080, 1920, 3), np.uint8)
        frame = sharp.Sharp().shrink(full)
        hand = rng.uniform([600, 300], [640, 350], (21, 2))
        search = Palms.__new__(Palms)
        search.pose = lambda im, bboxes: (
            hand[None] * im.shape[1] / 1280,
            np.ones((1, 21)),
        )
        search.full = full
        p, _ = search.second(frame, hand.mean(0), 60)
        np.testing.assert_allclose(p, hand)

    def test_large_pictures_only_at_the_same_speed(self):
        def chosen(modes, large):
            cap = Webcam(modes)
            negotiate(cap, 45, large)
            return cap.get(cv.CAP_PROP_FRAME_WIDTH), cap.get(cv.CAP_PROP_FPS)

        usual = {(1920, 1080): 30, (1280, 720): 30, (640, 480): 30}
        self.assertEqual(chosen(usual, True), (1920, 30))
        self.assertEqual(chosen(usual, False), (1280, 30))
        fast = {(1920, 1080): 30, (1280, 720): 60, (640, 480): 60}
        self.assertEqual(chosen(fast, True), (1280, 60))
        slow = {(1920, 1080): 5, (1280, 720): 30, (640, 480): 30}
        self.assertEqual(chosen(slow, True), (1280, 30))

    def test_slow_computers_go_back_to_smaller_pictures(self):
        for took, large in ((0.05, False), (0.005, True)):
            camera, asked = Camera("0", 45), []
            clock = [0.0]

            def now(clock=clock, took=took):
                clock[0] += took
                return clock[0]

            def start(source, fps, large, asked=asked, camera=camera):
                asked.append(large)
                if len(asked) == 2:
                    camera.stop.set()
                return Webcam({}, pictures=60)

            with (
                patch("runtime.open_camera", start),
                patch("runtime.monotonic", now),
                patch.object(camera.stop, "wait", lambda _: None),
                patch("builtins.print"),
            ):
                camera.run()
            self.assertEqual(asked, [True, large])
            self.assertEqual(runtime.TRIAL, 45)


if __name__ == "__main__":
    cv.setNumThreads(1)
    unittest.main()
