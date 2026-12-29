import unittest
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

from console import Console
from overlay import render
from sight import Worker, main, show
from vision import HandFrames, Hands, fingers, pose_adapter, total


def pose(n):
    p = np.zeros((21, 2))
    p[1:5] = [(-15, 25), (-35, 45), (-60, 65), (-85, 85) if n == 5 else (-20, 68)]
    for j, x in enumerate((-40, 0, 30, 60)):
        start = 5 + 4 * j
        p[start : start + 4] = (
            [(x, 100), (x, 145), (x, 178), (x, 200)]
            if n > j
            else [(x, 100), (x, 135), (x + 8, 118), (x + 6, 91)]
        )
    return p, np.ones(21)


class Tests(unittest.TestCase):
    def test_both_hands(self):
        for n in range(11):
            a, b = pose(min(n, 5)), pose(max(n - 5, 0))
            b[0][:, 0] += 300
            self.assertEqual(total(Hands().update([a, b])), n)

    def test_rotation_and_mirror(self):
        for n in range(6):
            p, _ = pose(n)
            for theta in np.arange(0, 6, 0.2):
                c, s = np.cos(theta), np.sin(theta)
                self.assertEqual(sum(fingers(p @ np.array([[c, s], [s, -c]]))), n)

    def test_unknown(self):
        p, s = pose(3)
        s[8] = 0.05
        self.assertIsNone(total(Hands().update([(p, s)])))
        self.assertIsNone(total([]))
        self.assertEqual(total(Hands().update([pose(0)])), 0)

    def test_missing_detection(self):
        model = SimpleNamespace(det_model=lambda _: [])
        self.assertEqual(pose_adapter(model, 2)(None), [])

    def test_drop_old_frame(self):
        worker = Worker("hands", None)
        worker.submit((0, None))
        worker.submit((1, None))
        self.assertEqual(worker.pending.get_nowait()[0], 1)

    def test_right_click_opens_no_window_menu(self):
        with (
            patch("sight.cv.namedWindow", side_effect=InterruptedError) as window,
            self.assertRaises(InterruptedError),
        ):
            main(SimpleNamespace(check=None))
        self.assertTrue(window.call_args.args[1] & cv.WINDOW_GUI_NORMAL)

    def test_window_has_the_proportions_of_the_picture(self):
        with (
            patch("sight.cv.imshow"),
            patch("sight.cv.resizeWindow") as resize,
        ):
            shape = show(np.zeros((720, 1600, 3), np.uint8), None)
            resize.assert_called_once_with("Sight", 1120, 504)
            shape = show(np.zeros((720, 1600, 3), np.uint8), shape)
            shape = show(np.zeros((720, 1280, 3), np.uint8), shape, False)
            resize.assert_called_once()

    def test_draw(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        out = render(
            frame,
            {
                "hands": Hands().update([pose(3)]),
                "objects": [((5, 5, 280, 300), "cup", 0.9)],
            },
            "ready",
            25,
        )
        self.assertTrue(out.any())
        self.assertFalse(frame.any())


class LoopTests(unittest.TestCase):
    """The main loop with stand-ins for camera, networks and window."""

    def play(self, keys, seconds=1.0):
        """Press keys one after another and return every (data, picture)."""
        drawn = []
        keys = iter(keys)
        p, s = np.zeros((133, 2)), np.ones(133)
        p[[5, 7, 9]] = [[300, 200], [340, 250], [400, 230]]
        p[[6, 8, 10]] = [[200, 200], [160, 250], [150, 330]]
        found = {"hands": HandFrames(), "body": [(p, s)], "objects": []}

        class Film:
            rate, lens, stop = 30, None, SimpleNamespace(set=lambda: None)
            latest = property(
                lambda _: (monotonic(), np.zeros((480, 640, 3), np.uint8))
            )

            def __init__(self, *_):
                pass

            start = join = lambda self, **_: None

        class Watched(Console):
            def draw(self, frame, data, *rest):
                picture = super().draw(frame, data, *rest)
                drawn.append((dict(data), picture))
                return picture

        start = monotonic()

        def wait(_):
            sleep(0.002)
            if monotonic() - start > seconds:
                return ord("q")
            return ord(next(keys, "\xff")) if len(drawn) > 3 else 255

        window = {k: lambda *_: None for k in ("namedWindow", "resizeWindow")}
        window |= {k: lambda *_: None for k in ("setMouseCallback", "imshow")}
        window |= {"destroyAllWindows": lambda: None, "waitKey": wait}
        window |= {"getWindowProperty": lambda *_: 1}
        window |= {"getWindowImageRect": lambda *_: (0, 0, 1120, 504)}
        args = SimpleNamespace(
            check=None, cpu=True, gpu=False, camera="none", fps=60, expire=1.5
        )
        args.detail = False
        with (
            patch.multiple("sight.cv", **window),
            patch("sight.Camera", Film),
            patch("sight.Console", Watched),
            patch("sight.vision.load", lambda kind, _: lambda frame: found[kind]),
        ):
            main(args)
        return drawn

    def test_sides_are_known_while_the_skeleton_is_hidden(self):
        drawn = self.play("2")
        data, picture = drawn[-1]
        self.assertIn("body", data)
        self.assertFalse(picture[:, :640].any())


def control(ui, key):
    """Middle of a control in the side panel."""
    for (a, b, c, d), name in ui.view.hits:
        if name == key:
            return (a + c) // 2, (b + d) // 2
    raise KeyError(key)
