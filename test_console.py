import tempfile
import unittest
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

import pointing as pt
from aim import TARGETS, Aim
from console import Console
from people import Gallery
from runtime import pull
from scene import Item, Scene
from test_sight import control, pose
from tracking import around, closeup, merge


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.ui = Console(SimpleNamespace())
        self.box = Item(1, (100, 100, 400, 400), "monitor", 0.86, 1)
        self.frame = np.zeros((480, 640, 3), np.uint8)

    def test_toggles(self):
        for i, k in enumerate(b"123456"):
            other = Console(self.ui.args)
            other.frame = self.frame
            self.ui.flags = [True] * 6
            other.flags = self.ui.flags.copy()
            other.show(self.frame, [], 0)
            other.click(cv.EVENT_LBUTTONDOWN, *control(other, k))
            self.ui.key(k)
            self.assertFalse(self.ui.flags[i])
            self.assertEqual(self.ui.flags, other.flags)
            self.ui.key(k)
            self.assertTrue(self.ui.flags[i])

    def test_dependencies(self):
        self.ui.key(ord("1"))
        self.assertFalse(self.ui.flags[3])
        self.ui.key(ord("4"))
        self.assertTrue(self.ui.flags[0])

    def test_mode_negotiation(self):
        from runtime import negotiate

        class Camera:
            def __init__(self):
                self.values = {}

            def set(self, k, v):
                self.values[k] = v

            def get(self, k):
                if k == cv.CAP_PROP_FPS:
                    return 60 if self.values[cv.CAP_PROP_FRAME_WIDTH] == 960 else 24
                return self.values[k]

        cap = Camera()
        negotiate(cap, 45)
        self.assertEqual(cap.get(cv.CAP_PROP_FRAME_WIDTH), 960)

    def test_focus_filter(self):
        for label in ["wall", "person", "gadget", "table", "sleeve"]:
            self.box.label = label
            self.assertFalse(pt.eligible(self.box, (640, 480)))
        self.box.label = "monitor"
        self.assertTrue(pt.eligible(self.box, (640, 480)))
        other = Item(2, (110, 110, 220, 220), "cup", 0.95, 1)
        self.assertIs(pt.target([other, self.box], (160, 160), self.box), self.box)

    def test_hand_refinement(self):
        from vision import fused

        p, _ = pose(5)
        xyz = np.column_stack([p, np.zeros(len(p))])
        self.assertEqual(fused((False,) * 5, xyz, (2, 0.96)), (True,) * 5)
        self.assertIsNone(fused(None, xyz, (2, 0.96)))

    def test_regions(self):
        for xy, name in [
            ([200, 250], "middle"),
            ([110, 101], "top left"),
            ([360, 380], "bottom right"),
        ]:
            self.assertEqual(pt.region(self.box.box, np.array(xy)), name)

    def test_lens(self):
        p, s = pose(1)
        p += np.array([250, 50])
        p[8] = [250, 250]
        q = np.zeros((21, 3))
        q[8, 2] = -1
        self.assertTrue(np.allclose(pt.ray(q), [0, 0, -1]))
        self.ui.aim.matrix = self.ui.aim.screen = None
        # A camera level with the screen center sees a straight finger hit the middle.
        self.ui.aim.prior[1] = 0
        self.ui.scene.visible = [self.box]
        self.ui.point(
            self.frame, [(p, s, (False, True, False, False, False))], {0: q}, 1
        )
        self.assertIs(self.ui.focus, self.box)
        self.assertTrue(pt.contains(self.box.box, self.ui.pointer[1]))

    def test_mask(self):
        self.box.mask = np.ones((100, 100), bool)
        self.box.mask[:, 50:] = False
        self.assertIs(pt.target([self.box], [200, 250]), self.box)
        self.assertIsNone(pt.target([self.box], [300, 250]))

    def test_calibration(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calibration.npy"
            aim = Aim(path)
            aim.start()
            size = np.array([1280, 720])
            d = np.array([0.0, 0.0, -1.0])
            for i, pt2 in enumerate(TARGETS):
                p, _ = pose(1)
                p += size * (pt2 * [-1, 1] + [1, 0]) - p[8]
                for k in range(10):
                    aim.project(p, d, size, i + k * 0.04)
                result = aim.save()
            self.assertIn("Calibrated", result)
            loaded = Aim(path)
            p += size * [0.36, 0.06]
            self.assertTrue(
                np.allclose(
                    loaded.project(p, d, size, 20) / size, [0.1, 0.45], atol=0.02
                )
            )
            aim.start()
            for i in range(9):
                for k in range(10):
                    aim.project(p, d, size, i + k * 0.04)
                result = aim.save()
            self.assertIn("retry", result)
            self.assertTrue(np.array_equal(loaded.matrix, Aim(path).matrix))
            np.testing.assert_array_equal(loaded.screen, Aim(path).screen)

    def test_gallery(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "faces.npy"
            g = Gallery(path)
            a, b, c = np.eye(3)
            g.enroll(a)
            g.enroll(b)
            g = Gallery(path)
            self.assertEqual(g.match(b), "Person 2")
            self.assertEqual(g.match(c), "Unknown")
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            g.clear()
            self.assertFalse(path.exists())

    def test_rescan(self):
        crop = around((200, 200, 280, 280), self.frame.shape)
        predict = lambda _: [((32, 32, 112, 112), "mouse", 0.82)]
        result = [((200, 200, 280, 280), "gadget", 0.9)]
        for row in closeup(self.frame, crop, predict):
            merge(result, row)
        self.assertEqual(result, [((200, 200, 280, 280), "mouse", 0.82)])

    def test_votes(self):
        scene = Scene()
        for i, label in enumerate(["mouse", "mouse", "firecracker"]):
            result = scene.update([((10, 20, 90, 120), label, 0.7)], 1 + i * 0.08)
        self.assertEqual(result[0].name, "mouse")
        self.assertEqual(result[0].id, 1)

    def test_button(self):
        self.ui.frame = self.frame
        self.ui.show(self.frame, [], 0)
        spot = control(self.ui, "update")
        with patch.object(self.ui.update, "start") as start:
            self.ui.click(cv.EVENT_LBUTTONDOWN, *spot)
            start.assert_not_called()
            self.ui.click(cv.EVENT_LBUTTONDOWN, *spot)
            start.assert_called_once()

    def test_update_guard(self):
        with patch(
            "runtime.subprocess.check_output", side_effect=["main", "", "unrelated"]
        ) as git:
            self.assertIn("origin", pull())
            self.assertEqual(git.call_count, 3)

    def test_whole_window(self):
        now = monotonic()
        ui = self.ui
        ui.flags = [True] * 6
        for job in (ui.mask, ui.identity):
            job.next = float("inf")
        data = {
            "objects": [(self.box.box, "monitor", 0.95)],
            "hands": [(*pose(1), (False, True, False, False, False))],
        }
        self.assertTrue(ui.draw(self.frame, data, "ok", 45, now, now).any())

    def test_face_without_body_and_stale_enrollment(self):
        ui = self.ui
        ui.key(ord("2"))
        ui.key(ord("5"))
        self.assertEqual(ui.flags, [True, False, True, True, True, False])
        ui.identity.next = float("inf")
        now = monotonic()
        face = ((100, 100, 100, 100), np.ones(128))
        ui.identity.result = (now, [face])
        ui.analyze(self.frame, self.frame, now)
        self.assertIsNotNone(ui.enroll)
        ui.analyze(self.frame, self.frame, now + 0.4)
        self.assertIsNone(ui.enroll)
        ui.identity.result = (now, [face, face])
        ui.analyze(self.frame, self.frame, now)
        self.assertIsNone(ui.enroll)
        ui.key(ord("5"))
        self.assertIsNone(ui.identity.result)

    def test_faces_stay_marked_between_slow_scans(self):
        """A hot device looks for faces every 0.3 s and must not blink meanwhile."""
        ui = self.ui
        ui.key(ord("5"))
        ui.identity.next = float("inf")
        now = monotonic()
        face = ((100, 100, 100, 100), np.ones(128))
        for age, faces, marked in (
            (0, [face], True),
            (0.5, [face], True),
            (0.5, [], True),
            (0.9, [], False),
        ):
            ui.identity.result = (now if faces else now + 0.4, faces)
            im = self.frame.copy()
            ui.analyze(im, self.frame, now + age)
            self.assertEqual(im.any(), marked, age)
        ui.identity.result = (now, [face])
        ui.analyze(im, self.frame, now)
        ui.key(ord("5"))
        ui.key(ord("5"))
        im = self.frame.copy()
        ui.analyze(im, self.frame, monotonic())
        self.assertFalse(im.any())

    def test_line_is_kept_without_targets(self):
        ui = self.ui
        ui.key(ord("3"))
        ui.depth.available = True
        hands = [(*pose(1), None)]
        with patch.object(ui.range, "start") as start:
            ui.survey(self.frame, hands)
            start.assert_not_called()
            ui.aiming = True
            ui.survey(self.frame, hands)
            start.assert_called_once()

    def test_core_controls(self):
        from display import LABELS

        self.assertEqual(
            LABELS, ["Hands", "Body", "Targets", "Point", "Face ID", "Motion"]
        )
        for key in b"789oitynzr":
            self.ui.key(key)
        self.assertEqual(self.ui.flags, [True] * 4 + [False, False])
        self.assertIsNone(self.ui.editor)
        self.assertEqual(self.ui.limit, 0)

    def test_yunet_scaled_coordinates(self):
        from unittest.mock import Mock

        from people import Faces

        model = Faces()
        model.detector = Mock()
        model.model = Mock()
        model.detector.detect.return_value = (
            1,
            np.array([[10, 20, 45, 60] + [20] * 10 + [0.95]], np.float32),
        )
        model.model.feature.return_value = np.array([[3.0, 4.0]])
        ((box, v),) = model(np.zeros((720, 1280, 3), np.uint8))
        self.assertEqual(box, (20, 40, 90, 120))
        np.testing.assert_allclose(v, [0.6, 0.8])
        self.assertEqual(model.model.alignCrop.call_args.args[1][4], 40)
