import unittest
from types import SimpleNamespace

import numpy as np

from lip_capture import resample
from test_sight import pose
from tracking import Objects, TrackedPose, clean
from vision import fingers, gesture


class UpdateTests(unittest.TestCase):
    def test_middle_or_pointing(self):
        for thumb in (0, 5):
            for start, name in [(5, "Pointing"), (9, "Middle finger")]:
                p, _ = pose(0)
                p[:5] = pose(thumb)[0][:5]
                p[start : start + 4] = pose(5)[0][start : start + 4]
                self.assertEqual(gesture(fingers(p)), name)
                self.assertEqual(gesture(fingers(-p)), name)
        self.assertEqual(gesture(fingers(pose(2)[0])), "V")

    def test_object_cleanup(self):
        cup = ((10, 20, 90, 120), "mug", 0.8)
        self.assertEqual(
            clean(
                [
                    ((11, 20, 90, 120), "cup", 0.6),
                    cup,
                    ((0, 0, 500, 500), "darkness", 0.99),
                ]
            ),
            [cup],
        )

    def test_tracked_translation(self):
        import cv2 as cv

        from tracking import shift_boxes

        gray = np.random.default_rng(42).integers(0, 255, (240, 320), dtype=np.uint8)
        moved = cv.warpAffine(gray, np.float32([[1, 0, 3], [0, 1, 2]]), (320, 240))
        boxes = shift_boxes(gray, moved, [((40, 60, 220, 180), "mouse", 0.92)])
        self.assertEqual(boxes[0][0], (43, 62, 223, 182))

    def test_motion_refresh(self):
        calls = []
        args = SimpleNamespace(detail=False)
        model = Objects(lambda f: calls.append(1) or [], args)
        frame = np.zeros((100, 100, 3), np.uint8)
        model(frame)
        model(frame)
        self.assertTrue(model.reused)
        frame[:50] = 255
        model(frame)
        args.detail = True
        model(frame)
        self.assertEqual(len(calls), 3)

    def test_pose_failure_reacquires(self):
        calls = []
        p, s = pose(3)
        model = SimpleNamespace(
            det_model=lambda f: calls.append(1) or [[0, 0, 400, 400]],
            pose_model=lambda f, bboxes: ([p + 100], [s]),
        )
        predict = TrackedPose(model, 2)
        for _ in range(2):
            predict(np.zeros((400, 400, 3), np.uint8))
        self.assertEqual(len(calls), 2)

    def test_silent_clip_guards(self):
        plain = np.zeros((88, 88), np.uint8)
        self.assertIsNone(resample([(i / 25, plain) for i in range(75)]))
        self.assertIsNone(resample([(0, plain)]))
        moving = [
            (i / 25, np.roll(np.eye(88, dtype=np.uint8) * 255, i, axis=0))
            for i in range(75)
        ]
        self.assertEqual(resample(moving).shape, (75, 88, 88))
