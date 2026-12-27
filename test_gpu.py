import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import acceleration as gpu
import vision


class AccelerationTests(unittest.TestCase):
    def test_device_policy(self):
        with patch.object(gpu, "jetson", return_value=True):
            self.assertTrue(gpu.use_gpu(SimpleNamespace(cpu=False)))
            self.assertFalse(gpu.use_gpu(SimpleNamespace(cpu=True)))
        with patch.object(gpu, "jetson", return_value=False):
            self.assertTrue(gpu.use_gpu(SimpleNamespace(cpu=False, gpu=True)))
            self.assertFalse(gpu.use_gpu(SimpleNamespace(cpu=False)))

    def test_box_reprojection_and_ranking(self):
        frame = np.zeros((360, 640, 3), np.uint8)
        blob, gain, x, y = gpu.letterbox(frame, 512)
        self.assertEqual(blob.shape, (1, 3, 512, 512))
        boxes = np.array([[[0, 80], [112, 192], [512, 240], [400, 272]]], np.float32)
        conf = np.array([[[0.4, 0.9]]])
        labels = np.array([[[0, 4584]]], np.int32)
        out = gpu.decode_objects(
            boxes,
            conf,
            labels,
            {0: "person", 4584: "part"},
            frame.shape,
            gain,
            x,
            y,
            0.36,
        )
        self.assertEqual(out[0][:2], ((100, 100, 300, 200), "part"))
        self.assertEqual(out[1][0], (0, 0, 640, 360))
        self.assertFalse(
            gpu.decode_objects(boxes, conf, labels, {}, frame.shape, gain, x, y, 0.95)
        )

    def test_detector_category_filter(self):
        boxes = np.array([[[0, 0, 50, 50], [1, 1, 51, 51], [70, 70, 80, 80]]])
        scores = np.array([[[0.95, 0.01], [0.85, 0.1], [0.2, 0.95]]])
        self.assertEqual(gpu.detector_rows(boxes, scores, 0.65).shape, (1, 1, 5))
        self.assertEqual(gpu.detector_rows(boxes, scores * 0, 0.65).shape, (1, 0, 5))

    def test_gpu_failure_never_falls_back(self):
        args = SimpleNamespace(gpu=True, cpu=False, size=None, weights=None)
        with patch.object(gpu, "Engine", side_effect=RuntimeError("GPU missing")):
            for kind in ("hands", "body"):
                with self.assertRaisesRegex(RuntimeError, "GPU missing"):
                    vision.load(kind, args)
        with (
            patch.object(
                gpu, "object_predictor", side_effect=RuntimeError("GPU missing")
            ),
            self.assertRaisesRegex(RuntimeError, "GPU missing"),
        ):
            vision.load("objects", args)
