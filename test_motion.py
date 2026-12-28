import unittest
from types import SimpleNamespace

import numpy as np

from console import Console
from motion import Motion


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.m = Motion()
        self.frame = np.full((180, 320, 3), 40, np.uint8)
        for i in range(15):
            self.m.update(self.frame, i / 20)

    def test_motion_two_regions_and_expiry(self):
        self.assertFalse(self.m.tracks)
        for i in range(12):
            im = self.frame.copy()
            im[30:57, 30 + i * 4 : 62 + i * 4] = 230
            im[110:140, 210 - i * 3 : 245 - i * 3] = 190
            self.m.update(im, 1 + i / 20)
        self.assertEqual(len(self.m.tracks), 2)
        self.assertTrue(all(len(t.path) >= 8 for t in self.m.tracks))
        canvas = self.frame.copy()
        self.m.draw(canvas)
        self.assertTrue(np.any(canvas != self.frame))
        for i in range(12):
            self.m.update(self.frame, 1.6 + i / 20)
        self.assertFalse(self.m.tracks)

    def test_flash_and_resize(self):
        self.m.update(255 - self.frame, 1.0)
        self.assertFalse(self.m.tracks)
        self.m.update(self.frame[:100], 1.1)
        self.assertFalse(self.m.tracks)

    def test_independent_and_reset(self):
        ui = Console(SimpleNamespace())
        ui.flags = [False] * 6
        ui.key(ord("6"))
        self.assertEqual(ui.flags, [False] * 5 + [True])
        ui.draw(self.frame, {}, "ok", 45, 1.0, 1.0)
        self.assertEqual(ui.motion.last, 1.0)
        ui.key(ord("6"))
        self.assertIsNone(ui.motion.last)
