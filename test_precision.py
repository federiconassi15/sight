import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import digits
import geometry
import products
from aim import TARGETS, Aim, blend
from benchmark import compare
from scene import Item
from test_sight import pose
from vision import Hands


class PrecisionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.size = np.array([1280, 720])

    def test_arm_ambiguity_and_missing_eye(self):
        p, _ = pose(1)
        joints = np.zeros((133, 2))
        s = np.ones(133)
        joints[9] = p[0]
        joints[10] = p[0] + 300
        joints[5] = p[0] + 80
        poses = [(joints, s)]
        arm = geometry.match_arm(p, poses)
        self.assertEqual(arm[1], 0)
        self.assertIsNone(geometry.match_arm(p, poses + poses))
        self.assertGreater(geometry.cues(p, arm, self.size, "right")[1], 0.9)
        s[2] = 0
        self.assertIsNone(geometry.cues(p, arm, self.size, "right")[0])
        joints[9] += 200
        self.assertIsNone(geometry.match_arm(p, poses))

    def test_body_validation_and_persistence(self):
        path = self.root / "aim.npz"
        aim = Aim(path)
        aim.start()
        for i, t in enumerate(TARGETS):
            p, _ = pose(1)
            offset = np.array([0.044, -0.035]) if i >= 9 else np.zeros(2)
            p += (t + offset) * self.size - p[8]
            for k in range(12):
                aim.project(
                    p,
                    np.array([0.0, 0.0, -1]),
                    self.size,
                    i + k * 0.03,
                    np.tile(t, 5),
                    0.95,
                )
            msg = aim.save()
        self.assertIn("hand + body", msg)
        saved = Aim(path)
        self.assertIsNotNone(saved.body_matrix)
        saved.project(p, np.array([0.0, 0.0, -1]), self.size, 20)
        self.assertEqual(saved.quality, 0)
        self.assertIn("saved", saved.correct(saved.cursor * self.size + 5))
        self.assertTrue((Aim(path).bias > 0).all())
        self.assertEqual(blend(np.zeros(2), np.ones(2), 1)[1], 0)

    def test_reorder_occlusion_and_timeout(self):
        hands = Hands()
        a, s = pose(1)
        b = a + 200
        first = hands.update([(a, s), (b, s)])
        later = hands.update([(b, s), (a, s)])
        self.assertEqual(later.ids, first.ids[::-1])
        track = digits.Track(1, a, 0)
        track.update(a, s, 0)
        broken = a.copy()
        broken[8] += 300
        s[8] = 0
        p, _, hidden = track.update(broken, s, 0.04)
        self.assertTrue(hidden[8])
        np.testing.assert_array_equal(p[8], a[8])
        self.assertFalse(track.update(broken, s, 0.15)[2][8])

    def test_depth_and_mask(self):
        depth = np.full((72, 128), 80, np.uint8)
        o = Item(1, (200, 220, 500, 450), "monitor", 0.9, 1)
        args = (depth, np.array([100, 300]), np.array([1.0, 0.0, 0.0]), self.size, [o])
        self.assertIs(geometry.depth_hit(*args)[0], o)
        o.mask = np.zeros((10, 10), bool)
        self.assertIsNone(geometry.depth_hit(*args)[0])

    def test_product_and_logo(self):
        image = np.random.default_rng(42).integers(
            0, 255, (180, 180, 3), dtype=np.uint8
        )
        with patch.object(products, "ROOT", self.root):
            cat = products.Catalog(path=self.root)
            cat.save(image, "sample", (0, 0, 180, 180), True)
            self.assertEqual(cat.match(image, (50, 50, 230, 230)), "sample")
            self.assertIn("90,90", cat.previous)
            self.assertEqual(cat.match(np.zeros_like(image)), "")
            with np.load(next(self.root.glob("*.npz"))) as data:
                self.assertEqual(data["box"][0], 50)
                self.assertNotIn("image", data)
        self.assertEqual(
            products.reconstruct([image, image.copy()]).shape, (360, 360, 3)
        )

    def test_combined_scoring(self):
        box = (10, 20, 110, 120)
        out = products.combine([(box, "gadget", 0.9)], [(box, "phone", 0.75, None)])
        self.assertEqual(out[0][1], "phone")
        np.testing.assert_array_equal(compare(out + out, [["phone", *box]]), [1, 2, 1])
