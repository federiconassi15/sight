"""Checks for joining looks and for the second opinion on names."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import evidence
import extras
import naming
import targets
from evidence import FAST, PART, SURE, WHOLE
from tracking import Objects
from vocabulary import CAREFUL, THINGS

BOX = (100, 100, 200, 200)


def noise(seed=0, shape=(480, 640, 3)):
    return np.random.default_rng(seed).integers(0, 255, shape, np.uint8)


class Evidence(unittest.TestCase):
    def test_every_everyday_class_is_known(self):
        classes = [word.replace("-", " ") for word in targets.COCO[1:]]
        self.assertEqual([c for c in classes if c not in evidence.EVERYDAY], [])

    def test_weights_for_every_mix_of_looks(self):
        for seen in ((FAST,), (FAST, PART), (FAST, WHOLE), (FAST, PART, WHOLE)):
            thing = evidence.group([(BOX, "cup", 0.9, FAST, True)])[0]
            self.assertEqual(
                len(evidence.WEIGHTS["".join(map(str, seen))]),
                len(evidence.features(thing, seen)),
            )

    def test_similar_words_join_and_others_compete(self):
        rows = [
            (BOX, "mug", 0.6, FAST, False),
            (BOX, "cup", 0.5, FAST, True),
            (BOX, "printer", 0.4, FAST, False),
            ((300, 300, 400, 400), "cup", 0.4, FAST, True),
        ]
        things = evidence.group(rows)
        self.assertEqual([t.word for t in things], ["cup", "cup", "printer"])
        self.assertEqual(things[0].best[FAST].tolist(), [0.6, 0.5])
        self.assertAlmostEqual(things[0].rival, 0.4)
        self.assertEqual(things[1].rival, 0)

    def test_agreeing_detectors_beat_a_lonely_one(self):
        def score(rows):
            result, _ = evidence.judge(rows, lambda box: (FAST, PART, WHOLE))
            return result[0][2] if result else 0

        alone = [(BOX, "mug", 0.6, FAST, False)]
        both = [
            (BOX, "mug", 0.6, FAST, False),
            (BOX, "cup", 0.4, FAST, True),
            (BOX, "cup", 0.6, PART, True),
            (BOX, "cup", 0.6, WHOLE, True),
        ]
        self.assertLess(score(alone), SURE)
        self.assertGreater(score(both), SURE)
        self.assertEqual(evidence.judge([], None), ([], {}))


class Looks(unittest.TestCase):
    def setUp(self):
        self.frame = noise()
        self.calls = []

        def careful(part):
            self.calls.append(part.shape[:2])
            return (
                [((10, 20, 60, 70), "vase", 0.9, True)] if len(self.calls) == 2 else []
            )

        self.predict = SimpleNamespace(careful=careful, look=lambda frame: [])
        self.objects = Objects(self.predict, SimpleNamespace())

    def run_once(self, frame, sweep=True):
        self.objects.sweep = 0 if sweep else float("inf")
        self.objects.key = None
        return self.objects(frame)

    def test_remembers_a_part_until_the_picture_there_changes(self):
        self.assertEqual(self.run_once(self.frame), [])
        found = self.run_once(self.frame)
        self.assertEqual([(r[0], r[1]) for r in found], [((10, 20, 60, 70), "vase")])
        self.assertGreater(found[0][2], SURE)
        self.assertEqual(self.calls[0], self.frame.shape[:2])
        self.assertLess(self.calls[1][0], self.frame.shape[0])
        self.assertTrue(self.run_once(self.frame.copy(), sweep=False))
        self.assertEqual(self.run_once(noise(5), sweep=False), [])

    def test_looks_at_the_thing_in_focus(self):
        self.objects.args.focus = (300, 200, 340, 240)
        self.run_once(self.frame)
        self.assertLess(max(self.calls[0]), 200)
        self.assertIn("focus", self.objects.looks)

    def test_missing_models_keep_the_simple_way(self):
        self.predict = lambda frame: [(BOX, "vase", 0.8)]
        objects = Objects(self.predict, SimpleNamespace())
        self.assertEqual(objects(self.frame), [(BOX, "vase", 0.8)])


class SecondOpinion(unittest.TestCase):
    def setUp(self):
        self.frame = noise()
        self.words = naming.Words()
        self.seen = "speaker"

        def model(picture):
            self.assertEqual(picture.shape, (1, 3, 256, 256))
            self.assertLessEqual(abs(picture).max(), 1.001)
            return [None, self.words.vectors[self.words.index[self.seen]][None]]

        self.names = naming.Names(model)

    def ask(self, word, score=0.6):
        self.names.next = 0
        self.names(self.frame, [(BOX, word, score)])
        return self.names(self.frame, [(BOX, word, score)])[0]

    def test_words_and_families_fit_together(self):
        known = set(self.words.words)
        self.assertEqual(THINGS - known, set())
        self.assertTrue(naming.NOTHING <= known)

    def test_replaces_an_odd_word(self):
        box, word, score = self.ask("skull")
        self.assertEqual((box, word), (BOX, "speaker"))
        self.assertGreaterEqual(score, SURE)

    def test_hides_what_is_nothing(self):
        self.seen = "part of a wall"
        self.assertEqual(self.ask("skull")[1], "object")

    def test_says_the_family_when_unsure(self):
        odds = np.zeros(len(self.words.words)) - 50.0
        for word in ("file cabinet", "side cabinet", "dresser"):
            odds[self.words.index[word]] = 0
        name, sure = self.words(odds, {})
        self.assertEqual(name, "cabinet")
        self.assertGreater(sure, 0.9)
        self.assertIsNone(self.words(np.zeros(len(odds)), {})[0])

    def test_confirms_only_what_it_agrees_with(self):
        self.seen = "book"
        self.assertGreater(self.ask("book", 0.2)[2], SURE)
        self.names.notes, self.seen = [], "skull"
        self.assertEqual(self.ask("book", 0.2), (BOX, "book", 0.2))

    def test_sure_everyday_names_and_people_stay(self):
        for word in ("cup", "person", "a word added later"):
            self.assertEqual(self.ask(word, 0.8), (BOX, word, 0.8))
        self.assertEqual(self.names.notes, [])

    def test_looks_again_when_the_thing_changed(self):
        self.ask("skull")
        self.frame, self.seen = np.zeros_like(self.frame), "violin"
        self.assertEqual(self.ask("skull")[1], "violin")

    def test_slow_machine_waits_between_looks(self):
        clock = [0.0]

        def slow(picture):
            clock[0] += 0.2
            return [self.words.vectors[0][None]]

        self.names.model = slow
        rows = [((i, 0, i + 40, 40), "skull", 0.6) for i in range(0, 500, 50)]
        with patch.object(naming, "monotonic", lambda: clock[0]):
            for _ in range(5):
                self.names(self.frame, rows)
        self.assertEqual(len(self.names.notes), 1)
        self.assertGreater(self.names.next, 1.9)

    def test_missing_file(self):
        with patch.object(extras, "ROOT", Path("/nowhere")):
            self.assertIsNone(naming.load(False))


class CarefulModels(unittest.TestCase):
    def test_missing_files_are_reported(self):
        with patch.object(targets, "ROOT", Path("/nowhere")):
            self.assertRaises(OSError, targets.Careful, False)

    def test_rows_of_both_detectors(self):
        careful = object.__new__(targets.Careful)
        careful.words = ["nonsense word", "speaker"]
        boxes = np.array([[[10, 20], [10, 20], [50, 80], [50, 80]]], np.float32)
        careful.names = lambda blob: (
            boxes,
            np.array([[[0.9, 0.7]]], np.float32),
            np.array([[[0, 1]]]),
        )
        careful.everyday = lambda blob: [
            np.array([[[5, 5, 60, 60, 0.8, 41], [5, 5, 60, 60, 0.9, 0]]], np.float32)
        ]
        rows = careful(np.zeros((640, 640, 3), np.uint8))
        self.assertEqual(
            [(r[1], r[3]) for r in rows], [("speaker", False), ("cup", True)]
        )

    def test_name_of_the_word_list_is_in_the_file(self):
        self.assertRegex(CAREFUL, r"^careful-names-[0-9a-f]{8}\.onnx$")


if __name__ == "__main__":
    unittest.main()
