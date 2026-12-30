import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import Mock, patch

import numpy as np

import console
import extras
import holding
import pointing as pt
import reader
import scene
import words

SIZE = np.array([1280, 720])


def thing(box=(500, 200, 700, 500), label="bottle", key=1, score=0.8):
    item = scene.Item(key, box, label, score, 0.0)
    item.votes.extend([(label, score)] * 4)
    return item


def hand(x, y, span=120):
    """A fist seen from the front, all joints within a palm."""
    turn = np.linspace(0, 2 * np.pi, 21, endpoint=False)
    p = np.stack([x + 0.3 * span * np.cos(turn), y + 0.3 * span * np.sin(turn)], 1)
    p[0], p[9] = (x, y + span / 2), (x, y - span / 2)
    return p


class PickTests(unittest.TestCase):
    def test_the_thing_in_the_hand_is_held(self):
        items = [thing(), thing((900, 200, 1100, 500), "book", 2)]
        self.assertIs(holding.pick(items, [hand(600, 400)], SIZE), items[0])
        self.assertIsNone(holding.pick(items, [hand(200, 400)], SIZE))
        self.assertIsNone(holding.pick(items, [], SIZE))

    def test_clothes_and_furniture_are_not_held(self):
        for label in ("polo shirt", "couch", "kitchen table", "person", "wrist watch"):
            items = [thing(label=label)]
            self.assertIsNone(holding.pick(items, [hand(600, 400)], SIZE), label)

    def test_an_arm_counts_when_its_hand_is_hidden(self):
        arm = np.array([600.0, 520.0]), np.array([600.0, 700.0])
        item = thing()
        self.assertIs(holding.pick([item], [], SIZE, None, [arm]), item)
        # A visible hand of that arm decides alone.
        seen = [hand(480, 600)]
        self.assertIsNone(holding.pick([item], seen, SIZE, None, [arm]))


class RoomTests(unittest.TestCase):
    def run_room(self, frames):
        room, known, out = holding.Room(), None, []
        for now, items in frames:
            known = room.new(items, SIZE, now, known)
            out.append(known)
        return out

    def test_only_what_appears_later_counts(self):
        old = thing((0, 0, 600, 400), "suitcase", 1)
        new = thing((500, 150, 800, 600), "bottle", 2)
        frames = [(t, [old]) for t in np.arange(0, 10, 0.5)]
        self.assertEqual({v for v in self.run_room(frames)}, {None})
        self.assertIs(self.run_room([*frames, (10.0, [old, new])])[-1], new)

    def test_a_thing_put_down_is_no_longer_held(self):
        new = thing((500, 150, 800, 600))
        frames = [(t, []) for t in (0.0, 9.0)]
        frames += [(9.5 + t, [new]) for t in np.arange(0, 12, 0.5)]
        found = self.run_room(frames)
        self.assertIs(found[4], new)
        self.assertIsNone(found[-1])

    def test_a_moved_camera_holds_nothing(self):
        items = [
            thing((x, 150, x + 300, 600), "suitcase", i)
            for i, x in enumerate((200, 500, 800))
        ]
        self.assertIsNone(self.run_room([(0.0, []), (9.0, []), (9.5, items)])[-1])


class NameTests(unittest.TestCase):
    def test_picture_and_detector_decide_together(self):
        table = words.Words()
        book = table.vectors[table.index["book"]]
        self.assertEqual(table(book, {"book": 0.8})[0], "book")
        name, sure = table(book, {})
        self.assertLessEqual(sure, 1)
        self.assertTrue(name is None or name in table.index)

    def test_an_unsure_name_gets_a_question_mark(self):
        note = holding.Note((0, 0, 1, 1), 0.0, name="book", sure=0.5)
        self.assertEqual(note.title, "book?")
        note.sure = 0.9
        self.assertEqual(note.title, "book")

    def test_a_new_thing_in_the_hand_starts_over(self):
        hold = holding.Holding()
        hold.words = Mock(return_value=("book", 0.9))
        item = thing(label="book")
        note = hold.note(item, 1.0)
        a, b = np.eye(4, dtype=np.float32)[:2]
        line = [reader.Line("Moby Dick", 0.99, 30, 0, 0)]
        hold.learn((item, a, line), 1.0)
        self.assertEqual(note.printed, "")
        hold.learn((item, a, line), 1.5)
        self.assertEqual((note.printed, note.looks), ("Moby Dick", 2))
        hold.learn((item, b, []), 2.0)
        self.assertEqual((note.printed, note.looks), ("", 1))

    def test_a_note_survives_a_broken_track(self):
        hold = holding.Holding()
        note = hold.note(thing(key=1), 1.0)
        self.assertIs(hold.note(thing(key=2), 1.6), note)
        self.assertIsNot(hold.note(thing(key=3), 9.0), note)


class ReaderTests(unittest.TestCase):
    def line(self, text, size=30, y=0, sure=0.99):
        return reader.Line(text, sure, size, 0, y)

    def test_words_need_two_looks(self):
        look = [self.line("Hawaiian", y=9), self.line("Sara Lee", y=1)]
        self.assertEqual(reader.headline([look]), "")
        self.assertEqual(reader.headline([look, look]), "Sara Lee Hawaiian")

    def test_small_print_amounts_and_doubt_are_left_out(self):
        look = [
            self.line("Milk"),
            self.line("best before", size=8),
            self.line("500 ml"),
            self.line("Mjlk", sure=0.6),
            self.line("牛奶饮料"),
        ]
        self.assertEqual(reader.headline([look, look]), "Milk")

    def test_a_wrong_letter_is_still_the_same_word(self):
        self.assertTrue(reader.alike("yoghurt", "yoghurl"))
        self.assertFalse(reader.alike("milk", "mint"))


class DownloadTests(unittest.TestCase):
    def test_a_busy_server_is_asked_again(self):
        busy = extras.HTTPError("", 429, "Too Many Requests", {}, None)
        good = Mock()
        good.__enter__ = Mock(return_value=Mock(read=Mock(return_value=b"x")))
        good.__exit__ = Mock(return_value=False)
        with (
            patch.object(extras, "urlopen", side_effect=[busy, good]),
            patch.object(extras, "sleep") as pause,
        ):
            self.assertEqual(extras.fetch("a"), b"x")
        pause.assert_called_once()
        gone = extras.HTTPError("", 404, "Not Found", {}, None)
        with (
            patch.object(extras, "urlopen", side_effect=gone),
            self.assertRaises(extras.HTTPError),
        ):
            extras.fetch("a")


class ConsoleTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        changed = patch.object(pt, "HOME", Path(folder.name))
        changed.start()
        self.addCleanup(changed.stop)
        self.ui = console.Console(N(cpu=True, camera="t"))
        self.ui.holding.available = True
        self.frame = np.zeros((720, 1280, 3), np.uint8)

    def test_the_panel_says_what_is_held(self):
        ui, item = self.ui, thing()
        hands = [(hand(600, 400), np.ones(21), (False,) * 5)]
        ui.hand_ids = [7]
        with patch.object(ui.inspect, "start") as start:
            ui.examine(self.frame, [item], hands, 1.0)
            self.assertIsNone(ui.held)
            ui.examine(self.frame, [item], hands, 1.4)
            self.assertIs(ui.held, item)
            start.assert_called_once()
        note = ui.holding.note(item, 1.4)
        note.name, note.sure, note.printed = "wine bottle", 0.9, "Rioja"
        with patch.object(ui.inspect, "start"):
            ui.examine(self.frame, [item], hands, 1.5)
        with patch.object(ui.view, "compose") as compose:
            ui.show(self.frame, [], 1.5)
        state = compose.call_args.args[2]
        self.assertEqual((state["title"], state["held"]), ("wine bottle", True))
        self.assertEqual(state["printed"], "Rioja")

    def test_the_pointing_hand_holds_nothing(self):
        ui, item = self.ui, thing()
        hands = [(hand(600, 400), np.ones(21), (False,) * 5)]
        ui.hand_ids, ui.point_uid = [7], 7
        ui.pointer = np.zeros(2), np.array([600.0, 300.0]), None
        for now in (1.0, 1.4, 1.8):
            ui.examine(self.frame, [item], hands, now)
        self.assertIsNone(ui.held)


if __name__ == "__main__":
    unittest.main()
