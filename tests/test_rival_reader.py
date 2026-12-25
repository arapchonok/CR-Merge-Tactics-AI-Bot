"""Rival boards from recorded scouts that the template bank and the colour rules misread (December 2026)."""

import json
import os
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from mt_battle_board import read_enemy_battle_board
from mt_rival_reader import BADGE_H, BADGE_W, COLOUR_DIM, RivalReader, colour_features
from mt_vision import ScreenReader

FIXTURES = Path(__file__).parent / "fixtures"
BOARDS = json.loads((FIXTURES / "rival_boards.json").read_text(encoding="utf8"))


def frame(name):
    strip = cv2.imread(str(FIXTURES / name))[:, :, ::-1]
    full = np.zeros((1094, 608, 3), np.uint8)
    top = BOARDS[name]["top"]
    full[top : top + len(strip)] = strip
    return full


class TestRecordedRivalBoards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = ScreenReader()

    def read(self, name):
        _, board = self.reader._read_scouting_board_and_traits(frame(name))
        return {f"{h.row},{h.col}": [s.troop_id, s.stars] for h, s in board.items() if s.occupied}

    def test_every_unit_and_star_is_read(self):
        for name, spec in BOARDS.items():
            with self.subTest(name, source=spec["source"]):
                self.assertEqual(self.read(name), spec["units"])

    def test_dummy_is_not_a_skeleton_king(self):
        self.assertEqual(self.read("rival_board_2.png")["0,2"], ["trait_dummy", 1])

    def test_pearl_badge_is_four_stars(self):
        self.assertEqual(self.read("rival_board_3.png")["0,2"], ["knight", 4])

    def test_switch_returns_to_the_older_readers(self):
        with mock.patch.dict(os.environ, {"MT_RIVAL_READER": "0"}):
            self.assertIsNone(RivalReader.load())
            old = ScreenReader()
        _, board = old._read_scouting_board_and_traits(frame("rival_board_3.png"))
        self.assertEqual({f"{h.row},{h.col}" for h in board}, set(BOARDS["rival_board_3.png"]["units"]))
        self.assertNotEqual(next(s.stars for h, s in board.items() if (h.row, h.col) == (0, 2)), 4)

    def test_battle_start_board_uses_it_too(self):
        got = read_enemy_battle_board(frame("rival_board_2.png"), self.reader)
        self.assertEqual(got["0,2"]["troop_id"], "trait_dummy")
        self.assertEqual(got["3,3"]["stars"], 4)


class TestRivalReaderRules(unittest.TestCase):
    def reader(self, gap):
        """Prefers 'knight' over 'witch' by ``gap`` whatever the crop shows."""
        w = np.zeros((1280 + COLOUR_DIM + 1, 3), np.float32)
        w[-1] = 0.5 + gap, 0.5, 0.0
        return RivalReader(w, ["knight", "witch", ""])

    def settle(self, reader, bank):
        crops = [np.zeros((64, 48, 3), np.uint8)] * len(bank)
        return reader.settle(np.zeros((len(bank), 1280), np.float32), crops, bank)

    def test_names_and_corrects_only_when_sure(self):
        self.assertEqual(self.settle(self.reader(0.3), [None, "witch"]), ["knight", "knight"])
        self.assertEqual(self.settle(self.reader(0.05), [None, "witch"]), [None, "witch"])

    def test_hidden_unit_stays_unknown(self):
        reader = self.reader(0.3)
        reader.ids = ["", "witch", "knight"]
        self.assertEqual(self.settle(reader, ["bomber"]), [None])

    def test_no_units(self):
        self.assertEqual(self.settle(self.reader(0.3), []), [])

    def test_cut_off_badge_keeps_the_older_reading(self):
        reader = RivalReader.load()
        whole = np.zeros((BADGE_H, BADGE_W, 3), np.uint8)
        self.assertEqual(reader.stars([whole[:, 5:]], [3]), [3])
        self.assertEqual(reader.stars([], []), [])

    def test_missing_file_falls_back_to_the_bank(self):
        self.assertIsNone(RivalReader.load(FIXTURES / "no_such_file.npz"))

    def test_crop_cut_by_the_frame_edge(self):
        crops = [np.full((40, 30, 3), 200, np.uint8), np.zeros((0, 48, 3), np.uint8)]
        self.assertEqual(colour_features(crops).shape, (2, COLOUR_DIM))


if __name__ == "__main__":
    unittest.main()
