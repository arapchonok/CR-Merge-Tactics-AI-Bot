"""Enemy badges only. Recorded cases are regression examples, not a holdout."""
from pathlib import Path
import hashlib
import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from contracts import HexCoord
from mt_vision import ScreenReader, _classify_scout_stars, _classify_stars, _scout_bar_offset


ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = ROOT / "runs" / "flight_recorder"
# Visually reviewed stars, rows 0..3 in scouted coordinates. Include all
# visible cells on the selected frames, including a bar the reader misses.
EVENING = {
    "0226": "3331. ..... ..... 34...",
    "0582": ".223. ..... ..... 23.12",
    "0913": "2.3.. ..... ..3.3 4.3..",
    "0964": "..33. ..... ..3.3 4.3..",
    "1124": ".122. ..... ..... .111.",
    "1240": "..... ..... .2..2 33134",
    "1539": "..... ..... .2.2. 1232.",
    "1573": "..... ..... .22.2 2332.",
    "1602": "..... ..... .22.2 2332.",
    "1678": "..... ..... ..... .1.1.",
    "1830": ".2.1. ..1.. ....2 .12..",
    "1928": ".242. ..... .4... ..3.3",
    "1991": ".342. ..... .4... ..3.3",
    "2020": ".342. ..... .4... ..3.3",
}


def decode_stars(grid):
    return {HexCoord(r, c): int(star)
            for r, row in enumerate(grid.split())
            for c, star in enumerate(row) if star != "."}


class ScoutBadgeTests(unittest.TestCase):
    def test_tall_sprite_needs_a_continuous_bar(self):
        broken = np.r_[np.ones(20), np.zeros(5), np.ones(20)].astype(bool)
        self.assertIsNone(_scout_bar_offset(broken, 31))
        attached = np.r_[np.zeros(11), np.ones(34), np.zeros(9)].astype(bool)
        self.assertEqual(_scout_bar_offset(attached, 31), 11)

    def test_adjacent_red_label_does_not_override_silver(self):
        rgb = np.zeros((15, 24, 3), np.uint8)
        rgb[2:12, :7] = (220, 30, 50)
        rgb[4:10, 11:23] = (172, 190, 194)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        self.assertEqual(_classify_stars(hsv), 1)
        self.assertEqual(_classify_scout_stars(rgb, hsv), 2)

    def test_incomplete_or_flat_patch_preserves_baseline(self):
        for shape in ((15, 24, 3), (15, 12, 3)):
            rgb = np.full(shape, (172, 190, 194), np.uint8)
            rgb[:, :7] = (220, 30, 50)
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            self.assertEqual(_classify_scout_stars(rgb, hsv), _classify_stars(hsv))


class RecordedScoutBadgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = ScreenReader()

    def read(self, path):
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        self.reader.reset_match_cache()
        _, cells = self.reader._read_scouting_board_and_traits(rgb)
        return {h: s.stars for h, s in cells.items() if s.occupied}

    def test_evening_scouts(self):
        frames = RECORDINGS / "session_rec24" / "frames"
        if not frames.is_dir():
            self.skipTest("local evening recordings required")
        misses = {}
        for number, grid in EVENING.items():
            (path,) = frames.glob(f"f{number}_*_scout_enemy_item.jpg")
            actual = self.read(path)
            expected = decode_stars(grid)
            self.assertFalse(actual.keys() - expected.keys(), number)
            for cell, star in expected.items():
                if actual.get(cell) != star:
                    misses[number, cell] = (star, actual.get(cell))
        self.assertFalse(misses)

    def test_first_match(self):
        self.check_match("scout_stars.json", 0, 9, 40)

    def test_second_match(self):
        self.check_match("scout_stars_m1.json", 1, 8, 31)

    def test_third_match(self):
        self.check_match("scout_stars_m2.json", 2, 8, 33)

    def check_match(self, filename, generation, frame_count, cell_count):
        labels = Path(__file__).parent / "fixtures" / filename
        fixture = json.loads(labels.read_text(encoding="utf-8"))
        frames = RECORDINGS / fixture["session"] / "frames"
        if not frames.is_dir():
            self.skipTest("local Dec 14 recordings required")
        records = fixture["records"]
        self.assertEqual(len(records), frame_count)
        self.assertEqual({name for name, _, _ in records},
                         {p.name for p in frames.glob(f"*_m{generation}_*_scout_enemy_item.jpg")})
        total = old_correct = new_correct = old_exact = new_exact = 0
        misses = {}
        for name, digest, grid in records:
            path = frames / name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
            expected = decode_stars(grid)
            # The original reader discarded components taller than 26 px
            # and sampled the badge at the left edge of the entire component.
            with patch("mt_vision._scout_bar_offset", lambda core, h: 0 if h <= 26 else None), \
                    patch("mt_vision._classify_scout_stars", lambda rgb, hsv: _classify_stars(hsv)):
                old = self.read(path)
            new = self.read(path)
            self.assertFalse(new.keys() - expected.keys(), name)
            old_exact += old == expected
            new_exact += new == expected
            for cell, star in expected.items():
                total += 1
                old_correct += old.get(cell) == star
                new_correct += new.get(cell) == star
                if new.get(cell) != star:
                    misses[name[:5], cell] = (star, new.get(cell))
        print(f"Dec 14 m{generation} scout stars: {old_correct}/{total} -> {new_correct}/{total}, "
              f"exact boards {old_exact}/{len(records)} -> {new_exact}/{len(records)}, "
              f"misses={misses}")
        self.assertEqual(total, cell_count)
        self.assertGreaterEqual(new_correct, old_correct)
        self.assertFalse(misses)

    def test_existing_badge_labels(self):
        labels = ROOT / "assets" / "dd2_badges.json"
        if not labels.is_file():
            self.skipTest("local badge labels required")
        records = json.loads(labels.read_text(encoding="utf-8"))["records"]
        if not all((RECORDINGS / s / f).is_file() for s, f, *_ in records):
            self.skipTest("local historical recordings required")
        boards = {}
        misses = []
        for session, file, coord, _, star in records:
            path = RECORDINGS / session / file
            if path not in boards:
                boards[path] = self.read(path)
            cell = HexCoord(*map(int, coord.split(",")))
            actual = boards[path].get(cell)
            if actual != star:
                misses.append((file, coord, star, actual))
        self.assertGreaterEqual(len(records), 215)
        self.assertLessEqual(len(misses), 1, misses)
        self.assertTrue(all(star == 3 and actual == 1 for _, _, star, actual in misses), misses)


if __name__ == "__main__":
    unittest.main()
