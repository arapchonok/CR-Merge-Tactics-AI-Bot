"""Offline checks for scout health bars touching stars, badges or other artwork."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import unittest

import cv2
import numpy as np

from contracts import HexCoord
from mt_layout import CLIENT_HEIGHT, CLIENT_WIDTH
from mt_vision import ScreenReader

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "assets/scouts_heldout.json"
VISION = ROOT / "runs/dd2/vision"


class ScoutBarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = ScreenReader()

    def scan(self, *red_rects):
        frame = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
        for x, y, w, h in red_rects:
            frame[y:y+h, x:x+w] = (230, 15, 20)
        self.reader.reset_match_cache()
        _, cells = self.reader._read_scouting_board_and_traits(frame)
        return set(cells)

    def test_badge_attached_above_or_below(self):
        for y in (393, 410):
            with self.subTest(y=y):
                cells = self.scan((180, 404, 36, 6), (210, y, 9, 11))
                self.assertEqual(cells, {HexCoord(3, 0)})

    def test_standard_bar_keeps_its_cell(self):
        self.assertEqual(self.scan((180, 404, 36, 6), (242, 404, 36, 6),
                                   (272, 410, 7, 12)), {HexCoord(3, 0), HexCoord(3, 1)})

    def test_red_sprite_and_thin_streak_are_not_bars(self):
        self.assertFalse(self.scan((180, 404, 45, 17), (242, 404, 41, 3), (255, 407, 11, 14)))

    def test_disconnected_pixels_cannot_complete_a_bar(self):
        self.assertFalse(self.scan((180, 404, 18, 18), (198, 404, 20, 2), (204, 411, 13, 9)))


class RecordedScoutTests(unittest.TestCase):
    def test_rosters_diagnostic_only(self):
        # Development data, not a promotion gate. Preserve every reviewed annotation.
        if not LABELS.is_file() or not (VISION / "scout_index.npz").is_file():
            self.skipTest("local Dec 13 recordings and trained index required")
        import importlib.util
        if importlib.util.find_spec("onnxruntime") is None:
            self.skipTest("add runs/dd2/deps to PYTHONPATH to run recorded scout checks")
        from dd2.vision import VisionFusion
        data = json.loads(LABELS.read_text(encoding="utf-8"))
        session = data["session"]
        base = ROOT / "runs/flight_recorder" / session
        if not base.is_dir():
            self.skipTest("local Dec 13 scout session required")
        reader = ScreenReader()
        reader.capture_unit_patches = True
        fusion = VisionFusion(VISION)
        self.assertFalse(any(g.startswith(session + "/") for g in fusion.scout_index.groups))
        self.assertEqual(len(data["records"]), 107)
        seen = set()
        exact = matched = expected = detected = 0
        misses = []
        for file, digest, roster in data["records"]:
            self.assertNotIn(file, seen)
            seen.add(file)
            raw = (base / file).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), digest, file)
            rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(raw, np.uint8), 1), cv2.COLOR_BGR2RGB)
            reader.reset_match_cache()
            fusion.reset()
            obs = reader.read(rgb)
            pred = fusion.observe(obs, reader.last_unit_patches, 0, 0.)
            # Count duplicates, extras, missing entities and abstentions. No slot/star claim.
            actual = Counter(c.troop_id for c in pred.scouted_board_slots.values() if c.occupied)
            target = Counter(roster)
            expected += len(roster)
            detected += sum(actual.values())
            matched += sum((actual & target).values())
            if actual == target:
                exact += 1
            else:
                misses.append((file, dict(target - actual), dict(actual - target)))
        print(f"Dec 13 diagnostic: exact={exact}/{len(seen)}, matched={matched}/{expected}, "
              f"detected={detected}; misses={misses}")
        self.assertGreaterEqual(exact * 10, len(seen) * 9)
        self.assertGreaterEqual(matched, 531)


if __name__ == "__main__":
    unittest.main()
