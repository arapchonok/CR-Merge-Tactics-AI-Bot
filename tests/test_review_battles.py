"""Only matched, unassisted observations belong in the manual review index."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import duchess
from tools.combat_data_v3 import SEALED_HOLDOUT_SESSION
from tools.review_battles import session_queue, write_review


class TestReviewBattles(unittest.TestCase):
    def test_skip_holdout_before_reading(self):
        with patch("tools.review_battles.records", side_effect=AssertionError):
            self.assertEqual(session_queue(Path(SEALED_HOLDOUT_SESSION)), [])

    def test_match_scout_to_target_and_ignore_manual_or_duplicate_frames(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            s = root / "session_rec38"
            (s / "frames").mkdir(parents=True)
            for name in ("a.jpg", "b.jpg", "c.jpg"):
                (s / "frames" / name).touch()
            events = [
                dict(event="keyframe", category="scout_enemy_item", opponent_slot=0,
                     file="frames/a.jpg", scouted_board={"0,1": dict(troop_id="knight", stars=2)}),
                dict(event="keyframe", category="scout_enemy_item", opponent_slot=1,
                     file="frames/b.jpg", scouted_board={"0,1": dict(troop_id="knight", stars=1)}),
                dict(event="win_forecast", phase="final", opponent_slot=1, p_win=.99),
                dict(event="keyframe", category="battle_start", file="frames/c.jpg", next_opponent_slot=0,
                     enemy_board_battle={"0,1": dict(troop_id="knight", stars=3)}),
                dict(event="match_end", place=3, ruler="dagger_duchess", hp=1,
                     terminal_combat={"prev_round_board": {"0,0": dict(troop_id="pekka")}}),
            ]
            records = [dict(e, match_generation=gen, round=6, manual=(gen == 1))
                       for gen in (0, 1, 2) for e in events]
            records.append(dict(events[3], match_generation=2, round=6))
            (s / "telemetry.jsonl").write_text("".join(json.dumps(e)+"\n" for e in records))
            rows = session_queue(s)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["scout"], "frames/a.jpg")
            self.assertEqual(rows[0]["star_changes"], ["knight 2→3★"])
            self.assertIsNone(rows[0]["forecast"])
            self.assertIsNone(rows[0]["hp_after"])
            write_review(rows, [s], root / "output", root)
            html = (root / "output/review.html").read_text(encoding="utf-8")
            self.assertIn("frames/a.jpg", html)
            self.assertIn("frames/c.jpg", html)
            self.assertNotIn("frames/b.jpg", html)

    def test_historical_pair_does_not_authorize_release(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "old.json"
            path.write_text(json.dumps({"rules": duchess.VERSION, "pairs": [{}]}))
            row = dict(seed=1, candidate=dict(place=1), baseline=dict(place=3))
            with patch.object(duchess, "play_pair", return_value=row), \
                    patch("tools.train_selfplay.placement_gate", return_value=True):
                result = duchess.benchmark(1, 1, 1, reference=path)
            self.assertFalse(result["pass_gate"])
            self.assertEqual(result["comparison"], "historical")
