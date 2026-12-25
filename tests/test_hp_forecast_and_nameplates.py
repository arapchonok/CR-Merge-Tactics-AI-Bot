"""Opponent identity by nameplate (the top panel re-sorts by HP every round) and the
calibrated per-outcome HP forecast."""

from __future__ import annotations

import unittest

import numpy as np

from mt_bot import MergeTacticsBot
from mt_search import calibrated_damage, sim_units_from_fr, win_forecast
from mt_vision import NAMEPLATE_H, NAMEPLATE_W, match_nameplate, nameplate_signature, nameplate_similarity


def _plate(seed: int) -> str:
    """Synthetic nameplate: random 'text' strokes on a dark plate, as nameplate_signature sees it."""
    rng = np.random.default_rng(seed)
    hsv = np.zeros((120, 608, 3), np.uint8)
    hsv[98:114, 8:144, 2] = 40
    for _ in range(6):
        x = int(rng.integers(20, 120))
        hsv[100:112, x : x + int(rng.integers(3, 9)), 2] = 230
    return nameplate_signature(hsv, 0, 152)


class TestNameplates(unittest.TestCase):
    def test_signature_shape_and_self_similarity(self) -> None:
        a = _plate(1)
        self.assertEqual(len(a), NAMEPLATE_W * NAMEPLATE_H)
        self.assertGreater(nameplate_similarity(a, a), 0.99)
        self.assertLess(nameplate_similarity(a, _plate(2)), 0.85)
        self.assertEqual(nameplate_similarity(a, None), 0.0)

    def test_blank_plate_has_no_signature(self) -> None:
        hsv = np.zeros((120, 608, 3), np.uint8)
        self.assertIsNone(nameplate_signature(hsv, 0, 152))

    def test_match_needs_a_unique_strong_hit(self) -> None:
        a, b, c = _plate(1), _plate(2), _plate(3)
        self.assertEqual(match_nameplate(a, {"1": {"name": c}, "3": {"name": a}, "2": {"name": b}}), "3")
        self.assertIsNone(match_nameplate(a, {"1": {"name": b}, "2": {"name": c}}))
        self.assertIsNone(match_nameplate(a, {"1": {"name": a}, "2": {"name": a}}))  # ambiguous

    def test_opponent_hp_follows_the_player_after_the_panel_resorts(self) -> None:
        kk, wolf, kris = _plate(1), _plate(2), _plate(3)
        before = {"0": {"hp": 10, "is_self": True}, "1": {"hp": 10, "name": kk}, "2": {"hp": 8, "name": wolf},
                  "3": {"hp": 7, "name": kris}}
        after = {"0": {"hp": 10, "is_self": True}, "1": {"hp": 7, "name": kris}, "2": {"hp": 7, "name": kk},
                 "3": {"hp": 4, "name": wolf}}
        # We fought slot 2 (wolfly, 8 HP): by slot the "after" would be kk's 7 -> wrong.
        self.assertEqual(MergeTacticsBot._resolve_next_opponent_hp(2, before, after, wolf), (8, 4))
        self.assertEqual(MergeTacticsBot._resolve_next_opponent_hp(2, before, after), (8, 7))  # legacy path

    def test_merge_does_not_inherit_from_another_player(self) -> None:
        a, b = _plate(1), _plate(2)
        merged = MergeTacticsBot._merge_fr_opponents({"1": {"hp": 9, "name": a}}, {"1": {"hp": None, "name": b}})
        self.assertIsNone(merged["1"]["hp"])
        merged = MergeTacticsBot._merge_fr_opponents({"1": {"hp": 9, "name": a}}, {"1": {"hp": None, "name": a}})
        self.assertEqual(merged["1"]["hp"], 9)


class TestCalibratedDamage(unittest.TestCase):
    CAL = {"dealt": {"features": ["win_hp", "enemy_n"], "w": [2.0, 0.4, 0.0], "raw_mean": 3.4},
           "lost": {"features": ["loss_hp", "enemy_n"], "w": [2.4, 0.1, 0.1], "raw_mean": 4.2}}

    def test_linear_map_and_caps(self) -> None:
        dw, dl = calibrated_damage({"win_hp": 5.0, "loss_hp": 4.0, "team_n": 3, "enemy_n": 3}, self.CAL)
        self.assertAlmostEqual(dw, 4.0)
        self.assertAlmostEqual(dl, 3.1)
        dw, _ = calibrated_damage({"win_hp": 9.0, "loss_hp": 4.0, "team_n": 2, "enemy_n": 3}, self.CAL)
        self.assertEqual(dw, 3.0)  # at most 1 + our troops

    def test_no_sampled_win_uses_the_training_mean(self) -> None:
        dw, _ = calibrated_damage({"win_hp": 0.0, "loss_hp": 4.0, "team_n": 5, "enemy_n": 3}, self.CAL)
        self.assertAlmostEqual(dw, 2.0 + 0.4 * 3.4)

    def test_without_calibration_the_raw_values_pass_through(self) -> None:
        self.assertEqual(calibrated_damage({"win_hp": 3.5, "loss_hp": 0.0}, {}), (3.5, None))

    def test_forecast_reports_both_outcomes(self) -> None:
        ours = sim_units_from_fr({"0,2": {"troop_id": "knight", "stars": 2}, "3,2": {"troop_id": "archer", "stars": 2}})
        enemy = sim_units_from_fr({"0,2": {"troop_id": "valkyrie", "stars": 1}, "3,2": {"troop_id": "bomber", "stars": 1}})
        fc = win_forecast(ours, enemy, round_number=2, samples=8)
        for key in ("win_hp", "loss_hp", "dmg_win", "dmg_loss"):
            self.assertIn(key, fc)
        if fc["win_hp"]:
            self.assertLessEqual(fc["win_hp"], 1 + fc["team_n"])


class TestBenchmarkMetrics(unittest.TestCase):
    def test_margin_and_metrics(self) -> None:
        from tools.sim_benchmark import Round, metrics

        rows = [Round("a", "s", 2, "label", (), (), ("", ""), None, 1.0, dealt=3),
                Round("b", "s", 2, "label", (), (), ("", ""), None, 0.0, lost=4)]
        rows[0].sim = {"p": 0.8, "margin": 2.0, "dealt_if_win": 3.5, "lost_if_loss": 4.0}
        rows[1].sim = {"p": 0.3, "margin": -2.0, "dealt_if_win": 3.0, "lost_if_loss": 5.0}
        self.assertEqual((rows[0].margin, rows[1].margin), (3, -4))
        m = metrics(rows)
        self.assertEqual(m["auc"], 1.0)
        self.assertEqual((m["dealt_real"], m["dealt_sim"], m["lost_real"], m["lost_sim"]), (3, 3.5, 4, 5.0))


if __name__ == "__main__":
    unittest.main()
