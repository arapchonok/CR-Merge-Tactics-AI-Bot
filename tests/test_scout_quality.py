"""Scout quality (Dec 15): implausible star reads by round, sampled proxies for unread sprites."""

from __future__ import annotations

import random
import unittest
from types import SimpleNamespace

from contracts import HexCoord, MatchShadowState, ScreenMode, ScreenObservation, SlotReading
from mt_brain import RoyaleKingBrain, _plausible_scout
from mt_data import max_plausible_stars, plausible_stars
from mt_search import _ROW_MIX, _resolve_enemy_proxies, sim_units_from_fr, win_forecast
from mt_sim import SimUnit


class TestPlausibleStars(unittest.TestCase):
    def test_caps_by_round(self) -> None:
        self.assertEqual([max_plausible_stars(r) for r in (1, 2, 4, 5, 9)], [2, 3, 3, 4, 4])
        self.assertEqual(max_plausible_stars(None), 4)  # unknown round: trust the read

    def test_implausible_reads_become_two_stars(self) -> None:
        self.assertEqual(plausible_stars(4, 3), 2)  # recordings: musketeer "4*" was a bronze 1*
        self.assertEqual(plausible_stars(3, 1), 2)
        self.assertEqual(plausible_stars(4, 6), 4)
        self.assertEqual(plausible_stars(3, 3), 3)
        self.assertIsNone(plausible_stars(None, 3))

    def test_scout_obs_and_fr_boards_are_corrected(self) -> None:
        obs = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=3, scouted_board_slots={
            HexCoord(3, 1): SlotReading(True, 4, "musketeer"), HexCoord(3, 0): SlotReading(True, 2, "magic_archer")})
        fixed = _plausible_scout(obs, 3).scouted_board_slots
        self.assertEqual((fixed[HexCoord(3, 1)].stars, fixed[HexCoord(3, 0)].stars), (2, 2))
        self.assertIs(_plausible_scout(obs, 6), obs)
        board = {"3,1": {"troop_id": "musketeer", "stars": 4}}
        self.assertEqual(sim_units_from_fr(board, 3)[0].stars, 2)
        self.assertEqual(sim_units_from_fr(board)[0].stars, 4)

    def test_brain_remembers_the_corrected_scout(self) -> None:
        brain = RoyaleKingBrain()
        st = MatchShadowState(ruler="dagger_duchess", round_number=3)
        obs = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=3, scouted_opponent_slot=2,
                                scouted_board_slots={HexCoord(3, 1): SlotReading(True, 4, "musketeer")})
        brain.remember_scout(obs, st, 2)
        self.assertEqual(brain._scouts_by_slot[2][1].scouted_board_slots[HexCoord(3, 1)].stars, 2)


class TestSampledProxies(unittest.TestCase):
    ENEMY = (SimUnit("unknown", 2, (0, 2)), SimUnit("unknown", 1, (3, 2)), SimUnit("knight", 1, (0, 1)))

    def test_fixed_without_rng_and_drawn_from_the_row_mix_with_it(self) -> None:
        rnd = SimpleNamespace(round_number=2)
        a = _resolve_enemy_proxies(self.ENEMY, rnd)
        self.assertEqual(a, _resolve_enemy_proxies(self.ENEMY, rnd))
        rng = random.Random(1)
        draws = {_resolve_enemy_proxies(self.ENEMY, rnd, rng)[0].troop_id for _ in range(40)}
        self.assertGreater(len(draws), 3)
        self.assertTrue(draws <= set(_ROW_MIX[("front", False)]))
        self.assertNotIn("knight", draws)  # not a second copy of a seen troop
        back = {_resolve_enemy_proxies(self.ENEMY, rnd, rng)[1].troop_id for _ in range(40)}
        self.assertTrue(back <= set(_ROW_MIX[("back", False)]))
        self.assertEqual(_resolve_enemy_proxies(self.ENEMY, rnd, rng)[0].stars, 2)

    def test_forecast_is_repeatable(self) -> None:
        ours = sim_units_from_fr({"0,2": {"troop_id": "valkyrie", "stars": 2}, "3,2": {"troop_id": "archer", "stars": 2}})
        a = win_forecast(ours, self.ENEMY, round_number=2, samples=8)
        b = win_forecast(ours, self.ENEMY, round_number=2, samples=8)
        self.assertEqual((a["p_win"], a["hp"]), (b["p_win"], b["hp"]))
        self.assertEqual(a["unknown"], 2)


class TestPlacementRecheck(unittest.TestCase):
    """Cheap (2-rollout) placement search re-checks its pick with full rollouts before moving."""

    def run_search(self, full_gain):
        from unittest.mock import patch
        import mt_brain
        from contracts import OwnedUnit
        brain = RoyaleKingBrain(placement_search=False)
        st = MatchShadowState(ruler="royal_king", round_number=5,
                              board={HexCoord(0, 2): OwnedUnit("knight"), HexCoord(3, 2): OwnedUnit("archer")})
        occupied = [HexCoord(0, 2), HexCoord(3, 2)]
        base = None

        def fake(units, opp, *, n_rollouts, **kw):
            nonlocal base
            key = tuple(units)
            if base is None:
                base = key
            moved = key != base
            return SimpleNamespace(score=(0.1 if n_rollouts == 2 else full_gain) if moved else 0.0)

        with patch.object(mt_brain, "estimate_matchup", side_effect=fake), \
                patch.object(mt_brain, "_eval_indexed_placement", return_value=0.0):
            return brain._search_placement_move(
                None, st, occupied=occupied, empty_coords=[HexCoord(0, 1), HexCoord(3, 1)],
                sigs=[("knight", 1, ""), ("archer", 1, "")], rgs=[0, 0], noble_indices=[],
                assassin_threat=False, dummy_hex_idxs=[], special_tiles=None, special_tiles_by_idx=None,
                opp_boards=[(SimUnit("pekka", 2, (0, 2)),)], counter_pos_only=False, round_number=5)

    def test_gain_that_does_not_hold_up_is_dropped(self) -> None:
        self.assertIsNone(self.run_search(full_gain=0.01))

    def test_gain_that_holds_up_moves(self) -> None:
        act = self.run_search(full_gain=0.12)
        self.assertIsNotNone(act)
        self.assertIn("+0.12", act.reason)


if __name__ == "__main__":
    unittest.main()
