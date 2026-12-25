"""Comprehensive unit and performance tests for `mt_belief.py` (Stage 3A)."""

from __future__ import annotations

import math
import time
import unittest
from types import SimpleNamespace

from contracts import (
    SHARED_POOL_COPIES,
    HexCoord,
    MatchShadowState,
    OpponentSlotReading,
    OwnedUnit,
    ScreenMode,
    ScreenObservation,
    ShopOffer,
    SlotReading,
)
from mt_belief import (
    BASE_24,
    BASE_24_TROOP_IDS,
    QUEST_UNLOCK_TROOP_IDS,
    QUEST_UNLOCK_TROOPS,
    BeliefPoolTracker,
    MysteryShopValuation,
    active_catalog,
    copies_for_stars,
    hypergeom_at_least,
)
from mt_data import BOARD_MODIFIER_IDS, BUILDING_MODIFIER_IDS, TROOPS


class TestCatalogAndProfile(unittest.TestCase):
    def test_base_24_and_quest_unlock_partition(self) -> None:
        self.assertEqual(BASE_24, BASE_24_TROOP_IDS)
        self.assertEqual(QUEST_UNLOCK_TROOPS, QUEST_UNLOCK_TROOP_IDS)
        self.assertEqual(len(BASE_24), 24)
        self.assertEqual(
            QUEST_UNLOCK_TROOPS,
            frozenset(
                {"barbarian", "royal_giant", "goblin_demolisher", "giant_skeleton", "executioner"}
            ),
        )
        self.assertTrue(BASE_24.isdisjoint(QUEST_UNLOCK_TROOPS))
        self.assertEqual(BASE_24 | QUEST_UNLOCK_TROOPS, frozenset(TROOPS.keys()))

    def test_copies_for_stars_mapping_and_guards(self) -> None:
        self.assertEqual(copies_for_stars(1), 1)
        self.assertEqual(copies_for_stars(2), 2)
        self.assertEqual(copies_for_stars(3), 4)
        self.assertEqual(copies_for_stars(4), 8)
        self.assertEqual(copies_for_stars(5), 8)
        self.assertEqual(copies_for_stars(0), 0)
        self.assertEqual(copies_for_stars(-2), 0)
        self.assertEqual(copies_for_stars(None), 0)
        self.assertEqual(copies_for_stars(True), 0)

    def test_active_catalog_normalization_and_filtering(self) -> None:
        self.assertEqual(active_catalog(), set(BASE_24))
        self.assertEqual(active_catalog(set()), set(BASE_24))

        cat = active_catalog(
            ["Royal-Giant", " executioner ", "unknown", "mortar", "trait_dummy", "bogus_unit"],
            extra_observed=["Barbarian", "x_bow"],
        )
        self.assertEqual(len(cat), 27)
        self.assertIn("royal_giant", cat)
        self.assertIn("executioner", cat)
        self.assertIn("barbarian", cat)
        for bad in ("unknown", "mortar", "trait_dummy", "x_bow", "bogus_unit"):
            self.assertNotIn(bad, cat)

    def test_tracker_active_catalog_uses_tracked_when_none_and_explicit_when_given(self) -> None:
        tracker = BeliefPoolTracker()
        self.assertEqual(tracker.active_catalog(None), set(BASE_24))

        state = MatchShadowState(round_number=3, unlocked_quest_troops={"barbarian"})
        tracker.update_from_state(state)
        self.assertIn("barbarian", tracker.active_catalog(None))
        self.assertEqual(len(tracker.active_catalog()), 25)
        self.assertEqual(len(tracker.active_catalog(set())), 24)
        self.assertNotIn("barbarian", tracker.active_catalog(set()))
        self.assertEqual(len(tracker.active_catalog({"executioner"})), 25)

    def test_auto_discovery_of_quest_unlocks_across_all_sources(self) -> None:
        # 1. Board & bench
        t1 = BeliefPoolTracker()
        t1.update_from_state(
            MatchShadowState(
                round_number=4,
                board={HexCoord(0, 1): OwnedUnit("giant_skeleton", 2)},
                bench=[OwnedUnit("goblin_demolisher", 1), None, None, None, None],
                opponent_pool_taken={"executioner": 1, "barbarian": 0},
            )
        )
        cat1 = t1.active_catalog()
        self.assertIn("giant_skeleton", cat1)
        self.assertIn("goblin_demolisher", cat1)
        self.assertIn("executioner", cat1)
        self.assertNotIn("barbarian", cat1)

        # 2. ScreenObservation shop, bench_slots, board_slots, scouted_board_slots, and opp popup
        t2 = BeliefPoolTracker()
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            shop=(ShopOffer(0, "royal_giant", 4, True), ShopOffer(1), ShopOffer(2)),
            bench_slots=(
                SlotReading(True, 1, "barbarian"),
                SlotReading(),
                SlotReading(),
                SlotReading(),
                SlotReading(),
            ),
            board_slots={HexCoord(0, 0): SlotReading(True, 1, "giant_skeleton")},
            scouted_board_slots={HexCoord(0, 2): SlotReading(True, 2, "goblin_demolisher")},
        )
        opps = (OpponentSlotReading(1, alive=True, hp=6, popup_troop_id="executioner", popup_stars=2),)
        t2.update_from_state(MatchShadowState(round_number=4), opponents=opps, obs=obs)
        self.assertEqual(t2.active_catalog(), set(TROOPS.keys()))


class TestVisibleSubtractionsAndElimination(unittest.TestCase):
    def test_star_tier_subtractions_and_clamping(self) -> None:
        tracker = BeliefPoolTracker()
        state = MatchShadowState(
            round_number=4,
            bench=[OwnedUnit("knight", 1), None, None, None, None],
            board={HexCoord(0, 1): OwnedUnit("knight", 2), HexCoord(0, 2): OwnedUnit("archer", 3)},
            opponent_pool_taken={"knight": 4, "archer": 6},
        )
        tracker.update_from_state(
            state,
            shop=(ShopOffer(0, "knight", 2, True), ShopOffer(1), ShopOffer(2)),
        )
        # knight: 1 + 2 + 1 (shop) + 4 = 8
        self.assertEqual(tracker.remaining_copies("knight"), 0.0)
        self.assertEqual(tracker.remaining_copies("knight", include_hidden=False), 0.0)
        # archer: 4 + 6 = 10 -> clamped to 0.0
        self.assertEqual(tracker.remaining_copies("archer"), 0.0)

    def test_board_modifiers_and_unknown_ignored(self) -> None:
        tracker = BeliefPoolTracker()
        board = {
            HexCoord(0, 0): OwnedUnit("unknown", 2),
            HexCoord(0, 1): OwnedUnit("knight", 1),
        }
        for idx, mod_id in enumerate(sorted(BOARD_MODIFIER_IDS | BUILDING_MODIFIER_IDS)):
            board[HexCoord(1 + idx // 5, idx % 5)] = OwnedUnit(mod_id, 2)

        state = MatchShadowState(
            round_number=4,
            board=board,
            bench=[OwnedUnit("unknown", 1), OwnedUnit("mortar", 1), None, None, None],
        )
        tracker.update_from_state(
            state,
            shop=(ShopOffer(0, "unknown", 3, True), ShopOffer(1, "trait_dummy", 3), ShopOffer(2)),
        )
        self.assertEqual(tracker.remaining_copies("knight"), float(SHARED_POOL_COPIES - 1))
        self.assertEqual(tracker.remaining_copies("mortar"), 0.0)
        self.assertEqual(tracker.remaining_copies("trait_dummy"), 0.0)
        self.assertEqual(tracker.remaining_copies("unknown"), 0.0)
        self.assertEqual(tracker.total_remaining_pool(), 134.0 - 1)

    def test_eliminated_opponent_returns_copies_and_clears_hidden_beliefs(self) -> None:
        tracker = BeliefPoolTracker()
        s_alive = SimpleNamespace(
            round_number=5,
            board={},
            bench=[None] * 5,
            unlocked_quest_troops=set(),
            opponent_pool_taken={"valkyrie": 4},
            opponent_traits_seen={1: {"clan", "warrior"}},
            opponent_bench_counts={1: 4},
        )
        tracker.update_from_state(s_alive, opponents=(OpponentSlotReading(1, alive=True, hp=3),))
        rem_alive = tracker.remaining_copies("valkyrie")
        self.assertLess(rem_alive, 4.0)
        self.assertGreater(tracker.opponent_hidden_probs(1).get("valkyrie", 0.0), 0.0)

        # Eliminate slot 1 (both alive=False and hp=0)
        s_elim = SimpleNamespace(
            round_number=6,
            board={},
            bench=[None] * 5,
            unlocked_quest_troops=set(),
            opponent_pool_taken={},
            opponent_traits_seen={1: {"clan", "warrior"}},
            opponent_bench_counts={1: 4},
        )
        tracker.update_from_state(s_elim, opponents=(OpponentSlotReading(1, alive=False, hp=0),))
        rem_elim = tracker.remaining_copies("valkyrie")
        self.assertEqual(rem_elim, 6.)
        self.assertGreater(rem_elim, rem_alive)
        self.assertEqual(tracker.opponent_hidden_probs(1), {})

    def test_dict_state_none_state_and_round_drop_reset(self) -> None:
        tracker = BeliefPoolTracker()
        state_dict = {
            "round_number": 6,
            "board": {HexCoord(0, 0): OwnedUnit("pekka", 3)},
            "bench": [OwnedUnit("knight", 2), None, None, None, None],
            "unlocked_quest_troops": {"barbarian"},
            "opponent_pool_taken": {"pekka": 2},
            "opponent_traits_seen": {1: {"ace"}},
            "opponent_bench_counts": {1: 3},
            "arena_modifier": "mystery_shop",
        }
        tracker.update_from_state(state_dict)
        self.assertIn("barbarian", tracker.active_catalog())
        self.assertLessEqual(tracker.remaining_copies("pekka"), 2.0)

        # New match detected by round drop (6 -> 1) clears stale state cleanly
        tracker.update_from_state({"round_number": 1})
        self.assertNotIn("barbarian", tracker.active_catalog())
        self.assertEqual(tracker.remaining_copies("pekka"), 6.)
        self.assertEqual(tracker.opponent_hidden_probs(), {})

        # state=None safety
        tracker.update_from_state(None)
        self.assertEqual(tracker.remaining_copies("knight"), float(SHARED_POOL_COPIES))

    def test_scouted_board_and_popup_fallback_no_double_count(self) -> None:
        tracker = BeliefPoolTracker()
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            scouted_board_slots={HexCoord(0, 1): SlotReading(True, 2, "valkyrie")},
            opponents=(
                OpponentSlotReading(0, is_self=True, alive=True, hp=8),
                OpponentSlotReading(1, is_next_opponent=True, alive=True, hp=7, popup_troop_id="valkyrie", popup_stars=2),
            ),
        )
        # When opponent_pool_taken already has 2, max() prevents double counting to 4
        state = MatchShadowState(round_number=4, opponent_pool_taken={"valkyrie": 2})
        tracker.update_from_state(state, obs=obs)
        self.assertEqual(tracker.remaining_copies("valkyrie", include_hidden=False), 4.0)

        # When opponent_pool_taken is empty, popup/scouted board fills in 2 copies
        tracker2 = BeliefPoolTracker()
        tracker2.update_from_state(MatchShadowState(round_number=4), obs=obs)
        self.assertEqual(tracker2.remaining_copies("valkyrie", include_hidden=False), 4.0)


class TestBayesianOpponentHiddenBeliefs(unittest.TestCase):
    def test_trait_priors_and_bench_count_shift_hidden_probs(self) -> None:
        s_high = SimpleNamespace(
            round_number=4,
            board={},
            bench=[None] * 5,
            unlocked_quest_troops=set(),
            opponent_pool_taken={},
            opponent_traits_seen={1: {"ace", "clan"}},
            opponent_bench_counts={1: 4},
        )
        s_zero = SimpleNamespace(
            round_number=4,
            board={},
            bench=[None] * 5,
            unlocked_quest_troops=set(),
            opponent_pool_taken={},
            opponent_traits_seen={1: {"ace", "clan"}},
            opponent_bench_counts={1: 0},
        )
        t_high = BeliefPoolTracker()
        t_high.update_from_state(s_high)
        p_high = t_high.opponent_hidden_probs(opponent_slot=1)

        t_zero = BeliefPoolTracker()
        t_zero.update_from_state(s_zero)
        p_zero = t_zero.opponent_hidden_probs(opponent_slot=1)

        self.assertEqual(p_zero.get("pekka", 0.0), 0.0)
        self.assertGreater(p_high.get("pekka", 0.0), p_zero.get("pekka", 0.0))
        self.assertGreater(p_high.get("valkyrie", 0.0), p_high.get("bomber", 0.0))
        for p in p_high.values():
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)

    def test_double_trait_match_beats_single_trait_match_and_exhausted_is_zero(self) -> None:
        state = MatchShadowState(
            round_number=5,
            board={HexCoord(0, 0): OwnedUnit("mega_knight", 4)},
            opponent_traits_seen={1: {"ace", "superstar"}},
        )
        tracker = BeliefPoolTracker()
        tracker.update_from_state(state, opponent_bench_counts={1: 3})
        probs = tracker.opponent_hidden_probs(1)
        # pekka has both ("ace", "superstar"), dark_prince has ("ace", "warrior"), bomber has neither
        self.assertGreater(probs["pekka"], probs["dark_prince"])
        self.assertGreater(probs["dark_prince"], probs["bomber"])
        # mega_knight has 0 remaining copies -> 0.0 hidden probability
        self.assertEqual(probs["mega_knight"], 0.0)

    def test_aggregate_hidden_probs_excludes_self_and_eliminated(self) -> None:
        opps = (
            OpponentSlotReading(0, is_self=True, alive=True, hp=8),
            OpponentSlotReading(1, alive=True, hp=6),
            OpponentSlotReading(2, alive=True, hp=5),
            OpponentSlotReading(3, alive=False, hp=0),
        )
        state = MatchShadowState(
            round_number=5,
            opponent_traits_seen={1: {"ace"}, 2: {"noble"}, 3: {"goblin"}},
        )
        tracker = BeliefPoolTracker()
        tracker.update_from_state(
            state,
            opponents=opps,
            opponent_bench_counts={0: 5, 1: 3, 2: 2, 3: 5},
        )
        self.assertEqual(tracker.opponent_hidden_probs(0), {})
        self.assertEqual(tracker.opponent_hidden_probs(3), {})
        agg = tracker.opponent_hidden_probs(None)
        p1 = tracker.opponent_hidden_probs(1)
        p2 = tracker.opponent_hidden_probs(2)
        expected_pekka = 1.0 - (1.0 - p1["pekka"]) * (1.0 - p2["pekka"])
        self.assertAlmostEqual(agg["pekka"], expected_pekka, places=12)

        # Shop reserve increases probability when requested
        agg_shop = tracker.opponent_hidden_probs(None, include_shop_reserve=True)
        self.assertGreater(agg_shop["pekka"], agg["pekka"])


class TestHypergeometricRollsAndBoundaries(unittest.TestCase):
    def test_exact_hypergeometric_formula_and_interpolation(self) -> None:
        expected = 1.0 - (math.comb(184, 3) / math.comb(192, 3))
        self.assertAlmostEqual(hypergeom_at_least(192, 8, 3, 1), expected, places=12)

        # Fractional interpolation strictly between floor and ceil
        p2 = hypergeom_at_least(100, 2.0, 6, 1)
        p25 = hypergeom_at_least(100, 2.5, 6, 1)
        p3 = hypergeom_at_least(100, 3.0, 6, 1)
        self.assertAlmostEqual(p25, 0.5 * (p2 + p3), places=12)
        self.assertLess(p2, p25)
        self.assertLess(p25, p3)

        # Multi-copy hit check
        self.assertLess(
            hypergeom_at_least(50, 6, 6, needed=2),
            hypergeom_at_least(50, 6, 6, needed=1),
        )

    def test_hypergeom_boundary_guards(self) -> None:
        self.assertEqual(hypergeom_at_least(100, 4, 3, needed=0), 1.0)
        self.assertEqual(hypergeom_at_least(0, 4, 3, needed=1), 0.0)
        self.assertEqual(hypergeom_at_least(100, 0.0, 3, needed=1), 0.0)
        self.assertEqual(hypergeom_at_least(100, 4, 0, needed=1), 0.0)
        self.assertEqual(hypergeom_at_least(100, 1.0, 3, needed=2), 0.0)
        self.assertEqual(hypergeom_at_least(20, 5, 20, needed=1), 1.0)
        self.assertEqual(hypergeom_at_least(20, 5, 16, needed=1), 1.0)

    def test_prob_hit_in_rolls_monotonicity_and_boundaries(self) -> None:
        tracker = BeliefPoolTracker()
        tracker.update_from_state(MatchShadowState(round_number=3))

        self.assertEqual(tracker.prob_hit_in_rolls("knight", rolls=0), 0.0)
        self.assertEqual(tracker.prob_hit_in_rolls("barbarian", rolls=5), 0.0)
        self.assertEqual(tracker.prob_hit_in_rolls("nonexistent_id", 3), 0.0)

        p1 = tracker.prob_hit_in_rolls("valkyrie", rolls=1)
        p3 = tracker.prob_hit_in_rolls("valkyrie", rolls=3)
        p6 = tracker.prob_hit_in_rolls("valkyrie", rolls=6)
        self.assertTrue(0.0 < p1 < p3 < p6 <= 1.0)
        self.assertLess(
            tracker.prob_hit_in_rolls("valkyrie", rolls=3, needed=2),
            p3,
        )

        tracker_low = BeliefPoolTracker()
        tracker_low.update_from_state(
            MatchShadowState(round_number=3, opponent_pool_taken={"valkyrie": 7})
        )
        self.assertGreater(p3, tracker_low.prob_hit_in_rolls("valkyrie", rolls=3))

        tracker_empty = BeliefPoolTracker()
        tracker_empty.update_from_state(
            MatchShadowState(round_number=6, board={HexCoord(0, 2): OwnedUnit("knight", 4)})
        )
        self.assertEqual(tracker_empty.prob_hit_in_rolls("knight", rolls=5), 0.0)


class TestDenialMysteryShopAndRoyaleKingEV(unittest.TestCase):
    def test_denial_value_progression_1v1_and_guards(self) -> None:
        t = BeliefPoolTracker()
        self.assertEqual(t.denial_value("nonexistent_id"), 0.0)
        self.assertEqual(t.denial_value("barbarian"), 0.0)

        vals = []
        for taken in (0, 1, 2, 3):
            t.update_from_state(MatchShadowState(round_number=6, opponent_pool_taken={"archer_queen": taken}))
            vals.append(t.denial_value("archer_queen"))
        self.assertEqual(vals[0], 0.0)
        self.assertTrue(vals[0] < vals[1] < vals[2] < vals[3])

        # Exhausted troop has 0.0 denial value (nothing left to buy/deny)
        t.update_from_state(MatchShadowState(round_number=6, opponent_pool_taken={"archer_queen": 4}))
        self.assertEqual(t.denial_value("archer_queen"), 0.0)

        # 1v1 multiplier + trait/bench alignment
        opps_1v1 = (
            OpponentSlotReading(0, is_self=True, alive=True, hp=6),
            OpponentSlotReading(1, is_next_opponent=True, alive=True, hp=5),
            OpponentSlotReading(2, alive=False, hp=0),
            OpponentSlotReading(3, alive=False, hp=0),
        )
        t_multi = BeliefPoolTracker()
        t_multi.update_from_state(
            MatchShadowState(round_number=6, opponent_pool_taken={"pekka": 4}),
            opponents=(
                OpponentSlotReading(0, is_self=True, alive=True, hp=6),
                OpponentSlotReading(1, alive=True, hp=5),
                OpponentSlotReading(2, alive=True, hp=5),
            ),
        )
        t_1v1 = BeliefPoolTracker()
        t_1v1.update_from_state(
            MatchShadowState(round_number=6, opponent_pool_taken={"pekka": 4}, opponent_traits_seen={1: {"ace"}}),
            opponents=opps_1v1,
            opponent_bench_counts={1: 4},
        )
        self.assertGreater(t_1v1.denial_value("pekka"), t_multi.denial_value("pekka"))

        # Inline state snapshot overload works without mutating t_multi
        snap_val = t_multi.denial_value(
            "pekka",
            state=MatchShadowState(round_number=7, opponent_pool_taken={"pekka": 4}),
            opponents=opps_1v1,
        )
        self.assertGreater(snap_val, 0.0)

    def test_mystery_shop_ev_valuation_and_unlocks(self) -> None:
        tracker = BeliefPoolTracker()
        tracker.update_from_state(
            MatchShadowState(
                round_number=4,
                board={HexCoord(0, 1): OwnedUnit("valkyrie", 2)},
                bench=[OwnedUnit("archer", 1), None, None, None, None],
            )
        )
        ev = tracker.mystery_shop_ev(cost=3)
        self.assertIsInstance(ev, MysteryShopValuation)
        self.assertGreater(ev.expected_cost, 3.0)
        self.assertAlmostEqual(ev.expected_elixir_gain, ev.expected_cost - 3.0, places=9)
        self.assertGreater(ev.expected_base_power, 10.0)
        self.assertGreater(ev.merge_hit_prob, 0.0)
        self.assertGreater(ev.synergy_hit_prob, ev.merge_hit_prob)
        self.assertGreater(ev.expected_value, 0.0)

        # Unlocking high-cost royal_giant (cost 4) increases expected cost vs unlocking barbarian (cost 2)
        ev_rg = tracker.mystery_shop_ev(
            state=MatchShadowState(round_number=4, unlocked_quest_troops={"royal_giant"})
        )
        ev_barb = tracker.mystery_shop_ev(
            state=MatchShadowState(round_number=4, unlocked_quest_troops={"barbarian"})
        )
        self.assertGreater(ev_rg.expected_cost, ev_barb.expected_cost)

        # Empty pool -> zeros
        exhausted = {tid: SHARED_POOL_COPIES for tid in BASE_24}
        tracker.update_from_state(MatchShadowState(round_number=8, opponent_pool_taken=exhausted))
        ev_empty = tracker.mystery_shop_ev()
        self.assertEqual(ev_empty, MysteryShopValuation(0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def test_royale_king_hold_ev_early_vs_critical_hp(self) -> None:
        tracker = BeliefPoolTracker()
        tracker.update_from_state(MatchShadowState(round_number=1))
        ev_r1_safe = tracker.royale_king_hold_ev(
            round_number=1, player_hp=10, elixir=4, target_troop_ids=("pekka", "giant")
        )
        ev_r2_crit = tracker.royale_king_hold_ev(
            round_number=2, player_hp=3, elixir=4, target_troop_ids=("pekka", "giant")
        )
        self.assertGreater(ev_r1_safe, 0.0)
        self.assertLess(ev_r2_crit, 0.0)


class TestPerformanceBudget(unittest.TestCase):
    def test_update_and_query_cycle_under_half_ms(self) -> None:
        tracker = BeliefPoolTracker()
        opps = (
            OpponentSlotReading(0, is_self=True, alive=True, hp=7),
            OpponentSlotReading(1, is_next_opponent=True, alive=True, hp=6, popup_troop_id="pekka", popup_stars=2),
            OpponentSlotReading(2, alive=True, hp=5),
            OpponentSlotReading(3, alive=False, hp=0),
        )
        state = SimpleNamespace(
            round_number=5,
            board={
                HexCoord(0, 1): OwnedUnit("knight", 2),
                HexCoord(0, 2): OwnedUnit("valkyrie", 2),
                HexCoord(3, 1): OwnedUnit("archer", 2),
                HexCoord(3, 3): OwnedUnit("princess", 1),
            },
            bench=[OwnedUnit("knight", 1), OwnedUnit("pekka", 1), None, None, None],
            unlocked_quest_troops={"barbarian", "executioner"},
            opponent_pool_taken={"pekka": 4, "valkyrie": 2},
            opponent_traits_seen={1: {"ace", "superstar"}, 2: {"noble", "ranger"}},
            opponent_bench_counts={1: 4, 2: 3},
            arena_modifier="mystery_shop",
        )
        shop = (
            ShopOffer(0, "pekka", 3, True),
            ShopOffer(1, "knight", 2, True),
            ShopOffer(2, "unknown", 3, True),
        )

        # Warmup
        tracker.update_from_state(state, opponents=opps, shop=shop)

        n_iters = 200
        t0 = time.perf_counter()
        for _ in range(n_iters):
            tracker.update_from_state(state, opponents=opps, shop=shop)
            tracker.remaining_copies("pekka")
            tracker.opponent_hidden_probs(1)
            tracker.prob_hit_in_rolls("knight", rolls=3)
            tracker.denial_value("pekka")
            tracker.mystery_shop_ev()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
        self.assertLess(elapsed_ms, 0.5, msg=f"Belief cycle took {elapsed_ms:.3f} ms (limit <0.5 ms)")


if __name__ == "__main__":
    unittest.main()
