"""Regression tests for strategic & search bugs uncovered in a recorded session.

Covers:
- Bug A1: Fake board_delta clamping when non-merge 1* replacement violates _priority_1_deploy 2*+ gate (M2 R8).
- Bug A2: Off-board 3-cost 1* singles not clearing min_buy_value=20 & 3/5->4/5 anti-thrash (M2 R7).
- Bug A3: Near-3* protection in Step 2B liquidation (M0 R9, M2 R8) & late-game 4-5 cost pivot discipline (M0 R5+).
- Bug B1: Dagger unequip -> mt_search.refine does not re-equip back onto unequipped hex (M1/M2 R3).
- Bug B2: Duchess formation lock prevents static positioning undo & auto-unlocks on board change (M1 R3).
- Bug C: Dead ghost no double-scout, mt_search.refine on dead ghost & partial scout with unknown enemy units.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

from contracts import (
    ActionKind,
    BENCH_SIZE,
    BotAction,
    HexCoord,
    MatchShadowState,
    OpponentSlotReading,
    OwnedUnit,
    ScreenMode,
    ScreenObservation,
    ShopOffer,
    SlotReading,
)
from mt_brain import BrainTuningConfig, RoyaleKingBrain
from mt_position import complete_scout, usable_scout
from mt_search import refine
from mt_sim import SimUnit


def _bench_readings(bench: list[OwnedUnit | None]) -> tuple[SlotReading, ...]:
    out: list[SlotReading] = []
    for u in bench:
        if u is None:
            out.append(SlotReading())
        else:
            out.append(
                SlotReading(
                    occupied=True,
                    stars=u.stars,
                    troop_id=u.troop_id,
                    has_item=u.item_id is not None,
                    item_id=u.item_id,
                )
            )
    while len(out) < BENCH_SIZE:
        out.append(SlotReading())
    return tuple(out[:BENCH_SIZE])


def _board_readings(board: dict[HexCoord, OwnedUnit]) -> dict[HexCoord, SlotReading]:
    return {
        c: SlotReading(
            occupied=True,
            stars=u.stars,
            troop_id=u.troop_id,
            has_item=u.item_id is not None,
            item_id=u.item_id,
        )
        for c, u in board.items()
    }


def _make_brain(*, merge_v2: bool = True, duchess_search: bool = False) -> RoyaleKingBrain:
    return RoyaleKingBrain(
        tuning=BrainTuningConfig(),
        load_default_nnue=False,
        duchess_search=duchess_search,
        merge_v2=merge_v2,
        search_budget_ms=0,
    )


class TestBugAFakeBoardDeltaChurnAndLiquidation(unittest.TestCase):
    def _m2_board(self) -> dict[HexCoord, OwnedUnit]:
        return {
            HexCoord(0, 0): OwnedUnit("knight", 2),
            HexCoord(0, 1): OwnedUnit("pekka", 2, "dagger"),
            HexCoord(0, 2): OwnedUnit("giant", 1),
            HexCoord(0, 3): OwnedUnit("mini_pekka", 2),
            HexCoord(0, 4): OwnedUnit("dark_prince", 2),
            HexCoord(3, 0): OwnedUnit("archer", 2),
        }

    def test_m2_r8_mega_knight_undeployable_board_delta_clamped_and_preserves_near_3star_knight(self) -> None:
        brain = _make_brain(merge_v2=True, duchess_search=False)
        board = self._m2_board()
        bench: list[OwnedUnit | None] = [
            OwnedUnit("pekka", 1),
            OwnedUnit("knight", 1),
            None,
            OwnedUnit("skeleton_king", 1),
            None,
        ]
        state = MatchShadowState(
            ruler="dagger_duchess",
            round_number=8,
            player_hp=2,
            team_cap=6,
            arena_modifier="monster_drink",
            board=dict(board),
            bench=list(bench),
            scouted_slots_this_round={0},
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=8,
            time_left=15,
            elixir=3,
            player_hp=2,
            team_deployed=6,
            team_cap=6,
            arena_modifier="monster_drink",
            board_slots=_board_readings(board),
            bench_slots=_bench_readings(bench),
            shop=(
                ShopOffer(0, "mega_knight", 4, False),
                ShopOffer(1, "spear_goblin", 2, True),
                ShopOffer(2, "goblin_machine", 4, False),
            ),
            opponents=(
                OpponentSlotReading(0, alive=True, hp=5, is_next_opponent=True),
                OpponentSlotReading(1, is_self=True, alive=True, hp=2),
            ),
        )
        ctx = brain._prepare_subset_ctx(state, obs=obs)
        _, cur_score = brain._find_best_subset(state, 6, subset_ctx=ctx)

        # Mega Knight 1* only beat current board by +14.16 via swapping out knight*2,
        # which _priority_1_deploy forbids (requires > +16.0). board_delta MUST clamp to 0.0!
        val_mk, wm_mk = brain._simulate_buy_value(
            obs.shop[0],
            state,
            effective_cap=6,
            current_best_score=cur_score,
            subset_ctx=ctx,
            effective_round=8,
            arena_mod="monster_drink",
            obs=obs,
        )
        self.assertFalse(wm_mk)
        self.assertEqual(brain._last_sim_board_delta, 0.0)
        self.assertLess(val_mk, 20.0)

        # Buying with first_choice (2*) CAN legally swap onto knight*2, so board_delta stays > 0.
        val_mk_fc, _ = brain._simulate_buy_value(
            obs.shop[0],
            state,
            effective_cap=6,
            current_best_score=cur_score,
            subset_ctx=ctx,
            effective_round=8,
            arena_mod="monster_drink",
            first_choice_active=True,
            obs=obs,
        )
        self.assertGreater(brain._last_sim_board_delta, 0.0)
        self.assertGreater(val_mk_fc, val_mk)

        # End-to-end decision: MUST NOT sell near-3* knight*1 (B1) or pekka*1 (B0) for mega_knight!
        act = brain.choose_action(obs, state)
        if act.kind == ActionKind.SELL_BENCH:
            self.assertNotIn(act.bench_slot, (0, 1))
        self.assertNotEqual((act.kind, act.shop_slot), (ActionKind.BUY_SHOP, 0))

    def test_m2_r7_offboard_3cost_singles_do_not_churn_3_to_4_to_sell(self) -> None:
        brain = _make_brain(merge_v2=True, duchess_search=False)
        board = self._m2_board()
        bench_2: list[OwnedUnit | None] = [
            OwnedUnit("pekka", 1),
            OwnedUnit("knight", 1),
            None,
            None,
            None,
        ]
        state_2 = MatchShadowState(
            ruler="dagger_duchess",
            round_number=7,
            player_hp=2,
            team_cap=6,
            arena_modifier="monster_drink",
            board=dict(board),
            bench=list(bench_2),
            scouted_slots_this_round={0},
        )
        obs_2 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=7,
            time_left=15,
            elixir=7,
            player_hp=2,
            team_deployed=6,
            team_cap=6,
            arena_modifier="monster_drink",
            board_slots=_board_readings(board),
            bench_slots=_bench_readings(bench_2),
            shop=(
                ShopOffer(0, "royal_ghost", 3, True),
                ShopOffer(1, "musketeer", 3, True),
                ShopOffer(2, "valkyrie", 3, True),
            ),
        )
        ctx = brain._prepare_subset_ctx(state_2, obs=obs_2)
        _, cur_score = brain._find_best_subset(state_2, 6, subset_ctx=ctx)

        # All four M2 R7 off-board 3-cost 1* singles must stay strictly below min_buy_value=20.0.
        for tid in ("valkyrie", "musketeer", "dart_goblin", "magic_archer"):
            val, wm = brain._simulate_buy_value(
                ShopOffer(0, tid, 3, True),
                state_2,
                effective_cap=6,
                current_best_score=cur_score,
                subset_ctx=ctx,
                effective_round=7,
                arena_mod="monster_drink",
                obs=obs_2,
            )
            self.assertFalse(wm)
            self.assertEqual(brain._last_sim_board_delta, 0.0)
            self.assertLess(val, 20.0, f"Off-board 1* {tid} should not clear min_buy_value=20.0")

        # Exact idx=1501 (3/5 bench, elx=4, shop=[golden_knight(5), musketeer(3), stab_goblin(2)]):
        # Must NOT buy musketeer(3) in Step 2A; instead Step 2D cycles the cheap 2-cost stab_goblin!
        bench_3: list[OwnedUnit | None] = [
            OwnedUnit("pekka", 1),
            OwnedUnit("knight", 1),
            OwnedUnit("valkyrie", 1),
            None,
            None,
        ]
        state_3 = replace(state_2, bench=list(bench_3))
        obs_1501 = replace(
            obs_2,
            elixir=4,
            bench_slots=_bench_readings(bench_3),
            shop=(
                ShopOffer(0, "golden_knight", 5, False),
                ShopOffer(1, "musketeer", 3, True),
                ShopOffer(2, "stab_goblin", 2, True),
            ),
        )
        act_1501 = brain.choose_action(obs_1501, state_3)
        self.assertEqual(act_1501.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_1501.shop_slot, 2)  # cheap 2-cost Step 2D cycle, NOT musketeer(3)!
        self.assertIn("Cycling shop", act_1501.reason)

        # Exact idx=1509 (3/5 bench, elx=3, shop=[skeleton_king(5), dart_goblin(3), bandit(4)]):
        # Must NOT buy dart_goblin(3) into 3->4->sell (-1 elixir) churn!
        obs_1509 = replace(
            obs_2,
            elixir=3,
            bench_slots=_bench_readings(bench_3),
            shop=(
                ShopOffer(0, "skeleton_king", 5, False),
                ShopOffer(1, "dart_goblin", 3, True),
                ShopOffer(2, "bandit", 4, False),
            ),
        )
        brain.econ_v2 = False
        act_1509 = brain.choose_action(obs_1509, state_3)
        self.assertNotEqual((act_1509.kind, act_1509.shop_slot), (ActionKind.BUY_SHOP, 1))
        # Econ v2 at critical HP: a dart_goblin buy is only ever a 1-elixir reroll (buy+sell).
        brain.econ_v2 = True
        act_1509_v2 = brain.choose_action(obs_1509, state_3)
        if act_1509_v2.kind == ActionKind.BUY_SHOP:
            self.assertIn("Cycling shop", act_1509_v2.reason)
            self.assertIn("critical HP", act_1509_v2.reason)

        # Genuine merge (pekka 3*) is still immediately bought even at 3/5 bench!
        obs_merge = replace(
            obs_1509,
            shop=(
                ShopOffer(0, "pekka", 3, True, True),
                ShopOffer(1, "dart_goblin", 3, True),
                ShopOffer(2, "bandit", 4, False),
            ),
        )
        act_merge = brain.choose_action(obs_merge, state_3)
        self.assertEqual((act_merge.kind, act_merge.shop_slot), (ActionKind.BUY_SHOP, 0))

    def test_m0_r9_offboard_spear_goblin_merge_at_low_hp_does_not_liquidate_near_3star_pekka(self) -> None:
        brain = _make_brain(merge_v2=True, duchess_search=False)
        board = {
            HexCoord(0, 1): OwnedUnit("pekka", 2, "dagger"),
            HexCoord(0, 2): OwnedUnit("dark_prince", 3),
            HexCoord(3, 0): OwnedUnit("archer_queen", 2),
            HexCoord(3, 1): OwnedUnit("magic_archer", 2),
            HexCoord(3, 2): OwnedUnit("musketeer", 2),
            HexCoord(3, 4): OwnedUnit("princess", 2),
        }
        # Exact idx=559 bench: B0=firecracker*1, B1=pekka*1 (near-3* dagger carry!), B2=archer*1, B3=spear_goblin*1 (unconfirmed live)
        bench: list[OwnedUnit | None] = [
            OwnedUnit("firecracker", 1),
            OwnedUnit("pekka", 1),
            OwnedUnit("archer", 1),
            OwnedUnit("spear_goblin", 1),
            None,
        ]
        live_bench = (
            SlotReading(True, 1, "firecracker"),
            SlotReading(True, 1, "pekka"),
            SlotReading(True, 1, "archer"),
            SlotReading(True, 1, None),
            SlotReading(),
        )
        state = MatchShadowState(
            ruler="dagger_duchess",
            round_number=9,
            player_hp=2,
            team_cap=6,
            arena_modifier="monster_drink",
            dummy_traits=("forest", "warrior"),
            board=dict(board),
            bench=list(bench),
            scouted_slots_this_round={1},
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=9,
            time_left=12,
            elixir=0,
            player_hp=2,
            team_deployed=6,
            team_cap=6,
            arena_modifier="monster_drink",
            board_slots=_board_readings(board),
            bench_slots=live_bench,
            shop=(
                ShopOffer(0, "spear_goblin", 2, False),
                ShopOffer(1, "pekka", 3, False),
                ShopOffer(2, "skeleton_king", 5, False),
            ),
        )
        act = brain.choose_action(obs, state)
        # MUST NEVER sell near-3* pekka*1 (slot 1) to afford off-board spear_goblin*2!
        self.assertNotEqual((act.kind, act.bench_slot), (ActionKind.SELL_BENCH, 1))

        # Even if pekka*1 is the ONLY sellable bench unit alongside spear_goblin*1 and no pekka in shop,
        # off-board spear_goblin*2 at hp=2 MUST NOT liquidate near-3* pekka*1!
        bench_only_pekka: list[OwnedUnit | None] = [
            None,
            OwnedUnit("pekka", 1),
            None,
            OwnedUnit("spear_goblin", 1),
            None,
        ]
        state_only = replace(state, bench=list(bench_only_pekka))
        obs_only = replace(
            obs,
            bench_slots=_bench_readings(bench_only_pekka),
            shop=(
                ShopOffer(0, "spear_goblin", 2, False, True),
                ShopOffer(1, "giant", 4, False),
                ShopOffer(2, "skeleton_king", 5, False),
            ),
        )
        act_only = brain.choose_action(obs_only, state_only)
        self.assertNotEqual((act_only.kind, act_only.bench_slot), (ActionKind.SELL_BENCH, 1))

    def test_m0_r5_plus_4_5_cost_pivot_discipline_when_zero_3star_and_strong_2star_board(self) -> None:
        brain = _make_brain(merge_v2=True, duchess_search=False)
        # 4 units at 2*, 0 units at 3* in R6 -> stray 4-5 cost 1* pivot MUST be blocked!
        board = {
            HexCoord(0, 1): OwnedUnit("pekka", 2, "dagger"),
            HexCoord(0, 2): OwnedUnit("dark_prince", 2),
            HexCoord(0, 3): OwnedUnit("knight", 1),
            HexCoord(3, 1): OwnedUnit("magic_archer", 1),
            HexCoord(3, 2): OwnedUnit("musketeer", 2),
            HexCoord(3, 4): OwnedUnit("archer", 2),
        }
        bench: list[OwnedUnit | None] = [OwnedUnit("pekka", 1), None, None, None, None]
        state = MatchShadowState(
            ruler="dagger_duchess",
            round_number=6,
            player_hp=3,
            team_cap=6,
            arena_modifier="monster_drink",
            board=dict(board),
            bench=list(bench),
            scouted_slots_this_round={3},
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=6,
            time_left=15,
            elixir=5,
            player_hp=3,
            team_deployed=6,
            team_cap=6,
            arena_modifier="monster_drink",
            board_slots=_board_readings(board),
            bench_slots=_bench_readings(bench),
            shop=(
                ShopOffer(0, "princess", 4, True),
                ShopOffer(1, "bandit", 4, True),
                ShopOffer(2, "goblin_machine", 4, True),
            ),
        )
        brain.econ_v2 = False
        act = brain.choose_action(obs, state)
        # Stray 4-5 cost 1* singles with board_delta < 16.0 (e.g. M0 R6 princess delta=+8.2) are blocked!
        self.assertNotEqual(act.kind, ActionKind.BUY_SHOP)
        # Econ v2 at 3 HP may roll the shop (buy+sell for 1 elixir) but never keeps a stray pivot.
        brain.econ_v2 = True
        act_v2 = brain.choose_action(obs, state)
        if act_v2.kind == ActionKind.BUY_SHOP:
            self.assertIn("Cycling shop", act_v2.reason)

        # Genuine deployable high-impact upgrade (giant(4) swapping onto knight*1 with delta=+27.0 >= 16.0) IS allowed!
        obs_high_delta = replace(
            obs,
            shop=(
                ShopOffer(0, "princess", 4, True),
                ShopOffer(1, "bandit", 4, True),
                ShopOffer(2, "giant", 4, True),
            ),
        )
        act_high = brain.choose_action(obs_high_delta, state)
        self.assertEqual((act_high.kind, act_high.shop_slot), (ActionKind.BUY_SHOP, 2))

        # Pair/merge on an already-owned 4-5 cost IS still allowed!
        state_pair = replace(state, bench=[OwnedUnit("pekka", 1), OwnedUnit("princess", 1), None, None, None])
        obs_pair = replace(
            obs,
            bench_slots=_bench_readings(state_pair.bench),
            shop=(
                ShopOffer(0, "princess", 4, True, True),
                ShopOffer(1, "bandit", 4, True),
                ShopOffer(2, "goblin_machine", 4, True),
            ),
        )
        act_pair = brain.choose_action(obs_pair, state_pair)
        self.assertEqual((act_pair.kind, act_pair.shop_slot), (ActionKind.BUY_SHOP, 0))


class TestBugBDaggerPingPongAndFormationLock(unittest.TestCase):
    def test_dagger_unequip_excludes_old_hex_in_refine_and_equip(self) -> None:
        brain = _make_brain(merge_v2=True, duchess_search=True)
        board = {
            HexCoord(0, 1): OwnedUnit("pekka", 2),
            HexCoord(0, 2): OwnedUnit("knight", 1),
            HexCoord(3, 2): OwnedUnit("archer", 1, "dagger"),
        }
        state = MatchShadowState(
            ruler="dagger_duchess",
            round_number=3,
            player_hp=8,
            team_cap=3,
            board=dict(board),
            bench=[None] * BENCH_SIZE,
            scouted_slots_this_round={3},
        )
        opps = (
            OpponentSlotReading(0, is_self=True, alive=True, hp=8),
            OpponentSlotReading(3, alive=True, hp=8, is_next_opponent=True),
        )
        scout_slots = {
            HexCoord(0, 1): SlotReading(True, 1, "knight"),
            HexCoord(0, 2): SlotReading(True, 1, "barbarian"),
            HexCoord(3, 2): SlotReading(True, 1, "archer"),
        }
        obs_unequip = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=15,
            elixir=0,
            player_hp=8,
            team_deployed=3,
            team_cap=3,
            board_slots=_board_readings(board),
            bench_slots=_bench_readings(state.bench),
            opponents=opps,
            scouted_opponent_slot=3,
            scouted_board_slots=scout_slots,
            scout_age=1.0,
        )
        # Step 1: _maybe_reequip_item unequips dagger from weak archer*1 at (3,2)
        act1 = brain.choose_action(obs_unequip, state)
        self.assertEqual(act1.kind, ActionKind.UNEQUIP_ITEM)
        self.assertEqual(act1.source_hex, HexCoord(3, 2))
        self.assertEqual(brain._reequip_avoid_hex, (3, HexCoord(3, 2)))

        # Step 2: Dagger is now in inventory -> refine MUST NOT put it back on (3,2)!
        board_after = {
            HexCoord(0, 1): OwnedUnit("pekka", 2),
            HexCoord(0, 2): OwnedUnit("knight", 1),
            HexCoord(3, 2): OwnedUnit("archer", 1),
        }
        state_after = replace(state, board=dict(board_after), inventory_item_id="dagger")
        obs_equip = replace(
            obs_unequip,
            board_slots=_board_readings(board_after),
            has_inventory_item=True,
            inventory_item_id="dagger",
        )
        act2 = brain.choose_action(obs_equip, state_after)
        self.assertEqual(act2.kind, ActionKind.EQUIP_ITEM)
        self.assertNotEqual(act2.target_hex, HexCoord(3, 2))
        # Stage 2: the follow-up equip goes to the carrier the re-equip chose; refine is not asked
        # for a second opinion (recordings: it put the dagger elsewhere and the next round moved it back).
        self.assertEqual(act2.target_hex, brain._reequip_target[1])
        self.assertIn("re-equip target", act2.reason)
        brain.hysteresis_v2 = False
        act2_legacy = brain.choose_action(obs_equip, state_after)
        self.assertEqual(act2_legacy.kind, ActionKind.EQUIP_ITEM)
        self.assertNotEqual(act2_legacy.target_hex, HexCoord(3, 2))
        self.assertIsNotNone(brain.last_search)
        for alt in brain.last_search["alternatives"]:
            self.assertNotEqual(alt["target"], str(HexCoord(3, 2)))
        brain.hysteresis_v2 = True

        # Direct mt_search.refine check: if avoid_equip_hex is the ONLY board unit, fallback still equips it.
        solo_board = {HexCoord(3, 2): OwnedUnit("archer", 1)}
        solo_state = replace(state_after, board=solo_board)
        root_solo = BotAction(ActionKind.EQUIP_ITEM, "equip", target_hex=HexCoord(3, 2))
        enemy = (SimUnit("knight", 1, (0, 1)), SimUnit("archer", 1, (3, 2)))
        chosen_solo, _ = refine(obs_equip, solo_state, root_solo, enemy, None, budget_ms=0, avoid_equip_hex=HexCoord(3, 2))
        self.assertEqual(chosen_solo.target_hex, HexCoord(3, 2))

    def test_duchess_formation_lock_prevents_static_undo_and_unlocks_on_board_change(self) -> None:
        brain = _make_brain(merge_v2=True, duchess_search=True)
        # Put dagger on best carrier (archer*2) so _maybe_reequip_item doesn't preempt formation search.
        board = {
            HexCoord(0, 1): OwnedUnit("pekka", 2),
            HexCoord(0, 3): OwnedUnit("knight", 2),
            HexCoord(3, 1): OwnedUnit("archer", 2, "dagger"),
        }
        state = MatchShadowState(
            ruler="dagger_duchess",
            round_number=3,
            player_hp=8,
            team_cap=3,
            board=dict(board),
            bench=[None] * BENCH_SIZE,
            scouted_slots_this_round={1},
        )
        opps = (
            OpponentSlotReading(0, is_self=True, alive=True, hp=8),
            OpponentSlotReading(1, alive=True, hp=8, is_next_opponent=True),
        )
        scout_slots = {
            HexCoord(0, 0): SlotReading(True, 2, "knight"),
            HexCoord(0, 1): SlotReading(True, 2, "dark_prince"),
            HexCoord(3, 4): SlotReading(True, 2, "musketeer"),
        }
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=10,
            elixir=0,
            player_hp=8,
            team_deployed=3,
            team_cap=3,
            board_slots=_board_readings(board),
            bench_slots=_bench_readings(state.bench),
            opponents=opps,
            scouted_opponent_slot=1,
            scouted_board_slots=scout_slots,
            scout_age=1.0,
        )
        # Tick 1: formation search runs and records lock for (3, 1)
        _ = brain.choose_action(obs, state)
        self.assertIsNotNone(brain.last_search)
        self.assertIn((3, 1), brain._formation_searched)
        self.assertIn((3, 1), brain._formation_locked)

        # Simulate Duchess formation having moved pekka from (0,1) -> (1,4) (which static positioning would undo to (0,1)):
        moved_board = {
            HexCoord(1, 4): OwnedUnit("pekka", 2),
            HexCoord(0, 3): OwnedUnit("knight", 2),
            HexCoord(3, 1): OwnedUnit("archer", 2, "dagger"),
        }
        state_moved = replace(state, board=dict(moved_board))
        obs_moved = replace(obs, time_left=9, board_slots=_board_readings(moved_board))

        # Verify WITHOUT the lock, static positioning WOULD move (0,4) -> (0,2):
        brain_unlocked = _make_brain(merge_v2=True, duchess_search=False)
        static_act = brain_unlocked._priority_3_equip_and_position(obs_moved, state_moved)
        self.assertIsNotNone(static_act)
        self.assertEqual(static_act.kind, ActionKind.MOVE_ON_BOARD)

        # Tick 2: WITH the lock and same board composition -> static positioning MUST NOT undo the formation!
        act_locked = brain.choose_action(obs_moved, state_moved)
        self.assertEqual(act_locked.kind, ActionKind.WAIT)

        # Tick 3: board composition changes (archer upgrades 2* -> 3*) -> lock automatically clears!
        upgraded_board = {
            HexCoord(0, 4): OwnedUnit("pekka", 2),
            HexCoord(0, 3): OwnedUnit("knight", 2),
            HexCoord(3, 1): OwnedUnit("archer", 3, "dagger"),
        }
        state_up = replace(state, board=dict(upgraded_board))
        obs_up = replace(obs, time_left=8, board_slots=_board_readings(upgraded_board))
        _ = brain.choose_action(obs_up, state_up)
        # Search was allowed to re-run and update the lock to the new board signature!
        self.assertIsNotNone(brain.last_search)
        self.assertEqual(brain._formation_locked[(3, 1)], brain._board_comp_signature(state_up))


class TestBugCDeadGhostAndPartialScoutSearch(unittest.TestCase):
    def test_dead_ghost_not_double_scouted_at_time_left_le_8(self) -> None:
        brain = _make_brain(merge_v2=True, duchess_search=True)
        board = {
            HexCoord(0, 1): OwnedUnit("knight", 2),
            HexCoord(0, 2): OwnedUnit("pekka", 2, "dagger"),
            HexCoord(3, 1): OwnedUnit("archer", 2),
            HexCoord(3, 3): OwnedUnit("musketeer", 2),
        }
        opps_ghost = (
            OpponentSlotReading(0, is_self=True, alive=True, hp=5),
            OpponentSlotReading(1, alive=True, hp=6),
            OpponentSlotReading(2, alive=False, hp=0, is_next_opponent=True),
            OpponentSlotReading(3, alive=True, hp=4),
        )
        state = MatchShadowState(
            ruler="dagger_duchess",
            round_number=6,
            player_hp=5,
            team_cap=4,
            board=dict(board),
            bench=[None] * BENCH_SIZE,
            scouted_slots_this_round=set(),
        )
        obs_first = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=6,
            time_left=20,
            elixir=0,
            player_hp=5,
            team_deployed=4,
            team_cap=4,
            board_slots=_board_readings(board),
            bench_slots=_bench_readings(state.bench),
            opponents=opps_ghost,
        )
        # First scout of the dead ghost IS scheduled when never scouted yet.
        act_first = brain._duchess_scout(obs_first, state, 4, 0)
        self.assertIsNotNone(act_first)
        self.assertEqual((act_first.kind, act_first.opponent_slot), (ActionKind.SCOUT_OPPONENT, 2))

        # Record the dead ghost scout in brain memory + scouted_slots_this_round.
        ghost_slots = {
            HexCoord(0, 1): SlotReading(True, 2, "giant"),
            HexCoord(0, 2): SlotReading(True, 2, "valkyrie"),
            HexCoord(3, 2): SlotReading(True, 2, "archer"),
        }
        obs_scouted = replace(
            obs_first,
            scouted_opponent_slot=2,
            scouted_board_slots=ghost_slots,
            scout_age=1.0,
        )
        brain.remember_scout(obs_scouted, state, 2)
        state.scouted_slots_this_round.add(2)

        # At time_left <= 8 with stale scout_age >= 8: MUST NOT schedule a late refresh on dead ghost!
        obs_late = replace(obs_first, time_left=7, scout_age=12.0)
        self.assertIsNone(brain._duchess_scout(obs_late, state, 4, 0))

        # Even on a later round facing the same immutable dead ghost, cached board persists & no re-scout!
        state_r8 = replace(state, round_number=8, scouted_slots_this_round=set())
        obs_r8 = replace(obs_first, round_number=8, time_left=15, scout_age=None)
        self.assertIsNone(brain._duchess_scout(obs_r8, state_r8, 4, 0))
        with_scout = brain._with_current_scout(obs_r8, state_r8)
        self.assertEqual(with_scout.scouted_opponent_slot, 2)
        self.assertEqual(len(with_scout.scouted_board_slots), 3)

    def test_refine_works_on_dead_ghost_matchup(self) -> None:
        state = MatchShadowState(
            ruler="dagger_duchess",
            round_number=6,
            player_hp=5,
            team_cap=3,
            inventory_item_id="dagger",
            board={
                HexCoord(0, 0): OwnedUnit("knight", 2),
                HexCoord(0, 2): OwnedUnit("pekka", 2),
                HexCoord(3, 1): OwnedUnit("archer", 2),
            },
        )
        opps = (
            OpponentSlotReading(0, is_self=True, alive=True, hp=5),
            OpponentSlotReading(1, alive=True, hp=6),
            OpponentSlotReading(2, alive=False, hp=0, is_next_opponent=True),
            OpponentSlotReading(3, alive=True, hp=4),
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=6,
            time_left=10,
            elixir=0,
            player_hp=5,
            team_deployed=3,
            team_cap=3,
            scouted_opponent_slot=2,
            opponents=opps,
        )
        root = BotAction(ActionKind.EQUIP_ITEM, "equip", target_hex=HexCoord(0, 2))
        enemy = (
            SimUnit("giant", 2, (0, 1)),
            SimUnit("valkyrie", 2, (0, 2)),
            SimUnit("musketeer", 2, (3, 2)),
        )
        chosen, report = refine(obs, state, root, enemy, None, budget_ms=0)
        self.assertIsNotNone(report)
        self.assertEqual(chosen.kind, ActionKind.EQUIP_ITEM)
        self.assertEqual(len(report["alternatives"]), 3)
        for alt in report["alternatives"]:
            self.assertAlmostEqual(sum(alt["p"]), 1.0, places=6)

    def test_partial_scout_with_unknown_unit_enables_usable_scout_and_refine(self) -> None:
        # 2 known + 1 unknown -> complete_scout is False, usable_scout is True
        partial_slots = {
            HexCoord(0, 1): SlotReading(True, 2, "knight"),
            HexCoord(0, 2): SlotReading(True, 2, "pekka"),
            HexCoord(3, 2): SlotReading(True, 2, None),
        }
        too_unknown_slots = {
            HexCoord(0, 1): SlotReading(True, 2, "knight"),
            HexCoord(0, 2): SlotReading(True, 2, None),
            HexCoord(3, 2): SlotReading(True, 2, None),
        }
        obs_partial_check = ScreenObservation(scouted_board_slots=partial_slots)
        obs_bad_check = ScreenObservation(scouted_board_slots=too_unknown_slots)
        self.assertFalse(complete_scout(obs_partial_check))
        self.assertTrue(usable_scout(obs_partial_check))
        self.assertFalse(usable_scout(obs_bad_check))

        # Direct mt_search.refine with unknown enemy unit succeeds deterministically!
        state = MatchShadowState(
            ruler="dagger_duchess",
            round_number=5,
            player_hp=6,
            team_cap=3,
            inventory_item_id="dagger",
            board={
                HexCoord(0, 1): OwnedUnit("knight", 2),
                HexCoord(0, 2): OwnedUnit("pekka", 2),
                HexCoord(3, 1): OwnedUnit("archer", 2),
            },
            scouted_slots_this_round={1},
        )
        opps = (
            OpponentSlotReading(0, is_self=True, alive=True, hp=6),
            OpponentSlotReading(1, alive=True, hp=6, is_next_opponent=True),
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=10,
            elixir=0,
            player_hp=6,
            team_deployed=3,
            team_cap=3,
            board_slots=_board_readings(state.board),
            bench_slots=_bench_readings(state.bench),
            has_inventory_item=True,
            inventory_item_id="dagger",
            scouted_opponent_slot=1,
            scouted_board_slots=partial_slots,
            scout_age=1.0,
            opponents=opps,
        )
        enemy_partial = (
            SimUnit("knight", 2, (0, 1)),
            SimUnit("pekka", 2, (0, 2)),
            SimUnit(None, 2, (3, 2)),  # type: ignore[arg-type]
        )
        root = BotAction(ActionKind.EQUIP_ITEM, "equip", target_hex=HexCoord(0, 2))
        chosen1, rep1 = refine(obs, state, root, enemy_partial, None, budget_ms=0, seed=123)
        chosen2, rep2 = refine(obs, state, root, enemy_partial, None, budget_ms=0, seed=123)
        self.assertIsNotNone(rep1)
        self.assertEqual(chosen1, chosen2)
        self.assertEqual(rep1["selected"], rep2["selected"])

        # End-to-end choose_action with partial scout invokes mt_search.refine
        # while keeping complete-only _scout_memory empty.
        brain = _make_brain(merge_v2=True, duchess_search=True)
        act = brain.choose_action(obs, state)
        self.assertEqual(act.kind, ActionKind.EQUIP_ITEM)
        self.assertIsNotNone(brain.last_search)
        self.assertFalse(brain._scout_memory)
        self.assertTrue(brain._search_scout_memory)


if __name__ == "__main__":
    unittest.main()
