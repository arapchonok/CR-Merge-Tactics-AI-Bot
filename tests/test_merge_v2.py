"""Unit and regression tests for Dagger Duchess Merge Strategy V2 (`MT_MERGE_V2`)."""

from __future__ import annotations

import os
import unittest
from dataclasses import replace
from unittest.mock import patch

from contracts import (
    ActionKind,
    BENCH_SIZE,
    HexCoord,
    MatchShadowState,
    OwnedUnit,
    ScreenMode,
    ScreenObservation,
    ShopOffer,
    SlotReading,
)
from mt_brain import BrainTuningConfig, RoyaleKingBrain
from tools.duchess import play_pair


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


class TestMergeV2FlagAndParity(unittest.TestCase):
    def test_default_flag_off_and_env_toggle(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MT_MERGE_V2", None)
            b_default = RoyaleKingBrain(
                tuning=BrainTuningConfig(), load_default_nnue=False, duchess_search=False
            )
            self.assertTrue(b_default.merge_v2)

        with patch.dict(os.environ, {"MT_MERGE_V2": "0"}, clear=False):
            b_zero = RoyaleKingBrain(
                tuning=BrainTuningConfig(), load_default_nnue=False, duchess_search=False
            )
            self.assertFalse(b_zero.merge_v2)

        with patch.dict(os.environ, {"MT_MERGE_V2": "1"}, clear=False):
            b_one = RoyaleKingBrain(
                tuning=BrainTuningConfig(), load_default_nnue=False, duchess_search=False
            )
            self.assertTrue(b_one.merge_v2)

    def test_non_duchess_ruler_unaffected_when_merge_v2_true(self) -> None:
        board = {
            HexCoord(0, 1): OwnedUnit("knight", 2),
            HexCoord(0, 2): OwnedUnit("giant", 1),
            HexCoord(3, 1): OwnedUnit("archer", 2),
            HexCoord(3, 3): OwnedUnit("musketeer", 1),
        }
        bench: list[OwnedUnit | None] = [
            OwnedUnit("valkyrie", 1),
            OwnedUnit("princess", 1),
            OwnedUnit("royal_giant", 1),
            OwnedUnit("mega_knight", 1),
            OwnedUnit("barbarian", 1),
        ]
        for ruler in ("royale_king", "spirit_empress"):
            state = MatchShadowState(
                ruler=ruler,
                round_number=4,
                player_hp=8,
                team_cap=4,
                board=dict(board),
                bench=list(bench),
            )
            obs = ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=4,
                time_left=20,
                elixir=6,
                player_hp=8,
                team_deployed=4,
                team_cap=4,
                bench_slots=_bench_readings(bench),
                board_slots=_board_readings(board),
                shop=(
                    ShopOffer(0, "boss_bandit", 5, True),
                    ShopOffer(1, "bomber", 2, True),
                    ShopOffer(2, "firecracker", 2, True),
                ),
            )
            b_off = _make_brain(merge_v2=False)
            b_on = _make_brain(merge_v2=True)
            self.assertEqual(b_off.choose_action(obs, state), b_on.choose_action(obs, state))
            v_off = b_off._bench_keep_values(
                state, set(), effective_round=4, effective_hp=8, obs=obs
            )
            v_on = b_on._bench_keep_values(
                state, set(), effective_round=4, effective_hp=8, obs=obs
            )
            self.assertEqual(v_off, v_on)


class TestEarlyGameAcceleration(unittest.TestCase):
    def test_r1_r4_blocks_non_merge_4_5_cost_at_cap_but_allows_merge(self) -> None:
        board = {
            HexCoord(0, 1): OwnedUnit("knight", 1),
            HexCoord(0, 2): OwnedUnit("stab_goblin", 1),
            HexCoord(3, 2): OwnedUnit("archer", 1),
        }
        state = MatchShadowState(
            ruler="dagger_duchess",
            round_number=2,
            player_hp=9,
            team_cap=3,
            board=dict(board),
            bench=[None] * BENCH_SIZE,
            scouted_slots_this_round={1},
        )
        # Non-merge 4-cost (mega_knight) and 5-cost (boss_bandit) at full cap in R2
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            time_left=15,
            elixir=6,
            player_hp=9,
            team_deployed=3,
            team_cap=3,
            bench_slots=_bench_readings(state.bench),
            board_slots=_board_readings(board),
            shop=(
                ShopOffer(0, "mega_knight", 4, True),
                ShopOffer(1, "boss_bandit", 5, True),
                ShopOffer(2, "witch", 4, True),
            ),
        )
        b_base = _make_brain(merge_v2=False)
        b_v2 = _make_brain(merge_v2=True)

        act_base = b_base.choose_action(obs, state)
        act_v2 = b_v2.choose_action(obs, state)
        # Baseline eagerly buys a 4-5 cost 1* single in R2; Merge V2 blocks it.
        self.assertEqual(act_base.kind, ActionKind.BUY_SHOP)
        # Merge V2 never keeps it; with 6 elixir it may only roll it (stall cycling, recordings).
        if act_v2.kind == ActionKind.BUY_SHOP:
            self.assertIn("Cycling shop", act_v2.reason)
        b_v2.stall_cycle = False
        self.assertNotEqual(b_v2.choose_action(obs, state).kind, ActionKind.BUY_SHOP)
        b_v2.stall_cycle = True

        # Genuine merge on a 4-cost in R2 IS still allowed by Merge V2!
        state_merge = replace(state, bench=[OwnedUnit("mega_knight", 1), None, None, None, None])
        obs_merge = replace(obs, bench_slots=_bench_readings(state_merge.bench))
        act_merge = b_v2.choose_action(obs_merge, state_merge)
        self.assertEqual(act_merge.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_merge.shop_slot, 0)

    def test_r1_under_cap_prefers_cheaper_viable_and_allows_4cost_when_none_cheaper(self) -> None:
        board = {HexCoord(0, 2): OwnedUnit("knight", 1)}
        state = MatchShadowState(
            ruler="dagger_duchess",
            round_number=1,
            player_hp=10,
            team_cap=2,
            board=dict(board),
            bench=[None] * BENCH_SIZE,
        )
        b_v2 = _make_brain(merge_v2=True)

        # Below cap WITH a cheaper 2-cost unit -> picks the 2-cost instead of 4-cost giant.
        obs_mixed = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            time_left=20,
            elixir=4,
            player_hp=10,
            team_deployed=1,
            team_cap=2,
            bench_slots=_bench_readings(state.bench),
            board_slots=_board_readings(board),
            shop=(
                ShopOffer(0, "giant", 4, True),
                ShopOffer(1, "archer", 2, True),
                ShopOffer(2, "mega_knight", 4, True),
            ),
        )
        act_mixed = b_v2.choose_action(obs_mixed, state)
        self.assertEqual(act_mixed.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_mixed.shop_slot, 1)

        # Below cap with NO cheaper viable unit (all 4-cost) -> MUST still buy to fill cap!
        obs_all_4 = replace(
            obs_mixed,
            shop=(
                ShopOffer(0, "giant", 4, True),
                ShopOffer(1, "mega_knight", 4, True),
                ShopOffer(2, "witch", 4, True),
            ),
        )
        act_all_4 = b_v2.choose_action(obs_all_4, state)
        self.assertEqual(act_all_4.kind, ActionKind.BUY_SHOP)

    def test_two_cost_pair_bonus_and_reduced_cost_bias(self) -> None:
        board = {
            HexCoord(0, 1): OwnedUnit("knight", 1),
            HexCoord(3, 1): OwnedUnit("archer", 1),
        }
        bench: list[OwnedUnit | None] = [OwnedUnit("stab_goblin", 1), None, None, None, None]
        state = MatchShadowState(
            ruler="dagger_duchess",
            round_number=2,
            player_hp=10,
            team_cap=2,
            board=dict(board),
            bench=list(bench),
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            time_left=20,
            elixir=6,
            player_hp=10,
            team_deployed=2,
            team_cap=2,
            bench_slots=_bench_readings(bench),
            board_slots=_board_readings(board),
            shop=(
                ShopOffer(0, "stab_goblin", 2, True),
                ShopOffer(1, "boss_bandit", 5, True),
                ShopOffer(2, "bomber", 2, True),
            ),
        )
        b_base = _make_brain(merge_v2=False)
        b_v2 = _make_brain(merge_v2=True)
        _, cur_score = b_base._find_best_subset(state, 2)

        # Owned 1* 2-cost copy on bench gets strong pair-building boost in Merge V2
        v_gob_base, wm_base = b_base._simulate_buy_value(
            obs.shop[0], state, effective_cap=2, current_best_score=cur_score, effective_round=2, obs=obs
        )
        v_gob_v2, wm_v2 = b_v2._simulate_buy_value(
            obs.shop[0], state, effective_cap=2, current_best_score=cur_score, effective_round=2, obs=obs
        )
        self.assertTrue(wm_base and wm_v2)
        self.assertGreater(v_gob_v2, v_gob_base + 5.0)

        # Non-merge 5-cost single gets lower valuation in Merge V2 (reduced cost*1.5 bias + R1-R4 penalty)
        v_bb_base, _ = b_base._simulate_buy_value(
            obs.shop[1], state, effective_cap=2, current_best_score=cur_score, effective_round=2, obs=obs
        )
        v_bb_v2, _ = b_v2._simulate_buy_value(
            obs.shop[1], state, effective_cap=2, current_best_score=cur_score, effective_round=2, obs=obs
        )
        self.assertLess(v_bb_v2, v_bb_base - 10.0)

    def test_r4_min_buy_value_threshold_rejects_low_value_non_merge_single(self) -> None:
        board = {
            HexCoord(0, 0): OwnedUnit("knight", 2),
            HexCoord(0, 1): OwnedUnit("dark_prince", 2),
            HexCoord(0, 2): OwnedUnit("pekka", 2),
            HexCoord(3, 1): OwnedUnit("archer", 2),
            HexCoord(3, 3): OwnedUnit("musketeer", 2),
        }
        state = MatchShadowState(
            ruler="dagger_duchess",
            round_number=4,
            player_hp=9,
            team_cap=5,
            board=dict(board),
            bench=[None] * BENCH_SIZE,
            scouted_slots_this_round={1},
        )
        # Off-plan 2-cost barbarian (1 trait match with clan, val ~ 17.4 < 20)
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=12,
            elixir=3,
            player_hp=9,
            team_deployed=5,
            team_cap=5,
            bench_slots=_bench_readings(state.bench),
            board_slots=_board_readings(board),
            shop=(
                ShopOffer(0, "barbarian", 2, True),
                ShopOffer(1, "bomber", 2, True),
                ShopOffer(2, "firecracker", 2, True),
            ),
        )
        b_base = _make_brain(merge_v2=False)
        b_v2 = _make_brain(merge_v2=True)

        # Baseline buys the off-plan singleton (val > 9); Merge V2 rejects non-merge < 20 at R4+
        act_base = b_base.choose_action(obs, state)
        act_v2 = b_v2.choose_action(obs, state)
        self.assertEqual(act_base.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_v2.kind, ActionKind.WAIT)


class TestNear3StarProtectionAndAntiClog(unittest.TestCase):
    def test_near_3star_1star_protected_with_room_and_stale_scout_decayed(self) -> None:
        board = {
            HexCoord(0, 1): OwnedUnit("knight", 2),
            HexCoord(0, 2): OwnedUnit("dark_prince", 2),
            HexCoord(3, 1): OwnedUnit("archer", 2),
            HexCoord(3, 3): OwnedUnit("dart_goblin", 2),
        }
        # 2 near-3* 1* copies (knight, archer) + 1 trash (bomber) + 2 empty slots (room on bench!)
        bench: list[OwnedUnit | None] = [
            OwnedUnit("knight", 1),
            OwnedUnit("archer", 1),
            OwnedUnit("bomber", 1),
            None,
            None,
        ]
        # Stale opponent_pool_taken from R2 says 5 knights taken (would look exhausted in R5!)
        state = MatchShadowState(
            ruler="dagger_duchess",
            round_number=5,
            last_scouted_round=2,
            player_hp=7,
            team_cap=4,
            board=dict(board),
            bench=list(bench),
            opponent_pool_taken={"knight": 5, "archer": 5},
            scouted_slots_this_round={1},
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=15,
            elixir=3,
            player_hp=7,
            team_deployed=4,
            team_cap=4,
            bench_slots=_bench_readings(bench),
            board_slots=_board_readings(board),
            shop=(
                ShopOffer(0, "firecracker", 2, True),
                ShopOffer(1, "barbarian", 2, True),
                ShopOffer(2, "royal_ghost", 3, True),
            ),
        )
        b_base = _make_brain(merge_v2=False)
        b_v2 = _make_brain(merge_v2=True)

        kv_base = {idx: kv for idx, _, kv, _ in b_base._bench_keep_values(
            state, set(), effective_round=5, effective_hp=7, obs=obs
        )}
        kv_v2 = {idx: kv for idx, _, kv, _ in b_v2._bench_keep_values(
            state, set(), effective_round=5, effective_hp=7, obs=obs
        )}
        # Baseline dumps knight 1* and archer 1* at keep=0.4 due to stale opponent_pool_taken!
        self.assertLessEqual(kv_base[0], 0.5)
        self.assertLessEqual(kv_base[1], 0.5)
        # Merge V2 decays stale scout & floors <=2 near-3* 1* copies >= 9.0
        self.assertGreaterEqual(kv_v2[0], 9.0)
        self.assertGreaterEqual(kv_v2[1], 9.0)

        # Cleanup candidates under Merge V2 MUST NOT include protected knight/archer 1*
        cands = b_v2._collect_proactive_cleanup_candidates(
            obs, state, set(), effective_round=5, effective_hp=7
        )
        cand_slots = {idx for idx, _, _, _ in cands}
        self.assertNotIn(0, cand_slots)
        self.assertNotIn(1, cand_slots)
        self.assertIn(2, cand_slots)

        # When FRESH scouting confirms exhaustion (last_scouted_round == 5), floor is lifted!
        state_fresh = replace(state, last_scouted_round=5)
        kv_fresh = {idx: kv for idx, _, kv, _ in b_v2._bench_keep_values(
            state_fresh, set(), effective_round=5, effective_hp=7, obs=obs
        )}
        self.assertLess(kv_fresh[0], 1.0)
        self.assertLess(kv_fresh[1], 1.0)

    def test_near_3star_protection_capped_at_2_so_excess_are_sellable(self) -> None:
        board = {
            HexCoord(0, 1): OwnedUnit("knight", 2),
            HexCoord(0, 2): OwnedUnit("dark_prince", 2, item_id="dagger"),
            HexCoord(3, 1): OwnedUnit("archer", 2),
            HexCoord(3, 3): OwnedUnit("musketeer", 2),
        }
        # 4 near-3* 1* copies + 1 unsellable unknown 1* on a 5/5 bench!
        bench: list[OwnedUnit | None] = [
            OwnedUnit("knight", 1),
            OwnedUnit("dark_prince", 1),
            OwnedUnit("archer", 1),
            OwnedUnit("musketeer", 1),
            OwnedUnit("unknown", 1),
        ]
        state = MatchShadowState(
            ruler="dagger_duchess",
            round_number=4,
            player_hp=8,
            team_cap=4,
            board=dict(board),
            bench=list(bench),
            scouted_slots_this_round={1},
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=15,
            elixir=6,
            player_hp=8,
            team_deployed=4,
            team_cap=4,
            bench_slots=_bench_readings(bench),
            board_slots=_board_readings(board),
            shop=(
                ShopOffer(0, "firecracker", 2, True),
                ShopOffer(1, "barbarian", 2, True),
                ShopOffer(2, "royal_ghost", 3, True),
            ),
        )
        b_v2 = _make_brain(merge_v2=True)
        kv_v2 = {idx: kv for idx, _, kv, _ in b_v2._bench_keep_values(
            state, set(), effective_round=4, effective_hp=8, obs=obs
        )}
        # Exactly 2 of the 4 near-3* 1* units keep >= 9.0 (including dagger carrier dark_prince!)
        protected_count = sum(1 for i in (0, 1, 2, 3) if kv_v2[i] >= 9.0)
        self.assertEqual(protected_count, 2)
        self.assertGreaterEqual(kv_v2[1], 9.0)  # dark_prince (dagger carrier + A-tier)

        # On 5/5 bench with elixir=6, bot sells one of the 2 uncapped excess 1* copies (never unknown, never dark_prince 1*)
        act = b_v2.choose_action(obs, state)
        self.assertEqual(act.kind, ActionKind.SELL_BENCH)
        self.assertIn(act.bench_slot, (0, 2, 3))
        self.assertNotEqual(act.bench_slot, 1)
        self.assertNotEqual(act.bench_slot, 4)

    def test_anti_clog_full_bench_of_singles_in_r3_frees_slot_and_cycles(self) -> None:
        # "купил по одному, скамейка 5/5" in R3 with elixir >= 2: all 5 bench 1* units share
        # board traits so baseline gives every one keep > 8.5 and freezes on WAIT!
        board = {
            HexCoord(0, 1): OwnedUnit("knight", 2),
            HexCoord(0, 2): OwnedUnit("giant", 1),
            HexCoord(3, 1): OwnedUnit("archer", 2),
            HexCoord(3, 3): OwnedUnit("musketeer", 1),
        }
        bench: list[OwnedUnit | None] = [
            OwnedUnit("valkyrie", 1),      # clan -> keep > 8.5
            OwnedUnit("princess", 1),      # noble + 4-cost -> keep > 15
            OwnedUnit("royal_giant", 1),   # noble + 4-cost -> keep > 15
            OwnedUnit("mega_knight", 1),   # tank + 4-cost -> keep > 15
            OwnedUnit("barbarian", 1),     # clan -> keep > 8.5
        ]
        state = MatchShadowState(
            ruler="dagger_duchess",
            round_number=3,
            player_hp=8,
            team_cap=4,
            board=dict(board),
            bench=list(bench),
            scouted_slots_this_round={1},
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=15,
            elixir=4,
            player_hp=8,
            team_deployed=4,
            team_cap=4,
            bench_slots=_bench_readings(bench),
            board_slots=_board_readings(board),
            shop=(
                ShopOffer(0, "bomber", 2, True),
                ShopOffer(1, "firecracker", 2, True),
                ShopOffer(2, "bandit", 4, True),
            ),
        )
        b_base = _make_brain(merge_v2=False)
        b_v2 = _make_brain(merge_v2=True)

        # Baseline freezes completely!
        act_base = b_base.choose_action(obs, state)
        self.assertEqual(act_base.kind, ActionKind.WAIT)

        # Merge V2 frees a bench slot by selling the lowest-keep/tier 1* single (barbarian, slot 4)
        act_v2_1 = b_v2.choose_action(obs, state)
        self.assertEqual(act_v2_1.kind, ActionKind.SELL_BENCH)
        self.assertEqual(act_v2_1.bench_slot, 4)

        # Also works at exact elixir == 2!
        obs_elx2 = replace(obs, elixir=2)
        act_v2_elx2 = b_v2.choose_action(obs_elx2, state)
        self.assertEqual(act_v2_elx2.kind, ActionKind.SELL_BENCH)

        # Next tick after freeing slot 4 (+1 refund -> elixir=5): bot cycles shop!
        bench_after = list(bench)
        bench_after[4] = None
        state_after = replace(state, bench=bench_after)
        obs_after = replace(obs, elixir=5, bench_slots=_bench_readings(bench_after))
        act_v2_2 = b_v2.choose_action(obs_after, state_after)
        self.assertEqual(act_v2_2.kind, ActionKind.BUY_SHOP)
        self.assertIn(act_v2_2.shop_slot, (0, 1))  # cheapest 2-cost cycle card


class TestLateGameBenchClogBreaker(unittest.TestCase):
    def test_match6_r7_r8_breaks_18_30_elixir_freeze(self) -> None:
        # Reconstructed from a recorded round:
        # Board at cap (6/6), 18/30 elixir, full 5/5 bench with off-board 2* stab_goblin & knight.
        board = {
            HexCoord(0, 0): OwnedUnit("dark_prince", 2),
            HexCoord(0, 1): OwnedUnit("boss_bandit", 2),
            HexCoord(0, 3): OwnedUnit("pekka", 2),
            HexCoord(3, 0): OwnedUnit("spear_goblin", 3, item_id="dagger"),
            HexCoord(3, 2): OwnedUnit("dart_goblin", 2),
            HexCoord(3, 4): OwnedUnit("archer_queen", 2),
        }
        # Bench: two off-board 2* (stab_goblin, knight) + 2 protected near-3* 1* + 1 unsellable unknown 1* (matching R8)
        bench: list[OwnedUnit | None] = [
            OwnedUnit("stab_goblin", 2),   # off-board 2*
            OwnedUnit("knight", 2),        # off-board 2*
            OwnedUnit("dark_prince", 1),   # protected near-3* 1*
            OwnedUnit("pekka", 1),         # protected near-3* 1*
            OwnedUnit("unknown", 1),       # unconfirmed slot (never sold)
        ]
        for rnd, elx, hp in ((7, 18, 6), (8, 30, 1)):
            state = MatchShadowState(
                ruler="dagger_duchess",
                round_number=rnd,
                player_hp=hp,
                team_cap=6,
                arena_modifier="pandoras_bench",
                board=dict(board),
                bench=list(bench),
                scouted_slots_this_round={1},
            )
            obs = ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=rnd,
                time_left=15,
                elixir=elx,
                player_hp=hp,
                team_deployed=6,
                team_cap=6,
                arena_modifier="pandoras_bench",
                bench_slots=_bench_readings(bench),
                board_slots=_board_readings(board),
                shop=(
                    ShopOffer(0, "giant", 4, True),
                    ShopOffer(1, "witch", 4, True),
                    ShopOffer(2, "princess", 4, True),
                ),
            )
            b_base = _make_brain(merge_v2=False)
            b_v2 = _make_brain(merge_v2=True)

            # Baseline freezes on WAIT with 18/30 elixir!
            act_base = b_base.choose_action(obs, state)
            self.assertEqual(act_base.kind, ActionKind.WAIT)

            # Merge V2 breaks the clog by selling one of the off-board 2* units (never 3*, never near-3* 1*)
            act_v2 = b_v2.choose_action(obs, state)
            self.assertEqual(act_v2.kind, ActionKind.SELL_BENCH)
            self.assertIn(act_v2.bench_slot, (0, 1))

            # On the next tick with 1 open bench slot and only 4-cost offers, Merge V2 cycles!
            bench_next = list(bench)
            bench_next[act_v2.bench_slot] = None
            state_next = replace(state, bench=bench_next)
            obs_next = replace(obs, elixir=elx + 3, bench_slots=_bench_readings(bench_next))
            act_cycle = b_v2.choose_action(obs_next, state_next)
            self.assertEqual(act_cycle.kind, ActionKind.BUY_SHOP)

    def test_exact_r7_r8_telemetry_frame_without_shop_and_4cost_offboard_2star(self) -> None:
        # Also verify exact R8 telemetry frame with blank shop (raw_shop=[None,None,None]),
        # plus off-board cost>=4 2* units (giant 2*, mega_knight 2*) not locking bench.
        board = {
            HexCoord(0, 0): OwnedUnit("dark_prince", 3),
            HexCoord(0, 1): OwnedUnit("boss_bandit", 3),
            HexCoord(0, 3): OwnedUnit("pekka", 3, item_id="dagger"),
            HexCoord(0, 4): OwnedUnit("stab_goblin", 3),
            HexCoord(3, 0): OwnedUnit("spear_goblin", 3),
            HexCoord(3, 2): OwnedUnit("dart_goblin", 3),
        }
        bench: list[OwnedUnit | None] = [
            OwnedUnit("stab_goblin", 2),   # on-board 3* + 2* + 1* = 7/8 copies!
            OwnedUnit("giant", 2),         # off-board 4-cost 2*
            OwnedUnit("mega_knight", 2),   # off-board 4-cost 2*
            OwnedUnit("stab_goblin", 1),
            OwnedUnit("spear_goblin", 3),  # >= 3* on bench -> NEVER sold!
        ]
        state = MatchShadowState(
            ruler="dagger_duchess",
            round_number=8,
            player_hp=6,
            team_cap=6,
            arena_modifier="pandoras_bench",
            board=dict(board),
            bench=list(bench),
            scouted_slots_this_round={1},
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=8,
            time_left=15,
            elixir=24,
            player_hp=6,
            team_deployed=6,
            team_cap=6,
            arena_modifier="pandoras_bench",
            bench_slots=_bench_readings(bench),
            board_slots=_board_readings(board),
        )
        b_v2 = _make_brain(merge_v2=True)
        act = b_v2.choose_action(obs, state)
        self.assertEqual(act.kind, ActionKind.SELL_BENCH)
        self.assertIn(act.bench_slot, (1, 2))
        self.assertNotEqual(act.bench_slot, 4)  # >= 3* is never sold!


class TestBenchmarkCliSupport(unittest.TestCase):
    def test_play_pair_merge_v2_seat_rotation_and_first_3star_round(self) -> None:
        row = play_pair((1, 122157, "merge_v2"))
        self.assertEqual(row["seat"], 1)
        self.assertEqual(row["rulers"][1], "dagger_duchess")
        for arm in ("baseline", "candidate"):
            self.assertIn("place", row[arm])
            self.assertIn("first_3star_round", row[arm])
            f3 = row[arm]["first_3star_round"]
            self.assertTrue(f3 is None or (isinstance(f3, int) and 1 <= f3 <= 11))


if __name__ == "__main__":
    unittest.main()
