"""Comprehensive tactical & Season 12 Meta Engine tests for V12 & V13 fixes."""

from __future__ import annotations

import time
import unittest

from contracts import (
    ActionKind,
    BENCH_SIZE,
    BotAction,
    HexCoord,
    MatchShadowState,
    OpponentSlotReading,
    OwnedUnit,
    QuestOption,
    ScreenMode,
    ScreenObservation,
    ShopOffer,
    SlotReading,
)
from mt_belief import BeliefPoolTracker
from mt_brain import (
    DUP_TROOP_PENALTY,
    META_ARCHETYPES,
    MTGG_S12_TROOP_TIERS,
    RoyaleKingBrain,
)
from mt_data import ITEMS, TRAITS, TROOPS


def assert_valid_action(testcase: unittest.TestCase, action: BotAction) -> None:
    if action.kind == ActionKind.BOARD_TO_BENCH:
        testcase.assertIsNotNone(action.source_hex)
        testcase.assertIsNotNone(action.bench_slot)
    elif action.kind == ActionKind.BENCH_TO_BOARD:
        testcase.assertIsNotNone(action.bench_slot)
        testcase.assertIsNotNone(action.target_hex)
    elif action.kind == ActionKind.MOVE_ON_BOARD:
        testcase.assertIsNotNone(action.source_hex)
        testcase.assertIsNotNone(action.target_hex)
        testcase.assertNotEqual(action.source_hex, action.target_hex)
    elif action.kind == ActionKind.EQUIP_ITEM:
        testcase.assertIsNotNone(action.target_hex)
    elif action.kind == ActionKind.BUY_SHOP:
        testcase.assertIsNotNone(action.shop_slot)
    elif action.kind == ActionKind.SELL_BENCH:
        testcase.assertIsNotNone(action.bench_slot)


class TestV12V13AbsoluteHighStarSellBan(unittest.TestCase):
    """Mission #1 (#5 — Sold 4* Dark Prince): Absolute 3* / 4* SELL_BENCH ban."""

    def setUp(self) -> None:
        self.brain = RoyaleKingBrain()

    def test_never_sells_3star_or_4star_bench_unit_across_all_paths(self) -> None:
        board = {
            HexCoord(0, 1): OwnedUnit("giant", 2),
            HexCoord(0, 2): OwnedUnit("valkyrie", 2),
            HexCoord(3, 1): OwnedUnit("archer", 2),
            HexCoord(3, 3): OwnedUnit("archer_queen", 2),
        }
        # Test both state.bench >= 3* (with obs flickering 1*) AND obs.bench_slots >= 3* (with stale state 1*/unknown)
        high_star_cases = [
            # 1. All 5 bench slots are 3*/4* in state.bench (obs says 1*)
            (
                [
                    OwnedUnit("dark_prince", 4),
                    OwnedUnit("stab_goblin", 4),
                    OwnedUnit("mini_pekka", 3),
                    OwnedUnit("bomber", 3),
                    OwnedUnit("knight", 3),
                ],
                tuple(SlotReading(True, 1, "unknown") for _ in range(BENCH_SIZE)),
            ),
            # 2. Stale state.bench says 1* / "unknown", live obs.bench_slots sees 3* / 4*!
            (
                [
                    OwnedUnit("unknown", 1),
                    OwnedUnit("dark_prince", 1),
                    OwnedUnit("bomber", 1),
                    OwnedUnit("unknown", 1),
                    OwnedUnit("stab_goblin", 1),
                ],
                (
                    SlotReading(True, 4, "dark_prince"),
                    SlotReading(True, 3, "dark_prince"),
                    SlotReading(True, 3, "bomber"),
                    SlotReading(True, 4, "unknown"),
                    SlotReading(True, 4, "stab_goblin"),
                ),
            ),
            # 3. state.bench has None slots, bench_full_banner=True, live obs sees 3*/4*
            (
                [None, None, None, None, None],
                (
                    SlotReading(True, 4, "dark_prince"),
                    SlotReading(True, 3, "mini_pekka"),
                    SlotReading(True, 3, "archer"),
                    SlotReading(True, 4, "stab_goblin"),
                    SlotReading(True, 3, "knight"),
                ),
            ),
        ]

        modifiers = ("", "pandoras_bench", "trade_training", "smart_trade", "echo_bench", "orb_galore")
        shops = [
            # Step 2C non-shop cleanup
            (),
            # Step 2A high-value affordable non-merge on full bench
            (
                ShopOffer(0, "mega_knight", cost=4, affordable=True, has_upgrade_arrow=False),
                ShopOffer(1, "boss_bandit", cost=5, affordable=True, has_upgrade_arrow=False),
                ShopOffer(2),
            ),
            # Step 2B desperate 1-HP liquidation for 3* merge!
            (
                ShopOffer(0, "archer_queen", cost=5, affordable=False, has_upgrade_arrow=True),
                ShopOffer(1, "valkyrie", cost=3, affordable=False, has_upgrade_arrow=True),
                ShopOffer(2),
            ),
        ]

        for bench_state, bench_obs in high_star_cases:
            for mod in modifiers:
                for shop in shops:
                    state = MatchShadowState(
                        round_number=6,
                        player_hp=1,
                        team_cap=4,
                        arena_modifier=mod or None,
                        board=dict(board),
                        bench=list(bench_state),
                    )
                    obs = ScreenObservation(
                        mode=ScreenMode.DEPLOY,
                        round_number=6,
                        time_left=12,
                        player_hp=1,
                        elixir=5 if (shop and shop[0].affordable) else 0,
                        team_deployed=4,
                        team_cap=4,
                        arena_modifier=mod or None,
                        bench_slots=bench_obs,
                        bench_full_banner=True,
                        shop=shop,
                    )
                    act = self.brain.choose_action(obs, state)
                    assert_valid_action(self, act)
                    self.assertNotEqual(
                        act.kind,
                        ActionKind.SELL_BENCH,
                        f"Emitted forbidden SELL_BENCH for mod={mod}, shop={shop}: {act}",
                    )

        # Hard post-condition safety gate blocks synthetic SELL_BENCH on >=3* state or obs slot
        st_gate = MatchShadowState(
            bench=[OwnedUnit("unknown", 1), OwnedUnit("dark_prince", 4), None, None, None]
        )
        obs_gate = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            bench_slots=(
                SlotReading(True, 3, "mini_pekka"),
                SlotReading(True, 1, "unknown"),
                SlotReading(),
                SlotReading(),
                SlotReading(),
            ),
        )
        blocked_0 = self.brain._enforce_action_safety_invariants(
            BotAction(kind=ActionKind.SELL_BENCH, bench_slot=0, reason="test"), obs_gate, st_gate
        )
        blocked_1 = self.brain._enforce_action_safety_invariants(
            BotAction(kind=ActionKind.SELL_BENCH, bench_slot=1, reason="test"), obs_gate, st_gate
        )
        self.assertEqual(blocked_0.kind, ActionKind.WAIT)
        self.assertEqual(blocked_1.kind, ActionKind.WAIT)

    def test_state_with_live_full_bench_preserves_existing_and_guards_banner_placeholders(self) -> None:
        board = {
            HexCoord(0, 1): OwnedUnit("giant", 3),
            HexCoord(0, 2): OwnedUnit("valkyrie", 3),
            HexCoord(3, 1): OwnedUnit("archer", 3),
            HexCoord(3, 3): OwnedUnit("musketeer", 3),
        }
        # 1. Never overwrite non-None state.bench[i]
        dp4 = OwnedUnit("dark_prince", 4)
        state = MatchShadowState(
            round_number=5,
            player_hp=6,
            team_cap=4,
            board=dict(board),
            bench=[dp4, OwnedUnit("archer_queen", 2), None, None, None],
        )
        obs_banner_only = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=10,
            elixir=2,
            team_deployed=4,
            team_cap=4,
            bench_full_banner=True,
            bench_slots=(
                SlotReading(True, 1, "bomber"),  # must NOT overwrite dp4!
                SlotReading(True, 1, "bomber"),  # must NOT overwrite archer_queen 2*!
                SlotReading(False, None, None),  # unconfirmed banner placeholder
                SlotReading(False, None, None),
                SlotReading(False, None, None),
            ),
        )
        synth = self.brain._state_with_live_full_bench(obs_banner_only, state, True)
        self.assertIs(synth.bench[0], dp4)
        self.assertEqual(synth.bench[0].stars, 4)
        self.assertEqual(synth.bench[1].troop_id, "archer_queen")
        self.assertEqual(synth.bench[1].stars, 2)

        # Unconfirmed banner-only placeholders with 2* non-subset bench units: NEVER sell 4* or unconfirmed!
        state_no_swap = MatchShadowState(
            round_number=5,
            player_hp=6,
            team_cap=4,
            board=dict(board),
            bench=[OwnedUnit("archer_queen", 2), OwnedUnit("pekka", 2), None, None, None],
        )
        act_unconfirmed = self.brain.choose_action(obs_banner_only, state_no_swap)
        self.assertNotEqual(act_unconfirmed.kind, ActionKind.SELL_BENCH)

        # 2. V13 f=8850..8965: When concrete known 1* trash exists (slot 3 bomber 1*),
        # NEVER sell an "unknown" slot (slot 2), even if obs.bench_slots[2].stars == 1!
        obs_with_known_trash = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=10,
            elixir=2,
            team_deployed=4,
            team_cap=4,
            bench_full_banner=True,
            bench_slots=(
                SlotReading(True, 2, "archer_queen"),
                SlotReading(True, 2, "pekka"),
                SlotReading(True, 1, "unknown"),
                SlotReading(True, 1, "bomber"),
                SlotReading(False, None, None),
            ),
        )
        act_known_first = self.brain.choose_action(obs_with_known_trash, state_no_swap)
        self.assertEqual(act_known_first.kind, ActionKind.SELL_BENCH)
        self.assertEqual(act_known_first.bench_slot, 3)  # Sells concrete bomber, NEVER unknown slot 2!


class TestV12V13StarDominanceDiscipline(unittest.TestCase):
    """Mission #2 (#3): Never replace 3*/4* or 2* board units with 1* units without sim-verified gain."""

    def setUp(self) -> None:
        self.brain = RoyaleKingBrain()

    def test_case1_over_cap_never_benches_3star_4star_or_2star_ahead_of_1star(self) -> None:
        # 5 units on board with cap=4: 4* dark_prince, 3* archer, 2* pekka, 2* valkyrie, 1* magic_archer
        state = MatchShadowState(
            round_number=5,
            player_hp=5,
            team_cap=4,
            board={
                HexCoord(0, 1): OwnedUnit("dark_prince", 4),
                HexCoord(0, 2): OwnedUnit("pekka", 2),
                HexCoord(0, 3): OwnedUnit("valkyrie", 2),
                HexCoord(3, 1): OwnedUnit("archer", 3),
                HexCoord(3, 3): OwnedUnit("magic_archer", 1),
            },
            bench=[None, None, None, None, None],
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=12,
            team_deployed=5,
            team_cap=4,
        )
        act = self.brain.choose_action(obs, state)
        assert_valid_action(self, act)
        self.assertEqual(act.kind, ActionKind.BOARD_TO_BENCH)
        self.assertEqual(act.source_hex, HexCoord(3, 3))  # Benches 1* magic_archer!

    def test_case3_never_swaps_3star_or_4star_board_unit_for_1star_or_2star_bench(self) -> None:
        # V13 f=8850..8965: 4* dark_prince and 3* mini_pekka on board MUST NEVER be swapped out
        # even at 1 HP when bench holds 2* mega_knight with ace_emblem!
        state = MatchShadowState(
            round_number=6,
            player_hp=1,
            team_cap=3,
            board={
                HexCoord(0, 1): OwnedUnit("dark_prince", 4),
                HexCoord(0, 2): OwnedUnit("mini_pekka", 3),
                HexCoord(3, 2): OwnedUnit("archer", 3),
            },
            bench=[
                OwnedUnit("mega_knight", 2, item_id="clan_emblem"),
                OwnedUnit("archer_queen", 2, item_id="ace_emblem"),
                None,
                None,
                None,
            ],
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=6,
            time_left=14,
            player_hp=1,
            team_deployed=3,
            team_cap=3,
        )
        act = self.brain.choose_action(obs, state)
        self.assertNotEqual(act.kind, ActionKind.BENCH_TO_BOARD)
        self.assertNotEqual(act.kind, ActionKind.BOARD_TO_BENCH)

    def test_case3_blocks_2star_to_1star_downgrade_including_at_low_hp(self) -> None:
        # Board has 2* units (including off-synergy 2* bomber); bench has 1* synergetic units.
        # Even at low HP (hp=2), brain must keep the 2* body rather than swapping in a 1* unit
        # that only adds a minor 2/2 trait!
        for hp in (8, 3, 2):
            state = MatchShadowState(
                round_number=4,
                player_hp=hp,
                team_cap=3,
                board={
                    HexCoord(0, 1): OwnedUnit("pekka", 2),
                    HexCoord(0, 2): OwnedUnit("valkyrie", 2),
                    HexCoord(3, 2): OwnedUnit("bomber", 2),
                },
                bench=[
                    OwnedUnit("mini_pekka", 1),  # only unlocks 2/6 Ace, not 4/4!
                    OwnedUnit("archer", 1),      # only unlocks 2/4 Clan, not 4/4!
                    None,
                    None,
                    None,
                ],
            )
            obs = ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=4,
                time_left=12,
                player_hp=hp,
                team_deployed=3,
                team_cap=3,
            )
            act = self.brain.choose_action(obs, state)
            self.assertNotEqual(
                act.kind,
                ActionKind.BENCH_TO_BOARD,
                f"Replaced 2* board unit with 1* bench unit at hp={hp}: {act}",
            )

    def test_case3_allows_2star_to_1star_when_urgent_0_frontline_tank_gains_12pct_sim_winrate(self) -> None:
        # Board has 0 frontline tanks (three fragile 2* ranged units) vs scouted melee/assassin enemy;
        # bench holds 1* mega_knight tank -> unlocks urgent 0->1 frontline tank AND mt_sim confirms >= +12% WR!
        state = MatchShadowState(
            round_number=4,
            player_hp=5,
            team_cap=3,
            next_opponent_has_assassins=True,
            board={
                HexCoord(3, 1): OwnedUnit("spear_goblin", 2),
                HexCoord(3, 2): OwnedUnit("firecracker", 2),
                HexCoord(3, 3): OwnedUnit("dart_goblin", 2),
            },
            bench=[OwnedUnit("mega_knight", 1), None, None, None, None],
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=12,
            player_hp=5,
            team_deployed=3,
            team_cap=3,
            scouted_board_slots={
                HexCoord(0, 1): SlotReading(True, 2, "knight"),
                HexCoord(0, 2): SlotReading(True, 1, "bandit"),
                HexCoord(0, 4): SlotReading(True, 1, "stab_goblin"),
            },
        )
        before_b = dict(state.board)
        after_b = {
            HexCoord(0, 2): OwnedUnit("mega_knight", 1),
            HexCoord(3, 1): OwnedUnit("firecracker", 2),
            HexCoord(3, 3): OwnedUnit("dart_goblin", 2),
        }
        opt_before = self.brain._optimal_board_assignment(
            list(before_b.values()), assassin_threat=True
        )
        opt_after = self.brain._optimal_board_assignment(
            list(after_b.values()), assassin_threat=True
        )
        wr_gain = self.brain._sim_winrate_gain(
            opt_before, opt_after, state=state, obs=obs, assassin_threat=True
        )
        allowed = self.brain._allows_2star_to_1star_swap(
            before_b,
            after_b,
            opt_after,
            OwnedUnit("mega_knight", 1),
            state=state,
            obs=obs,
            assassin_threat=True,
        )
        self.assertEqual(allowed, wr_gain >= 0.12)

        # Positive case: 0-frontline board with duplicate 2* spear_goblin vs scouted melee/assassin enemy;
        # bench holds 1* pekka + maidens_shield -> urgent 0->1 frontline tank AND mt_sim confirms >= +12% WR!
        state_gs = MatchShadowState(
            round_number=4,
            player_hp=5,
            team_cap=3,
                        board={
                HexCoord(3, 0): OwnedUnit("spear_goblin", 2),
                HexCoord(3, 1): OwnedUnit("spear_goblin", 2),
                HexCoord(3, 2): OwnedUnit("archer", 2),
            },
            bench=[OwnedUnit("pekka", 1, item_id="maidens_shield"), None, None, None, None],
        )
        obs_gs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=12,
            player_hp=5,
            team_deployed=3,
            team_cap=3,
            scouted_board_slots={
                HexCoord(0, 1): SlotReading(True, 2, "barbarian"),
                HexCoord(0, 2): SlotReading(True, 2, "stab_goblin"),
                HexCoord(0, 3): SlotReading(True, 1, "bandit"),
            },
        )
        b_gs_before = dict(state_gs.board)
        b_gs_after = {
            HexCoord(0, 2): OwnedUnit("pekka", 1, item_id="maidens_shield"),
            HexCoord(3, 1): OwnedUnit("spear_goblin", 2),
            HexCoord(3, 2): OwnedUnit("archer", 2),
        }
        opt_gs_before = self.brain._optimal_board_assignment(
            list(b_gs_before.values()), assassin_threat=False
        )
        opt_gs_after = self.brain._optimal_board_assignment(
            list(b_gs_after.values()), assassin_threat=False
        )
        wr_gs = self.brain._sim_winrate_gain(
            opt_gs_before, opt_gs_after, state=state_gs, obs=obs_gs, assassin_threat=False
        )
        self.assertGreaterEqual(wr_gs, 0.12)
        self.assertTrue(
            self.brain._allows_2star_to_1star_swap(
                b_gs_before,
                b_gs_after,
                opt_gs_after,
                OwnedUnit("pekka", 1, item_id="maidens_shield"),
                state=state_gs,
                obs=obs_gs,
                assassin_threat=False,
            )
        )
        act_gs = self.brain.choose_action(obs_gs, state_gs)
        assert_valid_action(self, act_gs)
        self.assertEqual(act_gs.kind, ActionKind.BENCH_TO_BOARD)
        self.assertEqual(act_gs.bench_slot, 0)

        # Conversely, a minor 2/2 trait swap without 4/4 milestone or 0-frontline emergency is ALWAYS rejected
        minor_before = {
            HexCoord(0, 1): OwnedUnit("pekka", 2),
            HexCoord(0, 2): OwnedUnit("valkyrie", 2),
            HexCoord(3, 2): OwnedUnit("bomber", 2),
        }
        minor_after = {
            HexCoord(0, 1): OwnedUnit("pekka", 2),
            HexCoord(0, 2): OwnedUnit("valkyrie", 2),
            HexCoord(3, 2): OwnedUnit("archer", 1),
        }
        self.assertFalse(
            self.brain._allows_2star_to_1star_swap(
                minor_before,
                minor_after,
                minor_after,
                OwnedUnit("archer", 1),
                state=state,
                obs=obs,
                assassin_threat=False,
            )
        )


class TestV12V13DuplicateTroopAndCornerCarryFixes(unittest.TestCase):
    """Mission #3 (#7): Duplicate troop board penalty & anti-AoE backline carry spreading."""

    def setUp(self) -> None:
        self.brain = RoyaleKingBrain()

    def test_duplicate_troop_penalty_prefers_distinct_troop_unless_distinct_under_cap(self) -> None:
        self.assertGreaterEqual(DUP_TROOP_PENALTY, 40.0)
        # V12 f=12465 & f=18400: 3* archer + 2* archer OR 2* princess + 1* princess
        # With cap=3 and a distinct 1* valkyrie available, solver MUST pick [giant 2*, archer 3*, valkyrie 1*]
        # over [giant 2*, archer 3*, archer 2*] because duplicate archer gives 0 traits and -40.0 penalty!
        state = MatchShadowState(
            round_number=5,
            player_hp=6,
            team_cap=3,
            board={
                HexCoord(0, 2): OwnedUnit("giant", 2),
                HexCoord(3, 1): OwnedUnit("archer", 3),
                HexCoord(3, 3): OwnedUnit("archer", 2),
            },
            bench=[OwnedUnit("valkyrie", 1), None, None, None, None],
        )
        entries, _ = self.brain._find_best_subset(state, 3)
        chosen_tids = [u.troop_id for _, _, u in entries]
        self.assertEqual(len(chosen_tids), 3)
        self.assertEqual(len(set(chosen_tids)), 3)
        self.assertIn("valkyrie", chosen_tids)

        # InDEPLOY, Case 3 swaps out the duplicate 2* archer (actually wait: 2* archer -> 1* valkyrie is gated
        # unless same/higher stars, so test with 2* valkyrie or two 1* princesses!)
        state_dup_princess = MatchShadowState(
            round_number=4,
            player_hp=7,
            team_cap=3,
            board={
                HexCoord(0, 2): OwnedUnit("knight", 2),
                HexCoord(3, 0): OwnedUnit("princess", 2),
                HexCoord(3, 1): OwnedUnit("princess", 1),
            },
            bench=[OwnedUnit("musketeer", 1), None, None, None, None],
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY, round_number=4, time_left=12, team_deployed=3, team_cap=3
        )
        act = self.brain.choose_action(obs, state_dup_princess)
        assert_valid_action(self, act)
        self.assertEqual(act.kind, ActionKind.BENCH_TO_BOARD)
        self.assertEqual(act.bench_slot, 0)
        self.assertEqual(act.target_hex, HexCoord(3, 1))  # Replaces duplicate 1* princess, keeps 2* princess!

        # When total distinct owned troops < effective_cap (only 2 distinct troops, 3 units total, cap=3),
        # solver STILL deploys all 3 units rather than leaving board under-cap!
        state_only_dups = MatchShadowState(
            round_number=2,
            player_hp=9,
            team_cap=3,
            board={
                HexCoord(0, 2): OwnedUnit("knight", 2),
                HexCoord(3, 1): OwnedUnit("princess", 2),
            },
            bench=[OwnedUnit("princess", 1), None, None, None, None],
        )
        entries_under, _ = self.brain._find_best_subset(state_only_dups, 3)
        self.assertEqual(len(entries_under), 3)

    def test_two_princesses_or_ranged_carries_spread_out_of_corner_unless_assassin_threat(self) -> None:
        # V12 f=18400: Two princesses clumped in left corner (3,0) and (3,1) with knight in front (2/2 Noble!)
        state_corner = MatchShadowState(
            round_number=4,
            player_hp=7,
            team_cap=3,
            lobby_has_assassins=False,
            next_opponent_has_assassins=False,
            board={
                HexCoord(0, 2): OwnedUnit("knight", 2),
                HexCoord(3, 0): OwnedUnit("princess", 2),
                HexCoord(3, 1): OwnedUnit("princess", 1),
            },
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY, round_number=4, time_left=12, team_deployed=3, team_cap=3
        )
        for _ in range(5):
            act = self.brain.choose_action(obs, state_corner)
            if act.kind == ActionKind.WAIT:
                break
            self.assertEqual(act.kind, ActionKind.MOVE_ON_BOARD)
            src, dst = act.source_hex, act.target_hex
            if dst in state_corner.board:
                state_corner.board[src], state_corner.board[dst] = (
                    state_corner.board[dst],
                    state_corner.board[src],
                )
            else:
                state_corner.board[dst] = state_corner.board.pop(src)

        p_coords = [c for c, u in state_corner.board.items() if u.troop_id == "princess"]
        self.assertEqual(len(p_coords), 2)
        self.assertGreaterEqual(abs(p_coords[0].col - p_coords[1].col), 2)
        self.assertNotIn(HexCoord(3, 0), p_coords)

        # Also check two distinct non-Noble carries stacked in corner (3,0) + (3,1) -> spread out!
        state_two_carries = MatchShadowState(
            round_number=4,
            player_hp=7,
            team_cap=3,
            board={
                HexCoord(0, 2): OwnedUnit("giant", 2),
                HexCoord(3, 0): OwnedUnit("princess", 2),
                HexCoord(3, 1): OwnedUnit("archer_queen", 2),
            },
        )
        act_spread = self.brain.choose_action(obs, state_two_carries)
        self.assertEqual(act_spread.kind, ActionKind.MOVE_ON_BOARD)
        self.assertIn(act_spread.source_hex, (HexCoord(3, 0), HexCoord(3, 1)))


class TestV12V13PekkaFullBenchAndHiddenForensicBugs(unittest.TestCase):
    """Mission #4 (#1, #6, #8 & @forensics #21): P.E.K.K.A, 4* merge ban, full-bench guard, anti-thrash."""

    def setUp(self) -> None:
        self.brain = RoyaleKingBrain()

    def test_4star_unit_never_merges_further_even_with_false_upgrade_arrow(self) -> None:
        state_board_4s = MatchShadowState(
            round_number=6,
            player_hp=6,
            team_cap=4,
            board={
                HexCoord(0, 2): OwnedUnit("dark_prince", 4),
                HexCoord(3, 2): OwnedUnit("archer", 2),
            },
            bench=[OwnedUnit("knight", 1), None, None, None, None],
        )
        false_arrow_dp = ShopOffer(0, "dark_prince", cost=3, affordable=True, has_upgrade_arrow=True)
        self.assertFalse(self.brain._will_offer_merge(false_arrow_dp, state_board_4s))
        self.assertFalse(self.brain._will_merge_on_buy(false_arrow_dp, state_board_4s))

        # Also when state thinks 1* due to stale memory, but live obs.bench_slots sees 4*!
        state_stale = MatchShadowState(
            round_number=6,
            player_hp=6,
            team_cap=4,
            board={HexCoord(0, 2): OwnedUnit("giant", 2)},
            bench=[
                OwnedUnit("stab_goblin", 1),
                OwnedUnit("knight", 1),
                OwnedUnit("bomber", 1),
                OwnedUnit("valkyrie", 1),
                OwnedUnit("archer", 1),
            ],
        )
        obs_live_4s = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=6,
            time_left=10,
            elixir=8,
            team_deployed=1,
            team_cap=1,
            bench_slots=(
                SlotReading(True, 4, "stab_goblin"),
                SlotReading(True, 1, "knight"),
                SlotReading(True, 1, "bomber"),
                SlotReading(True, 1, "valkyrie"),
                SlotReading(True, 1, "archer"),
            ),
            shop=(
                ShopOffer(0, "stab_goblin", cost=2, affordable=True, has_upgrade_arrow=True),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        self.assertFalse(
            self.brain._will_offer_merge(obs_live_4s.shop[0], state_stale, obs=obs_live_4s)
        )
        self.assertFalse(
            self.brain._can_buy_into_full_bench(obs_live_4s.shop[0], state_stale, obs_live_4s)
        )
        act = self.brain.choose_action(obs_live_4s, state_stale)
        self.assertNotEqual(act.kind, ActionKind.BUY_SHOP)

    def test_full_bench_blocks_non_merging_buy_across_first_free_cycling_battle_and_false_arrow(self) -> None:
        board = {
            HexCoord(0, 1): OwnedUnit("giant", 2),
            HexCoord(0, 2): OwnedUnit("pekka", 2),
            HexCoord(3, 1): OwnedUnit("archer", 2),
            HexCoord(3, 3): OwnedUnit("archer_queen", 2),
        }
        distinct_5_bench = [
            OwnedUnit("giant", 1),
            OwnedUnit("pekka", 1),
            OwnedUnit("archer", 1),
            OwnedUnit("archer_queen", 1),
            OwnedUnit("valkyrie", 1),
        ]
        # Shop offers cards that do NOT match any 1* copy (pekka on board is 2*, pekka on bench is 1* -> wait:
        # test dark_prince with false upgrade arrow, bomber for cycling, boss_bandit for First Free!)
        non_merge_shop = (
            ShopOffer(0, "dark_prince", cost=3, affordable=True, has_upgrade_arrow=True),
            ShopOffer(1, "bomber", cost=2, affordable=True, has_upgrade_arrow=False),
            ShopOffer(2, "boss_bandit", cost=5, affordable=True, has_upgrade_arrow=False),
        )
        for mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE):
            for mod, ff, fc in (("", False, False), ("first_free", True, False), ("first_choice", False, True)):
                state = MatchShadowState(
                    round_number=5,
                    player_hp=6,
                    team_cap=4,
                    arena_modifier=mod or None,
                    first_free_available=ff,
                    first_choice_available=fc,
                    board=dict(board),
                    bench=list(distinct_5_bench),
                )
                obs = ScreenObservation(
                    mode=mode,
                    round_number=5,
                    time_left=12,
                    elixir=15,
                    team_deployed=4,
                    team_cap=4,
                    arena_modifier=mod or None,
                    bench_full_banner=True,
                    bench_slots=tuple(SlotReading(True, u.stars, u.troop_id) for u in distinct_5_bench),
                    shop=non_merge_shop,
                )
                act = self.brain.choose_action(obs, state)
                assert_valid_action(self, act)
                self.assertNotEqual(
                    act.kind,
                    ActionKind.BUY_SHOP,
                    f"Emitted BUY_SHOP on 5/5 full bench in mode={mode}, mod={mod}: {act}",
                )

        # Confirmed <4* merge copy (1* valkyrie in bench slot 4) IS still allowed to merge on full bench!
        state_ok = MatchShadowState(
            round_number=5,
            player_hp=6,
            team_cap=4,
            board=dict(board),
            bench=list(distinct_5_bench),
        )
        obs_ok = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=12,
            elixir=15,
            team_deployed=4,
            team_cap=4,
            bench_full_banner=True,
            bench_slots=tuple(SlotReading(True, u.stars, u.troop_id) for u in distinct_5_bench),
            shop=(
                ShopOffer(0, "valkyrie", cost=3, affordable=True, has_upgrade_arrow=True),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        act_ok = self.brain.choose_action(obs_ok, state_ok)
        self.assertEqual(act_ok.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_ok.shop_slot, 0)

    def test_v13_minus_one_elixir_full_bench_buy_sell_thrashing_prevented(self) -> None:
        # V13 f=12510..13695 reproduction:
        # 5/5 board deployed, 4/5 bench slots hold real pairs, 5th slot is empty (4/5 occupied),
        # elixir=4 (below R5 cycle_threshold=5). Shop offers a non-merging 3-cost card (dark_prince)
        # that shares 1 minor trait (Vanguard with valkyrie) so raw buy_value > 9.0,
        # BUT its post-buy bench keep_val <= 8.5 (Step 2C would immediately sell it next tick for -1 elixir!).
        board = {
            HexCoord(0, 1): OwnedUnit("pekka", 2),
            HexCoord(0, 2): OwnedUnit("valkyrie", 2),
            HexCoord(0, 3): OwnedUnit("mini_pekka", 3),
            HexCoord(3, 1): OwnedUnit("archer", 3),
            HexCoord(3, 3): OwnedUnit("archer_queen", 2),
        }
        state_4of5 = MatchShadowState(
            round_number=5,
            player_hp=6,
            team_cap=5,
            board=dict(board),
            bench=[
                OwnedUnit("pekka", 1),
                OwnedUnit("valkyrie", 1),
                OwnedUnit("archer_queen", 1),
                OwnedUnit("mega_knight", 2),
                None,
            ],
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=10,
            elixir=4,
            player_hp=6,
            team_deployed=5,
            team_cap=5,
            shop=(
                ShopOffer(0, "dark_prince", cost=3, affordable=True, has_upgrade_arrow=False),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        act = self.brain.choose_action(obs, state_4of5)
        self.assertNotEqual(
            act.kind,
            ActionKind.BUY_SHOP,
            f"Bought 1* trash into 5th bench slot that Step 2C would immediately sell: {act}",
        )

        # Conversely, when 4/5 bench holds disposable 1* off-comp trash (keep=1.5), buying a worth-it
        # shop card into B4 IS allowed (no deadlock), and on 5/5 full bench with 2* board units
        # carrying synthetic upgrade arrows, unrelated 1* bench trash is sold rather than deadlocking!
        state_4of5_trash = MatchShadowState(
            round_number=3,
            player_hp=8,
            team_cap=2,
            board={
                HexCoord(0, 1): OwnedUnit("knight", 2),
                HexCoord(0, 2): OwnedUnit("giant", 2),
            },
            bench=[
                OwnedUnit("archer", 1),
                OwnedUnit("bomber", 1),
                OwnedUnit("spear_goblin", 1),
                OwnedUnit("musketeer", 1),
                None,
            ],
        )
        obs_4of5_trash = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=15,
            elixir=4,
            player_hp=8,
            team_deployed=2,
            team_cap=2,
            shop=(
                ShopOffer(0, "valkyrie", cost=3, affordable=True),
                ShopOffer(1, "firecracker", cost=2, affordable=True),
                ShopOffer(2),
            ),
        )
        self.assertEqual(self.brain.choose_action(obs_4of5_trash, state_4of5_trash).kind, ActionKind.BUY_SHOP)

        state_5of5_arrow2 = MatchShadowState(
            round_number=3,
            player_hp=8,
            team_cap=2,
            board={
                HexCoord(0, 2): OwnedUnit("mega_knight", 2),
                HexCoord(3, 0): OwnedUnit("archer_queen", 2),
            },
            bench=[
                OwnedUnit("bomber", 1),
                OwnedUnit("spear_goblin", 1),
                OwnedUnit("firecracker", 1),
                OwnedUnit("stab_goblin", 1),
                OwnedUnit("knight", 1),
            ],
        )
        obs_5of5_arrow2 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=12,
            elixir=5,
            team_deployed=2,
            team_cap=2,
            shop=(
                ShopOffer(0, "mega_knight", cost=4, affordable=True, has_upgrade_arrow=True),
                ShopOffer(1, "archer_queen", cost=5, affordable=True, has_upgrade_arrow=True),
                ShopOffer(2, "valkyrie", cost=3, affordable=True, has_upgrade_arrow=False),
            ),
        )
        self.assertEqual(
            self.brain.choose_action(obs_5of5_arrow2, state_5of5_arrow2).kind,
            ActionKind.SELL_BENCH,
        )

    def test_pekka_frontline_placement_and_v13_archer_mini_pekka_rescue(self) -> None:
        # 1. P.E.K.K.A deploys directly to frontline row 0 and stays stable without swap oscillation
        state_pekka = MatchShadowState(
            round_number=3,
            player_hp=8,
            team_cap=3,
            board={
                HexCoord(0, 1): OwnedUnit("knight", 2),
                HexCoord(3, 2): OwnedUnit("archer", 2),
            },
            bench=[OwnedUnit("pekka", 2), OwnedUnit("bomber", 1), None, None, None],
        )
        obs_deploy = ScreenObservation(
            mode=ScreenMode.DEPLOY, round_number=3, time_left=12, team_deployed=2, team_cap=3
        )
        act_deploy = self.brain.choose_action(obs_deploy, state_pekka)
        self.assertEqual(act_deploy.kind, ActionKind.BENCH_TO_BOARD)
        self.assertEqual(act_deploy.bench_slot, 0)
        self.assertEqual(act_deploy.target_hex.row, 0)

        # 2. V13 f=11420..12470: 3* archer stranded on frontline (0,2) while 3* mini_pekka
        # (flank_assassin -> PG_FLANK_ASSASSIN when 2/4 Assassin active) sits on backline (3,1)!
        state_v13_rescue = MatchShadowState(
            round_number=6,
            player_hp=5,
            team_cap=5,
            board={
                HexCoord(0, 0): OwnedUnit("bandit", 2),
                HexCoord(0, 1): OwnedUnit("pekka", 2),
                HexCoord(0, 2): OwnedUnit("archer", 3),       # stranded frontline carry!
                HexCoord(0, 3): OwnedUnit("valkyrie", 2),
                HexCoord(3, 1): OwnedUnit("mini_pekka", 3),   # PG_FLANK_ASSASSIN in backline!
            },
        )
        obs_rescue = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=6,
            time_left=12,
            elixir=1,
            team_deployed=5,
            team_cap=5,
        )
        rescue_act = self.brain.choose_action(obs_rescue, state_v13_rescue)
        assert_valid_action(self, rescue_act)
        self.assertEqual(rescue_act.kind, ActionKind.MOVE_ON_BOARD)
        self.assertEqual(rescue_act.source_hex, HexCoord(0, 2))
        self.assertEqual(rescue_act.target_hex, HexCoord(3, 1))


class TestSeason12RoyaleKingMetaEngine(unittest.TestCase):
    """Mission #5 (#9): Empirical Season 12 META_ARCHETYPES & Dynamic Pivot Scorer."""

    def setUp(self) -> None:
        self.brain = RoyaleKingBrain()

    def test_meta_archetypes_schema_integrity_and_winrate_ranking(self) -> None:
        self.assertGreaterEqual(len(META_ARCHETYPES), 8)
        prev_wr = 1.0
        for arch in META_ARCHETYPES:
            self.assertGreater(arch.sim_win_rate, 0.50)
            self.assertLessEqual(arch.sim_win_rate, prev_wr)
            prev_wr = arch.sim_win_rate
            self.assertEqual(len(arch.core_troops), 6)
            self.assertEqual(len(set(arch.core_troops)), 6)
            for tid in arch.core_troops + arch.flex_troops:
                self.assertIn(tid, TROOPS)
            for qt in arch.required_quest_troops:
                self.assertIn(qt, TROOPS)
                self.assertTrue(TROOPS[qt].quest_unlock)
            for tr, th in arch.primary_traits:
                self.assertIn(tr, TRAITS)
                self.assertIn(th, TRAITS[tr].thresholds)
            for emb in arch.preferred_emblems:
                self.assertIn(emb, ITEMS)

    def test_dynamic_meta_scorer_pivots_on_quest_unlocks_cores_emblems_and_pool_contestation(self) -> None:
        # 1. Without giant_skeleton unlocked, Arbaz non-quest S+ 4-Tank Ace Superstar leads
        state_base = MatchShadowState(
            round_number=3,
            player_hp=8,
            team_cap=4,
            board={
                HexCoord(0, 1): OwnedUnit("giant", 2),
                HexCoord(0, 2): OwnedUnit("knight", 2),
                HexCoord(3, 2): OwnedUnit("archer_queen", 2),
            },
        )
        ranked_base = self.brain.score_meta_archetypes(state_base)
        self.assertEqual(ranked_base[0][0].archetype_id, "arbaz_4tank_ace_superstar")

        # Unlocking giant_skeleton immediately pivots top archetype to S+ tank_superstar_fortress_q (92.2% WR)!
        state_gs_unlocked = MatchShadowState(
            round_number=3,
            player_hp=8,
            team_cap=4,
            unlocked_quest_troops=["giant_skeleton"],
            board=dict(state_base.board),
        )
        ranked_gs = self.brain.score_meta_archetypes(state_gs_unlocked)
        self.assertEqual(ranked_gs[0][0].archetype_id, "tank_superstar_fortress_q")

        # Geared / 3* Golden Knight + Dark Prince pivots to Arbaz Full-Tank Holy GK Brawlers,
        # and enemy 3* Dagger Duchess hyper-carry boosts 4-Tank anti_duchess fit!
        state_holy_gk = MatchShadowState(
            round_number=5,
            player_hp=7,
            team_cap=4,
            board={
                HexCoord(0, 1): OwnedUnit("knight", 2),
                HexCoord(0, 2): OwnedUnit("mega_knight", 2),
                HexCoord(1, 1): OwnedUnit("golden_knight", 3, item_id="dagger"),
                HexCoord(1, 2): OwnedUnit("dark_prince", 2),
            },
        )
        obs_duchess = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            scouted_board_slots={HexCoord(0, 2): SlotReading(True, 3, "mini_pekka", has_item=True)},
        )
        ranked_gk_calm = dict(
            (a.archetype_id, s) for a, s in self.brain.score_meta_archetypes(state_holy_gk)
        )
        ranked_gk_duchess = self.brain.score_meta_archetypes(state_holy_gk, obs=obs_duchess)
        self.assertEqual(ranked_gk_duchess[0][0].archetype_id, "arbaz_4tank_holy_gk")
        self.assertGreater(
            dict((a.archetype_id, s) for a, s in ranked_gk_duchess)["arbaz_4tank_holy_gk"],
            ranked_gk_calm["arbaz_4tank_holy_gk"] + 8.0,
        )

        # 2. Early Forest rolls + forest_emblem pivot seamlessly to forest_ace_vanguard!
        state_forest = MatchShadowState(
            round_number=3,
            player_hp=8,
            team_cap=4,
            inventory_item_id="forest_emblem",
            board={
                HexCoord(0, 1): OwnedUnit("bandit", 2),
                HexCoord(0, 2): OwnedUnit("boss_bandit", 2),
                HexCoord(3, 1): OwnedUnit("firecracker", 2),
                HexCoord(3, 3): OwnedUnit("magic_archer", 2),
            },
        )
        ranked_forest = self.brain.score_meta_archetypes(state_forest)
        self.assertEqual(ranked_forest[0][0].archetype_id, "forest_ace_vanguard")

        # Meta shop offer scorer rewards core units (mega_knight) over off-comp clutter (dart_goblin)
        mk_meta_bonus = self.brain._score_shop_offer("mega_knight", state_forest)
        dg_meta_bonus = self.brain._score_shop_offer("dart_goblin", state_forest)
        self.assertGreater(mk_meta_bonus, 2.0)
        self.assertLess(dg_meta_bonus, 0.0)

        # Meta bench keep value retains archetype cores
        self.assertGreater(
            self.brain._unit_keep_value("mini_pekka", state_forest),
            self.brain._unit_keep_value("dart_goblin", state_forest),
        )

        # 3. Pool contestation awareness via BeliefPoolTracker:
        # When opponents hoard tank_superstar_fortress cores, scorer penalizes the contested comp
        state_uncontested = MatchShadowState(
            round_number=2,
            player_hp=9,
            team_cap=2,
            board={HexCoord(0, 2): OwnedUnit("boss_bandit", 2)},
        )
        state_contested = MatchShadowState(
            round_number=2,
            player_hp=9,
            team_cap=2,
            board={HexCoord(0, 2): OwnedUnit("boss_bandit", 2)},
            opponent_pool_taken={
                "giant": 7,
                "knight": 7,
                "goblin_machine": 7,
                "archer_queen": 7,
                "mega_knight": 7,
            },
        )
        belief = BeliefPoolTracker()
        belief.update_from_state(state_contested)
        fit_uncontested = dict(
            (a.archetype_id, s) for a, s in self.brain.score_meta_archetypes(state_uncontested)
        )["tank_superstar_fortress"]
        fit_contested = dict(
            (a.archetype_id, s)
            for a, s in self.brain.score_meta_archetypes(state_contested, belief=belief)
        )["tank_superstar_fortress"]
        self.assertLess(fit_contested, fit_uncontested - 10.0)

        # 4. Quest choice favors S+ quest troop unlock (giant_skeleton) & matching emblems, latency < 25ms
        obs_quest = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=3,
            time_left=12,
            quest_options=(
                QuestOption(index=0, reward_id="goblin_emblem", raw_label="Goblin Emblem", confidence=0.95),
                QuestOption(index=1, reward_id="tank_emblem", raw_label="Tank Emblem", confidence=0.95),
            ),
        )
        t0 = time.perf_counter()
        q_act = self.brain.choose_action(obs_quest, state_base)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 25.0)
        self.assertEqual(q_act.kind, ActionKind.CHOOSE_QUEST)
        self.assertEqual(q_act.quest_index, 1)

    def test_top1_scouting_cadence_and_1v1_finals_star_block_denial_loop(self) -> None:
        # --- Part A: Top-1 Scouting Discipline (#33) ---
        opps_4p = (
            OpponentSlotReading(0, is_self=True, alive=True, hp=8),
            OpponentSlotReading(1, is_self=False, is_next_opponent=True, alive=True, hp=7),
            OpponentSlotReading(2, is_self=False, is_next_opponent=False, alive=True, hp=6),
            OpponentSlotReading(3, is_self=False, is_next_opponent=False, alive=True, hp=5),
        )
        state_shop = MatchShadowState(
            round_number=3,
            player_hp=8,
            team_cap=3,
            board={
                HexCoord(0, 1): OwnedUnit("giant", 2),
                HexCoord(0, 2): OwnedUnit("knight", 2),
                HexCoord(3, 2): OwnedUnit("archer_queen", 2),
            },
        )
        # 1. RETURN_FROM_SCOUT is absolute #1 priority
        self.assertEqual(
            self.brain.choose_action(
                ScreenObservation(mode=ScreenMode.DEPLOY, scouting_back_visible=True), state_shop
            ).kind,
            ActionKind.RETURN_FROM_SCOUT,
        )
        # 2. High elixir (elixir=6) with urgent meta-core / >=2* pair buy -> buys immediately BEFORE scouting!
        obs_urgent_buy = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=18,
            elixir=6,
            team_deployed=3,
            team_cap=3,
            opponents=opps_4p,
            shop=(
                ShopOffer(0, "mega_knight", cost=4, affordable=True),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        act_buy_first = self.brain.choose_action(obs_urgent_buy, state_shop)
        self.assertEqual(act_buy_first.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_buy_first.shop_slot, 0)

        # 3. Once urgent shopping is done (elixir=4, off-comp shop), scouts ONLY next_opponent (slot 1),
        # and does NOT scout a 2nd opponent while elixir > 2!
        obs_high_elx_no_urgent = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=18,
            elixir=4,
            team_deployed=3,
            team_cap=3,
            opponents=opps_4p,
            shop=(ShopOffer(0, "bomber", cost=2, affordable=True), ShopOffer(1), ShopOffer(2)),
        )
        act_s1 = self.brain.choose_action(obs_high_elx_no_urgent, state_shop)
        self.assertEqual(act_s1.kind, ActionKind.SCOUT_OPPONENT)
        self.assertEqual(act_s1.opponent_slot, 1)
        state_shop.scouted_slots_this_round.add(1)
        self.assertNotEqual(
            self.brain.choose_action(obs_high_elx_no_urgent, state_shop).kind,
            ActionKind.SCOUT_OPPONENT,
        )

        # 4. At elixir <= 2, allows episodic 2nd un-scouted opponent in R3, then blocks 2nd scout in R4 (<2 rounds)!
        obs_low_elx_r3 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=17,
            elixir=2,
            team_deployed=3,
            team_cap=3,
            opponents=opps_4p,
        )
        act_s2_r3 = self.brain.choose_action(obs_low_elx_r3, state_shop)
        self.assertEqual(act_s2_r3.kind, ActionKind.SCOUT_OPPONENT)
        self.assertIn(act_s2_r3.opponent_slot, (2, 3))

        state_shop.round_number = 4
        state_shop.scouted_slots_this_round = {1}
        obs_low_elx_r4 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=17,
            elixir=1,
            team_deployed=3,
            team_cap=3,
            opponents=opps_4p,
        )
        self.assertNotEqual(
            self.brain.choose_action(obs_low_elx_r4, state_shop).kind,
            ActionKind.SCOUT_OPPONENT,
        )

        # --- Part B: 1v1 Finals Star-Block Denial Loop (#36) ---
        brain_1v1 = RoyaleKingBrain()
        opps_1v1 = (
            OpponentSlotReading(0, is_self=True, alive=True, hp=5),
            OpponentSlotReading(1, is_self=False, is_next_opponent=False, alive=True, hp=4),
            OpponentSlotReading(2, is_self=False, alive=False, hp=0),
            OpponentSlotReading(3, is_self=False, alive=False, hp=0),
        )
        board_1v1 = {
            HexCoord(0, 1): OwnedUnit("bandit", 2),
            HexCoord(0, 2): OwnedUnit("boss_bandit", 2),
            HexCoord(3, 1): OwnedUnit("firecracker", 2),
            HexCoord(3, 3): OwnedUnit("magic_archer", 2),
        }
        state_1v1 = MatchShadowState(
            round_number=6,
            player_hp=5,
            team_cap=4,
            board=dict(board_1v1),
            opponent_pool_taken={"golden_knight": 4, "archer_queen": 2},
        )
        # Step 1: Always flash-peeks sole surviving finalist once per round (even without pink highlight!)
        obs_1v1_peek = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=6,
            time_left=18,
            elixir=10,
            team_deployed=4,
            team_cap=4,
            opponents=opps_1v1,
            shop=(
                ShopOffer(0, "golden_knight", cost=5, affordable=True),
                ShopOffer(1, "archer_queen", cost=5, affordable=True),
                ShopOffer(2),
            ),
        )
        peek_act = brain_1v1.choose_action(obs_1v1_peek, state_1v1)
        self.assertEqual(peek_act.kind, ActionKind.SCOUT_OPPONENT)
        self.assertEqual(peek_act.opponent_slot, 1)

        # Step 2: After peeking finalist, buys off-trait 5-cost Golden Knight (blocking 3*->4*)!
        state_1v1.scouted_slots_this_round.add(1)
        buy_gk = brain_1v1.choose_action(obs_1v1_peek, state_1v1)
        self.assertEqual(buy_gk.kind, ActionKind.BUY_SHOP)
        self.assertEqual(buy_gk.shop_slot, 0)

        # Also when bench is empty (0 denial slots), 1v1 2*->3* carry denial DOES buy Archer Queen!
        state_1v1_aq_only = MatchShadowState(
            round_number=6,
            player_hp=5,
            team_cap=4,
            board=dict(board_1v1),
            scouted_slots_this_round={1},
            opponent_pool_taken={"archer_queen": 2},
        )
        obs_1v1_buy_aq = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=6,
            time_left=15,
            elixir=6,
            team_deployed=4,
            team_cap=4,
            opponents=opps_1v1,
            shop=(
                ShopOffer(0),
                ShopOffer(1, "archer_queen", cost=5, affordable=True),
                ShopOffer(2, "bomber", cost=2, affordable=True),
            ),
        )
        buy_aq_first = brain_1v1.choose_action(obs_1v1_buy_aq, state_1v1_aq_only)
        self.assertEqual(buy_aq_first.kind, ActionKind.BUY_SHOP)
        self.assertEqual(buy_aq_first.shop_slot, 1)

        # Rule A: Strict 1v1 ONLY — in a 3-player lobby (alive_non_self == 2), NEVER buys off-trait denial!
        opps_3p = (
            OpponentSlotReading(0, is_self=True, alive=True, hp=5),
            OpponentSlotReading(1, is_self=False, is_next_opponent=True, alive=True, hp=4),
            OpponentSlotReading(2, is_self=False, alive=True, hp=3),
            OpponentSlotReading(3, is_self=False, alive=False, hp=0),
        )
        state_3p = MatchShadowState(
            round_number=6,
            player_hp=5,
            team_cap=4,
            board=dict(board_1v1),
            scouted_slots_this_round={1},
            opponent_pool_taken={"golden_knight": 6, "archer_queen": 4},
        )
        obs_3p = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=6,
            time_left=15,
            elixir=6,
            team_deployed=4,
            team_cap=4,
            opponents=opps_3p,
            shop=(
                ShopOffer(0, "golden_knight", cost=5, affordable=True),
                ShopOffer(1, "archer_queen", cost=5, affordable=True),
                ShopOffer(2),
            ),
        )
        self.assertNotEqual(brain_1v1.choose_action(obs_3p, state_3p).kind, ActionKind.BUY_SHOP)

        # Rule B: Hard Cap = MAX 1 Bench Slot Held for Denial!
        # Once slot 0 holds 1* Golden Knight denial, REFUSE buying a 2nd non-merging denial card (Archer Queen)!
        state_1v1.bench[0] = OwnedUnit("golden_knight", 1)
        obs_1v1_second_denial = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=6,
            time_left=15,
            elixir=6,
            team_deployed=4,
            team_cap=4,
            opponents=opps_1v1,
            shop=(
                ShopOffer(0),
                ShopOffer(1, "archer_queen", cost=5, affordable=True),
                ShopOffer(2),
            ),
        )
        self.assertNotEqual(
            brain_1v1.choose_action(obs_1v1_second_denial, state_1v1).kind,
            ActionKind.BUY_SHOP,
        )

        # Rule C (Before Buy): When 4/5 bench slots are occupied (occupied_bench_before_buy == 4 > 3),
        # REFUSE buying a non-merging denial card so >= 1 empty cycling slot is ALWAYS preserved!
        state_4of5_no_denial = MatchShadowState(
            round_number=6,
            player_hp=5,
            team_cap=4,
            board=dict(board_1v1),
            scouted_slots_this_round={1},
            opponent_pool_taken={"golden_knight": 6},
            bench=[
                OwnedUnit("bandit", 1),
                OwnedUnit("boss_bandit", 1),
                OwnedUnit("firecracker", 1),
                OwnedUnit("magic_archer", 1),
                None,
            ],
        )
        obs_4of5_denial = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=6,
            time_left=15,
            elixir=6,
            team_deployed=4,
            team_cap=4,
            opponents=opps_1v1,
            shop=(ShopOffer(0, "golden_knight", cost=5, affordable=True), ShopOffer(1), ShopOffer(2)),
        )
        self.assertNotEqual(
            brain_1v1.choose_action(obs_4of5_denial, state_4of5_no_denial).kind,
            ActionKind.BUY_SHOP,
        )

        # Step 3 & Rule C (On 5/5 Bench):
        # (a) When >= 1 other cyclable 1* trash slot (stab_goblin) exists on 5/5 bench,
        # the single 3*->4* Golden Knight lockout card (even with rem_pool == 0!) holds its slot (keep > 25),
        # and _proactive_bench_cleanup sells the 1* trash slot (slot 4) to keep cycling!
        state_1v1_with_trash = MatchShadowState(
            round_number=6,
            player_hp=5,
            team_cap=4,
            board=dict(board_1v1),
            scouted_slots_this_round={1},
            opponent_pool_taken={"golden_knight": 7},
            bench=[
                OwnedUnit("golden_knight", 1),
                OwnedUnit("bandit", 1),
                OwnedUnit("boss_bandit", 1),
                OwnedUnit("magic_archer", 1),
                OwnedUnit("stab_goblin", 1),
            ],
        )
        obs_1v1_with_trash = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=6,
            time_left=12,
            elixir=12,
            team_deployed=4,
            team_cap=4,
            opponents=opps_1v1,
            bench_full_banner=True,
            bench_slots=tuple(SlotReading(True, 1, u.troop_id) for u in state_1v1_with_trash.bench),
            shop=(ShopOffer(0, "bomber", cost=2, affordable=True), ShopOffer(1), ShopOffer(2)),
        )
        keep_1v1 = {
            idx: kv
            for idx, _, kv, _ in brain_1v1._rank_sellable_bench_units(
                state_1v1_with_trash, set(), effective_round=6, effective_hp=5, obs=obs_1v1_with_trash
            )
        }
        self.assertGreater(keep_1v1[0], 25.0)
        act_sell_trash = brain_1v1.choose_action(obs_1v1_with_trash, state_1v1_with_trash)
        self.assertEqual(act_sell_trash.kind, ActionKind.SELL_BENCH)
        self.assertEqual(act_sell_trash.bench_slot, 4)  # Sells stab_goblin, NEVER Golden Knight!

        # (b) If bench ever hits 5/5 with 0 other cyclable trash slots (slots 1..4 are all real board pairs),
        # Rule C releases the denial card so 1 cycling slot ALWAYS stays operational!
        state_1v1_no_trash = MatchShadowState(
            round_number=6,
            player_hp=5,
            team_cap=4,
            board=dict(board_1v1),
            scouted_slots_this_round={1},
            opponent_pool_taken={"archer_queen": 2},
            bench=[
                OwnedUnit("archer_queen", 1),
                OwnedUnit("bandit", 1),
                OwnedUnit("boss_bandit", 1),
                OwnedUnit("firecracker", 1),
                OwnedUnit("magic_archer", 1),
            ],
        )
        obs_1v1_no_trash = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=6,
            time_left=12,
            elixir=10,
            team_deployed=4,
            team_cap=4,
            opponents=opps_1v1,
            bench_full_banner=True,
            bench_slots=tuple(SlotReading(True, 1, u.troop_id) for u in state_1v1_no_trash.bench),
        )
        act_release = brain_1v1.choose_action(obs_1v1_no_trash, state_1v1_no_trash)
        self.assertEqual(act_release.kind, ActionKind.SELL_BENCH)
        self.assertEqual(act_release.bench_slot, 0)

    def test_spirit_empress_hyper_cycling_mode_no_sandbag_merge_bonus_and_2star_fodder_sell(self) -> None:
        brain_se = RoyaleKingBrain()
        board_se = {
            HexCoord(0, 1): OwnedUnit("giant", 2),
            HexCoord(0, 2): OwnedUnit("knight", 2),
            HexCoord(0, 3): OwnedUnit("mega_knight", 2),
            HexCoord(3, 2): OwnedUnit("archer_queen", 2),
        }

        # 1. Merge valuation boost under spirit_empress vs royale_king on cheap 2-cost pair
        state_rk_merge = MatchShadowState(
            ruler="royale_king",
            round_number=3,
            player_hp=8,
            team_cap=4,
            board=dict(board_se),
            bench=[OwnedUnit("stab_goblin", 1), None, None, None, None],
        )
        state_se_merge = MatchShadowState(
            ruler="spirit_empress",
            round_number=3,
            player_hp=8,
            team_cap=4,
            board=dict(board_se),
            bench=[OwnedUnit("stab_goblin", 1), None, None, None, None],
        )
        _, cur_se = brain_se._find_best_subset(state_se_merge, 4)
        gob_offer = ShopOffer(0, "stab_goblin", cost=2, affordable=True, has_upgrade_arrow=True)
        val_rk, _ = brain_se._simulate_buy_value(
            gob_offer, state_rk_merge, effective_cap=4, current_best_score=cur_se
        )
        val_se, _ = brain_se._simulate_buy_value(
            gob_offer, state_se_merge, effective_cap=4, current_best_score=cur_se
        )
        self.assertGreaterEqual(val_se - val_rk, 12.0)

        # 2. Spirit Empress sells off-meta unfielded 2* bench fodder (2* stab_goblin -> +3 elixir burst)
        # to keep bench open for continuous cycling, while NEVER selling >= 3* units or meta cores!
        state_se_fodder = MatchShadowState(
            ruler="spirit_empress",
            round_number=4,
            player_hp=8,
            team_cap=4,
            board={
                HexCoord(0, 1): OwnedUnit("giant", 3),
                HexCoord(0, 2): OwnedUnit("knight", 3),
                HexCoord(0, 3): OwnedUnit("mega_knight", 3),
                HexCoord(3, 2): OwnedUnit("archer_queen", 3),
            },
            bench=[
                OwnedUnit("boss_bandit", 2),   # S+ meta core -> MUST KEEP!
                OwnedUnit("bomber", 3),        # 3* high-star -> HARD SELL BAN!
                OwnedUnit("stab_goblin", 2),   # off-meta unfielded 2* fodder -> SELL for +3 elixir!
                OwnedUnit("giant", 1),         # active board pair -> MUST KEEP!
                None,
            ],
        )
        obs_se_fodder = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=12,
            elixir=3,
            player_hp=8,
            team_deployed=4,
            team_cap=4,
            bench_slots=(
                SlotReading(True, 2, "boss_bandit"),
                SlotReading(True, 3, "bomber"),
                SlotReading(True, 2, "stab_goblin"),
                SlotReading(True, 1, "giant"),
                SlotReading(),
            ),
            shop=(
                ShopOffer(0, "spear_goblin", cost=2, affordable=True),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        act_fodder = brain_se.choose_action(obs_se_fodder, state_se_fodder)
        assert_valid_action(self, act_fodder)
        self.assertEqual(act_fodder.kind, ActionKind.SELL_BENCH)
        self.assertEqual(act_fodder.bench_slot, 2)  # Sells 2* stab_goblin, NEVER 3* dark_prince or 2* boss_bandit!

        # 3. Aggressive Arbaz shop cycling in Step 2D down to elixir == 2 while time_left >= 4!
        state_se_cycle = MatchShadowState(
            ruler="spirit_empress",
            round_number=3,
            player_hp=8,
            team_cap=4,
            board=dict(board_se),
            bench=[OwnedUnit("giant", 1), None, None, None, None],
        )
        obs_se_elx2 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=10,
            elixir=2,
            player_hp=8,
            team_deployed=4,
            team_cap=4,
            shop=(
                ShopOffer(0, "spear_goblin", cost=2, affordable=True),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        act_se_cycle = brain_se.choose_action(obs_se_elx2, state_se_cycle)
        self.assertEqual(act_se_cycle.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_se_cycle.shop_slot, 0)
        self.assertIn("Cycling shop", act_se_cycle.reason)

        # 4. abaz.mp4 raw_f3000 & raw_f3650: Spirit Empress snaps Merge More over Random Recruit 2*,
        # and liquidates off-meta unfielded 4-cost 2* bench fodder (+7 elixir refund)!
        obs_se_quest = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=3,
            time_left=14,
            quest_options=(
                QuestOption(index=0, reward_id="random_recruit", raw_label="Random 2-Star Troop", confidence=0.95),
                QuestOption(index=1, reward_id="merge_more", raw_label="Merge More", confidence=0.95),
            ),
        )
        q_se = brain_se.choose_action(obs_se_quest, state_se_cycle)
        self.assertEqual(q_se.kind, ActionKind.CHOOSE_QUEST)
        self.assertEqual(q_se.quest_index, 1)

        state_se_4cost_fodder = MatchShadowState(
            ruler="spirit_empress",
            round_number=4,
            player_hp=8,
            team_cap=4,
            board={
                HexCoord(0, 1): OwnedUnit("giant", 3),
                HexCoord(0, 2): OwnedUnit("knight", 3),
                HexCoord(0, 3): OwnedUnit("mega_knight", 3),
                HexCoord(3, 2): OwnedUnit("archer_queen", 3),
            },
            bench=[
                OwnedUnit("boss_bandit", 2),   # S+ meta core -> keep!
                OwnedUnit("bandit", 2),        # off-meta 4-cost 2* fodder -> sell for +7 elixir!
                OwnedUnit("giant", 1),         # active board pair -> keep!
                None,
                None,
            ],
        )
        obs_se_4cost = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=12,
            elixir=4,
            player_hp=8,
            team_deployed=4,
            team_cap=4,
            bench_slots=(
                SlotReading(True, 2, "boss_bandit"),
                SlotReading(True, 2, "bandit"),
                SlotReading(True, 1, "giant"),
                SlotReading(),
                SlotReading(),
            ),
            shop=(ShopOffer(0, "spear_goblin", cost=2, affordable=True), ShopOffer(1), ShopOffer(2)),
        )
        act_4c_sell = brain_se.choose_action(obs_se_4cost, state_se_4cost_fodder)
        self.assertEqual(act_4c_sell.kind, ActionKind.SELL_BENCH)
        self.assertEqual(act_4c_sell.bench_slot, 1)

    def test_mergetactics_gg_s12_tier_list_and_empress_4tank_noble_musketeer_comp(
        self,
    ) -> None:
        # Exact 29-troop coverage matching official mergetactics.gg/troops Season 12 Tier List
        self.assertEqual(set(MTGG_S12_TROOP_TIERS.keys()), set(TROOPS.keys()))
        by_tier: dict[str, set[str]] = {"S": set(), "A": set(), "B": set(), "C": set(), "D": set()}
        for tid, tier in MTGG_S12_TROOP_TIERS.items():
            by_tier[tier].add(tid)
        self.assertEqual(by_tier["S"], {"mega_knight", "musketeer"})
        self.assertEqual(
            by_tier["A"],
            {
                "executioner",
                "giant_skeleton",
                "dark_prince",
                "princess",
                "pekka",
                "bandit",
                "valkyrie",
                "magic_archer",
                "skeleton_king",
                "boss_bandit",
                "golden_knight",
            },
        )
        self.assertEqual(
            by_tier["C"],
            {"goblin_machine", "archer", "stab_goblin", "barbarian"},
        )
        self.assertEqual(by_tier["D"], {"royal_ghost"})
        self.assertEqual(len(by_tier["B"]), 11)

        # Spirit Empress Double-S (mega_knight + musketeer) 4-Tank Noble Clan Superstar comp
        arch_map = {a.archetype_id: a for a in META_ARCHETYPES}
        self.assertIn("empress_4tank_noble_musketeer", arch_map)
        emp_arch = arch_map["empress_4tank_noble_musketeer"]
        self.assertEqual(emp_arch.tier, "S+")
        self.assertEqual(
            emp_arch.core_troops,
            ("mega_knight", "musketeer", "boss_bandit", "giant", "knight", "archer_queen"),
        )
        self.assertEqual(
            emp_arch.primary_traits,
            (("tank", 4), ("noble", 2), ("clan", 2), ("superstar", 2)),
        )

        brain_se = RoyaleKingBrain()
        st_double_s = MatchShadowState(
            ruler="spirit_empress",
            round_number=3,
            player_hp=8,
            team_cap=3,
            board={
                HexCoord(0, 2): OwnedUnit("mega_knight", 2),
                HexCoord(0, 1): OwnedUnit("knight", 2),
                HexCoord(3, 2): OwnedUnit("musketeer", 2),
            },
        )
        ranked = brain_se.score_meta_archetypes(st_double_s)
        self.assertEqual(ranked[0][0].archetype_id, "empress_4tank_noble_musketeer")

        # Fodder liquidation strictly sells D-tier (royal_ghost) before C-tier (stab_goblin) before A-tier (executioner)
        st_tier_sell = MatchShadowState(
            ruler="spirit_empress",
            round_number=4,
            player_hp=8,
            team_cap=4,
            board={
                HexCoord(0, 1): OwnedUnit("giant", 2),
                HexCoord(0, 2): OwnedUnit("knight", 2),
                HexCoord(0, 3): OwnedUnit("mega_knight", 2),
                HexCoord(3, 2): OwnedUnit("musketeer", 2),
            },
            bench=[
                OwnedUnit("executioner", 1),   # A-tier
                OwnedUnit("stab_goblin", 1),   # C-tier
                OwnedUnit("royal_ghost", 1),   # D-tier -> must be sold FIRST!
                OwnedUnit("dart_goblin", 1),   # B-tier
                None,
            ],
        )
        obs_tier_sell = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=10,
            elixir=4,
            player_hp=8,
            team_deployed=4,
            team_cap=4,
            bench_slots=(
                SlotReading(True, 1, "executioner"),
                SlotReading(True, 1, "stab_goblin"),
                SlotReading(True, 1, "royal_ghost"),
                SlotReading(True, 1, "dart_goblin"),
                SlotReading(),
            ),
            shop=(ShopOffer(0, "spear_goblin", cost=2, affordable=True), ShopOffer(1), ShopOffer(2)),
        )
        act_sell_d = brain_se.choose_action(obs_tier_sell, st_tier_sell)
        self.assertEqual(act_sell_d.kind, ActionKind.SELL_BENCH)
        self.assertEqual(act_sell_d.bench_slot, 2)  # royal_ghost (D-tier) first!

    def test_mergetactics_gg_s12_equipment_carrier_tier_priority(self) -> None:
        brain = RoyaleKingBrain()

        def pick_equip(item_id: str, board: dict[HexCoord, OwnedUnit]) -> HexCoord:
            st = MatchShadowState(
                round_number=5,
                team_cap=len(board),
                board=dict(board),
                inventory_item_id=item_id,
            )
            ob = ScreenObservation(
                mode=ScreenMode.DEPLOY,
                team_cap=len(board),
                time_left=10,
                inventory_item_id=item_id,
                has_inventory_item=True,
            )
            act = brain.choose_action(ob, st)
            self.assertEqual(act.kind, ActionKind.EQUIP_ITEM)
            assert_valid_action(self, act)
            assert act.target_hex is not None
            return act.target_hex

        # 1. Ranged carry gear: Musketeer [S] > Archer Queen [B] > Archer [C] at equal 2*
        ranged_board_2s = {
            HexCoord(0, 2): OwnedUnit("mega_knight", 2),
            HexCoord(3, 0): OwnedUnit("archer", 2),
            HexCoord(3, 2): OwnedUnit("archer_queen", 2),
            HexCoord(3, 4): OwnedUnit("musketeer", 2),
        }
        for r_item in ("archer_queens_cape", "mage_wand", "controllers_enchantment"):
            self.assertEqual(pick_equip(r_item, ranged_board_2s), HexCoord(3, 4))

        # Higher-star dominance preserved: 3* Archer Queen still beats 2* Musketeer
        ranged_board_3s_aq = dict(ranged_board_2s)
        ranged_board_3s_aq[HexCoord(3, 2)] = OwnedUnit("archer_queen", 3)
        self.assertEqual(
            pick_equip("archer_queens_cape", ranged_board_3s_aq), HexCoord(3, 2)
        )

        # 2. Melee carry gear: Golden Knight / Dark Prince [A] > Stab Goblin [C] / Royal Ghost [D]
        melee_board = {
            HexCoord(0, 0): OwnedUnit("royal_ghost", 2),
            HexCoord(0, 1): OwnedUnit("stab_goblin", 2),
            HexCoord(0, 2): OwnedUnit("dark_prince", 2),
            HexCoord(3, 2): OwnedUnit("musketeer", 2),
        }
        for m_item in ("pekkas_sword", "valkyries_axe", "dagger"):
            self.assertEqual(pick_equip(m_item, melee_board), HexCoord(0, 2))

        # Boss Bandit [A] beats C/D-tier melee fodder (stab_goblin / royal_ghost) when no A-tier bruiser exists
        bb_board = {
            HexCoord(0, 0): OwnedUnit("royal_ghost", 2),
            HexCoord(0, 1): OwnedUnit("stab_goblin", 2),
            HexCoord(0, 2): OwnedUnit("boss_bandit", 2),
        }
        self.assertEqual(pick_equip("pekkas_sword", bb_board), HexCoord(0, 2))

        # 3. Tank gear: Mega Knight [S] > Giant [B] > Goblin Machine [C] at equal 2*
        tank_board = {
            HexCoord(0, 1): OwnedUnit("goblin_machine", 2),
            HexCoord(0, 2): OwnedUnit("giant", 2),
            HexCoord(0, 3): OwnedUnit("mega_knight", 2),
        }
        for t_item in ("maidens_shield", "dragon_scale", "lumberjacks_jar"):
            self.assertEqual(pick_equip(t_item, tank_board), HexCoord(0, 3))

    def test_spirit_empress_continuous_nonstop_cycling_4_4_5_shop_r1_and_midbench_refuel(
        self,
    ) -> None:
        brain_se = RoyaleKingBrain()

        # 1. Round 1 (min_cycle_round=1) & time_left=2 cycling under Spirit Empress
        st_r1 = MatchShadowState(
            ruler="spirit_empress",
            round_number=1,
            player_hp=10,
            team_cap=2,
            board={
                HexCoord(0, 2): OwnedUnit("knight", 1),
                HexCoord(3, 2): OwnedUnit("musketeer", 1),
            },
            bench=[None, None, None, None, None],
        )
        obs_r1_t2 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            time_left=2,
            elixir=3,
            player_hp=10,
            team_deployed=2,
            team_cap=2,
            shop=(
                ShopOffer(0, "stab_goblin", cost=2, affordable=True),
                ShopOffer(1, "royal_ghost", cost=3, affordable=True),
                ShopOffer(2, "witch", cost=4, affordable=False),
            ),
        )
        act_r1 = brain_se.choose_action(obs_r1_t2, st_r1)
        self.assertEqual(act_r1.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_r1.shop_slot, 0)
        self.assertIn("Cycling shop", act_r1.reason)

        # At time_left=1, stops starting new cycle buys so board isn't mid-animation
        obs_r1_t1 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            time_left=1,
            elixir=3,
            player_hp=10,
            team_deployed=2,
            team_cap=2,
            shop=obs_r1_t2.shop,
        )
        self.assertNotEqual(brain_se.choose_action(obs_r1_t1, st_r1).kind, ActionKind.BUY_SHOP)

        # 2. Expensive [4, 4, 5] and [5, 5, 5] shops NEVER deadlock Spirit Empress cycling!
        board_4 = {
            HexCoord(0, 1): OwnedUnit("giant", 2),
            HexCoord(0, 2): OwnedUnit("boss_bandit", 2),
            HexCoord(0, 3): OwnedUnit("mega_knight", 2),
            HexCoord(3, 2): OwnedUnit("musketeer", 2),
        }
        st_445 = MatchShadowState(
            ruler="spirit_empress",
            round_number=3,
            player_hp=8,
            team_cap=4,
            board=dict(board_4),
            bench=[OwnedUnit("knight", 1), None, None, None, None],
        )
        obs_445 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=8,
            elixir=4,
            player_hp=8,
            team_deployed=4,
            team_cap=4,
            shop=(
                ShopOffer(0, "valkyrie", cost=4, affordable=True),
                ShopOffer(1, "bandit", cost=4, affordable=True),
                ShopOffer(2, "skeleton_king", cost=5, affordable=False),
            ),
        )
        act_445 = brain_se.choose_action(obs_445, st_445)
        self.assertEqual(act_445.kind, ActionKind.BUY_SHOP)
        self.assertIn(act_445.shop_slot, (0, 1))
        self.assertIn("Cycling shop", act_445.reason)

        obs_555 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=8,
            elixir=6,
            player_hp=8,
            team_deployed=4,
            team_cap=4,
            shop=(
                ShopOffer(0, "skeleton_king", cost=5, affordable=True),
                ShopOffer(1, "golden_knight", cost=5, affordable=True),
                ShopOffer(2, "skeleton_king", cost=5, affordable=True),
            ),
        )
        act_555 = brain_se.choose_action(obs_555, st_445)
        self.assertEqual(act_555.kind, ActionKind.BUY_SHOP)
        self.assertIn("Cycling shop", act_555.reason)

        # 3. Continuous Mid-Bench (3/5 bench < 5/5) Fodder Liquidation at low elixir=1 -> immediate BUY_SHOP!
        st_mid_refuel = MatchShadowState(
            ruler="spirit_empress",
            round_number=4,
            player_hp=8,
            team_cap=4,
            board=dict(board_4),
            bench=[
                OwnedUnit("knight", 1),        # S+ meta core -> PROTECTED!
                OwnedUnit("valkyrie", 1),      # A-tier off-meta 4-cost fodder (refund +3)
                OwnedUnit("royal_ghost", 1),   # D-tier off-meta 3-cost fodder (refund +2) -> SELL FIRST!
                None,
                None,
            ],
        )
        obs_mid_elx1 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=6,
            elixir=1,
            player_hp=8,
            team_deployed=4,
            team_cap=4,
            bench_slots=(
                SlotReading(True, 1, "knight"),
                SlotReading(True, 1, "valkyrie"),
                SlotReading(True, 1, "royal_ghost"),
                SlotReading(),
                SlotReading(),
            ),
            shop=(
                ShopOffer(0, "dart_goblin", cost=3, affordable=False),
                ShopOffer(1, "witch", cost=4, affordable=False),
                ShopOffer(2, "pekka", cost=4, affordable=False),
            ),
        )
        # Tick 1 (elixir=1 < min_shop_cost=3, 3/5 bench): sells D-tier royal_ghost (+2 -> elixir=3)
        act_refuel_1 = brain_se.choose_action(obs_mid_elx1, st_mid_refuel)
        assert_valid_action(self, act_refuel_1)
        self.assertEqual(act_refuel_1.kind, ActionKind.SELL_BENCH)
        self.assertEqual(act_refuel_1.bench_slot, 2)

        # Tick 2 (elixir=3, bench now 2/5): immediately buys dart_goblin (cost=3) to keep rolling!
        st_after_sell = MatchShadowState(
            ruler="spirit_empress",
            round_number=4,
            player_hp=8,
            team_cap=4,
            board=dict(board_4),
            bench=[
                OwnedUnit("knight", 1),
                OwnedUnit("valkyrie", 1),
                None,
                None,
                None,
            ],
        )
        obs_mid_elx3 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=5,
            elixir=3,
            player_hp=8,
            team_deployed=4,
            team_cap=4,
            bench_slots=(
                SlotReading(True, 1, "knight"),
                SlotReading(True, 1, "valkyrie"),
                SlotReading(),
                SlotReading(),
                SlotReading(),
            ),
            shop=(
                ShopOffer(0, "dart_goblin", cost=3, affordable=True),
                ShopOffer(1, "witch", cost=4, affordable=False),
                ShopOffer(2, "pekka", cost=4, affordable=False),
            ),
        )
        act_continue_buy = brain_se.choose_action(obs_mid_elx3, st_after_sell)
        self.assertEqual(act_continue_buy.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_continue_buy.shop_slot, 0)
        self.assertIn("Cycling shop", act_continue_buy.reason)

        # Tick 3 (elixir=0, bench=[knight 1*, valkyrie 1*, dart_goblin 1*, bomber 3*], new shop has 2-cost spear_goblin):
        # sells B-tier dart_goblin (+2) BEFORE A-tier valkyrie, and NEVER sells meta-core knight or >=3* bomber!
        st_after_buy = MatchShadowState(
            ruler="spirit_empress",
            round_number=4,
            player_hp=8,
            team_cap=4,
            board={k: OwnedUnit(u.troop_id, 3) for k, u in board_4.items()},
            bench=[
                OwnedUnit("knight", 1),
                OwnedUnit("valkyrie", 1),
                OwnedUnit("dart_goblin", 1),
                OwnedUnit("bomber", 3),  # 3* HARD SELL BAN
                None,
            ],
        )
        obs_mid_elx0 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=4,
            elixir=0,
            player_hp=8,
            team_deployed=4,
            team_cap=4,
            bench_slots=(
                SlotReading(True, 1, "knight"),
                SlotReading(True, 1, "valkyrie"),
                SlotReading(True, 1, "dart_goblin"),
                SlotReading(True, 3, "bomber"),
                SlotReading(),
            ),
            shop=(
                ShopOffer(0, "spear_goblin", cost=2, affordable=False),
                ShopOffer(1, "witch", cost=4, affordable=False),
                ShopOffer(2, "pekka", cost=4, affordable=False),
            ),
        )
        act_refuel_2 = brain_se.choose_action(obs_mid_elx0, st_after_buy)
        self.assertEqual(act_refuel_2.kind, ActionKind.SELL_BENCH)
        self.assertEqual(act_refuel_2.bench_slot, 2)  # dart_goblin [B] sold before valkyrie [A]!

    def test_live_pandoras_bench_match_fixes_early_cost_dup_archer_board_swap_liq_and_0elx_unfreeze(
        self,
    ) -> None:
        b = RoyaleKingBrain()

        # 1. Round 1 early cost discipline: skip non-merging 5-cost Skeleton King / 4-cost Giant for 2-cost merge fuel!
        st_r1 = MatchShadowState(
            ruler="spirit_empress",
            round_number=1,
            team_cap=2,
            board={
                HexCoord(3, 0): OwnedUnit("musketeer", 1),
                HexCoord(3, 2): OwnedUnit("bomber", 2),
            },
            bench=[None] * 5,
        )
        obs_r1 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            time_left=18,
            elixir=5,
            team_cap=2,
            team_deployed=2,
            shop=(
                ShopOffer(0, "skeleton_king", 5, True, False),
                ShopOffer(1, "firecracker", 2, True, False),
                ShopOffer(2, "giant", 4, True, False),
            ),
        )
        act_r1 = b.choose_action(obs_r1, st_r1)
        self.assertEqual(act_r1.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_r1.shop_slot, 1)

        # 2. Duplicate 2* Archer + 3* Archer on board -> immediately swapped out for 1* Dark Prince!
        st_dup = MatchShadowState(
            ruler="spirit_empress",
            round_number=5,
            team_cap=6,
            board={
                HexCoord(0, 1): OwnedUnit("valkyrie", 2),
                HexCoord(0, 2): OwnedUnit("skeleton_king", 1),
                HexCoord(3, 0): OwnedUnit("musketeer", 2),
                HexCoord(3, 1): OwnedUnit("archer", 2),
                HexCoord(3, 2): OwnedUnit("bomber", 2),
                HexCoord(3, 4): OwnedUnit("archer", 3),
            },
            bench=[OwnedUnit("dark_prince", 1), OwnedUnit("stab_goblin", 1), None, None, None],
        )
        obs_dup = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=24,
            elixir=0,
            team_cap=6,
            team_deployed=6,
            shop=(
                ShopOffer(0, "archer_queen", 5, False, False),
                ShopOffer(1, "dart_goblin", 3, False, False),
                ShopOffer(2, "mini_pekka", 4, False, False),
            ),
        )
        act_dup = b.choose_action(obs_dup, st_dup)
        self.assertEqual(act_dup.kind, ActionKind.BENCH_TO_BOARD)
        self.assertEqual(act_dup.bench_slot, 0)
        self.assertEqual(act_dup.target_hex, HexCoord(3, 1))

        # 3. Screenshot 2 (Round 7, 0 elixir, Magic Archer green-arrow merge cost=3, B0=1* Magic Archer,
        # B1=1* Dark Prince (+2 < 3), Board (0,3)=1* Giant (+3)): 3-tick Board-Swap Liquidation -> Sell Giant -> Buy Merge!
        st_s2_t1 = MatchShadowState(
            ruler="spirit_empress",
            round_number=7,
            team_cap=6,
            arena_modifier="pandoras_bench",
            board={
                HexCoord(0, 1): OwnedUnit("valkyrie", 2),
                HexCoord(0, 2): OwnedUnit("skeleton_king", 2),
                HexCoord(0, 3): OwnedUnit("giant", 1),
                HexCoord(3, 0): OwnedUnit("musketeer", 2),
                HexCoord(3, 2): OwnedUnit("bomber", 2),
                HexCoord(3, 4): OwnedUnit("archer", 3),
            },
            bench=[OwnedUnit("magic_archer", 1), OwnedUnit("dark_prince", 1), None, None, None],
        )
        obs_s2 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=7,
            time_left=22,
            elixir=0,
            team_cap=6,
            team_deployed=6,
            arena_modifier="pandoras_bench",
            shop=(
                ShopOffer(0, "magic_archer", 3, False, True),
                ShopOffer(1, "musketeer", 3, False, False),
                ShopOffer(2, "bandit", 4, False, False),
            ),
        )
        act_t1 = b.choose_action(obs_s2, st_s2_t1)
        self.assertEqual(act_t1.kind, ActionKind.BENCH_TO_BOARD)
        self.assertEqual(act_t1.bench_slot, 1)
        self.assertEqual(act_t1.target_hex, HexCoord(0, 3))

        st_s2_t2 = MatchShadowState(
            ruler="spirit_empress",
            round_number=7,
            team_cap=6,
            arena_modifier="pandoras_bench",
            board={
                HexCoord(0, 1): OwnedUnit("valkyrie", 2),
                HexCoord(0, 2): OwnedUnit("skeleton_king", 2),
                HexCoord(0, 3): OwnedUnit("dark_prince", 1),
                HexCoord(3, 0): OwnedUnit("musketeer", 2),
                HexCoord(3, 2): OwnedUnit("bomber", 2),
                HexCoord(3, 4): OwnedUnit("archer", 3),
            },
            bench=[OwnedUnit("magic_archer", 1), OwnedUnit("giant", 1), None, None, None],
        )
        act_t2 = b.choose_action(obs_s2, st_s2_t2)
        self.assertEqual(act_t2.kind, ActionKind.SELL_BENCH)
        self.assertEqual(act_t2.bench_slot, 1)

        st_s2_t3 = MatchShadowState(
            ruler="spirit_empress",
            round_number=7,
            team_cap=6,
            arena_modifier="pandoras_bench",
            board=dict(st_s2_t2.board),
            bench=[OwnedUnit("magic_archer", 1), None, None, None, None],
        )
        obs_s2_t3 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=7,
            time_left=20,
            elixir=3,
            team_cap=6,
            team_deployed=6,
            arena_modifier="pandoras_bench",
            shop=(
                ShopOffer(0, "magic_archer", 3, True, True),
                ShopOffer(1, "musketeer", 3, True, False),
                ShopOffer(2, "bandit", 4, False, False),
            ),
        )
        act_t3 = b.choose_action(obs_s2_t3, st_s2_t3)
        self.assertEqual(act_t3.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_t3.shop_slot, 0)

        # 4. Round 8 0-elixir cash-stall unfreeze: sells off-board Dark Prince instead of sitting frozen 33s!
        st_r8 = MatchShadowState(
            ruler="spirit_empress",
            round_number=8,
            team_cap=6,
            board={
                HexCoord(0, 1): OwnedUnit("valkyrie", 2),
                HexCoord(0, 2): OwnedUnit("skeleton_king", 2),
                HexCoord(3, 0): OwnedUnit("musketeer", 2),
                HexCoord(3, 1): OwnedUnit("magic_archer", 2),
                HexCoord(3, 2): OwnedUnit("bomber", 2),
                HexCoord(3, 4): OwnedUnit("archer", 3),
            },
            bench=[
                OwnedUnit("bomber", 1),
                OwnedUnit("dark_prince", 2),
                OwnedUnit("dark_prince", 1),
                None,
                None,
            ],
        )
        obs_r8 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=8,
            time_left=30,
            elixir=0,
            team_cap=6,
            team_deployed=6,
            shop=(
                ShopOffer(0, "dart_goblin", 3, False, False),
                ShopOffer(1, "boss_bandit", 5, False, False),
                ShopOffer(2, "firecracker", 2, False, False),
            ),
        )
        act_r8 = b.choose_action(obs_r8, st_r8)
        self.assertEqual(act_r8.kind, ActionKind.SELL_BENCH)
        self.assertIn(act_r8.bench_slot, (1, 2))

    def test_session_quest_rush_zero_denial_board_liq_flicker_3star_cascade_and_hex_pingpong(
        self,
    ) -> None:
        from mt_brain import BrainTuningConfig

        b = RoyaleKingBrain(tuning=BrainTuningConfig(empress_denial_min_merges=45))

        # 1. Spirit Empress Quest-First (<45 merges): completely disables 1v1 off-plan card denial
        # so bench slots and elixir focus 100% on own merges & cheap pairs until Quest 3 is complete!
        opps_1v1 = (
            OpponentSlotReading(0, is_self=True, alive=True, hp=6),
            OpponentSlotReading(1, is_self=False, is_next_opponent=True, alive=True, hp=4),
            OpponentSlotReading(2, is_self=False, alive=False, hp=0),
            OpponentSlotReading(3, is_self=False, alive=False, hp=0),
        )
        st_empress_rush = MatchShadowState(
            ruler="spirit_empress",
            round_number=6,
            player_hp=6,
            team_cap=4,
            board={
                HexCoord(0, 1): OwnedUnit("giant", 2),
                HexCoord(0, 2): OwnedUnit("knight", 2),
                HexCoord(3, 1): OwnedUnit("musketeer", 2),
                HexCoord(3, 3): OwnedUnit("archer", 2),
            },
            bench=[OwnedUnit("stab_goblin", 1), None, None, None, None],
            scouted_slots_this_round={1},
            opponent_pool_taken={"golden_knight": 6},
        )
        st_empress_rush.total_merges_this_match = 14  # type: ignore[attr-defined]
        obs_1v1_rush = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=6,
            time_left=15,
            elixir=5,
            team_deployed=4,
            team_cap=4,
            opponents=opps_1v1,
            shop=(
                ShopOffer(0, "golden_knight", 5, True, False),  # 1v1 denial card, NOT our pair!
                ShopOffer(1, "stab_goblin", 2, True, True),     # Cheap 2-cost merge!
                ShopOffer(2, "witch", 4, True, False),
            ),
        )
        act_rush = b.choose_action(obs_1v1_rush, st_empress_rush)
        self.assertEqual(act_rush.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_rush.shop_slot, 1)  # Picks own cheap 2-cost merge over 1v1 Golden Knight denial!

        # 2. Board-Swap Liquidation:
        # (a) NEVER sacrifices 1* Mega Knight [S] on board just for an off-board 2* merge,
        # (b) DOES sacrifice 1* Princess [A] for a 3* Golden Knight merge AND completes SELL_BENCH
        #     even if obs.shop flickers to unknown/empty on the frame right after the swap drag!
        st_no_mk_sac = MatchShadowState(
            ruler="spirit_empress",
            round_number=5,
            team_cap=6,
            board={
                HexCoord(0, 0): OwnedUnit("bandit", 3),
                HexCoord(0, 1): OwnedUnit("pekka", 2),
                HexCoord(0, 2): OwnedUnit("mega_knight", 1),
                HexCoord(0, 4): OwnedUnit("royal_ghost", 2),
                HexCoord(3, 1): OwnedUnit("firecracker", 2),
                HexCoord(3, 2): OwnedUnit("bomber", 3),
            },
            bench=[OwnedUnit("spear_goblin", 1), OwnedUnit("magic_archer", 1), None, None, None],
        )
        obs_ma_2star = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=20,
            elixir=0,
            team_cap=6,
            team_deployed=6,
            shop=(ShopOffer(0, "magic_archer", 3, False, True), ShopOffer(1), ShopOffer(2)),
        )
        act_no_mk = b.choose_action(obs_ma_2star, st_no_mk_sac)
        self.assertNotEqual(
            (act_no_mk.kind, act_no_mk.target_hex),
            (ActionKind.BENCH_TO_BOARD, HexCoord(0, 2)),
        )

        b_3s = RoyaleKingBrain()
        st_3s_gk_t1 = MatchShadowState(
            ruler="spirit_empress",
            round_number=5,
            team_cap=6,
            board={
                HexCoord(0, 1): OwnedUnit("valkyrie", 3),
                HexCoord(0, 2): OwnedUnit("golden_knight", 2),
                HexCoord(3, 0): OwnedUnit("princess", 1),
                HexCoord(3, 1): OwnedUnit("magic_archer", 3),
                HexCoord(3, 2): OwnedUnit("archer", 3),
                HexCoord(3, 3): OwnedUnit("firecracker", 3),
            },
            bench=[OwnedUnit("spear_goblin", 1), OwnedUnit("golden_knight", 1), None, None, None],
        )
        obs_3s_gk = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=18,
            elixir=2,
            team_cap=6,
            team_deployed=6,
            shop=(ShopOffer(0, "archer_queen", 5, False, False), ShopOffer(1, "golden_knight", 5, False, True), ShopOffer(2)),
        )
        act_gk_1 = b_3s.choose_action(obs_3s_gk, st_3s_gk_t1)
        self.assertEqual((act_gk_1.kind, act_gk_1.bench_slot, act_gk_1.target_hex), (ActionKind.BENCH_TO_BOARD, 0, HexCoord(3, 0)))

        # Next tick: shop flickers to all-unknown mid-drag — MUST STILL sell benched 1* princess instead of swapping back!
        st_3s_gk_t2 = MatchShadowState(
            ruler="spirit_empress",
            round_number=5,
            team_cap=6,
            board={
                HexCoord(0, 1): OwnedUnit("valkyrie", 3),
                HexCoord(0, 2): OwnedUnit("golden_knight", 2),
                HexCoord(3, 0): OwnedUnit("spear_goblin", 1),
                HexCoord(3, 1): OwnedUnit("magic_archer", 3),
                HexCoord(3, 2): OwnedUnit("archer", 3),
                HexCoord(3, 3): OwnedUnit("firecracker", 3),
            },
            bench=[OwnedUnit("princess", 1), OwnedUnit("golden_knight", 1), None, None, None],
        )
        obs_3s_flicker = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=17,
            elixir=2,
            team_cap=6,
            team_deployed=6,
            shop=(ShopOffer(0, "unknown", None, False), ShopOffer(1, "unknown", None, False), ShopOffer(2)),
        )
        act_gk_2 = b_3s.choose_action(obs_3s_flicker, st_3s_gk_t2)
        self.assertEqual((act_gk_2.kind, act_gk_2.bench_slot), (ActionKind.SELL_BENCH, 0))

        # 3. Lone 1* bench copies of 2* board units liquidate cleanly in Step 2B to fund an immediate 3* Dart Goblin cascade!
        st_dg_3s = MatchShadowState(
            ruler="spirit_empress",
            round_number=5,
            team_cap=6,
            board={
                HexCoord(0, 1): OwnedUnit("stab_goblin", 2),
                HexCoord(0, 2): OwnedUnit("knight", 2),
                HexCoord(0, 4): OwnedUnit("royal_ghost", 2),
                HexCoord(3, 0): OwnedUnit("valkyrie", 2),
                HexCoord(3, 1): OwnedUnit("archer", 2),
                HexCoord(3, 2): OwnedUnit("dart_goblin", 2),
            },
            bench=[
                OwnedUnit("dart_goblin", 1),   # Partner for 3* Dart Goblin!
                OwnedUnit("knight", 1),        # Lone 1* (+1)
                OwnedUnit("royal_ghost", 1),   # Lone 1* (+2) -> +1 + +2 = 3 elixir!
                None,
                None,
            ],
        )
        obs_dg_3s = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=12,
            elixir=0,
            team_cap=6,
            team_deployed=6,
            shop=(
                ShopOffer(0, "archer_queen", 5, False, False),
                ShopOffer(1, "witch", 4, False, False),
                ShopOffer(2, "dart_goblin", 3, False, True),
            ),
        )
        act_dg = b_3s.choose_action(obs_dg_3s, st_dg_3s)
        self.assertEqual(act_dg.kind, ActionKind.SELL_BENCH)
        self.assertIn(act_dg.bench_slot, (1, 2))

        # 4. Brain-level idempotent reverse MOVE_ON_BOARD guard:
        # Repeating choose_action on unmoved board stays idempotent, while 3D-ID flip after move cannot reverse (1,0)->(0,1)!
        b_mv = RoyaleKingBrain()
        st_mv1 = MatchShadowState(
            ruler="spirit_empress",
            round_number=5,
            team_cap=2,
            board={
                HexCoord(1, 0): OwnedUnit("pekka", 2),
                HexCoord(3, 2): OwnedUnit("archer", 2),
            },
        )
        obs_mv = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=5, time_left=15, elixir=0, team_cap=2, team_deployed=2)
        mv1_a = b_mv.choose_action(obs_mv, st_mv1)
        mv1_b = b_mv.choose_action(obs_mv, st_mv1)  # Idempotent when not yet executed!
        self.assertEqual(mv1_a.kind, ActionKind.MOVE_ON_BOARD)
        self.assertEqual((mv1_a.source_hex, mv1_a.target_hex), (mv1_b.source_hex, mv1_b.target_hex))
        dst_hex = mv1_a.target_hex
        assert dst_hex is not None
        # Even if 3D angle misclassified unit at dst_hex such that reverse dst_hex -> (1,0) would score >0, reverse is blocked:
        self.assertIn((HexCoord(1, 0), dst_hex), b_mv._issued_board_moves)


if __name__ == "__main__":
    unittest.main()
