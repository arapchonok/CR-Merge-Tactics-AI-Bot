"""Targeted unit & E2E tactical tests for V7-V11 Stockfish Brain & Macro Upgrades."""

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
    ScreenMode,
    ScreenObservation,
    ShopOffer,
    SlotReading,
)
from mt_brain import RoyaleKingBrain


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


class TestV7V11Upgrade1DeployAndSwap(unittest.TestCase):
    def setUp(self) -> None:
        self.brain = RoyaleKingBrain()

    def test_under_cap_guard_blocks_phantom_deploy_when_obs_team_deployed_at_cap(self) -> None:
        # HUD badge reads "5/5" (obs.team_deployed == 5 == effective_cap), while shadow board
        # temporarily missed 1 unit (board_count == 4). Must NOT drag bench unit onto empty hex!
        board_4 = {
            HexCoord(0, 1): OwnedUnit("knight", 2),
            HexCoord(0, 2): OwnedUnit("giant", 2),
            HexCoord(3, 1): OwnedUnit("archer", 2),
            HexCoord(3, 3): OwnedUnit("princess", 2),
        }
        state = MatchShadowState(
            round_number=4,
            player_hp=8,
            team_cap=5,
            board=dict(board_4),
            bench=[OwnedUnit("musketeer", 1), None, None, None, None],
        )
        obs_hud_at_cap = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=14,
            elixir=0,
            team_deployed=5,
            team_cap=5,
        )
        act_blocked = self.brain.choose_action(obs_hud_at_cap, state)
        assert_valid_action(self, act_blocked)
        self.assertNotEqual(act_blocked.kind, ActionKind.BENCH_TO_BOARD)

        # When HUD confirms genuinely under-cap ("4/5"), Case 2 deploys normally.
        obs_genuinely_under = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=14,
            elixir=0,
            team_deployed=4,
            team_cap=5,
        )
        act_deploy = self.brain.choose_action(obs_genuinely_under, state)
        assert_valid_action(self, act_deploy)
        self.assertEqual(act_deploy.kind, ActionKind.BENCH_TO_BOARD)
        self.assertEqual(act_deploy.bench_slot, 0)
        self.assertGreaterEqual(act_deploy.target_hex.row, 2)

    def test_case3_scoring_symmetry_with_live_obs_stars_and_special_tiles_stops_ping_pong(self) -> None:
        # Shadow state has stale 1* stars on knight & musketeer, while obs.board_slots sees 2*.
        # Previously _prepare_subset_ctx used 2* while Case 3 current_opt_score used 1*,
        # creating +50..100 phantom score delta and infinite swap ping-pong.
        board = {
            HexCoord(0, 1): OwnedUnit("knight", 1),
            HexCoord(0, 2): OwnedUnit("giant", 2),
            HexCoord(0, 3): OwnedUnit("valkyrie", 2),
            HexCoord(3, 1): OwnedUnit("archer", 2),
            HexCoord(3, 2): OwnedUnit("musketeer", 1),
        }
        live_slots = {
            HexCoord(0, 1): SlotReading(True, 2, "knight"),
            HexCoord(0, 2): SlotReading(True, 2, "giant"),
            HexCoord(0, 3): SlotReading(True, 2, "valkyrie"),
            HexCoord(3, 1): SlotReading(True, 2, "archer"),
            HexCoord(3, 2): SlotReading(True, 2, "musketeer"),
        }
        state = MatchShadowState(
            round_number=4,
            player_hp=7,
            team_cap=5,
            board=board,
            bench=[OwnedUnit("firecracker", 1), OwnedUnit("royal_ghost", 1), None, None, None],
            special_tiles={HexCoord(3, 2): "invisibility"},
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=15,
            elixir=0,
            team_deployed=5,
            team_cap=5,
            board_slots=live_slots,
            special_tiles={HexCoord(3, 2): "invisibility"},
        )
        act = self.brain.choose_action(obs, state)
        assert_valid_action(self, act)
        self.assertNotEqual(act.kind, ActionKind.BENCH_TO_BOARD)

    def test_no_2star_to_1star_downgrade_swap_video8_bomber_vs_spear_goblin(self) -> None:
        # Video 8 regression: 2* bomber on board must NEVER be swapped out for 1* spear_goblin
        # even if 1* spear_goblin activates 2-Goblin + 2-Blaster.
        board = {
            HexCoord(0, 2): OwnedUnit("goblin_machine", 2),
            HexCoord(0, 1): OwnedUnit("knight", 2),
            HexCoord(3, 2): OwnedUnit("bomber", 2),
        }
        state = MatchShadowState(
            round_number=4,
            player_hp=8,
            team_cap=3,
            board=board,
            bench=[OwnedUnit("spear_goblin", 1), None, None, None, None],
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=12,
            elixir=0,
            player_hp=8,
            team_deployed=3,
            team_cap=3,
        )
        act = self.brain.choose_action(obs, state)
        assert_valid_action(self, act)
        self.assertNotEqual(act.kind, ActionKind.BENCH_TO_BOARD)

        # Even at critical HP <= 3, minor < +16.0 swap gain must NOT downgrade 2* -> 1*.
        obs_low_hp = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=12,
            elixir=0,
            player_hp=2,
            team_deployed=3,
            team_cap=3,
        )
        state.player_hp = 2
        act_low = self.brain.choose_action(obs_low_hp, state)
        assert_valid_action(self, act_low)
        self.assertNotEqual(act_low.kind, ActionKind.BENCH_TO_BOARD)

    def test_anti_oscillation_reversal_memory_blocks_immediate_b_to_a_swap(self) -> None:
        # Step 1: Valid Case 3 swap knight -> valkyrie (completes 2-Clan with archer_queen).
        state = MatchShadowState(
            round_number=4,
            player_hp=7,
            team_cap=2,
            board={
                HexCoord(0, 2): OwnedUnit("knight", 1),
                HexCoord(3, 2): OwnedUnit("archer_queen", 1),
            },
            bench=[OwnedUnit("valkyrie", 1), None, None, None, None],
        )
        obs1 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=14,
            elixir=0,
            team_deployed=2,
            team_cap=2,
        )
        act1 = self.brain.choose_action(obs1, state)
        self.assertEqual(act1.kind, ActionKind.BENCH_TO_BOARD)
        self.assertEqual(act1.bench_slot, 0)
        self.assertEqual(act1.target_hex, HexCoord(0, 2))

        # Step 2: Suppose immediately on next frame (same round=4, same owned star sum),
        # board has valkyrie + princess (Noble, making knight artificially +Noble/+Blaster appealing)
        # while total_owned_star_sum & round are unchanged: reversing valkyrie -> knight is blocked!
        state_reversed = MatchShadowState(
            round_number=4,
            player_hp=7,
            team_cap=2,
            board={
                HexCoord(0, 2): OwnedUnit("valkyrie", 1),
                HexCoord(3, 2): OwnedUnit("princess", 1),
            },
            bench=[OwnedUnit("knight", 1), None, None, None, None],
        )
        act2 = self.brain.choose_action(obs1, state_reversed)
        self.assertNotEqual(act2.kind, ActionKind.BENCH_TO_BOARD)

        # Step 3: Advancing to round 5 (or upgrading knight to 2* so star sum changes) unlocks swap!
        obs_next_round = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=14,
            elixir=0,
            team_deployed=2,
            team_cap=2,
        )
        state_reversed.round_number = 5
        act3 = self.brain.choose_action(obs_next_round, state_reversed)
        self.assertEqual(act3.kind, ActionKind.BENCH_TO_BOARD)


class TestV7V11Upgrade2FrontlineCarryRescue(unittest.TestCase):
    def setUp(self) -> None:
        self.brain = RoyaleKingBrain()

    def test_emergency_rescue_video9_unknown_state_board_fallback_to_obs_board_slots(self) -> None:
        # Video 9 reproduction: state.board[(0, 2)] is "unknown", while obs.board_slots[(0, 2)]
        # identifies "magic_archer". Meanwhile mega_knight sits on (3, 2) and knight sits on (3, 0)
        # as corner-bait bodyguard under assassin_threat.
        # Must rescue BEFORE scouting (time_left=18) and BEFORE non-merge shop buys!
        state = MatchShadowState(
            round_number=4,
            player_hp=7,
            team_cap=3,
            next_opponent_has_assassins=True,
            board={
                HexCoord(0, 2): OwnedUnit("unknown", 1),
                HexCoord(3, 2): OwnedUnit("mega_knight", 2),
                HexCoord(3, 0): OwnedUnit("knight", 2),
            },
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=18,
            elixir=5,
            team_deployed=3,
            team_cap=3,
            board_slots={
                HexCoord(0, 2): SlotReading(True, 1, "magic_archer"),
                HexCoord(3, 2): SlotReading(True, 2, "mega_knight"),
                HexCoord(3, 0): SlotReading(True, 2, "knight"),
            },
            opponents=(
                OpponentSlotReading(0, is_self=True, alive=True, hp=7),
                OpponentSlotReading(1, is_self=False, is_next_opponent=True, alive=True, hp=8),
            ),
            shop=(
                ShopOffer(0, "dark_prince", cost=3, affordable=True, has_upgrade_arrow=False),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        act = self.brain.choose_action(obs, state)
        assert_valid_action(self, act)
        self.assertEqual(act.kind, ActionKind.MOVE_ON_BOARD)
        self.assertEqual(act.source_hex, HexCoord(0, 2))
        self.assertEqual(act.target_hex, HexCoord(3, 2))

    def test_emergency_rescue_preserves_sole_corner_bait_and_avoids_jump_cursed_back_hexes(self) -> None:
        state = MatchShadowState(
            round_number=4,
            player_hp=8,
            team_cap=3,
            next_opponent_has_assassins=True,
            board={
                HexCoord(0, 2): OwnedUnit("giant", 2),
                HexCoord(3, 0): OwnedUnit("valkyrie", 2),  # sole intentional corner-bait bodyguard
                HexCoord(1, 2): OwnedUnit("musketeer", 2),  # frontline carry needing rescue
            },
            special_tiles={
                HexCoord(3, 2): "jump",
                HexCoord(2, 2): "cursed",
            },
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=12,
            elixir=0,
            team_deployed=3,
            team_cap=3,
            special_tiles=dict(state.special_tiles),
        )
        act = self.brain.choose_action(obs, state)
        assert_valid_action(self, act)
        self.assertEqual(act.kind, ActionKind.MOVE_ON_BOARD)
        self.assertEqual(act.source_hex, HexCoord(1, 2))
        self.assertGreaterEqual(act.target_hex.row, 2)
        self.assertNotEqual(act.target_hex, HexCoord(3, 0))  # sole corner-bait preserved
        self.assertNotIn(act.target_hex, (HexCoord(3, 2), HexCoord(2, 2)))  # jump/cursed avoided

    def test_emergency_rescue_skip_when_invisibility_and_no_safe_back_hex(self) -> None:
        all_back_unsafe = {
            HexCoord(r, c): ("jump" if (r + c) % 2 == 0 else "cursed")
            for r in (2, 3)
            for c in range(5)
        }
        all_back_unsafe[HexCoord(1, 2)] = "invisibility"
        state = MatchShadowState(
            round_number=4,
            team_cap=2,
            board={
                HexCoord(0, 2): OwnedUnit("knight", 2),
                HexCoord(1, 2): OwnedUnit("archer_queen", 2),
            },
            special_tiles=all_back_unsafe,
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=12,
            elixir=0,
            team_deployed=2,
            team_cap=2,
            special_tiles=all_back_unsafe,
        )
        self.assertIsNone(self.brain._rescue_frontline_carry(obs, state))

    def test_case3_smart_swap_target_prefers_backline_out_hex_for_back_carry(self) -> None:
        # Two 1* units rotating out: stab_goblin at (0, 0) and bomber at (3, 0).
        # Bench has 2* archer_queen (back_carry) + 2* valkyrie (front_bruiser).
        # When archer_queen swaps in first, +4.0 row>=2 tie-breaker targets (3, 0) directly!
        state = MatchShadowState(
            round_number=5,
            player_hp=8,
            team_cap=3,
            board={
                HexCoord(0, 2): OwnedUnit("giant", 2),
                HexCoord(0, 0): OwnedUnit("stab_goblin", 1),
                HexCoord(3, 0): OwnedUnit("bomber", 1),
            },
            bench=[
                OwnedUnit("archer_queen", 2),
                OwnedUnit("valkyrie", 2),
                None,
                None,
                None,
            ],
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=15,
            elixir=0,
            team_deployed=3,
            team_cap=3,
        )
        act = self.brain.choose_action(obs, state)
        assert_valid_action(self, act)
        self.assertEqual(act.kind, ActionKind.BENCH_TO_BOARD)
        self.assertEqual(act.bench_slot, 0)
        self.assertEqual(act.target_hex, HexCoord(3, 0))


class TestV7V11Upgrade3BenchAndCycling(unittest.TestCase):
    def setUp(self) -> None:
        self.brain = RoyaleKingBrain()

    def test_true_bench_full_from_banner_and_live_obs_slots_synthesizes_sellable_ballast(self) -> None:
        # state.bench has None slots (pre-debounce), while obs.bench_full_banner=True and
        # obs.bench_slots shows 5 occupied bench slots. Must NOT emit non-merge BUY_SHOP;
        # must synthesize live bench units and emit SELL_BENCH to clear 1 slot!
        board = {
            HexCoord(0, 1): OwnedUnit("giant", 2),
            HexCoord(0, 2): OwnedUnit("valkyrie", 2),
            HexCoord(3, 1): OwnedUnit("archer", 2),
            HexCoord(3, 2): OwnedUnit("musketeer", 2),
        }
        state = MatchShadowState(
            round_number=4,
            player_hp=7,
            team_cap=4,
            board=board,
            bench=[OwnedUnit("giant", 1), OwnedUnit("archer", 1), None, None, None],
        )
        live_bench = (
            SlotReading(True, 1, "giant"),
            SlotReading(True, 1, "archer"),
            SlotReading(True, 1, "bomber"),
            SlotReading(True, 1, "unknown"),
            SlotReading(True, 1, "stab_goblin"),
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=12,
            elixir=15,
            team_deployed=4,
            team_cap=4,
            bench_slots=live_bench,
            bench_full_banner=True,
            shop=(
                ShopOffer(0, "archer_queen", cost=5, affordable=True, has_upgrade_arrow=False),
                ShopOffer(1, "firecracker", cost=2, affordable=True, has_upgrade_arrow=False),
                ShopOffer(2),
            ),
        )
        act = self.brain.choose_action(obs, state)
        assert_valid_action(self, act)
        self.assertEqual(act.kind, ActionKind.SELL_BENCH)
        self.assertIn(act.bench_slot, (2, 3, 4))  # sells synthesized 1* ballast, never giant/archer pairs!

    def test_protected_merge_bench_slots_unprotects_unrelated_unknowns_when_1star_partner_confirmed(self) -> None:
        # Board ALREADY has confirmed 1* mini_pekka -> unrelated "unknown" bench slots must NOT
        # be protected so Step 2B can liquidate one to afford the 4-cost mini_pekka merge!
        board = {
            HexCoord(0, 1): OwnedUnit("mega_knight", 2),
            HexCoord(0, 2): OwnedUnit("pekka", 2),
            HexCoord(0, 3): OwnedUnit("mini_pekka", 1),
            HexCoord(3, 2): OwnedUnit("executioner", 2),
        }
        state = MatchShadowState(
            round_number=4,
            player_hp=4,
            team_cap=4,
            board=board,
            bench=[OwnedUnit("unknown", 1), OwnedUnit("unknown", 1), None, None, None],
        )
        offer_mp = ShopOffer(0, "mini_pekka", cost=4, affordable=False, has_upgrade_arrow=True)
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=10,
            elixir=3,
            player_hp=4,
            team_deployed=4,
            team_cap=4,
            bench_slots=(
                SlotReading(True, 1, "unknown"),
                SlotReading(True, 1, "unknown"),
                SlotReading(),
                SlotReading(),
                SlotReading(),
            ),
            shop=(offer_mp, ShopOffer(1), ShopOffer(2)),
        )
        prot = self.brain._protected_merge_bench_slots(offer_mp, state, obs, True)
        self.assertEqual(prot, set())
        act = self.brain.choose_action(obs, state)
        assert_valid_action(self, act)
        self.assertEqual(act.kind, ActionKind.SELL_BENCH)
        self.assertIn(act.bench_slot, (0, 1))

    def test_proactive_5_of_5_bench_cleanup_frees_slot_and_protects_pairs_and_echo_bench(self) -> None:
        board = {
            HexCoord(0, 1): OwnedUnit("giant", 2),
            HexCoord(0, 2): OwnedUnit("valkyrie", 2),
            HexCoord(3, 1): OwnedUnit("archer", 2),
            HexCoord(3, 2): OwnedUnit("musketeer", 2),
        }
        # Slots 0..3 hold active board pairs; slot 4 holds 1* off-comp bomber ballast.
        state_ballast = MatchShadowState(
            round_number=4,
            player_hp=8,
            team_cap=4,
            board=dict(board),
            bench=[
                OwnedUnit("giant", 1),
                OwnedUnit("valkyrie", 1),
                OwnedUnit("archer", 1),
                OwnedUnit("musketeer", 1),
                OwnedUnit("bomber", 1),
            ],
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=10,
            elixir=2,
            team_deployed=4,
            team_cap=4,
            shop=(
                ShopOffer(0, "skeleton_king", cost=5, affordable=False, has_upgrade_arrow=False),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        act = self.brain.choose_action(obs, state_ballast)
        assert_valid_action(self, act)
        self.assertEqual(act.kind, ActionKind.SELL_BENCH)
        self.assertEqual(act.bench_slot, 4)

        # Under echo_bench, slot 4 is protected from proactive cleanup; slot 3 ballast is sold instead!
        state_echo = MatchShadowState(
            round_number=4,
            player_hp=8,
            team_cap=4,
            arena_modifier="echo_bench",
            board=dict(board),
            bench=[
                OwnedUnit("giant", 1),
                OwnedUnit("valkyrie", 1),
                OwnedUnit("archer", 1),
                OwnedUnit("stab_goblin", 1),
                OwnedUnit("bomber", 1),
            ],
        )
        act_echo = self.brain.choose_action(obs, state_echo)
        self.assertEqual(act_echo.kind, ActionKind.SELL_BENCH)
        self.assertEqual(act_echo.bench_slot, 3)

        # When all 5 bench units are valuable pairs / 2* units, proactive cleanup emits WAIT!
        state_all_valuable = MatchShadowState(
            round_number=4,
            player_hp=8,
            team_cap=4,
            board=dict(board),
            bench=[
                OwnedUnit("giant", 1),
                OwnedUnit("valkyrie", 1),
                OwnedUnit("archer", 1),
                OwnedUnit("musketeer", 1),
                OwnedUnit("pekka", 2),
            ],
        )
        obs_no_move = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=3,
            elixir=2,
            team_deployed=4,
            team_cap=4,
            shop=obs.shop,
        )
        self.assertEqual(self.brain.choose_action(obs_no_move, state_all_valuable).kind, ActionKind.WAIT)

    def test_active_shop_cycling_rolls_2_and_3_cost_cards_at_high_elixir_thresholds(self) -> None:
        board = {
            HexCoord(0, 1): OwnedUnit("giant", 2),
            HexCoord(0, 2): OwnedUnit("valkyrie", 2),
            HexCoord(0, 3): OwnedUnit("knight", 2),
            HexCoord(3, 2): OwnedUnit("archer", 2),
        }
        state = MatchShadowState(
            round_number=4,
            player_hp=8,
            team_cap=4,
            board=board,
            bench=[OwnedUnit("giant", 1), None, None, None, None],
        )
        off_comp_shop = (
            ShopOffer(0, "bandit", cost=4, affordable=True, has_upgrade_arrow=False),
            ShopOffer(1, "bomber", cost=2, affordable=True, has_upgrade_arrow=False),
            ShopOffer(2, "witch", cost=4, affordable=True, has_upgrade_arrow=False),
        )

        # R4, HP=8, elixir=6 (< 7 threshold) -> holds elixir (WAIT), does NOT buy off-comp clutter!
        obs_6 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=10,
            elixir=6,
            player_hp=8,
            team_deployed=4,
            team_cap=4,
            shop=off_comp_shop,
        )
        self.assertNotEqual(self.brain.choose_action(obs_6, state).kind, ActionKind.BUY_SHOP)

        # R4, HP=8, elixir=14 (>= 7 threshold) -> actively cycles cheapest 2-cost card (slot 1)!
        obs_14 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=10,
            elixir=14,
            player_hp=8,
            team_deployed=4,
            team_cap=4,
            shop=off_comp_shop,
        )
        act_cycle = self.brain.choose_action(obs_14, state)
        assert_valid_action(self, act_cycle)
        self.assertEqual(act_cycle.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_cycle.shop_slot, 1)
        self.assertIn("Cycling shop", act_cycle.reason)

        # Low HP <= 4 in R3+ lowers threshold to elixir >= 4; R5+ lowers threshold to elixir >= 5
        obs_low_hp_4 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=10,
            elixir=4,
            player_hp=4,
            team_deployed=4,
            team_cap=4,
            shop=(
                ShopOffer(0, "bomber", cost=2, affordable=True, has_upgrade_arrow=False),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        act_low_hp = self.brain.choose_action(obs_low_hp_4, state)
        self.assertEqual(act_low_hp.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_low_hp.shop_slot, 0)

        # 3-cost cycling allowed at elixir >= 9 (or smart_trade / trade_training), blocked at elixir=7 normal
        shop_3cost_only = (
            ShopOffer(0, "royal_ghost", cost=3, affordable=True, has_upgrade_arrow=False),
            ShopOffer(1, "witch", cost=4, affordable=True, has_upgrade_arrow=False),
            ShopOffer(2),
        )
        obs_7_3cost = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=3,
            elixir=7,
            player_hp=8,
            team_deployed=4,
            team_cap=4,
            shop=shop_3cost_only,
        )
        self.assertEqual(self.brain.choose_action(obs_7_3cost, state).kind, ActionKind.WAIT)

        obs_9_3cost = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=3,
            elixir=9,
            player_hp=8,
            team_deployed=4,
            team_cap=4,
            shop=shop_3cost_only,
        )
        act_9 = self.brain.choose_action(obs_9_3cost, state)
        self.assertEqual(act_9.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_9.shop_slot, 0)

        # Never cycles during ScreenMode.BATTLE
        obs_battle_14 = ScreenObservation(
            mode=ScreenMode.BATTLE,
            round_number=4,
            elixir=14,
            player_hp=8,
            team_cap=4,
            shop=off_comp_shop,
        )
        self.assertEqual(self.brain.choose_action(obs_battle_14, state).kind, ActionKind.WAIT)


class TestV7V11Upgrade4FrontlineAndCompFocus(unittest.TestCase):
    def setUp(self) -> None:
        self.brain = RoyaleKingBrain()

    def test_r1_r2_frontline_guarantee_overrides_rk_hold_ev_when_board_has_zero_frontline(self) -> None:
        # Video 11 R1 fix: Board has only 1* spear_goblin (0 frontline units).
        # Even when Royale King hold EV > 0 and knight shares 0 traits with spear_goblin,
        # brain MUST buy affordable knight (cost=2, front_tank) to guarantee a frontline!
        state_no_front = MatchShadowState(
            ruler="royale_king",
            round_number=1,
            player_hp=10,
            team_cap=2,
            board={HexCoord(3, 2): OwnedUnit("spear_goblin", 1)},
        )
        obs_r1 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            time_left=12,
            player_hp=10,
            elixir=3,
            team_deployed=1,
            team_cap=2,
            shop=(
                ShopOffer(0, "bomber", cost=2, affordable=True, has_upgrade_arrow=False),
                ShopOffer(1, "knight", cost=2, affordable=True, has_upgrade_arrow=False),
                ShopOffer(2, "firecracker", cost=2, affordable=True, has_upgrade_arrow=False),
            ),
        )
        act = self.brain.choose_action(obs_r1, state_no_front)
        assert_valid_action(self, act)
        self.assertEqual(act.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act.shop_slot, 1)  # buys knight (front_tank), NOT ranged bomber/firecracker!

        # Once a frontline unit IS on the board, rk_hold_ev still skips off-trait 2-cost ranged cards.
        state_with_front = MatchShadowState(
            ruler="royale_king",
            round_number=1,
            player_hp=10,
            team_cap=2,
            board={HexCoord(0, 2): OwnedUnit("knight", 1)},
        )
        obs_r1_ranged_only = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            time_left=12,
            player_hp=10,
            elixir=2,
            team_deployed=1,
            team_cap=2,
            shop=(
                ShopOffer(0, "bomber", cost=2, affordable=True, has_upgrade_arrow=False),
                ShopOffer(1, "firecracker", cost=2, affordable=True, has_upgrade_arrow=False),
                ShopOffer(2),
            ),
        )
        self.assertEqual(self.brain.choose_action(obs_r1_ranged_only, state_with_front).kind, ActionKind.WAIT)

    def test_round3_plus_comp_focus_penalizes_off_comp_clutter_and_boosts_anchored_thresholds(self) -> None:
        # Round 4, cap=4: 3 Clan (giant 2*, valkyrie 2*, barbarian 1*) + musketeer 2* (1 Noble, 1 Ranger).
        state = MatchShadowState(
            round_number=4,
            player_hp=8,
            team_cap=4,
            board={
                HexCoord(0, 1): OwnedUnit("giant", 2),
                HexCoord(0, 2): OwnedUnit("valkyrie", 2),
                HexCoord(0, 0): OwnedUnit("barbarian", 1),
                HexCoord(3, 2): OwnedUnit("musketeer", 2),
            },
        )
        _, cur_score = self.brain._find_best_subset(state, 4)

        # Off-comp bomber (Undead, Blaster -> 0 board traits) gets -5.5 clutter penalty -> val < 9.0!
        val_bomber, _ = self.brain._simulate_buy_value(
            ShopOffer(0, "bomber", cost=2, affordable=True),
            state,
            effective_cap=4,
            current_best_score=cur_score,
            effective_round=4,
        )
        self.assertLess(val_bomber, 9.0)

        # Princess advances 2*-anchored Noble (1 -> 2) -> gets +4.5 comp-commit bonus!
        val_princess_r4, _ = self.brain._simulate_buy_value(
            ShopOffer(1, "princess", cost=4, affordable=True),
            state,
            effective_cap=4,
            current_best_score=cur_score,
            effective_round=4,
        )
        val_princess_r2, _ = self.brain._simulate_buy_value(
            ShopOffer(1, "princess", cost=4, affordable=True),
            state,
            effective_cap=4,
            current_best_score=cur_score,
            effective_round=2,
        )
        self.assertAlmostEqual(val_princess_r4 - val_princess_r2, 4.5, places=5)

        # Archer advances active Clan (3 -> 4) AND 2*-anchored Ranger (1 -> 2) -> gets +4.5 comp-commit bonus!
        val_archer_r4, _ = self.brain._simulate_buy_value(
            ShopOffer(2, "archer", cost=2, affordable=True),
            state,
            effective_cap=4,
            current_best_score=cur_score,
            effective_round=4,
        )
        val_archer_r2, _ = self.brain._simulate_buy_value(
            ShopOffer(2, "archer", cost=2, affordable=True),
            state,
            effective_cap=4,
            current_best_score=cur_score,
            effective_round=2,
        )
        self.assertAlmostEqual(val_archer_r4 - val_archer_r2, 4.5, places=5)


class TestV7V11LatencyContract(unittest.TestCase):
    def test_choose_action_latency_under_25ms_across_v7_v11_scenarios(self) -> None:
        brain = RoyaleKingBrain()
        board_6 = {
            HexCoord(0, 1): OwnedUnit("giant", 2),
            HexCoord(0, 2): OwnedUnit("unknown", 1),  # resolved to magic_archer via obs
            HexCoord(0, 3): OwnedUnit("valkyrie", 2),
            HexCoord(3, 0): OwnedUnit("knight", 2),
            HexCoord(3, 2): OwnedUnit("mega_knight", 2),
            HexCoord(3, 3): OwnedUnit("musketeer", 2),
        }
        bench_5 = [
            OwnedUnit("giant", 1),
            OwnedUnit("valkyrie", 1),
            OwnedUnit("bomber", 1),
            OwnedUnit("stab_goblin", 1),
            OwnedUnit("firecracker", 1),
        ]
        state_rescue = MatchShadowState(
            round_number=5,
            player_hp=6,
            team_cap=6,
            next_opponent_has_assassins=True,
            board=dict(board_6),
            bench=list(bench_5),
        )
        obs_rescue = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=16,
            elixir=15,
            player_hp=6,
            team_deployed=6,
            team_cap=6,
            board_slots={
                HexCoord(0, 1): SlotReading(True, 2, "giant"),
                HexCoord(0, 2): SlotReading(True, 1, "magic_archer"),
                HexCoord(0, 3): SlotReading(True, 2, "valkyrie"),
                HexCoord(3, 0): SlotReading(True, 2, "knight"),
                HexCoord(3, 2): SlotReading(True, 2, "mega_knight"),
                HexCoord(3, 3): SlotReading(True, 2, "musketeer"),
            },
            bench_slots=tuple(SlotReading(True, u.stars, u.troop_id) for u in bench_5),
            bench_full_banner=True,
            shop=(
                ShopOffer(0, "bomber", cost=2, affordable=True),
                ShopOffer(1, "archer", cost=2, affordable=True),
                ShopOffer(2, "archer_queen", cost=5, affordable=True),
            ),
            scouted_board_slots={
                HexCoord(0, 0): SlotReading(True, 2, "bandit"),
                HexCoord(0, 2): SlotReading(True, 2, "pekka"),
                HexCoord(3, 2): SlotReading(True, 2, "princess"),
            },
        )

        board_clean = dict(board_6)
        board_clean[HexCoord(0, 2)] = OwnedUnit("mega_knight", 2)
        board_clean[HexCoord(3, 2)] = OwnedUnit("magic_archer", 1)
        state_cycle = MatchShadowState(
            round_number=5,
            player_hp=6,
            team_cap=6,
            next_opponent_has_assassins=True,
            board=board_clean,
            bench=bench_5[:4] + [None],
        )
        obs_cycle = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=12,
            elixir=16,
            player_hp=6,
            team_deployed=6,
            team_cap=6,
            shop=(
                ShopOffer(0, "bomber", cost=2, affordable=True),
                ShopOffer(1, "stab_goblin", cost=2, affordable=True),
                ShopOffer(2, "skeleton_king", cost=5, affordable=True),
            ),
            scouted_board_slots=obs_rescue.scouted_board_slots,
        )

        # Warmup
        brain.choose_action(obs_rescue, state_rescue)
        brain.choose_action(obs_cycle, state_cycle)

        samples_ms: list[float] = []
        for _ in range(20):
            for obs, st in ((obs_rescue, state_rescue), (obs_cycle, state_cycle)):
                t0 = time.perf_counter()
                act = brain.choose_action(obs, st)
                samples_ms.append((time.perf_counter() - t0) * 1000.0)
                assert_valid_action(self, act)

        mean_ms = sum(samples_ms) / len(samples_ms)
        max_ms = max(samples_ms)
        self.assertLess(mean_ms, 25.0, f"Mean choose_action latency too high: {mean_ms:.2f} ms")
        self.assertLess(max_ms, 25.0, f"Max choose_action latency too high: {max_ms:.2f} ms")


if __name__ == "__main__":
    unittest.main()
