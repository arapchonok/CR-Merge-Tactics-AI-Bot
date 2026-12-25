"""E2E Tests for F6 (mt_data.py) and F7 (RoyaleKingBrain) — Tiers 1, 2 & 3."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

_E2E_DIR = Path(__file__).resolve().parent
_TESTS_DIR = _E2E_DIR.parent
_PROJECT_ROOT = _TESTS_DIR.parent
for _p in (str(_PROJECT_ROOT), str(_TESTS_DIR), str(_E2E_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from e2e import helpers
except ImportError:
    import helpers

from contracts import (  # noqa: E402
    ActionKind,
    HexCoord,
    OwnedUnit,
    QuestOption,
    ScreenMode,
    ShopOffer,
    SlotReading,
)


class TestF6DataTier1(unittest.TestCase):
    def test_T1_F6_01_exact_29_season12_troops(self):
        TROOPS = helpers.require_symbol("mt_data", "TROOPS")
        self.assertEqual(len(TROOPS), 29)
        self.assertEqual(set(TROOPS.keys()), helpers.CANONICAL_TROOPS)
        self.assertIn("archer", TROOPS)
        self.assertNotIn("archers", TROOPS)

    def test_T1_F6_02_exact_12_traits(self):
        TRAITS = helpers.require_symbol("mt_data", "TRAITS")
        self.assertEqual(len(TRAITS), 12)
        self.assertEqual(set(TRAITS.keys()), helpers.CANONICAL_TRAITS)

    def test_T1_F6_03_exact_25_items(self):
        ITEMS = helpers.require_symbol("mt_data", "ITEMS")
        self.assertTrue(helpers.CANONICAL_EQUIPMENT.issubset(ITEMS.keys()))
        self.assertTrue(helpers.CANONICAL_EMBLEMS.issubset(ITEMS.keys()))
        self.assertIn("unknown_item", ITEMS)
        self.assertEqual(set(ITEMS.keys()), helpers.CANONICAL_ITEMS)

    def test_T1_F6_04_quest_rewards_contain_core_and_emblems(self):
        QUEST_REWARDS = helpers.require_symbol("mt_data", "QUEST_REWARDS")
        self.assertTrue(helpers.CANONICAL_CORE_QUESTS.issubset(QUEST_REWARDS.keys()))
        self.assertIn("ace_emblem", QUEST_REWARDS)

    def test_T1_F6_05_sell_refund_monotonic_and_positive(self):
        sell_refund = helpers.require_symbol("mt_data", "sell_refund")
        for low_id, high_id in (("archer", "archer_queen"), ("knight", "golden_knight"), ("bomber", "skeleton_king")):
            r1 = sell_refund(low_id, 1)
            r2 = sell_refund(low_id, 2)
            r3 = sell_refund(low_id, 3)
            self.assertIsInstance(r1, int)
            self.assertGreaterEqual(r1, 1)
            self.assertLess(r1, r2)
            self.assertLess(r2, r3)

            hr1 = sell_refund(high_id, 1)
            self.assertGreaterEqual(hr1, r1)


class TestF6DataTier2(unittest.TestCase):
    def test_T2_F6_01_sell_refund_safe_fallback_unknown(self):
        sell_refund = helpers.require_symbol("mt_data", "sell_refund")
        for bad_id in ("unknown", "unknown_item", "nonexistent_troop", ""):
            val = sell_refund(bad_id, 1)
            self.assertIsInstance(val, int)
            self.assertGreaterEqual(val, 0)

    def test_T2_F6_02_sell_refund_boundary_stars(self):
        sell_refund = helpers.require_symbol("mt_data", "sell_refund")
        vals = [sell_refund("archer", s) for s in (0, 1, 2, 3, 4)]
        for v in vals:
            self.assertIsInstance(v, int)
            self.assertGreaterEqual(v, 0)
        self.assertLessEqual(vals[1], vals[2])
        self.assertLessEqual(vals[2], vals[3])
        self.assertLessEqual(vals[3], vals[4])

    def test_T2_F6_03_unknown_item_present_and_usable(self):
        ITEMS = helpers.require_symbol("mt_data", "ITEMS")
        self.assertIn("unknown_item", ITEMS)
        self.assertIsNotNone(ITEMS["unknown_item"])

    def test_T2_F6_04_all_troops_valid_cost_and_traits(self):
        TROOPS = helpers.require_symbol("mt_data", "TROOPS")
        TRAITS = helpers.require_symbol("mt_data", "TRAITS")
        for tid, spec in TROOPS.items():
            cost = helpers.spec_cost(spec)
            self.assertIn(cost, (2, 3, 4, 5), f"Troop {tid} invalid cost {cost}")
            traits = helpers.spec_traits(spec)
            self.assertEqual(len(traits & helpers.CANONICAL_ORIGINS), 1, f"Troop {tid} traits={traits}")
            self.assertEqual(len(traits & helpers.CANONICAL_ROLES), 1, f"Troop {tid} traits={traits}")
            for tr in traits:
                self.assertIn(tr, TRAITS)

    def test_T2_F6_05_all_ids_lowercase_snake_case(self):
        TROOPS = helpers.require_symbol("mt_data", "TROOPS")
        TRAITS = helpers.require_symbol("mt_data", "TRAITS")
        ITEMS = helpers.require_symbol("mt_data", "ITEMS")
        QUEST_REWARDS = helpers.require_symbol("mt_data", "QUEST_REWARDS")
        for mapping in (TROOPS, TRAITS, ITEMS, QUEST_REWARDS):
            for key in mapping:
                self.assertRegex(key, helpers.SNAKE_CASE_RE)


class TestF7BrainTier1(unittest.TestCase):
    def test_T1_F7_01_priority0_ui_cleanup_precedence(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        state = helpers.make_state()

        obs_all = helpers.make_obs(
            scouting_back_visible=True,
            quest_options=(QuestOption(0, "steady_income"), QuestOption(1, "extra_elixir")),
            unit_popup_open=True,
            damage_panel_open=True,
        )
        act1 = brain.choose_action(obs_all, state)
        self.assertEqual(act1.kind, ActionKind.RETURN_FROM_SCOUT)

        obs_q = helpers.make_obs(
            mode=ScreenMode.QUEST_CHOICE,
            quest_options=(QuestOption(0, "steady_income"), QuestOption(1, "extra_elixir")),
            unit_popup_open=True,
            damage_panel_open=True,
        )
        act2 = brain.choose_action(obs_q, state)
        self.assertEqual(act2.kind, ActionKind.CHOOSE_QUEST)
        helpers.assert_bot_action_valid(self, act2)

        obs_pop = helpers.make_obs(unit_popup_open=True, damage_panel_open=True)
        act3 = brain.choose_action(obs_pop, state)
        self.assertEqual(act3.kind, ActionKind.CLOSE_UNIT_POPUP)

        obs_dmg = helpers.make_obs(damage_panel_open=True)
        act4 = brain.choose_action(obs_dmg, state)
        self.assertEqual(act4.kind, ActionKind.CLOSE_DAMAGE_PANEL)

    def test_T1_F7_02_priority0_smart_quest_selection(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()

        # (a) Round 1, HP=7: Steady Income vs Extra Elixir -> Steady Income (0)
        obs_early = helpers.make_obs(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=1,
            player_hp=7,
            quest_options=(QuestOption(0, "steady_income"), QuestOption(1, "extra_elixir")),
        )
        act_early = brain.choose_action(obs_early, helpers.make_state(round_number=1, player_hp=7))
        self.assertEqual(act_early.kind, ActionKind.CHOOSE_QUEST)
        self.assertEqual(act_early.quest_index, 0)

        # (b) Round 5, HP=1: Steady Income vs Extra Elixir -> Extra Elixir (1)
        obs_low = helpers.make_obs(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=5,
            player_hp=1,
            quest_options=(QuestOption(0, "steady_income"), QuestOption(1, "extra_elixir")),
        )
        act_low = brain.choose_action(obs_low, helpers.make_state(round_number=5, player_hp=1))
        self.assertEqual(act_low.kind, ActionKind.CHOOSE_QUEST)
        self.assertEqual(act_low.quest_index, 1)

        # (c) 4 Ace on board: Random Recruit vs Ace Emblem -> Ace Emblem (1)
        board_4_ace = {
            HexCoord(0, 1): OwnedUnit("mega_knight", 2),
            HexCoord(0, 2): OwnedUnit("pekka", 1),
            HexCoord(0, 3): OwnedUnit("dark_prince", 1),
            HexCoord(3, 0): OwnedUnit("executioner", 2),
        }
        obs_ace = helpers.make_obs(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=5,
            player_hp=3,
            team_cap=5,
            quest_options=(QuestOption(0, "random_recruit"), QuestOption(1, "ace_emblem")),
        )
        act_ace = brain.choose_action(
            obs_ace,
            helpers.make_state(round_number=5, player_hp=3, team_cap=5, board=board_4_ace),
        )
        self.assertEqual(act_ace.kind, ActionKind.CHOOSE_QUEST)
        self.assertEqual(act_ace.quest_index, 1)

    def test_T1_F7_03_priority1_deploys_strongest_subset(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        state = helpers.make_state(
            round_number=3,
            team_cap=3,
            board={
                HexCoord(0, 1): OwnedUnit("knight", 1),
                HexCoord(3, 0): OwnedUnit("archer", 1),
            },
            bench=[OwnedUnit("valkyrie", 2), None, None, None, None],
        )
        obs = helpers.make_obs(mode=ScreenMode.DEPLOY, round_number=3, team_deployed=2, team_cap=3, elixir=0)
        act = brain.choose_action(obs, state)
        self.assertEqual(act.kind, ActionKind.BENCH_TO_BOARD)
        self.assertEqual(act.bench_slot, 0)
        helpers.assert_bot_action_valid(self, act)

    def test_T1_F7_04_priority2_upgrade_and_round5_liquidation_lookahead(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()

        # (a) Affordable upgrade arrow -> BUY_SHOP
        state_a = helpers.make_state(
            round_number=2,
            board={HexCoord(0, 2): OwnedUnit("knight", 1)},
        )
        obs_a = helpers.make_obs(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            elixir=4,
            shop=helpers.make_shop([
                ShopOffer(0, "bomber", 2, affordable=True, has_upgrade_arrow=False),
                ShopOffer(1, "knight", 2, affordable=True, has_upgrade_arrow=True),
                ShopOffer(2, "pekka", 3, affordable=True, has_upgrade_arrow=False),
            ]),
        )
        act_a = brain.choose_action(obs_a, state_a)
        self.assertEqual(act_a.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_a.shop_slot, 1)

        # (b) Round 5 video Liquidation Lookahead: HP=1, elixir=2, 5/6 Ace on board, Giant+Knight on bench, Mini P.E.K.K.A cost 4 in shop
        board_r5 = {
            HexCoord(0, 1): OwnedUnit("mega_knight", 2),
            HexCoord(0, 2): OwnedUnit("pekka", 2),
            HexCoord(0, 3): OwnedUnit("dark_prince", 2),
            HexCoord(1, 0): OwnedUnit("mini_pekka", 1),
            HexCoord(3, 0): OwnedUnit("executioner", 2),
            HexCoord(3, 4): OwnedUnit("archer_queen", 2, item_id="ace_emblem"),
        }
        state_b = helpers.make_state(
            round_number=5,
            player_hp=1,
            team_cap=6,
            board=board_r5,
            bench=[OwnedUnit("giant", 1), OwnedUnit("knight", 1), None, None, None],
        )
        shop_b = helpers.make_shop([
            ShopOffer(0, "bomber", 2, affordable=True, has_upgrade_arrow=False),
            ShopOffer(1, "mini_pekka", 4, affordable=False, has_upgrade_arrow=True),
            ShopOffer(2, "spear_goblin", 2, affordable=True, has_upgrade_arrow=False),
        ])
        obs_b1 = helpers.make_obs(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            player_hp=1,
            elixir=2,
            team_deployed=6,
            team_cap=6,
            shop=shop_b,
            bench_slots=helpers.make_bench([SlotReading(True, 1, "giant"), SlotReading(True, 1, "knight")]),
        )
        act_sell = brain.choose_action(obs_b1, state_b)
        self.assertEqual(act_sell.kind, ActionKind.SELL_BENCH)
        self.assertIn(act_sell.bench_slot, (0, 1))
        helpers.assert_bot_action_valid(self, act_sell)

        # After selling bench unit, elixir increases enough to afford Mini P.E.K.K.A (cost 4)
        state_b.bench[act_sell.bench_slot] = None
        obs_b2 = helpers.make_obs(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            player_hp=1,
            elixir=5,
            team_deployed=6,
            team_cap=6,
            shop=helpers.make_shop([
                ShopOffer(0, "bomber", 2, affordable=True, has_upgrade_arrow=False),
                ShopOffer(1, "mini_pekka", 4, affordable=True, has_upgrade_arrow=True),
                ShopOffer(2, "spear_goblin", 2, affordable=True, has_upgrade_arrow=False),
            ]),
        )
        act_buy = brain.choose_action(obs_b2, state_b)
        self.assertEqual(act_buy.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_buy.shop_slot, 1)

    def test_T1_F7_05_priority3_equip_item_and_move_idempotency(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()

        # (a) Equip ace_emblem onto Archer Queen 2★ (non-Ace) rather than Mega Knight (already Ace)
        board = {
            HexCoord(0, 2): OwnedUnit("mega_knight", 1),
            HexCoord(3, 0): OwnedUnit("archer_queen", 2),
        }
        state = helpers.make_state(
            round_number=4,
            team_cap=2,
            board=board,
            inventory_item_id="ace_emblem",
        )
        obs = helpers.make_obs(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=12,
            elixir=0,
            team_deployed=2,
            team_cap=2,
            inventory_item_id="ace_emblem",
            has_inventory_item=True,
        )
        act_equip = brain.choose_action(obs, state)
        self.assertEqual(act_equip.kind, ActionKind.EQUIP_ITEM)
        self.assertEqual(act_equip.target_hex, HexCoord(3, 0))
        helpers.assert_bot_action_valid(self, act_equip)

        # (b) Optimal board positioning vs inverted & idempotent WAIT
        optimal_board = {
            HexCoord(0, 2): OwnedUnit("mega_knight", 2),
            HexCoord(3, 0): OwnedUnit("archer_queen", 2, item_id="ace_emblem"),
        }
        inverted_board = {
            HexCoord(3, 0): OwnedUnit("mega_knight", 2),
            HexCoord(0, 2): OwnedUnit("archer_queen", 2, item_id="ace_emblem"),
        }
        self.assertGreater(brain.evaluate_board(optimal_board), brain.evaluate_board(inverted_board))

        state_opt = helpers.make_state(round_number=4, team_cap=2, board=optimal_board)
        obs_opt = helpers.make_obs(mode=ScreenMode.DEPLOY, round_number=4, time_left=12, elixir=0, team_deployed=2, team_cap=2)
        seen_moves = 0
        for _ in range(4):
            act = brain.choose_action(obs_opt, state_opt)
            helpers.assert_bot_action_valid(self, act)
            if act.kind == ActionKind.WAIT:
                break
            self.assertEqual(act.kind, ActionKind.MOVE_ON_BOARD)
            seen_moves += 1
            src = state_opt.board.pop(act.source_hex)
            dst = state_opt.board.pop(act.target_hex, None)
            state_opt.board[act.target_hex] = src
            if dst is not None:
                state_opt.board[act.source_hex] = dst
        self.assertEqual(brain.choose_action(obs_opt, state_opt).kind, ActionKind.WAIT)


class TestF7BrainTier2(unittest.TestCase):
    def test_T2_F7_01_full_bench_with_affordable_upgrade(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        state = helpers.make_state(
            round_number=3,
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
        obs = helpers.make_obs(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            elixir=5,
            team_deployed=2,
            team_cap=2,
            bench_slots=tuple(SlotReading(True, u.stars, u.troop_id) for u in state.bench),
            shop=helpers.make_shop([
                ShopOffer(0, "mega_knight", 4, affordable=True, has_upgrade_arrow=True),
                ShopOffer(1, "archer_queen", 5, affordable=True, has_upgrade_arrow=True),
                ShopOffer(2, "valkyrie", 3, affordable=True, has_upgrade_arrow=False),
            ]),
        )
        act = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, act)
        self.assertIn(act.kind, {ActionKind.BUY_SHOP, ActionKind.SELL_BENCH})

    def test_T2_F7_02_unknown_troop_unknown_item_and_none_fields_safe(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        board = {HexCoord(0, 1): OwnedUnit("unknown", 1, item_id="unknown_item")}
        score = brain.evaluate_board(board)
        self.assertIsInstance(score, float)
        self.assertTrue(math.isfinite(score))

        state = helpers.make_state(
            team_cap=2,
            board=board,
            bench=[OwnedUnit("unknown", 1), None, None, None, None],
            inventory_item_id="unknown_item",
        )
        obs = helpers.make_obs(
            mode=ScreenMode.DEPLOY,
            round_number=None,
            time_left=None,
            elixir=None,
            player_hp=None,
            team_deployed=None,
            team_cap=None,
            inventory_item_id="unknown_item",
            has_inventory_item=True,
            shop=helpers.make_shop([
                ShopOffer(0, "unknown", 2, affordable=True, has_upgrade_arrow=True, confidence=0.1),
                ShopOffer(1, None, None, affordable=False, has_upgrade_arrow=False),
                ShopOffer(2, "unknown", None, affordable=False, has_upgrade_arrow=False),
            ]),
        )
        act = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, act)

    def test_T2_F7_03_bot_action_payload_invariants_across_scenarios(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        scenarios = [
            (
                helpers.make_obs(scouting_back_visible=True),
                helpers.make_state(),
            ),
            (
                helpers.make_obs(
                    mode=ScreenMode.QUEST_CHOICE,
                    quest_options=(QuestOption(0, "steady_income"), QuestOption(1, "extra_elixir")),
                ),
                helpers.make_state(),
            ),
            (
                helpers.make_obs(unit_popup_open=True),
                helpers.make_state(),
            ),
            (
                helpers.make_obs(damage_panel_open=True),
                helpers.make_state(),
            ),
            (
                helpers.make_obs(mode=ScreenMode.DEPLOY, team_deployed=0, team_cap=2, elixir=0),
                helpers.make_state(bench=[OwnedUnit("knight", 1), None, None, None, None]),
            ),
            (
                helpers.make_obs(
                    mode=ScreenMode.DEPLOY,
                    team_deployed=2,
                    team_cap=2,
                    elixir=1,
                    board_slots={},
                ),
                helpers.make_state(
                    team_cap=2,
                    board={HexCoord(0, 1): OwnedUnit("knight", 1), HexCoord(3, 0): OwnedUnit("archer", 1)},
                    bench=[OwnedUnit("mega_knight", 3), None, None, None, None],
                ),
            ),
            (
                helpers.make_obs(
                    mode=ScreenMode.DEPLOY,
                    elixir=5,
                    shop=helpers.make_shop([ShopOffer(0, "knight", 2, affordable=True, has_upgrade_arrow=True)]),
                ),
                helpers.make_state(board={HexCoord(0, 1): OwnedUnit("knight", 1)}),
            ),
            (
                helpers.make_obs(
                    mode=ScreenMode.DEPLOY,
                    time_left=12,
                    elixir=0,
                    inventory_item_id="lumberjacks_jar",
                    has_inventory_item=True,
                ),
                helpers.make_state(
                    board={HexCoord(0, 2): OwnedUnit("mega_knight", 2)},
                    inventory_item_id="lumberjacks_jar",
                ),
            ),
            (
                helpers.make_obs(mode=ScreenMode.BATTLE, elixir=0),
                helpers.make_state(board={HexCoord(0, 2): OwnedUnit("knight", 1)}),
            ),
            # Over-cap board with empty bench slot -> must emit BOARD_TO_BENCH with source_hex & bench_slot
            (
                helpers.make_obs(mode=ScreenMode.DEPLOY, team_deployed=3, team_cap=2, elixir=0),
                helpers.make_state(
                    team_cap=2,
                    board={
                        HexCoord(0, 1): OwnedUnit("knight", 2),
                        HexCoord(3, 0): OwnedUnit("archer", 2),
                        HexCoord(1, 2): OwnedUnit("bomber", 1),
                    },
                    bench=[None, None, None, None, None],
                ),
            ),
        ]
        seen_kinds = set()
        for obs, state in scenarios:
            act = brain.choose_action(obs, state)
            helpers.assert_bot_action_valid(self, act)
            seen_kinds.add(act.kind)
        self.assertIn(ActionKind.BOARD_TO_BENCH, seen_kinds)

    def test_T2_F7_04_low_time_guard_suppresses_late_move(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        state = helpers.make_state(
            round_number=3,
            team_cap=2,
            board={
                HexCoord(3, 0): OwnedUnit("mega_knight", 2),
                HexCoord(0, 2): OwnedUnit("archer_queen", 2),
            },
        )
        obs = helpers.make_obs(mode=ScreenMode.DEPLOY, round_number=3, time_left=2, elixir=0, team_deployed=2, team_cap=2)
        act = brain.choose_action(obs, state)
        self.assertNotEqual(act.kind, ActionKind.MOVE_ON_BOARD)

    def test_T2_F7_05_early_game_royale_king_preserves_pairs(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        state = helpers.make_state(
            round_number=1,
            player_hp=8,
            team_cap=2,
            board={HexCoord(0, 1): OwnedUnit("knight", 1)},
            bench=[OwnedUnit("valkyrie", 1), OwnedUnit("valkyrie", 1), None, None, None],
        )
        obs = helpers.make_obs(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            player_hp=8,
            elixir=1,
            team_deployed=1,
            team_cap=2,
            shop=helpers.make_shop([ShopOffer(0, "bomber", 2, affordable=False)]),
        )
        act = brain.choose_action(obs, state)
        self.assertNotEqual(act.kind, ActionKind.SELL_BENCH)


class TestDataBrainIntegrationTier3(unittest.TestCase):
    def test_T3_06_quest_to_emblem_equip_to_board_reevaluation(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        brain = RoyaleKingBrain()
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.round_number = 5
        tracker.state.player_hp = 3
        tracker.state.team_cap = 5
        tracker.state.board = {
            HexCoord(0, 1): OwnedUnit("mega_knight", 2),
            HexCoord(0, 2): OwnedUnit("pekka", 2),
            HexCoord(0, 3): OwnedUnit("dark_prince", 1),
            HexCoord(3, 4): OwnedUnit("executioner", 1),
            HexCoord(3, 0): OwnedUnit("archer_queen", 2),
        }

        base_score = brain.evaluate_board(tracker.state.board)

        # Step 1: Choose Ace Emblem quest
        obs_quest = helpers.make_obs(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=5,
            player_hp=3,
            team_cap=5,
            quest_options=(QuestOption(0, "random_recruit"), QuestOption(1, "ace_emblem")),
        )
        act_quest = brain.choose_action(obs_quest, tracker.state)
        self.assertEqual(act_quest.kind, ActionKind.CHOOSE_QUEST)
        self.assertEqual(act_quest.quest_index, 1)
        tracker.record_action(act_quest, obs_quest)

        # Step 2: Reconcile inventory with ace_emblem and equip onto Archer Queen
        obs_equip = helpers.make_obs(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            player_hp=3,
            time_left=14,
            elixir=0,
            team_deployed=5,
            team_cap=5,
            inventory_item_id="ace_emblem",
            has_inventory_item=True,
        )
        tracker.reconcile(obs_equip)
        act_equip = brain.choose_action(obs_equip, tracker.state)
        self.assertEqual(act_equip.kind, ActionKind.EQUIP_ITEM)
        self.assertEqual(act_equip.target_hex, HexCoord(3, 0))
        tracker.record_action(act_equip, obs_equip)

        # Step 3: Verify emblem equipped and board evaluation score increased
        self.assertEqual(tracker.state.board[HexCoord(3, 0)].item_id, "ace_emblem")
        self.assertGreater(brain.evaluate_board(tracker.state.board), base_score)


class TestTier5AdversarialBrain(unittest.TestCase):
    def test_T5_noisy_unknown_item_preserves_known_state_emblem(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        state = helpers.make_state(
            round_number=5,
            team_cap=2,
            board={
                HexCoord(0, 2): OwnedUnit("mega_knight", 2),
                HexCoord(3, 0): OwnedUnit("archer_queen", 1),
            },
            inventory_item_id="ace_emblem",
        )
        for noisy_id in ("unknown_item", "unknown", None):
            obs = helpers.make_obs(
                mode=ScreenMode.DEPLOY,
                round_number=5,
                time_left=10,
                elixir=0,
                team_deployed=2,
                team_cap=2,
                inventory_item_id=noisy_id,
                has_inventory_item=True,
            )
            act = brain.choose_action(obs, state)
            self.assertEqual(act.kind, ActionKind.EQUIP_ITEM)
            self.assertEqual(act.target_hex, HexCoord(3, 0))
            helpers.assert_bot_action_valid(self, act)

    def test_T5_extreme_fuzz_payload_invariants(self):
        import random

        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        TROOPS = helpers.require_symbol("mt_data", "TROOPS")
        brain = RoyaleKingBrain()
        rng = random.Random(998877)
        troop_pool = list(TROOPS.keys()) + ["unknown"]
        item_pool = [None, "lumberjacks_jar", "ace_emblem", "unknown_item"]
        all_hexes = [HexCoord(r, c) for r in range(4) for c in range(5)]

        for _ in range(80):
            cap = rng.choice([1, 2, 5, 7, 12])
            board = {
                hx: OwnedUnit(rng.choice(troop_pool), rng.choice([0, 1, 2, 3, 99]), rng.choice(item_pool))
                for hx in rng.sample(all_hexes, rng.randint(0, 7))
            }
            bench = [
                OwnedUnit(rng.choice(troop_pool), rng.choice([0, 1, 2, 99]), rng.choice(item_pool))
                if rng.random() < 0.5
                else None
                for _ in range(5)
            ]
            state = helpers.make_state(
                round_number=rng.randint(1, 8),
                player_hp=rng.randint(1, 10),
                team_cap=cap,
                board=board,
                bench=bench,
                inventory_item_id=rng.choice(item_pool),
            )
            obs = helpers.make_obs(
                mode=rng.choice([ScreenMode.DEPLOY, ScreenMode.BATTLE]),
                round_number=state.round_number,
                time_left=rng.choice([None, 1, 12]),
                elixir=rng.choice([None, 0, 3, 6]),
                player_hp=state.player_hp,
                team_deployed=len(board),
                team_cap=cap,
                inventory_item_id=rng.choice(item_pool),
                has_inventory_item=rng.random() < 0.5,
                shop=helpers.make_shop([
                    ShopOffer(
                        s,
                        rng.choice(troop_pool + [None]),
                        rng.choice([None, 0, 2, 4, 5]),
                        rng.random() < 0.5,
                        rng.random() < 0.3,
                    )
                    for s in range(3)
                ]),
            )
            act = brain.choose_action(obs, state)
            helpers.assert_bot_action_valid(self, act)


if __name__ == "__main__":
    unittest.main()
