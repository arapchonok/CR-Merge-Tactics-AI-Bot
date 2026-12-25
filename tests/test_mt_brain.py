import re
import time
import unittest
from itertools import combinations

from contracts import (
    ActionKind,
    BENCH_SIZE,
    BotAction,
    HexCoord,
    MatchShadowState,
    OpponentSlotReading,
    OwnedUnit,
    QuestOption,
    SHARED_POOL_COPIES,
    ScreenMode,
    ScreenObservation,
    ShopOffer,
)
from mt_brain import RoyaleKingBrain
from mt_data import (
    BOARD_MODIFIER_IDS,
    ITEMS,
    QUEST_REWARDS,
    TRAITS,
    TROOPS,
    get_item,
    get_quest_reward,
    get_trait,
    get_troop,
    is_board_modifier,
    sell_refund,
)

def with_bench(obs, state):
    from dataclasses import replace
    from contracts import SlotReading
    return replace(obs, bench_slots=tuple(SlotReading(True, u.stars, u.troop_id, bool(u.item_id))
                                          if u else SlotReading() for u in state.bench))
def assert_action_payload_complete(testcase: unittest.TestCase, action: BotAction) -> None:
    if action.kind == ActionKind.BOARD_TO_BENCH:
        testcase.assertIsNotNone(action.source_hex)
        testcase.assertIsNotNone(action.bench_slot)
    elif action.kind == ActionKind.BENCH_TO_BOARD:
        testcase.assertIsNotNone(action.bench_slot)
        testcase.assertIsNotNone(action.target_hex)
    elif action.kind == ActionKind.MOVE_ON_BOARD:
        testcase.assertIsNotNone(action.source_hex)
        testcase.assertIsNotNone(action.target_hex)
    elif action.kind == ActionKind.EQUIP_ITEM:
        testcase.assertIsNotNone(action.target_hex)
    elif action.kind == ActionKind.BUY_SHOP:
        testcase.assertIsNotNone(action.shop_slot)
    elif action.kind == ActionKind.SELL_BENCH:
        testcase.assertIsNotNone(action.bench_slot)
    elif action.kind == ActionKind.CHOOSE_QUEST:
        testcase.assertIsNotNone(action.quest_index)
    elif action.kind == ActionKind.SCOUT_OPPONENT:
        testcase.assertIsNotNone(action.opponent_slot)


class MtDataTests(unittest.TestCase):
    def test_data_catalog_completeness_and_exact_ids(self) -> None:
        self.assertEqual(len(TROOPS), 29)
        self.assertIn("archer", TROOPS)
        self.assertNotIn("archers", TROOPS)
        self.assertEqual(sum(1 for t in TROOPS.values() if t.quest_unlock), 5)

        # Royal Ghost verified 3-elixir cost & base_power=14.9
        self.assertEqual(TROOPS["royal_ghost"].cost, 3)
        self.assertAlmostEqual(TROOPS["royal_ghost"].base_power, 14.9)
        self.assertEqual(TROOPS["royal_ghost"].origin, "undead")
        self.assertEqual(TROOPS["royal_ghost"].role_trait, "assassin")
        self.assertEqual(TROOPS["royal_ghost"].position_role, "flank_assassin")

        self.assertEqual(len(TRAITS), 12)
        for origin in ("clan", "noble", "goblin", "undead", "forest", "ace"):
            self.assertIn(origin, TRAITS)
        for role_trait in ("warrior", "tank", "ranger", "superstar", "assassin", "blaster"):
            self.assertIn(role_trait, TRAITS)

        self.assertEqual(len(ITEMS), 28)  # 15 equipment + 12 emblems + unknown_item
        self.assertIn("unknown_item", ITEMS)
        self.assertIn("lumberjacks_jar", ITEMS)
        self.assertIn("legendary_lance", ITEMS)
        self.assertEqual(get_item("legendary_lance").item_id, "legendary_lance")
        self.assertEqual(ITEMS["legendary_lance"].preferred_roles, ("front_tank", "front_bruiser"))
        self.assertAlmostEqual(ITEMS["legendary_lance"].power_bonus, 9.5)
        self.assertIn("ace_emblem", ITEMS)

        for req_quest in ("steady_income", "extra_elixir", "random_recruit", "team_size", "merge_elixir"):
            self.assertIn(req_quest, QUEST_REWARDS)

        # sell_refund verification (cost * 2**(stars - 1) - 1)
        self.assertEqual(sell_refund("knight", 1), 1)   # cost 2, 1* -> 1
        self.assertEqual(sell_refund("knight", 2), 3)   # cost 2, 2* -> 3
        self.assertEqual(sell_refund("royal_ghost", 1), 2)  # cost 3, 1* -> 2
        self.assertEqual(sell_refund("giant", 1), 3)    # cost 4, 1* -> 3
        self.assertEqual(sell_refund("giant", 3), 15)   # cost 4, 3* -> 15
        self.assertEqual(sell_refund("archer_queen", 4), 39)  # cost 5, 4* -> 39

    def test_data_safe_fallbacks_never_raise_keyerror(self) -> None:
        for bad in ("unknown", "nonexistent_troop", "", None):
            troop = get_troop(bad)
            self.assertEqual(troop.troop_id, "unknown")
            self.assertGreaterEqual(troop.cost, 2)
            self.assertEqual(sell_refund(bad, 1), 1)
            self.assertEqual(sell_refund(bad, 2), 3)
            self.assertEqual(sell_refund(bad, None), 1)
            self.assertEqual(sell_refund(bad, 0), 0)
            self.assertEqual(sell_refund(bad, -2), 0)
            self.assertEqual(sell_refund(bad, 9), 15)  # clamped to 4*

            self.assertIsNone(get_trait(bad))
            self.assertEqual(get_item(bad).item_id, "unknown_item")
            self.assertEqual(get_quest_reward(bad).reward_id, "unknown_quest")
            self.assertEqual(
                get_quest_reward(bad, raw_label="3-Star", stars=3).reward_id,
                "unknown_quest",
            )

    def test_season12_board_modifiers_and_quest_rewards_catalog(self) -> None:
        self.assertEqual(BOARD_MODIFIER_IDS, frozenset({"elixir_collector", "trait_dummy"}))
        self.assertTrue(is_board_modifier("elixir_collector"))
        self.assertTrue(is_board_modifier("Elixir Collector"))
        self.assertTrue(is_board_modifier("trait_dummy"))
        self.assertFalse(is_board_modifier("knight"))
        self.assertFalse(is_board_modifier(None))

        # Canonical TROOPS/ITEMS/TRAITS sizes remain strictly unchanged
        self.assertEqual(len(TROOPS), 29)
        self.assertEqual(len(ITEMS), 28)
        self.assertEqual(len(TRAITS), 12)
        for mod_id in BOARD_MODIFIER_IDS:
            self.assertNotIn(mod_id, TROOPS)
            self.assertNotIn(mod_id, ITEMS)

        snake_re = re.compile(r"^[a-z][a-z0-9_]*$")
        for key in QUEST_REWARDS:
            self.assertRegex(key, snake_re)

        for quest_id in ("trait_dummy", "merge_more", "legendary_lance"):
            self.assertIn(quest_id, QUEST_REWARDS)
        self.assertEqual(QUEST_REWARDS["legendary_lance"].category, "equipment")
        self.assertEqual(QUEST_REWARDS["legendary_lance"].granted_item_id, "legendary_lance")
        self.assertEqual(QUEST_REWARDS["trait_dummy"].category, "modifier")
        self.assertEqual(QUEST_REWARDS["merge_more"].category, "economy")

        # All 29 bare troops and 29*3 star-tiered variants registered with monotonic scores
        for tid in TROOPS:
            self.assertIn(tid, QUEST_REWARDS)
            self.assertEqual(QUEST_REWARDS[tid].granted_troop_id, tid)
            self.assertEqual(QUEST_REWARDS[tid].granted_stars, 1)
            q1 = QUEST_REWARDS[f"{tid}_1star"]
            q2 = QUEST_REWARDS[f"{tid}_2star"]
            q3 = QUEST_REWARDS[f"{tid}_3star"]
            self.assertEqual(q1.granted_troop_id, tid)
            self.assertEqual(q2.granted_troop_id, tid)
            self.assertEqual(q3.granted_troop_id, tid)
            self.assertEqual(q1.granted_stars, 1)
            self.assertEqual(q2.granted_stars, 2)
            self.assertEqual(q3.granted_stars, 3)
            self.assertLess(q1.mid_score, q2.mid_score)
            self.assertLess(q2.mid_score, q3.mid_score)

        # Star-tiered lookup via suffix, raw_label, and explicit stars override
        self.assertEqual(get_quest_reward("giant").reward_id, "giant")
        self.assertEqual(get_quest_reward("giant").granted_stars, 1)
        self.assertEqual(get_quest_reward("giant_2star").reward_id, "giant_2star")
        self.assertEqual(get_quest_reward("giant_3_star").reward_id, "giant_3star")
        self.assertEqual(
            get_quest_reward("giant", raw_label="Get a 3-Star copy of this troop").reward_id,
            "giant_3star",
        )
        self.assertEqual(get_quest_reward("knight", raw_label="Knight 2★").reward_id, "knight_2star")
        self.assertEqual(get_quest_reward("knight", stars=3).reward_id, "knight_3star")
        self.assertEqual(get_quest_reward("knight_2star", stars=3).reward_id, "knight_3star")


class RoyaleKingBrainTests(unittest.TestCase):
    def setUp(self) -> None:
        self.brain = RoyaleKingBrain()

    def test_priority_0_screen_hygiene_ordering(self) -> None:
        state = MatchShadowState()
        obs_all = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            scouting_back_visible=True,
            quest_options=(QuestOption(0, "steady_income"), QuestOption(1, "extra_elixir")),
            unit_popup_open=True,
            damage_panel_open=True,
        )
        self.assertEqual(self.brain.choose_action(obs_all, state).kind, ActionKind.RETURN_FROM_SCOUT)

        obs_quest = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            quest_options=(QuestOption(0, "steady_income"), QuestOption(1, "extra_elixir")),
            unit_popup_open=True,
            damage_panel_open=True,
        )
        act_quest = self.brain.choose_action(obs_quest, state)
        self.assertEqual(act_quest.kind, ActionKind.CHOOSE_QUEST)
        assert_action_payload_complete(self, act_quest)

        obs_popup = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            unit_popup_open=True,
            damage_panel_open=True,
        )
        self.assertEqual(self.brain.choose_action(obs_popup, state).kind, ActionKind.CLOSE_UNIT_POPUP)

        obs_dmg = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            damage_panel_open=True,
        )
        self.assertEqual(self.brain.choose_action(obs_dmg, state).kind, ActionKind.CLOSE_DAMAGE_PANEL)

    def test_quest_early_steady_income_vs_critical_hp_extra_elixir(self) -> None:
        state = MatchShadowState(round_number=1, player_hp=7)
        options = (
            QuestOption(0, "steady_income", "Steady Income"),
            QuestOption(1, "extra_elixir", "Extra Elixir"),
        )
        obs_r1 = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=1,
            player_hp=7,
            quest_options=options,
        )
        act_r1 = self.brain.choose_action(obs_r1, state)
        self.assertEqual(act_r1.kind, ActionKind.CHOOSE_QUEST)
        self.assertEqual(act_r1.quest_index, 0)  # steady_income

        obs_crit = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=5,
            player_hp=1,
            quest_options=options,
        )
        act_crit = self.brain.choose_action(obs_crit, state)
        self.assertEqual(act_crit.kind, ActionKind.CHOOSE_QUEST)
        self.assertEqual(act_crit.quest_index, 1)  # extra_elixir

    def test_quest_ace_emblem_vs_random_recruit_at_4_ace(self) -> None:
        state = MatchShadowState(
            round_number=5,
            player_hp=4,
            team_cap=5,
            board={
                HexCoord(0, 1): OwnedUnit("mega_knight", 2),
                HexCoord(0, 2): OwnedUnit("pekka", 2),
                HexCoord(0, 3): OwnedUnit("dark_prince", 1),
                HexCoord(1, 4): OwnedUnit("mini_pekka", 1),
                HexCoord(3, 0): OwnedUnit("archer_queen", 2),
            },
        )
        obs = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=5,
            player_hp=4,
            quest_options=(
                QuestOption(0, "random_recruit", "Random Recruit"),
                QuestOption(1, "ace_emblem", "Ace Emblem"),
            ),
        )
        action = self.brain.choose_action(obs, state)
        self.assertEqual(action.kind, ActionKind.CHOOSE_QUEST)
        self.assertEqual(action.quest_index, 1)

    def test_quest_unknown_reward_fallback(self) -> None:
        state = MatchShadowState(round_number=3, player_hp=5)
        obs = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            quest_options=(
                QuestOption(0, None, "Unrecognized", confidence=0.0),
                QuestOption(1, "ace_emblem", "Ace Emblem", confidence=0.92),
            ),
        )
        # First two low-confidence unknown_quest polls wait for fade-in, then select known option
        self.assertEqual(self.brain.choose_action(obs, state).kind, ActionKind.WAIT)
        self.assertEqual(self.brain.choose_action(obs, state).kind, ActionKind.WAIT)
        action = self.brain.choose_action(obs, state)
        self.assertEqual(action.kind, ActionKind.CHOOSE_QUEST)
        self.assertEqual(action.quest_index, 1)

    def test_evaluate_board_stars_traits_emblems_roles_and_unknown(self) -> None:
        one_star = {HexCoord(3, 0): OwnedUnit("archer", 1)}
        two_star = {HexCoord(3, 0): OwnedUnit("archer", 2)}
        three_star = {HexCoord(3, 0): OwnedUnit("archer", 3)}
        self.assertLess(self.brain.evaluate_board(one_star), self.brain.evaluate_board(two_star))
        self.assertLess(self.brain.evaluate_board(two_star), self.brain.evaluate_board(three_star))

        # Two unique Ace units > duplicate same-unit pair on board
        unique_ace = {
            HexCoord(0, 1): OwnedUnit("mega_knight", 1),
            HexCoord(3, 0): OwnedUnit("executioner", 1),
        }
        dup_ace = {
            HexCoord(0, 1): OwnedUnit("mega_knight", 1),
            HexCoord(0, 2): OwnedUnit("mega_knight", 1),
        }
        self.assertGreater(self.brain.evaluate_board(unique_ace), self.brain.evaluate_board(dup_ace))

        # Non-redundant emblem beats redundant emblem on an Ace unit
        good_emblem = {
            HexCoord(0, 1): OwnedUnit("mega_knight", 1),
            HexCoord(3, 0): OwnedUnit("archer_queen", 2, item_id="ace_emblem"),
        }
        redundant_emblem = {
            HexCoord(0, 1): OwnedUnit("mega_knight", 1, item_id="ace_emblem"),
            HexCoord(3, 0): OwnedUnit("archer_queen", 2),
        }
        self.assertGreater(self.brain.evaluate_board(good_emblem), self.brain.evaluate_board(redundant_emblem))

        # Safe scoring on unknown unit and unknown item
        unknown_board = {
            HexCoord(0, 2): OwnedUnit("unknown", 2, item_id="unknown_item"),
            HexCoord(3, 0): OwnedUnit("unknown", 1, item_id=None),
        }
        score = self.brain.evaluate_board(unknown_board)
        self.assertGreater(score, 0.0)

    def test_priority_1_combinatorial_deploy_and_swap_payloads(self) -> None:
        # Under-cap: deploy bench unit
        state_under = MatchShadowState(
            team_cap=2,
            board={HexCoord(0, 2): OwnedUnit("knight", 1)},
            bench=[OwnedUnit("archer", 2), None, None, None, None],
        )
        obs_under = ScreenObservation(mode=ScreenMode.DEPLOY, team_cap=2, elixir=0)
        act_under = self.brain.choose_action(obs_under, state_under)
        self.assertEqual(act_under.kind, ActionKind.BENCH_TO_BOARD)
        self.assertEqual(act_under.bench_slot, 0)
        assert_action_payload_complete(self, act_under)

        # At-cap: swap stronger 2* bench unit for weaker 1* board unit
        state_at = MatchShadowState(
            team_cap=2,
            board={
                HexCoord(0, 2): OwnedUnit("knight", 1),
                HexCoord(3, 0): OwnedUnit("bomber", 1),
            },
            bench=[OwnedUnit("archer", 2), None, None, None, None],
        )
        act_swap = self.brain.choose_action(obs_under, state_at)
        self.assertEqual(act_swap.kind, ActionKind.BENCH_TO_BOARD)
        self.assertEqual(act_swap.bench_slot, 0)
        self.assertEqual(act_swap.target_hex, HexCoord(3, 0))
        assert_action_payload_complete(self, act_swap)

        # Over-cap: move excess unit back to bench
        state_over = MatchShadowState(
            team_cap=2,
            board={
                HexCoord(0, 2): OwnedUnit("giant", 2),
                HexCoord(3, 0): OwnedUnit("archer_queen", 2),
                HexCoord(3, 4): OwnedUnit("bomber", 1),
            },
            bench=[None] * BENCH_SIZE,
        )
        act_over = self.brain.choose_action(obs_under, state_over)
        self.assertEqual(act_over.kind, ActionKind.BOARD_TO_BENCH)
        self.assertEqual(act_over.source_hex, HexCoord(3, 4))
        self.assertEqual(act_over.bench_slot, 0)
        assert_action_payload_complete(self, act_over)

    def test_priority_1_prefers_obs_team_cap_over_stale_state_cap(self) -> None:
        state = MatchShadowState(
            team_cap=2,  # stale default
            board={
                HexCoord(0, 2): OwnedUnit("knight", 1),
                HexCoord(3, 0): OwnedUnit("archer", 1),
            },
            bench=[OwnedUnit("musketeer", 1), None, None, None, None],
        )
        obs = ScreenObservation(mode=ScreenMode.DEPLOY, team_cap=3, elixir=0)
        action = self.brain.choose_action(obs, state)
        self.assertEqual(action.kind, ActionKind.BENCH_TO_BOARD)
        self.assertEqual(action.bench_slot, 0)
        assert_action_payload_complete(self, action)

    def test_priority_1_anti_oscillation_on_identical_units(self) -> None:
        state = MatchShadowState(
            team_cap=2,
            board={
                HexCoord(0, 2): OwnedUnit("knight", 1),
                HexCoord(3, 0): OwnedUnit("archer", 1),
            },
            bench=[OwnedUnit("archer", 1), None, None, None, None],
        )
        obs = ScreenObservation(mode=ScreenMode.DEPLOY, team_cap=2, elixir=0)
        action = self.brain.choose_action(obs, state)
        self.assertEqual(action.kind, ActionKind.WAIT)

    def test_priority_2_round_5_liquidation_lookahead_video_case(self) -> None:
        # Round 5 video case: 1 HP, 2 elixir, 5/6 Ace on board incl. Mini P.E.K.K.A 1*,
        # Giant 1* (cost 4 -> refund 3) and Knight 1* (cost 2 -> refund 1) on bench,
        # Mini P.E.K.K.A (cost 4) in shop -> must SELL_BENCH Giant first, then BUY_SHOP Mini P.E.K.K.A.
        state = MatchShadowState(
            round_number=5,
            player_hp=1,
            team_cap=6,
            board={
                HexCoord(0, 1): OwnedUnit("mega_knight", 2),
                HexCoord(0, 2): OwnedUnit("pekka", 2),
                HexCoord(0, 3): OwnedUnit("dark_prince", 1),
                HexCoord(0, 4): OwnedUnit("mini_pekka", 1),
                HexCoord(3, 0): OwnedUnit("archer_queen", 2, item_id="ace_emblem"),
                HexCoord(3, 4): OwnedUnit("executioner", 1),
            },
            bench=[
                OwnedUnit("giant", 1),
                OwnedUnit("knight", 1),
                None,
                None,
                None,
            ],
        )
        shop = (
            ShopOffer(slot=0, troop_id="bomber", cost=2, affordable=True, has_upgrade_arrow=False),
            ShopOffer(slot=1, troop_id="spear_goblin", cost=2, affordable=True, has_upgrade_arrow=False),
            ShopOffer(slot=2, troop_id="mini_pekka", cost=4, affordable=False, has_upgrade_arrow=True),
        )
        obs_sell = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            player_hp=1,
            elixir=2,
            team_cap=6,
            shop=shop,
        )
        act1 = self.brain.choose_action(with_bench(obs_sell, state), state)
        self.assertEqual(act1.kind, ActionKind.SELL_BENCH)
        self.assertEqual(act1.bench_slot, 0)  # Giant (refund 3), NOT Knight (refund 1)
        assert_action_payload_complete(self, act1)

        # Simulate receiving +3 elixir from selling Giant (total 5 elixir)
        state.bench[0] = None
        obs_buy = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            player_hp=1,
            elixir=5,
            team_cap=6,
            shop=(
                shop[0],
                shop[1],
                ShopOffer(slot=2, troop_id="mini_pekka", cost=4, affordable=True, has_upgrade_arrow=True),
            ),
        )
        act2 = self.brain.choose_action(obs_buy, state)
        self.assertEqual(act2.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act2.shop_slot, 2)
        assert_action_payload_complete(self, act2)

    def test_priority_2_early_royale_king_preserves_pairs(self) -> None:
        # Round 1, HP 8, elixir 1: bench holds a pair-partner (archer) for board archer 2*.
        # Shop has a weak off-trait 1* card costing 3. Brain must NOT liquidate the pair.
        state = MatchShadowState(
            round_number=1,
            player_hp=8,
            team_cap=2,
            board={
                HexCoord(0, 2): OwnedUnit("knight", 1),
                HexCoord(3, 0): OwnedUnit("archer", 2),
            },
            bench=[OwnedUnit("archer", 1), None, None, None, None],
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            player_hp=8,
            elixir=1,
            team_cap=2,
            shop=(
                ShopOffer(slot=0, troop_id="goblin_demolisher", cost=3, affordable=False),
                ShopOffer(slot=1),
                ShopOffer(slot=2),
            ),
        )
        action = self.brain.choose_action(obs, state)
        self.assertNotEqual(action.kind, ActionKind.SELL_BENCH)

    def test_priority_2_full_bench_merge_vs_non_merge(self) -> None:
        # Full 5/5 bench with affordable merge offer -> allowed to BUY_SHOP directly
        state = MatchShadowState(
            round_number=4,
            player_hp=6,
            team_cap=4,
            board={
                HexCoord(0, 1): OwnedUnit("mega_knight", 2),
                HexCoord(0, 2): OwnedUnit("pekka", 2),
                HexCoord(0, 3): OwnedUnit("dark_prince", 2),
                HexCoord(3, 4): OwnedUnit("executioner", 1),
            },
            bench=[
                OwnedUnit("mega_knight", 1),
                OwnedUnit("pekka", 1),
                OwnedUnit("dark_prince", 1),
                OwnedUnit("knight", 1),
                OwnedUnit("stab_goblin", 1),
            ],
        )
        obs_merge = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            player_hp=6,
            elixir=5,
            team_cap=4,
            shop=(
                ShopOffer(slot=0, troop_id="executioner", cost=3, affordable=True, has_upgrade_arrow=True),
                ShopOffer(slot=1),
                ShopOffer(slot=2),
            ),
        )
        act_merge = self.brain.choose_action(obs_merge, state)
        self.assertEqual(act_merge.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_merge.shop_slot, 0)

        # Full 5/5 bench with NO merge copy and high-value protected bench -> do not BUY_SHOP directly
        obs_non_merge = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            player_hp=6,
            elixir=5,
            team_cap=4,
            shop=(
                ShopOffer(slot=0, troop_id="bomber", cost=2, affordable=True, has_upgrade_arrow=False),
                ShopOffer(slot=1),
                ShopOffer(slot=2),
            ),
        )
        act_non_merge = self.brain.choose_action(obs_non_merge, state)
        self.assertNotEqual(act_non_merge.kind, ActionKind.BUY_SHOP)

    def test_priority_2_battle_phase_allows_shop_only(self) -> None:
        state = MatchShadowState(
            round_number=3,
            player_hp=6,
            team_cap=3,
            board={
                HexCoord(0, 2): OwnedUnit("knight", 1),
                HexCoord(3, 0): OwnedUnit("archer", 1),
            },
            bench=[OwnedUnit("musketeer", 1), None, None, None, None],
            inventory_item_id="dagger",
        )
        obs = ScreenObservation(
            mode=ScreenMode.BATTLE,
            round_number=3,
            player_hp=6,
            elixir=4,
            team_cap=3,
            shop=(
                ShopOffer(slot=0, troop_id="archer", cost=2, affordable=True, has_upgrade_arrow=True),
                ShopOffer(slot=1),
                ShopOffer(slot=2),
            ),
        )
        action = self.brain.choose_action(obs, state)
        self.assertEqual(action.kind, ActionKind.BUY_SHOP)
        self.assertEqual(action.shop_slot, 0)

        # Without affordable/worthy shop in BATTLE, must WAIT (never drag/equip during battle)
        obs_no_shop = ScreenObservation(mode=ScreenMode.BATTLE, elixir=0, team_cap=3)
        self.assertEqual(self.brain.choose_action(obs_no_shop, state).kind, ActionKind.WAIT)

    def test_priority_3_equip_ace_emblem_on_archer_queen(self) -> None:
        state = MatchShadowState(
            round_number=5,
            team_cap=3,
            board={
                HexCoord(0, 2): OwnedUnit("mega_knight", 2),
                HexCoord(3, 0): OwnedUnit("archer_queen", 2),
                HexCoord(3, 4): OwnedUnit("bomber", 1),
            },
            inventory_item_id="ace_emblem",
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            team_cap=3,
            time_left=10,
            inventory_item_id="ace_emblem",
            has_inventory_item=True,
        )
        action = self.brain.choose_action(obs, state)
        self.assertEqual(action.kind, ActionKind.EQUIP_ITEM)
        self.assertEqual(action.target_hex, HexCoord(3, 0))  # archer_queen 2*, NOT mega_knight
        assert_action_payload_complete(self, action)

    def test_priority_3_equip_unknown_item_fallback(self) -> None:
        state = MatchShadowState(
            team_cap=2,
            board={
                HexCoord(0, 2): OwnedUnit("knight", 1),
                HexCoord(3, 0): OwnedUnit("archer", 2),
            },
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            team_cap=2,
            time_left=8,
            inventory_item_id=None,
            has_inventory_item=True,
        )
        action = self.brain.choose_action(obs, state)
        self.assertEqual(action.kind, ActionKind.EQUIP_ITEM)
        self.assertEqual(action.target_hex, HexCoord(3, 0))  # strongest unequipped unit
        assert_action_payload_complete(self, action)

    def test_priority_3_hex_positioning_noble_cluster_idempotence_and_time_guard(self) -> None:
        # Suboptimal board: tank on row 3, back_carry on row 0, separated Nobles
        state = MatchShadowState(
            team_cap=3,
            board={
                HexCoord(3, 4): OwnedUnit("knight", 1),       # tank misplaced in back
                HexCoord(0, 0): OwnedUnit("musketeer", 1),    # carry misplaced in front
                HexCoord(3, 0): OwnedUnit("princess", 1),     # noble carry far from musketeer
            },
        )
        # Guard: time_left < 4 skips Priority 3
        obs_late = ScreenObservation(mode=ScreenMode.DEPLOY, team_cap=3, time_left=3)
        self.assertEqual(self.brain.choose_action(obs_late, state).kind, ActionKind.WAIT)

        # With enough time, brain moves units toward optimal hexes and terminates cleanly in WAIT
        obs_ok = ScreenObservation(mode=ScreenMode.DEPLOY, team_cap=3, time_left=12)
        moves = 0
        for _ in range(10):
            act = self.brain.choose_action(obs_ok, state)
            assert_action_payload_complete(self, act)
            if act.kind == ActionKind.WAIT:
                break
            self.assertEqual(act.kind, ActionKind.MOVE_ON_BOARD)
            src, dst = act.source_hex, act.target_hex
            if dst in state.board:
                state.board[src], state.board[dst] = state.board[dst], state.board[src]
            else:
                state.board[dst] = state.board.pop(src)
            moves += 1

        self.assertGreater(moves, 0)
        # Idempotent once optimal
        self.assertEqual(self.brain.choose_action(obs_ok, state).kind, ActionKind.WAIT)

        # Verify tank ended in frontline (row 0) and carries in backline (row 3)
        knight_hex = next(c for c, u in state.board.items() if u.troop_id == "knight")
        princess_hex = next(c for c, u in state.board.items() if u.troop_id == "princess")
        musketeer_hex = next(c for c, u in state.board.items() if u.troop_id == "musketeer")
        self.assertEqual(knight_hex.row, 0)
        self.assertEqual(princess_hex.row, 3)
        self.assertEqual(musketeer_hex.row, 3)
        # Season 12 Noble has no adjacency bonus: the two backline carries are no longer pulled
        # together into one splash target.
        self.assertGreaterEqual(abs(princess_hex.col - musketeer_hex.col), 2)

    def test_unknown_shop_card_fallback_and_elixir_none_safety(self) -> None:
        # Two unknown units on board/bench must NOT trigger false auto-merge on unknown non-arrow card;
        # unknown card WITH has_upgrade_arrow=True MUST be bought when affordable (even when elixir is None).
        state = MatchShadowState(
            round_number=3,
            player_hp=6,
            team_cap=2,
            board={
                HexCoord(0, 2): OwnedUnit("unknown", 1),
                HexCoord(3, 0): OwnedUnit("unknown", 1),
            },
        )
        obs_no_arrow = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            team_cap=2,
            elixir=None,
            shop=(
                ShopOffer(slot=0, troop_id="unknown", cost=2, affordable=True, has_upgrade_arrow=False),
                ShopOffer(slot=1),
                ShopOffer(slot=2),
            ),
        )
        act_no_arrow = self.brain.choose_action(obs_no_arrow, state)
        self.assertNotEqual(act_no_arrow.kind, ActionKind.BUY_SHOP)

        obs_with_arrow = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            team_cap=2,
            elixir=None,
            shop=(
                ShopOffer(slot=0, troop_id="unknown", cost=4, affordable=True, has_upgrade_arrow=True),
                ShopOffer(slot=1),
                ShopOffer(slot=2),
            ),
        )
        act_with_arrow = self.brain.choose_action(obs_with_arrow, state)
        self.assertEqual(act_with_arrow.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_with_arrow.shop_slot, 0)
        assert_action_payload_complete(self, act_with_arrow)

    def test_combinatorial_latency_and_exact_branch_and_bound(self) -> None:
        # (a1) Verify exact global optimality of branch-and-bound vs brute-force combinations
        state_noble = MatchShadowState(
            round_number=6,
            player_hp=6,
            team_cap=6,
            board={
                HexCoord(0, 1): OwnedUnit("knight", 2),
                HexCoord(0, 2): OwnedUnit("mega_knight", 2),
                HexCoord(1, 1): OwnedUnit("golden_knight", 1),
                HexCoord(3, 0): OwnedUnit("musketeer", 1),
                HexCoord(3, 1): OwnedUnit("princess", 1),
                HexCoord(3, 4): OwnedUnit("archer", 2, item_id="noble_emblem"),
            },
            bench=[
                OwnedUnit("royal_giant", 2),
                OwnedUnit("pekka", 2),
                OwnedUnit("giant", 1),
                OwnedUnit("bomber", 1),
                OwnedUnit("unknown", 2, item_id="ace_emblem"),
            ],
        )
        entries = [
            ("board", coord, unit) for coord, unit in sorted(state_noble.board.items())
        ] + [
            ("bench", idx, unit)
            for idx, unit in enumerate(state_noble.bench)
            if unit is not None
        ]
        bf_best_rank = (-1e9, -1)
        bf_best_eval = -1e9
        for combo in combinations(entries, 6):
            ev = self.brain.evaluate_board(
                self.brain._optimal_board_assignment([e[2] for e in combo]),
                ruler=state_noble.ruler,
            )
            bc = sum(1 for e in combo if e[0] == "board")
            r = (ev + 0.01 * bc, bc)
            if r > bf_best_rank:
                bf_best_rank = r
                bf_best_eval = ev
        _, fast_score = self.brain._find_best_subset(state_noble, 6)
        self.assertAlmostEqual(fast_score, bf_best_eval, places=9)

        # (a2) Verify 11-unit (6+5, cap=6, 3 active offers) DEPLOY & BATTLE latency
        state_11 = MatchShadowState(
            round_number=6,
            player_hp=6,
            team_cap=6,
            board={
                HexCoord(0, 1): OwnedUnit("mega_knight", 2),
                HexCoord(0, 2): OwnedUnit("pekka", 2),
                HexCoord(0, 3): OwnedUnit("dark_prince", 1),
                HexCoord(1, 0): OwnedUnit("mini_pekka", 1),
                HexCoord(3, 0): OwnedUnit("executioner", 1),
                HexCoord(3, 4): OwnedUnit("archer_queen", 2, item_id="ace_emblem"),
            },
            bench=[
                OwnedUnit("knight", 1),
                OwnedUnit("bomber", 1),
                OwnedUnit("spear_goblin", 1),
                OwnedUnit("firecracker", 1),
                OwnedUnit("stab_goblin", 1),
            ],
        )
        shop3 = (
            ShopOffer(slot=0, troop_id="giant", cost=4, affordable=True, has_upgrade_arrow=False),
            ShopOffer(slot=1, troop_id="princess", cost=4, affordable=True, has_upgrade_arrow=False),
            ShopOffer(slot=2, troop_id="royal_ghost", cost=4, affordable=True, has_upgrade_arrow=False),
        )
        for mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE):
            obs = ScreenObservation(
                mode=mode,
                round_number=6,
                player_hp=6,
                elixir=6,
                team_cap=6,
                shop=shop3,
            )
            durations_ms: list[float] = []
            for _ in range(15):
                t0 = time.perf_counter()
                act = self.brain.choose_action(obs, state_11)
                durations_ms.append((time.perf_counter() - t0) * 1000.0)
                assert_action_payload_complete(self, act)
            mean_ms = sum(durations_ms) / len(durations_ms)
            self.assertLess(mean_ms, 80.0, f"{mode} mean latency too high: {mean_ms:.2f}ms")
            self.assertLess(max(durations_ms), 100.0, f"{mode} max latency too high: {max(durations_ms):.2f}ms")

    def test_full_bench_non_merge_buy_simulation_preserves_candidate_delta(self) -> None:
        # Full 5/5 bench must not truncate the newly simulated shop purchase before _find_best_subset
        board = {
            HexCoord(0, 2): OwnedUnit("knight", 1),
            HexCoord(3, 0): OwnedUnit("archer", 1),
        }
        bench_4 = [
            OwnedUnit("bomber", 1),
            OwnedUnit("spear_goblin", 1),
            OwnedUnit("stab_goblin", 1),
            OwnedUnit("barbarian", 1),
            None,
        ]
        bench_5 = [
            OwnedUnit("bomber", 1),
            OwnedUnit("spear_goblin", 1),
            OwnedUnit("stab_goblin", 1),
            OwnedUnit("barbarian", 1),
            OwnedUnit("firecracker", 1),
        ]
        state_4 = MatchShadowState(round_number=2, player_hp=8, team_cap=2, board=board, bench=bench_4)
        state_5 = MatchShadowState(round_number=2, player_hp=8, team_cap=2, board=board, bench=bench_5)
        _, cur_4 = self.brain._find_best_subset(state_4, 2)
        _, cur_5 = self.brain._find_best_subset(state_5, 2)

        giant_offer = ShopOffer(slot=0, troop_id="giant", cost=4, affordable=True, has_upgrade_arrow=False)
        ghost_offer = ShopOffer(slot=1, troop_id="royal_ghost", cost=4, affordable=True, has_upgrade_arrow=False)

        val_giant_4, merge_4 = self.brain._simulate_buy_value(
            giant_offer, state_4, effective_cap=2, current_best_score=cur_4
        )
        val_giant_5, merge_5 = self.brain._simulate_buy_value(
            giant_offer, state_5, effective_cap=2, current_best_score=cur_5
        )
        val_ghost_5, _ = self.brain._simulate_buy_value(
            ghost_offer, state_5, effective_cap=2, current_best_score=cur_5
        )
        self.assertFalse(merge_4)
        self.assertFalse(merge_5)
        self.assertAlmostEqual(val_giant_5, val_giant_4, places=6)
        self.assertGreater(val_giant_5, val_ghost_5)

    def test_unrecognized_troop_id_does_not_auto_merge_without_arrow(self) -> None:
        state = MatchShadowState(
            round_number=3,
            player_hp=6,
            team_cap=2,
            board={
                HexCoord(0, 2): OwnedUnit("future_troop_s13", 1),
                HexCoord(3, 0): OwnedUnit("future_troop_s13", 1),
            },
        )
        obs_no_arrow = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            team_cap=2,
            elixir=4,
            shop=(
                ShopOffer(slot=0, troop_id="future_troop_s13", cost=2, affordable=True, has_upgrade_arrow=False),
                ShopOffer(slot=1),
                ShopOffer(slot=2),
            ),
        )
        act_no_arrow = self.brain.choose_action(obs_no_arrow, state)
        self.assertNotEqual(act_no_arrow.kind, ActionKind.BUY_SHOP)

        obs_with_arrow = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            team_cap=2,
            elixir=4,
            shop=(
                ShopOffer(slot=0, troop_id="future_troop_s13", cost=2, affordable=True, has_upgrade_arrow=True),
                ShopOffer(slot=1),
                ShopOffer(slot=2),
            ),
        )
        act_with_arrow = self.brain.choose_action(obs_with_arrow, state)
        self.assertEqual(act_with_arrow.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_with_arrow.shop_slot, 0)
        self.assertIn("merge", act_with_arrow.reason.lower())
        assert_action_payload_complete(self, act_with_arrow)

    def test_liquidation_lookahead_does_not_sell_merge_partner_for_3_star_cascade(self) -> None:
        # Holding 2* goblin_demolisher on board + two 1* copies on bench (slots 0, 1; refund=2 each)
        # plus off-trait 1* ballast (slots 2, 3; refund=1 each). Deficit is 2 elixir.
        # Liquidation must multi-sell off-trait ballast (slots 2 or 3) instead of selling a 1* goblin_demolisher.
        state = MatchShadowState(
            round_number=5,
            player_hp=3,
            team_cap=3,
            board={
                HexCoord(0, 1): OwnedUnit("goblin_demolisher", 2),
                HexCoord(0, 2): OwnedUnit("knight", 2),
                HexCoord(3, 0): OwnedUnit("archer", 2),
            },
            bench=[
                OwnedUnit("goblin_demolisher", 1),
                OwnedUnit("goblin_demolisher", 1),
                OwnedUnit("bomber", 1),
                OwnedUnit("firecracker", 1),
                None,
            ],
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            player_hp=3,
            elixir=1,
            team_cap=3,
            shop=(
                ShopOffer(slot=0, troop_id="goblin_demolisher", cost=3, affordable=False, has_upgrade_arrow=True),
                ShopOffer(slot=1),
                ShopOffer(slot=2),
            ),
        )
        action = self.brain.choose_action(with_bench(obs, state), state)
        self.assertEqual(action.kind, ActionKind.SELL_BENCH)
        self.assertIn(action.bench_slot, (2, 3))
        assert_action_payload_complete(self, action)

    def test_all_noble_8_plus_5_cap_7_latency_and_exactness(self) -> None:
        state = MatchShadowState(
            round_number=7,
            player_hp=6,
            team_cap=7,
            board={
                HexCoord(0, 1): OwnedUnit("knight", 2),
                HexCoord(0, 2): OwnedUnit("golden_knight", 1),
                HexCoord(0, 3): OwnedUnit("giant", 1, item_id="noble_emblem"),
                HexCoord(0, 4): OwnedUnit("valkyrie", 2, item_id="noble_emblem"),
                HexCoord(3, 0): OwnedUnit("musketeer", 2),
                HexCoord(3, 1): OwnedUnit("princess", 1),
                HexCoord(3, 2): OwnedUnit("royal_giant", 1),
                HexCoord(3, 4): OwnedUnit("archer", 2, item_id="noble_emblem"),
            },
            bench=[
                OwnedUnit("pekka", 2, item_id="noble_emblem"),
                OwnedUnit("mega_knight", 1, item_id="noble_emblem"),
                OwnedUnit("archer_queen", 1, item_id="noble_emblem"),
                OwnedUnit("royal_ghost", 1, item_id="noble_emblem"),
                OwnedUnit("bandit", 1, item_id="noble_emblem"),
            ],
        )
        entries = [
            ("board", coord, unit) for coord, unit in sorted(state.board.items())
        ] + [
            ("bench", idx, unit)
            for idx, unit in enumerate(state.bench)
            if unit is not None
        ]
        bf_best_rank = (-1e9, -1)
        bf_best_eval = -1e9
        for combo in combinations(entries, 7):
            ev = self.brain.evaluate_board(
                self.brain._optimal_board_assignment([e[2] for e in combo]),
                ruler=state.ruler,
            )
            bc = sum(1 for e in combo if e[0] == "board")
            rk = (round(ev + 0.01 * bc, 9), bc)
            if rk > bf_best_rank:
                bf_best_rank = rk
                bf_best_eval = ev
        _, fast_eval = self.brain._find_best_subset(state, 7)
        self.assertAlmostEqual(fast_eval, bf_best_eval, places=9)

        shop = (
            ShopOffer(slot=0, troop_id="bomber", cost=2, affordable=True, has_upgrade_arrow=False),
            ShopOffer(slot=1, troop_id="knight", cost=2, affordable=True, has_upgrade_arrow=True),
            ShopOffer(slot=2, troop_id="princess", cost=4, affordable=True, has_upgrade_arrow=True),
        )
        for mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE):
            obs = ScreenObservation(
                mode=mode,
                round_number=7,
                player_hp=6,
                elixir=6,
                team_cap=7,
                shop=shop,
            )
            self.brain.choose_action(obs, state)  # warmup
            durations_ms: list[float] = []
            for _ in range(15):
                t0 = time.perf_counter()
                act = self.brain.choose_action(obs, state)
                durations_ms.append((time.perf_counter() - t0) * 1000.0)
                assert_action_payload_complete(self, act)
            mean_ms = sum(durations_ms) / len(durations_ms)
            max_ms = max(durations_ms)
            self.assertLess(mean_ms, 35.0, f"{mode} All-Noble mean too high: {mean_ms:.2f}ms")
            self.assertLess(max_ms, 50.0, f"{mode} All-Noble max too high: {max_ms:.2f}ms")

    def test_8_plus_5_cap_7_clan_ace_and_over_cap_latency(self) -> None:
        state_full = MatchShadowState(
            round_number=7,
            player_hp=6,
            team_cap=7,
            board={
                HexCoord(0, 1): OwnedUnit("mega_knight", 2),
                HexCoord(0, 2): OwnedUnit("pekka", 2),
                HexCoord(0, 3): OwnedUnit("giant", 2),
                HexCoord(0, 4): OwnedUnit("valkyrie", 2),
                HexCoord(1, 0): OwnedUnit("dark_prince", 1),
                HexCoord(1, 4): OwnedUnit("mini_pekka", 1),
                HexCoord(3, 0): OwnedUnit("archer_queen", 2, item_id="ace_emblem"),
                HexCoord(3, 4): OwnedUnit("executioner", 1),
            },
            bench=[
                OwnedUnit("barbarian", 1),
                OwnedUnit("archer", 1),
                OwnedUnit("bomber", 1),
                OwnedUnit("stab_goblin", 1),
                OwnedUnit("firecracker", 1),
            ],
        )
        shop = (
            ShopOffer(slot=0, troop_id="knight", cost=2, affordable=True, has_upgrade_arrow=False),
            ShopOffer(slot=1, troop_id="princess", cost=4, affordable=True, has_upgrade_arrow=False),
            ShopOffer(slot=2, troop_id="royal_ghost", cost=4, affordable=True, has_upgrade_arrow=False),
        )
        for mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE):
            obs = ScreenObservation(
                mode=mode,
                round_number=7,
                player_hp=6,
                elixir=6,
                team_cap=7,
                shop=shop,
            )
            self.brain.choose_action(obs, state_full)  # warmup
            durations_ms: list[float] = []
            for _ in range(15):
                t0 = time.perf_counter()
                act = self.brain.choose_action(obs, state_full)
                durations_ms.append((time.perf_counter() - t0) * 1000.0)
                assert_action_payload_complete(self, act)
            mean_ms = sum(durations_ms) / len(durations_ms)
            max_ms = max(durations_ms)
            self.assertLess(mean_ms, 30.0, f"{mode} Clan/Ace mean too high: {mean_ms:.2f}ms")
            self.assertLess(max_ms, 50.0, f"{mode} Clan/Ace max too high: {max_ms:.2f}ms")

        # Over-cap with 4/5 bench must bench an excess unit with complete payload
        state_over = MatchShadowState(
            round_number=7,
            player_hp=6,
            team_cap=7,
            board=dict(state_full.board),
            bench=list(state_full.bench[:4]) + [None],
        )
        obs_over = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=7,
            player_hp=6,
            elixir=6,
            team_cap=7,
            shop=shop,
        )
        act_over = self.brain.choose_action(obs_over, state_over)
        self.assertEqual(act_over.kind, ActionKind.BOARD_TO_BENCH)
        assert_action_payload_complete(self, act_over)

    def test_8_plus_5_full_bench_archer_buy_simulation_parity(self) -> None:
        board_8 = {
            HexCoord(0, 1): OwnedUnit("giant", 2),
            HexCoord(0, 2): OwnedUnit("valkyrie", 2),
            HexCoord(0, 3): OwnedUnit("knight", 1),
            HexCoord(0, 4): OwnedUnit("mega_knight", 1),
            HexCoord(1, 0): OwnedUnit("barbarian", 2),
            HexCoord(3, 0): OwnedUnit("musketeer", 2),
            HexCoord(3, 1): OwnedUnit("bomber", 1),
            HexCoord(3, 4): OwnedUnit("firecracker", 1),
        }
        bench_4 = [
            OwnedUnit("royal_giant", 1),
            OwnedUnit("golden_knight", 1),
            OwnedUnit("witch", 1),
            OwnedUnit("skeleton_king", 1),
            None,
        ]
        bench_5 = [
            OwnedUnit("royal_giant", 1),
            OwnedUnit("golden_knight", 1),
            OwnedUnit("witch", 1),
            OwnedUnit("skeleton_king", 1),
            OwnedUnit("boss_bandit", 1),
        ]
        state_4 = MatchShadowState(round_number=7, player_hp=6, team_cap=7, board=dict(board_8), bench=bench_4)
        state_5 = MatchShadowState(round_number=7, player_hp=6, team_cap=7, board=dict(board_8), bench=bench_5)
        _, cur_4 = self.brain._find_best_subset(state_4, 7)
        _, cur_5 = self.brain._find_best_subset(state_5, 7)

        offer = ShopOffer(slot=0, troop_id="archer", cost=2, affordable=True, has_upgrade_arrow=False)
        val_4, m_4 = self.brain._simulate_buy_value(offer, state_4, effective_cap=7, current_best_score=cur_4)
        val_5, m_5 = self.brain._simulate_buy_value(offer, state_5, effective_cap=7, current_best_score=cur_5)

        self.assertFalse(m_4)
        self.assertFalse(m_5)
        # Placement-score ties (no Noble adjacency term since S12) may pick a different but
        # equally good layout: parity within a tenth of a point.
        self.assertAlmostEqual(val_5, val_4, delta=0.2)
        self.assertGreater(val_5, 24.0)

        # Cascade merge check on 8+5 5/5: replace last bench slot with archer 1*
        bench_5_merge = [
            OwnedUnit("royal_giant", 1),
            OwnedUnit("golden_knight", 1),
            OwnedUnit("witch", 1),
            OwnedUnit("skeleton_king", 1),
            OwnedUnit("archer", 1),
        ]
        state_5_merge = MatchShadowState(
            round_number=7, player_hp=6, team_cap=7, board=dict(board_8), bench=bench_5_merge
        )
        _, cur_5_merge = self.brain._find_best_subset(state_5_merge, 7)
        offer_merge = ShopOffer(slot=0, troop_id="archer", cost=2, affordable=True, has_upgrade_arrow=True)
        val_5_merge, m_5_merge = self.brain._simulate_buy_value(
            offer_merge, state_5_merge, effective_cap=7, current_best_score=cur_5_merge
        )
        self.assertTrue(m_5_merge)
        # Verify merged archer 2* score matches direct brute-force post-merge best subset
        post_merge_state = MatchShadowState(
            round_number=7,
            player_hp=6,
            team_cap=7,
            board=dict(board_8),
            bench=bench_5_merge[:4] + [OwnedUnit("archer", 2)],
        )
        _, post_merge_best = self.brain._find_best_subset(post_merge_state, 7)
        self.assertGreater(post_merge_best, cur_5_merge)
        self.assertGreater(val_5_merge, val_5)

    def test_duplicate_troop_with_lower_star_emblem_exactness_and_deploy(self) -> None:
        # Case 1 (cap=6): higher-star archer 2* precedes lower-star archer 1* + ace_emblem
        state_cap6 = MatchShadowState(
            round_number=7,
            player_hp=6,
            team_cap=6,
            board={
                HexCoord(0, 1): OwnedUnit("giant", 3, item_id="ace_emblem"),
                HexCoord(0, 2): OwnedUnit("valkyrie", 3, item_id="ace_emblem"),
                HexCoord(0, 3): OwnedUnit("barbarian", 3, item_id="ranger_emblem"),
                HexCoord(3, 0): OwnedUnit("dart_goblin", 3, item_id="ace_emblem"),
                HexCoord(3, 1): OwnedUnit("magic_archer", 3),
            },
            bench=[
                OwnedUnit("archer", 2),
                OwnedUnit("archer", 1, item_id="ace_emblem"),
                OwnedUnit("royal_giant", 2, item_id="clan_emblem"),
                None,
                None,
            ],
        )
        entries_6 = [
            ("board", c, u) for c, u in sorted(state_cap6.board.items())
        ] + [
            ("bench", i, u) for i, u in enumerate(state_cap6.bench) if u is not None
        ]
        bf_best_eval_6 = -1e9
        bf_best_rank_6 = (-1e9, -1)
        for combo in combinations(entries_6, 6):
            ev = self.brain.evaluate_board(
                self.brain._optimal_board_assignment([e[2] for e in combo]),
                ruler=state_cap6.ruler,
            )
            bc = sum(1 for e in combo if e[0] == "board")
            rk = (round(ev + 0.01 * bc, 9), bc)
            if rk > bf_best_rank_6:
                bf_best_rank_6 = rk
                bf_best_eval_6 = ev
        picked_6, fast_eval_6 = self.brain._find_best_subset(state_cap6, 6)
        self.assertAlmostEqual(fast_eval_6, bf_best_eval_6, places=9)
        self.assertTrue(
            any(e[0] == "bench" and e[1] == 1 for e in picked_6),
            "Expected lower-star archer 1* + ace_emblem (bench slot 1) to be selected",
        )

        # Case 2 (cap=7): must swap archer 1* + ace_emblem onto board instead of MOVE_ON_BOARD
        state_cap7 = MatchShadowState(
            round_number=7,
            player_hp=6,
            team_cap=7,
            board={
                HexCoord(0, 1): OwnedUnit("giant", 3, item_id="ace_emblem"),
                HexCoord(0, 2): OwnedUnit("valkyrie", 3, item_id="ace_emblem"),
                HexCoord(0, 3): OwnedUnit("barbarian", 3, item_id="ace_emblem"),
                HexCoord(3, 0): OwnedUnit("executioner", 3, item_id="ranger_emblem"),
                HexCoord(3, 1): OwnedUnit("dart_goblin", 3, item_id="ace_emblem"),
                HexCoord(3, 2): OwnedUnit("princess", 2, item_id="clan_emblem"),
                HexCoord(3, 4): OwnedUnit("magic_archer", 3),
            },
            bench=[
                OwnedUnit("archer", 2),
                OwnedUnit("archer", 1, item_id="ace_emblem"),
                None,
                None,
                None,
            ],
        )
        entries_7 = [
            ("board", c, u) for c, u in sorted(state_cap7.board.items())
        ] + [
            ("bench", i, u) for i, u in enumerate(state_cap7.bench) if u is not None
        ]
        bf_best_eval_7 = -1e9
        bf_best_rank_7 = (-1e9, -1)
        for combo in combinations(entries_7, 7):
            ev = self.brain.evaluate_board(
                self.brain._optimal_board_assignment([e[2] for e in combo]),
                ruler=state_cap7.ruler,
            )
            bc = sum(1 for e in combo if e[0] == "board")
            rk = (round(ev + 0.01 * bc, 9), bc)
            if rk > bf_best_rank_7:
                bf_best_rank_7 = rk
                bf_best_eval_7 = ev
        _, fast_eval_7 = self.brain._find_best_subset(state_cap7, 7)
        self.assertAlmostEqual(bf_best_eval_7, 1060.10, places=2)
        self.assertAlmostEqual(fast_eval_7, bf_best_eval_7, places=9)

        obs_7 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=7,
            player_hp=6,
            elixir=0,
            team_cap=7,
            time_left=15,
        )
        action = self.brain.choose_action(obs_7, state_cap7)
        self.assertEqual(action.kind, ActionKind.BENCH_TO_BOARD)
        self.assertEqual(action.bench_slot, 1)
        self.assertEqual(action.target_hex, HexCoord(3, 2))
        assert_action_payload_complete(self, action)

    def test_quest_r5_ace_emblem_and_team_size_with_inferred_round(self) -> None:
        state = MatchShadowState(round_number=4, player_hp=1, team_cap=5)
        obs_q2 = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=None,
            player_hp=1,
            quest_options=(
                QuestOption(0, "random_recruit", "Random Recruit", confidence=0.995),
                QuestOption(1, "ace_emblem", "Ace Emblem", confidence=0.95),
            ),
        )
        act_q2 = self.brain.choose_action(obs_q2, state)
        self.assertEqual(act_q2.kind, ActionKind.CHOOSE_QUEST)
        self.assertEqual(act_q2.quest_index, 1)

        obs_ruler = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=None,
            player_hp=1,
            quest_options=(
                QuestOption(0, "team_size", "Allied Advance"),
                QuestOption(1, "pekka", "P.E.K.K.A"),
            ),
        )
        act_ruler = self.brain.choose_action(obs_ruler, state)
        self.assertEqual(act_ruler.kind, ActionKind.CHOOSE_QUEST)
        self.assertEqual(act_ruler.quest_index, 0)

    def test_T5_noisy_unknown_item_preserves_known_state_emblem(self) -> None:
        state = MatchShadowState(
            round_number=5,
            team_cap=2,
            board={
                HexCoord(0, 2): OwnedUnit("mega_knight", 2),
                HexCoord(3, 0): OwnedUnit("archer_queen", 1),
            },
            inventory_item_id="ace_emblem",
        )
        for noisy_obs_id in ("unknown_item", "unknown", None):
            obs = ScreenObservation(
                mode=ScreenMode.DEPLOY,
                team_cap=2,
                time_left=10,
                inventory_item_id=noisy_obs_id,
                has_inventory_item=True,
            )
            action = self.brain.choose_action(obs, state)
            self.assertEqual(action.kind, ActionKind.EQUIP_ITEM)
            self.assertEqual(
                action.target_hex,
                HexCoord(3, 0),
                f"Expected archer_queen (non-Ace) for obs.inventory_item_id={noisy_obs_id!r}, got {action}",
            )
            assert_action_payload_complete(self, action)

        # Fallback when neither state nor obs knows the item -> strongest unequipped unit
        state_unknown = MatchShadowState(
            round_number=5,
            team_cap=2,
            board={
                HexCoord(0, 2): OwnedUnit("mega_knight", 2),
                HexCoord(3, 0): OwnedUnit("archer_queen", 1),
            },
            inventory_item_id=None,
        )
        obs_unknown = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            team_cap=2,
            time_left=10,
            inventory_item_id="unknown_item",
            has_inventory_item=True,
        )
        act_fallback = self.brain.choose_action(obs_unknown, state_unknown)
        self.assertEqual(act_fallback.kind, ActionKind.EQUIP_ITEM)
        self.assertEqual(act_fallback.target_hex, HexCoord(0, 2))
        assert_action_payload_complete(self, act_fallback)

    def test_T5_brute_force_fuzz_branch_and_bound_and_payload_invariants(self) -> None:
        import random

        rng = random.Random(20261206)
        troop_pool = list(TROOPS.keys()) + ["unknown"]
        item_pool = [None, "lumberjacks_jar", "ace_emblem", "noble_emblem", "unknown_item"]
        all_hexes = [HexCoord(r, c) for r in range(4) for c in range(5)]

        # Fuzz _find_best_subset against brute-force combinations on 35 random/adversarial boards
        for _ in range(35):
            cap = rng.randint(1, 6)
            n_board = rng.randint(0, min(8, cap + 2))
            n_bench = rng.randint(0, 5)
            chosen_hexes = rng.sample(all_hexes, n_board)
            board = {
                hx: OwnedUnit(rng.choice(troop_pool), rng.randint(1, 3), rng.choice(item_pool))
                for hx in chosen_hexes
            }
            bench = [
                OwnedUnit(rng.choice(troop_pool), rng.randint(1, 3), rng.choice(item_pool))
                if i < n_bench
                else None
                for i in range(BENCH_SIZE)
            ]
            state = MatchShadowState(round_number=rng.randint(1, 7), team_cap=cap, board=board, bench=bench)
            entries = [("board", c, u) for c, u in sorted(board.items())] + [
                ("bench", i, u) for i, u in enumerate(bench) if u is not None
            ]
            if len(entries) <= cap:
                continue
            bf_best_rank = (-1e9, -1)
            bf_best_eval = -1e9
            for combo in combinations(entries, cap):
                ev = self.brain.evaluate_board(
                    self.brain._optimal_board_assignment([e[2] for e in combo]),
                    ruler=state.ruler,
                )
                bc = sum(1 for e in combo if e[0] == "board")
                rk = (round(ev + 0.01 * bc, 9), bc)
                if rk > bf_best_rank:
                    bf_best_rank = rk
                    bf_best_eval = ev
            _, fast_eval = self.brain._find_best_subset(state, cap)
            self.assertAlmostEqual(fast_eval, bf_best_eval, places=9)

        # Fuzz choose_action across 120 extreme / randomized states for payload invariants
        modes = [ScreenMode.DEPLOY, ScreenMode.BATTLE, ScreenMode.QUEST_CHOICE, ScreenMode.UNIT_POPUP, ScreenMode.SCOUTING]
        for _ in range(120):
            cap = rng.choice([1, 2, 4, 6, 12])
            n_board = rng.randint(0, 7)
            chosen_hexes = rng.sample(all_hexes, n_board)
            board = {
                hx: OwnedUnit(rng.choice(troop_pool), rng.choice([0, 1, 2, 3, 4, 99]), rng.choice(item_pool))
                for hx in chosen_hexes
            }
            bench = [
                OwnedUnit(rng.choice(troop_pool), rng.choice([0, 1, 2, 99]), rng.choice(item_pool))
                if rng.random() < 0.6
                else None
                for _ in range(BENCH_SIZE)
            ]
            state = MatchShadowState(
                round_number=rng.randint(1, 8),
                player_hp=rng.randint(1, 10),
                team_cap=cap,
                board=board,
                bench=bench,
                inventory_item_id=rng.choice(item_pool),
            )
            mode = rng.choice(modes)
            obs = ScreenObservation(
                mode=mode,
                round_number=state.round_number,
                time_left=rng.choice([None, 1, 12]),
                elixir=rng.choice([None, 0, 2, 5, 10]),
                player_hp=state.player_hp,
                team_deployed=len(board),
                team_cap=cap,
                damage_panel_open=rng.random() < 0.1,
                scouting_back_visible=(mode == ScreenMode.SCOUTING),
                unit_popup_open=(mode == ScreenMode.UNIT_POPUP),
                inventory_item_id=rng.choice(item_pool),
                has_inventory_item=rng.random() < 0.4,
                shop=tuple(
                    ShopOffer(
                        slot=s,
                        troop_id=rng.choice(troop_pool + [None]),
                        cost=rng.choice([None, 0, 2, 4, 5]),
                        affordable=rng.random() < 0.5,
                        has_upgrade_arrow=rng.random() < 0.3,
                    )
                    for s in range(3)
                ),
                quest_options=(
                    (QuestOption(0, "steady_income"), QuestOption(1, "extra_elixir"))
                    if mode == ScreenMode.QUEST_CHOICE
                    else None
                ),
            )
            act = self.brain.choose_action(obs, state)
            assert_action_payload_complete(self, act)
            if act.kind == ActionKind.MOVE_ON_BOARD:
                self.assertNotEqual(act.source_hex, act.target_hex)

    def test_elixir_none_strict_buy_shop_guard(self) -> None:
        state = MatchShadowState(
            round_number=3,
            player_hp=8,
            team_cap=2,
            board={HexCoord(0, 2): OwnedUnit("knight", 1)},
        )
        blocked_offers = [
            ShopOffer(0, "unknown", cost=2, affordable=True, has_upgrade_arrow=False),
            ShopOffer(0, None, cost=2, affordable=True, has_upgrade_arrow=False),
            ShopOffer(0, "", cost=3, affordable=True, has_upgrade_arrow=False),
            ShopOffer(0, "future_troop_s13", cost=4, affordable=True, has_upgrade_arrow=False),
            ShopOffer(0, "knight", cost=None, affordable=True, has_upgrade_arrow=True),
            ShopOffer(0, "knight", cost=0, affordable=True, has_upgrade_arrow=True),
            ShopOffer(0, "knight", cost=1, affordable=True, has_upgrade_arrow=True),
            ShopOffer(0, "knight", cost=6, affordable=True, has_upgrade_arrow=True),
            ShopOffer(0, "knight", cost=2, affordable=False, has_upgrade_arrow=True),
            ShopOffer(0, "unknown", cost=None, affordable=True, has_upgrade_arrow=True),
        ]
        for mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE):
            for offer in blocked_offers:
                obs = ScreenObservation(
                    mode=mode,
                    round_number=3,
                    team_cap=2,
                    elixir=None,
                    shop=(offer, ShopOffer(1), ShopOffer(2)),
                )
                act = self.brain.choose_action(obs, state)
                self.assertNotEqual(
                    act.kind,
                    ActionKind.BUY_SHOP,
                    f"Unexpected BUY_SHOP for mode={mode}, offer={offer}",
                )

        # Direct _priority_2_shop must also honor obs.elixir is None even if effective_elixir != None
        obs_unknown_none = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            team_cap=2,
            elixir=None,
            shop=(
                ShopOffer(0, "unknown", cost=2, affordable=True, has_upgrade_arrow=False),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        direct_act = self.brain._priority_2_shop(
            obs_unknown_none,
            state,
            effective_cap=2,
            effective_hp=8,
            effective_round=3,
            effective_elixir=5,
            best_subset_unit_ids=set(),
        )
        self.assertIsNone(direct_act)

        # Allowed when obs.elixir is None: known troop with cost in (2,3,4,5) & affordable=True
        obs_known_ok = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            team_cap=2,
            elixir=None,
            shop=(
                ShopOffer(0, "archer", cost=2, affordable=True, has_upgrade_arrow=False),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        act_known = self.brain.choose_action(obs_known_ok, state)
        self.assertEqual(act_known.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_known.shop_slot, 0)

        # Allowed when obs.elixir is None: unknown troop with arrow + cost in (2,3,4,5) + affordable=True
        obs_arrow_ok = ScreenObservation(
            mode=ScreenMode.BATTLE,
            round_number=3,
            team_cap=2,
            elixir=None,
            shop=(
                ShopOffer(0, "unknown", cost=4, affordable=True, has_upgrade_arrow=True),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        act_arrow = self.brain.choose_action(obs_arrow_ok, state)
        self.assertEqual(act_arrow.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_arrow.shop_slot, 0)

    def test_priority_1_suppresses_over_cap_when_obs_team_deployed_within_cap(self) -> None:
        state = MatchShadowState(
            round_number=4,
            team_cap=4,
            board={
                HexCoord(0, 1): OwnedUnit("knight", 2),
                HexCoord(0, 2): OwnedUnit("giant", 2),
                HexCoord(3, 0): OwnedUnit("archer", 2),
                HexCoord(3, 4): OwnedUnit("musketeer", 1),
                HexCoord(3, 1): OwnedUnit("unknown", 1),  # untagged building/modifier
            },
            bench=[None] * BENCH_SIZE,
        )
        obs_within = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            elixir=0,
            time_left=2,  # skip Priority 3 so we isolate Priority 1
            team_deployed=4,
            team_cap=4,
        )
        act_within = self.brain.choose_action(obs_within, state)
        self.assertEqual(act_within.kind, ActionKind.WAIT)

        obs_over = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            elixir=0,
            time_left=2,
            team_deployed=5,
            team_cap=4,
        )
        act_over = self.brain.choose_action(obs_over, state)
        self.assertEqual(act_over.kind, ActionKind.BOARD_TO_BENCH)
        assert_action_payload_complete(self, act_over)

        # Backward compatibility for 4-arg _priority_1_deploy callers
        best_entries, best_score = self.brain._find_best_subset(state, 4)
        p1_legacy = self.brain._priority_1_deploy(state, 4, best_entries, best_score)
        self.assertIsNotNone(p1_legacy)
        self.assertEqual(p1_legacy.kind, ActionKind.BOARD_TO_BENCH)

    def test_board_modifier_ids_excluded_from_bench_equip_move_and_cap(self) -> None:
        # 1. Board modifiers only -> evaluate_board == 0.0, optimal assignment empty, no EQUIP/MOVE
        mods_only_state = MatchShadowState(
            round_number=5,
            team_cap=4,
            board={
                HexCoord(3, 1): OwnedUnit("elixir_collector", 1),
                HexCoord(3, 2): OwnedUnit("trait_dummy", 1),
            },
            inventory_item_id="dagger",
        )
        self.assertEqual(self.brain.evaluate_board(mods_only_state.board), 0.0)
        self.assertEqual(self.brain._optimal_board_assignment(list(mods_only_state.board.values())), {})
        obs_mods_only = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            elixir=0,
            time_left=12,
            team_deployed=0,
            team_cap=4,
            inventory_item_id="dagger",
            has_inventory_item=True,
        )
        self.assertEqual(self.brain.choose_action(obs_mods_only, mods_only_state).kind, ActionKind.WAIT)

        # 2. 4 real troops + 2 modifiers at cap=4 (even with obs.team_deployed=None) -> no BOARD_TO_BENCH
        state_cap4 = MatchShadowState(
            round_number=5,
            team_cap=4,
            board={
                HexCoord(0, 1): OwnedUnit("knight", 2),
                HexCoord(0, 2): OwnedUnit("giant", 2),
                HexCoord(3, 0): OwnedUnit("archer", 2),
                HexCoord(3, 3): OwnedUnit("musketeer", 2),
                HexCoord(3, 1): OwnedUnit("elixir_collector", 1),
                HexCoord(3, 2): OwnedUnit("trait_dummy", 1),
            },
            bench=[None] * BENCH_SIZE,
        )
        obs_cap4 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            elixir=0,
            time_left=2,
            team_deployed=None,
            team_cap=4,
        )
        self.assertEqual(self.brain.choose_action(obs_cap4, state_cap4).kind, ActionKind.WAIT)

        # 3. Under-cap deploy never targets modifier hexes
        state_under = MatchShadowState(
            round_number=2,
            team_cap=2,
            board={
                HexCoord(0, 2): OwnedUnit("knight", 1),
                HexCoord(3, 0): OwnedUnit("elixir_collector", 1),
                HexCoord(3, 4): OwnedUnit("trait_dummy", 1),
            },
            bench=[OwnedUnit("archer", 1), None, None, None, None],
        )
        obs_under = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            elixir=0,
            time_left=12,
            team_deployed=1,
            team_cap=2,
        )
        act_deploy = self.brain.choose_action(obs_under, state_under)
        self.assertEqual(act_deploy.kind, ActionKind.BENCH_TO_BOARD)
        self.assertNotIn(act_deploy.target_hex, (HexCoord(3, 0), HexCoord(3, 4)))

        # 4. EQUIP_ITEM and MOVE_ON_BOARD exclude modifiers as source/target, and avoid modifier hexes
        state_pos = MatchShadowState(
            round_number=5,
            team_cap=1,
            board={
                HexCoord(0, 0): OwnedUnit("archer", 2),  # misplaced back_carry
                HexCoord(3, 1): OwnedUnit("elixir_collector", 1),
                HexCoord(3, 4): OwnedUnit("trait_dummy", 1),  # occupies prime corner
            },
            inventory_item_id="dagger",
        )
        obs_equip = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            elixir=0,
            time_left=12,
            team_deployed=1,
            team_cap=1,
            inventory_item_id="dagger",
            has_inventory_item=True,
        )
        act_equip = self.brain.choose_action(obs_equip, state_pos)
        self.assertEqual(act_equip.kind, ActionKind.EQUIP_ITEM)
        self.assertEqual(act_equip.target_hex, HexCoord(0, 0))
        state_pos.board[HexCoord(0, 0)].item_id = "dagger"

        obs_move = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            elixir=0,
            time_left=12,
            team_deployed=1,
            team_cap=1,
        )
        act_move = self.brain.choose_action(obs_move, state_pos)
        self.assertEqual(act_move.kind, ActionKind.MOVE_ON_BOARD)
        self.assertEqual(act_move.source_hex, HexCoord(0, 0))
        self.assertNotIn(act_move.target_hex, (HexCoord(3, 1), HexCoord(3, 4)))

    def test_quest_star_tiered_recruits_and_season12_rewards(self) -> None:
        # Tier 3 Video 2 case: Giant 3* vs Legendary Lance -> Giant 3*
        state_t3 = MatchShadowState(
            round_number=6,
            player_hp=4,
            team_cap=5,
            board={
                HexCoord(0, 2): OwnedUnit("knight", 2),
                HexCoord(3, 0): OwnedUnit("archer", 2),
            },
        )
        obs_t3 = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=6,
            player_hp=4,
            quest_options=(
                QuestOption(0, "legendary_lance", "Legendary Lance"),
                QuestOption(1, "giant_3star", "Giant (3-Star)"),
            ),
        )
        act_t3 = self.brain.choose_action(obs_t3, state_t3)
        self.assertEqual(act_t3.kind, ActionKind.CHOOSE_QUEST)
        self.assertEqual(act_t3.quest_index, 1)

        # Bare troop_id + raw_label star fallback ("Giant 3★") also beats legendary_lance
        obs_t3_label = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=6,
            player_hp=4,
            quest_options=(
                QuestOption(0, "legendary_lance", "Legendary Lance"),
                QuestOption(1, "giant", "Giant 3★"),
            ),
        )
        act_t3_label = self.brain.choose_action(obs_t3_label, state_t3)
        self.assertEqual(act_t3_label.quest_index, 1)

        # Higher-star copy beats lower-star copy of the same troop
        obs_stars = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=4,
            player_hp=6,
            quest_options=(
                QuestOption(0, "knight_1star", "Knight 1-Star"),
                QuestOption(1, "knight_2star", "Knight 2-Star"),
            ),
        )
        self.assertEqual(self.brain.choose_action(obs_stars, state_t3).quest_index, 1)

        # Tier 2 Video 2 case: Trait Dummy vs Merge More (with board traits & mid/low HP)
        state_t2 = MatchShadowState(
            round_number=4,
            player_hp=3,
            team_cap=4,
            board={
                HexCoord(0, 1): OwnedUnit("knight", 2),
                HexCoord(0, 2): OwnedUnit("giant", 1),
                HexCoord(3, 0): OwnedUnit("archer", 2),
                HexCoord(3, 4): OwnedUnit("musketeer", 1),
            },
        )
        obs_t2 = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=4,
            player_hp=3,
            quest_options=(
                QuestOption(0, "merge_more", "Merge More"),
                QuestOption(1, "trait_dummy", "Trait Dummy"),
            ),
        )
        act_t2 = self.brain.choose_action(obs_t2, state_t2)
        self.assertEqual(act_t2.kind, ActionKind.CHOOSE_QUEST)
        self.assertEqual(act_t2.quest_index, 1)

        # Legendary Lance beats unknown_quest (once non-fading or after fade-in wait)
        obs_lance = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=5,
            player_hp=5,
            quest_options=(
                QuestOption(0, "unknown_quest", "Unknown", confidence=0.65),
                QuestOption(1, "legendary_lance", "Legendary Lance", confidence=0.95),
            ),
        )
        self.assertEqual(self.brain.choose_action(obs_lance, state_t3).quest_index, 1)

    def test_quest_fading_in_and_low_confidence_unknown_quest_wait_guard(self) -> None:
        state = MatchShadowState(round_number=3, player_hp=7, team_cap=4)
        obs_fading = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            time_left=14,
            quest_fading_in=True,
            quest_options=(
                QuestOption(0, "steady_income", "Steady Income", confidence=0.80),
                QuestOption(1, "extra_elixir", "Extra Elixir", confidence=0.82),
            ),
        )
        act_fade = self.brain.choose_action(obs_fading, state)
        self.assertEqual(act_fade.kind, ActionKind.WAIT)
        self.assertEqual(act_fade.reason, "Waiting for quest modal fade-in")

        # Low-confidence unknown_quest (<0.45) when time_left >= 5 (or None) also waits for fade-in
        brain2 = RoyaleKingBrain()
        obs_low_conf = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            time_left=10,
            quest_fading_in=False,
            quest_options=(
                QuestOption(0, "unknown_quest", "Fading Card", confidence=0.22),
                QuestOption(1, "steady_income", "Steady Income", confidence=0.91),
            ),
        )
        act_low = brain2.choose_action(obs_low_conf, state)
        self.assertEqual(act_low.kind, ActionKind.WAIT)
        self.assertEqual(act_low.reason, "Waiting for quest modal fade-in")

        # When time_left < 5, do NOT stall on fade-in — pick the valid option immediately
        obs_urgent = ScreenObservation(
            mode=ScreenMode.QUEST_CHOICE,
            time_left=4,
            quest_fading_in=True,
            quest_options=(
                QuestOption(0, "unknown_quest", "Fading Card", confidence=0.18),
                QuestOption(1, "team_size", "Team Size +1", confidence=0.94),
            ),
        )
        act_urgent = brain2.choose_action(obs_urgent, state)
        self.assertEqual(act_urgent.kind, ActionKind.CHOOSE_QUEST)
        self.assertEqual(act_urgent.quest_index, 1)

    def test_merge_elixir_charges_and_steady_income_boost_merge_buys_and_pair_retention(self) -> None:
        base_board = {
            HexCoord(0, 2): OwnedUnit("knight", 2),
            HexCoord(3, 2): OwnedUnit("archer", 1),
        }
        state_no_quest = MatchShadowState(
            round_number=3,
            player_hp=7,
            team_cap=2,
            board=dict(base_board),
            bench=[OwnedUnit("knight", 1), OwnedUnit("bomber", 1), None, None, None],
            merge_elixir_charges=0,
            steady_income_rounds=0,
        )
        state_merge_quest = MatchShadowState(
            round_number=3,
            player_hp=7,
            team_cap=2,
            board=dict(base_board),
            bench=[OwnedUnit("knight", 1), OwnedUnit("bomber", 1), None, None, None],
            merge_elixir_charges=4,
            steady_income_rounds=2,
        )
        merge_offer = ShopOffer(slot=0, troop_id="archer", cost=2, affordable=True, has_upgrade_arrow=True)
        _, cur0 = self.brain._find_best_subset(state_no_quest, 2)
        _, cur1 = self.brain._find_best_subset(state_merge_quest, 2)
        val0, m0 = self.brain._simulate_buy_value(merge_offer, state_no_quest, effective_cap=2, current_best_score=cur0)
        val1, m1 = self.brain._simulate_buy_value(merge_offer, state_merge_quest, effective_cap=2, current_best_score=cur1)
        self.assertTrue(m0 and m1)
        self.assertAlmostEqual(val1 - val0, 14.0, places=5)

        # Cascade 2-merge buy (2* + 1* knight + 1* knight from shop -> 3* knight) awards +28.0 when charges >= 2
        cascade_offer = ShopOffer(slot=1, troop_id="knight", cost=2, affordable=True, has_upgrade_arrow=True)
        cval0, _ = self.brain._simulate_buy_value(cascade_offer, state_no_quest, effective_cap=2, current_best_score=cur0)
        cval1, _ = self.brain._simulate_buy_value(cascade_offer, state_merge_quest, effective_cap=2, current_best_score=cur1)
        self.assertAlmostEqual(cval1 - cval0, 28.0, places=5)

        # Bench pair retention boosted by +14.0 (merge_elixir_charges) + 4.0 (steady_income_rounds)
        keep0 = self.brain._bench_keep_values(state_no_quest, set(), effective_round=3, effective_hp=7)
        keep1 = self.brain._bench_keep_values(state_merge_quest, set(), effective_round=3, effective_hp=7)
        knight_keep_0 = next(kv for idx, _, kv, _ in keep0 if idx == 0)
        knight_keep_1 = next(kv for idx, _, kv, _ in keep1 if idx == 0)
        self.assertGreaterEqual(knight_keep_1 - knight_keep_0, 18.0)

    def test_shared_pool_8_copies_penalizes_exhausted_bench_and_sells_contested_first(self) -> None:
        self.assertEqual(SHARED_POOL_COPIES, 8)
        # Board: 3/4 Clan + 2 Tank; bench 5/5 has:
        # slot 0: giant 1* (board has giant 2* -> valid pair, uncontested)
        # slot 1: archer_queen 1* (closes 4-Clan synergy!)
        # slot 2: witch 1* (off-trait, opponents already hold 7 copies -> remaining_pool = 0!)
        # slot 3: musketeer 1* (off-trait, uncontested)
        # slot 4: valkyrie 1* (board has valkyrie 2* -> valid pair)
        board = {
            HexCoord(0, 2): OwnedUnit("giant", 2),
            HexCoord(0, 1): OwnedUnit("valkyrie", 2),
            HexCoord(0, 3): OwnedUnit("mega_knight", 2),
            HexCoord(3, 2): OwnedUnit("archer", 2),
        }
        bench = [
            OwnedUnit("giant", 1),
            OwnedUnit("archer_queen", 1),
            OwnedUnit("witch", 1),
            OwnedUnit("musketeer", 1),
            OwnedUnit("valkyrie", 1),
        ]
        state = MatchShadowState(
            round_number=5,
            player_hp=6,
            team_cap=4,
            board=board,
            bench=bench,
            opponent_pool_taken={"witch": 7, "pekka": 5},
        )
        best_entries, best_score = self.brain._find_best_subset(state, 4)
        best_ids = {id(e[2]) for e in best_entries}

        # Verify bench keep values: pool-exhausted witch (slot 2) has lowest keep_val < uncontested musketeer (slot 3) < synergy closer & pairs
        keep_info = {
            idx: kv
            for idx, _, kv, _ in self.brain._bench_keep_values(
                state, best_ids, effective_round=5, effective_hp=6
            )
        }
        self.assertLess(keep_info[2], 1.0)               # witch (0 remaining in pool!)
        self.assertLess(keep_info[2], keep_info[3])      # exhausted witch < uncontested musketeer
        self.assertLess(keep_info[3], keep_info[1])      # off-trait musketeer < 4-Clan synergy closer archer_queen
        self.assertLess(keep_info[1], keep_info[0])      # synergy closer < active 2* giant pair

        # Also check progress_bonus collapse when opponents took remaining copies for 3*:
        # Board has 2* pekka (2 copies) and opponents hold 5 copies -> remaining_pool = 1 < copies_needed (2)
        state_pekka = MatchShadowState(
            round_number=5,
            player_hp=6,
            team_cap=2,
            board={
                HexCoord(0, 1): OwnedUnit("pekka", 2),
                HexCoord(0, 2): OwnedUnit("mega_knight", 2),
            },
            opponent_pool_taken={},
        )
        state_pekka_blocked = MatchShadowState(
            round_number=5,
            player_hp=6,
            team_cap=2,
            board=dict(state_pekka.board),
            opponent_pool_taken={"pekka": 5},
        )
        pekka_offer = ShopOffer(slot=0, troop_id="pekka", cost=3, affordable=True, has_upgrade_arrow=False)
        _, sc_free = self.brain._find_best_subset(state_pekka, 2)
        val_free, _ = self.brain._simulate_buy_value(pekka_offer, state_pekka, effective_cap=2, current_best_score=sc_free)
        val_blocked, _ = self.brain._simulate_buy_value(
            pekka_offer, state_pekka_blocked, effective_cap=2, current_best_score=sc_free
        )
        self.assertGreaterEqual(val_free - val_blocked, 20.0)

        # Full 5/5 bench with strong shop offer sells pool-exhausted witch (slot 2) FIRST
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            player_hp=6,
            elixir=5,
            team_cap=4,
            shop=(
                ShopOffer(slot=0, troop_id="boss_bandit", cost=5, affordable=True, has_upgrade_arrow=False),
                ShopOffer(slot=1),
                ShopOffer(slot=2),
            ),
        )
        act = self.brain.choose_action(with_bench(obs, state), state)
        self.assertEqual(act.kind, ActionKind.SELL_BENCH)
        self.assertEqual(act.bench_slot, 2)
        assert_action_payload_complete(self, act)

    def test_equipment_carrier_selection_pekkas_sword_lances_tank_and_ranged_items(self) -> None:
        board = {
            HexCoord(0, 2): OwnedUnit("mega_knight", 2),   # front_tank
            HexCoord(0, 1): OwnedUnit("pekka", 2),         # front_bruiser (2* melee carry)
            HexCoord(3, 2): OwnedUnit("archer_queen", 2),  # back_carry (2* ranged carry)
        }

        def pick_target_for(item_id: str, custom_board: dict[HexCoord, OwnedUnit] | None = None) -> HexCoord:
            st = MatchShadowState(
                round_number=5,
                team_cap=len(custom_board or board),
                board=dict(custom_board or board),
                inventory_item_id=item_id,
            )
            ob = ScreenObservation(
                mode=ScreenMode.DEPLOY,
                team_cap=len(st.board),
                time_left=10,
                inventory_item_id=item_id,
                has_inventory_item=True,
            )
            act = self.brain.choose_action(ob, st)
            self.assertEqual(act.kind, ActionKind.EQUIP_ITEM)
            assert_action_payload_complete(self, act)
            return act.target_hex

        # Melee damage items -> 2*+ melee carry/assassin (pekka, royal_ghost, mini_pekka), NOT tank or archer_queen
        for melee_item in ("pekkas_sword", "valkyries_axe", "dagger"):
            self.assertEqual(pick_target_for(melee_item), HexCoord(0, 1))

        board_assassin = {
            HexCoord(0, 2): OwnedUnit("giant", 2),
            HexCoord(0, 0): OwnedUnit("royal_ghost", 2),
            HexCoord(3, 2): OwnedUnit("princess", 2),
        }
        self.assertEqual(pick_target_for("pekkas_sword", board_assassin), HexCoord(0, 0))

        # Initiation lances (princes_lance, legendary_lance) -> frontline row=0 bruiser/tank initiator, NOT backline carry
        for lance_id in ("princes_lance", "legendary_lance"):
            target = pick_target_for(lance_id)
            self.assertIn(target, (HexCoord(0, 1), HexCoord(0, 2)))
            self.assertEqual(target.row, 0)

        # Even if backline carry is 3* and frontline tank is 1* on row=0, lance still goes to row=0 initiator
        board_1star_front = {
            HexCoord(0, 2): OwnedUnit("knight", 1),
            HexCoord(3, 2): OwnedUnit("archer_queen", 2),
        }
        self.assertEqual(pick_target_for("legendary_lance", board_1star_front), HexCoord(0, 2))
        self.assertEqual(pick_target_for("princes_lance", board_1star_front), HexCoord(0, 2))

        # Tank items -> main front_tank (mega_knight at (0, 2)) over bruiser/ranged
        for tank_item in ("maidens_shield", "dragon_scale", "lumberjacks_jar", "battle_healers_blessing", "fishermans_hook"):
            self.assertEqual(pick_target_for(tank_item), HexCoord(0, 2))

        # Ranged carry items -> 2*+ back_carry (archer_queen at (3, 2))
        for ranged_item in ("archer_queens_cape", "mage_wand", "controllers_enchantment"):
            self.assertEqual(pick_target_for(ranged_item), HexCoord(3, 2))

    def test_active_opponent_scouting_prioritizes_pink_next_opponent_and_respects_guards(self) -> None:
        opponents = (
            OpponentSlotReading(slot=0, is_self=True, alive=True, hp=8),
            OpponentSlotReading(slot=1, is_self=False, is_next_opponent=False, alive=True, hp=7),
            OpponentSlotReading(slot=2, is_self=False, is_next_opponent=True, alive=True, hp=6),
            OpponentSlotReading(slot=3, is_self=False, is_next_opponent=False, alive=False, hp=0),
        )
        state = MatchShadowState(
            round_number=3,
            player_hp=8,
            team_cap=2,
            board={
                HexCoord(0, 2): OwnedUnit("knight", 2),
                HexCoord(3, 2): OwnedUnit("archer", 2),
            },
        )
        obs = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=18,
            elixir=2,
            team_deployed=2,
            team_cap=2,
            opponents=opponents,
            shop=(
                ShopOffer(slot=0, troop_id="bomber", cost=2, affordable=True, has_upgrade_arrow=False),
                ShopOffer(slot=1),
                ShopOffer(slot=2),
            ),
        )
        # 1. Scouts pink next opponent (slot 2) first, even when a non-merge shop card is affordable
        act1 = self.brain.choose_action(obs, state)
        self.assertEqual(act1.kind, ActionKind.SCOUT_OPPONENT)
        self.assertEqual(act1.opponent_slot, 2)
        assert_action_payload_complete(self, act1)

        # 2. When SCOUTING screen is open, Priority 0 immediately returns RETURN_FROM_SCOUT
        obs_scouting = ScreenObservation(mode=ScreenMode.SCOUTING, scouting_back_visible=True)
        self.assertEqual(self.brain.choose_action(obs_scouting, state).kind, ActionKind.RETURN_FROM_SCOUT)

        # 3. After slot 2 is recorded in scouted_slots_this_round, scouts remaining alive opponent slot 1 (skipping dead slot 3 & self slot 0)
        state.scouted_slots_this_round.add(2)
        act2 = self.brain.choose_action(obs, state)
        self.assertEqual(act2.kind, ActionKind.SCOUT_OPPONENT)
        self.assertEqual(act2.opponent_slot, 1)

        # 4. Cap at 2 scouts per round -> stops scouting
        state.scouted_slots_this_round.add(1)
        act3 = self.brain.choose_action(obs, state)
        self.assertNotEqual(act3.kind, ActionKind.SCOUT_OPPONENT)

        # 5. Guards: does NOT scout when time_left < 16, under cap, or instant affordable merge in shop
        state.scouted_slots_this_round.clear()
        obs_late = ScreenObservation(
            mode=ScreenMode.DEPLOY, time_left=15, elixir=0, team_deployed=2, team_cap=2, opponents=opponents
        )
        self.assertNotEqual(self.brain.choose_action(obs_late, state).kind, ActionKind.SCOUT_OPPONENT)

        obs_instant_merge = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            time_left=20,
            elixir=3,
            team_deployed=2,
            team_cap=2,
            opponents=opponents,
            shop=(
                ShopOffer(slot=0, troop_id="archer", cost=2, affordable=True, has_upgrade_arrow=True),
                ShopOffer(slot=1),
                ShopOffer(slot=2),
            ),
        )
        act_merge = self.brain.choose_action(obs_instant_merge, state)
        self.assertEqual(act_merge.kind, ActionKind.BUY_SHOP)

    def test_normal_hex_archetypes_tank_center_bruisers_flanks_line_carries_and_assassins(self) -> None:
        # 1/2 Assassin (royal_ghost alone) behaves as frontline bruiser, not flank jumper.
        units_inactive = [
            OwnedUnit("mega_knight", 2),   # main tank -> (0, 2)
            OwnedUnit("pekka", 2),         # bruiser -> (0, 1) or (0, 3)
            OwnedUnit("royal_ghost", 2),   # 1/2 assassin -> frontline (0, 3)
            OwnedUnit("magic_archer", 2),  # line carry -> (3, 1) or (3, 3)
            OwnedUnit("archer_queen", 2),  # main carry -> (3, 2)
        ]
        board_inactive = self.brain._optimal_board_assignment(units_inactive, assassin_threat=False)
        pos_inactive = {u.troop_id: coord for coord, u in board_inactive.items()}
        self.assertEqual(pos_inactive["mega_knight"], HexCoord(0, 2))
        self.assertIn(pos_inactive["pekka"], (HexCoord(0, 1), HexCoord(0, 3)))
        self.assertEqual(pos_inactive["royal_ghost"], HexCoord(0, 3))
        self.assertIn(pos_inactive["magic_archer"], (HexCoord(3, 1), HexCoord(3, 3)))
        self.assertEqual(pos_inactive["archer_queen"], HexCoord(3, 2))

        # Active 2/4 Assassins (royal_ghost + bandit) both jump to flanks (0, 0) / (0, 4).
        units_active = [
            OwnedUnit("mega_knight", 2),
            OwnedUnit("pekka", 2),
            OwnedUnit("royal_ghost", 2),
            OwnedUnit("bandit", 2),
            OwnedUnit("archer_queen", 2),
        ]
        board_active = self.brain._optimal_board_assignment(units_active, assassin_threat=False)
        pos_active = {u.troop_id: coord for coord, u in board_active.items()}
        self.assertEqual(pos_active["mega_knight"], HexCoord(0, 2))
        self.assertIn(pos_active["pekka"], (HexCoord(0, 1), HexCoord(0, 3)))
        self.assertIn(pos_active["royal_ghost"], (HexCoord(0, 0), HexCoord(0, 4)))
        self.assertIn(pos_active["bandit"], (HexCoord(0, 0), HexCoord(0, 4)))
        self.assertNotEqual(pos_active["royal_ghost"], pos_active["bandit"])
        self.assertEqual(pos_active["archer_queen"], HexCoord(3, 2))

    def test_anti_assassin_corner_bait_saves_archer_queen_and_musketeer_with_idempotence(self) -> None:
        # Case A: Archer Queen exposed at (3, 0) (and (3, 4)) with Giant + Valkyrie and next_opponent_has_assassins=True
        for start_corner in (HexCoord(3, 0), HexCoord(3, 4)):
            state = MatchShadowState(
                round_number=4,
                team_cap=3,
                next_opponent_has_assassins=True,
                board={
                    HexCoord(0, 2): OwnedUnit("giant", 2),
                    HexCoord(0, 1): OwnedUnit("valkyrie", 2),
                    start_corner: OwnedUnit("archer_queen", 2),
                },
            )
            obs = ScreenObservation(mode=ScreenMode.DEPLOY, team_cap=3, time_left=12)
            steps = 0
            for _ in range(8):
                t0 = time.perf_counter()
                act = self.brain.choose_action(obs, state)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertLess(elapsed_ms, 15.0)
                assert_action_payload_complete(self, act)
                if act.kind == ActionKind.WAIT:
                    break
                self.assertEqual(act.kind, ActionKind.MOVE_ON_BOARD)
                src, dst = act.source_hex, act.target_hex
                if dst in state.board:
                    state.board[src], state.board[dst] = state.board[dst], state.board[src]
                else:
                    state.board[dst] = state.board.pop(src)
                steps += 1

            self.assertGreater(steps, 0)
            # Idempotent on optimal layout
            self.assertEqual(self.brain.choose_action(obs, state).kind, ActionKind.WAIT)

            pos_of = {u.troop_id: c for c, u in state.board.items()}
            self.assertEqual(pos_of["archer_queen"], HexCoord(3, 2))
            self.assertIn(pos_of["valkyrie"], (HexCoord(3, 0), HexCoord(3, 4)))
            self.assertEqual(pos_of["giant"], HexCoord(0, 2))

        # Case B1: Musketeer exposed at (3, 4) with Mega Knight 2* + Valkyrie 2* -> Musketeer at (3, 2)
        state_musk_valk = MatchShadowState(
            round_number=4,
            team_cap=3,
            next_opponent_has_assassins=True,
            board={
                HexCoord(0, 2): OwnedUnit("mega_knight", 2),
                HexCoord(0, 3): OwnedUnit("valkyrie", 2),
                HexCoord(3, 4): OwnedUnit("musketeer", 2),
            },
        )
        obs_musk = ScreenObservation(mode=ScreenMode.DEPLOY, team_cap=3, time_left=12)
        for _ in range(8):
            act = self.brain.choose_action(obs_musk, state_musk_valk)
            if act.kind == ActionKind.WAIT:
                break
            self.assertEqual(act.kind, ActionKind.MOVE_ON_BOARD)
            src, dst = act.source_hex, act.target_hex
            if dst in state_musk_valk.board:
                state_musk_valk.board[src], state_musk_valk.board[dst] = (
                    state_musk_valk.board[dst],
                    state_musk_valk.board[src],
                )
            else:
                state_musk_valk.board[dst] = state_musk_valk.board.pop(src)

        self.assertEqual(self.brain.choose_action(obs_musk, state_musk_valk).kind, ActionKind.WAIT)
        pos_musk_valk = {u.troop_id: c for c, u in state_musk_valk.board.items()}
        self.assertEqual(pos_musk_valk["musketeer"], HexCoord(3, 2))
        self.assertIn(pos_musk_valk["valkyrie"], (HexCoord(3, 0), HexCoord(3, 4)))
        self.assertEqual(pos_musk_valk["mega_knight"], HexCoord(0, 2))

        # Case B2: Musketeer + Knight (2 Noble active!) + Mega Knight -> Knight baits corner, Musketeer in inner pocket adjacent to Knight
        state_musk = MatchShadowState(
            round_number=4,
            team_cap=3,
            next_opponent_has_assassins=True,
            board={
                HexCoord(0, 2): OwnedUnit("mega_knight", 2),
                HexCoord(0, 3): OwnedUnit("knight", 1),
                HexCoord(3, 4): OwnedUnit("musketeer", 2),
            },
        )
        for _ in range(8):
            act = self.brain.choose_action(obs_musk, state_musk)
            if act.kind == ActionKind.WAIT:
                break
            self.assertEqual(act.kind, ActionKind.MOVE_ON_BOARD)
            src, dst = act.source_hex, act.target_hex
            if dst in state_musk.board:
                state_musk.board[src], state_musk.board[dst] = state_musk.board[dst], state_musk.board[src]
            else:
                state_musk.board[dst] = state_musk.board.pop(src)

        self.assertEqual(self.brain.choose_action(obs_musk, state_musk).kind, ActionKind.WAIT)
        pos_musk = {u.troop_id: c for c, u in state_musk.board.items()}
        self.assertIn(pos_musk["musketeer"], (HexCoord(3, 1), HexCoord(3, 2), HexCoord(3, 3)))
        self.assertIn(pos_musk["knight"], (HexCoord(3, 0), HexCoord(3, 4)))
        self.assertEqual(pos_musk["mega_knight"], HexCoord(0, 2))

        # Case C: Exact Branch & Bound parity under assassin_threat=True (via opponent_traits_seen)
        state_bnb = MatchShadowState(
            round_number=6,
            team_cap=5,
            opponent_traits_seen={1: {"assassin", "undead"}},
            board={
                HexCoord(0, 2): OwnedUnit("mega_knight", 2),
                HexCoord(0, 1): OwnedUnit("valkyrie", 2),
                HexCoord(0, 3): OwnedUnit("knight", 2),
                HexCoord(3, 0): OwnedUnit("archer_queen", 2),
                HexCoord(3, 4): OwnedUnit("musketeer", 2),
            },
            bench=[
                OwnedUnit("princess", 2),
                OwnedUnit("pekka", 2),
                OwnedUnit("royal_ghost", 2),
                None,
                None,
            ],
        )
        entries = [("board", c, u) for c, u in sorted(state_bnb.board.items())] + [
            ("bench", i, u) for i, u in enumerate(state_bnb.bench) if u is not None
        ]
        bf_best_rank = (-1e9, -1)
        bf_best_eval = -1e9
        for combo in combinations(entries, 5):
            ev = self.brain.evaluate_board(
                self.brain._optimal_board_assignment([e[2] for e in combo], assassin_threat=True),
                ruler=state_bnb.ruler,
                assassin_threat=True,
            )
            bc = sum(1 for e in combo if e[0] == "board")
            rk = (round(ev + 0.01 * bc, 9), bc)
            if rk > bf_best_rank:
                bf_best_rank = rk
                bf_best_eval = ev
        _, fast_eval = self.brain._find_best_subset(state_bnb, 5)
        self.assertAlmostEqual(fast_eval, bf_best_eval, places=9)

    def test_upgrade1_claim_quest_reward_deploy_battle_and_emergency_deploy_guard(self) -> None:
        state_at_cap = MatchShadowState(
            round_number=3,
            player_hp=8,
            team_cap=2,
            board={
                HexCoord(0, 2): OwnedUnit("knight", 2),
                HexCoord(3, 2): OwnedUnit("archer", 2),
            },
            inventory_item_id="pekkas_sword",
        )
        opponents = (
            OpponentSlotReading(slot=0, is_self=True, alive=True, hp=8),
            OpponentSlotReading(slot=1, is_self=False, is_next_opponent=True, alive=True, hp=7),
        )
        rich_shop = (
            ShopOffer(slot=0, troop_id="archer", cost=2, affordable=True, has_upgrade_arrow=True),
            ShopOffer(slot=1),
            ShopOffer(slot=2),
        )

        # Priority 0 modal hygiene & UNKNOWN still supersede quest_claim_ready
        obs_modal = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            damage_panel_open=True,
            quest_claim_ready=True,
        )
        self.assertEqual(self.brain.choose_action(obs_modal, state_at_cap).kind, ActionKind.CLOSE_DAMAGE_PANEL)

        obs_unknown = ScreenObservation(mode=ScreenMode.UNKNOWN, quest_claim_ready=True)
        self.assertEqual(self.brain.choose_action(obs_unknown, state_at_cap).kind, ActionKind.WAIT)

        # DEPLOY: claims ready quest reward BEFORE equip, scouting, shop merges, or positioning
        obs_deploy_claim = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=18,
            elixir=5,
            team_deployed=2,
            team_cap=2,
            quest_claim_ready=True,
            has_inventory_item=True,
            inventory_item_id="pekkas_sword",
            opponents=opponents,
            shop=rich_shop,
        )
        act_deploy = self.brain.choose_action(obs_deploy_claim, state_at_cap)
        self.assertEqual(act_deploy.kind, ActionKind.CLAIM_QUEST_REWARD)
        assert_action_payload_complete(self, act_deploy)

        # DEPLOY under-cap: claims first when time_left > 2, but emergency deploys when time_left <= 2
        state_under_cap = MatchShadowState(
            round_number=3,
            player_hp=8,
            team_cap=2,
            board={HexCoord(0, 2): OwnedUnit("knight", 2)},
            bench=[OwnedUnit("archer", 2), None, None, None, None],
        )
        obs_under_plenty = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=5,
            team_deployed=1,
            team_cap=2,
            quest_claim_ready=True,
        )
        self.assertEqual(
            self.brain.choose_action(obs_under_plenty, state_under_cap).kind,
            ActionKind.CLAIM_QUEST_REWARD,
        )

        obs_under_emergency = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=2,
            team_deployed=1,
            team_cap=2,
            quest_claim_ready=True,
        )
        act_emerg = self.brain.choose_action(obs_under_emergency, state_under_cap)
        self.assertEqual(act_emerg.kind, ActionKind.BENCH_TO_BOARD)
        self.assertEqual(act_emerg.bench_slot, 0)

        # At cap with time_left=2 still claims quest reward
        obs_at_cap_late = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=2,
            team_deployed=2,
            team_cap=2,
            quest_claim_ready=True,
        )
        self.assertEqual(
            self.brain.choose_action(obs_at_cap_late, state_at_cap).kind,
            ActionKind.CLAIM_QUEST_REWARD,
        )

        # BATTLE: claims ready quest reward promptly even with shop offers present
        obs_battle_claim = ScreenObservation(
            mode=ScreenMode.BATTLE,
            round_number=3,
            elixir=5,
            team_cap=2,
            quest_claim_ready=True,
            shop=rich_shop,
        )
        self.assertEqual(
            self.brain.choose_action(obs_battle_claim, state_at_cap).kind,
            ActionKind.CLAIM_QUEST_REWARD,
        )

    def test_upgrade2_equip_item_priority_before_scout_shop_and_allowed_at_low_time_left(self) -> None:
        opponents = (
            OpponentSlotReading(slot=0, is_self=True, alive=True, hp=10),
            OpponentSlotReading(slot=1, is_self=False, is_next_opponent=True, alive=True, hp=8),
        )
        shop_merge = (
            ShopOffer(slot=0, troop_id="knight", cost=2, affordable=True, has_upgrade_arrow=True),
            ShopOffer(slot=1),
            ShopOffer(slot=2),
        )

        # 1. Under-cap fills empty board slot FIRST, then equips BEFORE scouting and shop
        state_under = MatchShadowState(
            round_number=3,
            team_cap=2,
            board={HexCoord(0, 2): OwnedUnit("knight", 1)},
            bench=[OwnedUnit("archer_queen", 2), None, None, None, None],
            inventory_item_id="archer_queens_cape",
        )
        obs_under = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=18,
            elixir=5,
            team_deployed=1,
            team_cap=2,
            has_inventory_item=True,
            inventory_item_id="archer_queens_cape",
            opponents=opponents,
            shop=shop_merge,
        )
        act_fill = self.brain.choose_action(obs_under, state_under)
        self.assertEqual(act_fill.kind, ActionKind.BENCH_TO_BOARD)

        # Once deployed to cap, EQUIP_ITEM runs BEFORE opponent scouting and shop buys
        state_under.board[HexCoord(3, 2)] = state_under.bench[0]  # type: ignore[assignment]
        state_under.bench[0] = None
        obs_at_cap = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=18,
            elixir=5,
            team_deployed=2,
            team_cap=2,
            has_inventory_item=True,
            inventory_item_id="archer_queens_cape",
            opponents=opponents,
            shop=shop_merge,
        )
        act_equip = self.brain.choose_action(obs_at_cap, state_under)
        self.assertEqual(act_equip.kind, ActionKind.EQUIP_ITEM)
        self.assertEqual(act_equip.target_hex, HexCoord(3, 2))
        assert_action_payload_complete(self, act_equip)

        # 2. Last-seconds guard: time_left=2 STILL equips inventory item, but suppresses MOVE_ON_BOARD
        state_late = MatchShadowState(
            round_number=3,
            team_cap=2,
            board={
                HexCoord(3, 4): OwnedUnit("mega_knight", 2),  # misplaced tank
                HexCoord(0, 0): OwnedUnit("archer_queen", 2),  # misplaced carry
            },
            inventory_item_id="maidens_shield",
        )
        obs_late_with_item = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=2,
            elixir=0,
            team_deployed=2,
            team_cap=2,
            has_inventory_item=False,  # works via state.inventory_item_id alone too
        )
        act_late_equip = self.brain.choose_action(obs_late_with_item, state_late)
        self.assertEqual(act_late_equip.kind, ActionKind.EQUIP_ITEM)
        self.assertEqual(act_late_equip.target_hex, HexCoord(3, 4))

        # After item is equipped, time_left=2 does NOT emit minor MOVE_ON_BOARD
        state_late.board[HexCoord(3, 4)].item_id = "maidens_shield"
        state_late.inventory_item_id = None
        act_late_after = self.brain.choose_action(obs_late_with_item, state_late)
        self.assertEqual(act_late_after.kind, ActionKind.WAIT)

    def test_upgrade3_never_emit_sell_bench_during_battle_mode(self) -> None:
        # Case A: Step 2A 5/5 full bench with strong non-merge offer -> SELL_BENCH in DEPLOY, WAIT in BATTLE
        state_full = MatchShadowState(
            round_number=6,
            player_hp=8,
            team_cap=2,
            board={
                HexCoord(0, 1): OwnedUnit("mega_knight", 2),
                HexCoord(0, 2): OwnedUnit("pekka", 2),
            },
            bench=[
                OwnedUnit("knight", 1),
                OwnedUnit("archer", 1),
                OwnedUnit("bomber", 1),
                OwnedUnit("barbarian", 1),
                OwnedUnit("spear_goblin", 1),
            ],
        )
        shop_strong = (
            ShopOffer(0, "archer_queen", 5, affordable=True, has_upgrade_arrow=False),
            ShopOffer(1),
            ShopOffer(2),
        )
        obs_deploy_2a = ScreenObservation(
            mode=ScreenMode.DEPLOY, round_number=6, elixir=6, player_hp=8, team_cap=2, shop=shop_strong
        )
        obs_battle_2a = ScreenObservation(
            mode=ScreenMode.BATTLE, round_number=6, elixir=6, player_hp=8, team_cap=2, shop=shop_strong
        )
        self.assertEqual(self.brain.choose_action(with_bench(obs_deploy_2a, state_full), state_full).kind, ActionKind.SELL_BENCH)
        self.assertEqual(self.brain.choose_action(obs_battle_2a, state_full).kind, ActionKind.WAIT)

        # In BATTLE with 5/5 full bench, an affordable MERGE offer IS still bought directly
        shop_battle_merge = (
            ShopOffer(0, "archer_queen", 5, affordable=True, has_upgrade_arrow=False),
            ShopOffer(1, "knight", 2, affordable=True, has_upgrade_arrow=True),
            ShopOffer(2),
        )
        obs_battle_merge = ScreenObservation(
            mode=ScreenMode.BATTLE, round_number=6, elixir=6, player_hp=8, team_cap=2, shop=shop_battle_merge
        )
        act_b_merge = self.brain.choose_action(obs_battle_merge, state_full)
        self.assertEqual(act_b_merge.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_b_merge.shop_slot, 1)

        # Case B: Step 2B Liquidation Lookahead -> SELL_BENCH in DEPLOY, NEVER in BATTLE
        state_liq = MatchShadowState(
            round_number=5,
            player_hp=1,
            team_cap=6,
            board={
                HexCoord(0, 1): OwnedUnit("mega_knight", 2),
                HexCoord(0, 2): OwnedUnit("pekka", 2),
                HexCoord(0, 3): OwnedUnit("dark_prince", 1),
                HexCoord(0, 4): OwnedUnit("mini_pekka", 1),
                HexCoord(3, 0): OwnedUnit("archer_queen", 2, item_id="ace_emblem"),
                HexCoord(3, 4): OwnedUnit("executioner", 1),
            },
            bench=[OwnedUnit("giant", 1), OwnedUnit("knight", 1), None, None, None],
        )
        shop_liq = (
            ShopOffer(0, "mini_pekka", 4, affordable=False, has_upgrade_arrow=True),
            ShopOffer(1),
            ShopOffer(2),
        )
        obs_deploy_2b = ScreenObservation(
            mode=ScreenMode.DEPLOY, round_number=5, player_hp=1, elixir=2, team_cap=6, shop=shop_liq
        )
        obs_battle_2b = ScreenObservation(
            mode=ScreenMode.BATTLE, round_number=5, player_hp=1, elixir=2, team_cap=6, shop=shop_liq
        )
        self.assertEqual(self.brain.choose_action(with_bench(obs_deploy_2b, state_liq), state_liq).kind, ActionKind.SELL_BENCH)
        self.assertEqual(self.brain.choose_action(obs_battle_2b, state_liq).kind, ActionKind.WAIT)

    def test_upgrade4_no_blind_unknown_buy_at_full_cap_and_cheap_merge_engine_vs_5cost_trap(self) -> None:
        # 1. At full 5/5 cap, non-merging "unknown" card (even cost=4 or 5) must NOT be bought
        board_5 = {
            HexCoord(0, 1): OwnedUnit("knight", 2),
            HexCoord(0, 2): OwnedUnit("mega_knight", 1),
            HexCoord(0, 3): OwnedUnit("dark_prince", 1),
            HexCoord(3, 1): OwnedUnit("princess", 1),
            HexCoord(3, 3): OwnedUnit("executioner", 1),
        }
        state_full_cap = MatchShadowState(round_number=4, player_hp=6, team_cap=5, board=dict(board_5))
        _, cur_score = self.brain._find_best_subset(state_full_cap, 5)

        for unk_cost in (2, 3, 4, 5):
            unk_offer = ShopOffer(0, "unknown", cost=unk_cost, affordable=True, has_upgrade_arrow=False)
            val_unk, m_unk = self.brain._simulate_buy_value(
                unk_offer, state_full_cap, effective_cap=5, current_best_score=cur_score
            )
            self.assertFalse(m_unk)
            self.assertAlmostEqual(val_unk, 2.5)
            obs_unk = ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=4,
                time_left=3,
                elixir=6,
                team_deployed=5,
                team_cap=5,
                shop=(unk_offer, ShopOffer(1), ShopOffer(2)),
            )
            self.assertEqual(self.brain.choose_action(obs_unk, state_full_cap).kind, ActionKind.WAIT)

        # Unknown WITH upgrade arrow at full cap IS still bought
        unk_arrow = ShopOffer(0, "unknown", cost=4, affordable=True, has_upgrade_arrow=True)
        obs_unk_arrow = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=3,
            elixir=6,
            team_deployed=5,
            team_cap=5,
            shop=(unk_arrow, ShopOffer(1), ShopOffer(2)),
        )
        self.assertEqual(self.brain.choose_action(obs_unk_arrow, state_full_cap).kind, ActionKind.BUY_SHOP)

        # Unknown when strictly under-cap IS still bought to fill empty board slot
        state_under_cap = MatchShadowState(
            round_number=2, player_hp=10, team_cap=3, board={HexCoord(0, 2): OwnedUnit("knight", 1)}
        )
        obs_unk_under = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            time_left=10,
            elixir=5,
            team_deployed=1,
            team_cap=3,
            shop=(ShopOffer(0, "unknown", cost=4, affordable=True, has_upgrade_arrow=False), ShopOffer(1), ShopOffer(2)),
        )
        self.assertEqual(self.brain.choose_action(obs_unk_under, state_under_cap).kind, ActionKind.BUY_SHOP)

        # 2. Early/mid game (round <= 4): 2/3-cost board-trait cards beat speculative 5-cost Golden Knight
        state_r3 = MatchShadowState(
            round_number=3,
            player_hp=8,
            team_cap=4,
            board={
                HexCoord(0, 1): OwnedUnit("knight", 2),
                HexCoord(0, 2): OwnedUnit("mega_knight", 1),
                HexCoord(3, 1): OwnedUnit("princess", 1),
                HexCoord(3, 3): OwnedUnit("executioner", 1),
            },
            bench=[None, None, None, None, None],
        )
        obs_r3 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            time_left=10,
            elixir=5,
            team_deployed=4,
            team_cap=4,
            shop=(
                ShopOffer(0, "golden_knight", cost=5, affordable=True, has_upgrade_arrow=False),
                ShopOffer(1, "musketeer", cost=3, affordable=True, has_upgrade_arrow=False),
                ShopOffer(2, "firecracker", cost=2, affordable=True, has_upgrade_arrow=False),
            ),
        )
        act_r3 = self.brain.choose_action(obs_r3, state_r3)
        self.assertEqual(act_r3.kind, ActionKind.BUY_SHOP)
        self.assertIn(act_r3.shop_slot, (1, 2))  # Picks cheap synergetic 2/3-cost, NOT 5-cost Golden Knight

    def test_upgrade5_no_destructive_golden_knight_liquidation_for_bench_archer_merge(self) -> None:
        # Video 4 Round 4 reproduction:
        # 5/5 Ace+Noble+Tank+Blaster board (0 Clan, 0 Ranger), bench has [Firecracker 1*, Golden Knight 1*, Archer 1*],
        # shop has Archer (cost=2, upgrade arrow). Merging Archer -> 2* gives board_delta == 0.0 (stays on bench).
        board_v4_r4 = {
            HexCoord(0, 1): OwnedUnit("knight", 2),
            HexCoord(0, 2): OwnedUnit("mega_knight", 2),
            HexCoord(0, 3): OwnedUnit("pekka", 2),
            HexCoord(3, 1): OwnedUnit("princess", 1),
            HexCoord(3, 2): OwnedUnit("executioner", 2),
        }
        state_v4 = MatchShadowState(
            round_number=4,
            player_hp=6,
            team_cap=5,
            board=dict(board_v4_r4),
            bench=[
                OwnedUnit("firecracker", 1),
                OwnedUnit("golden_knight", 1),
                OwnedUnit("archer", 1),
                None,
                None,
            ],
        )
        best_entries, cur_best = self.brain._find_best_subset(state_v4, 5)
        best_ids = {id(e[2]) for e in best_entries}
        # Confirm none of the bench units are in best_subset (all 3 are pure bench units)
        for b_unit in state_v4.bench:
            if b_unit is not None:
                self.assertNotIn(id(b_unit), best_ids)

        # Golden Knight retention must exceed cheap 2-cost Firecracker & Archer on bench
        keep_map = {
            idx: kv
            for idx, _, kv, _ in self.brain._bench_keep_values(
                state_v4, best_ids, effective_round=4, effective_hp=6
            )
        }
        self.assertLess(keep_map[1], 100.0)
        self.assertGreater(keep_map[1], keep_map[0])  # Golden Knight > Firecracker
        self.assertGreater(keep_map[0], keep_map[2])  # Firecracker (Blaster) > off-trait Archer

        # Verify Archer merge has board_delta == 0.0 and reduced off-board merge_bonus
        shop_archer_unaff = (
            ShopOffer(0, "archer", cost=2, affordable=False, has_upgrade_arrow=True),
            ShopOffer(1),
            ShopOffer(2),
        )
        val_arch, m_arch = self.brain._simulate_buy_value(
            shop_archer_unaff[0], state_v4, effective_cap=5, current_best_score=cur_best
        )
        self.assertTrue(m_arch)
        self.assertAlmostEqual(self.brain._last_sim_board_delta, 0.0, places=6)
        self.assertLess(val_arch, 25.0)

        # Unaffordable Archer merge (elixir=0 or elixir=1) MUST NOT liquidate Golden Knight (or synergetic Firecracker)
        for elixir_val in (0, 1):
            obs_unaff = ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=4,
                time_left=3,
                elixir=elixir_val,
                player_hp=6,
                team_deployed=5,
                team_cap=5,
                shop=shop_archer_unaff,
            )
            t0 = time.perf_counter()
            act_unaff = self.brain.choose_action(obs_unaff, state_v4)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(elapsed_ms, 15.0)
            self.assertEqual(act_unaff.kind, ActionKind.WAIT)

        # Directly affordable Archer merge (elixir=2) IS still bought in Step 2A for quest gauge & bench compaction
        obs_aff = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=3,
            elixir=2,
            player_hp=6,
            team_deployed=5,
            team_cap=5,
            shop=(
                ShopOffer(0, "archer", cost=2, affordable=True, has_upgrade_arrow=True),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        act_aff = self.brain.choose_action(obs_aff, state_v4)
        self.assertEqual(act_aff.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_aff.shop_slot, 0)

        # Valid board-upgrade liquidation at player_hp=6 STILL fires when target upgrades a live board unit!
        board_for_valid_liq = dict(board_v4_r4)
        board_for_valid_liq[HexCoord(0, 2)] = OwnedUnit("mega_knight", 1)
        state_valid_liq = MatchShadowState(
            round_number=4,
            player_hp=6,
            team_cap=5,
            board=board_for_valid_liq,
            bench=[
                OwnedUnit("giant", 1),  # cost=4, refund=3, weaker than Mega Knight 1*
                OwnedUnit("stab_goblin", 1),  # cost=2, refund=1, 0 traits
                None,
                None,
                None,
            ],
        )
        obs_valid_liq = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=8,
            elixir=1,
            player_hp=6,
            team_deployed=5,
            team_cap=5,
            shop=(
                ShopOffer(0, "mega_knight", cost=4, affordable=False, has_upgrade_arrow=True),
                ShopOffer(1),
                ShopOffer(2),
            ),
        )
        act_valid_liq = self.brain.choose_action(with_bench(obs_valid_liq, state_valid_liq), state_valid_liq)
        self.assertEqual(act_valid_liq.kind, ActionKind.SELL_BENCH)
        self.assertEqual(act_valid_liq.bench_slot, 0)  # Giant (+3 elixir) covers deficit=3 for board Mega Knight 2*!


if __name__ == "__main__":
    unittest.main()
