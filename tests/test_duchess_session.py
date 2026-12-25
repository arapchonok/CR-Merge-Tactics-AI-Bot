"""Regression coverage for the Duchess 7/7 badge, Hidden Recruit and bench swaps."""
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from contracts import (ActionKind, BotAction, HexCoord, MatchShadowState, OwnedUnit, QuestOption,
                       ScreenMode, ScreenObservation, SlotReading)
from mt_bot import MergeTacticsBot
from mt_brain import RoyaleKingBrain
from mt_league_env import FourPlayerLobbyEnv, QUEST_UNLOCK_TROOP_IDS
from mt_state import ShadowStateTracker
from mt_vision import ScreenReader, _classify_stars

FRAMES = Path(__file__).resolve().parents[1] / "runs/flight_recorder/session_rec14/frames"
ARCHER, PEKKA = HexCoord(3, 3), HexCoord(0, 3)


def team():
    return MatchShadowState(
        ruler="dagger_duchess", arena_modifier="last_stand", player_hp=8, round_number=6, team_cap=6,
        board={HexCoord(0, 1): OwnedUnit("valkyrie", 2), PEKKA: OwnedUnit("pekka", 3),
               HexCoord(3, 0): OwnedUnit("dark_prince"), HexCoord(3, 1): OwnedUnit("archer_queen"),
               HexCoord(3, 2): OwnedUnit("spear_goblin", 3), ARCHER: OwnedUnit("archer", 1, "dagger")})


def deploy(st):
    return ScreenObservation(mode=ScreenMode.DEPLOY, round_number=st.round_number,
                             team_cap=st.team_cap, team_deployed=len(st.board), time_left=25,
                             player_hp=8, elixir=0, board_slots={
                                 h: SlotReading(True, u.stars, u.troop_id, bool(u.item_id))
                                 for h, u in st.board.items()})


class DuchessSessionTests(unittest.TestCase):
    def test_bad_cap_cannot_empty_board_after_allied_advance(self):
        tr = ShadowStateTracker(ruler="dagger_duchess")
        tr.state = team()
        tr._apply_quest_reward("team_size")
        st = tr.state
        st.round_number = 7
        brain = RoyaleKingBrain(duchess_logic=True)
        for cap, deployed in [(1, 2), (1, 3), (6, 6), (None, None)]:
            obs = replace(deploy(st), team_cap=cap, team_deployed=deployed)
            tr.reconcile(obs)
            self.assertEqual(st.team_cap, 7)
            self.assertEqual(len(st.board), 6)
            self.assertNotEqual(brain.choose_action(obs, st).kind, ActionKind.BOARD_TO_BENCH)
        tr.reset()
        self.assertEqual(tr.state.team_cap, 2)

    def test_bronze_star_under_purple_animation(self):
        patch_hsv = np.zeros((15, 24, 3), np.uint8)
        patch_hsv[:10, :15] = [142, 180, 210]
        patch_hsv[4:10, 17:23] = [9, 170, 205]
        self.assertEqual(_classify_stars(patch_hsv), 1)
        patch_hsv[:] = 0
        patch_hsv[3:12, 2:20] = [142, 180, 210]
        self.assertEqual(_classify_stars(patch_hsv), 4)

    def test_restore_carrier_and_move_dagger_to_pekka(self):
        tr = ShadowStateTracker(ruler="dagger_duchess")
        tr.state = st = team()
        st.board[ARCHER].item_id = None
        st.inventory_item_id = "dagger"
        tr.record_action(BotAction(ActionKind.EQUIP_ITEM, target_hex=ARCHER))
        st.board[ARCHER].item_id = "unknown_item"
        obs = deploy(st)
        tr.reconcile(obs)
        self.assertEqual(st.board[ARCHER].item_id, "dagger")
        brain = RoyaleKingBrain(duchess_logic=True)
        move = brain.choose_action(obs, st)
        self.assertEqual((move.kind, move.source_hex), (ActionKind.UNEQUIP_ITEM, ARCHER))
        tr.record_action(move, obs)
        reapply = brain.choose_action(replace(deploy(st), has_inventory_item=True, inventory_item_id="dagger"), st)
        self.assertEqual((reapply.kind, reapply.target_hex), (ActionKind.EQUIP_ITEM, PEKKA))
        tr.reset()
        self.assertIsNone(tr._last_dagger_carrier)

    def test_hidden_recruit_and_developed_reserve(self):
        st = team()
        obs = ScreenObservation(mode=ScreenMode.QUEST_CHOICE, quest_options=(
            QuestOption(0, "hidden_recruit", confidence=0.85), QuestOption(1, "team_size", confidence=0.9)))
        brain = RoyaleKingBrain()
        # +1 team size beats Hidden Recruit with or without a developed reserve (2026-12-16).
        self.assertEqual(brain.choose_action(obs, st).quest_index, 1)
        st.bench[0] = OwnedUnit("mega_knight", 3)
        self.assertEqual(brain.choose_action(obs, st).quest_index, 1)
        env = FourPlayerLobbyEnv([RoyaleKingBrain() for _ in range(4)], seed=21)
        seat = env.seats[0]
        with patch.object(env, "_add_unit_with_cascade") as grant:
            env._apply_quest_reward(seat, "hidden_recruit")
            self.assertIn(grant.call_args.args[1], QUEST_UNLOCK_TROOP_IDS)
            self.assertEqual(grant.call_args.kwargs["stars"], 3)

    def test_failed_drag_never_commits_or_returns_dagger(self):
        tr = ShadowStateTracker(ruler="dagger_duchess")
        tr.state = st = team()
        st.team_cap = 5
        before = replace(deploy(st), team_deployed=6, bench_slots=(SlotReading(),) * 5)
        window, layout, reader = Mock(), Mock(), Mock()
        bounds = (0, 0, 608, 1094)
        window.capture.return_value = (np.ones((2, 2, 3), dtype=np.uint8), bounds)
        reader.read.return_value = before
        bot = MergeTacticsBot(window=window, tracker=tr, reader=reader, layout=layout, sleep_fn=lambda _: None)
        layout.bench_slot_centers = [(0.2, 0.8)] * 5
        move = BotAction(ActionKind.BOARD_TO_BENCH, source_hex=ARCHER, bench_slot=0)
        with patch.object(bot, "_live_board_reader", return_value=True):
            self.assertFalse(bot.execute_action(move, bounds, replace(before, team_cap=6)))
            window.drag.assert_not_called()
            self.assertFalse(bot.execute_action(move, bounds, before))
            window.drag.assert_called_once()
            self.assertEqual(st.board[ARCHER].item_id, "dagger")
            self.assertIsNone(st.inventory_item_id)
            self.assertIsNone(st.bench[0])
            reader.read.return_value = replace(before, board_slots={h: u for h, u in before.board_slots.items()
                                                                  if h != ARCHER},
                                               bench_slots=(SlotReading(True, 1, "archer"),) + (SlotReading(),) * 4)
            bot._drag_settle_until = 0.0  # a later retry, after the failed drop settled
            self.assertTrue(bot.execute_action(move, bounds, before))
            self.assertEqual(st.inventory_item_id, "dagger")
            self.assertNotIn(ARCHER, st.board)
            self.assertEqual(st.bench[0].troop_id, "archer")


@unittest.skipUnless((FRAMES / "f1194_m3_r6_act_choose_quest.jpg").is_file(), "Local replay missing")
class RecordedFrameTests(unittest.TestCase):
    def test_original_frames(self):
        reader = ScreenReader()

        def read(n):
            path = next(FRAMES.glob(f"f{n:04d}_*.jpg"))
            return reader.read(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB))

        self.assertNotEqual(read(1).mode, ScreenMode.QUEST_CHOICE)
        for n in (22, 23, 24, 117, 118, 119, 226, 227, 228, 283, 284, 285, 804):
            self.assertFalse(read(n).damage_panel_open, n)
        self.assertEqual(read(918).team_cap, 2)
        self.assertEqual(read(922).team_cap, 2)
        self.assertEqual(read(1087).bench_slots[1].stars, 1)
        brain = RoyaleKingBrain(duchess_logic=True)
        st = team()
        self.assertEqual(brain.choose_action(read(1151), st).kind, ActionKind.UNEQUIP_ITEM)
        quest = read(1194)
        self.assertEqual([opt.reward_id for opt in quest.quest_options], ["hidden_recruit", "team_size"])
        self.assertEqual(brain.choose_action(quest, st).quest_index, 1)
        for n, d in [(1205, 6), (1208, 7), (1215, 5), (1230, 3), (1258, 6), (1334, 4)]:
            badge = read(n)
            self.assertEqual((badge.team_deployed, badge.team_cap), (d, 7))
