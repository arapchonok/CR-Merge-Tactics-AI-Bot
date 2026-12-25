"""Regression cases for actions that were still animating or misidentified in Flight Recorder."""
from dataclasses import replace
import unittest
from unittest.mock import Mock

import numpy as np

from contracts import (ActionKind as K, BotAction, HexCoord, OwnedUnit, QuestOption, ScreenMode,
                       ScreenObservation, ShopOffer, SlotReading)
from mt_actions import EMERGENCY_HIGH_STAR_SALE
from mt_bot import MergeTacticsBot
from mt_layout import DEFAULT_LAYOUT
from mt_state import ShadowStateTracker


BOUNDS = (0, 0, 608, 1094)
CELL, FRONT = HexCoord(3, 0), HexCoord(0, 2)
SWAP = BotAction(K.BENCH_TO_BOARD, bench_slot=3, target_hex=CELL)
EMPTY = (SlotReading(),) * 5


def bench(tid, stars=1):
    return EMPTY[:3] + (SlotReading(True, stars, tid),) + EMPTY[4:]


def scene():
    return ScreenObservation(mode=ScreenMode.DEPLOY, round_number=3, time_left=15,
                             team_cap=4, team_deployed=4, elixir=3,
                             board_slots={CELL: SlotReading(True, 1, "bomber")},
                             bench_slots=bench("firecracker"), shop=(ShopOffer(0, "knight", 2, True),))


def make_bot():
    tracker = ShadowStateTracker(ruler="dagger_duchess")
    tracker.state.board[CELL] = OwnedUnit("bomber")
    tracker.state.bench[3] = OwnedUnit("firecracker")
    tracker.state.round_number = 3
    tracker.state.team_cap = 4
    reader, window, brain = Mock(), Mock(), Mock()
    window.capture.return_value = (np.ones((2, 2, 3), dtype=np.uint8), BOUNDS)
    window.key_down.return_value = window.manual_input.return_value = False
    brain.choose_action.return_value = BotAction(K.WAIT)
    bot = MergeTacticsBot(window, reader, brain, tracker, DEFAULT_LAYOUT,
                          sleep_fn=lambda _: None, time_fn=lambda: 100.0)
    bot._live_board_reader = lambda: True
    return bot


class SettledInputTests(unittest.TestCase):
    def test_disappearing_bench_is_not_a_swap(self):
        # From a recorded match. The original Bomber stayed in place.
        bot = make_bot()
        bot.reader.read.return_value = replace(scene(), bench_slots=EMPTY)
        self.assertFalse(bot.execute_action(SWAP, BOUNDS, scene()))
        self.assertEqual(bot._last_drag_outcome, "failed")
        self.assertEqual(bot.tracker.state.board[CELL].troop_id, "bomber")

    def test_incomplete_swap_waits_for_both_units(self):
        bot = make_bot()
        first = replace(scene(), bench_slots=EMPTY)
        landed = replace(scene(), bench_slots=bench("bomber"),
                         board_slots={CELL: SlotReading(True, 1, "firecracker")})
        bot.reader.read.side_effect = [first, landed]
        self.assertTrue(bot.execute_action(SWAP, BOUNDS, scene()))
        self.assertEqual(bot.reader.read.call_count, 2)
        self.assertEqual(bot._last_drag_outcome, "ok")

    def test_changed_slot_after_buy_replans(self):
        for fresh in (replace(scene(), bench_slots=bench("pekka")),
                      replace(scene(), board_slots={CELL: SlotReading(True, 2, "bomber")}),
                      replace(scene(), round_number=4)):
            with self.subTest(fresh=fresh):
                bot = make_bot()
                bot._last_buy_exec_ts = 99.9
                bot.reader.read.return_value = fresh
                self.assertFalse(bot.execute_action(SWAP, BOUNDS, scene()))
                bot.window.drag.assert_not_called()

    def test_badge_changed_while_waiting_for_drop(self):
        bot = make_bot()
        bot._drag_settle_until = 100.3
        before = replace(scene(), team_deployed=5)
        bot.reader.read.return_value = replace(before, team_cap=5)
        move = BotAction(K.BOARD_TO_BENCH, source_hex=CELL, bench_slot=0)
        self.assertFalse(bot.execute_action(move, BOUNDS, before))
        bot.window.drag.assert_not_called()

    def test_no_stale_input_after_transition(self):
        for action in (SWAP, BotAction(K.MOVE_ON_BOARD, source_hex=CELL, target_hex=FRONT),
                       BotAction(K.BUY_SHOP, shop_slot=0)):
            with self.subTest(action=action.kind):
                bot = make_bot()
                bot._drag_settle_until = 100.3
                bot._last_buy_exec_ts = 99.9
                bot.reader.read.return_value = replace(scene(), mode=ScreenMode.BATTLE)
                self.assertFalse(bot.execute_action(action, BOUNDS, scene()))
                bot.window.drag.assert_not_called()
                bot.window.tap.assert_not_called()

    def test_emergency_sale_must_match_popup(self):
        action = BotAction(K.SELL_BENCH, reason=EMERGENCY_HIGH_STAR_SALE, bench_slot=3)
        pre = replace(scene(), bench_slots=bench("firecracker", 3))
        for popup_stars, post, allowed in ((4, EMPTY, False), (None, EMPTY, False),
                                            (3, bench("pekka", 3), False), (3, EMPTY, True)):
            with self.subTest(popup=popup_stars, post=post):
                bot = make_bot()
                bot.tracker.state.bench[3].stars = 3
                bot.reader.read.return_value = replace(pre, mode=ScreenMode.UNIT_POPUP,
                                                       unit_popup_open=True, bench_slots=post)
                bot._detect_unit_popup_stars = lambda _: popup_stars
                bot._select_unit_sell_button = lambda *a, **k: DEFAULT_LAYOUT.unit_sell_button
                self.assertEqual(bot.execute_action(action, BOUNDS, pre), allowed)
                expected = DEFAULT_LAYOUT.unit_sell_button if allowed else DEFAULT_LAYOUT.unit_popup_dismiss_point
                self.assertEqual(bot.window.tap.call_args.args[-1], expected)


class DuchessReconciliationTests(unittest.TestCase):
    def test_quest_axe_mistaken_for_second_dagger(self):
        # From a recorded match: axe in inventory, dagger on Ghost.
        bot = make_bot()
        tracker = bot.tracker
        tracker.state.board[FRONT] = OwnedUnit("royal_ghost", 1, "dagger")
        quest = ScreenObservation(mode=ScreenMode.QUEST_CHOICE,
                                  quest_options=(QuestOption(0, "valkyries_axe"),))
        tracker.record_action(BotAction(K.CHOOSE_QUEST, quest_index=0), quest)
        misread = replace(scene(), inventory_item_id="dagger", has_inventory_item=True,
                          board_slots={**scene().board_slots, FRONT: SlotReading(True, 1, "royal_ghost", True)})
        bot.reader.read.return_value = misread
        bot.step()
        self.assertEqual(bot.brain.choose_action.call_args.args[0].inventory_item_id, "valkyries_axe")
        self.assertEqual(tracker.state.inventory_item_id, "valkyries_axe")
        self.assertEqual(misread.inventory_item_id, "dagger")
        tracker.record_action(BotAction(K.EQUIP_ITEM, target_hex=CELL), misread)
        self.assertEqual(tracker.state.board[CELL].item_id, "valkyries_axe")
        self.assertEqual(tracker.state.board[FRONT].item_id, "dagger")
        tracker.state.inventory_item_id = None
        tracker.reconcile(misread)
        self.assertEqual(tracker.state.inventory_item_id, "dagger")

    def test_duchess_missing_cap_tracks_accepted_round_only(self):
        tracker = ShadowStateTracker(ruler="dagger_duchess")
        for rnd, badge, expected in ((1, None, 2), (2, 3, 3), (3, None, 4), (9, None, 4)):
            tracker.reconcile(ScreenObservation(mode=ScreenMode.DEPLOY, round_number=rnd, team_cap=badge))
            self.assertEqual(tracker.state.team_cap, expected)
