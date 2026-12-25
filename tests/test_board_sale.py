"""Selling a fielded unit through its popup, and rounds that must not stand still.

From recorded matches: the planner asked to drag a unit from the board to the bench before
selling it. The live bot refuses that drag for a team within its cap, so the same request came
back on every frame and 47 of 72 rounds stopped there.
"""
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

import mt_brain
from contracts import (ActionKind as K, BotAction, HexCoord, MatchShadowState, OpponentSlotReading, OwnedUnit,
                       ScreenMode, ScreenObservation, ShopOffer, SlotReading)
from mt_actions import Pending, board_sale_evidence, is_board_sale
from mt_brain import RoyaleKingBrain, use_board_values
from mt_data import TROOPS
from mt_field_env import FieldLobbyEnv
from mt_layout import DEFAULT_LAYOUT
from mt_state import ShadowStateTracker

BOUNDS = (0, 0, 608, 1094)
FRONT, SIDE, BACK = HexCoord(0, 2), HexCoord(0, 1), HexCoord(3, 2)
SALE = BotAction(K.SELL_BENCH, source_hex=SIDE)
FRAMES = Path(__file__).resolve().parents[1] / "runs/flight_recorder"


def see(u):
    return SlotReading(True, u.stars, u.troop_id, bool(u.item_id)) if u else SlotReading()


def scene(elixir=1, shop=("mega_knight", "witch", "bandit"), rnd=3):
    """A full team, an empty bench and a shop that only a sale can pay for."""
    board = {FRONT: OwnedUnit("pekka", 2, "dagger"), SIDE: OwnedUnit("stab_goblin", 2),
             BACK: OwnedUnit("archer", 2), HexCoord(3, 1): OwnedUnit("bomber", 2)}
    state = MatchShadowState(ruler="dagger_duchess", round_number=rnd, player_hp=8, team_cap=4, board=board)
    obs = ScreenObservation(
        mode=ScreenMode.DEPLOY, round_number=rnd, time_left=20, elixir=elixir, player_hp=8, team_cap=4,
        team_deployed=4, bench_slots=(SlotReading(),) * 5, board_slots={h: see(u) for h, u in board.items()},
        shop=tuple(ShopOffer(i, t, TROOPS[t].cost, TROOPS[t].cost <= elixir) for i, t in enumerate(shop)),
        opponents=tuple(OpponentSlotReading(slot=i, hp=8) for i in range(1, 4)))
    return obs, state


def make_bot(state):
    from mt_bot import MergeTacticsBot
    tracker = ShadowStateTracker(ruler="dagger_duchess")
    tracker.state = state
    window, reader = Mock(), Mock()
    window.capture.return_value = (np.ones((2, 2, 3), dtype=np.uint8), BOUNDS)
    window.key_down.return_value = window.manual_input.return_value = False
    bot = MergeTacticsBot(window, reader, Mock(), tracker, DEFAULT_LAYOUT, sleep_fn=lambda _: None,
                          time_fn=lambda: 100.0)
    bot._live_board_reader = lambda: True
    return bot


class SaleThroughPopup(unittest.TestCase):
    def sell(self, stars=2, unequip=None, button=(.7, .5), popup=True):
        obs, state = scene()
        bot = make_bot(state)
        bot.reader.read.return_value = replace(obs, unit_popup_open=popup)
        bot._detect_unit_popup_stars = lambda _: stars
        bot._select_unit_sell_button = lambda *_, **__: button
        with patch("mt_bot.find_unequip_button", return_value=unequip):
            sold = bot.execute_action(SALE, BOUNDS, obs)
        return sold, bot, [c.args[1] for c in bot.window.tap.call_args_list]

    def test_matching_popup_is_sold(self):
        sold, bot, taps = self.sell()
        self.assertTrue(sold)
        self.assertEqual(taps, [DEFAULT_LAYOUT.hex_center(SIDE), (.7, .5)])
        self.assertNotIn(SIDE, bot.tracker.state.board)
        self.assertEqual(len(bot.tracker.state.board), 3)
        bot.window.drag.assert_not_called()

    def test_other_popups_are_closed_without_a_sale(self):
        for case in (dict(stars=3), dict(stars=None), dict(unequip=(.8, .5)), dict(button=None)):
            with self.subTest(**case):
                sold, bot, taps = self.sell(**case)
                self.assertFalse(sold)
                self.assertEqual(taps[1:], [DEFAULT_LAYOUT.unit_popup_dismiss_point])
                self.assertIn(SIDE, bot.tracker.state.board)
                self.assertGreater(bot._board_sale_cooldown[SIDE], 100.0)

    def test_no_popup_means_no_second_tap(self):
        sold, bot, taps = self.sell(popup=False)
        self.assertFalse(sold)
        self.assertEqual(len(taps), 1)

    def test_protected_units_are_never_tapped(self):
        obs, state = scene()
        self.assertTrue(board_sale_evidence(state, obs, SIDE))
        self.assertFalse(board_sale_evidence(state, obs, FRONT))                       # carries the dagger
        self.assertFalse(board_sale_evidence(state, replace(obs, mode=ScreenMode.BATTLE), SIDE))
        for seen in (SlotReading(True, 3, "stab_goblin"), SlotReading(True, 2, "bandit"),
                     SlotReading(True, 2, None), SlotReading(True, 2, "stab_goblin", True), SlotReading()):
            other = replace(obs, board_slots={**obs.board_slots, SIDE: seen})
            self.assertFalse(board_sale_evidence(state, other, SIDE), seen)
            bot = make_bot(state)
            self.assertFalse(bot.execute_action(SALE, BOUNDS, other))
            bot.window.tap.assert_not_called()

    def test_refund_confirms_the_sale(self):
        obs, _ = scene(elixir=1)
        gone = {h: u for h, u in obs.board_slots.items() if h != SIDE}
        sale = Pending(1, SALE, obs, 100.0)
        self.assertEqual(sale.outcome(replace(obs, elixir=4, board_slots=gone), 100.1), "confirmed")
        self.assertEqual(sale.outcome(replace(obs, elixir=4), 100.1), "pending")       # model still fading
        self.assertEqual(sale.outcome(replace(obs, elixir=4), 100.6), "confirmed")
        self.assertNotEqual(sale.outcome(replace(obs, board_slots=gone), 100.6), "confirmed")

    def test_loop_waits_for_the_refund(self):
        """The unit leaves the tracker only when the refund shows; a lost sale is not repeated at once."""
        for paid in (True, False):
            with self.subTest(paid=paid):
                obs, state = scene()
                bot = make_bot(state)
                clock = [100.0]
                bot._time = lambda: clock[0]
                bot.brain.choose_action.return_value = SALE
                bot._detect_unit_popup_stars = lambda _: 2
                bot._select_unit_sell_button = lambda *_, **__: (.7, .5)
                bot.reader.read.side_effect = [obs, replace(obs, unit_popup_open=True)]
                with patch("mt_bot.find_unequip_button", return_value=None):
                    self.assertTrue(bot.step()[2])
                self.assertIn(SIDE, bot.tracker.state.board)
                bot.brain.choose_action.return_value = BotAction(K.WAIT)
                gone = {h: u for h, u in obs.board_slots.items() if h != SIDE}
                after = replace(obs, elixir=4, board_slots=gone, team_deployed=3) if paid else obs
                bot.reader.read.side_effect, bot.reader.read.return_value = None, after
                clock[0] = 100.6
                bot.step()
                self.assertEqual(SIDE in bot.tracker.state.board, not paid)
                self.assertEqual(SIDE in bot._board_sale_cooldown, not paid)

    @unittest.skipUnless((FRAMES / "session_rec39/frames").is_dir(), "Local recordings missing")
    def test_recorded_popups(self):
        import cv2
        from mt_bot import find_unequip_button
        from mt_vision import ScreenReader
        bot, reader = make_bot(scene()[1]), ScreenReader()
        for name, stars, on_sale in (("session_rec39/frames/f1459_*", 1, True),   # Princess
                                     ("session_rec42/frames/f3177_*", 2, True),   # Goblin
                                     ("session_rec33/frames/f3040_*", 2, False)): # fight begins: grey
            path = next(FRAMES.glob(name), None)
            if path is None:
                continue
            frame = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            with self.subTest(frame=path.name):
                self.assertTrue(reader.read(frame).unit_popup_open)
                self.assertEqual(bot._detect_unit_popup_stars(frame), stars)
                self.assertIsNone(find_unequip_button(frame))
                self.assertEqual(bot._select_unit_sell_button(frame, -1) is not None, on_sale)


class PlanGoesOn(unittest.TestCase):
    def setUp(self):
        self.addCleanup(use_board_values, mt_brain._BOARD_VALUES is not None)
        self.brain = RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False)
        self.brain.enable_match_planner()

    def test_planner_never_benches_a_unit_to_sell_it(self):
        obs, state = scene()
        a = self.brain.choose_action(obs, state)
        self.assertTrue(is_board_sale(a), a)
        self.assertNotEqual(a.source_hex, FRONT)

    def test_refused_sale_leads_to_another_plan(self):
        obs, state = scene()
        asked = set()
        for _ in range(4):
            a = self.brain.choose_action(obs, state)
            if not is_board_sale(a):
                break
            self.assertNotIn(a.source_hex, asked)
            asked.add(a.source_hex)
            self.brain.blocked_sales = frozenset(asked)
        self.assertTrue(asked)
        self.assertFalse(is_board_sale(a))

    def test_live_loop_reports_refusals_and_a_spent_reshuffle_budget(self):
        obs, state = scene()
        bot = make_bot(state)
        bot.brain = self.brain
        bot._board_sale_cooldown = {SIDE: 102.0, BACK: 99.0}
        bot._sell_cooldown_until = {4: 101.0}
        bot._shuffle_frozen, bot._shuffle_round_key = True, (bot.tracker.match_generation, 3)
        bot._share_refusals(3, 100.0)
        self.assertEqual(self.brain.blocked_sales, {SIDE, 4})
        self.assertTrue(self.brain.reshuffles_frozen)
        bot._share_refusals(4, 100.0)
        self.assertFalse(self.brain.reshuffles_frozen)

    def test_frozen_reshuffles_do_not_return_swaps(self):
        obs, state = scene(elixir=0, shop=())
        state.bench[0] = OwnedUnit("mega_knight", 3)
        obs = replace(obs, bench_slots=(see(state.bench[0]),) + (SlotReading(),) * 4)
        self.assertEqual(self.brain.choose_action(obs, state).kind, K.BENCH_TO_BOARD)
        self.brain.reshuffles_frozen = True
        self.assertNotEqual(self.brain.choose_action(obs, state).kind, K.BENCH_TO_BOARD)


class LeagueFollowsLiveRules(unittest.TestCase):
    def env(self):
        env = FieldLobbyEnv(RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False), seed=5)
        rt = env.seats[env.hero]
        env._clock = 30.0
        rt.state.board.clear()
        rt.state.team_cap = 2
        return env, rt

    def test_bench_drag_needs_a_surplus_unit(self):
        env, rt = self.env()
        rt.state.board.update({FRONT: OwnedUnit("knight"), BACK: OwnedUnit("archer")})
        drag = BotAction(K.BOARD_TO_BENCH, source_hex=FRONT, bench_slot=0)
        self.assertFalse(env._action_lands(rt, drag))
        rt.state.team_cap = 1
        env.turn_rng.random = lambda: .99
        self.assertTrue(env._action_lands(rt, drag))

    def test_purchase_below_the_cap_is_fielded(self):
        env, rt = self.env()
        rt.state.bench[:] = [None] * 5
        for tid, cell in (("knight", FRONT), ("archer", BACK)):
            env._add_unit_with_cascade(rt, tid, stars=1, from_pool=True)
            self.assertEqual(rt.state.board[cell].troop_id, tid)
        env._add_unit_with_cascade(rt, "bomber", stars=1, from_pool=True)
        self.assertEqual(rt.state.bench[0].troop_id, "bomber")

    def test_rivals_follow_the_shift(self):
        def power(shift):
            env = FieldLobbyEnv(RoyaleKingBrain(search_budget_ms=0, load_default_nnue=False), seed=5, rival_shift=shift)
            rt = env.seats[(env.hero + 1) % 4]
            return np.mean([env._draw_board(rt, r)["power"] for r in range(1, 9) for _ in range(20)])
        self.assertLess(power(-1.), power(1.))


if __name__ == "__main__":
    unittest.main()
