"""Regressions from a recorded match. No live window or input required."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import cv2

from contracts import (ActionKind as K, ArenaOrb, BotAction, HexCoord as H, MatchShadowState,
                       OpponentSlotReading as Opp, OwnedUnit, QuestOption, ScreenMode as M,
                       ScreenObservation as Obs, ShopOffer, SlotReading as Slot)
from mt_actions import Pending
from mt_bot import MergeTacticsBot
from mt_brain import RoyaleKingBrain
from mt_layout import DEFAULT_LAYOUT
from mt_position import DiveRisk, incoming, matchup_slot
from mt_search import refine
from mt_state import ShadowStateTracker
from mt_vision import ScreenReader
from tools.duchess import audit, replay
from tools.train_selfplay import extract_flight_recorder_combats


SESSION = Path(__file__).resolve().parents[1] / "runs/flight_recorder/session_rec20"


def bot_for(frames, actions, tracker=None):
    window, reader, brain = Mock(), Mock(), Mock()
    window.key_down.return_value = window.manual_input.return_value = False
    window.capture.return_value = (None, (0, 0, 608, 1094))
    reader.read.side_effect = frames
    brain.choose_action.side_effect = actions
    return MergeTacticsBot(window, reader, brain, tracker or ShadowStateTracker(ruler="dagger_duchess"),
                           DEFAULT_LAYOUT, ruler="dagger_duchess", sleep_fn=lambda dt: None)


class ActionEvidence(unittest.TestCase):
    def test_battle_reward_committed_once_after_dialog(self):
        modal = Obs(mode=M.QUEST_CHOICE, quest_options=(QuestOption(0, "steady_income"), QuestOption(1, "knight")))
        battle = Obs(mode=M.BATTLE, round_number=1, elixir=3)
        choice = BotAction(K.CHOOSE_QUEST, quest_index=0)
        tx = Pending(1, choice, modal, 0)
        self.assertNotEqual(tx.outcome(replace(battle, quest_fading_in=True), .9), "confirmed")
        self.assertNotEqual(tx.outcome(Obs(mode=M.UNKNOWN), .9), "confirmed")
        bot = bot_for([modal, battle, battle], [choice, BotAction(K.WAIT), BotAction(K.WAIT)])
        self.assertTrue(bot.step()[2])
        self.assertFalse(bot.tracker.state.chosen_quests)
        bot.step()
        bot.step()
        self.assertEqual(bot.tracker.state.chosen_quests, ["steady_income"])
        self.assertEqual(bot.tracker.state.steady_income_rounds, 5)
        bot.window.tap.assert_called_once()

    def test_battle_buy_requires_evidence(self):
        before = Obs(mode=M.BATTLE, round_number=3, elixir=3,
                     shop=(ShopOffer(0, "knight", 2, True), ShopOffer(1), ShopOffer(2)))
        buy = BotAction(K.BUY_SHOP, shop_slot=0)
        tx = Pending(1, buy, before, 0)
        after = replace(before, elixir=1)
        self.assertEqual(tx.outcome(after, .1), "confirmed")
        self.assertEqual(tx.outcome(before, .9), "unchanged")
        for bad in (replace(after, bench_full_banner=True), replace(after, round_number=4),
                    replace(before, shop=(ShopOffer(0, "unknown"), ShopOffer(1), ShopOffer(2)))):
            self.assertNotEqual(tx.outcome(bad, .9), "confirmed")
        bot = bot_for([before, after], [buy, BotAction(K.WAIT)])
        with patch.object(bot.tracker, "record_action", wraps=bot.tracker.record_action) as calls:
            bot.step()
            bot.step()
            self.assertEqual([a.args[0].kind for a in calls.call_args_list].count(K.BUY_SHOP), 1)

    def test_confirmed_battle_duplicate_merges_only_on_return_to_deploy(self):
        tr = ShadowStateTracker(ruler="dagger_duchess")
        tr.state.board[H(0, 0)] = OwnedUnit("royal_ghost", 1, "dagger")
        before = Obs(mode=M.BATTLE, round_number=1, elixir=3,
                     shop=(ShopOffer(0, "royal_ghost", 3, True, True), ShopOffer(1), ShopOffer(2)))
        tr.record_action(BotAction(K.BUY_SHOP, shop_slot=0), before)
        tr.reconcile(replace(before, elixir=0))
        self.assertEqual(tr.state.board[H(0, 0)].stars, 1)
        self.assertEqual(tr.state.bench[0].troop_id, "royal_ghost")
        tr.reconcile(Obs(mode=M.DEPLOY, round_number=2,
                         board_slots={H(0, 0): Slot(True, 2, "royal_ghost", True)}))
        self.assertEqual(tr.state.board[H(0, 0)].stars, 2)
        self.assertEqual(tr.state.board[H(0, 0)].item_id, "dagger")
        self.assertIsNone(tr.state.bench[0])

    def test_full_shadow_bench_never_modifies_the_fighting_army(self):
        tr = ShadowStateTracker(ruler="dagger_duchess")
        tr.state.board[H(0, 0)] = OwnedUnit("royal_ghost", 1, "dagger")
        tr.state.bench[:] = [OwnedUnit(t) for t in ("knight", "archer", "bandit", "pekka", "witch")]
        before = Obs(mode=M.BATTLE, round_number=1, elixir=3,
                     shop=(ShopOffer(0, "royal_ghost", 3, True, True), ShopOffer(1), ShopOffer(2)))
        tr.record_action(BotAction(K.BUY_SHOP, shop_slot=0), before)
        self.assertEqual(tr.state.board[H(0, 0)].stars, 1)
        self.assertTrue(all(tr.state.bench))

    def test_orb_and_scout_require_actual_change(self):
        before = Obs(mode=M.BATTLE, arena_orbs=(ArenaOrb("blue", (.25, .6)),))
        tx = Pending(2, BotAction(K.COLLECT_ORB), before, 0)
        self.assertEqual(tx.outcome(replace(before, arena_orbs=()), .2), "confirmed")
        tx = Pending(3, BotAction(K.SCOUT_OPPONENT, opponent_slot=2), before, 0)
        self.assertEqual(tx.outcome(replace(before, mode=M.DEPLOY), 1), "unknown")
        self.assertEqual(replace(tx, verified_inline=True).outcome(before, .01), "confirmed")

    def test_drag_does_not_confirm_same_identity_without_a_move(self):
        a, b = H(0, 1), H(0, 2)
        one, two = Slot(True, 1, "knight"), Slot(True, 2, "knight")
        before = Obs(mode=M.DEPLOY, board_slots={a: one, b: two})
        tx = Pending(1, BotAction(K.MOVE_ON_BOARD, source_hex=a, target_hex=b), before, 0)
        self.assertEqual(tx.outcome(before, 1), "unchanged")
        self.assertEqual(tx.outcome(replace(before, board_slots={a: two, b: one}), .2), "confirmed")
        wrong = replace(before, board_slots={a: two, b: Slot(True, 1, "archer")})
        self.assertNotEqual(tx.outcome(wrong, .9), "confirmed")
        tx = Pending(2, BotAction(K.BOARD_TO_BENCH, source_hex=a), before, 0)
        self.assertEqual(tx.outcome(before, 1), "unchanged")

    def test_manual_pause_waits_for_own_board(self):
        now = [0.]
        window = Mock()
        window.manual_input.side_effect = [True, False, False, False, False]
        bot = MergeTacticsBot(window=window, time_fn=lambda: now[0])
        deploy = Obs(mode=M.DEPLOY, round_number=3, board_slots={H(0, 1): Slot(True, 2, "knight")})
        self.assertTrue(bot._manual_gate(deploy, None))
        now[0] = 1.99
        self.assertTrue(bot._manual_gate(deploy, None))
        now[0] = 2.
        bot._manual_gate(Obs(mode=M.SCOUTING), None)
        self.assertTrue(bot._manual_board_due)
        self.assertTrue(bot._manual_gate(deploy, None))
        self.assertFalse(bot._manual_gate(deploy, None))
        self.assertEqual(bot.tracker.state.board[H(0, 1)].troop_id, "knight")
        window.tap.assert_not_called()


class Matchup(unittest.TestCase):
    def setUp(self):
        self.st = MatchShadowState(ruler="dagger_duchess", round_number=4, team_cap=4, board={
            H(0, 1): OwnedUnit("knight", 2), H(0, 2): OwnedUnit("mega_knight", 2),
            H(3, 0): OwnedUnit("archer_queen", 2, "dagger"), H(3, 1): OwnedUnit("firecracker")})
        self.obs = Obs(mode=M.DEPLOY, round_number=4, team_cap=4, team_deployed=4,
                       time_left=14, player_hp=7, elixir=0,
                       opponents=(Opp(0, is_self=True), Opp(1, is_next_opponent=True),
                                  Opp(2, popup_trait_id="assassin"), Opp(3)),
                       board_slots={h: Slot(True, u.stars, u.troop_id, bool(u.item_id))
                                    for h, u in self.st.board.items()})
        self.brain = RoyaleKingBrain(load_default_nnue=False, duchess_search=True, search_budget_ms=0)
        self.divers = {H(0, 0): Slot(True, 2, "royal_ghost"), H(0, 1): Slot(True, 2, "bandit")}

    def test_scout_primary_before_rearranging_even_after_two_other_peeks(self):
        self.st.scouted_slots_this_round = {2, 3}
        self.st.lobby_has_assassins = True
        self.st.opponent_traits_seen[2] = {"assassin"}
        act = self.brain.choose_action(self.obs, self.st)
        self.assertEqual((act.kind, act.opponent_slot), (K.SCOUT_OPPONENT, 1))
        self.assertIsNone(self.brain._duchess_scout(replace(self.obs, time_left=3), self.st, 4, 0))

    def test_wrong_unknown_ambiguous_stale_or_new_round_cannot_arm_bait(self):
        self.st.lobby_has_assassins = True
        self.st.next_opponent_has_assassins = True
        wrong = replace(self.obs, scouted_opponent_slot=2, scouted_board_slots=self.divers)
        self.assertFalse(self.brain._with_current_scout(wrong, self.st).scouted_board_slots)
        no_mark = replace(self.obs, opponents=(Opp(0, is_self=True), Opp(1), Opp(2), Opp(3)))
        self.assertIsNone(matchup_slot(no_mark, self.st))
        self.assertFalse(self.brain._has_assassin_threat(self.st))
        self.assertFalse(self.brain._with_current_scout(no_mark, self.st).scouted_board_slots)
        self.assertIsNone(matchup_slot(replace(self.obs, opponents=(Opp(1, is_next_opponent=True),
                                                                    Opp(2, is_next_opponent=True))), self.st))
        right = replace(wrong, scouted_opponent_slot=1)
        self.assertTrue(self.brain._with_current_scout(right, self.st).scouted_board_slots)
        self.assertFalse(self.brain._with_current_scout(replace(self.obs, round_number=5), self.st).scouted_board_slots)
        self.assertFalse(self.brain._with_current_scout(replace(right, scout_age=18.), self.st).scouted_board_slots)
        root = BotAction(K.WAIT)
        self.assertEqual(refine(wrong, self.st, root, (Mock(),), None), (root, None))

    def test_next_slot_memory_expires_and_another_scout_cannot_replace_it(self):
        tr = ShadowStateTracker(ruler="dagger_duchess")
        tr.state = self.st
        tr.reconcile(self.obs)
        tr.reconcile(replace(self.obs, mode=M.SCOUTING, scouted_board_slots=self.divers, scouted_opponent_slot=2))
        self.assertFalse(tr.state.next_opponent_has_assassins)
        no_mark = replace(self.obs, opponents=(Opp(0, is_self=True), Opp(1), Opp(2), Opp(3)))
        self.assertEqual(matchup_slot(no_mark, tr.state), 1)
        self.assertIsNone(matchup_slot(replace(no_mark, round_number=5), tr.state))
        tr.reconcile(replace(self.obs, mode=M.SCOUTING, scouted_board_slots=self.divers, scouted_opponent_slot=1))
        self.assertTrue(tr.state.next_opponent_has_assassins)
        tr.reconcile(replace(self.obs, mode=M.SCOUTING, scouted_board_slots={H(0, 1): Slot(True, 2, "archer")},
                             scouted_opponent_slot=1))
        self.assertFalse(tr.state.next_opponent_has_assassins)

    def test_ghost_scout_does_not_pollute_last_survivor(self):
        tr = ShadowStateTracker(ruler="dagger_duchess")
        tr.state = self.st
        bar = (Opp(0, is_self=True), Opp(1), Opp(2, alive=False, hp=0),
               Opp(3, alive=False, hp=0, is_next_opponent=True))
        tr.reconcile(replace(self.obs, mode=M.SCOUTING, opponents=bar,
                             scouted_board_slots=self.divers, scouted_opponent_slot=3))
        self.assertEqual(self.st.matchup_slot, 3)
        self.assertTrue(self.st.next_opponent_has_assassins)
        self.assertNotIn("assassin", self.st.opponent_traits_seen[1])
        self.assertFalse(self.st.opponent_slot_holdings.get(1))
        tr.reconcile(replace(self.obs, opponents=bar[:3] + (Opp(3, alive=False, hp=0),)))
        self.assertEqual(self.st.matchup_slot, 1)
        self.assertFalse(self.st.next_opponent_has_assassins)

    def test_dive_forecast_uses_both_landing_columns_and_preserves_front(self):
        partial = dict(self.divers)
        partial[H(3, 1)] = Slot(True, 2, None)
        peek = replace(self.obs, scouted_board_slots=partial, scouted_opponent_slot=1, scout_age=.1)
        risk = DiveRisk.from_scout(peek, self.st, list(self.st.board))
        action = self.brain.choose_action(peek, self.st)
        self.assertFalse(self.brain._scout_memory)
        self.assertEqual(action.kind, K.MOVE_ON_BOARD)
        self.assertEqual(action.source_hex, H(3, 0))
        after = [action.target_hex if c == action.source_hex else c for c in self.st.board]
        self.assertLess(risk.exposure(after), risk.exposure(list(self.st.board)))
        other = replace(peek, scouted_board_slots={H(h.row, 4-h.col): v for h, v in partial.items()})
        self.assertNotEqual(self.brain.choose_action(other, self.st), action)
        lone = replace(peek, scouted_board_slots={H(0, 0): Slot(True, 2, "bandit"),
                                                  H(3, 0): Slot(True, 1, "bandit")})
        self.assertFalse(incoming(lone))
        self.assertEqual(incoming(replace(lone, scouted_special_tiles={H(3, 0): "jump"})), ((0, 1),))

    def test_swap_evaluation_does_not_count_hidden_enemies_as_empty(self):
        partial = {**self.divers, H(2, 2): Slot(True, 1, None)}
        peek = replace(self.obs, scouted_board_slots=partial, scouted_opponent_slot=1)
        with patch("mt_brain.estimate_matchup", return_value=Mock(win_prob=.5)) as sim:
            self.brain._sim_winrate_gain(self.st.board, self.st.board, obs=peek, state=self.st)
            self.assertTrue(sim.called)
            self.assertTrue(all(len(call.args[1]) == 4 for call in sim.call_args_list))
            sim.reset_mock()
            full = replace(peek, scouted_board_slots=self.divers)
            self.brain._sim_winrate_gain(self.st.board, self.st.board, obs=full, state=self.st)
            self.assertEqual(len(sim.call_args_list), 2)
            self.assertEqual({u.troop_id for u in sim.call_args.args[1]}, {"royal_ghost", "bandit"})

    def test_dagger_cache_invalidates_for_board_scout_and_reset(self):
        import mt_brain
        coord = H(3, 0)
        def score():
            key = self.brain._dagger_carrier_key(self.st, strip_hex=coord)
            return key((coord, self.st.board[coord]))
        with patch.object(mt_brain, "estimate_matchup", wraps=mt_brain.estimate_matchup) as sim:
            self.assertEqual(score(), score())
            self.assertEqual(sim.call_count, 1)
            self.st.board[coord].stars = 3
            score()
            self.st.board[H(0, 1)].item_id = "assassin_emblem"
            score()
            self.brain._remember_scouted_board(replace(self.obs, scouted_board_slots=self.divers), self.st)
            score()
            self.brain.reset_match_state()
            score()
            self.assertEqual(sim.call_count, 5)

    def test_unidentified_reserve_excluded_before_ranking(self):
        self.st.bench[:2] = [OwnedUnit("unknown"), OwnedUnit("archer")]
        obs = replace(self.obs, bench_slots=(Slot(), Slot(True, 1, "archer")) + (Slot(),)*3)
        ranks = self.brain._rank_sellable_bench_units(self.st, set(), effective_round=4, effective_hp=2, obs=obs)
        self.assertEqual([i for i, *_ in ranks], [1])


class Recorder(unittest.TestCase):
    def test_no_hp_only_reset_in_battle(self):
        tracker = ShadowStateTracker(ruler="dagger_duchess")
        tracker.state.player_hp = 2
        for _ in range(3):
            tracker.reconcile(Obs(mode=M.BATTLE, round_number=1, player_hp=10))
        self.assertEqual(tracker.match_generation, 0)

    def test_training_excludes_assisted_and_uncertain_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "telemetry.jsonl"
            rows = [dict(event="match_end", match_generation=0, place=1),
                    dict(event="action_result", match_generation=0, status="interrupted"),
                    dict(event="match_end", match_generation=1, place=3),
                    dict(event="match_end", match_generation=2, place=None, placement_signal="play_again_1st_2nd")]
            log.write_text("".join(json.dumps(e)+"\n" for e in rows))
            _, report = extract_flight_recorder_combats(str(log))
            self.assertEqual(report["recorded_matches"], 1)
            self.assertEqual(report["recorded_top2_rate"], 0.)

    @unittest.skipUnless((SESSION / "frames").is_dir(), "Local recording unavailable")
    def test_real_other_seat_popup_and_next_scout(self):
        reader = ScreenReader()
        path = next((SESSION / "frames").glob("f1568_*.jpg"))
        obs = reader.read(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB))
        self.assertEqual([o.slot for o in obs.opponents if o.popup_trait_id == "assassin"], [1])
        self.assertEqual([o.slot for o in obs.opponents if o.is_next_opponent], [3])
        self.assertEqual(obs.board_slots[H(0, 2)].troop_id, "skeleton_king")
        case = replay(SESSION, 1568)
        self.assertIn("(0,2) -> (3,0)", case["original"])
        self.assertEqual(case["new"]["kind"], K.SCOUT_OPPONENT)
        self.assertEqual(case["new"]["opponent_slot"], 3)
        self.assertEqual(replay(SESSION, 1165)["new"]["opponent_slot"], 1)
        self.assertEqual(replay(SESSION, 2457)["new"]["opponent_slot"], 3)

    @unittest.skipUnless((SESSION / "frames").is_dir(), "Local recording unavailable")
    def test_real_hud_and_scoreboard(self):
        reader = ScreenReader()
        def image(n):
            path = next((SESSION / "frames").glob(f"f{n:04d}_*.jpg"))
            return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        for n, hp in [(239, None), (240, None), (241, None), (242, 10), (1191, 9),
                      (2108, None), (2109, None), (2469, 2), (2678, 1), (2961, 9)]:
            self.assertEqual(reader.read(image(n)).player_hp, hp, n)
        for n in (803, 804, 805, 968, 969, 970):
            self.assertEqual(reader.read(image(n)).mode, M.BATTLE, n)
        self.assertEqual(reader.read(image(1165)).mode, M.DEPLOY)
        reader.reset_match_cache()
        for n, rnd in [(3264, 9), (3265, 10), (3274, 10), (3285, 10), (3295, 10)]:
            self.assertEqual(reader.read(image(n)).round_number, rnd, n)
        reader.reset_match_cache()
        self.assertEqual(reader.read(image(209)).round_number, 1)
        for n, traits in [(79, {"assassin", "goblin"}), (1154, {"goblin", "undead", "superstar", "ranger"}),
                          (1634, {"assassin", "undead", "superstar", "forest"}), (2867, {"ace", "tank"})]:
            self.assertEqual(set(reader.read(image(n)).scouted_active_traits), traits, n)
        fr = Mock()
        bot = MergeTacticsBot(Mock(), reader, RoyaleKingBrain(), ShadowStateTracker(ruler="dagger_duchess"),
                              DEFAULT_LAYOUT, flight_recorder=fr, sleep_fn=lambda dt: None)
        bot.window.manual_input.return_value = bot.window.key_down.return_value = False
        bot.window.capture.return_value = (image(324), (0, 0, 608, 1094))
        bot._manual_rounds.add((0, 2))
        bot.step()
        bot.step()
        ends = [call.args[0] for call in fr.record_event.call_args_list if call.args[0]["event"] == "match_end"]
        self.assertEqual([(e["place"], e["manual"]) for e in ends], [(3, True)])
        report = audit(SESSION)
        self.assertEqual((report["unknown_sells"], report["unknown_sale_targets"]), (0, 1))
        self.assertEqual(report["places"], [3, 3, 2, 1, 2, 2, 1, 4, 3, 3, 1])
