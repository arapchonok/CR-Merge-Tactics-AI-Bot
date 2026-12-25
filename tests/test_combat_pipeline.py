import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from contracts import (ActionKind, BotAction, HexCoord, MatchShadowState, OpponentSlotReading, OwnedUnit,
                       ScreenMode, ScreenObservation, SlotReading)
from mt_bot import MergeTacticsBot
from mt_brain import RoyaleKingBrain
from mt_league_env import FourPlayerLobbyEnv
from mt_nnue import FEATURE_DIM, _pair_split, train_merge_nnue
from mt_sim import SimUnit, estimate_matchup, simulate_round
from mt_state import ShadowStateTracker
from tools.calibrate_video import _read_bank_dict, _save_bank_dict
from tools.combat_data import recover_scout, rejection, training_rejection, with_battle_label
from tools.sim_calibration import load_fights
from tools.train_selfplay import _eval_candidate_worker, extract_flight_recorder_combats, scenario_for_game


def lobby():
    return FourPlayerLobbyEnv([RoyaleKingBrain() for _ in range(4)],
                              rulers=("dagger_duchess",) * 4, arena_modifier="trait_dummy",
                              seed=7007919, max_rounds=1)


class CombatTests(unittest.TestCase):
    def test_strict_limit_and_actual_reward(self):
        env = lobby()
        rt = env.seats[0]
        # The quest limit is 10 real seconds = 10 / SIM_TO_REAL_TIME sim seconds (66.7 ticks).
        for ticks, seconds, won, fast, offered in [
            (67, 6.67, True, 0, 0), (30, 3.0, False, 0, 0),
            (67, 6.66, True, 1, 1), (66, None, True, 2, 2),
            (40, None, True, 3, 2), (60, None, True, 4, 3),
        ]:
            env._apply_combat_start_and_combat_elixir(
                rt, won=won, ticks=ticks, elapsed_seconds=seconds,
                enemies_defeated=0, first_kill_tid=None)
            self.assertEqual((rt.fast_rounds_won, len(rt.pending_quests)), (fast, offered))
        pairs = list(rt.pending_quests)
        env._execute_deploy_turn(rt, 2, 1)
        self.assertEqual(rt.quests_claimed, 3)
        self.assertEqual(len(rt.state.chosen_quests), 3)
        for reward, options in zip(rt.state.chosen_quests, pairs):
            self.assertIn(reward, options)

    def test_clock_and_one_rollout_on_both_paths(self):
        enemy = [SimUnit("archer", 1, (0, 2))]
        for a, b in (([], []), (enemy, []), ([], enemy)):
            self.assertEqual(simulate_round(a, b).elapsed_seconds, 0.0)
        for items in [(), ("dagger",)]:
            own = [SimUnit("archer", 1, (0, 2), items)]
            result = simulate_round(own, enemy, seed=55)
            self.assertAlmostEqual(result.ticks / 10, result.elapsed_seconds, delta=0.050001)
            estimate = estimate_matchup(own, enemy, n_rollouts=1, seed=55)
            self.assertEqual(estimate.win_prob, float(result.win))
            self.assertEqual(estimate.expected_hp_delta, result.hp_delta)

    def test_both_teams_pass_dummy_traits_to_combat(self):
        env = lobby()
        with patch("mt_league_env.simulate_round", wraps=simulate_round) as sim:
            env.run_match()
        self.assertEqual(sim.call_count, 2)
        for call in sim.call_args_list:
            for side, key in enumerate(("our_traits", "opp_traits")):
                units = call.args[side]
                self.assertTrue(any(u.troop_id == "trait_dummy" for u in units))
                self.assertGreaterEqual(sum(call.kwargs[key].values()), 4)
        brain = RoyaleKingBrain()
        state = MatchShadowState(dummy_traits=("ace", "tank"))
        team = [SimUnit("pekka", 1, (0, j)) for j in (0, 1)]
        self.assertEqual(brain._sim_traits(team, state)["ace"], 2)
        self.assertEqual(brain._sim_traits([], state)["ace"], 1)

    def test_dagger_correction_survives_raw_lance_reading(self):
        tr = ShadowStateTracker(ruler="dagger_duchess")
        tr.state.board = {HexCoord(0, 2): OwnedUnit("knight"), HexCoord(3, 2): OwnedUnit("musketeer")}
        obs = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=1, team_cap=2, team_deployed=2,
                                time_left=14, elixir=0, has_inventory_item=True, inventory_item_id="princes_lance",
                                board_slots={h: SlotReading(True, 1, u.troop_id) for h, u in tr.state.board.items()})
        tr.reconcile(obs)
        self.assertEqual(tr.state.inventory_item_id, "dagger")
        action = RoyaleKingBrain(duchess_logic=True).choose_action(obs, tr.state)
        self.assertEqual(action.kind, ActionKind.EQUIP_ITEM)
        self.assertEqual(action.target_hex, HexCoord(3, 2))
        tr.record_action(action, obs)
        self.assertEqual(tr.state.board[action.target_hex].item_id, "dagger")

    def test_scout_is_scoped_to_opponent_round_and_match(self):
        brain = RoyaleKingBrain(placement_search=False)
        bot = MergeTacticsBot(brain=brain, flight_recorder=Mock())
        st = bot.tracker.state
        st.round_number = 6
        obs = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=6, team_cap=2, player_hp=5,
                                opponents=(OpponentSlotReading(0, hp=5, is_next_opponent=True),))
        bot._fr_next_opp_slot = 0
        for slot, tid in [(0, "pekka"), (2, "knight")]:
            peek = ScreenObservation(mode=ScreenMode.SCOUTING, scouted_board_slots={
                HexCoord(0, 1): SlotReading(True, 3, tid), HexCoord(0, 2): SlotReading(True, 2, "archer")})
            bot._record_flight_scout_peek(None, peek, opponent_slot=slot)
        snapshot = bot._combat_snapshot(bot.tracker.match_generation, 6)
        self.assertTrue(snapshot["scouted_is_next_opponent"])
        self.assertEqual(snapshot["scouted_enemy_board"]["0,1"]["troop_id"], "pekka")
        brain.choose_action(obs, st)
        self.assertEqual(brain._placement_search_opponents(6)[0][0].troop_id, "pekka")
        self.assertFalse(brain._with_current_scout(replace(obs, round_number=7), st).scouted_board_slots)
        brain.reset_match_state()
        self.assertFalse(brain._with_current_scout(obs, st).scouted_board_slots)

    def test_scenario_pairs_cover_cartesian_product(self):
        for offset in (0, 7000000, 20261209):
            pairs = [scenario_for_game(offset + k) for k in range(120)]
            self.assertEqual(len(set(pairs)), 120)
            self.assertEqual(len({m for m, r in pairs[:20]}), 20)
            self.assertEqual(len({r for m, r in pairs[:20]}), 6)

    def test_reject_mismatch_missing_identity_duplicates_and_wrong_readback(self):
        board = {"0,1": {"troop_id": "knight", "stars": 2}}
        e = dict(event="round_outcome", match_generation=0, prev_round=1, round=2, hp_before=9, hp_after=6,
                 scouted_enemy_board=board, prev_round_board=board, next_opponent_slot=0,
                 scouted_opponent_slot=0, scouted_is_next_opponent=True)
        wrong = dict(e, scouted_opponent_slot=2)
        self.assertEqual(rejection(wrong), "wrong_opponent")
        self.assertEqual(recover_scout(wrong, [dict(opponent_slot=2)], lambda f: board), wrong)
        frame = dict(opponent_slot=0, file="frame.jpg", scouted_board=board)
        self.assertIsNone(rejection(recover_scout(wrong, [frame], lambda f: board)))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "telemetry.jsonl"
            self.assertEqual(training_rejection(e), "scout_only")
            label = dict(frame="start.jpg", board={"2,0": {"troop_id": "archer", "stars": 1}},
                         our_items={"0,1": "dagger"})
            self.assertEqual(with_battle_label(e, label), e)
            checked = with_battle_label(dict(wrong, battle_frames=["start.jpg"]), label)
            self.assertIsNone(training_rejection(checked))
            self.assertNotIn("item_id", e["prev_round_board"]["0,1"])
            self.assertEqual(training_rejection(dict(checked, round=4)), "round_gap")
            rows = [wrong, dict(e, next_opponent_slot=None), dict(e, round=3), e, checked, checked]
            path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
            samples, audit = extract_flight_recorder_combats(str(path))
            self.assertEqual(len(samples), 1)
            self.assertEqual(sum(audit["skipped_by_reason"].values()), 5)
            self.assertIsNone(samples[0].hp_delta_a)
            self.assertEqual(samples[0].board_b, [("archer", 1, (2, 0), None)])
            self.assertEqual(samples[0].board_a[0][-1], "dagger")
            fights, skipped = load_fights(str(path))
            self.assertEqual(len(fights), 1)
            self.assertEqual(fights[0].enemy[0].troop_id, "archer")
            self.assertEqual(skipped["duplicate"], 1)

    def test_prepare_countdown_does_not_consume_first_battle_frame(self):
        recorder = Mock()
        bot = MergeTacticsBot(flight_recorder=recorder)
        for t, remaining in enumerate([3, 2, 1, None, 30, 29, 24]):
            obs = ScreenObservation(mode=ScreenMode.BATTLE, round_number=1, time_left=remaining)
            bot._record_flight_step(None, obs, BotAction(ActionKind.WAIT), False, float(t))
        starts = [c.kwargs for c in recorder.record_keyframe.call_args_list if c.args[0] == "battle_start"]
        self.assertEqual([c["extra"]["time_left"] for c in starts], [30])

    def test_nnue_keeps_reversed_boards_and_conflicting_outcomes_in_one_split(self):
        xa = np.eye(4, FEATURE_DIM, dtype=np.float32)[[0, 1, 0, 2, 3]]
        xb = np.eye(4, FEATURE_DIM, dtype=np.float32)[[1, 0, 1, 3, 2]]
        tr, va = _pair_split(xa, xb, np.random.default_rng(42))
        self.assertIn(set(va), [{0, 1, 2}, {3, 4}])
        self.assertFalse(set(tr) & set(va))
        model, stats = train_merge_nnue(xa, xb, np.array([1., 0., 0., 0., 1.]),
                                        np.array([np.nan, -2., -1., np.nan, 3.]), epochs=1,
                                        prefer_cuda=False)
        self.assertTrue(np.all(np.isfinite(model.predict_batch(xa))))
        self.assertTrue(np.isfinite(stats["loss"]))

    def test_candidate_network_stays_in_seat_zero(self):
        task = (0, {}, {}, {}, {}, [22], "candidate", False, 4, "deployed")
        with patch("tools.train_selfplay.MergeNNUE.load", side_effect=lambda path: path), \
             patch("tools.train_selfplay.RoyaleKingBrain") as brains, \
             patch("tools.train_selfplay.FourPlayerLobbyEnv") as lobby_cls:
            lobby_cls.return_value.run_match.return_value = lobby().run_match()
            _eval_candidate_worker(task)
        self.assertEqual([c.kwargs["nnue_model"] for c in brains.call_args_list],
                         ["candidate", "deployed", "deployed", "deployed"])
        self.assertFalse(any(c.kwargs["load_default_nnue"] for c in brains.call_args_list))

    def test_left_icons_survive_update_and_rebuild(self):
        bank = Path(__file__).resolve().parents[1] / "assets/templates/bank.npz"
        state = _read_bank_dict(bank)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bank.npz"
            _save_bank_dict(path, state)
            ids, vecs = state.pop("left_trait")
            _save_bank_dict(path, state)
            actual = _read_bank_dict(path)["left_trait"]
            self.assertEqual(actual[0], ids)
            np.testing.assert_array_equal(actual[1], vecs)
