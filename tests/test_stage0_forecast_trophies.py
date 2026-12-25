"""Stage 0 telemetry: round win forecast, round outcome labels and the 3rd/4th trophy loss."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from contracts import (
    ActionKind,
    BotAction,
    HexCoord,
    OpponentSlotReading,
    OwnedUnit,
    ScreenMode,
    ScreenObservation,
)
from mt_bot import MergeTacticsBot
from mt_brain import RoyaleKingBrain
from mt_layout import DEFAULT_LAYOUT
from mt_results import TrophyLedger, _glyph_sign, read_trophy_delta
from mt_search import calibrated_win, sim_units_from_fr, win_forecast
from mt_sim import SimUnit
from mt_state import ShadowStateTracker
from tests.test_v12_v13_state_bot import (
    _FakeClock,
    _FakeWindow,
    _make_synthetic_post_match_frame,
    _ScriptedBrain,
    _ScriptedReader,
)

ROOT = Path(__file__).resolve().parents[1]
FR = ROOT / "runs" / "flight_recorder"


def _rgb(rel: str) -> np.ndarray | None:
    import cv2

    path = FR / rel
    if not path.is_file():
        return None
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


class TrophySignTests(unittest.TestCase):
    def _roi(self, sign: str) -> np.ndarray:
        roi = np.full((34, 70, 3), 20, dtype=np.uint8)
        if sign == "-":
            roi[14:20, 4:10] = 240  # the game's minus: a ~6x6 dash
        else:
            roi[9:24, 8:11] = 240  # plus: ~11x15 cross
            roi[15:18, 4:15] = 240
        roi[5:29, 20:28] = 240  # a 24 px tall digit
        return roi

    def test_small_square_minus_is_negative(self) -> None:
        self.assertEqual(_glyph_sign(self._roi("-")), -1)

    def test_plus_is_positive(self) -> None:
        self.assertEqual(_glyph_sign(self._roi("+")), 1)


class SlidingTrophyPillTests(unittest.TestCase):
    """Recorded pages right after Leave, caught while sliding to the scoreboard."""

    @classmethod
    def setUpClass(cls) -> None:
        from mt_vision import ScreenReader

        cls.reader = ScreenReader()

    def _read(self, rel: str) -> int | None:
        rgb = _rgb(rel)
        if rgb is None:
            self.skipTest(f"{rel} not on disk")
        return read_trophy_delta(rgb, self.reader)

    def test_full_pills_are_read(self) -> None:
        self.assertEqual(self._read("session_rec08/frames/f0283_m4_r1_post_match.jpg"), -6)
        self.assertEqual(self._read("session_rec09/frames/f0369_m5_r1_post_match.jpg"), -13)

    def test_clipped_pills_are_rejected(self) -> None:
        for rel in (
            "session_rec03/frames/f0035_m1_r1_post_match.jpg",  # "-1|" of a clipped number
            "session_rec05/frames/f0038_m1_r1_post_match.jpg",  # "0" of "-10"
            "session_rec09/frames/f0473_m7_r1_post_match.jpg",  # minus cut by the edge
            "session_rec12/frames/f0101_m1_r1_post_match.jpg",  # scoreboard, no pill
        ):
            with self.subTest(rel=rel):
                self.assertIsNone(self._read(rel))

    def test_centered_second_place_still_positive(self) -> None:
        self.assertEqual(self._read("session_rec29/frames/f0475_m1_r6_post_match.jpg"), 15)


class TrophyLedgerDefaultTests(unittest.TestCase):
    def test_fourth_place_has_a_fallback(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MT_TROPHY_LOSS", None)
            ledger = TrophyLedger()
        self.assertEqual(ledger.record(4, None), -13)
        self.assertEqual(ledger.record(3, None), -6)


class LeaveThenResultsPageTests(unittest.TestCase):
    def test_third_place_loss_read_after_leave_is_recorded(self) -> None:
        leave = _make_synthetic_post_match_frame("leave")
        results = _make_synthetic_post_match_frame("play_again")
        clock = _FakeClock(500.0)
        logs: list[str] = []
        recorder = Mock()
        recorder.record_keyframe.return_value = True
        win = _FakeWindow(frames=[leave, leave, results, results, results])
        unknown = ScreenObservation(mode=ScreenMode.UNKNOWN, elixir=None)
        bot = MergeTacticsBot(
            win,
            _ScriptedReader([unknown] * 5),
            _ScriptedBrain(BotAction(ActionKind.WAIT)),
            ShadowStateTracker("dagger_duchess"),
            DEFAULT_LAYOUT,
            ruler="dagger_duchess",
            auto_play_again=True,
            sleep_fn=clock.sleep,
            time_fn=clock.now,
            log_fn=logs.append,
            flight_recorder=recorder,
        )
        places = iter([3, 3, None, None, None])
        deltas = iter([None, None, -11, None, None])
        with patch("mt_bot.read_post_match_place", side_effect=lambda f: next(places)), \
                patch("mt_bot.read_trophy_delta", side_effect=lambda f, r: next(deltas)):
            bot.step()
            _, _, left = bot.step()
            self.assertTrue(left)
            # The match is not closed on Leave any more: the loss shows on the next page.
            self.assertFalse([c for c in recorder.record_event.call_args_list if c.args[0].get("event") == "match_end"])
            clock.sleep(0.5)
            _, _, first = bot.step()  # results page 1/2: confirm, read the loss
            self.assertFalse(first)
            clock.sleep(1.6)
            _, _, again = bot.step()  # 2/2 after the cooldown: Play Again
            self.assertTrue(again)
        ends = [c.args[0] for c in recorder.record_event.call_args_list if c.args[0].get("event") == "match_end"]
        self.assertEqual(len(ends), 1)
        self.assertEqual(ends[0]["place"], 3)
        self.assertEqual(ends[0]["trophy_delta"], -11)
        self.assertEqual(bot.trophy_ledger.total_delta, -11)
        self.assertEqual(bot.trophy_ledger.known_deltas, 1)
        finals = [c.args[0] for c in recorder.record_event.call_args_list
                  if c.args[0].get("event") == "final_round_outcome"]
        self.assertEqual([f["outcome"] for f in finals], ["loss"])
        self.assertTrue(any(">>> MATCH RESULT: place=3 trophies=-11" in line for line in logs))
        shots = [c for c in recorder.record_keyframe.call_args_list
                 if (c.kwargs.get("extra") or {}).get("placement_signal") == "results_after_leave"]
        self.assertGreaterEqual(len(shots), 1)


class WinForecastTests(unittest.TestCase):
    def test_strong_board_beats_weak_board(self) -> None:
        strong = (SimUnit("pekka", 3, (0, 2)), SimUnit("musketeer", 3, (3, 2)), SimUnit("knight", 3, (0, 1)))
        weak = (SimUnit("archer", 1, (3, 1)), SimUnit("knight", 1, (0, 3)))
        fc = win_forecast(strong, weak, round_number=4, scout_age=1.0, samples=8)
        self.assertIsNotNone(fc)
        assert fc is not None
        self.assertGreaterEqual(fc["p_win"], 0.9)
        self.assertGreater(fc["hp"], 0)
        self.assertEqual(fc["unknown"], 0)
        self.assertEqual(fc["size_diff"], 1)
        back = win_forecast(weak, strong, round_number=4, scout_age=1.0, samples=8)
        assert back is not None
        self.assertLessEqual(back["p_win"], 0.1)

    def test_unknown_enemy_sprites_are_counted(self) -> None:
        ours = sim_units_from_fr({"0,2": {"troop_id": "knight", "stars": 2, "item_id": "dagger"}})
        enemy = sim_units_from_fr({"0,1": {"troop_id": None, "stars": 2}, "3,2": {"troop_id": "archer", "stars": 1}})
        fc = win_forecast(ours, enemy, round_number=3, samples=4)
        assert fc is not None
        self.assertEqual(fc["unknown"], 1)
        self.assertEqual(ours[0].items, ("dagger",))

    def test_calibration_formula(self) -> None:
        cal = {"features": ["hp", "p_win"], "w": [0.0, 1.0, 0.0]}
        self.assertAlmostEqual(calibrated_win({"hp": 0.0, "p_win": 0.3}, cal), 0.5)
        self.assertGreater(calibrated_win({"hp": 3.0, "p_win": 0.3}, cal), 0.9)
        self.assertIsNone(calibrated_win({"hp": 1.0}, {"features": ["hp"], "w": [1.0]}))


class BrainForecastTests(unittest.TestCase):
    def test_final_forecast_uses_the_remembered_scout(self) -> None:
        brain = RoyaleKingBrain()
        tracker = ShadowStateTracker("dagger_duchess")
        tracker.state.round_number = 4
        tracker.state.board[HexCoord(0, 2)] = OwnedUnit("pekka", 3)
        tracker.state.board[HexCoord(3, 2)] = OwnedUnit("musketeer", 2)
        self.assertIsNone(brain.final_forecast(tracker.state, 4))
        import time

        brain._fc_enemy = {
            "round": 4, "enemy": (SimUnit("archer", 1, (3, 1)), SimUnit("knight", 1, (0, 3))),
            "slot": 2, "age": 2.0, "seen_at": time.monotonic(), "opp_ruler": "", "opp_hp": 7,
            "ghost": False, "modifier": None,
        }
        fc = brain.final_forecast(tracker.state, 4)
        assert fc is not None
        self.assertEqual(fc["phase"], "final")
        self.assertEqual(fc["opponent_slot"], 2)
        self.assertGreater(fc["p_win"], 0.5)
        self.assertIsNone(brain.final_forecast(tracker.state, 5))  # other round: no stale scout
        brain.reset_match_state()
        self.assertIsNone(brain._fc_enemy)


class BrainScoutForecastTests(unittest.TestCase):
    def test_one_scout_forecast_per_round_for_the_next_opponent_only(self) -> None:
        brain = RoyaleKingBrain()
        tracker = ShadowStateTracker("dagger_duchess")
        tracker.state.round_number = 3
        tracker.state.board[HexCoord(0, 2)] = OwnedUnit("pekka", 2)
        tracker.state.board[HexCoord(3, 2)] = OwnedUnit("musketeer", 2)
        enemy = (SimUnit("knight", 2, (0, 1)), SimUnit("unknown", 1, (3, 3)))
        brain._search_scout_memory = [(3, enemy)]
        opps = (
            OpponentSlotReading(0, is_self=True, alive=True, hp=10),
            OpponentSlotReading(1, is_next_opponent=True, alive=True, hp=8, ruler="royale_king"),
            OpponentSlotReading(2, alive=True, hp=9),
        )
        obs = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=3, player_hp=10, opponents=opps,
                                scouted_opponent_slot=1, scout_age=2.0)
        brain._note_forecast_scout(obs, tracker.state)
        brain._note_forecast_scout(obs, tracker.state)
        out = brain.pop_forecasts()
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["phase"], "scout")
        self.assertEqual(out[0]["opponent_ruler"], "royale_king")
        self.assertEqual(out[0]["unknown"], 1)
        self.assertEqual(brain.pop_forecasts(), [])
        # A peek at someone who is not the next opponent never becomes the forecast enemy.
        brain2 = RoyaleKingBrain()
        brain2._search_scout_memory = [(3, enemy)]
        brain2._note_forecast_scout(
            ScreenObservation(mode=ScreenMode.DEPLOY, round_number=3, opponents=opps, scouted_opponent_slot=2),
            tracker.state,
        )
        self.assertIsNone(brain2._fc_enemy)
        self.assertEqual(brain2.pop_forecasts(), [])


class RoundOutcomeForecastTelemetryTests(unittest.TestCase):
    def test_kept_hp_counts_as_a_win_for_the_forecast_and_carries_both_forecasts(self) -> None:
        recorder = Mock()
        recorder.record_keyframe.return_value = True
        tracker = ShadowStateTracker("dagger_duchess")
        logs: list[str] = []
        fake_brain = Mock()
        scout_fc = dict(phase="scout", round=1, p_win=0.25, p_cal=0.4, hp=-1.0, p_seen=0.0, unknown=1,
                        team_n=2, enemy_n=3, scout_age=1.0, opponent_slot=1, ghost=False)
        final_fc = dict(scout_fc, phase="final", p_win=0.75, p_cal=0.7, hp=2.0)
        fake_brain.pop_forecasts.side_effect = [[scout_fc], [], [], []]
        fake_brain.final_forecast.return_value = final_fc
        bot = MergeTacticsBot(Mock(), Mock(), fake_brain, tracker, DEFAULT_LAYOUT, ruler="dagger_duchess",
                              flight_recorder=recorder, log_fn=logs.append)
        opps = (
            OpponentSlotReading(0, is_self=True, alive=True, hp=10),
            OpponentSlotReading(1, is_next_opponent=True, alive=True, hp=10),
        )
        r1 = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=1, player_hp=10, team_cap=2, opponents=opps)
        tracker.reconcile(r1)
        bot._record_flight_step(None, r1, BotAction(ActionKind.WAIT), False, 10.0)
        battle = ScreenObservation(mode=ScreenMode.BATTLE, round_number=1, time_left=30, player_hp=10, opponents=opps)
        bot._record_flight_step(None, battle, BotAction(ActionKind.WAIT), False, 15.0)
        r2 = ScreenObservation(mode=ScreenMode.DEPLOY, round_number=2, player_hp=10, team_cap=3, opponents=opps)
        tracker.reconcile(r2)
        bot._record_flight_step(None, r2, BotAction(ActionKind.WAIT), False, 40.0)

        events = [c.args[0] for c in recorder.record_event.call_args_list]
        forecasts = [e for e in events if e.get("event") == "win_forecast"]
        self.assertEqual([f["phase"] for f in forecasts], ["scout", "final"])
        self.assertEqual(forecasts[0]["p_shown"], 0.4)
        outcome = next(e for e in events if e.get("event") == "round_outcome")
        self.assertEqual(outcome["outcome"], "unknown")  # combat datasets: kept HP may be a draw
        self.assertEqual(outcome["result"], "win_or_draw")
        self.assertEqual(outcome["forecast"]["scout"]["p"], 0.4)
        self.assertEqual(outcome["forecast"]["final"]["p"], 0.7)
        self.assertEqual(fake_brain.final_forecast.call_count, 1)
        self.assertTrue(any(line.startswith(">>> WIN FORECAST R1 scout: 40%") for line in logs))
        self.assertTrue(any(line.startswith(">>> WIN FORECAST R1 final: 70% (after scout 40%)") for line in logs))
        self.assertTrue(any(">>> ROUND R1 RESULT: WIN (HP 10 -> 10) | forecast 70% -> ok" in line for line in logs))


if __name__ == "__main__":
    unittest.main()
