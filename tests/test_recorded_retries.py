"""Reproduce the 23:08 retry loops with a simulated clock and no game input."""
import json
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

from contracts import (ActionKind as K, ArenaOrb, BotAction, HexCoord, OwnedUnit,
                       ScreenMode as Mode, ScreenObservation as Obs, SlotReading)
from mt_bot import MergeTacticsBot
from mt_layout import DEFAULT_LAYOUT
from mt_state import ShadowStateTracker


DROP = BotAction(K.BENCH_TO_BOARD, bench_slot=0, target_hex=HexCoord(0, 3))
DEPLOY = Obs(mode=Mode.DEPLOY, round_number=4, time_left=30, team_cap=5, team_deployed=4,
             elixir=5, player_hp=10, bench_slots=(SlotReading(True, 1, "goblin_machine"),)
             + (SlotReading(),) * 4)
ORB = ArenaOrb("green", (0.627, 0.684))
BATTLE = Obs(mode=Mode.BATTLE, round_number=6, elixir=0, arena_orbs=(ORB,))


def collect(obs, state):
    if obs.arena_orbs:
        return BotAction(K.COLLECT_ORB, target_point=obs.arena_orbs[0].center)
    return BotAction(K.WAIT)


class RetryTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.
        self.window, self.reader, self.brain = Mock(), Mock(), Mock()
        self.window.capture.return_value = (None, (0, 0, 608, 1094))
        self.window.key_down.return_value = self.window.manual_input.return_value = False
        self.brain.choose_action.side_effect = collect
        tracker = ShadowStateTracker(ruler="dagger_duchess")
        tracker.state.bench[:4] = [OwnedUnit(t) for t in ("goblin_machine", "bomber", "giant", "knight")]
        self.bot = MergeTacticsBot(window=self.window, reader=self.reader, brain=self.brain,
                                   tracker=tracker, layout=DEFAULT_LAYOUT, auto_play_again=False,
                                   time_fn=lambda: self.now, sleep_fn=lambda _: None)

    def step(self, obs, dt=2.6):
        self.now += dt
        self.reader.read.return_value = obs
        return self.bot.step()

    def simulate_failed_drops(self):
        self.brain.choose_action.side_effect = None
        self.brain.choose_action.return_value = DROP
        self.bot._live_board_reader = lambda: True
        self.bot._fresh_deploy_read = lambda bounds: self.reader.read.return_value

    def test_two_failed_empty_drops_survive_unrelated_flicker_and_frozen_timer(self):
        self.simulate_failed_drops()
        for i in range(4):
            flicker = SlotReading(True, 1, "archer" if i % 2 else None)
            self.step(replace(DEPLOY, bench_slots=DEPLOY.bench_slots[:-1] + (flicker,)))
        self.assertEqual(self.window.drag.call_count, 2)
        self.step(replace(DEPLOY, time_left=29))
        self.assertEqual(self.window.drag.call_count, 3)

    def test_new_source_and_manual_control_release_failed_drop(self):
        self.simulate_failed_drops()
        self.step(DEPLOY)
        self.step(DEPLOY)
        new = replace(DEPLOY, bench_slots=(SlotReading(True, 2, "knight"),) + DEPLOY.bench_slots[1:])
        self.step(new)
        self.assertEqual(self.window.drag.call_count, 3)
        self.window.manual_input.return_value = True
        self.step(new)
        self.assertIsNone(self.bot._failed_deploy)
        self.assertFalse(self.bot._input_attempts)

    def test_no_drag_from_empty_live_source(self):
        self.simulate_failed_drops()
        self.step(replace(DEPLOY, bench_slots=(SlotReading(),) * 5))
        self.window.drag.assert_not_called()
        self.assertEqual(self.bot._last_drag_outcome, "resync")

    def test_stationary_drop_does_not_block_another_drop_or_deployment(self):
        self.step(BATTLE)
        self.step(replace(BATTLE, arena_orbs=(replace(ORB, center=(.630, .683)),)))
        self.step(BATTLE)
        self.step(BATTLE)
        self.assertEqual(self.window.tap.call_count, 2)
        other = replace(ORB, center=(.334, .633))
        self.step(replace(BATTLE, arena_orbs=(ORB, other)), dt=.25)
        self.step(replace(BATTLE, arena_orbs=(ORB, other)), dt=.25)
        self.assertEqual(self.window.tap.call_args.args[1], other.center)
        self.step(replace(BATTLE, mode=Mode.DEPLOY, round_number=7))
        self.assertEqual(self.window.tap.call_args.args[1], ORB.center)
        self.assertEqual(self.window.tap.call_count, 4)

    def test_collected_orb_releases_its_position(self):
        self.step(BATTLE)
        self.step(BATTLE)
        self.step(BATTLE)
        self.assertEqual(self.window.tap.call_count, 2)
        # Brief 0.1s flicker (< 1.5s unseen) must NOT reset the orb's repeat counter.
        self.step(replace(BATTLE, arena_orbs=()), dt=.1)
        self.step(BATTLE, dt=.25)
        self.assertEqual(self.window.tap.call_count, 2)
        # Disappearing for >= 1.5s forgets the orb and releases its position.
        self.step(replace(BATTLE, arena_orbs=()), dt=1.6)
        self.step(BATTLE, dt=.25)
        self.step(BATTLE, dt=.25)
        self.assertEqual(self.window.tap.call_count, 3)

    def test_new_colour_or_round_at_same_point_gets_its_own_attempts(self):
        self.step(BATTLE)
        self.step(BATTLE)
        self.step(BATTLE)
        blue = replace(BATTLE, arena_orbs=(replace(ORB, color="blue"),))
        self.step(blue, dt=.25)
        self.step(blue)
        self.step(blue)
        self.step(replace(blue, round_number=7))
        self.assertEqual(self.window.tap.call_count, 5)

    def test_manual_input_and_reset_clear_orb_limits(self):
        self.step(BATTLE)
        self.step(BATTLE)
        self.step(BATTLE)
        self.window.manual_input.return_value = True
        self.step(BATTLE)
        self.assertFalse(self.bot._battle_orb_taps)
        self.window.manual_input.return_value = False
        self.step(BATTLE)
        self.step(BATTLE, dt=.25)
        self.assertEqual(self.window.tap.call_count, 3)
        self.bot._reset_match_state()
        self.assertFalse(self.bot._battle_orb_taps)

    def test_recorded_frames(self):
        session = (Path(__file__).resolve().parents[1] /
                   "runs/flight_recorder/session_rec24")
        if not (session / "frames/f1280_m3_r6_act_collect_orb.jpg").is_file():
            self.skipTest("local replay unavailable")
        import cv2
        from mt_vision import ScreenReader

        reader = ScreenReader()
        self.simulate_failed_drops()
        for line in (session / "telemetry.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["event"] != "keyframe":
                continue
            number = int(Path(row["file"]).name[1:5])
            if number not in (131, 132, 133, 135) and not 1253 <= number <= 1283:
                continue
            if number == 1253:
                self.brain.choose_action.side_effect = collect
                self.bot._live_board_reader = lambda: False
            frame = cv2.imread(str(session / row["file"]))
            obs = reader.read(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            self.step(obs, dt=row["mono_ts"] - self.now)
            if number == 1280:
                self.assertGreaterEqual(self.window.tap.call_count, 1)
                self.assertLessEqual(self.window.tap.call_count, 2)
        self.assertEqual(self.window.drag.call_count, 2)
        self.assertGreaterEqual(self.window.tap.call_count, 1)
        self.assertLessEqual(self.window.tap.call_count, 3)


if __name__ == "__main__":
    unittest.main()
