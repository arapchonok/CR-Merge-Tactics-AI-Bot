"""Reproduce the false match boundaries and result readings from December 13."""
import unittest
from dataclasses import replace
from pathlib import Path

from contracts import (HexCoord, OpponentSlotReading, ScreenMode as Mode,
                       ScreenObservation as Obs, SlotReading)
from mt_results import read_trophy_delta
from mt_state import ShadowStateTracker


class MatchTracking(unittest.TestCase):
    def test_opening_hp_noise_never_restarts_the_same_deployment(self):
        for cap in (2, None):
            with self.subTest(cap=cap):
                tracker = ShadowStateTracker("dagger_duchess")
                start = Obs(mode=Mode.DEPLOY, round_number=1, team_cap=cap, player_hp=10)
                tracker.reconcile(start)
                tracker.state.chosen_quests.append("steady_income")
                for mode in (Mode.DEPLOY, Mode.DEPLOY, Mode.BATTLE, Mode.QUEST_CHOICE):
                    bad = replace(start, player_hp=3, mode=mode)
                    tracker.reconcile(bad, force=True)
                    self.assertIsNone(tracker.state.validated_team(bad).player_hp)
                for _ in range(3):
                    tracker.reconcile(replace(start, team_cap=2))
                self.assertEqual(tracker.match_generation, 0)
                self.assertEqual(tracker.state.player_hp, 10)
                self.assertEqual(tracker.state.chosen_quests, ["steady_income"])
                for _ in range(2):  # a drop needs two agreeing reads
                    tracker.reconcile(replace(start, round_number=2, team_cap=3, player_hp=6))
                self.assertEqual(tracker.state.player_hp, 6)

    def test_round_two_battle_does_not_reset_at_eight_hp(self):
        tracker = ShadowStateTracker("dagger_duchess")
        prev = Obs(mode=Mode.DEPLOY, round_number=2, team_cap=3,
                   player_hp=8, arena_modifier="smart_trade")
        tracker.reconcile(prev)
        tracker.state.chosen_quests.append("extra_elixir")
        for cap in (3, None):
            noise = replace(prev, mode=Mode.BATTLE, round_number=1, team_cap=cap)
            for _ in range(3):
                tracker.reconcile(noise)
                self.assertEqual(tracker.state.validated_team(noise).round_number, 2)
        tracker.reconcile(replace(prev, round_number=3, team_cap=4))
        self.assertEqual(tracker.match_generation, 0)
        self.assertEqual(tracker.state.chosen_quests, ["extra_elixir"])
        # A real rematch on the same arena must still reset immediately.
        tracker.reconcile(replace(prev, round_number=1, team_cap=2, player_hp=10))
        self.assertEqual(tracker.match_generation, 1)
        self.assertEqual(tracker.state.round_number, 1)
        self.assertFalse(tracker.state.chosen_quests)

    def test_pending_scout_must_not_repopulate_own_slot_after_reorder(self):
        tracker = ShadowStateTracker("dagger_duchess")
        scout = Obs(mode=Mode.SCOUTING, scouted_opponent_slot=1,
                    opponents=(OpponentSlotReading(0, is_self=True),
                               OpponentSlotReading(1, is_next_opponent=True)),
                    scouted_board_slots={HexCoord(1, 2): SlotReading(True, 3, "bandit")},
                    scouted_bench_count=4, scouted_active_traits=("assassin",))
        tracker.reconcile(scout)
        self.assertTrue(tracker.state.lobby_has_assassins)
        updated = replace(scout, opponents=(OpponentSlotReading(0, is_next_opponent=True),
                                            OpponentSlotReading(1, is_self=True)))
        state = tracker.reconcile(updated)
        self.assertFalse(state.opponent_pool_taken)
        self.assertFalse(state.lobby_has_assassins)
        self.assertNotIn(1, state.scouted_slots_this_round)
        self.assertNotIn(1, state.opponent_bench_counts)
        self.assertEqual(state.matchup_slot, 0)
        self.assertFalse(state.next_opponent_has_assassins)
        # Delayed scout after the portrait bar disappears. Check again
        # after a second reorder makes the old slot count towards the pool.
        tracker.reconcile(replace(updated, opponents=()))
        state = tracker.reconcile(Obs(mode=Mode.DEPLOY, opponents=scout.opponents))
        self.assertFalse(state.opponent_pool_taken)
        self.assertFalse(state.lobby_has_assassins)
        self.assertNotIn(1, state.scouted_slots_this_round)
        self.assertNotIn(1, state.opponent_bench_counts)
        # A fresh sighting of the actual opponent must be accepted.
        self.assertEqual(tracker.reconcile(scout).opponent_pool_taken, {"bandit": 4})


ROOT = Path(__file__).resolve().parents[1] / "runs" / "flight_recorder"


class SessionFrames(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mt_vision import ScreenReader
        cls.reader = ScreenReader()

    def frame(self, session, filename):
        import cv2
        path = ROOT / ("session_" + session) / "frames" / filename
        if not path.is_file():
            self.skipTest(f"Local recording missing: {filename}")
        return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)

    def test_stable_six_hp_during_round_transition(self):
        for name in ("f0539_m1_r4_orb.jpg", "f0540_m1_r4_battle.jpg",
                     "f0545_m1_r5_deploy.jpg", "f0553_m1_r5_deploy.jpg"):
            with self.subTest(frame=name):
                self.assertEqual(self.reader.read(self.frame("rec24", name)).player_hp, 6)

    def test_trophies_on_shifted_and_fading_reward_screens(self):
        for name, delta in (("f1854_m4_r7_post_match.jpg", 14),
                            ("f2059_m5_r5_post_match.jpg", 14),
                            ("f3204_m8_r5_post_match.jpg", 30),
                            ("f4372_m12_r3_post_match.jpg", None)):
            with self.subTest(frame=name):
                self.assertEqual(read_trophy_delta(self.frame("rec22", name), self.reader), delta)
