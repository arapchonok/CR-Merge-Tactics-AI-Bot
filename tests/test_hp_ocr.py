"""Regressions for Dec 14 HP OCR truncation, King HP fallback, and mid-battle HP latching."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import Mock

import cv2

from contracts import (
    ActionKind,
    BotAction,
    HexCoord,
    OpponentSlotReading,
    ScreenMode,
    ScreenObservation,
    SlotReading,
)
from mt_bot import MergeTacticsBot
from mt_brain import RoyaleKingBrain
from mt_layout import DEFAULT_LAYOUT
from mt_state import ShadowStateTracker
from mt_vision import ScreenReader

ROOT = Path(__file__).resolve().parents[1]
FR_ROOT = ROOT / "runs" / "flight_recorder"
SESS_A = FR_ROOT / "session_rec28" / "frames"
SESS_B = FR_ROOT / "session_rec27" / "frames"


def _load_rgb(frame_dir: Path, filename: str):
    path = frame_dir / filename
    if not path.is_file():
        return None
    bgr = cv2.imread(str(path))
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class TestHpOcrDec14Frames(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = ScreenReader()

    def _require_rgb(self, frame_dir: Path, filename: str):
        rgb = _load_rgb(frame_dir, filename)
        if rgb is None:
            self.skipTest(f"Local recording missing: {frame_dir / filename}")
        return rgb

    def test_f0083_battle_reads_hp10_and_blocks_king_fallback_false_3(self) -> None:
        rgb = self._require_rgb(SESS_A, "f0083_m0_r3_battle.jpg")
        obs = self.reader.read(rgb)
        self.assertEqual(obs.mode, ScreenMode.BATTLE)
        self.assertEqual(obs.player_hp, 10)
        self.assertEqual(len(obs.opponents), 4)
        self.assertTrue(obs.opponents[0].is_next_opponent)
        self.assertEqual(obs.opponents[0].hp, 10)
        self.assertTrue(obs.opponents[1].is_self)
        self.assertEqual(obs.opponents[1].hp, 10)
        self.assertEqual(obs.opponents[2].hp, 7)
        self.assertEqual(obs.opponents[3].hp, 6)

        # Stage 4: King HP fallback must never misread narrow '1' + unmatched '0' as 3.
        king_fb = self.reader._read_king_hp_fallback(rgb)
        self.assertIn(king_fb, (None, 10))
        self.assertNotEqual(king_fb, 3)

        # Stage 3: Self cyan-bar fallback independently recovers 10 even when digits are blanked.
        masked = rgb.copy()
        tb_x0, tb_y0, _, _ = self.reader._r_top_bar
        # Black out slot 1's white HP digits (y=75..92, x=slot1+106..160) while leaving bar y=90..93 intact.
        masked[tb_y0 + 75 : tb_y0 + 90, tb_x0 + 152 + 106 : tb_x0 + 152 + 160] = 0
        tb_rgb = self.reader._slice(masked, self.reader._r_top_bar)
        tb_hsv = cv2.cvtColor(tb_rgb, cv2.COLOR_RGB2HSV)
        opps_bar, self_hp_bar = self.reader._read_opponents(tb_rgb, tb_hsv)
        self.assertEqual(self_hp_bar, 10)
        self.assertEqual(opps_bar[1].hp, 10)

    def test_two_digit_opponent_hp_not_truncated_on_frames(self) -> None:
        cases = (
            ("f0015_m0_r1_battle_start.jpg", 10, [12, 10, 10, 12]),
            ("f0045_m0_r2_battle_start.jpg", 10, [11, 10, 10, 10]),
            ("f0460_m1_r1_battle_start.jpg", 10, [10, 10, 10, 12]),
        )
        for filename, expected_player_hp, expected_opp_hps in cases:
            with self.subTest(frame=filename):
                rgb = self._require_rgb(SESS_A, filename)
                obs = self.reader.read(rgb)
                self.assertEqual(obs.player_hp, expected_player_hp)
                self.assertEqual([o.hp for o in obs.opponents], expected_opp_hps)

    def test_real_low_hp_frames_read_accurately_without_false_inflation(self) -> None:
        cases = (
            (SESS_A, "f0139_m0_r5_unknown_unit.jpg", 4, [7, 6, 4, 0]),
            (SESS_A, "f0314_m0_r8_unknown_unit.jpg", 2, [6, 2, 1, 0]),
            (SESS_A, "f0672_m1_r6_deploy.jpg", 5, [7, 5, 0, 0]),
            (SESS_A, "f0624_m1_r5_unknown_unit.jpg", 8, [8, 7, 0, 0]),
            (SESS_B, "f0596_m0_r11_deploy.jpg", 1, [4, 1, 0, 0]),
            (SESS_B, "f0466_m0_r10_act_scout_opponent.jpg", 3, [4, 3, 0, 0]),
            (SESS_B, "f0156_m0_r5_act_bench_to_board.jpg", 6, [10, 6, 4, 0]),
            (SESS_B, "f2096_m4_r7_unknown_unit.jpg", 7, [7, 3, 2, 0]),
            (SESS_B, "f0071_m0_r3_act_bench_to_board.jpg", 9, [10, 9, 8, 4]),
        )
        for frame_dir, filename, expected_player_hp, expected_opp_hps in cases:
            with self.subTest(frame=filename):
                rgb = self._require_rgb(frame_dir, filename)
                obs = self.reader.read(rgb)
                self.assertEqual(obs.player_hp, expected_player_hp)
                self.assertEqual([o.hp for o in obs.opponents], expected_opp_hps)


class TestHpStateLatchesAndRecovery(unittest.TestCase):
    def test_mid_battle_hp_drop_ignored_across_three_battle_frames(self) -> None:
        tracker = ShadowStateTracker(ruler="dagger_duchess")
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=3,
                time_left=15,
                player_hp=10,
                team_cap=4,
            )
        )
        self.assertEqual(tracker.state.player_hp, 10)

        for t_left in (27, 26, 25):
            tracker.reconcile(
                ScreenObservation(
                    mode=ScreenMode.BATTLE,
                    round_number=3,
                    time_left=t_left,
                    player_hp=3,
                    team_cap=4,
                )
            )
            self.assertEqual(tracker.state.player_hp, 10)
            self.assertIsNone(tracker._pending_player_hp)

        # Even force=True during BATTLE must not commit a mid-battle HP drop.
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.BATTLE,
                round_number=3,
                time_left=20,
                player_hp=3,
                team_cap=4,
            ),
            force=True,
        )
        self.assertEqual(tracker.state.player_hp, 10)

    def test_stuck_low_hp_heals_after_three_agreeing_deploy_reads(self) -> None:
        tracker = ShadowStateTracker(ruler="dagger_duchess")
        tracker.state.round_number = 4
        tracker.state.team_cap = 5
        tracker._seen_team_cap = True
        tracker._max_confirmed_round = 4
        tracker.state.player_hp = 3

        board = {
            HexCoord(0, 1): SlotReading(occupied=True, stars=2, troop_id="knight"),
            HexCoord(0, 2): SlotReading(occupied=True, stars=2, troop_id="archer"),
            HexCoord(3, 1): SlotReading(occupied=True, stars=1, troop_id="valkyrie"),
        }
        obs_10 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=20,
            player_hp=10,
            team_deployed=3,
            team_cap=5,
            board_slots=board,
        )
        # First 2 DEPLOY reads must NOT heal yet.
        for _ in range(2):
            tracker.reconcile(obs_10)
            self.assertEqual(tracker.state.player_hp, 3)
        # Frames without an HP read and scouting frames are neutral (Dec 15: they used to reset
        # the count, which kept a misread latched for whole rounds).
        tracker.reconcile(replace(obs_10, player_hp=None))
        tracker.reconcile(replace(obs_10, mode=ScreenMode.SCOUTING))
        self.assertEqual(tracker.state.player_hp, 3)

        # 3rd agreeing DEPLOY read heals stuck HP back to 10.
        tracker.reconcile(obs_10)
        self.assertEqual(tracker.state.player_hp, 10)
        self.assertEqual(tracker.match_generation, 0)

    def test_upward_heal_resets_on_non_deploy_mismatch_and_respects_ruler_max(self) -> None:
        tracker = ShadowStateTracker(ruler="royale_king")
        tracker.state.round_number = 4
        tracker.state.team_cap = 5
        tracker._seen_team_cap = True
        tracker._max_confirmed_round = 4
        tracker.state.player_hp = 3

        obs_deploy_10 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            player_hp=10,
            team_cap=5,
        )
        for _ in range(2):
            tracker.reconcile(obs_deploy_10)
        self.assertEqual(tracker.state.player_hp, 3)

        # A BATTLE read of the same value neither counts nor resets; a read of the old value does.
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.BATTLE,
                round_number=4,
                player_hp=10,
                team_cap=5,
            )
        )
        self.assertEqual(tracker.state.player_hp, 3)
        tracker.reconcile(replace(obs_deploy_10, player_hp=3))
        tracker.reconcile(obs_deploy_10)
        tracker.reconcile(obs_deploy_10)
        self.assertEqual(tracker.state.player_hp, 3)

        # Mismatched value (9) resets streak and starts counting 9 instead.
        tracker.reconcile(
            ScreenObservation(
                mode=ScreenMode.DEPLOY,
                round_number=4,
                player_hp=9,
                team_cap=5,
            )
        )
        self.assertEqual(tracker.state.player_hp, 3)

        # Above ruler max HP (11 > 10 for Royale King) must never heal.
        obs_deploy_11 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            player_hp=11,
            team_cap=5,
        )
        for _ in range(5):
            tracker.reconcile(obs_deploy_11)
        self.assertEqual(tracker.state.player_hp, 3)

        # Goblin Queen allows healing up to 12 HP after 3 agreeing DEPLOY reads.
        gq_tracker = ShadowStateTracker(ruler="goblin_queen")
        gq_tracker.state.round_number = 4
        gq_tracker.state.team_cap = 5
        gq_tracker._seen_team_cap = True
        gq_tracker._max_confirmed_round = 4
        gq_tracker.state.player_hp = 4
        obs_gq_12 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            player_hp=12,
            team_cap=5,
        )
        for _ in range(2):
            gq_tracker.reconcile(obs_gq_12)
            self.assertEqual(gq_tracker.state.player_hp, 4)
        gq_tracker.reconcile(obs_gq_12)
        self.assertEqual(gq_tracker.state.player_hp, 12)

    def test_real_loss_on_entering_deploy_updates_hp_and_logs_round_outcome(self) -> None:
        fr = Mock()
        tracker = ShadowStateTracker(ruler="dagger_duchess")
        bot = MergeTacticsBot(
            Mock(),
            Mock(),
            RoyaleKingBrain(load_default_nnue=False),
            tracker,
            DEFAULT_LAYOUT,
            flight_recorder=fr,
            sleep_fn=lambda dt: None,
        )

        opps_r4 = (
            OpponentSlotReading(slot=0, is_self=True, alive=True, hp=10),
            OpponentSlotReading(slot=1, is_next_opponent=True, alive=True, hp=7),
            OpponentSlotReading(slot=2, alive=True, hp=6),
            OpponentSlotReading(slot=3, alive=True, hp=2),
        )
        obs_r4_deploy = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=15,
            elixir=6,
            player_hp=10,
            team_deployed=4,
            team_cap=5,
            opponents=opps_r4,
        )
        tracker.reconcile(obs_r4_deploy)
        bot._record_flight_step(None, obs_r4_deploy, BotAction(ActionKind.WAIT), False, 100.0)
        self.assertEqual(tracker.state.player_hp, 10)

        # Mid-battle glitch 10 -> 3 is ignored during BATTLE.
        for i in range(3):
            obs_b = ScreenObservation(
                mode=ScreenMode.BATTLE,
                round_number=4,
                time_left=27 - i,
                player_hp=3,
                team_cap=5,
                opponents=opps_r4,
            )
            tracker.reconcile(obs_b)
            bot._record_flight_step(None, obs_b, BotAction(ActionKind.WAIT), False, 105.0 + i)
        self.assertEqual(tracker.state.player_hp, 10)

        # Real 6-HP loss (10 -> 4) on entering R5 DEPLOY commits cleanly on 2nd frame and logs round_outcome.
        opps_r5 = (
            OpponentSlotReading(slot=0, alive=True, hp=7),
            OpponentSlotReading(slot=1, alive=True, hp=6),
            OpponentSlotReading(slot=2, is_self=True, alive=True, hp=4),
            OpponentSlotReading(slot=3, alive=False, hp=0),
        )
        obs_r5_deploy = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=20,
            elixir=5,
            player_hp=4,
            team_deployed=4,
            team_cap=6,
            opponents=opps_r5,
        )
        tracker.reconcile(obs_r5_deploy)
        self.assertEqual(tracker.state.player_hp, 10)  # 1st sudden-drop frame debounced
        bot._record_flight_step(None, obs_r5_deploy, BotAction(ActionKind.WAIT), False, 120.0)

        tracker.reconcile(obs_r5_deploy)
        self.assertEqual(tracker.state.player_hp, 4)  # 2nd frame commits real loss
        bot._record_flight_step(None, obs_r5_deploy, BotAction(ActionKind.WAIT), False, 121.0)

        outcomes = [
            call.args[0]
            for call in fr.record_event.call_args_list
            if call.args[0].get("event") == "round_outcome"
        ]
        self.assertEqual(len(outcomes), 1)
        self.assertEqual(outcomes[0]["outcome"], "loss")
        self.assertEqual(outcomes[0]["prev_round"], 4)
        self.assertEqual(outcomes[0]["round"], 5)
        self.assertEqual(outcomes[0]["hp_before"], 10)
        self.assertEqual(outcomes[0]["hp_after"], 4)
        self.assertEqual(outcomes[0]["hp_delta"], -6)


if __name__ == "__main__":
    unittest.main()
