"""Unit and corpus tests for round_outcome telemetry and enemy battle_start board reader."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from contracts import (
    ActionKind,
    BotAction,
    OpponentSlotReading,
    ScreenMode,
    ScreenObservation,
)
from mt_battle_board import enemy_board_to_global, read_enemy_battle_board
from mt_bot import FlightRecorder, MergeTacticsBot
from mt_layout import CLIENT_HEIGHT, CLIENT_WIDTH, DEFAULT_LAYOUT
from mt_state import ShadowStateTracker
from tools.combat_data import result_label
from tools.duchess import audit

ROOT = Path(__file__).resolve().parents[1]
DD2_BATTLES_PATH = ROOT / "assets" / "dd2_battles.json"
FRAME_ROOTS = (
    ROOT / "runs" / "flight_recorder",
    ROOT / "runs" / "dd2" / "shadow",
)


def _locate_battle_frame(sample_key: str, rel_frame: str) -> Path | None:
    session = sample_key.split("/", 1)[0]
    if "rec23" in session:
        return None
    for base in FRAME_ROOTS:
        cand = base / session / rel_frame
        if cand.is_file():
            return cand
    return None


class RoundOutcomeTelemetryTests(unittest.TestCase):
    def _make_bot(self, recorder: object) -> tuple[MergeTacticsBot, ShadowStateTracker]:
        tracker = ShadowStateTracker("dagger_duchess")
        bot = MergeTacticsBot(
            Mock(),
            Mock(),
            Mock(),
            tracker,
            DEFAULT_LAYOUT,
            ruler="dagger_duchess",
            flight_recorder=recorder,  # type: ignore[arg-type]
        )
        return bot, tracker

    def test_round_outcome_records_opponents_hp_hp_raw_and_next_opponent_deltas(self) -> None:
        recorder = Mock()
        recorder.record_keyframe.return_value = True
        bot, tracker = self._make_bot(recorder)

        r1_opps = (
            OpponentSlotReading(0, is_self=True, alive=True, hp=10, ruler="dagger_duchess"),
            OpponentSlotReading(1, is_next_opponent=True, alive=True, hp=8, ruler="royale_king"),
            OpponentSlotReading(2, alive=True, hp=7, ruler="spirit_empress"),
            OpponentSlotReading(3, alive=True, hp=6, ruler="grand_warden"),
        )
        obs_r1 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            player_hp=10,
            team_cap=2,
            opponents=r1_opps,
        )
        tracker.reconcile(obs_r1)
        bot._record_flight_step(None, obs_r1, BotAction(ActionKind.WAIT), False, 10.0)

        # Transient OCR drop on slot 1 HP during same deploy round should keep previous HP=8.
        obs_r1_drop = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            player_hp=10,
            team_cap=2,
            opponents=(
                OpponentSlotReading(0, is_self=True, alive=True, hp=10),
                OpponentSlotReading(1, is_next_opponent=True, alive=True, hp=None),
                OpponentSlotReading(2, alive=True, hp=7),
                OpponentSlotReading(3, alive=True, hp=6),
            ),
        )
        bot._record_flight_step(None, obs_r1_drop, BotAction(ActionKind.WAIT), False, 11.0)

        obs_battle = ScreenObservation(
            mode=ScreenMode.BATTLE,
            round_number=1,
            time_left=30,
            player_hp=10,
            opponents=r1_opps,
        )
        bot._record_flight_step(None, obs_battle, BotAction(ActionKind.WAIT), False, 15.0)

        # Round 2 deploy: our HP unchanged (10), opponent slot 1 dropped from 8 -> 5.
        r2_opps = (
            OpponentSlotReading(0, is_self=True, alive=True, hp=10, ruler="dagger_duchess"),
            OpponentSlotReading(1, alive=True, hp=5, ruler="royale_king"),
            OpponentSlotReading(2, is_next_opponent=True, alive=True, hp=7, ruler="spirit_empress"),
            OpponentSlotReading(3, alive=True, hp=6, ruler="grand_warden"),
        )
        obs_r2 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            player_hp=10,
            team_cap=3,
            opponents=r2_opps,
        )
        tracker.reconcile(obs_r2)
        bot._record_flight_step(None, obs_r2, BotAction(ActionKind.WAIT), False, 35.0)

        outcomes = [
            call.args[0]
            for call in recorder.record_event.call_args_list
            if call.args[0].get("event") == "round_outcome"
        ]
        self.assertEqual(len(outcomes), 1)
        ev = outcomes[0]
        self.assertEqual(ev["hp_raw"], 10)
        self.assertEqual(ev["hp_before"], 10)
        self.assertEqual(ev["hp_after"], 10)
        self.assertEqual(ev["hp_delta"], 0)
        self.assertEqual(ev["outcome"], "unknown")
        self.assertEqual(ev["next_opponent_slot"], 1)
        self.assertEqual(ev["next_opponent_hp_before"], 8)
        self.assertEqual(ev["next_opponent_hp_after"], 5)
        self.assertEqual(set(ev["opponents_hp"].keys()), {"0", "1", "2", "3"})
        self.assertEqual(
            ev["opponents_hp"]["1"],
            {
                "hp": 5,
                "alive": True,
                "is_next_opponent": False,
                "is_self": False,
                "ruler": "royale_king",
            },
        )
        self.assertEqual(ev["opponents_hp_before"]["1"]["hp"], 8)
        self.assertTrue(ev["opponents_hp_before"]["1"]["is_next_opponent"])

        # Backward compatibility with combat_data.result_label and tools.duchess.audit.
        self.assertIsNone(result_label(ev))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "telemetry.jsonl").write_text(json.dumps(ev) + "\n", encoding="utf-8")
            rep = audit(p)
            self.assertEqual(rep["hp_reversals"], 0)

    def test_round_outcome_tracks_unique_ruler_across_slot_reorder(self) -> None:
        recorder = Mock()
        bot, tracker = self._make_bot(recorder)

        obs_r1 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            player_hp=10,
            team_cap=2,
            opponents=(
                OpponentSlotReading(0, is_self=True, alive=True, hp=10, ruler="dagger_duchess"),
                OpponentSlotReading(1, is_next_opponent=True, alive=True, hp=8, ruler="royale_king"),
                OpponentSlotReading(2, alive=True, hp=7, ruler="spirit_empress"),
                OpponentSlotReading(3, alive=True, hp=6, ruler="grand_warden"),
            ),
        )
        tracker.reconcile(obs_r1)
        bot._record_flight_step(None, obs_r1, BotAction(ActionKind.WAIT), False, 1.0)

        # Portraits reorder after round 1: royale_king drops 8 -> 4 and moves to slot 3.
        obs_r2 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            player_hp=10,
            team_cap=3,
            opponents=(
                OpponentSlotReading(0, is_self=True, alive=True, hp=10, ruler="dagger_duchess"),
                OpponentSlotReading(1, alive=True, hp=7, ruler="spirit_empress"),
                OpponentSlotReading(2, alive=True, hp=6, ruler="grand_warden"),
                OpponentSlotReading(3, alive=True, hp=4, ruler="royale_king"),
            ),
        )
        tracker.reconcile(obs_r2)
        bot._record_flight_step(None, obs_r2, BotAction(ActionKind.WAIT), False, 25.0)

        ev = next(
            call.args[0]
            for call in recorder.record_event.call_args_list
            if call.args[0].get("event") == "round_outcome"
        )
        self.assertEqual(ev["next_opponent_slot"], 1)
        self.assertEqual(ev["next_opponent_hp_before"], 8)
        self.assertEqual(ev["next_opponent_hp_after"], 4)

    def test_round_outcome_avoids_self_hp_when_slots_swap_without_rulers(self) -> None:
        recorder = Mock()
        bot, tracker = self._make_bot(recorder)

        obs_r1 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            player_hp=8,
            team_cap=2,
            opponents=(
                OpponentSlotReading(0, is_self=False, is_next_opponent=True, alive=True, hp=10),
                OpponentSlotReading(1, is_self=True, alive=True, hp=8),
            ),
        )
        tracker.reconcile(obs_r1)
        bot._record_flight_step(None, obs_r1, BotAction(ActionKind.WAIT), False, 1.0)

        # After we win, we move into slot 0 (is_self=True) and rulers are unknown.
        obs_r2 = ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            player_hp=8,
            team_cap=3,
            opponents=(
                OpponentSlotReading(0, is_self=True, alive=True, hp=8),
                OpponentSlotReading(1, is_self=False, alive=True, hp=6),
            ),
        )
        tracker.reconcile(obs_r2)
        bot._record_flight_step(None, obs_r2, BotAction(ActionKind.WAIT), False, 20.0)

        ev = next(
            call.args[0]
            for call in recorder.record_event.call_args_list
            if call.args[0].get("event") == "round_outcome"
        )
        self.assertEqual(ev["next_opponent_slot"], 0)
        self.assertEqual(ev["next_opponent_hp_before"], 10)
        self.assertIsNone(ev["next_opponent_hp_after"])


class FlightRecorderBattleStartHookTests(unittest.TestCase):
    def test_flight_recorder_attaches_enemy_board_battle_on_worker_thread(self) -> None:
        caller_tid = threading.get_ident()
        seen_threads: list[int] = []

        def fake_reader(_frame: np.ndarray) -> dict[str, dict[str, object]]:
            seen_threads.append(threading.get_ident())
            return {
                "0,2": {
                    "row": 0,
                    "col": 2,
                    "troop_id": "giant",
                    "stars": 2,
                    "has_item": False,
                    "confidence": 0.88,
                }
            }

        dummy = np.zeros((100, 100, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            with FlightRecorder(tmp, battle_board_reader=fake_reader) as fr:
                ok = fr.record_keyframe(
                    "battle_start",
                    dummy,
                    now_ts=12.5,
                    match_generation=0,
                    round_number=3,
                    extra={"next_opponent_slot": 2, "time_left": 30},
                    bypass_interval=True,
                )
                self.assertTrue(ok)
                self.assertTrue(fr.flush(timeout=2.0))

            lines = [
                json.loads(line)
                for line in (Path(tmp) / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(lines), 1)
            rec = lines[0]
            self.assertEqual(rec["category"], "battle_start")
            self.assertTrue(rec["saved"])
            self.assertIn("enemy_board_battle", rec)
            self.assertEqual(rec["enemy_board_battle"]["0,2"]["troop_id"], "giant")
            self.assertEqual(rec["enemy_board_battle"]["0,2"]["stars"], 2)
            self.assertEqual(len(seen_threads), 1)
            self.assertNotEqual(seen_threads[0], caller_tid)

    def test_flight_recorder_handles_battle_reader_exception(self) -> None:
        def boom(_frame: np.ndarray) -> dict[str, object]:
            raise RuntimeError("boom")

        dummy = np.zeros((100, 100, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            with FlightRecorder(tmp, battle_board_reader=boom) as fr:
                self.assertTrue(
                    fr.record_keyframe(
                        "battle_start",
                        dummy,
                        now_ts=1.0,
                        bypass_interval=True,
                    )
                )
                self.assertTrue(fr.flush(timeout=2.0))
            rec = json.loads(
                (Path(tmp) / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()[0]
            )
            self.assertEqual(rec["enemy_board_battle"], {})


class BattleBoardReaderTests(unittest.TestCase):
    def test_invalid_and_blank_frames_return_empty_dict(self) -> None:
        self.assertEqual(read_enemy_battle_board(None), {})
        self.assertEqual(read_enemy_battle_board(np.zeros((20, 20, 3), dtype=np.uint8)), {})
        self.assertEqual(
            read_enemy_battle_board(np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)),
            {},
        )

    def test_read_enemy_battle_board_on_dd2_battles_corpus(self) -> None:
        if not DD2_BATTLES_PATH.is_file():
            self.skipTest("assets/dd2_battles.json not available")
        import cv2
        from mt_vision import ScreenReader

        corpus = json.loads(DD2_BATTLES_PATH.read_text(encoding="utf-8"))
        available: list[tuple[str, Path, dict[str, dict[str, object]]]] = []
        for sample_key, entry in corpus.items():
            fp = _locate_battle_frame(sample_key, entry["frame"])
            if fp is not None:
                available.append((sample_key, fp, entry["board"]))
        if not available:
            self.skipTest("No saved battle_start frames from assets/dd2_battles.json available locally")

        reader = ScreenReader()
        tp = fp_cnt = fn = 0
        star_ok = id_ok = id_known = 0

        for idx, (sample_key, fp, gt_board) in enumerate(available):
            bgr = cv2.imread(str(fp))
            self.assertIsNotNone(bgr, f"Failed to load {fp}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pred = read_enemy_battle_board(rgb, reader=reader)

            if idx == 0:
                # Verify lazy-bank reader=None matches ScreenReader path identically.
                self.assertEqual(read_enemy_battle_board(rgb, reader=None), pred)

            for cell_key, unit in pred.items():
                self.assertEqual(
                    set(unit.keys()),
                    {"row", "col", "troop_id", "stars", "has_item", "confidence"},
                )
                self.assertEqual(cell_key, f"{unit['row']},{unit['col']}")
                self.assertIn(unit["row"], range(4))
                self.assertIn(unit["col"], range(5))
                self.assertIn(unit["stars"], range(1, 5))
                self.assertIsInstance(unit["has_item"], bool)
                self.assertGreaterEqual(unit["confidence"], 0.0)
                self.assertLessEqual(unit["confidence"], 1.0)

            gmap = enemy_board_to_global(pred)
            self.assertEqual(len(gmap), len(pred))
            for gidx in gmap:
                self.assertIn(gidx, range(20, 40))

            gt_keys = set(gt_board.keys())
            pr_keys = set(pred.keys())
            matched = gt_keys & pr_keys
            tp += len(matched)
            fp_cnt += len(pr_keys - gt_keys)
            fn += len(gt_keys - pr_keys)
            for k in matched:
                if pred[k]["stars"] == gt_board[k]["stars"]:
                    star_ok += 1
                if pred[k]["troop_id"] is not None:
                    id_known += 1
                    if pred[k]["troop_id"] == gt_board[k]["troop_id"]:
                        id_ok += 1

        prec = tp / max(1, tp + fp_cnt)
        rec = tp / max(1, tp + fn)
        f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
        star_acc = star_ok / max(1, tp)
        id_prec = id_ok / max(1, id_known)

        self.assertGreaterEqual(prec, 0.95, f"Position precision {prec:.3f} < 0.95")
        self.assertGreaterEqual(rec, 0.95, f"Position recall {rec:.3f} < 0.95")
        self.assertGreaterEqual(f1, 0.95, f"Position F1 {f1:.3f} < 0.95")
        self.assertGreaterEqual(star_acc, 0.95, f"Star accuracy {star_acc:.3f} < 0.95")
        if id_known:
            self.assertGreaterEqual(id_prec, 0.98, f"Troop ID precision {id_prec:.3f} < 0.98")


if __name__ == "__main__":
    unittest.main()
