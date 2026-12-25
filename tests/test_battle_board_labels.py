"""Regression & integration tests for Dec 14 battle-board fixes and scout fusion.

Covers:
1. 'Start!'-banner false-positive item suppression on row 0 without losing true items
   (including real items near the 'Start!' banner).
2. `fuse_enemy_battle_with_scout` (Fusion A + Fusion B, star compatibility, moved-unit
   veto, empty/Assassin-jumped board recovery, slot/round/match gating).
3. `FlightRecorder` async worker integration for same-round scout + battle_start fusion.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from mt_battle_board import (
    _detect_battle_item,
    enemy_board_to_global,
    fuse_enemy_battle_with_scout,
    read_enemy_battle_board,
)
from mt_bot import FlightRecorder
from mt_vision import ScreenReader

ROOT = Path(__file__).resolve().parents[1]
LABELS_PATH = ROOT / "assets" / "battle_labels_S1.json"
FR_ROOT = ROOT / "runs" / "flight_recorder"


def _load_rgb(session: str, rel_frame: str) -> np.ndarray | None:
    path = FR_ROOT / session / rel_frame
    if not path.is_file():
        return None
    bgr = cv2.imread(str(path))
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class StartBannerItemSuppressionTests(unittest.TestCase):
    def test_synthetic_start_banner_overlap_suppresses_fp_but_keeps_purple_badge(self) -> None:
        # Build a synthetic 608x1094 client image with bar at (272, 528).
        # Item patch spans y=537..556, x=270..290 (19x20 = 380 px).
        bar_x0, bar_y = 272, 528
        sx0, sy0 = 100, 340
        start_zone = np.zeros((300, 400), dtype=np.uint8)
        # Mark full item patch area inside start_zone (simulating 'Start!' letters + outline).
        start_zone[537 - sy0 : 556 - sy0, 270 - sx0 : 290 - sx0] = 255

        # Case 1: Bright yellow-green 'Start!' letters + thick black outline (no purple).
        fp_img = np.full((1094, 608, 3), 80, dtype=np.uint8)
        patch = fp_img[bar_y + 9 : bar_y + 28, bar_x0 - 2 : bar_x0 + 18]
        # Alternating black outline & bright yellow-green stripes -> high std, high edges, high dark_border.
        patch[::2, :] = (235, 240, 35)   # bright yellow-green (H~31, S~218, V~240)
        patch[1::2, :] = (15, 15, 15)    # black outline (V=15)
        self.assertFalse(_detect_battle_item(fp_img, bar_x0, bar_y, start_zone, sx0, sy0))

        # Case 2: Real purple equipment badge overlapping start_zone on its edge.
        tp_img = np.full((1094, 608, 3), 80, dtype=np.uint8)
        tp_patch = tp_img[bar_y + 9 : bar_y + 28, bar_x0 - 2 : bar_x0 + 18]
        tp_patch[:, :] = (110, 40, 150)  # purple badge background (H~140, S~187, V~150)
        tp_patch[4:15:2, 4:16] = (245, 245, 250)  # crisp bright icon strokes -> high std & edges
        tp_patch[:2, :] = (20, 15, 25)   # dark frame border
        self.assertTrue(_detect_battle_item(tp_img, bar_x0, bar_y, start_zone, sx0, sy0))

    def test_start_banner_frames_have_zero_row0_item_fps_and_preserve_true_items(self) -> None:
        session = "session_rec28"
        # Frames that previously had Start!-banner has_item=True FPs on row 0 (0,2 / 0,3),
        # along with ground-truth item locations on those frames.
        cases = [
            ("frames/f0302_m0_r7_battle_start.jpg", set()),
            ("frames/f0435_m0_r9_battle_start.jpg", set()),
            ("frames/f0604_m1_r4_battle_start.jpg", set()),
            ("frames/f0723_m1_r6_battle_start.jpg", set()),
            ("frames/f0750_m2_r1_battle_start.jpg", {"1,2"}),
            ("frames/f0815_m2_r3_battle_start.jpg", {"3,1"}),
            ("frames/f0909_m2_r5_battle_start.jpg", {"2,3"}),
            ("frames/f1024_m2_r7_battle_start.jpg", {"2,3"}),
            ("frames/f1078_m2_r8_battle_start.jpg", {"1,0"}),
        ]
        loaded = [(rel, gt_items, _load_rgb(session, rel)) for rel, gt_items in cases]
        if not any(img is not None for _, _, img in loaded):
            self.skipTest("session_rec28 frames not available locally")

        reader = ScreenReader()
        for rel, gt_items, rgb in loaded:
            if rgb is None:
                continue
            pred = read_enemy_battle_board(rgb, reader=reader)
            pred_items = {k for k, u in pred.items() if u["has_item"]}
            row0_items = {k for k in pred_items if k.startswith("0,")}
            self.assertEqual(row0_items, set(), f"False row-0 item on {rel}: {row0_items}")
            self.assertEqual(pred_items, gt_items, f"Item mismatch on {rel}")

    def test_real_row0_item_near_start_banner_is_preserved(self) -> None:
        rgb_tp = _load_rgb("session_rec27", "frames/f1109_m1_r7_battle_start.jpg")
        rgb_fp = _load_rgb("session_rec27", "frames/f0054_m0_r2_battle_start.jpg")
        if rgb_tp is None or rgb_fp is None:
            self.skipTest("session_rec27 frames not available locally")

        reader = ScreenReader()
        pred_tp = read_enemy_battle_board(rgb_tp, reader=reader)
        self.assertIn("0,3", pred_tp)
        self.assertTrue(
            pred_tp["0,3"]["has_item"],
            "True row-0 valkyrie item at 0,3 overlapping Start! must remain detected",
        )

        pred_fp = read_enemy_battle_board(rgb_fp, reader=reader)
        self.assertIn("0,2", pred_fp)
        self.assertFalse(
            pred_fp["0,2"]["has_item"],
            "Start!-banner FP on 0,2 pekka must be suppressed",
        )

    def test_full_20_battle_corpus_metrics_raw_and_fused(self) -> None:
        if not LABELS_PATH.is_file():
            self.skipTest("assets/battle_labels_S1.json not available")
        tpath = FR_ROOT / "session_rec28" / "telemetry.jsonl"
        if not tpath.is_file():
            self.skipTest("session_rec28 telemetry not available locally")

        labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
        entries = [
            (k, v)
            for k, v in labels.items()
            if isinstance(v, dict) and v.get("session") == "session_rec28"
        ]
        events = [
            json.loads(line)
            for line in tpath.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        scouts_by_mrs: dict[tuple[int, int, int], dict[str, dict[str, object]]] = {}
        bs_by_mr: dict[tuple[int, int], dict[str, object]] = {}
        for ev in events:
            if ev.get("category") == "scout_enemy_item":
                slot = ev.get("opponent_slot")
                if slot is not None:
                    scouts_by_mrs[(int(ev["match_generation"]), int(ev["round"]), int(slot))] = (
                        ev.get("scouted_board") or {}
                    )
            elif ev.get("category") == "battle_start":
                bs_by_mr[(int(ev["match_generation"]), int(ev["round"]))] = ev

        reader = ScreenReader()
        raw_item_tp = raw_item_fp = 0
        fus_a_id_ok = fus_a_id_known = 0
        fus_b_tp = fus_b_fp = fus_b_fn = 0
        fus_b_id_ok = fus_b_id_known = 0
        fus_b_it_tp = fus_b_it_fp = fus_b_it_fn = 0
        gt_total = 0

        for _, entry in entries:
            rgb = _load_rgb("session_rec28", entry["frame"])
            self.assertIsNotNone(rgb, f"Missing frame {entry['frame']}")
            m, r = int(entry["match_generation"]), int(entry["round"])
            gt = entry["board"]
            gt_total += len(gt)
            bs = bs_by_mr[(m, r)]
            ns = bs.get("next_opponent_slot")
            sct = scouts_by_mrs.get((m, r, int(ns)), {}) if ns is not None else {}

            raw = read_enemy_battle_board(rgb, reader=reader)
            for k in set(gt) & set(raw):
                if gt[k].get("has_item") and raw[k]["has_item"]:
                    raw_item_tp += 1
                elif not gt[k].get("has_item") and raw[k]["has_item"]:
                    raw_item_fp += 1

            fus_a = fuse_enemy_battle_with_scout(
                raw,
                sct,
                recover_missing_row0=False,
                battle_opponent_slot=ns,
                scout_opponent_slot=ns,
                battle_round=r,
                scout_round=r,
                battle_match_generation=m,
                scout_match_generation=m,
            )
            for k in set(gt) & set(fus_a):
                if fus_a[k]["troop_id"] is not None:
                    fus_a_id_known += 1
                    if fus_a[k]["troop_id"] == gt[k]["troop_id"]:
                        fus_a_id_ok += 1

            fus_b = fuse_enemy_battle_with_scout(
                raw,
                sct,
                recover_missing_row0=True,
                battle_opponent_slot=ns,
                scout_opponent_slot=ns,
                battle_round=r,
                scout_round=r,
                battle_match_generation=m,
                scout_match_generation=m,
            )
            gk, pk = set(gt), set(fus_b)
            mat = gk & pk
            fus_b_tp += len(mat)
            fus_b_fp += len(pk - gk)
            fus_b_fn += len(gk - pk)
            for k in mat:
                if fus_b[k]["troop_id"] is not None:
                    fus_b_id_known += 1
                    if fus_b[k]["troop_id"] == gt[k]["troop_id"]:
                        fus_b_id_ok += 1
                gi, pi = bool(gt[k].get("has_item")), bool(fus_b[k]["has_item"])
                if gi and pi:
                    fus_b_it_tp += 1
                elif (not gi) and pi:
                    fus_b_it_fp += 1
                elif gi and (not pi):
                    fus_b_it_fn += 1
            for k in gk - pk:
                if gt[k].get("has_item"):
                    fus_b_it_fn += 1
            for k in pk - gk:
                if fus_b[k]["has_item"]:
                    fus_b_it_fp += 1

        self.assertEqual(gt_total, 91)
        self.assertEqual(raw_item_fp, 0, "All Start!-banner item FPs must be eliminated")
        self.assertEqual(raw_item_tp, 5)

        fus_a_prec = fus_a_id_ok / max(1, fus_a_id_known)
        fus_a_rec = fus_a_id_ok / gt_total
        self.assertGreaterEqual(fus_a_prec, 0.96)
        self.assertGreaterEqual(fus_a_rec, 0.60)

        fus_b_pos_p = fus_b_tp / max(1, fus_b_tp + fus_b_fp)
        fus_b_pos_r = fus_b_tp / gt_total
        fus_b_pos_f1 = 2.0 * fus_b_pos_p * fus_b_pos_r / max(1e-9, fus_b_pos_p + fus_b_pos_r)
        fus_b_id_p = fus_b_id_ok / max(1, fus_b_id_known)
        fus_b_id_r = fus_b_id_ok / gt_total
        self.assertGreaterEqual(fus_b_pos_f1, 0.98)
        self.assertGreaterEqual(fus_b_id_p, 0.95)
        self.assertGreaterEqual(fus_b_id_r, 0.70)
        self.assertEqual((fus_b_it_tp, fus_b_it_fp, fus_b_it_fn), (6, 0, 0))


class ScoutBattleFusionUnitTests(unittest.TestCase):
    def test_fills_none_ids_and_preserves_confident_battle_ids(self) -> None:
        battle = {
            "0,1": {
                "row": 0,
                "col": 1,
                "troop_id": None,
                "stars": 1,
                "has_item": False,
                "confidence": 0.41,
            },
            "0,3": {
                "row": 0,
                "col": 3,
                "troop_id": None,
                "stars": 3,
                "has_item": False,
                "confidence": 0.35,
            },
            "3,0": {
                "row": 3,
                "col": 0,
                "troop_id": "witch",
                "stars": 2,
                "has_item": True,
                "confidence": 0.77,
            },
        }
        scout = {
            "0,1": {"troop_id": "royal_ghost", "stars": 1, "has_item": False},
            "0,3": {"troop_id": "mega_knight", "stars": 2, "has_item": False},  # upgraded 2*->3*
            "3,0": {"troop_id": "archer", "stars": 2, "has_item": False},  # must NOT overwrite
        }
        fused = fuse_enemy_battle_with_scout(battle, scout, recover_missing_row0=False)

        # Input dicts must not be mutated.
        self.assertIsNone(battle["0,1"]["troop_id"])
        self.assertNotIn("id_source", battle["3,0"])

        self.assertEqual(fused["0,1"]["troop_id"], "royal_ghost")
        self.assertEqual(fused["0,1"]["id_source"], "scout_fused")
        self.assertEqual(fused["0,3"]["troop_id"], "mega_knight")
        self.assertEqual(fused["0,3"]["stars"], 3)
        self.assertEqual(fused["0,3"]["id_source"], "scout_fused")
        self.assertEqual(fused["3,0"]["troop_id"], "witch")
        self.assertEqual(fused["3,0"]["id_source"], "battle")
        self.assertTrue(fused["3,0"]["has_item"])

        gmap = enemy_board_to_global(fused)
        self.assertEqual(len(gmap), 3)

    def test_rejects_downgrade_and_relocated_unit_but_recovers_start_glare_stars(self) -> None:
        # Mimics a recorded round (pekka*2 moved 0,2 -> 0,4, replaced by 1* unit at 0,2)
        # and a recorded round (non-Start! 0,1 downgraded 2* -> 1*).
        battle = {
            "0,1": {"row": 0, "col": 1, "troop_id": None, "stars": 1, "has_item": False, "confidence": 0.3},
            "0,2": {"row": 0, "col": 2, "troop_id": None, "stars": 1, "has_item": False, "confidence": 0.3},
            "0,4": {"row": 0, "col": 4, "troop_id": "pekka", "stars": 2, "has_item": False, "confidence": 0.8},
        }
        scout = {
            "0,1": {"troop_id": "dark_prince", "stars": 2, "has_item": False},
            "0,2": {"troop_id": "pekka", "stars": 2, "has_item": False},
            "0,4": {"troop_id": None, "stars": 1, "has_item": False},
        }
        fused = fuse_enemy_battle_with_scout(battle, scout, recover_missing_row0=False)
        self.assertIsNone(fused["0,1"]["troop_id"])
        self.assertIsNone(fused["0,2"]["troop_id"])
        self.assertEqual(fused["0,4"]["troop_id"], "pekka")

        # Mimics a recorded round (0,2 stab_goblin*3 under-read to 1* by Start! glare, did NOT relocate).
        battle_glare = {
            "0,2": {"row": 0, "col": 2, "troop_id": None, "stars": 1, "has_item": False, "confidence": 0.4},
        }
        scout_glare = {
            "0,2": {"troop_id": "stab_goblin", "stars": 3, "has_item": False},
        }
        fused_glare = fuse_enemy_battle_with_scout(battle_glare, scout_glare, recover_missing_row0=False)
        self.assertEqual(fused_glare["0,2"]["troop_id"], "stab_goblin")
        self.assertEqual(fused_glare["0,2"]["stars"], 3)
        self.assertEqual(fused_glare["0,2"]["id_source"], "scout_fused")

    def test_recovers_empty_assassin_jumped_board_and_missing_row0_only_when_enabled(self) -> None:
        # Empty battle_board (where Assassin jumped before battle_start).
        scout_1_2 = {
            "0,2": {"troop_id": "stab_goblin", "stars": 1, "has_item": False},
            "0,4": {"troop_id": "bandit", "stars": 1, "has_item": True},
        }
        self.assertEqual(
            fuse_enemy_battle_with_scout({}, scout_1_2, recover_missing_row0=False),
            {},
        )
        recovered = fuse_enemy_battle_with_scout({}, scout_1_2, recover_missing_row0=True)
        self.assertEqual(set(recovered.keys()), {"0,2", "0,4"})
        self.assertEqual(recovered["0,2"]["troop_id"], "stab_goblin")
        self.assertEqual(recovered["0,2"]["id_source"], "scout_recovered")
        self.assertEqual(recovered["0,4"]["troop_id"], "bandit")
        self.assertTrue(recovered["0,4"]["has_item"])
        self.assertEqual(recovered["0,4"]["id_source"], "scout_recovered")

        # Missing row-0 under Start! with consistent backline (recovers row 0, NOT backline 3,2).
        battle_partial = {
            "2,2": {"row": 2, "col": 2, "troop_id": None, "stars": 1, "has_item": False, "confidence": 0.3},
            "2,3": {"row": 2, "col": 3, "troop_id": "dart_goblin", "stars": 2, "has_item": False, "confidence": 0.7},
            "3,3": {"row": 3, "col": 3, "troop_id": "archer", "stars": 2, "has_item": False, "confidence": 0.8},
        }
        scout_partial = {
            "0,2": {"troop_id": "stab_goblin", "stars": 3, "has_item": False},
            "0,3": {"troop_id": "royal_ghost", "stars": 2, "has_item": False},
            "2,2": {"troop_id": "bomber", "stars": 1, "has_item": False},
            "3,2": {"troop_id": "dart_goblin", "stars": 2, "has_item": False},
            "3,3": {"troop_id": "archer", "stars": 2, "has_item": False},
        }
        fused = fuse_enemy_battle_with_scout(battle_partial, scout_partial, recover_missing_row0=True)
        self.assertIn("0,2", fused)
        self.assertIn("0,3", fused)
        self.assertEqual(fused["0,2"]["id_source"], "scout_recovered")
        self.assertEqual(fused["0,3"]["id_source"], "scout_recovered")
        self.assertEqual(fused["2,2"]["troop_id"], "bomber")
        self.assertEqual(fused["2,2"]["id_source"], "scout_fused")
        self.assertNotIn("3,2", fused)  # backline unit moved -> must NOT be copied

    def test_mismatched_slot_round_or_match_generation_blocks_fusion(self) -> None:
        battle = {
            "0,2": {"row": 0, "col": 2, "troop_id": None, "stars": 2, "has_item": False, "confidence": 0.3},
        }
        scout = {
            "0,2": {"troop_id": "mega_knight", "stars": 2, "has_item": False},
            "0,3": {"troop_id": "mini_pekka", "stars": 2, "has_item": False},
        }
        # Wrong opponent slot
        res_slot = fuse_enemy_battle_with_scout(
            battle, scout, battle_opponent_slot=2, scout_opponent_slot=1
        )
        self.assertEqual(set(res_slot.keys()), {"0,2"})
        self.assertIsNone(res_slot["0,2"]["troop_id"])
        self.assertEqual(res_slot["0,2"]["id_source"], "battle")

        # Unknown battle slot vs known scout slot
        res_none_slot = fuse_enemy_battle_with_scout(
            battle, scout, battle_opponent_slot=None, scout_opponent_slot=1
        )
        self.assertEqual(set(res_none_slot.keys()), {"0,2"})
        self.assertIsNone(res_none_slot["0,2"]["troop_id"])

        # Wrong round
        res_round = fuse_enemy_battle_with_scout(
            battle, scout, battle_round=4, scout_round=3
        )
        self.assertEqual(set(res_round.keys()), {"0,2"})
        self.assertIsNone(res_round["0,2"]["troop_id"])

        # Wrong match generation
        res_gen = fuse_enemy_battle_with_scout(
            battle, scout, battle_match_generation=1, scout_match_generation=0
        )
        self.assertEqual(set(res_gen.keys()), {"0,2"})
        self.assertIsNone(res_gen["0,2"]["troop_id"])


class FlightRecorderScoutFusionTests(unittest.TestCase):
    def test_flight_recorder_fuses_same_round_matching_scout_and_recovers_empty_board(self) -> None:
        calls = {"n": 0}

        def fake_reader(_frame: np.ndarray) -> dict[str, dict[str, object]]:
            calls["n"] += 1
            if calls["n"] == 1:
                # Round 3: 0,2 unknown, 0,3 occluded by Start!
                return {
                    "0,2": {
                        "row": 0,
                        "col": 2,
                        "troop_id": None,
                        "stars": 2,
                        "has_item": False,
                        "confidence": 0.42,
                    },
                    "3,1": {
                        "row": 3,
                        "col": 1,
                        "troop_id": "musketeer",
                        "stars": 2,
                        "has_item": True,
                        "confidence": 0.85,
                    },
                }
            # Round 4: empty battle_board (Assassin jump)
            return {}

        dummy = np.zeros((100, 100, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            with FlightRecorder(tmp, battle_board_reader=fake_reader, min_category_interval_s=5.0) as fr:
                # Scout wrong slot (slot 1) first, then right slot (slot 2) within throttle window!
                fr.record_keyframe(
                    "scout_enemy_item",
                    dummy,
                    now_ts=10.0,
                    match_generation=0,
                    round_number=3,
                    extra={
                        "opponent_slot": 1,
                        "has_enemy_item": False,
                        "scouted_board": {
                            "0,2": {"troop_id": "giant", "stars": 2, "has_item": False},
                        },
                    },
                )
                # Second scout within 5.0s is JPEG-throttled, yet must still update latest scout cache!
                throttled = fr.record_keyframe(
                    "scout_enemy_item",
                    dummy,
                    now_ts=11.0,
                    match_generation=0,
                    round_number=3,
                    extra={
                        "opponent_slot": 2,
                        "has_enemy_item": False,
                        "scouted_board": {
                            "0,2": {"troop_id": "mega_knight", "stars": 2, "has_item": False},
                            "0,3": {"troop_id": "dark_prince", "stars": 1, "has_item": False},
                            "3,1": {"troop_id": "archer", "stars": 2, "has_item": False},
                        },
                    },
                )
                self.assertFalse(throttled)

                fr.record_keyframe(
                    "battle_start",
                    dummy,
                    now_ts=12.0,
                    match_generation=0,
                    round_number=3,
                    extra={"next_opponent_slot": 2, "time_left": 30},
                    bypass_interval=True,
                )

                # Round 4: scout slot 0, then empty battle_start for slot 0.
                fr.record_keyframe(
                    "scout_enemy_item",
                    dummy,
                    now_ts=40.0,
                    match_generation=0,
                    round_number=4,
                    extra={
                        "opponent_slot": 0,
                        "has_enemy_item": True,
                        "scouted_board": {
                            "0,2": {"troop_id": "stab_goblin", "stars": 1, "has_item": False},
                            "0,4": {"troop_id": "bandit", "stars": 1, "has_item": True},
                        },
                    },
                    bypass_interval=True,
                )
                fr.record_keyframe(
                    "battle_start",
                    dummy,
                    now_ts=45.0,
                    match_generation=0,
                    round_number=4,
                    extra={"next_opponent_slot": 0, "time_left": 30},
                    bypass_interval=True,
                )
                self.assertTrue(fr.flush(timeout=2.0))

            recs = [
                json.loads(line)
                for line in (Path(tmp) / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            bs_recs = [r for r in recs if r.get("category") == "battle_start"]
            self.assertEqual(len(bs_recs), 2)

            # Round 3 checks
            r3 = bs_recs[0]
            eb3 = r3["enemy_board_battle"]
            self.assertEqual(eb3["0,2"]["troop_id"], "mega_knight")
            self.assertEqual(eb3["0,2"]["id_source"], "scout_fused")
            self.assertEqual(eb3["0,3"]["troop_id"], "dark_prince")
            self.assertEqual(eb3["0,3"]["id_source"], "scout_recovered")
            self.assertEqual(eb3["3,1"]["troop_id"], "musketeer")  # confident battle ID preserved
            self.assertEqual(eb3["3,1"]["id_source"], "battle")
            self.assertIn("enemy_board_battle_raw", r3)
            self.assertIsNone(r3["enemy_board_battle_raw"]["0,2"]["troop_id"])

            # Round 4 checks (empty battle board recovered from scout)
            r4 = bs_recs[1]
            eb4 = r4["enemy_board_battle"]
            self.assertEqual(set(eb4.keys()), {"0,2", "0,4"})
            self.assertEqual(eb4["0,4"]["troop_id"], "bandit")
            self.assertTrue(eb4["0,4"]["has_item"])
            self.assertEqual(eb4["0,4"]["id_source"], "scout_recovered")
            self.assertEqual(r4["enemy_board_battle_raw"], {})

    def test_flight_recorder_does_not_fuse_mismatched_slot_or_stale_round_or_reader_error(self) -> None:
        mode = {"boom": False}

        def fake_reader(_frame: np.ndarray) -> dict[str, dict[str, object]]:
            if mode["boom"]:
                raise RuntimeError("boom")
            return {
                "0,2": {
                    "row": 0,
                    "col": 2,
                    "troop_id": None,
                    "stars": 1,
                    "has_item": False,
                    "confidence": 0.25,
                }
            }

        dummy = np.zeros((100, 100, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            with FlightRecorder(tmp, battle_board_reader=fake_reader) as fr:
                # Scout slot 1 in round 2
                fr.record_keyframe(
                    "scout_enemy_item",
                    dummy,
                    now_ts=10.0,
                    match_generation=0,
                    round_number=2,
                    extra={
                        "opponent_slot": 1,
                        "scouted_board": {
                            "0,2": {"troop_id": "pekka", "stars": 1, "has_item": False},
                        },
                    },
                    bypass_interval=True,
                )
                # Battle in round 2 against DIFFERENT slot (slot 3) -> must NOT fuse
                fr.record_keyframe(
                    "battle_start",
                    dummy,
                    now_ts=15.0,
                    match_generation=0,
                    round_number=2,
                    extra={"next_opponent_slot": 3, "time_left": 30},
                    bypass_interval=True,
                )
                # Battle in round 3 against slot 1 (stale round-2 scout) -> must NOT fuse
                fr.record_keyframe(
                    "battle_start",
                    dummy,
                    now_ts=35.0,
                    match_generation=0,
                    round_number=3,
                    extra={"next_opponent_slot": 1, "time_left": 30},
                    bypass_interval=True,
                )
                # Flush first two battles before switching reader into failure mode.
                self.assertTrue(fr.flush(timeout=2.0))
                # Reader exception even with matching scout -> must stay {}
                mode["boom"] = True
                fr.record_keyframe(
                    "battle_start",
                    dummy,
                    now_ts=40.0,
                    match_generation=0,
                    round_number=2,
                    extra={"next_opponent_slot": 1, "time_left": 30},
                    bypass_interval=True,
                )
                self.assertTrue(fr.flush(timeout=2.0))

            recs = [
                json.loads(line)
                for line in (Path(tmp) / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            bs_recs = [r for r in recs if r.get("category") == "battle_start"]
            self.assertEqual(len(bs_recs), 3)

            self.assertIsNone(bs_recs[0]["enemy_board_battle"]["0,2"]["troop_id"])
            self.assertNotIn("enemy_board_battle_raw", bs_recs[0])

            self.assertIsNone(bs_recs[1]["enemy_board_battle"]["0,2"]["troop_id"])
            self.assertNotIn("enemy_board_battle_raw", bs_recs[1])

            self.assertEqual(bs_recs[2]["enemy_board_battle"], {})


if __name__ == "__main__":
    unittest.main()
