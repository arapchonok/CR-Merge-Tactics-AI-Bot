"""Unit, real-frame, fallback, CLI, and performance tests for M2 (mt_layout, mt_vision, calibrate_video)."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, replace
import gc
import io
import json
import shutil
import statistics
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from contracts import BENCH_SIZE, GRID_COLS, GRID_ROWS, SHOP_SIZE, HexCoord, ScreenMode
from mt_data import QUEST_REWARDS
from mt_layout import CLIENT_HEIGHT, CLIENT_WIDTH, DEFAULT_LAYOUT, VIDEO_CLIENT_CROP, UILayout, crop_video_to_client
from mt_vision import (
    DEFAULT_BANK_PATH,
    ScreenReader,
    _classify_stars,
    _extract_glyph_features_batch,
    extract_glyph_feature,
)
from tools.calibrate_video import CANONICAL_QUEST_IDS, main as calibrate_main

ROOT = Path(__file__).resolve().parent.parent
VIDEO_PATH = ROOT / "video01.mp4"
VIDEO2_PATH = ROOT / "video02.mp4"
VIDEO3_PATH = ROOT / "video03.mp4"
VIDEO4_PATH = ROOT / "video04.mp4"


def _read_client_rgb(frame_idx: int, video_path: Path = VIDEO_PATH) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            raise RuntimeError(f"Failed to read frame {frame_idx} from {video_path}")
        return cv2.cvtColor(crop_video_to_client(bgr), cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


class TestLayout(unittest.TestCase):
    def test_video_client_crop_constant_and_cropping(self) -> None:
        self.assertEqual(CLIENT_WIDTH, 608)
        self.assertEqual(CLIENT_HEIGHT, 1094)
        self.assertEqual(VIDEO_CLIENT_CROP, (0, 36, 608, 1094))

        raw = np.zeros((1130, 616, 3), dtype=np.uint8)
        raw[36:1130, 0:608] = 77
        cropped = crop_video_to_client(raw)
        self.assertEqual(cropped.shape, (1094, 608, 3))
        self.assertTrue(np.all(cropped == 77))

        already = np.full((1094, 608, 3), 12, dtype=np.uint8)
        self.assertIs(crop_video_to_client(already), already)

        # Legacy 608x1080 must edge-pad 14 px at bottom (never vertically stretch)
        legacy = np.arange(1080, dtype=np.uint8)[:, None, None] * np.ones((1, 608, 3), dtype=np.uint8)
        padded = crop_video_to_client(legacy)
        self.assertEqual(padded.shape, (1094, 608, 3))
        self.assertTrue(np.array_equal(padded[:1080], legacy))
        self.assertTrue(np.all(padded[1080:] == legacy[1079:1080]))

        # Side-by-side v2 synthetic layout (1636x1116) with 1px window border at x=1026
        v2_syn = np.full((1116, 1636, 3), 20, dtype=np.uint8)
        v2_syn[:, 1026] = 90
        v2_syn[:28, 1027:1635] = 240  # white titlebar
        v2_syn[28:1116, 1027:1635] = 99
        v2_crop = crop_video_to_client(v2_syn)
        self.assertEqual(v2_crop.shape, (1094, 608, 3))
        self.assertTrue(np.all(v2_crop == 99))

        # Side-by-side v3 synthetic layout (1720x1108) with Google Play Games sidebar at x=1075..1105
        # and Clash Royale pane at x=1113..1720, y=15..1108 (both bright body and dark transition body)
        for body_val in (88, 16):
            v3_syn = np.full((1108, 1720, 3), 22, dtype=np.uint8)
            v3_syn[180:620, 1078:1104] = 175  # sidebar icon strip that must NOT be captured
            v3_syn[:15, 1113:1720] = 242  # white titlebar
            v3_syn[15:1108, 1113:1720] = body_val
            v3_crop = crop_video_to_client(v3_syn)
            self.assertEqual(v3_crop.shape, (1094, 608, 3))
            self.assertTrue(np.all(v3_crop[:, :607] == body_val))

        # Side-by-side v4 synthetic layout (1626x1066, no white titlebar, OBS top/bottom cropped,
        # sidebar icons on left, ~613px game pane at x=1010..1623 and 3px right border)
        for body_val in (96, 32):
            v4_syn = np.full((1066, 1626, 3), 18, dtype=np.uint8)
            v4_syn[260:680, 955:988] = 170  # emulator sidebar icons outside scan_x0
            v4_syn[:, 1010:1623] = body_val
            v4_syn[:, 1623] = 10
            v4_syn[:, 1624] = 64
            v4_crop = crop_video_to_client(v4_syn)
            self.assertEqual(v4_crop.shape, (1094, 608, 3))
            self.assertTrue(np.all(v4_crop == body_val))

        v4_1ch = np.full((1066, 1626, 1), 18, dtype=np.uint8)
        v4_1ch[:, 1010:1623, 0] = 90
        v4_1ch[:, 1623, 0] = 8
        self.assertEqual(crop_video_to_client(v4_1ch).shape, (1094, 608, 1))

        scaled_9_16 = np.full((1600, 900, 3), 55, dtype=np.uint8)
        resized = crop_video_to_client(scaled_9_16)
        self.assertEqual(resized.shape, (1094, 608, 3))

        for bad in (None, np.zeros((10,), dtype=np.uint8), np.zeros((0, 0, 3), dtype=np.uint8)):
            with self.assertRaises(ValueError):
                crop_video_to_client(bad)

    def test_default_layout_fields_and_hex_grid(self) -> None:
        layout = DEFAULT_LAYOUT
        self.assertIsInstance(layout, UILayout)
        self.assertEqual(len(layout.top_player_slot_points), 4)
        self.assertEqual(len(layout.quest_option_points), 2)
        self.assertEqual(len(layout.quest_title_rects), 2)
        self.assertEqual(len(layout.quest_desc_rects), 2)
        self.assertEqual(len(layout.quest_recruit_portrait_rects), 2)
        self.assertEqual(len(layout.shop_slot_centers), SHOP_SIZE)
        self.assertEqual(len(layout.bench_slot_centers), BENCH_SIZE)
        self.assertEqual(len(layout.bench_sprite_rects), BENCH_SIZE)
        self.assertGreaterEqual(len(layout.scouting_trait_icon_rects), 4)
        self.assertEqual(len(layout.scouting_trait_icon_rects), len(layout.scouting_trait_badge_rects))

        top_xs = [pt[0] for pt in layout.top_player_slot_points]
        self.assertEqual(top_xs, sorted(top_xs))
        for pt in layout.top_player_slot_points:
            self.assertTrue(0.0 < pt[0] < 1.0)
            self.assertTrue(0.0 < pt[1] < 0.15)

        for rect_group in (
            layout.quest_title_rects,
            layout.quest_desc_rects,
            layout.quest_recruit_portrait_rects,
            layout.bench_sprite_rects,
            layout.scouting_trait_icon_rects,
            layout.scouting_trait_badge_rects,
        ):
            for r in rect_group:
                self.assertEqual(len(r), 4)
                self.assertTrue(0.0 <= r[0] < 1.0 and 0.0 <= r[1] < 1.0)
                self.assertTrue(r[2] > 0.0 and r[3] > 0.0)
        self.assertEqual(len(layout.unit_popup_panel_rect), 4)
        self.assertEqual(len(layout.team_cap_pawn_rect), 4)
        self.assertEqual(len(layout.scouting_board_rect), 4)
        self.assertEqual(len(layout.scouting_trait_column_rect), 4)
        self.assertEqual(len(layout.quest_claim_ring_rect), 4)
        self.assertTrue(0.0 <= layout.quest_claim_ring_rect[0] < 1.0 and 0.0 <= layout.quest_claim_ring_rect[1] < 1.0)
        self.assertTrue(layout.quest_claim_ring_rect[2] > 0.0 and layout.quest_claim_ring_rect[3] > 0.0)

        for field_name in (
            "damage_close_button",
            "scouting_back_button",
            "unit_sell_button",
            "unit_sell_button_equipped",
            "unit_unequip_button",
            "unit_popup_dismiss_point",
            "quest_claim_button",
            "inventory_item_slot",
        ):
            pt = getattr(layout, field_name)
            self.assertEqual(len(pt), 2)
            self.assertTrue(0.0 < pt[0] < 1.0)
            self.assertTrue(0.0 < pt[1] < 1.0)

        # Verify 4x5 hex grid ordering & pointy-top stagger
        row_ys: list[float] = []
        scout_row_ys: list[float] = []
        for r in range(GRID_ROWS):
            col_xs = []
            scout_col_xs = []
            for c in range(GRID_COLS):
                pt = layout.hex_center(HexCoord(r, c))
                spt = layout.scouted_hex_center(HexCoord(r, c))
                self.assertTrue(0.0 < pt[0] < 1.0)
                self.assertTrue(0.0 < pt[1] < 1.0)
                self.assertTrue(0.0 < spt[0] < 1.0)
                self.assertTrue(0.0 < spt[1] < 1.0)
                col_xs.append(pt[0])
                scout_col_xs.append(spt[0])
            self.assertEqual(col_xs, sorted(col_xs))
            self.assertEqual(scout_col_xs, sorted(scout_col_xs))
            row_ys.append(layout.hex_center(HexCoord(r, 0))[1])
            scout_row_ys.append(layout.scouted_hex_center(HexCoord(r, 0))[1])
        self.assertEqual(row_ys, sorted(row_ys))
        self.assertEqual(scout_row_ys, sorted(scout_row_ys, reverse=True))
        with self.assertRaises(ValueError):
            layout.scouted_hex_center(HexCoord(GRID_ROWS, 0))

        # Even rows (0, 2) are shifted right of odd rows (1, 3)
        self.assertGreater(layout.hex_center(HexCoord(0, 0))[0], layout.hex_center(HexCoord(1, 0))[0])
        self.assertGreater(layout.hex_center(HexCoord(2, 0))[0], layout.hex_center(HexCoord(3, 0))[0])


@unittest.skipUnless(VIDEO_PATH.exists(), "Reference video not found")
class TestVisionRealVideo(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = ScreenReader()
        cls.frames = {
            idx: _read_client_rgb(idx)
            for idx in (
                0, 45, 120, 144, 240, 480, 495, 540, 735, 786, 900, 1040, 1230, 2400,
                3990, 4200, 5460, 5520, 5550, 5680, 5760, 5796, 6075, 6195, 6240,
            )
        }

    def test_r1_battle_initial_and_minimized_shop(self) -> None:
        obs0 = self.reader.read(self.frames[0])
        self.assertEqual(obs0.mode, ScreenMode.BATTLE)
        self.assertEqual(obs0.round_number, 1)
        self.assertEqual(obs0.elixir, 5)
        self.assertEqual(obs0.player_hp, 10)
        self.assertFalse(obs0.damage_panel_open)
        self.assertTrue(obs0.has_inventory_item)
        self.assertEqual(obs0.inventory_item_id, "lumberjacks_jar")
        self.assertEqual([o.troop_id for o in obs0.shop], ["royal_ghost", "mega_knight", "goblin_machine"])
        self.assertEqual([o.cost for o in obs0.shop], [3, 4, 4])
        self.assertEqual([o.affordable for o in obs0.shop], [True, True, True])

        # Battle-minimized 0.60x shop at f=120
        obs120 = self.reader.read(self.frames[120])
        self.assertEqual(obs120.mode, ScreenMode.BATTLE)
        self.assertEqual(obs120.elixir, 1)
        self.assertEqual(obs120.player_hp, 10)
        self.assertEqual([o.troop_id for o in obs120.shop], ["royal_ghost", "mega_knight", "goblin_machine"])
        self.assertEqual([o.cost for o in obs120.shop], [3, 4, 4])
        self.assertEqual([o.affordable for o in obs120.shop], [False, False, False])

        # 1.0x dimmed battle shop at f=144
        obs144 = self.reader.read(self.frames[144])
        self.assertEqual(obs144.mode, ScreenMode.BATTLE)
        self.assertEqual(obs144.elixir, 1)
        self.assertEqual([o.troop_id for o in obs144.shop], ["goblin_machine", "pekka", "royal_ghost"])
        self.assertEqual([o.affordable for o in obs144.shop], [False, False, False])

    def test_quests_r1_and_r5(self) -> None:
        obs240 = self.reader.read(self.frames[240])
        self.assertEqual(obs240.mode, ScreenMode.QUEST_CHOICE)
        self.assertIsNotNone(obs240.quest_options)
        self.assertEqual([q.reward_id for q in obs240.quest_options], ["steady_income", "extra_elixir"])

        obs5460 = self.reader.read(self.frames[5460])
        self.assertEqual(obs5460.mode, ScreenMode.QUEST_CHOICE)
        self.assertIsNotNone(obs5460.quest_options)
        self.assertEqual([q.reward_id for q in obs5460.quest_options], ["random_recruit", "ace_emblem"])

        obs5520 = self.reader.read(self.frames[5520])
        self.assertEqual(obs5520.mode, ScreenMode.QUEST_CHOICE)
        self.assertIsNotNone(obs5520.quest_options)
        self.assertEqual(obs5520.quest_options[0].reward_id, "team_size")
        self.assertIn(obs5520.quest_options[1].reward_id, {"pekka", "pekka_3star"})
        self.assertTrue(obs5520.has_inventory_item)
        self.assertEqual(obs5520.inventory_item_id, "ace_emblem")

        # Visually verified 3-Star P.E.K.K.A quest at f=5550
        obs5550 = self.reader.read(self.frames[5550])
        self.assertEqual(obs5550.mode, ScreenMode.QUEST_CHOICE)
        self.assertEqual([q.reward_id for q in obs5550.quest_options], ["team_size", "pekka_3star"])

    def test_deploy_damage_panel_archer_id_and_scouting(self) -> None:
        obs540 = self.reader.read(self.frames[540])
        self.assertEqual(obs540.mode, ScreenMode.DEPLOY)
        self.assertTrue(obs540.damage_panel_open)
        self.assertIsNone(obs540.round_number)
        self.assertEqual(obs540.team_deployed, 1)
        self.assertEqual(obs540.team_cap, 3)
        self.assertEqual(obs540.elixir, 7)
        self.assertEqual(obs540.player_hp, 7)
        self.assertEqual(obs540.inventory_item_id, "lumberjacks_jar")
        self.assertTrue(obs540.bench_slots[0].occupied)
        self.assertFalse(obs540.bench_slots[1].occupied)
        self.assertIn(HexCoord(0, 2), obs540.board_slots)
        self.assertTrue(obs540.board_slots[HexCoord(0, 2)].occupied)

        obs786 = self.reader.read(self.frames[786])
        self.assertEqual(obs786.mode, ScreenMode.DEPLOY)
        self.assertEqual(obs786.elixir, 11)
        self.assertEqual(obs786.team_deployed, 3)
        self.assertEqual(obs786.team_cap, 3)
        self.assertEqual(obs786.shop[0].troop_id, "archer")
        self.assertNotEqual(obs786.shop[0].troop_id, "archers")
        self.assertEqual(obs786.shop[1].troop_id, "bomber")
        self.assertEqual(obs786.shop[2].troop_id, "skeleton_king")

        obs4200 = self.reader.read(self.frames[4200])
        self.assertEqual(obs4200.mode, ScreenMode.SCOUTING)
        self.assertTrue(obs4200.scouting_back_visible)
        self.assertEqual(obs4200.scouted_active_traits, ("ace", "tank", "noble", "ranger"))
        self.assertEqual(len(obs4200.scouted_board_slots), 5)
        self.assertIn(HexCoord(0, 2), obs4200.scouted_board_slots)
        self.assertEqual(obs4200.scouted_board_slots[HexCoord(0, 2)].stars, 3)
        self.assertTrue(obs4200.scouted_board_slots[HexCoord(0, 2)].has_item)
        self.assertEqual(obs540.scouted_board_slots, {})
        self.assertEqual(obs540.scouted_active_traits, ())

        # VS transition screen must not false-trigger scouting or quest
        obs480 = self.reader.read(self.frames[480])
        self.assertEqual(obs480.mode, ScreenMode.UNKNOWN)
        self.assertFalse(obs480.scouting_back_visible)
        self.assertIsNone(obs480.quest_options)

    def test_unit_popups_1btn_and_2btn(self) -> None:
        obs900 = self.reader.read(self.frames[900])
        self.assertEqual(obs900.mode, ScreenMode.UNIT_POPUP)
        self.assertTrue(obs900.unit_popup_open)
        self.assertEqual(obs900.elixir, 11)

        obs2400 = self.reader.read(self.frames[2400])
        self.assertEqual(obs2400.mode, ScreenMode.UNIT_POPUP)
        self.assertTrue(obs2400.unit_popup_open)
        self.assertEqual(obs2400.elixir, 0)

    def test_upgrade_arrows_dimmed_queen_stars_and_equipped_items(self) -> None:
        obs5760 = self.reader.read(self.frames[5760])
        self.assertEqual(obs5760.mode, ScreenMode.DEPLOY)
        self.assertEqual(obs5760.player_hp, 1)
        self.assertEqual(obs5760.elixir, 4)
        self.assertEqual(obs5760.team_deployed, 6)
        self.assertEqual(obs5760.team_cap, 6)
        self.assertEqual([o.troop_id for o in obs5760.shop], ["bandit", "pekka", "archer_queen"])
        self.assertEqual([o.has_upgrade_arrow for o in obs5760.shop], [True, True, True])
        self.assertEqual([o.affordable for o in obs5760.shop], [True, True, False])
        self.assertEqual(obs5760.shop[2].cost, 5)

        # Board stars, items & 3D bench troop_id recognition on f=5796
        obs5796 = self.reader.read(self.frames[5796])
        self.assertEqual(obs5796.board_slots[HexCoord(0, 0)].stars, 3)
        self.assertEqual(obs5796.board_slots[HexCoord(0, 1)].stars, 2)
        self.assertTrue(obs5796.board_slots[HexCoord(0, 1)].has_item)
        self.assertEqual(obs5796.board_slots[HexCoord(0, 2)].stars, 1)
        self.assertEqual(obs5796.board_slots[HexCoord(0, 3)].stars, 2)
        self.assertEqual(obs5796.board_slots[HexCoord(1, 0)].stars, 1)
        self.assertEqual(obs5796.board_slots[HexCoord(3, 2)].stars, 1)
        self.assertFalse(obs5796.board_slots[HexCoord(3, 2)].has_item)
        for i in range(4):
            self.assertTrue(obs5796.bench_slots[i].occupied)
            self.assertEqual(obs5796.bench_slots[i].stars, 1)
        self.assertFalse(obs5796.bench_slots[4].occupied)
        self.assertEqual(
            [b.troop_id for b in obs5796.bench_slots],
            ["giant", "knight", "bandit", "valkyrie", None],
        )

        # After equipping Ace Emblem and merging Archer Queen -> 2★ with item
        obs6240 = self.reader.read(self.frames[6240])
        self.assertEqual(obs6240.board_slots[HexCoord(3, 2)].stars, 2)
        self.assertTrue(obs6240.board_slots[HexCoord(3, 2)].has_item)
        self.assertFalse(obs6240.has_inventory_item)

    def test_scaled_9_16_input(self) -> None:
        scaled = cv2.resize(self.frames[0], (900, 1600), interpolation=cv2.INTER_LINEAR)
        obs = self.reader.read(scaled)
        self.assertEqual(obs.mode, ScreenMode.BATTLE)
        self.assertEqual([o.troop_id for o in obs.shop], ["royal_ghost", "mega_knight", "goblin_machine"])

    def test_read_latency_under_15ms(self) -> None:
        sample_frames = [self.frames[idx] for idx in (0, 120, 240, 540, 900, 4200, 5460, 5760, 5796)]
        # Warmup
        for fr in sample_frames[:3]:
            self.reader.read(fr)
        gc.collect()
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            timings_ms: list[float] = []
            for i in range(60):
                fr = sample_frames[i % len(sample_frames)]
                t0 = time.perf_counter()
                self.reader.read(fr)
                timings_ms.append((time.perf_counter() - t0) * 1000.0)
        finally:
            if gc_was_enabled:
                gc.enable()

        mean_ms = statistics.mean(timings_ms)
        median_ms = statistics.median(timings_ms)
        self.assertLess(mean_ms, 12.0, f"Mean latency {mean_ms:.2f}ms >= 12ms")
        self.assertLess(median_ms, 12.0, f"Median latency {median_ms:.2f}ms >= 12ms")

    def test_native_python_bool_and_json_serializable(self) -> None:
        for idx, frame in self.frames.items():
            obs = self.reader.read(frame)
            for fname in (
                "damage_panel_open",
                "scouting_back_visible",
                "unit_popup_open",
                "has_inventory_item",
                "quest_fading_in",
                "quest_claim_ready",
            ):
                val = getattr(obs, fname)
                self.assertIs(type(val), bool, f"f={idx} {fname} type={type(val)}")
            if idx == 144:
                self.assertTrue(obs.quest_claim_ready, "v1 f=144 active 3/6 gold quest ring must be True")
            else:
                self.assertFalse(obs.quest_claim_ready, f"v1 non-ready/modal f={idx} leaked quest_claim_ready=True")
            if obs.mode == ScreenMode.UNKNOWN:
                self.assertIn(len(obs.opponents), (0, 4))
            else:
                self.assertEqual(len(obs.opponents), 4, f"f={idx} mode={obs.mode} missing opponents")
            for oi, opp in enumerate(obs.opponents):
                for fname in ("is_self", "is_next_opponent", "alive"):
                    val = getattr(opp, fname)
                    self.assertIs(type(val), bool, f"f={idx} opponents[{oi}].{fname} type={type(val)}")
            for s, offer in enumerate(obs.shop):
                for fname in ("affordable", "has_upgrade_arrow"):
                    val = getattr(offer, fname)
                    self.assertIs(type(val), bool, f"f={idx} shop[{s}].{fname} type={type(val)}")
            for i, slot in enumerate(obs.bench_slots):
                self.assertIs(type(slot.occupied), bool, f"f={idx} bench[{i}].occupied type={type(slot.occupied)}")
                self.assertIs(type(slot.has_item), bool, f"f={idx} bench[{i}].has_item type={type(slot.has_item)}")
            for hx, slot in obs.board_slots.items():
                self.assertIs(type(slot.occupied), bool, f"f={idx} board[{hx}].occupied type={type(slot.occupied)}")
                self.assertIs(type(slot.has_item), bool, f"f={idx} board[{hx}].has_item type={type(slot.has_item)}")
            for hx, slot in obs.scouted_board_slots.items():
                self.assertIs(type(slot.occupied), bool, f"f={idx} scout[{hx}].occupied type={type(slot.occupied)}")
                self.assertIs(type(slot.has_item), bool, f"f={idx} scout[{hx}].has_item type={type(slot.has_item)}")

            payload = asdict(replace(obs, board_slots={}, scouted_board_slots={}))
            payload["board_slots"] = {f"{k.row},{k.col}": asdict(v) for k, v in obs.board_slots.items()}
            payload["scouted_board_slots"] = {f"{k.row},{k.col}": asdict(v) for k, v in obs.scouted_board_slots.items()}
            encoded = json.dumps(payload)
            self.assertIsInstance(encoded, str)

    def test_dimmed_popped_6195_elixir_1230_and_mini_affordable_1040(self) -> None:
        # f=6195: dimmed & bounced shop cards (elixir=2)
        obs6195 = self.reader.read(self.frames[6195])
        self.assertEqual(obs6195.mode, ScreenMode.DEPLOY)
        self.assertEqual(obs6195.elixir, 2)
        self.assertEqual([o.troop_id for o in obs6195.shop], ["dart_goblin", "boss_bandit", "golden_knight"])
        self.assertEqual([o.cost for o in obs6195.shop], [3, 5, 5])
        for o in obs6195.shop:
            if o.cost is not None:
                self.assertIn(o.cost, (2, 3, 4, 5))
        self.assertEqual([o.affordable for o in obs6195.shop], [False, False, False])

        # f=1230: bouncing elixir digit '2' during battle start
        obs1230 = self.reader.read(self.frames[1230])
        self.assertEqual(obs1230.mode, ScreenMode.BATTLE)
        self.assertEqual(obs1230.elixir, 2)

        # f=1040: 0.60x minimized battle shop with elixir=9 -> affordable=True
        obs1040 = self.reader.read(self.frames[1040])
        self.assertEqual(obs1040.mode, ScreenMode.BATTLE)
        self.assertEqual(obs1040.elixir, 9)
        self.assertEqual([o.troop_id for o in obs1040.shop], ["mini_pekka", "magic_archer", "skeleton_king"])
        self.assertEqual([o.cost for o in obs1040.shop], [4, 3, 5])
        self.assertEqual([o.affordable for o in obs1040.shop], [True, True, True])

    def test_regression_cap_2_3_dimmed_inv_transition_hp_and_shop_slide(self) -> None:
        # f=45: battle-dimmed inventory item still reads lumberjacks_jar
        obs45 = self.reader.read(self.frames[45])
        self.assertTrue(obs45.has_inventory_item)
        self.assertEqual(obs45.inventory_item_id, "lumberjacks_jar")

        # f=495: transition screen must not false-trigger King HP=1
        obs495 = self.reader.read(self.frames[495])
        self.assertIsNone(obs495.player_hp)

        # f=735: 2/3 team cap must read 2/3 (not 7/3)
        obs735 = self.reader.read(self.frames[735])
        self.assertEqual(obs735.team_deployed, 2)
        self.assertEqual(obs735.team_cap, 3)

        # f=6075: downward-slide shop card recovers firecracker
        obs6075 = self.reader.read(self.frames[6075])
        self.assertEqual(obs6075.shop[0].troop_id, "firecracker")

    def test_v1_deploy_dimmed_or_mini_cards_darkened_shop_and_batch_glyph_parity(self) -> None:
        # Dimmed full-size (f=3990) and mid-drag shrunk (f=5680) Deploy frames stay ScreenMode.DEPLOY
        for fidx, exp_d, exp_c in ((3990, 5, 5), (5680, 6, 6)):
            obs = self.reader.read(self.frames[fidx])
            self.assertEqual(obs.mode, ScreenMode.DEPLOY, f"v1 f={fidx} expected DEPLOY, got {obs.mode}")
            self.assertEqual((obs.team_deployed, obs.team_cap), (exp_d, exp_c))

        # 0.38x and 0.55x darkened bottom HUD still recognizes shop troops cleanly
        base = self.frames[0]
        y0 = int(0.84 * base.shape[0])
        for scale in (0.38, 0.55):
            dark = base.copy()
            dark[y0:, :, :] = np.clip(dark[y0:, :, :].astype(np.float32) * scale, 0, 255).astype(np.uint8)
            obs_d = self.reader.read(dark)
            self.assertEqual([o.troop_id for o in obs_d.shop], ["royal_ghost", "mega_knight", "goblin_machine"])

        # Batched glyph feature extractor matches single extract_glyph_feature within float32 tolerance
        rng = np.random.default_rng(42)
        masks = [(rng.random((12 + i, 8 + i)) > 0.45).astype(np.float32) for i in range(5)]
        batch = _extract_glyph_features_batch(masks)
        single = np.stack([extract_glyph_feature(m) for m in masks], axis=0)
        self.assertLess(float(np.max(np.abs(batch - single))), 1e-6)


class TestUnknownFallbackAndCLI(unittest.TestCase):
    def test_invalid_input_shapes_raise_value_error(self) -> None:
        reader = ScreenReader()
        for bad in (
            np.zeros((0, 0, 3), dtype=np.uint8),
            np.zeros((CLIENT_HEIGHT, 0, 3), dtype=np.uint8),
            np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 4), dtype=np.uint8),
            np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH), dtype=np.uint8),
        ):
            with self.assertRaises(ValueError):
                reader.read(bad)

    def test_custom_shifted_layout_bottom_hsv_bounds(self) -> None:
        def _shift_rect(rect: tuple[float, float, float, float], dx: float, dy: float) -> tuple[float, float, float, float]:
            return (max(0.0, min(0.95, rect[0] + dx)), max(0.0, min(0.95, rect[1] + dy)), rect[2], rect[3])

        custom = UILayout(
            elixir_drop_rect=_shift_rect(DEFAULT_LAYOUT.elixir_drop_rect, 0.08, -0.05),
            elixir_digit_rect=_shift_rect(DEFAULT_LAYOUT.elixir_digit_rect, 0.08, -0.05),
            inventory_slot_rect=_shift_rect(DEFAULT_LAYOUT.inventory_slot_rect, -0.10, -0.04),
            shop_card_rects=tuple(_shift_rect(r, -0.08, -0.02) for r in DEFAULT_LAYOUT.shop_card_rects),
            shop_cost_badge_rects=tuple(_shift_rect(r, -0.08, -0.02) for r in DEFAULT_LAYOUT.shop_cost_badge_rects),
            shop_cost_digit_rects=tuple(_shift_rect(r, -0.08, -0.02) for r in DEFAULT_LAYOUT.shop_cost_digit_rects),
            shop_arrow_rects=tuple(_shift_rect(r, -0.08, -0.02) for r in DEFAULT_LAYOUT.shop_arrow_rects),
        )
        reader = ScreenReader(layout=custom)
        bx0, by0, bx1, by1 = reader._bottom_bbox
        self.assertLess(bx0, 128)
        self.assertLess(by0, 898)
        self.assertGreater(bx1, 526)
        for rect in (
            reader._r_elixir_drop,
            reader._r_elixir_digit,
            reader._r_inv,
            *reader._r_shop_cards,
            *reader._r_shop_cost_badges,
            *reader._r_shop_cost_digits,
            *reader._r_shop_arrows,
        ):
            self.assertGreaterEqual(rect[0], bx0)
            self.assertGreaterEqual(rect[1], by0)
            self.assertLessEqual(rect[2], bx1)
            self.assertLessEqual(rect[3], by1)

        obs = reader.read(np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8))
        self.assertEqual(obs.mode, ScreenMode.UNKNOWN)

    def test_missing_bank_graceful_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reader = ScreenReader(template_path=Path(tmp) / "nonexistent_bank.npz")
            if VIDEO_PATH.exists():
                rgb = _read_client_rgb(5760)
            else:
                rgb = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
            obs = reader.read(rgb)
            self.assertIsNotNone(obs)
            if VIDEO_PATH.exists():
                self.assertEqual(obs.shop[2].troop_id, "unknown")
                self.assertTrue(obs.shop[2].has_upgrade_arrow)
                self.assertFalse(obs.shop[2].affordable)
                self.assertEqual(obs.inventory_item_id, "unknown_item")

    @unittest.skipUnless(VIDEO_PATH.exists(), "Reference video not found")
    def test_unseen_patched_portrait_and_item_return_unknown(self) -> None:
        reader = ScreenReader()
        rgb = _read_client_rgb(5760).copy()

        # Patch unseen synthetic striped icon over slot 2 portrait (keep cost=5, dimmed border, and ⬆ arrow intact)
        x0, y0, x1, y1 = DEFAULT_LAYOUT.to_pixel_rect(DEFAULT_LAYOUT.shop_portrait_rects[2], CLIENT_WIDTH, CLIENT_HEIGHT)
        rng = np.random.default_rng(12345)
        rgb[y0:y1, x0:x1] = rng.integers(0, 255, size=(y1 - y0, x1 - x0, 3), dtype=np.uint8)

        # Patch unseen striped icon into inventory slot
        ix0, iy0, ix1, iy1 = DEFAULT_LAYOUT.to_pixel_rect(DEFAULT_LAYOUT.inventory_slot_rect, CLIENT_WIDTH, CLIENT_HEIGHT)
        rgb[iy0:iy1, ix0:ix1] = rng.integers(0, 255, size=(iy1 - iy0, ix1 - ix0, 3), dtype=np.uint8)

        obs = reader.read(rgb)
        self.assertEqual(obs.shop[2].troop_id, "unknown")
        self.assertLess(obs.shop[2].confidence, 0.60)
        self.assertEqual(obs.shop[2].cost, 5)
        self.assertFalse(obs.shop[2].affordable)
        self.assertTrue(obs.shop[2].has_upgrade_arrow)
        self.assertTrue(obs.has_inventory_item)
        self.assertEqual(obs.inventory_item_id, "unknown_item")

    def test_4_star_purple_classification(self) -> None:
        # Synthetic 4-star purple/prismatic star badge in HSV
        sr_hsv = np.zeros((15, 24, 3), dtype=np.uint8)
        sr_hsv[3:12, 2:20, 0] = 142  # purple hue
        sr_hsv[3:12, 2:20, 1] = 180
        sr_hsv[3:12, 2:20, 2] = 210
        self.assertEqual(_classify_stars(sr_hsv), 4)

    @unittest.skipUnless(VIDEO_PATH.exists() and DEFAULT_BANK_PATH.exists(), "Bank or video missing")
    def test_id_parity_and_non_destructive_cli(self) -> None:
        from mt_data import ITEMS, TRAITS, TROOPS

        self.assertEqual(set(CANONICAL_QUEST_IDS), set(QUEST_REWARDS))

        with np.load(DEFAULT_BANK_PATH, allow_pickle=False) as bank:
            troop_ids = {str(x) for x in bank["troop_ids"].tolist()}
            bench_troop_ids = {str(x) for x in bank["bench_troop_ids"].tolist()}
            popup_troop_ids = {str(x) for x in bank["popup_troop_ids"].tolist()}
            trait_ids = {str(x) for x in bank["trait_ids"].tolist()}
            item_ids = {str(x) for x in bank["item_ids"].tolist()}
            quest_ids = {str(x) for x in bank["quest_ids"].tolist()}

        self.assertIn("archer", troop_ids)
        self.assertNotIn("archers", troop_ids)
        self.assertTrue(troop_ids <= set(TROOPS))
        self.assertTrue(bench_troop_ids <= set(TROOPS))
        self.assertTrue(popup_troop_ids <= set(TROOPS))
        self.assertEqual(trait_ids, set(TRAITS))
        self.assertTrue(item_ids <= set(ITEMS))
        self.assertTrue({"lumberjacks_jar", "ace_emblem", "princes_lance", "pekkas_sword"} <= item_ids)
        self.assertTrue(quest_ids <= set(QUEST_REWARDS))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_bank = Path(tmp) / "bank.npz"
            shutil.copy2(DEFAULT_BANK_PATH, tmp_bank)
            sink = io.StringIO()

            # Reject forbidden alias "archers"
            with redirect_stderr(sink), redirect_stdout(sink):
                rc_alias = calibrate_main(
                    ["add-troop", "--id", "archers", "--video", str(VIDEO_PATH), "--frame", "786", "--slot", "0", "--bank", str(tmp_bank)]
                )
            self.assertNotEqual(rc_alias, 0)

            # Refuse overwrite existing "royal_ghost" without --overwrite
            before_bytes = tmp_bank.read_bytes()
            with redirect_stderr(sink), redirect_stdout(sink):
                rc_no_ow = calibrate_main(
                    ["add-troop", "--id", "royal_ghost", "--video", str(VIDEO_PATH), "--frame", "0", "--slot", "0", "--bank", str(tmp_bank)]
                )
            self.assertNotEqual(rc_no_ow, 0)
            self.assertEqual(tmp_bank.read_bytes(), before_bytes)

            # Append brand-new troop ID "barbarian" without altering existing vectors
            with redirect_stderr(sink), redirect_stdout(sink):
                rc_new = calibrate_main(
                    ["add-troop", "--id", "barbarian", "--video", str(VIDEO_PATH), "--frame", "0", "--slot", "0", "--bank", str(tmp_bank)]
                )
            self.assertEqual(rc_new, 0)
            with np.load(tmp_bank, allow_pickle=False) as b2:
                self.assertIn("barbarian", b2["troop_ids"].tolist())
                self.assertIn("royal_ghost", b2["troop_ids"].tolist())

            # Explicit --overwrite on existing ID succeeds
            with redirect_stderr(sink), redirect_stdout(sink):
                rc_ow = calibrate_main(
                    ["add-troop", "--id", "royal_ghost", "--video", str(VIDEO_PATH), "--frame", "0", "--slot", "0", "--bank", str(tmp_bank), "--overwrite"]
                )
            self.assertEqual(rc_ow, 0)

    def test_T5_full_shop_card_unaffordable_when_elixir_lt_2_and_cost_none(self) -> None:
        reader = ScreenReader()
        # Start from real f=2226 (elixir == 0) if available, else build synthetic full-card client frame
        if VIDEO_PATH.exists():
            bright_786 = _read_client_rgb(786)
            base_2226 = _read_client_rgb(2226).copy()
            # Copy bright full-size slot 0 card from f=786 into f=2226 (elixir=0), then occlude cost digit with solid orange
            sx0, sy0, sx1, sy1 = DEFAULT_LAYOUT.to_pixel_rect(DEFAULT_LAYOUT.shop_card_rects[0], CLIENT_WIDTH, CLIENT_HEIGHT)
            base_2226[sy0:sy1, sx0:sx1] = bright_786[sy0:sy1, sx0:sx1]
            cx0, cy0, cx1, cy1 = DEFAULT_LAYOUT.to_pixel_rect(DEFAULT_LAYOUT.shop_cost_badge_rects[0], CLIENT_WIDTH, CLIENT_HEIGHT)
            base_2226[cy0:cy1, cx0:cx1] = (255, 140, 20)
            frame = base_2226
        else:
            frame = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
            ex0, ey0, ex1, ey1 = DEFAULT_LAYOUT.to_pixel_rect(DEFAULT_LAYOUT.elixir_drop_rect, CLIENT_WIDTH, CLIENT_HEIGHT)
            frame[ey0:ey1, ex0:ex1] = (255, 140, 20)
            sx0, sy0, sx1, sy1 = DEFAULT_LAYOUT.to_pixel_rect(DEFAULT_LAYOUT.shop_card_rects[0], CLIENT_WIDTH, CLIENT_HEIGHT)
            frame[sy0:sy1, sx0:sx1] = (230, 230, 230)
            cx0, cy0, cx1, cy1 = DEFAULT_LAYOUT.to_pixel_rect(DEFAULT_LAYOUT.shop_cost_badge_rects[0], CLIENT_WIDTH, CLIENT_HEIGHT)
            frame[cy0:cy1, cx0:cx1] = (255, 140, 20)

        obs = reader.read(frame)
        self.assertIsNone(obs.shop[0].cost)
        if obs.elixir is not None and obs.elixir < 2:
            self.assertFalse(obs.shop[0].affordable)

        # Also directly verify _read_shop with elixir=0 and elixir=1 on bright full card with cost=None
        bright_only = np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.uint8)
        sx0, sy0, sx1, sy1 = DEFAULT_LAYOUT.to_pixel_rect(DEFAULT_LAYOUT.shop_card_rects[0], CLIENT_WIDTH, CLIENT_HEIGHT)
        bright_only[sy0:sy1, sx0:sx1] = (235, 235, 235)
        cx0, cy0, cx1, cy1 = DEFAULT_LAYOUT.to_pixel_rect(DEFAULT_LAYOUT.shop_cost_badge_rects[0], CLIENT_WIDTH, CLIENT_HEIGHT)
        bright_only[cy0:cy1, cx0:cx1] = (255, 140, 20)
        for low_elixir in (0, 1):
            offers = reader._read_shop(bright_only, elixir=low_elixir, elixir_visible=True, scouting=False)
            self.assertIsNone(offers[0].cost)
            self.assertFalse(offers[0].affordable)

    def test_T5_calibrate_cli_errors_have_no_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            missing_vid = tmp_dir / "missing.mp4"
            missing_img = tmp_dir / "missing.png"

            for argv in (
                ["calibrate", "--video", str(missing_vid), "--bank", str(tmp_dir / "b.npz"), "--preview", str(tmp_dir / "p.jpg")],
                ["preview", "--image", str(missing_img), "--out", str(tmp_dir / "p.jpg")],
            ):
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with redirect_stdout(out_buf), redirect_stderr(err_buf):
                    rc = calibrate_main(argv)
                self.assertEqual(rc, 1)
                self.assertNotIn("Traceback", out_buf.getvalue() + err_buf.getvalue())
                self.assertIn("Error:", err_buf.getvalue())

            if VIDEO_PATH.exists() and DEFAULT_BANK_PATH.exists():
                tmp_bank = tmp_dir / "bank.npz"
                shutil.copy2(DEFAULT_BANK_PATH, tmp_bank)
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with redirect_stdout(out_buf), redirect_stderr(err_buf):
                    rc = calibrate_main(
                        ["add-troop", "--id", "barbarian", "--video", str(VIDEO_PATH), "--frame", "999999", "--slot", "0", "--bank", str(tmp_bank)]
                    )
                self.assertEqual(rc, 1)
                self.assertNotIn("Traceback", out_buf.getvalue() + err_buf.getvalue())
                self.assertIn("Error:", err_buf.getvalue())

    def test_T5_corrupted_bank_tiny_frame_and_float32_resilience(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_bank = Path(tmp) / "corrupt.npz"
            bad_bank.write_bytes(b"not a valid npz archive")
            reader = ScreenReader(template_path=bad_bank)
            obs_tiny = reader.read(np.zeros((10, 10, 3), dtype=np.uint8))
            self.assertEqual(obs_tiny.mode, ScreenMode.UNKNOWN)
            obs_f32 = reader.read(np.zeros((CLIENT_HEIGHT, CLIENT_WIDTH, 3), dtype=np.float32))
            self.assertEqual(obs_f32.mode, ScreenMode.UNKNOWN)


@unittest.skipUnless(VIDEO2_PATH.exists(), "Reference Video 2 not found")
class TestVisionRealVideoV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = ScreenReader()
        needed = (
            0, 210, 300, 330, 480, 840, 900, 2100, 2160, 2280, 2290, 2310, 2340, 2460, 2550, 2700,
            3240, 3480, 3600, 3630, 3720, 3810, 3840, 3960, 3990, 4200, 4320, 4330, 5190, 5220,
            5280, 5286, 5310, 5400, 5460, 5850, 5910, 6000, 6810, 6840, 7460,
        )
        cap = cv2.VideoCapture(str(VIDEO2_PATH))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open {VIDEO2_PATH}")
        cls.frames: dict[int, np.ndarray] = {}
        try:
            for idx in needed:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    raise RuntimeError(f"Failed to read v2 frame {idx}")
                cropped = crop_video_to_client(bgr)
                assert cropped.shape == (CLIENT_HEIGHT, CLIENT_WIDTH, 3)
                cls.frames[idx] = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()

    def test_v2_elixir_0_to_16_and_dynamic_dy_shift(self) -> None:
        expected_map = {
            2310: 0,
            2340: 1,
            0: 2,
            900: 3,
            2280: 4,
            5910: 5,
            3960: 6,
            840: 7,
            2100: 8,
            5850: 10,
            3840: 11,
            3600: 13,
            3810: 14,
            3720: 16,
        }
        for fidx, expected in expected_map.items():
            obs = self.reader.read(self.frames[fidx])
            self.assertEqual(obs.elixir, expected, f"v2 f={fidx}: got {obs.elixir}, expected {expected}")

        # Synthetic bottom-HUD vertical shift dy = -8 and +8 px (elixir + shop recover cleanly)
        base = self.frames[3810]  # elixir=14, shop=[musketeer, witch, spear_goblin]
        for dy_shift in (-8, 8):
            shifted = base.copy()
            shifted[900:, :, :] = 0
            dst_y0 = 900 + dy_shift
            dst_y1 = CLIENT_HEIGHT + dy_shift
            src_y0 = max(900, 900 - (dst_y0 - (900 + dy_shift)))
            if dy_shift > 0:
                shifted[900 + dy_shift : CLIENT_HEIGHT] = base[900 : CLIENT_HEIGHT - dy_shift]
            else:
                shifted[900 + dy_shift : CLIENT_HEIGHT + dy_shift] = base[900:CLIENT_HEIGHT]
            obs_s = self.reader.read(shifted)
            self.assertEqual(obs_s.elixir, 14, f"dy={dy_shift} broke elixir read: {obs_s.elixir}")
            self.assertEqual(
                [o.troop_id for o in obs_s.shop],
                ["musketeer", "witch", "spear_goblin"],
                f"dy={dy_shift} broke shop read: {[o.troop_id for o in obs_s.shop]}",
            )

    def test_v2_shop_cards_and_dx_dy_shift_tolerance(self) -> None:
        cases = (
            (330, ["giant", "royal_ghost", "magic_archer"]),
            (2100, ["skeleton_king", "princess", "witch"]),
            (3240, ["knight", "magic_archer", "archer"]),
            (3810, ["musketeer", "witch", "spear_goblin"]),
            (4320, ["bandit", "goblin_machine", "stab_goblin"]),
        )
        for fidx, exp_ids in cases:
            obs = self.reader.read(self.frames[fidx])
            self.assertEqual([o.troop_id for o in obs.shop], exp_ids, f"v2 f={fidx}")

        # Synthetic horizontal/vertical shop portrait shifts ±4 px inside card bounds
        base = self.frames[2100]
        for ox, oy in ((-4, 0), (4, 0), (0, -4), (0, 4)):
            shifted = base.copy()
            for rect in DEFAULT_LAYOUT.shop_portrait_rects:
                x0, y0, x1, y1 = DEFAULT_LAYOUT.to_pixel_rect(rect, CLIENT_WIDTH, CLIENT_HEIGHT)
                patch = base[y0:y1, x0:x1]
                shifted[y0 + oy : y1 + oy, x0 + ox : x1 + ox] = patch
            obs_s = self.reader.read(shifted)
            self.assertEqual(
                [o.troop_id for o in obs_s.shop],
                ["skeleton_king", "princess", "witch"],
                f"Shop shift ({ox}, {oy}) failed",
            )

    def test_v2_quests_all_tiers_white_flash_and_title_ocr(self) -> None:
        # Tier 1 Blue (settled f=3630)
        obs_t1 = self.reader.read(self.frames[3630])
        self.assertEqual(obs_t1.mode, ScreenMode.QUEST_CHOICE)
        self.assertIsNotNone(obs_t1.quest_options)
        self.assertIn(obs_t1.quest_options[0].reward_id, {"knight", "knight_1star"})
        self.assertEqual(obs_t1.quest_options[1].reward_id, "extra_elixir")

        # Tier 2 Gold (f=5310)
        obs_t2 = self.reader.read(self.frames[5310])
        self.assertEqual(obs_t2.mode, ScreenMode.QUEST_CHOICE)
        self.assertIsNotNone(obs_t2.quest_options)
        self.assertEqual([q.reward_id for q in obs_t2.quest_options], ["trait_dummy", "merge_more"])

        # Tier 3 Purple (f=5460)
        obs_t3 = self.reader.read(self.frames[5460])
        self.assertEqual(obs_t3.mode, ScreenMode.QUEST_CHOICE)
        self.assertIsNotNone(obs_t3.quest_options)
        self.assertEqual([q.reward_id for q in obs_t3.quest_options], ["legendary_lance", "giant_3star"])

        # White opening flash frames must detect QUEST_CHOICE cleanly & only emit canonical QUEST_REWARDS
        for flash_f in (3480, 5400):
            obs_f = self.reader.read(self.frames[flash_f])
            self.assertEqual(obs_f.mode, ScreenMode.QUEST_CHOICE)
            self.assertIsNotNone(obs_f.quest_options)
            for opt in obs_f.quest_options:
                if opt.reward_id is not None:
                    self.assertIn(opt.reward_id, QUEST_REWARDS)

        # Verify pure Title+Desc OCR + inner recruit portrait fallback when quest_vecs is empty
        ocr_reader = ScreenReader()
        ocr_reader._quest_ids = []
        ocr_reader._quest_vecs = np.zeros((0, ocr_reader._quest_vecs.shape[1]), dtype=np.float32)
        obs_ocr_t2 = ocr_reader.read(self.frames[5310])
        self.assertEqual([q.reward_id for q in obs_ocr_t2.quest_options], ["trait_dummy", "merge_more"])
        obs_ocr_t3 = ocr_reader.read(self.frames[5460])
        self.assertEqual([q.reward_id for q in obs_ocr_t3.quest_options], ["legendary_lance", "giant_3star"])

    def test_v2_full_cap_deploy_phase_and_hp10(self) -> None:
        for fidx, exp_d, exp_c in ((0, 2, 2), (900, 3, 3), (2160, 4, 4), (3840, 5, 5), (6000, 6, 6)):
            obs = self.reader.read(self.frames[fidx])
            self.assertEqual(obs.mode, ScreenMode.DEPLOY, f"v2 f={fidx} expected DEPLOY, got {obs.mode}")
            self.assertEqual((obs.team_deployed, obs.team_cap), (exp_d, exp_c))

        for early_f in (0, 210, 300, 480, 900, 2160):
            obs = self.reader.read(self.frames[early_f])
            self.assertEqual(obs.player_hp, 10, f"v2 f={early_f} expected HP=10, got {obs.player_hp}")

        # Regression: unseen full-cap/dimmed/mini-during-deploy frames emit ScreenMode.DEPLOY
        for fidx, exp_d, exp_c in ((2290, 3, 4), (3990, 5, 5), (4330, 5, 5), (7460, 6, 6)):
            obs = self.reader.read(self.frames[fidx])
            self.assertEqual(obs.mode, ScreenMode.DEPLOY, f"v2 f={fidx} expected DEPLOY, got {obs.mode}")
            self.assertEqual((obs.team_deployed, obs.team_cap), (exp_d, exp_c))

        # Regression: quest modal opening fade-in (t~176.2s, f=5280/5286) must never emit BATTLE
        for qfade_f in (5280, 5286):
            obs_qf = self.reader.read(self.frames[qfade_f])
            self.assertIn(obs_qf.mode, {ScreenMode.QUEST_CHOICE, ScreenMode.UNKNOWN})

        # Regression: synthetic OpenCV-rendered "1-Star"/"2-Star"/"3-Star" quest descriptions
        for text, exp_tier in (
            ("Get a 1-Star copy of this troop", 1),
            ("Get a 2-Star copy of this troop", 2),
            ("Get a 3-Star copy of this troop", 3),
        ):
            canvas = np.full((50, 228, 3), (40, 50, 90), dtype=np.uint8)
            cv2.putText(canvas, text, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            st, _ = self.reader._read_quest_desc_hints(canvas)
            self.assertEqual(st, exp_tier, f"Synthetic '{text}' returned star_tier={st}")

    def test_v2_vs_splash_xbow_non_popup_and_elixir_collector_popup(self) -> None:
        for vs_f in (5190, 5220, 6810, 6840):
            obs_vs = self.reader.read(self.frames[vs_f])
            self.assertEqual(obs_vs.mode, ScreenMode.UNKNOWN, f"v2 VS f={vs_f} leaked {obs_vs.mode}")
            self.assertFalse(obs_vs.unit_popup_open)

        for xbow_f in (2460, 2550):
            obs_xb = self.reader.read(self.frames[xbow_f])
            self.assertFalse(obs_xb.unit_popup_open, f"v2 X-Bow f={xbow_f} false popup")
            self.assertNotEqual(obs_xb.mode, ScreenMode.UNIT_POPUP)

        for ec_f in (2340, 2700):
            obs_ec = self.reader.read(self.frames[ec_f])
            self.assertTrue(obs_ec.unit_popup_open, f"v2 Elixir Collector f={ec_f} missed popup")
            self.assertEqual(obs_ec.mode, ScreenMode.UNIT_POPUP)

    def test_mixed_v1_v2_read_latency_under_15ms(self) -> None:
        mix = [
            self.frames[0],
            self.frames[900],
            self.frames[2100],
            self.frames[2160],
            self.frames[2460],
            self.frames[3630],
            self.frames[5310],
            self.frames[5460],
            self.frames[6000],
        ]
        if VIDEO_PATH.exists():
            for idx in (0, 120, 240, 540, 900, 5460, 5796):
                mix.append(_read_client_rgb(idx, VIDEO_PATH))

        for fr in mix[:4]:
            self.reader.read(fr)
        gc.collect()
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            timings_ms: list[float] = []
            for i in range(90):
                fr = mix[i % len(mix)]
                t0 = time.perf_counter()
                self.reader.read(fr)
                timings_ms.append((time.perf_counter() - t0) * 1000.0)
        finally:
            if gc_was_enabled:
                gc.enable()

        mean_ms = statistics.mean(timings_ms)
        median_ms = statistics.median(timings_ms)
        self.assertLess(mean_ms, 12.0, f"Mixed mean latency {mean_ms:.2f}ms >= 12ms")
        self.assertLess(median_ms, 12.0, f"Mixed median latency {median_ms:.2f}ms >= 12ms")


@unittest.skipUnless(VIDEO3_PATH.exists(), "Reference Video 3 not found")
class TestVisionRealVideoV3(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = ScreenReader()
        needed = sorted(
            {
                0,
                330,
                555,
                720,
                1200,
                1500,
                1935,
                2370,
                3540,
                3900,
                4380,
                4620,
                5655,
                5677,
                5685,
                5700,
                5730,
                5778,
                5790,
                5820,
                5880,
                6060,
                6240,
                6825,
                7290,
            }
        )
        cap = cv2.VideoCapture(str(VIDEO3_PATH))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open {VIDEO3_PATH}")
        cls.frames: dict[int, np.ndarray] = {}
        try:
            cur_pos = 0
            for idx in needed:
                if idx < cur_pos or (idx - cur_pos) > 90:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    cur_pos = idx
                while cur_pos < idx:
                    if not cap.grab():
                        raise RuntimeError(f"Failed to grab v3 frame {cur_pos}")
                    cur_pos += 1
                ok, bgr = cap.read()
                cur_pos += 1
                if not ok or bgr is None:
                    raise RuntimeError(f"Failed to read v3 frame {idx}")
                cls.raw_shape = bgr.shape
                cropped = crop_video_to_client(bgr)
                assert cropped.shape == (CLIENT_HEIGHT, CLIENT_WIDTH, 3)
                cls.frames[idx] = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()

    def test_v3_side_by_side_crop_1720x1108_bright_and_dark(self) -> None:
        self.assertEqual(self.raw_shape, (1108, 1720, 3))
        for fidx in (0, 1200, 7290):
            self.assertEqual(self.frames[fidx].shape, (CLIENT_HEIGHT, CLIENT_WIDTH, 3))
            # Rightmost 1 px column is padded when 1720 - 1113 == 607
            self.assertTrue(np.all(self.frames[fidx][:, 607] == 0), f"v3 f={fidx} shifted x_client != 1113")

        obs1200 = self.reader.read(self.frames[1200])
        self.assertEqual(obs1200.mode, ScreenMode.DEPLOY)
        self.assertEqual(obs1200.team_cap, 3)

    def test_v3_inventory_princes_lance_and_pekkas_sword(self) -> None:
        # Round 2 Prince's Lance (both bright Deploy and dimmed Battle f=720)
        for fidx in (555, 720, 1200, 1500):
            obs = self.reader.read(self.frames[fidx])
            self.assertTrue(obs.has_inventory_item, f"v3 f={fidx} missed princes_lance presence")
            self.assertEqual(obs.inventory_item_id, "princes_lance", f"v3 f={fidx} got {obs.inventory_item_id}")

        # Empty inventory frames (including bouncing shop cost badge edge frames)
        for empty_f in (1935, 3540):
            obs_e = self.reader.read(self.frames[empty_f])
            self.assertFalse(obs_e.has_inventory_item, f"v3 f={empty_f} false inventory presence")
            self.assertIsNone(obs_e.inventory_item_id, f"v3 f={empty_f} got {obs_e.inventory_item_id}")

        # Round 5 P.E.K.K.A's Sword (both bright Deploy and dimmed Battle f=6825)
        for fidx in (5880, 6060, 6240, 6825):
            obs = self.reader.read(self.frames[fidx])
            self.assertTrue(obs.has_inventory_item, f"v3 f={fidx} missed pekkas_sword presence")
            self.assertEqual(obs.inventory_item_id, "pekkas_sword", f"v3 f={fidx} got {obs.inventory_item_id}")

    def test_v3_shop_cards_round5_quests_and_fade_in_guard(self) -> None:
        shop_cases = (
            (330, ["princess", "stab_goblin", "spear_goblin"]),
            (2370, ["dark_prince", "valkyrie", "archer"]),
            (5655, ["royal_ghost", "bomber", "skeleton_king"]),
            (6060, ["witch", "goblin_machine", "bomber"]),
            (6240, ["boss_bandit", "mega_knight", "royal_ghost"]),
        )
        for fidx, exp_shop in shop_cases:
            obs = self.reader.read(self.frames[fidx])
            self.assertEqual([o.troop_id for o in obs.shop], exp_shop, f"v3 f={fidx} shop mismatch")

        # Semi-transparent fade-in (f=5677, f=5778) and white opening flash (f=5685) -> quest_fading_in=True
        for fade_f in (5677, 5685, 5778):
            obs_fade = self.reader.read(self.frames[fade_f])
            self.assertEqual(obs_fade.mode, ScreenMode.QUEST_CHOICE, f"v3 f={fade_f} mode={obs_fade.mode}")
            self.assertTrue(obs_fade.quest_fading_in, f"v3 f={fade_f} expected quest_fading_in=True")

        # Settled Round 5 Quest 1: steady_income | pekkas_sword
        obs_q1 = self.reader.read(self.frames[5730])
        self.assertEqual(obs_q1.mode, ScreenMode.QUEST_CHOICE)
        self.assertFalse(obs_q1.quest_fading_in)
        self.assertIsNotNone(obs_q1.quest_options)
        self.assertEqual([q.reward_id for q in obs_q1.quest_options], ["steady_income", "pekkas_sword"])

        # Settled Round 5 Quest 2: random_recruit | valkyrie_2star
        obs_q2 = self.reader.read(self.frames[5820])
        self.assertEqual(obs_q2.mode, ScreenMode.QUEST_CHOICE)
        self.assertFalse(obs_q2.quest_fading_in)
        self.assertIsNotNone(obs_q2.quest_options)
        self.assertEqual([q.reward_id for q in obs_q2.quest_options], ["random_recruit", "valkyrie_2star"])

    def test_v3_bench_3d_troop_recognition(self) -> None:
        bench_cases = (
            (1500, ["pekka", None, None, None, None]),
            (3900, ["valkyrie", "musketeer", "dark_prince", None, "bomber"]),
            (4620, ["valkyrie", "musketeer", "dark_prince", "stab_goblin", "archer"]),
            (6240, ["goblin_machine", "musketeer", "dark_prince", "royal_ghost", "archer"]),
        )
        for fidx, exp_bench in bench_cases:
            obs = self.reader.read(self.frames[fidx])
            self.assertEqual(
                [b.troop_id for b in obs.bench_slots],
                exp_bench,
                f"v3 f={fidx} bench mismatch: {[b.troop_id for b in obs.bench_slots]}",
            )

    def test_v3_top_opponent_bar_self_next_skull_hp_and_popups(self) -> None:
        # Round 2 (f=1500): all 4 alive, slot 1 is next opponent (hp=10), slot 2 is self (hp=8)
        obs1500 = self.reader.read(self.frames[1500])
        self.assertEqual(len(obs1500.opponents), 4)
        self.assertEqual([o.alive for o in obs1500.opponents], [True, True, True, True])
        self.assertEqual([o.is_self for o in obs1500.opponents], [False, False, True, False])
        self.assertEqual([o.is_next_opponent for o in obs1500.opponents], [False, True, False, False])
        self.assertEqual([o.hp for o in obs1500.opponents], [10, 10, 8, 7])
        self.assertEqual(obs1500.player_hp, 8)

        # Round 4 (f=4380): "assassin" trait popup on slot 0 and next-opponent slot 3
        obs4380 = self.reader.read(self.frames[4380])
        self.assertEqual(obs4380.opponents[0].popup_trait_id, "assassin")
        self.assertTrue(obs4380.opponents[3].is_next_opponent)
        self.assertEqual(obs4380.opponents[3].popup_trait_id, "assassin")

        # Round 5 (f=5700): slot 0 next opponent (hp=10), slot 1 self (hp=2, 3★ valkyrie popup), slot 3 dead skull
        obs5700 = self.reader.read(self.frames[5700])
        self.assertEqual([o.is_next_opponent for o in obs5700.opponents], [True, False, False, False])
        self.assertEqual([o.is_self for o in obs5700.opponents], [False, True, False, False])
        self.assertEqual([o.alive for o in obs5700.opponents], [True, True, True, False])
        self.assertEqual([o.hp for o in obs5700.opponents], [10, 2, 2, 0])
        self.assertEqual(obs5700.opponents[1].popup_troop_id, "valkyrie")
        self.assertEqual(obs5700.opponents[1].popup_stars, 3)

        # Round 5 (f=5790): slot 2 shows "blaster" trait popup
        obs5790 = self.reader.read(self.frames[5790])
        self.assertEqual(obs5790.opponents[2].popup_trait_id, "blaster")

    def test_v3_quest_claim_ready_ring_and_modal_suppression(self) -> None:
        cases = (
            (1500, False),
            (4380, True),
            (5655, True),
            (6240, False),
        )
        for fidx, exp_ready in cases:
            obs = self.reader.read(self.frames[fidx])
            self.assertIs(type(obs.quest_claim_ready), bool, f"v3 f={fidx} non-native bool")
            self.assertEqual(obs.quest_claim_ready, exp_ready, f"v3 f={fidx} quest_claim_ready={obs.quest_claim_ready}")
            self.assertEqual(
                self.reader._detect_quest_claim_ready(self.frames[fidx]),
                exp_ready,
                f"v3 f={fidx} _detect_quest_claim_ready mismatch",
            )

        # QUEST_CHOICE modal frames must always suppress obs.quest_claim_ready to False
        for modal_f in (5677, 5685, 5730, 5778, 5820):
            obs_m = self.reader.read(self.frames[modal_f])
            self.assertEqual(obs_m.mode, ScreenMode.QUEST_CHOICE)
            self.assertIs(type(obs_m.quest_claim_ready), bool)
            self.assertFalse(obs_m.quest_claim_ready, f"v3 modal f={modal_f} leaked quest_claim_ready=True")

    def test_v3_all_videos_read_latency_strictly_under_12ms(self) -> None:
        mix = [
            self.frames[330],
            self.frames[1500],
            self.frames[3900],
            self.frames[4380],
            self.frames[5677],
            self.frames[5700],
            self.frames[5730],
            self.frames[5820],
            self.frames[6240],
        ]
        if VIDEO_PATH.exists():
            for idx in (0, 240, 540, 4200, 5796):
                mix.append(_read_client_rgb(idx, VIDEO_PATH))
        if VIDEO2_PATH.exists():
            for idx in (0, 2100, 3630, 5460):
                mix.append(_read_client_rgb(idx, VIDEO2_PATH))

        for fr in mix[:5]:
            self.reader.read(fr)
        gc.collect()
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            timings_ms: list[float] = []
            for i in range(120):
                fr = mix[i % len(mix)]
                t0 = time.perf_counter()
                self.reader.read(fr)
                timings_ms.append((time.perf_counter() - t0) * 1000.0)
        finally:
            if gc_was_enabled:
                gc.enable()

        mean_ms = statistics.mean(timings_ms)
        median_ms = statistics.median(timings_ms)
        self.assertLess(mean_ms, 12.0, f"V1+V2+V3 mean latency {mean_ms:.2f}ms >= 12ms")
        self.assertLess(median_ms, 12.0, f"V1+V2+V3 median latency {median_ms:.2f}ms >= 12ms")


@unittest.skipUnless(VIDEO4_PATH.exists(), "Reference Video 4 not found")
class TestVisionRealVideoV4(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = ScreenReader()
        needed = sorted(
            {
                0,
                300,   # t=10s
                1800,  # t=60s
                2700,  # t=90s scouting
                3900,  # t=130s
                4080,  # t=136s transition
                4200,  # t=140s gold ring ready
                4350,  # t=145s 3-line unit popup while gold ring active
                4500,  # t=150s gold ring ready
                4545,  # t=151.5s gold ring ready
                4560,  # t=152s unit popup overlapping quest modal
                4650,  # t=155s cyan ring + 3-line unit popup
                5130,  # t=171s Golden Knight 3-line unit popup
                5400,  # t=180s battle cyan ring
                5700,  # t=190s post-match dark screen
            }
        )
        cap = cv2.VideoCapture(str(VIDEO4_PATH))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open {VIDEO4_PATH}")
        cls.frames: dict[int, np.ndarray] = {}
        try:
            cur_pos = 0
            for idx in needed:
                if idx < cur_pos or (idx - cur_pos) > 90:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    cur_pos = idx
                while cur_pos < idx:
                    if not cap.grab():
                        raise RuntimeError(f"Failed to grab v4 frame {cur_pos}")
                    cur_pos += 1
                ok, bgr = cap.read()
                cur_pos += 1
                if not ok or bgr is None:
                    raise RuntimeError(f"Failed to read v4 frame {idx}")
                cls.raw_shape = bgr.shape
                cropped = crop_video_to_client(bgr)
                assert cropped.shape == (CLIENT_HEIGHT, CLIENT_WIDTH, 3)
                cls.frames[idx] = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()

    def test_v4_side_by_side_crop_1626x1066_and_hud_alignment(self) -> None:
        self.assertEqual(self.raw_shape, (1066, 1626, 3))
        for fidx, frame in self.frames.items():
            self.assertEqual(frame.shape, (CLIENT_HEIGHT, CLIENT_WIDTH, 3), f"v4 f={fidx} wrong crop shape")

        obs300 = self.reader.read(self.frames[300])
        self.assertEqual(obs300.mode, ScreenMode.DEPLOY)
        self.assertEqual(obs300.round_number, 1)
        self.assertEqual((obs300.team_deployed, obs300.team_cap), (2, 2))
        self.assertEqual(obs300.elixir, 1)
        self.assertEqual(obs300.player_hp, 10)

        obs1800 = self.reader.read(self.frames[1800])
        self.assertEqual(obs1800.mode, ScreenMode.DEPLOY)
        self.assertEqual(obs1800.round_number, 2)
        self.assertEqual((obs1800.team_deployed, obs1800.team_cap), (3, 3))
        self.assertEqual(obs1800.elixir, 0)
        self.assertEqual(obs1800.player_hp, 10)

        obs4200 = self.reader.read(self.frames[4200])
        self.assertEqual(obs4200.mode, ScreenMode.DEPLOY)
        self.assertEqual(obs4200.round_number, 4)
        self.assertEqual((obs4200.team_deployed, obs4200.team_cap), (5, 5))
        self.assertEqual(obs4200.elixir, 4)
        self.assertEqual(obs4200.player_hp, 6)

    def test_v4_top_bar_self_opponent_and_dead_skull_detection(self) -> None:
        # Round 1 (f=300): slot 1 self (HP=10), slot 2 next opponent (HP=10), slot 3 alive (HP=12)
        obs300 = self.reader.read(self.frames[300])
        self.assertEqual(len(obs300.opponents), 4)
        self.assertEqual([o.is_self for o in obs300.opponents], [False, True, False, False])
        self.assertEqual([o.is_next_opponent for o in obs300.opponents], [False, False, True, False])
        self.assertEqual([o.alive for o in obs300.opponents], [True, True, True, True])
        self.assertEqual([o.hp for o in obs300.opponents], [10, 10, 10, 12])

        # Round 2 (f=1800): slot 0 self (HP=10), slot 2 next opponent
        obs1800 = self.reader.read(self.frames[1800])
        self.assertEqual(len(obs1800.opponents), 4)
        self.assertEqual([o.is_self for o in obs1800.opponents], [True, False, False, False])
        self.assertEqual([o.is_next_opponent for o in obs1800.opponents], [False, False, True, False])
        self.assertEqual([o.alive for o in obs1800.opponents], [True, True, True, True])

        # Round 4 (f=4200): slot 0 next opponent (HP=10), slot 1 self (HP=6), slot 3 eliminated skull (HP=0)
        obs4200 = self.reader.read(self.frames[4200])
        self.assertEqual(len(obs4200.opponents), 4)
        self.assertEqual([o.is_self for o in obs4200.opponents], [False, True, False, False])
        self.assertEqual([o.is_next_opponent for o in obs4200.opponents], [True, False, False, False])
        self.assertEqual([o.alive for o in obs4200.opponents], [True, True, True, False])
        self.assertEqual(obs4200.opponents[3].hp, 0)

    def test_v4_unit_popup_5130_and_quest_claim_ready_transitions(self) -> None:
        # 3-line Golden Knight popup on f=5130 must detect unit_popup_open=True and suppress quest_claim_ready
        obs5130 = self.reader.read(self.frames[5130])
        self.assertTrue(obs5130.unit_popup_open)
        self.assertEqual(obs5130.mode, ScreenMode.UNIT_POPUP)
        self.assertIs(type(obs5130.quest_claim_ready), bool)
        self.assertFalse(obs5130.quest_claim_ready)

        # Verify raw _detect_quest_claim_ready ring transitions across t=10s..180s
        raw_ring_cases = (
            (300, False),   # t=10s cyan
            (1800, False),  # t=60s cyan
            (3900, False),  # t=130s cyan
            (4200, True),   # t=140s sunburst gold
            (4500, True),   # t=150s sunburst gold
            (4545, True),   # t=151.5s sunburst gold
            (4650, False),  # t=155s claimed -> cyan
            (5130, False),  # t=171s cyan
            (5400, False),  # t=180s cyan
        )
        for fidx, exp_raw in raw_ring_cases:
            got_raw = self.reader._detect_quest_claim_ready(self.frames[fidx])
            self.assertIs(type(got_raw), bool)
            self.assertEqual(got_raw, exp_raw, f"v4 f={fidx} (t={fidx / 30:.1f}s) raw ring got {got_raw}")

        # Verify ScreenObservation.quest_claim_ready (True only in DEPLOY/BATTLE when ring is gold, False in modals/UNKNOWN)
        obs_ready_cases = (
            (0, ScreenMode.UNKNOWN, False),
            (300, ScreenMode.DEPLOY, False),
            (1800, ScreenMode.DEPLOY, False),
            (2700, ScreenMode.SCOUTING, False),
            (3900, ScreenMode.BATTLE, False),
            (4080, ScreenMode.UNKNOWN, False),
            (4200, ScreenMode.DEPLOY, True),
            (4350, ScreenMode.UNIT_POPUP, False),
            (4500, ScreenMode.DEPLOY, True),
            (4545, ScreenMode.BATTLE, True),
            (4560, ScreenMode.UNIT_POPUP, False),
            (4650, ScreenMode.UNIT_POPUP, False),
            (5130, ScreenMode.UNIT_POPUP, False),
            (5400, ScreenMode.BATTLE, False),
            (5700, ScreenMode.UNKNOWN, False),
        )
        for fidx, exp_mode, exp_ready in obs_ready_cases:
            obs = self.reader.read(self.frames[fidx])
            self.assertEqual(obs.mode, exp_mode, f"v4 f={fidx} mode={obs.mode} != {exp_mode}")
            self.assertIs(type(obs.quest_claim_ready), bool)
            self.assertEqual(obs.quest_claim_ready, exp_ready, f"v4 f={fidx} quest_claim_ready={obs.quest_claim_ready}")

    def test_v4_mixed_all_four_videos_read_latency_strictly_under_12ms(self) -> None:
        mix = [
            self.frames[300],
            self.frames[1800],
            self.frames[2700],
            self.frames[3900],
            self.frames[4200],
            self.frames[4500],
            self.frames[4650],
            self.frames[5130],
            self.frames[5400],
        ]
        if VIDEO_PATH.exists():
            for idx in (0, 240, 540, 4200, 5796):
                mix.append(_read_client_rgb(idx, VIDEO_PATH))
        if VIDEO2_PATH.exists():
            for idx in (0, 2100, 3630, 5460):
                mix.append(_read_client_rgb(idx, VIDEO2_PATH))
        if VIDEO3_PATH.exists():
            for idx in (1500, 4380, 5655, 5730, 6240):
                mix.append(_read_client_rgb(idx, VIDEO3_PATH))

        for fr in mix[:6]:
            self.reader.read(fr)
        gc.collect()
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            timings_ms: list[float] = []
            for i in range(120):
                fr = mix[i % len(mix)]
                t0 = time.perf_counter()
                self.reader.read(fr)
                timings_ms.append((time.perf_counter() - t0) * 1000.0)
        finally:
            if gc_was_enabled:
                gc.enable()

        mean_ms = statistics.mean(timings_ms)
        median_ms = statistics.median(timings_ms)
        self.assertLess(mean_ms, 12.0, f"V1+V2+V3+V4 mean latency {mean_ms:.2f}ms >= 12ms")
        self.assertLess(median_ms, 12.0, f"V1+V2+V3+V4 median latency {median_ms:.2f}ms >= 12ms")


if __name__ == "__main__":
    unittest.main()
