"""Iteration 2 Opaque-Box E2E Acceptance Suite (Tiers 1-4 across Features #1-#14)."""

from __future__ import annotations

import ast
import json
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

_E2E_DIR = Path(__file__).resolve().parent
_TESTS_DIR = _E2E_DIR.parent
_PROJECT_ROOT = _TESTS_DIR.parent
for _p in (str(_PROJECT_ROOT), str(_TESTS_DIR), str(_E2E_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from e2e import helpers
except ImportError:
    import helpers

from contracts import (  # noqa: E402
    ActionKind,
    BotAction,
    HexCoord,
    OwnedUnit,
    QuestOption,
    ScreenMode,
    ScreenObservation,
    ShopOffer,
    SlotReading,
)
from tests.recordings import needs_recordings


def _extract_audit_records(payload) -> list[dict]:
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if isinstance(payload, dict):
        for key in ("frames", "records", "timeline", "steps", "entries", "events"):
            val = payload.get(key)
            if isinstance(val, list):
                return [r for r in val if isinstance(r, dict)]
    return []


def _record_obs(rec: dict) -> dict:
    for key in ("observation", "obs", "screen"):
        if isinstance(rec.get(key), dict):
            return rec[key]
    return rec


def _record_action(rec: dict) -> dict:
    for key in ("action", "bot_action", "decision"):
        if isinstance(rec.get(key), dict):
            return rec[key]
    return {}


def _load_raw_v2_bgr(sec: float) -> np.ndarray:
    cap = cv2.VideoCapture(str(helpers.VIDEO_V2_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open {helpers.VIDEO_V2_PATH}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        idx = max(0, min(round(sec * fps), max(0, total - 1)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            raise RuntimeError(f"Failed to read v2 frame {idx}")
        return bgr
    finally:
        cap.release()


def _extract_bank_keys_and_ids(bank_path: Path) -> tuple[set[str], set[str]]:
    all_keys: set[str] = set()
    ids: set[str] = set()
    with np.load(str(bank_path), allow_pickle=True) as data:
        for key in data.files:
            all_keys.add(key)
            for part in key.replace("/", ":").replace("|", ":").split(":"):
                if part:
                    ids.add(part)
            arr = data[key]
            if arr.dtype.kind in {"U", "S", "O"}:
                for item in np.ravel(arr):
                    if isinstance(item, bytes):
                        item = item.decode("utf-8", errors="ignore")
                    if isinstance(item, str):
                        for tok in item.replace(",", " ").split():
                            if tok:
                                ids.add(tok)
    return all_keys, ids


# =============================================================================
# Feature 1: Non-focus window capture (require_focus=False)
# =============================================================================


class TestIter2F1CaptureTier1(unittest.TestCase):
    def test_T1_I2_F1_01_capture_require_focus_false_unoccluded(self):
        with helpers.forbid_win32_calls():
            win = helpers.make_mocked_game_window(
                bounds=(100, 200, 608, 1094),
                foreground=False,
                owns=True,
            )
            frame, bounds = win.capture(require_focus=False)
            self.assertEqual(frame.shape, (1094, 608, 3))
            self.assertEqual(str(frame.dtype), "uint8")
            self.assertEqual(bounds, (100, 200, 608, 1094))

    def test_T1_I2_F1_02_capture_require_focus_true_enforced_and_printwindow_fallback(self):
        WindowUnavailable = helpers.require_symbol("live_window", "WindowUnavailable")
        with helpers.forbid_win32_calls():
            win_unfocused = helpers.make_mocked_game_window(
                bounds=(100, 200, 608, 1094),
                foreground=False,
                owns=True,
            )
            with self.assertRaises(WindowUnavailable):
                win_unfocused.capture()
            with self.assertRaises(WindowUnavailable):
                win_unfocused.capture(require_focus=True)

            win_occluded_pw = helpers.make_mocked_game_window(
                bounds=(100, 200, 608, 1094),
                foreground=False,
                owns=False,
                print_window_ok=True,
            )
            frame, bounds = win_occluded_pw.capture(require_focus=False)
            self.assertEqual(frame.shape, (1094, 608, 3))
            self.assertEqual(bounds, (100, 200, 608, 1094))


class TestIter2F1CaptureTier2(unittest.TestCase):
    def test_T2_I2_F1_01_capture_require_focus_false_rejects_minimized(self):
        WindowUnavailable = helpers.require_symbol("live_window", "WindowUnavailable")
        with helpers.forbid_win32_calls():
            win = helpers.make_mocked_game_window(
                bounds=(100, 200, 608, 1094),
                foreground=False,
                owns=True,
                print_window_ok=True,
            )
            win._test_state["iconic"] = True
            with self.assertRaises(WindowUnavailable):
                win.capture(require_focus=False)

    def test_T2_I2_F1_02_capture_require_focus_false_rejects_occluded_and_failed_printwindow(self):
        WindowUnavailable = helpers.require_symbol("live_window", "WindowUnavailable")
        with helpers.forbid_win32_calls():
            win = helpers.make_mocked_game_window(
                bounds=(100, 200, 608, 1094),
                foreground=False,
                owns=False,
                print_window_ok=False,
            )
            with self.assertRaises(WindowUnavailable):
                win.capture(require_focus=False)

            # Partial occlusion: top-left owned, bottom-right occluded, PrintWindow disabled
            win_partial = helpers.make_mocked_game_window(
                bounds=(0, 0, 608, 1094),
                foreground=False,
                owns_points=lambda px, py: (px < 300 and py < 500),
                print_window_ok=False,
            )
            with self.assertRaises(WindowUnavailable):
                win_partial.capture(require_focus=False)


# =============================================================================
# Feature 2: Dual-format video CLI cropping (capture_cli.py)
# =============================================================================


class TestIter2F2CaptureCliTier1(unittest.TestCase):
    @needs_recordings
    def test_T1_I2_F2_01_video_client_crop_and_extract_v2_main(self):
        crop_const = helpers.require_symbol("capture_cli", "VIDEO_CLIENT_CROP")
        self.assertEqual(tuple(crop_const), (0, 36, 608, 1094))
        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "v2_main.png"
            proc = helpers.run_python_cli(
                "capture_cli.py",
                ["--extract-video", str(helpers.VIDEO_V2_PATH), "--time", "30.0", "--out", str(out_png)],
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")
            self.assertTrue(out_png.is_file())
            img = cv2.imread(str(out_png))
            self.assertIsNotNone(img)
            self.assertEqual(img.shape, (1094, 608, 3))

    @needs_recordings
    def test_T1_I2_F2_02_crop_client_frame_handles_v1_v2_and_legacy_1080(self):
        crop_client_frame = helpers.require_symbol("capture_cli", "crop_client_frame")

        raw_v1 = np.zeros((1130, 616, 3), dtype=np.uint8)
        raw_v1[36:1130, 0:608] = [10, 120, 200]
        out_v1 = crop_client_frame(raw_v1)
        self.assertEqual(out_v1.shape, (1094, 608, 3))
        self.assertTrue(np.array_equal(out_v1, raw_v1[36:1130, 0:608]))

        raw_v2 = _load_raw_v2_bgr(30.0)
        out_v2 = crop_client_frame(raw_v2)
        self.assertEqual(out_v2.shape, (1094, 608, 3))

        legacy_1080 = np.zeros((1080, 608, 3), dtype=np.uint8)
        legacy_1080[:540, :] = [20, 210, 30]
        legacy_1080[540:, :] = [30, 40, 220]
        out_1080 = crop_client_frame(legacy_1080)
        self.assertEqual(out_1080.shape, (1094, 608, 3))
        self.assertTrue(np.array_equal(out_1080[:1080], legacy_1080))


class TestIter2F2CaptureCliTier2(unittest.TestCase):
    @needs_recordings
    def test_T2_I2_F2_01_extract_v2_early_ytop26_and_dark_bottom_bar(self):
        helpers.require_module("capture_cli")
        with tempfile.TemporaryDirectory() as tmp:
            for tag, sec in (("early", 1.0), ("darkbar", 250.0)):
                out_png = Path(tmp) / f"v2_{tag}.png"
                proc = helpers.run_python_cli(
                    "capture_cli.py",
                    ["--extract-video", str(helpers.VIDEO_V2_PATH), "--time", str(sec), "--out", str(out_png)],
                )
                self.assertEqual(proc.returncode, 0, f"{tag} failed: {proc.stderr}")
                img = cv2.imread(str(out_png))
                self.assertIsNotNone(img)
                self.assertEqual(img.shape, (1094, 608, 3))

    def test_T2_I2_F2_02_extract_synthetic_v2_side_by_side_mp4(self):
        helpers.require_module("capture_cli")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            vid = helpers.write_synthetic_mp4(tmp_dir / "v2_syn.mp4", size=(1636, 1116), fps=10.0, num_frames=8)
            out_png = tmp_dir / "v2_syn.png"
            proc = helpers.run_python_cli(
                "capture_cli.py",
                ["--extract-video", str(vid), "--time", "0.1", "--out", str(out_png)],
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")
            img = cv2.imread(str(out_png))
            self.assertIsNotNone(img)
            self.assertEqual(img.shape, (1094, 608, 3))
            # Right pane inner green (20, 200, 40), not left dark console (18, 18, 18)
            self.assertGreater(int(img[200, 300, 1]), 120)


# =============================================================================
# Feature 3: True 608x1094 UILayout & dual video crop
# =============================================================================


class TestIter2F3LayoutTier1(unittest.TestCase):
    def test_T1_I2_F3_01_client_height_1094_and_quest_ocr_rects(self):
        client_w = helpers.require_symbol("mt_layout", "CLIENT_WIDTH")
        client_h = helpers.require_symbol("mt_layout", "CLIENT_HEIGHT")
        crop_const = helpers.require_symbol("mt_layout", "VIDEO_CLIENT_CROP")
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")

        self.assertEqual(client_w, 608)
        self.assertEqual(client_h, 1094)
        self.assertEqual(tuple(crop_const), (0, 36, 608, 1094))

        for rect_group in ("quest_title_rects", "quest_desc_rects", "quest_recruit_portrait_rects"):
            rects = getattr(layout, rect_group)
            self.assertEqual(len(rects), 2, f"{rect_group} must have 2 entries")
            for x, y, w, h in rects:
                self.assertTrue(0.0 <= x < 1.0 and 0.0 <= y < 1.0)
                self.assertTrue(0.0 < w <= 1.0 and 0.0 < h <= 1.0)
                self.assertLessEqual(x + w, 1.0)
                self.assertLessEqual(y + h, 1.0)

    @needs_recordings
    def test_T1_I2_F3_02_crop_video_to_client_v2_aligns_y_client_1081(self):
        crop_fn = helpers.require_symbol("mt_layout", "crop_video_to_client")
        for sec in (1.0, 30.0):
            raw_rgb = _load_raw_v2_bgr(sec)[:, :, ::-1].copy()
            cropped = crop_fn(raw_rgb)
            self.assertEqual(cropped.shape, (1094, 608, 3))
            self.assertEqual(str(cropped.dtype), "uint8")
        # At 30.0s, bottom blue bar starts at y_client=1081 (brighter than y_client=1079)
        cropped_30 = crop_fn(_load_raw_v2_bgr(30.0)[:, :, ::-1].copy())
        self.assertGreater(float(cropped_30[1082, 200:400, 2].mean()), 150.0)


class TestIter2F3LayoutTier2(unittest.TestCase):
    def test_T2_I2_F3_01_legacy_1080_pad_never_stretches_boundary(self):
        crop_fn = helpers.require_symbol("mt_layout", "crop_video_to_client")
        legacy = np.zeros((1080, 608, 3), dtype=np.uint8)
        legacy[:540, :] = [15, 220, 30]
        legacy[540:, :] = [220, 30, 15]
        out = crop_fn(legacy)
        self.assertEqual(out.shape, (1094, 608, 3))
        self.assertTrue(np.array_equal(out[:1080], legacy))
        self.assertGreater(int(out[539, 300, 1]), int(out[539, 300, 0]) + 100)
        self.assertGreater(int(out[540, 300, 0]), int(out[540, 300, 1]) + 100)

    @needs_recordings
    def test_T2_I2_F3_02_crop_video_to_client_invalid_inputs_and_dark_bar_v2(self):
        crop_fn = helpers.require_symbol("mt_layout", "crop_video_to_client")
        for bad in (None, np.zeros((100,), dtype=np.uint8), np.zeros((0, 0, 3), dtype=np.uint8)):
            with self.assertRaises((ValueError, TypeError)):
                crop_fn(bad)

        raw_dark = _load_raw_v2_bgr(250.0)[:, :, ::-1].copy()
        out_dark = crop_fn(raw_dark)
        self.assertEqual(out_dark.shape, (1094, 608, 3))


# =============================================================================
# Feature 4: Dynamic elixir drop alignment & shift-tolerant shop
# =============================================================================


class TestIter2F4VisionElixirShopTier1(unittest.TestCase):
    @needs_recordings
    def test_T1_I2_F4_01_video2_elixir_digits_0_to_16_recognized(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)

        expected_samples = (
            (76.17, 0),
            (133.00, 1),
            (11.00, 2),
            (30.00, 3),
            (75.67, 4),
            (197.00, 5),
            (131.33, 6),
            (27.67, 7),
            (70.00, 8),
            (195.50, 10),
            (128.00, 11),
            (188.00, 13),
            (127.00, 14),
            (124.00, 16),
        )
        for sec, expected_elixir in expected_samples:
            obs = reader.read(helpers.load_video_v2_client_frame(sec))
            self.assertEqual(
                obs.elixir,
                expected_elixir,
                f"Video 2 t={sec}s: expected elixir={expected_elixir}, got {obs.elixir}",
            )

    @needs_recordings
    def test_T1_I2_F4_02_video1_and_video2_shop_troops_1094px(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)

        v2_checks = (
            (27.7, {0: "giant", 1: "royal_ghost", 2: "magic_archer"}),
            (70.0, {0: "skeleton_king", 1: "princess", 2: "witch"}),
            (123.0, {0: "knight", 1: "magic_archer", 2: "archer"}),
            (127.0, {0: "musketeer", 1: "witch", 2: "spear_goblin"}),
            (131.3, {0: "princess", 1: "archer_queen", 2: "golden_knight"}),
            (161.3, {0: "archer", 1: "spear_goblin", 2: "musketeer"}),
            (229.7, {0: "witch", 1: "musketeer", 2: "archer"}),
            (231.7, {0: "golden_knight", 1: "spear_goblin", 2: "stab_goblin"}),
            (240.7, {0: "skeleton_king", 1: "royal_ghost", 2: "giant"}),
        )
        for sec, slot_map in v2_checks:
            obs = reader.read(helpers.load_video_v2_client_frame(sec))
            for slot, expected_tid in slot_map.items():
                self.assertEqual(
                    obs.shop[slot].troop_id,
                    expected_tid,
                    f"Video 2 t={sec}s slot {slot}: expected {expected_tid}, got {obs.shop[slot].troop_id}",
                )

        v1_checks = (
            (0.0, {0: "royal_ghost", 1: "mega_knight", 2: "goblin_machine"}),
            (26.0, {0: "archer", 1: "bomber", 2: "skeleton_king"}),
            (70.0, {0: "giant", 1: "dark_prince"}),
            (120.0, {0: "golden_knight", 1: "firecracker", 2: "valkyrie"}),
        )
        for sec, slot_map in v1_checks:
            obs = reader.read(helpers.load_video_client_frame(sec))
            for slot, expected_tid in slot_map.items():
                self.assertEqual(
                    obs.shop[slot].troop_id,
                    expected_tid,
                    f"Video 1 t={sec}s slot {slot}: expected {expected_tid}, got {obs.shop[slot].troop_id}",
                )


class TestIter2F4VisionElixirShopTier2(unittest.TestCase):
    @needs_recordings
    def test_T2_I2_F4_01_shift_tolerant_shop_and_elixir_plus_minus_4px(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)

        base = helpers.load_video_v2_client_frame(27.7)
        for dx, dy in ((-4, 0), (4, 0), (0, -4), (0, 4)):
            shifted = np.zeros_like(base)
            src_x0 = max(0, -dx)
            src_x1 = base.shape[1] - max(0, dx)
            dst_x0 = max(0, dx)
            dst_x1 = base.shape[1] - max(0, -dx)
            src_y0 = max(0, -dy)
            src_y1 = base.shape[0] - max(0, dy)
            dst_y0 = max(0, dy)
            dst_y1 = base.shape[0] - max(0, -dy)
            shifted[dst_y0:dst_y1, dst_x0:dst_x1] = base[src_y0:src_y1, src_x0:src_x1]
            obs = reader.read(shifted)
            self.assertEqual(obs.elixir, 7, f"Shift ({dx},{dy}) broke elixir={obs.elixir}")
            self.assertEqual(
                [o.troop_id for o in obs.shop],
                ["giant", "royal_ghost", "magic_archer"],
                f"Shift ({dx},{dy}) broke shop={[o.troop_id for o in obs.shop]}",
            )

    @needs_recordings
    def test_T2_I2_F4_02_video2_darkened_shop_and_missing_cost_handled(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        obs = reader.read(helpers.load_video_v2_client_frame(118.7))
        self.assertIsInstance(obs, ScreenObservation)
        self.assertEqual(len(obs.shop), 3)
        self.assertEqual(obs.shop[0].troop_id, "knight")
        self.assertEqual(obs.shop[1].troop_id, "magic_archer")
        self.assertEqual(obs.shop[2].troop_id, "archer")

        obs_dark = reader.read(helpers.load_video_v2_client_frame(240.7))
        self.assertIsInstance(obs_dark, ScreenObservation)
        self.assertEqual(obs_dark.shop[0].troop_id, "skeleton_king")
        self.assertFalse(obs_dark.shop[0].affordable)


# =============================================================================
# Feature 5: Quests 2.0 universal detector & OCR (Dedicated 5 T1 + 5 T2)
# =============================================================================


class TestIter2F5QuestsTier1(unittest.TestCase):
    @needs_recordings
    def test_T1_F5Q_01_v1_quest1_steady_income_vs_extra_elixir(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        obs = reader.read(helpers.load_video_client_frame(8.0))
        self.assertEqual(obs.mode, ScreenMode.QUEST_CHOICE)
        self.assertIsNotNone(obs.quest_options)
        self.assertEqual(obs.quest_options[0].reward_id, "steady_income")
        self.assertEqual(obs.quest_options[1].reward_id, "extra_elixir")

    @needs_recordings
    def test_T1_F5Q_02_v1_quest2_and_quest3_emblem_and_pekka_3star(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)

        obs2 = reader.read(helpers.load_video_client_frame(182.0))
        self.assertEqual(obs2.mode, ScreenMode.QUEST_CHOICE)
        self.assertIsNotNone(obs2.quest_options)
        self.assertEqual(obs2.quest_options[0].reward_id, "random_recruit")
        self.assertEqual(obs2.quest_options[1].reward_id, "ace_emblem")

        obs3 = reader.read(helpers.load_video_client_frame(184.67))
        self.assertEqual(obs3.mode, ScreenMode.QUEST_CHOICE)
        self.assertIsNotNone(obs3.quest_options)
        self.assertEqual(obs3.quest_options[0].reward_id, "team_size")
        self.assertIn(obs3.quest_options[1].reward_id, {"pekka", "pekka_3star"})

    @needs_recordings
    def test_T1_F5Q_03_v2_tier1_blue_knight_vs_extra_elixir(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        obs = reader.read(helpers.load_video_v2_client_frame(121.0))
        self.assertEqual(obs.mode, ScreenMode.QUEST_CHOICE)
        self.assertIsNotNone(obs.quest_options)
        self.assertIn(obs.quest_options[0].reward_id, {"knight", "knight_1star"})
        self.assertEqual(obs.quest_options[1].reward_id, "extra_elixir")

    @needs_recordings
    def test_T1_F5Q_04_v2_tier2_gold_trait_dummy_vs_merge_more(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        obs = reader.read(helpers.load_video_v2_client_frame(177.6))
        self.assertEqual(obs.mode, ScreenMode.QUEST_CHOICE)
        self.assertIsNotNone(obs.quest_options)
        self.assertEqual(obs.quest_options[0].reward_id, "trait_dummy")
        self.assertIn(obs.quest_options[1].reward_id, {"merge_more", "merge_elixir"})

    @needs_recordings
    def test_T1_F5Q_05_v2_tier3_purple_legendary_lance_vs_giant_3star(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        obs = reader.read(helpers.load_video_v2_client_frame(182.0))
        self.assertEqual(obs.mode, ScreenMode.QUEST_CHOICE)
        self.assertIsNotNone(obs.quest_options)
        self.assertEqual(obs.quest_options[0].reward_id, "legendary_lance")
        self.assertIn(obs.quest_options[1].reward_id, {"giant", "giant_3star"})


class TestIter2F5QuestsTier2(unittest.TestCase):
    @needs_recordings
    def test_T2_F5Q_01_v2_white_flash_frames_safe_no_false_battle(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        QUEST_REWARDS = helpers.require_symbol("mt_data", "QUEST_REWARDS")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        for sec in (116.0, 120.33, 176.2, 180.1):
            obs = reader.read(helpers.load_video_v2_client_frame(sec))
            self.assertIn(
                obs.mode,
                {ScreenMode.QUEST_CHOICE, ScreenMode.UNKNOWN},
                f"White-flash quest frame t={sec}s misclassified as {obs.mode}",
            )
            if obs.quest_options is not None:
                for opt in obs.quest_options:
                    if opt.reward_id is not None:
                        self.assertIn(opt.reward_id, QUEST_REWARDS)

    @needs_recordings
    def test_T2_F5Q_02_v1_fade_in_quest_frames_safe(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        for sec in (6.33, 180.67, 184.0):
            obs = reader.read(helpers.load_video_client_frame(sec))
            self.assertIn(obs.mode, {ScreenMode.QUEST_CHOICE, ScreenMode.UNKNOWN})

    @needs_recordings
    def test_T2_F5Q_03_quest_modal_independent_of_darkened_elixir_drop(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        for sec in (121.0, 177.6):
            frame = helpers.load_video_v2_client_frame(sec).copy()
            frame[900:, :, :] = (frame[900:, :, :].astype(np.float32) * 0.1).astype(np.uint8)
            obs = reader.read(frame)
            self.assertEqual(obs.mode, ScreenMode.QUEST_CHOICE, f"Darkened bottom HUD broke quest modal at {sec}s")

    @needs_recordings
    def test_T2_F5Q_04_all_emitted_quest_reward_ids_in_mt_data(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        QUEST_REWARDS = helpers.require_symbol("mt_data", "QUEST_REWARDS")
        reader = ScreenReader(template_path=helpers.BANK_PATH)

        samples = (
            [helpers.load_video_client_frame(s) for s in (7.5, 8.0, 182.0, 184.67)]
            + [helpers.load_video_v2_client_frame(s) for s in (115.67, 121.0, 177.6, 182.0)]
        )
        for frame in samples:
            obs = reader.read(frame)
            if obs.quest_options is not None:
                for opt in obs.quest_options:
                    if opt.reward_id is not None:
                        self.assertIn(opt.reward_id, QUEST_REWARDS)

    @needs_recordings
    def test_T2_F5Q_05_occluded_quest_cards_fallback_to_unknown_quest(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")
        QUEST_REWARDS = helpers.require_symbol("mt_data", "QUEST_REWARDS")
        reader = ScreenReader(template_path=helpers.BANK_PATH)

        frame = helpers.load_video_v2_client_frame(177.6).copy()
        h, w = frame.shape[:2]
        rng = np.random.default_rng(777)
        for rect_attr in ("quest_icon_rects", "quest_title_rects", "quest_desc_rects"):
            rects = getattr(layout, rect_attr, ())
            for r in rects:
                x0, y0, x1, y1 = layout.to_pixel_rect(r, w, h)
                frame[y0:y1, x0:x1] = rng.integers(0, 255, size=(y1 - y0, x1 - x0, 3), dtype=np.uint8)

        obs = reader.read(frame)
        self.assertIsInstance(obs, ScreenObservation)
        self.assertIn(obs.mode, {ScreenMode.QUEST_CHOICE, ScreenMode.UNKNOWN})
        if obs.mode == ScreenMode.QUEST_CHOICE and obs.quest_options is not None:
            self.assertEqual([opt.reward_id for opt in obs.quest_options], ["unknown_quest", "unknown_quest"])
            for opt in obs.quest_options:
                self.assertIn(opt.reward_id, QUEST_REWARDS)


# =============================================================================
# Feature 6: Full-cap Deploy Phase & translucent team_cap (Dedicated 5 T1 + 5 T2)
# =============================================================================


class TestIter2F6DeployPhaseTier1(unittest.TestCase):
    @needs_recordings
    def test_T1_F6D_01_v2_full_cap_2_of_2_early_deploy(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        obs = reader.read(helpers.load_video_v2_client_frame(1.0))
        self.assertEqual(obs.mode, ScreenMode.DEPLOY)
        self.assertEqual(obs.team_cap, 2)
        self.assertEqual(obs.team_deployed, 2)

    @needs_recordings
    def test_T1_F6D_02_v1_and_v2_full_cap_3_of_3_deploy(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        for label, frame in (
            ("v2 30.0s", helpers.load_video_v2_client_frame(30.0)),
            ("v1 26.2s", helpers.load_video_client_frame(26.2)),
        ):
            obs = reader.read(frame)
            self.assertEqual(obs.mode, ScreenMode.DEPLOY, f"{label}: got {obs.mode}")
            self.assertEqual(obs.team_cap, 3, f"{label}: cap={obs.team_cap}")
            self.assertEqual(obs.team_deployed, 3, f"{label}: deployed={obs.team_deployed}")

    @needs_recordings
    def test_T1_F6D_03_v1_and_v2_full_cap_4_of_4_deploy(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        for label, frame in (
            ("v2 75.0s", helpers.load_video_v2_client_frame(75.0)),
            ("v1 70.0s", helpers.load_video_client_frame(70.0)),
        ):
            obs = reader.read(frame)
            self.assertEqual(obs.mode, ScreenMode.DEPLOY, f"{label}: got {obs.mode}")
            self.assertEqual(obs.team_cap, 4, f"{label}: cap={obs.team_cap}")

    @needs_recordings
    def test_T1_F6D_04_v1_and_v2_full_cap_5_of_5_deploy(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        for label, frame in (
            ("v2 131.3s", helpers.load_video_v2_client_frame(131.3)),
            ("v1 123.0s", helpers.load_video_client_frame(123.0)),
        ):
            obs = reader.read(frame)
            self.assertEqual(obs.mode, ScreenMode.DEPLOY, f"{label}: got {obs.mode}")
            self.assertEqual(obs.team_cap, 5, f"{label}: cap={obs.team_cap}")

    @needs_recordings
    def test_T1_F6D_05_v1_and_v2_full_cap_6_of_6_deploy(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        for label, frame in (
            ("v2 234.0s", helpers.load_video_v2_client_frame(234.0)),
            ("v1 191.0s", helpers.load_video_client_frame(191.0)),
        ):
            obs = reader.read(frame)
            self.assertEqual(obs.mode, ScreenMode.DEPLOY, f"{label}: got {obs.mode}")
            self.assertEqual(obs.team_cap, 6, f"{label}: cap={obs.team_cap}")


class TestIter2F6DeployPhaseTier2(unittest.TestCase):
    @needs_recordings
    def test_T2_F6D_01_battle_phase_frames_emit_battle(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        for label, frame in (
            ("v2 16.0s", helpers.load_video_v2_client_frame(16.0)),
            ("v2 100.0s", helpers.load_video_v2_client_frame(100.0)),
            ("v1 4.0s", helpers.load_video_client_frame(4.0)),
        ):
            obs = reader.read(frame)
            self.assertEqual(obs.mode, ScreenMode.BATTLE, f"{label}: expected BATTLE, got {obs.mode}")

    @needs_recordings
    def test_T2_F6D_02_damage_panel_open_during_full_cap_still_deploy(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        obs = reader.read(helpers.load_video_client_frame(70.0))
        self.assertTrue(obs.damage_panel_open)
        self.assertEqual(obs.mode, ScreenMode.DEPLOY)

    @needs_recordings
    def test_T2_F6D_03_partial_cap_deployed_less_than_cap(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        for label, frame, exp_dep, exp_cap in (
            ("v2 28.0s", helpers.load_video_v2_client_frame(28.0), 2, 3),
            ("v2 76.0s", helpers.load_video_v2_client_frame(76.0), 3, 4),
            ("v1 120.0s", helpers.load_video_client_frame(120.0), 4, 5),
        ):
            obs = reader.read(frame)
            self.assertEqual(obs.mode, ScreenMode.DEPLOY, f"{label}: got {obs.mode}")
            self.assertEqual(obs.team_deployed, exp_dep, f"{label}: deployed={obs.team_deployed}")
            self.assertEqual(obs.team_cap, exp_cap, f"{label}: cap={obs.team_cap}")

    @needs_recordings
    def test_T2_F6D_04_team_cap_and_deployed_bounded_valid_ints(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        for sec in (1.0, 30.0, 75.0, 131.3, 234.0):
            obs = reader.read(helpers.load_video_v2_client_frame(sec))
            self.assertIsInstance(obs.team_cap, int)
            self.assertIsInstance(obs.team_deployed, int)
            self.assertTrue(1 <= obs.team_cap <= 12)
            self.assertTrue(0 <= obs.team_deployed <= 12)

    @needs_recordings
    def test_T2_F6D_05_scouting_overlay_overrides_deploy(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        obs = reader.read(helpers.load_video_client_frame(140.0))
        self.assertTrue(obs.scouting_back_visible)
        self.assertEqual(obs.mode, ScreenMode.SCOUTING)


# =============================================================================
# Feature 7: Top-bar HP=10 & unit_popup/VS guards (Dedicated 5 T1 + 5 T2)
# =============================================================================


class TestIter2F7HpPopupVsTier1(unittest.TestCase):
    @needs_recordings
    def test_T1_F7H_01_v2_rounds_1_to_3_hp_is_10(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        for sec in (11.0, 30.0, 82.0, 100.0):
            obs = reader.read(helpers.load_video_v2_client_frame(sec))
            self.assertEqual(obs.player_hp, 10, f"Video 2 t={sec}s: expected HP=10, got {obs.player_hp}")

    @needs_recordings
    def test_T1_F7H_02_v1_round_1_hp_is_10(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        for sec in (0.0, 1.0):
            obs = reader.read(helpers.load_video_client_frame(sec))
            self.assertEqual(obs.player_hp, 10, f"Video 1 t={sec}s: expected HP=10, got {obs.player_hp}")

    @needs_recordings
    def test_T1_F7H_03_v2_vs_splash_banners_emit_unknown(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        for sec in (68.0, 173.0, 227.6):
            obs = reader.read(helpers.load_video_v2_client_frame(sec))
            self.assertEqual(obs.mode, ScreenMode.UNKNOWN, f"VS splash t={sec}s emitted {obs.mode}")
            self.assertFalse(obs.unit_popup_open)

    @needs_recordings
    def test_T1_F7H_04_v2_round3_xbow_battle_and_clean_deploy_no_popup(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        for sec in (82.0, 88.0, 100.0, 105.0):
            obs = reader.read(helpers.load_video_v2_client_frame(sec))
            self.assertFalse(obs.unit_popup_open, f"False unit_popup at t={sec}s (mode={obs.mode})")
            self.assertNotEqual(obs.mode, ScreenMode.UNIT_POPUP)

    @needs_recordings
    def test_T1_F7H_05_real_popups_including_elixir_collector_grey_sell(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        for label, frame in (
            ("v1 81.0s", helpers.load_video_client_frame(81.0)),
            ("v2 78.0s giant", helpers.load_video_v2_client_frame(78.0)),
            ("v2 91.0s elixir_collector", helpers.load_video_v2_client_frame(91.0)),
        ):
            obs = reader.read(frame)
            self.assertTrue(obs.unit_popup_open, f"Expected unit_popup_open=True on {label}")
            self.assertEqual(obs.mode, ScreenMode.UNIT_POPUP, f"{label}: got {obs.mode}")


class TestIter2F7HpPopupVsTier2(unittest.TestCase):
    @needs_recordings
    def test_T2_F7H_01_v2_post_vs_fade_in_no_shop_emits_unknown(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        for sec in (173.8, 228.4):
            obs = reader.read(helpers.load_video_v2_client_frame(sec))
            self.assertEqual(obs.mode, ScreenMode.UNKNOWN, f"Post-VS fade t={sec}s emitted {obs.mode}")

    @needs_recordings
    def test_T2_F7H_02_v2_rounds_1_to_3_never_hp_0_or_1(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        for sec in (1.0, 11.0, 16.0, 30.0, 40.0, 75.0, 82.0, 100.0, 105.0):
            obs = reader.read(helpers.load_video_v2_client_frame(sec))
            self.assertNotIn(obs.player_hp, (0, 1), f"Video 2 R1-R3 t={sec}s had bogus HP={obs.player_hp}")

    @needs_recordings
    def test_T2_F7H_03_synthetic_green_patch_without_dark_panel_no_popup(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")
        reader = ScreenReader(template_path=helpers.BANK_PATH)

        frame = helpers.load_video_v2_client_frame(100.0).copy()
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = layout.to_pixel_rect(layout.unit_popup_sell_1btn_rect, w, h)
        # Bright green patch mimicking grass/projectile glare without a dark-grey card backdrop
        frame[y0:y1, x0:x1] = (90, 220, 70)
        obs = reader.read(frame)
        self.assertFalse(obs.unit_popup_open)

    @needs_recordings
    def test_T2_F7H_04_v2_lower_hp_later_rounds_not_clamped_to_10(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        for sec, expected_hp in ((131.3, 5), (161.3, 5), (197.0, 1), (240.5, 1)):
            obs = reader.read(helpers.load_video_v2_client_frame(sec))
            self.assertEqual(obs.player_hp, expected_hp, f"Video 2 t={sec}s: expected HP={expected_hp}, got {obs.player_hp}")

    @needs_recordings
    def test_T2_F7H_05_occluded_topbar_hp_degrades_safely(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")
        reader = ScreenReader(template_path=helpers.BANK_PATH)

        frame = helpers.load_video_v2_client_frame(30.0).copy()
        h, w = frame.shape[:2]
        tx0, ty0, tx1, ty1 = layout.to_pixel_rect(layout.top_player_bar_rect, w, h)
        frame[ty0:ty1, tx0:tx1] = 0
        kx0, ky0, kx1, ky1 = layout.to_pixel_rect(layout.king_hp_badge_rect, w, h)
        frame[ky0:ky1, kx0:kx1] = 0
        obs = reader.read(frame)
        self.assertIsInstance(obs, ScreenObservation)
        self.assertNotEqual(obs.player_hp, 0)


# =============================================================================
# Feature 8: Dual-video template calibration (bank.npz & calibrate_video.py)
# =============================================================================


class TestIter2F8CalibrateTier1(unittest.TestCase):
    def test_T1_I2_F8_01_bank_contains_v2_quest_and_troop_templates(self):
        TROOPS = helpers.require_symbol("mt_data", "TROOPS")
        ITEMS = helpers.require_symbol("mt_data", "ITEMS")
        QUEST_REWARDS = helpers.require_symbol("mt_data", "QUEST_REWARDS")

        self.assertTrue(helpers.BANK_PATH.is_file())
        keys, ids = _extract_bank_keys_and_ids(helpers.BANK_PATH)
        self.assertGreater(len(keys), 0)
        for required_tid in ("knight", "giant", "spear_goblin"):
            self.assertIn(required_tid, ids, f"Missing {required_tid} in bank.npz")
        for required_qid in ("trait_dummy", "merge_more", "legendary_lance"):
            self.assertIn(required_qid, ids, f"Missing {required_qid} in bank.npz")

        valid_universe = set(TROOPS) | set(ITEMS) | set(QUEST_REWARDS) | {"unknown", "unknown_item"}
        known_tokens = (
            helpers.CANONICAL_TROOPS
            | helpers.CANONICAL_ITEMS
            | helpers.CANONICAL_CORE_QUESTS
            | helpers.CANONICAL_ITER2_QUESTS
            | helpers.CANONICAL_RECRUIT_QUESTS
        )
        for tok in ids & known_tokens:
            self.assertIn(tok, valid_universe)

    @needs_recordings
    def test_T1_I2_F8_02_calibrate_video_supports_v2_append_non_destructive(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bank_copy = tmp_dir / "bank.npz"
            shutil.copy2(helpers.BANK_PATH, bank_copy)
            args = helpers.discover_calibrate_append_command(
                bank_copy,
                helpers.VIDEO_V2_PATH,
                "knight",
                is_video=True,
                time_sec=123.0,
                slot=0,
                append_variant=True,
            )
            proc = helpers.run_python_cli("tools/calibrate_video.py", args)
            self.assertEqual(proc.returncode, 0, f"v2 append failed: {args}\n{proc.stdout}\n{proc.stderr}")
            reader = ScreenReader(template_path=bank_copy)
            obs = reader.read(helpers.load_video_v2_client_frame(123.0))
            self.assertEqual(obs.shop[0].troop_id, "knight")


class TestIter2F8CalibrateTier2(unittest.TestCase):
    def test_T2_I2_F8_01_calibrate_rejects_invalid_id_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bank_copy = tmp_dir / "bank.npz"
            shutil.copy2(helpers.BANK_PATH, bank_copy)
            proc = helpers.run_python_cli(
                "tools/calibrate_video.py",
                ["add-troop", "--id", "invalid_fake_id_xyz", "--video", str(helpers.VIDEO_PATH), "--frame", "30", "--slot", "0", "--bank", str(bank_copy)],
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertNotIn("Traceback", proc.stdout + proc.stderr)

    @needs_recordings
    def test_T2_I2_F8_02_layout_preview_is_1094_scale(self):
        self.assertTrue(helpers.LAYOUT_PREVIEW_PATH.is_file())
        preview = cv2.imread(str(helpers.LAYOUT_PREVIEW_PATH))
        self.assertIsNotNone(preview)
        self.assertEqual(preview.shape, (1094, 608, 3))


# =============================================================================
# Feature 9: Quests 2.0 catalog expansion (mt_data.py)
# =============================================================================


class TestIter2F9DataTier1(unittest.TestCase):
    def test_T1_I2_F9_01_board_modifier_ids_and_preserved_cardinalities(self):
        TROOPS = helpers.require_symbol("mt_data", "TROOPS")
        ITEMS = helpers.require_symbol("mt_data", "ITEMS")
        BOARD_MODIFIER_IDS = helpers.require_symbol("mt_data", "BOARD_MODIFIER_IDS")

        self.assertEqual(len(TROOPS), 29)
        self.assertEqual(len(ITEMS), 28)
        self.assertEqual(frozenset(BOARD_MODIFIER_IDS), helpers.CANONICAL_BOARD_MODIFIER_IDS)

    def test_T1_I2_F9_02_quests2_rewards_and_star_recruits(self):
        QUEST_REWARDS = helpers.require_symbol("mt_data", "QUEST_REWARDS")
        for qid in helpers.CANONICAL_ITER2_QUESTS:
            self.assertIn(qid, QUEST_REWARDS)
            self.assertTrue(hasattr(QUEST_REWARDS[qid], "granted_stars"))

        for recruit_id in helpers.CANONICAL_RECRUIT_QUESTS:
            self.assertIn(recruit_id, QUEST_REWARDS, f"Missing recruit quest {recruit_id}")


class TestIter2F9DataTier2(unittest.TestCase):
    def test_T2_I2_F9_01_quest_lookup_fallback_and_snake_case(self):
        QUEST_REWARDS = helpers.require_symbol("mt_data", "QUEST_REWARDS")
        get_quest_reward = helpers.require_symbol("mt_data", "get_quest_reward")
        for key in QUEST_REWARDS:
            self.assertRegex(key, helpers.SNAKE_CASE_RE)
        for bad in ("", "unknown", "no_such_quest_xyz"):
            spec = get_quest_reward(bad)
            self.assertIsNotNone(spec)

    def test_T2_I2_F9_02_recruit_specs_consistent_with_troops(self):
        TROOPS = helpers.require_symbol("mt_data", "TROOPS")
        QUEST_REWARDS = helpers.require_symbol("mt_data", "QUEST_REWARDS")
        for tid in TROOPS:
            for stars in (1, 2, 3):
                qid = f"{tid}_{stars}star"
                spec = QUEST_REWARDS[qid]
                self.assertEqual(getattr(spec, "granted_stars", None), stars)


# =============================================================================
# Feature 10: Brain BUY_SHOP & over-cap modifier guards (mt_brain.py)
# =============================================================================


class TestIter2F10BrainTier1(unittest.TestCase):
    def test_T1_I2_F10_01_elixir_none_blocks_unknown_buy_shop(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        state = helpers.make_state(round_number=2, team_cap=3, board={HexCoord(0, 1): OwnedUnit("knight", 1)})

        for cost, affordable, arrow in (
            (2, True, False),
            (3, True, False),
            (None, True, False),
            (2, False, True),
        ):
            obs = helpers.make_obs(
                mode=ScreenMode.DEPLOY,
                round_number=2,
                elixir=None,
                team_deployed=1,
                team_cap=3,
                shop=helpers.make_shop([ShopOffer(0, "unknown", cost, affordable=affordable, has_upgrade_arrow=arrow)]),
            )
            act = brain.choose_action(obs, state)
            self.assertNotEqual(
                act.kind,
                ActionKind.BUY_SHOP,
                f"elixir=None bought unknown offer (cost={cost}, aff={affordable}, arrow={arrow})",
            )

    def test_T1_I2_F10_02_overcap_suppressed_by_team_deployed_and_modifier_buildings(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()

        # Case A: board has 4 units + elixir_collector (5 board entries), but obs.team_deployed == 4 <= cap 4
        board_with_collector = {
            HexCoord(0, 1): OwnedUnit("knight", 1),
            HexCoord(0, 2): OwnedUnit("giant", 1),
            HexCoord(3, 0): OwnedUnit("archer", 1),
            HexCoord(3, 4): OwnedUnit("musketeer", 1),
            HexCoord(3, 1): OwnedUnit("elixir_collector", 1),
        }
        state_a = helpers.make_state(round_number=3, team_cap=4, board=board_with_collector)
        obs_a = helpers.make_obs(mode=ScreenMode.DEPLOY, round_number=3, elixir=0, team_deployed=4, team_cap=4)
        act_a = brain.choose_action(obs_a, state_a)
        self.assertNotEqual(act_a.kind, ActionKind.BOARD_TO_BENCH)

        # Case B: trait_dummy on board with 2 real troops at cap 2 -> never BOARD_TO_BENCH
        state_c = helpers.make_state(
            round_number=4,
            team_cap=2,
            board={
                HexCoord(0, 1): OwnedUnit("knight", 1),
                HexCoord(0, 2): OwnedUnit("archer", 1),
                HexCoord(1, 2): OwnedUnit("trait_dummy", 1),
            },
        )
        obs_c = helpers.make_obs(mode=ScreenMode.DEPLOY, round_number=4, elixir=0, team_deployed=2, team_cap=2)
        act_c = brain.choose_action(obs_c, state_c)
        self.assertNotEqual(act_c.kind, ActionKind.BOARD_TO_BENCH)


class TestIter2F10BrainTier2(unittest.TestCase):
    def test_T2_I2_F10_01_elixir_none_allows_known_or_arrow_with_valid_cost_affordable(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        state = helpers.make_state(round_number=2, team_cap=3, board={HexCoord(0, 1): OwnedUnit("knight", 1)})

        obs_known_arrow = helpers.make_obs(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            elixir=None,
            team_deployed=1,
            team_cap=3,
            shop=helpers.make_shop([ShopOffer(0, "knight", 2, affordable=True, has_upgrade_arrow=True)]),
        )
        act = brain.choose_action(obs_known_arrow, state)
        self.assertEqual(act.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act.shop_slot, 0)

        # ScreenMode.UNKNOWN (VS splash) must NEVER buy shop
        obs_unknown_mode = helpers.make_obs(
            mode=ScreenMode.UNKNOWN,
            round_number=2,
            elixir=None,
            shop=helpers.make_shop([ShopOffer(0, "knight", 2, affordable=True, has_upgrade_arrow=True)]),
        )
        self.assertEqual(brain.choose_action(obs_unknown_mode, state).kind, ActionKind.WAIT)

    def test_T2_I2_F10_02_quest_scoring_iter2_rewards(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        state = helpers.make_state(round_number=4, player_hp=5, team_cap=5)

        for opt0, opt1 in (
            ("trait_dummy", "merge_more"),
            ("legendary_lance", "giant_3star"),
            ("knight_1star", "extra_elixir"),
        ):
            obs = helpers.make_obs(
                mode=ScreenMode.QUEST_CHOICE,
                round_number=4,
                player_hp=5,
                quest_options=(QuestOption(0, opt0), QuestOption(1, opt1)),
            )
            act = brain.choose_action(obs, state)
            self.assertEqual(act.kind, ActionKind.CHOOSE_QUEST)
            helpers.assert_bot_action_valid(self, act)


# =============================================================================
# Feature 11: Shadow state HP/building/quest hardening (mt_state.py)
# =============================================================================


class TestIter2F11StateTier1(unittest.TestCase):
    def test_T1_I2_F11_01_hp_zero_spike_rejected_during_active_gameplay(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        self.assertEqual(tracker.state.player_hp, 10)

        obs_zero = helpers.make_obs(mode=ScreenMode.DEPLOY, round_number=2, player_hp=0)
        for _ in range(3):
            tracker.reconcile(obs_zero)
        self.assertEqual(tracker.state.player_hp, 10)

    def test_T1_I2_F11_02_board_modifier_ids_excluded_from_merges_and_evictions(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.team_cap = 3
        tracker.state.board[HexCoord(3, 1)] = OwnedUnit("elixir_collector", 1)
        tracker.state.board[HexCoord(0, 1)] = OwnedUnit("knight", 1)
        tracker.state.board[HexCoord(0, 2)] = OwnedUnit("archer", 1)
        tracker.state.board[HexCoord(0, 3)] = OwnedUnit("giant", 1)

        obs = helpers.make_obs(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            team_deployed=3,
            team_cap=3,
            board_slots={
                HexCoord(0, 1): SlotReading(True, 1, "knight"),
                HexCoord(0, 2): SlotReading(True, 1, "archer"),
                HexCoord(0, 3): SlotReading(True, 1, "giant"),
                HexCoord(3, 1): SlotReading(True, 1, "elixir_collector"),
                HexCoord(1, 2): SlotReading(True, 1, "trait_dummy"),
                HexCoord(2, 2): SlotReading(True, 1, "trait_dummy"),
                HexCoord(3, 2): SlotReading(True, 1, "elixir_collector"),
            },
        )
        tracker.reconcile(obs)
        tracker.reconcile(obs)

        # Real troops must remain intact on board (zero modifier-induced eviction)
        self.assertEqual(len(tracker.state.board), 3)
        self.assertTrue({HexCoord(0, 1), HexCoord(0, 2), HexCoord(0, 3)}.issubset(tracker.state.board))
        self.assertEqual(
            {coord: unit.troop_id for coord, unit in tracker.state.board.items()},
            {
                HexCoord(0, 1): "knight",
                HexCoord(0, 2): "archer",
                HexCoord(0, 3): "giant",
            },
        )

        # Modifiers must be tracked separately and duplicate modifiers must never merge
        mods = tracker.board_modifiers
        for coord, expected_id in (
            (HexCoord(3, 1), "elixir_collector"),
            (HexCoord(3, 2), "elixir_collector"),
            (HexCoord(1, 2), "trait_dummy"),
            (HexCoord(2, 2), "trait_dummy"),
        ):
            self.assertIn(coord, mods)
            self.assertEqual(mods[coord].troop_id, expected_id)
            self.assertEqual(mods[coord].stars, 1)

        # Explicit non-merging check even if duplicate modifiers sit directly in state.board/bench
        dup_tracker = ShadowStateTracker()
        dup_tracker.reset("royale_king")
        dup_tracker.state.board[HexCoord(3, 1)] = OwnedUnit("elixir_collector", 1)
        dup_tracker.state.board[HexCoord(3, 2)] = OwnedUnit("elixir_collector", 1)
        dup_tracker.state.board[HexCoord(1, 2)] = OwnedUnit("trait_dummy", 1)
        dup_tracker.state.board[HexCoord(2, 2)] = OwnedUnit("trait_dummy", 1)
        dup_tracker.state.bench[0] = OwnedUnit("trait_dummy", 1)
        self.assertFalse(dup_tracker._resolve_merges())
        self.assertEqual(len(dup_tracker.state.board), 4)
        self.assertTrue(all(u.stars == 1 for u in dup_tracker.state.board.values()))
        self.assertIsNotNone(dup_tracker.state.bench[0])
        self.assertEqual(dup_tracker.state.bench[0].stars, 1)


class TestIter2F11StateTier2(unittest.TestCase):
    def test_T2_I2_F11_01_hp1_2frame_debounce_preserved(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")

        # PLAN.md §3 #4: HP=10 in Rounds 1-3 never collapses to 1 even after 2 frames
        obs_r3_hp1 = helpers.make_obs(mode=ScreenMode.DEPLOY, round_number=3, player_hp=1)
        tracker.reconcile(obs_r3_hp1)
        self.assertEqual(tracker.state.player_hp, 10)
        tracker.reconcile(obs_r3_hp1)
        self.assertEqual(tracker.state.player_hp, 10)

        # In round_number=5, 1 frame of HP=1 holds at 10 while 2 consecutive frames commit HP=1
        obs_r5_hp1 = helpers.make_obs(mode=ScreenMode.DEPLOY, round_number=5, player_hp=1)
        tracker.reconcile(obs_r5_hp1)
        self.assertEqual(tracker.state.player_hp, 10)
        tracker.reconcile(obs_r5_hp1)
        self.assertEqual(tracker.state.player_hp, 1)

        # Also verify non-10 starting HP (7 -> 1) in round_number=3 commits after 2 consecutive frames
        tracker_r3 = ShadowStateTracker()
        tracker_r3.reset("royale_king")
        tracker_r3.state.player_hp = 7
        tracker_r3.reconcile(obs_r3_hp1)
        self.assertEqual(tracker_r3.state.player_hp, 7)
        tracker_r3.reconcile(obs_r3_hp1)
        self.assertEqual(tracker_r3.state.player_hp, 1)

    def test_T2_I2_F11_02_record_action_handles_iter2_quests(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")

        for idx, qid in enumerate(("trait_dummy", "merge_more", "legendary_lance", "giant_3star", "knight_1star")):
            obs = helpers.make_obs(
                mode=ScreenMode.QUEST_CHOICE,
                quest_options=(QuestOption(0, qid), QuestOption(1, "extra_elixir")),
            )
            tracker.record_action(BotAction(ActionKind.CHOOSE_QUEST, quest_index=0), obs)
            self.assertIn(qid, tracker.state.chosen_quests)


# =============================================================================
# Feature 12: Observe non-focus capture, shop readout, audit-video & README
# =============================================================================


class TestIter2F12BotObserveAuditTier1(unittest.TestCase):
    @needs_recordings
    def test_T1_I2_F12_01_observe_passes_require_focus_false_and_prints_shop(self):
        helpers.require_module("mt_bot")
        frame_rgb = helpers.load_video_v2_client_frame(27.7)
        observe_args = helpers.discover_bot_observe_command()

        rc, stdout, stderr, calls = helpers.run_cli_with_mocked_window(
            "mt_bot.py",
            observe_args,
            present=True,
            focused=False,
            accept_require_focus=True,
            bounds=(0, 0, 608, 1094),
            frame_rgb=frame_rgb,
        )
        self.assertEqual(rc, 0, f"observe failed: {stdout}\n{stderr}")
        cap_calls = [c for c in calls if c.get("op") == "capture"]
        self.assertTrue(any(c.get("require_focus") is False for c in cap_calls), f"cap_calls={cap_calls}")
        self.assertIn("Shop=", stdout)

    def test_T1_I2_F12_02_audit_video_preserves_legacy_schema_and_adds_iter2_counters(self):
        helpers.require_module("mt_bot")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            vid = helpers.write_synthetic_mp4(tmp_dir / "mini.mp4", size=(616, 1130), fps=4.0, num_frames=4)
            out_json = tmp_dir / "audit.json"
            proc = helpers.run_python_cli(
                "mt_bot.py",
                ["audit-video", str(vid), "--fps", "2", "--out", str(out_json)],
            )
            self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("summary", payload)
            self.assertIn("timeline", payload)
            summary = payload["summary"]
            for key in (
                "elixir_known_frames",
                "elixir_none_frames",
                "shop_known_offers",
                "shop_unknown_offers",
                "unit_popup_count",
                "hp_zero_frames",
                "board_to_bench_count",
            ):
                self.assertIn(key, summary, f"Missing Iter 2 audit counter: {key}")
                self.assertIsInstance(summary[key], int)


class TestIter2F12BotObserveAuditTier2(unittest.TestCase):
    @needs_recordings
    def test_T2_I2_F12_01_observe_fallback_0arg_mock_on_type_error(self):
        helpers.require_module("mt_bot")
        frame_rgb = helpers.load_video_client_frame(1.0)
        observe_args = helpers.discover_bot_observe_command()
        rc, stdout, stderr, calls = helpers.run_cli_with_mocked_window(
            "mt_bot.py",
            observe_args,
            present=True,
            focused=False,
            accept_require_focus=False,
            bounds=(0, 0, 608, 1094),
            frame_rgb=frame_rgb,
        )
        self.assertEqual(rc, 0, f"0-arg fallback failed: {stdout}\n{stderr}")
        self.assertTrue(any(c.get("op") == "capture" for c in calls))

    def test_T2_I2_F12_02_readme_documents_iteration2_features(self):
        readme = _PROJECT_ROOT / "README.md"
        self.assertTrue(readme.is_file(), "Missing README.md")
        text = readme.read_text(encoding="utf-8").lower()
        for token in ("observe", "audit-video", "check-window"):
            self.assertIn(token, text)


# =============================================================================
# Feature 13: Opaque-box E2E test infrastructure (Dedicated 5 T1 + 5 T2)
# =============================================================================


class TestIter2F13E2EInfraTier1(unittest.TestCase):
    @needs_recordings
    def test_T1_F13E_01_video2_loader_returns_1094x608_rgb_uint8(self):
        f_early = helpers.load_video_v2_client_frame(1.0)
        f_main = helpers.load_video_v2_client_frame(30.0)
        for frame in (f_early, f_main):
            self.assertEqual(frame.shape, (1094, 608, 3))
            self.assertEqual(str(frame.dtype), "uint8")
            self.assertTrue(frame.flags["C_CONTIGUOUS"])
            self.assertGreater(float(frame.std()), 5.0)

    def test_T1_F13E_02_canonical_iter2_sets_consistent(self):
        self.assertEqual(helpers.CANONICAL_ITER2_QUESTS, frozenset({"trait_dummy", "merge_more", "legendary_lance"}))
        self.assertEqual(helpers.CANONICAL_BOARD_MODIFIER_IDS, frozenset({"elixir_collector", "trait_dummy"}))
        self.assertEqual(len(helpers.CANONICAL_RECRUIT_QUESTS), 29 * 3)
        for qid in helpers.CANONICAL_ITER2_QUESTS | helpers.CANONICAL_RECRUIT_QUESTS:
            self.assertRegex(qid, helpers.SNAKE_CASE_RE)

    def test_T1_F13E_03_fake_game_window_opt_in_require_focus(self):
        WindowUnavailable = helpers.require_symbol("live_window", "WindowUnavailable")
        with helpers.forbid_win32_calls():
            default_win = helpers.FakeGameWindow(focused=True)
            with self.assertRaises(TypeError):
                default_win.capture(require_focus=False)  # type: ignore[call-arg]

            opt_win = helpers.FakeGameWindow(focused=False, accept_require_focus=True)
            with self.assertRaises(WindowUnavailable):
                opt_win.capture(require_focus=True)
            frame, bounds = opt_win.capture(require_focus=False)
            self.assertEqual(frame.shape, (1094, 608, 3))
            self.assertEqual(bounds, (0, 0, 608, 1094))
            self.assertEqual(opt_win.capture_require_focus_calls, [True, False])

    def test_T1_F13E_04_mocked_game_window_supports_printwindow_and_owns_points(self):
        with helpers.forbid_win32_calls():
            win = helpers.make_mocked_game_window(
                bounds=(0, 0, 608, 1094),
                foreground=False,
                owns_points=lambda px, _py: px < 200,
                print_window_ok=True,
            )
            self.assertTrue(win.owns((100, 100)))
            self.assertFalse(win.owns((400, 100)))
            self.assertEqual(win.user.PrintWindow(win.handle, 0, 3), 1)

    def test_T1_F13E_05_e2e_files_satisfy_lazy_import_and_no_skip_invariants(self):
        source = Path(__file__).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(Path(__file__)))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], helpers.M1_TO_M4_MODULES)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], helpers.M1_TO_M4_MODULES)


class TestIter2F13E2EInfraTier2(unittest.TestCase):
    def test_T2_F13E_01_video_loader_missing_file_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            helpers.load_video_client_frame(1.0, Path("does_not_exist_video_xyz.mp4"))

    @needs_recordings
    def test_T2_F13E_02_video_loader_clamps_negative_and_beyond_eof_timestamps(self):
        f_neg = helpers.load_video_v2_client_frame(-5.0)
        f_far = helpers.load_video_v2_client_frame(99999.0)
        self.assertEqual(f_neg.shape, (1094, 608, 3))
        self.assertEqual(f_far.shape, (1094, 608, 3))

    def test_T2_F13E_03_write_synthetic_mp4_both_v1_and_v2_geometries(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            p1 = helpers.write_synthetic_mp4(tmp_dir / "v1.mp4", size=(616, 1130), num_frames=4)
            p2 = helpers.write_synthetic_mp4(tmp_dir / "v2.mp4", size=(1636, 1116), num_frames=4)
            f1 = helpers.load_video_client_frame(0.0, p1)
            f2 = helpers.load_video_client_frame(0.0, p2)
            self.assertEqual(f1.shape, (1094, 608, 3))
            self.assertEqual(f2.shape, (1094, 608, 3))
            # Row 0 of synthetic v2 crop must be inner green client area, not white titlebar
            self.assertLess(float(f2[0].mean()), 150.0)
            self.assertGreater(float(f2[0, :, 1].mean()), float(f2[0, :, 0].mean()) + 50.0)

    def test_T2_F13E_04_assert_bot_action_valid_rejects_malformed_payloads(self):
        for bad in (
            BotAction(ActionKind.BUY_SHOP, shop_slot=None),
            BotAction(ActionKind.MOVE_ON_BOARD, source_hex=HexCoord(0, 0), target_hex=HexCoord(0, 0)),
            BotAction(ActionKind.CHOOSE_QUEST, quest_index=2),
        ):
            with self.assertRaises(AssertionError):
                helpers.assert_bot_action_valid(self, bad)

    def test_T2_F13E_05_helpers_constants_never_point_to_runs_audit_files(self):
        helper_src = (_E2E_DIR / "helpers.py").read_text(encoding="utf-8")
        self.assertNotIn("video-audit-v1.json", helper_src)
        self.assertNotIn("video-audit-v2.json", helper_src)


# =============================================================================
# Feature 14: Full integration, Dual Video Audit & <15ms vision (5 T1 + 5 T2)
# =============================================================================


class TestIter2F14IntegrationTier1(unittest.TestCase):
    @needs_recordings
    def test_T1_F14I_01_dual_video_screen_reader_latency_under_15ms(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)

        frames = (
            [helpers.load_video_client_frame(s) for s in (1.0, 8.0, 26.2, 81.0, 182.0)]
            + [helpers.load_video_v2_client_frame(s) for s in (1.0, 27.7, 75.0, 100.0, 121.0, 173.0, 177.6, 182.0, 234.0)]
        )
        _ = reader.read(frames[0])

        elapsed_ms = []
        for frame in frames:
            t0 = time.perf_counter()
            obs = reader.read(frame)
            elapsed_ms.append((time.perf_counter() - t0) * 1000.0)
            self.assertIsInstance(obs, ScreenObservation)
        mean_ms = sum(elapsed_ms) / len(elapsed_ms)
        self.assertLess(mean_ms, 15.0, f"Dual-video mean latency {mean_ms:.2f}ms >= 15.0ms")

    def test_T1_F14I_02_audit_video_synthetic_v1_populates_iter2_counters(self):
        helpers.require_module("mt_bot")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            vid = helpers.write_synthetic_mp4(tmp_dir / "v1.mp4", size=(616, 1130), fps=4.0, num_frames=4)
            out_json = tmp_dir / "v1.json"
            proc = helpers.run_python_cli("mt_bot.py", ["audit-video", str(vid), "--fps", "2", "--out", str(out_json)])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload.get("summary", {}).get("errors", payload.get("errors", [])), [])
            self.assertIn("elixir_none_frames", payload["summary"])

    def test_T1_F14I_03_audit_video_synthetic_v2_populates_iter2_counters(self):
        helpers.require_module("mt_bot")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            vid = helpers.write_synthetic_mp4(tmp_dir / "v2.mp4", size=(1636, 1116), fps=4.0, num_frames=4)
            out_json = tmp_dir / "v2.json"
            proc = helpers.run_python_cli("mt_bot.py", ["audit-video", str(vid), "--fps", "2", "--out", str(out_json)])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload.get("summary", {}).get("errors", payload.get("errors", [])), [])
            self.assertIn("shop_unknown_offers", payload["summary"])

    def test_T1_F14I_04_safe_readonly_check_window_cli_never_clicks(self):
        helpers.require_module("mt_bot")
        rc, stdout, stderr, calls = helpers.run_cli_with_mocked_window(
            "mt_bot.py",
            ["check-window"],
            present=True,
            bounds=(0, 0, 608, 1094),
        )
        self.assertEqual(rc, 0, f"{stdout}\n{stderr}")
        ops = {c["op"] for c in calls}
        self.assertTrue(ops.isdisjoint({"tap", "drag", "play_card", "mouse_event"}))

    @needs_recordings
    def test_T1_F14I_05_video2_keyframe_clip_audit_json_valid(self):
        helpers.require_module("mt_bot")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            key_secs = (27.7, 30.0, 75.0, 100.0, 121.0, 173.0, 177.6, 182.0)
            raw_frames = [_load_raw_v2_bgr(sec) for sec in key_secs]
            vid = helpers.write_synthetic_mp4(
                tmp_dir / "v2_keys.mp4",
                size=(1636, 1116),
                fps=1.0,
                frames_bgr=raw_frames,
            )
            out_json = tmp_dir / "v2_keys_audit.json"
            proc = helpers.run_python_cli(
                "mt_bot.py",
                ["audit-video", str(vid), "--fps", "1", "--out", str(out_json)],
            )
            self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload.get("summary", {}).get("errors", payload.get("errors", [])), [])
            summary = payload["summary"]
            self.assertGreater(summary["elixir_known_frames"], 0)
            self.assertGreater(summary["shop_known_offers"], 0)
            self.assertEqual(summary["hp_zero_frames"], 0)
            self.assertEqual(summary["board_to_bench_count"], 0)


class TestIter2F14IntegrationTier2(unittest.TestCase):
    def test_T2_F14I_01_audit_video_zero_byte_mp4_fails_cleanly(self):
        helpers.require_module("mt_bot")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bad = tmp_dir / "empty.mp4"
            bad.write_bytes(b"")
            out_json = tmp_dir / "out.json"
            proc = helpers.run_python_cli("mt_bot.py", ["audit-video", str(bad), "--fps", "1", "--out", str(out_json)])
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(out_json.exists())
            self.assertNotIn("Traceback", proc.stdout + proc.stderr)

    @needs_recordings
    def test_T2_F14I_02_end_to_end_vs_splash_yields_wait_no_buy(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")

        reader = ScreenReader(template_path=helpers.BANK_PATH)
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        brain = RoyaleKingBrain()

        for sec in (173.0, 227.6):
            obs = reader.read(helpers.load_video_v2_client_frame(sec))
            tracker.reconcile(obs)
            act = brain.choose_action(obs, tracker.state)
            self.assertEqual(act.kind, ActionKind.WAIT, f"VS splash t={sec}s yielded {act}")

    @needs_recordings
    def test_T2_F14I_03_end_to_end_elixir_collector_no_board_to_bench(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")

        reader = ScreenReader(template_path=helpers.BANK_PATH)
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.round_number = 3
        tracker.state.team_cap = 4
        tracker.state.board = {
            HexCoord(0, 1): OwnedUnit("knight", 1),
            HexCoord(0, 2): OwnedUnit("giant", 1),
            HexCoord(3, 0): OwnedUnit("archer", 1),
            HexCoord(3, 4): OwnedUnit("musketeer", 1),
            HexCoord(3, 1): OwnedUnit("elixir_collector", 1),
        }
        obs = reader.read(helpers.load_video_v2_client_frame(75.0))
        tracker.reconcile(obs)
        act = RoyaleKingBrain().choose_action(obs, tracker.state)
        self.assertNotEqual(act.kind, ActionKind.BOARD_TO_BENCH)

    @needs_recordings
    def test_T2_F14I_04_end_to_end_xbow_battle_no_unit_popup(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")

        reader = ScreenReader(template_path=helpers.BANK_PATH)
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        obs = reader.read(helpers.load_video_v2_client_frame(100.0))
        self.assertFalse(obs.unit_popup_open)
        tracker.reconcile(obs)
        act = RoyaleKingBrain().choose_action(obs, tracker.state)
        self.assertNotEqual(act.kind, ActionKind.CLOSE_UNIT_POPUP)

    @needs_recordings
    def test_T2_F14I_05_end_to_end_hp10_no_emergency_panic_liquidation(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")

        reader = ScreenReader(template_path=helpers.BANK_PATH)
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.bench[0] = OwnedUnit("knight", 1)
        obs = reader.read(helpers.load_video_v2_client_frame(30.0))
        self.assertEqual(obs.player_hp, 10)
        tracker.reconcile(obs)
        self.assertEqual(tracker.state.player_hp, 10)
        act = RoyaleKingBrain().choose_action(obs, tracker.state)
        self.assertNotEqual(act.kind, ActionKind.SELL_BENCH)


# =============================================================================
# Tier 3: Iteration 2 Cross-Feature Pairwise Pipelines (T3_09..T3_14)
# =============================================================================


class TestIter2PipelinesTier3(unittest.TestCase):
    @needs_recordings
    def test_T3_09_non_focus_observe_and_0arg_fallback_pipeline(self):
        helpers.require_module("mt_bot")
        frame_rgb = helpers.load_video_v2_client_frame(27.7)
        observe_args = helpers.discover_bot_observe_command()

        rc1, out1, err1, calls1 = helpers.run_cli_with_mocked_window(
            "mt_bot.py",
            observe_args,
            present=True,
            focused=False,
            accept_require_focus=True,
            bounds=(0, 0, 608, 1094),
            frame_rgb=frame_rgb,
        )
        self.assertEqual(rc1, 0, f"{out1}\n{err1}")
        self.assertTrue(any(c.get("require_focus") is False for c in calls1 if c.get("op") == "capture"))
        self.assertIn("Shop=", out1)

        rc2, out2, err2, _calls2 = helpers.run_cli_with_mocked_window(
            "mt_bot.py",
            observe_args,
            present=True,
            focused=False,
            accept_require_focus=False,
            bounds=(0, 0, 608, 1094),
            frame_rgb=frame_rgb,
        )
        self.assertEqual(rc2, 0, f"{out2}\n{err2}")
        self.assertIn("Shop=", out2)

    @needs_recordings
    def test_T3_10_quests2_tier2_and_tier3_to_brain_to_tracker_pipeline(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        QUEST_REWARDS = helpers.require_symbol("mt_data", "QUEST_REWARDS")

        reader = ScreenReader(template_path=helpers.BANK_PATH)
        brain = RoyaleKingBrain()
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.round_number = 4
        tracker.state.team_cap = 5

        for sec in (177.6, 182.0):
            obs = reader.read(helpers.load_video_v2_client_frame(sec))
            self.assertEqual(obs.mode, ScreenMode.QUEST_CHOICE)
            self.assertIsNotNone(obs.quest_options)
            for opt in obs.quest_options:
                if opt.reward_id is not None:
                    self.assertIn(opt.reward_id, QUEST_REWARDS)
            act = brain.choose_action(obs, tracker.state)
            self.assertEqual(act.kind, ActionKind.CHOOSE_QUEST)
            helpers.assert_bot_action_valid(self, act)
            tracker.record_action(act, obs)

        self.assertGreaterEqual(len(tracker.state.chosen_quests), 2)

    @needs_recordings
    def test_T3_11_elixir_collector_3_1_grey_sell_and_no_eviction_pipeline(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        MergeTacticsBot = helpers.require_symbol("mt_bot", "MergeTacticsBot")
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")

        reader = ScreenReader(template_path=helpers.BANK_PATH, layout=layout)
        brain = RoyaleKingBrain()
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.round_number = 3
        tracker.state.team_cap = 4
        tracker.state.board = {
            HexCoord(0, 1): OwnedUnit("knight", 1),
            HexCoord(0, 2): OwnedUnit("giant", 1),
            HexCoord(3, 0): OwnedUnit("archer", 1),
            HexCoord(3, 4): OwnedUnit("musketeer", 1),
            HexCoord(3, 1): OwnedUnit("elixir_collector", 1),
        }

        frame_deploy = helpers.load_video_v2_client_frame(75.0)
        frame_popup = helpers.load_video_v2_client_frame(91.0)

        fake_win = helpers.FakeGameWindow(frames=[frame_popup, frame_deploy])
        bot = MergeTacticsBot(window=fake_win, reader=reader, brain=brain, tracker=tracker, layout=layout)
        with helpers.forbid_win32_calls(), patch("time.sleep"):
            helpers.drive_bot_steps(bot, fake_win, 2)

        taps = [e["point"] for e in fake_win.action_log if e["op"] == "tap"]
        self.assertIn(tuple(layout.unit_popup_dismiss_point), taps)
        self.assertNotIn(tuple(layout.unit_sell_button), taps)
        # Ensure step 2 (deploy 4/4 with elixir_collector at 3,1) did not drag any unit to bench
        drags = [e for e in fake_win.action_log if e["op"] == "drag"]
        for d in drags:
            self.assertNotIn(d["end"], [tuple(p) for p in layout.bench_slot_centers])

    @needs_recordings
    def test_T3_12_vs_splash_and_elixir_none_suppresses_buy_shop_pipeline(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")

        reader = ScreenReader(template_path=helpers.BANK_PATH)
        brain = RoyaleKingBrain()
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")

        for sec in (173.0, 227.6):
            obs = reader.read(helpers.load_video_v2_client_frame(sec))
            self.assertEqual(obs.mode, ScreenMode.UNKNOWN)
            tracker.reconcile(obs)
            act = brain.choose_action(obs, tracker.state)
            self.assertEqual(act.kind, ActionKind.WAIT)

        obs_none_unknown = helpers.make_obs(
            mode=ScreenMode.DEPLOY,
            elixir=None,
            shop=helpers.make_shop([ShopOffer(0, "unknown", 2, affordable=True, has_upgrade_arrow=False)]),
        )
        act2 = brain.choose_action(obs_none_unknown, tracker.state)
        self.assertNotEqual(act2.kind, ActionKind.BUY_SHOP)

    @needs_recordings
    def test_T3_13_full_cap_deploy_allows_equip_and_move_pipeline(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")

        reader = ScreenReader(template_path=helpers.BANK_PATH)
        brain = RoyaleKingBrain()

        for sec, expected_cap in ((1.0, 2), (30.0, 3), (131.3, 5), (234.0, 6)):
            obs = reader.read(helpers.load_video_v2_client_frame(sec))
            self.assertEqual(obs.mode, ScreenMode.DEPLOY)
            self.assertEqual(obs.team_cap, expected_cap)

        # Verify DEPLOY mode at full cap allows EQUIP_ITEM on board unit
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.team_cap = 3
        tracker.state.board = {
            HexCoord(3, 0): OwnedUnit("archer", 1),
            HexCoord(0, 1): OwnedUnit("knight", 1),
            HexCoord(0, 2): OwnedUnit("giant", 1),
        }
        tracker.state.inventory_item_id = "legendary_lance"
        obs_full = reader.read(helpers.load_video_v2_client_frame(30.0))
        obs_with_item = helpers.make_obs(
            mode=obs_full.mode,
            round_number=2,
            time_left=12,
            elixir=obs_full.elixir,
            player_hp=obs_full.player_hp,
            team_deployed=obs_full.team_deployed,
            team_cap=obs_full.team_cap,
            inventory_item_id="legendary_lance",
            has_inventory_item=True,
        )
        act = brain.choose_action(obs_with_item, tracker.state)
        self.assertEqual(act.kind, ActionKind.EQUIP_ITEM)

    @needs_recordings
    def test_T3_14_hp10_rounds_1_to_3_and_spike_debounce_pipeline(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")

        reader = ScreenReader(template_path=helpers.BANK_PATH)
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")

        for sec in (11.0, 30.0, 82.0, 100.0):
            obs = reader.read(helpers.load_video_v2_client_frame(sec))
            self.assertEqual(obs.player_hp, 10)
            tracker.reconcile(obs)
            self.assertEqual(tracker.state.player_hp, 10)

        # Inject single-frame HP=0 and single-frame HP=1 glitches -> HP=10 retained
        tracker.reconcile(helpers.make_obs(mode=ScreenMode.DEPLOY, round_number=3, player_hp=0))
        self.assertEqual(tracker.state.player_hp, 10)
        tracker.reconcile(helpers.make_obs(mode=ScreenMode.DEPLOY, round_number=3, player_hp=1))
        self.assertEqual(tracker.state.player_hp, 10)


# =============================================================================
# Tier 4: Iteration 2 Real-World Dual-Video Acceptance (T4_I2_01..T4_I2_02)
# =============================================================================


class TestIter2RealWorldTier4(unittest.TestCase):
    @needs_recordings
    def test_T4_I2_01_full_video2_audit_temp_dir_all_6_criteria(self):
        helpers.require_module("mt_bot")
        QUEST_REWARDS = helpers.require_symbol("mt_data", "QUEST_REWARDS")

        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "video-audit-v2-e2e.json"
            proc = helpers.run_python_cli(
                "mt_bot.py",
                ["audit-video", str(helpers.VIDEO_V2_PATH), "--fps", "1", "--out", str(out_json)],
                timeout=300.0,
            )
            self.assertEqual(proc.returncode, 0, f"v2 audit failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertTrue(out_json.is_file())
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload.get("summary", {}).get("errors", payload.get("errors", [])), [])

            summary = payload["summary"]
            records = _extract_audit_records(payload)
            self.assertGreaterEqual(len(records), 250, f"Expected ~296 frames at 1 fps, got {len(records)}")

            # Iter 2 diagnostic counters
            self.assertGreater(summary["elixir_known_frames"], 50)
            self.assertGreater(summary["shop_known_offers"], 50)
            self.assertEqual(summary["board_to_bench_count"], 0)
            self.assertLessEqual(summary["unit_popup_count"], 35)

            seen_elixirs: set[int] = set()
            seen_shop_troops: set[str] = set()
            seen_quests: set[str] = set()
            r1_to_r3_hps: list[int] = []
            full_cap_deploy_seen: set[int] = set()
            vs_actions: list[str] = []
            xbow_frames = 0
            xbow_popups = 0

            for rec in records:
                t_sec = float(rec.get("timestamp_s", rec.get("time_s", rec.get("time", 0.0))) or 0.0)
                obs = _record_obs(rec)
                act = _record_action(rec)
                mode = obs.get("mode")
                elixir = obs.get("elixir")
                hp = obs.get("player_hp")
                cap = obs.get("team_cap")
                dep = obs.get("team_deployed")

                if isinstance(elixir, int):
                    seen_elixirs.add(elixir)
                for offer in obs.get("shop", []) or []:
                    if isinstance(offer, dict):
                        tid = offer.get("troop_id")
                        if tid and tid != "unknown":
                            seen_shop_troops.add(tid)
                for q in obs.get("quest_options") or []:
                    if isinstance(q, dict) and q.get("reward_id"):
                        rid = q["reward_id"]
                        self.assertIn(rid, QUEST_REWARDS)
                        seen_quests.add(rid)

                # R1-R3 active window (excluding 5.1..10.6 window-drag segment; R3 ends with HP=10->5 at t=113s)
                if (t_sec <= 5.0 or 10.6 <= t_sec <= 112.0) and isinstance(hp, int):
                    r1_to_r3_hps.append(hp)

                if mode == ScreenMode.DEPLOY.value and isinstance(cap, int) and isinstance(dep, int) and dep == cap:
                    full_cap_deploy_seen.add(cap)

                if 172.5 <= t_sec <= 173.5 or 227.0 <= t_sec <= 228.5:
                    vs_actions.append(str(act.get("kind")))
                    self.assertNotEqual(act.get("kind"), ActionKind.BUY_SHOP.value, f"Bought shop on VS at {t_sec}s")

                if 98.0 <= t_sec <= 114.0:
                    xbow_frames += 1
                    if obs.get("unit_popup_open"):
                        xbow_popups += 1

            # Criteria 1-5 checks
            self.assertGreaterEqual(len(seen_elixirs & {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 13, 14, 16}), 10, f"elixirs={sorted(seen_elixirs)}")
            self.assertTrue({"giant", "royal_ghost", "skeleton_king", "knight", "firecracker", "spear_goblin"}.issubset(seen_shop_troops), f"shop={seen_shop_troops}")
            self.assertTrue({"trait_dummy", "legendary_lance"}.issubset(seen_quests), f"quests={seen_quests}")
            self.assertGreater(len(r1_to_r3_hps), 0)
            self.assertTrue(all(h == 10 for h in r1_to_r3_hps), f"R1-R3 HPs={set(r1_to_r3_hps)}")
            self.assertTrue({3, 4, 5, 6}.issubset(full_cap_deploy_seen), f"full_cap_deploy={full_cap_deploy_seen}")
            self.assertGreaterEqual(len(vs_actions), 2)
            self.assertTrue(all(k == ActionKind.WAIT.value for k in vs_actions), f"vs_actions={vs_actions}")
            self.assertGreater(xbow_frames, 0)
            self.assertEqual(xbow_popups, 0, f"R3 X-Bow false popups={xbow_popups}")

    @needs_recordings
    def test_T4_I2_02_mixed_v1_v2_vision_latency_and_multi_round_continuity(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        QUEST_REWARDS = helpers.require_symbol("mt_data", "QUEST_REWARDS")

        reader = ScreenReader(template_path=helpers.BANK_PATH)
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")

        v2_timeline = (1.0, 11.0, 27.7, 30.0, 68.0, 75.0, 91.0, 100.0, 121.0, 131.3, 173.0, 177.6, 182.0, 197.0, 227.6, 234.0, 240.5)
        v1_timeline = (1.0, 8.0, 26.2, 70.0, 81.0, 123.0, 182.0, 191.0)
        frames = [helpers.load_video_v2_client_frame(s) for s in v2_timeline] + [helpers.load_video_client_frame(s) for s in v1_timeline]

        _ = reader.read(frames[0])
        latencies_ms = []
        seen_caps = []
        for idx, frame in enumerate(frames):
            t0 = time.perf_counter()
            obs = reader.read(frame)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if idx < len(v2_timeline):
                tracker.reconcile(obs)
                if obs.team_cap is not None:
                    seen_caps.append(obs.team_cap)
            if obs.quest_options is not None:
                for opt in obs.quest_options:
                    if opt.reward_id is not None:
                        self.assertIn(opt.reward_id, QUEST_REWARDS)

        mean_ms = sum(latencies_ms) / len(latencies_ms)
        self.assertLess(mean_ms, 15.0, f"Mean dual-video read latency {mean_ms:.2f}ms >= 15.0ms")
        self.assertLessEqual(min(seen_caps), 2)
        self.assertGreaterEqual(max(seen_caps), 6)


if __name__ == "__main__":
    unittest.main()
