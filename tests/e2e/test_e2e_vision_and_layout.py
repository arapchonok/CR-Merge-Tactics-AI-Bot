"""E2E Tests for F3 (UILayout & crop), F4 (ScreenReader), F5 (calibrate_video) + Tier 3."""

from __future__ import annotations

import math
import re
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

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

from contracts import GRID_COLS, GRID_ROWS, HexCoord, ScreenMode, ScreenObservation  # noqa: E402
from tests.recordings import needs_recordings


def _run_calibrate_build(video_path: Path, bank_out: Path, preview_out: Path) -> tuple[int, str, str]:
    args = helpers.discover_calibrate_build_command(video_path, bank_out, preview_out)
    proc = helpers.run_python_cli("tools/calibrate_video.py", args)
    return proc.returncode, proc.stdout, proc.stderr


def _extract_bank_ids(bank_path: Path) -> set[str]:
    """Opaque-box extractor of string template IDs stored in bank.npz."""
    ids: set[str] = set()
    known_universe = (
        helpers.CANONICAL_TROOPS
        | helpers.CANONICAL_ITEMS
        | helpers.CANONICAL_CORE_QUESTS
        | helpers.CANONICAL_ITER2_QUESTS
        | helpers.CANONICAL_RECRUIT_QUESTS
        | helpers.CANONICAL_BOARD_MODIFIER_IDS
        | {"archers", "unknown", "unknown_item"}
    )
    with np.load(str(bank_path), allow_pickle=True) as data:
        for key in data.files:
            arr = data[key]
            for part in re.split(r"[:/|]", key):
                if part in known_universe:
                    ids.add(part)
            if arr.dtype.kind in {"U", "S", "O"}:
                for item in np.ravel(arr):
                    if isinstance(item, bytes):
                        item = item.decode("utf-8", errors="ignore")
                    if isinstance(item, str):
                        for part in re.split(r"[:/|,\s]+", item.strip()):
                            if part in known_universe:
                                ids.add(part)
    return ids


class TestF3LayoutTier1(unittest.TestCase):
    def test_T1_F3_01_crop_video_to_client_crops_616x1130(self):
        crop_const = helpers.require_symbol("mt_layout", "VIDEO_CLIENT_CROP")
        crop_fn = helpers.require_symbol("mt_layout", "crop_video_to_client")
        self.assertEqual(tuple(crop_const), (0, 36, 608, 1094))

        raw = np.zeros((1130, 616, 3), dtype=np.uint8)
        raw[:, :] = [255, 0, 0]  # sentinel border
        interior = np.full((1094, 608, 3), [10, 120, 200], dtype=np.uint8)
        raw[36:1130, 0:608] = interior

        cropped = crop_fn(raw)
        self.assertEqual(cropped.shape, (1094, 608, 3))
        self.assertTrue(np.array_equal(cropped, interior))

    def test_T1_F3_02_crop_video_to_client_noop_on_clean_608x1094_and_pads_1080(self):
        crop_fn = helpers.require_symbol("mt_layout", "crop_video_to_client")
        clean = np.full((1094, 608, 3), [42, 84, 126], dtype=np.uint8)
        out = crop_fn(clean)
        self.assertEqual(out.shape, (1094, 608, 3))
        self.assertTrue(np.array_equal(out, clean))

        legacy = np.zeros((1080, 608, 3), dtype=np.uint8)
        legacy[:540, :] = [10, 200, 30]
        legacy[540:, :] = [200, 40, 10]
        padded = crop_fn(legacy)
        self.assertEqual(padded.shape, (1094, 608, 3))
        self.assertTrue(np.array_equal(padded[:1080], legacy))

    def test_T1_F3_03_ui_layout_required_fields_normalized(self):
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")
        single_points = (
            "damage_close_button",
            "scouting_back_button",
            "unit_sell_button",
            "unit_unequip_button",
            "unit_popup_dismiss_point",
            "inventory_item_slot",
        )
        for name in single_points:
            pt = getattr(layout, name)
            self.assertEqual(len(pt), 2, f"{name} must be 2D NormPoint")
            self.assertTrue(0.0 < pt[0] < 1.0 and 0.0 < pt[1] < 1.0, f"{name}={pt} out of (0,1)")

        self.assertEqual(len(layout.quest_option_points), 2)
        self.assertEqual(len(layout.shop_slot_centers), 3)
        self.assertEqual(len(layout.bench_slot_centers), 5)
        for group_name in ("quest_option_points", "shop_slot_centers", "bench_slot_centers"):
            for pt in getattr(layout, group_name):
                self.assertEqual(len(pt), 2)
                self.assertTrue(0.0 < pt[0] < 1.0 and 0.0 < pt[1] < 1.0, f"{group_name} pt={pt}")

    def test_T1_F3_04_hex_center_covers_20_hexes_with_stagger_and_ordering(self):
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")
        pts = {}
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                pt = layout.hex_center(HexCoord(r, c))
                self.assertEqual(len(pt), 2)
                self.assertTrue(0.0 < pt[0] < 1.0 and 0.0 < pt[1] < 1.0)
                pts[(r, c)] = (float(pt[0]), float(pt[1]))

        self.assertEqual(len(set(pts.values())), 20)
        for c in range(GRID_COLS):
            for r in range(GRID_ROWS - 1):
                self.assertLess(pts[(r, c)][1], pts[(r + 1, c)][1])
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS - 1):
                self.assertLess(pts[(r, c)][0], pts[(r, c + 1)][0])
        self.assertNotAlmostEqual(pts[(0, 0)][0], pts[(1, 0)][0], places=3)

    def test_T1_F3_05_ui_region_vertical_and_horizontal_ordering(self):
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")
        self.assertLess(layout.damage_close_button[1], layout.hex_center(HexCoord(0, 0))[1])
        self.assertLess(layout.hex_center(HexCoord(0, 0))[1], layout.hex_center(HexCoord(3, 0))[1])
        self.assertLess(layout.hex_center(HexCoord(3, 0))[1], layout.bench_slot_centers[0][1])
        self.assertLess(layout.bench_slot_centers[0][1], layout.shop_slot_centers[0][1])

        self.assertLess(layout.quest_option_points[0][1], layout.quest_option_points[1][1])
        for i in range(4):
            self.assertLess(layout.bench_slot_centers[i][0], layout.bench_slot_centers[i + 1][0])
        for i in range(2):
            self.assertLess(layout.shop_slot_centers[i][0], layout.shop_slot_centers[i + 1][0])
        self.assertLess(layout.inventory_item_slot[0], 0.35)
        self.assertLess(layout.bench_slot_centers[0][1], layout.inventory_item_slot[1])
        self.assertLess(layout.inventory_item_slot[1], layout.shop_slot_centers[0][1])


class TestF3LayoutTier2(unittest.TestCase):
    def test_T2_F3_01_hex_coord_out_of_bounds_raises(self):
        for r, c in ((-1, 0), (4, 0), (0, -1), (0, 5), (99, 99)):
            with self.assertRaises(ValueError):
                HexCoord(r, c)

    def test_T2_F3_02_hex_center_valid_boundary_corners(self):
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")
        for r, c in ((0, 0), (0, 4), (3, 0), (3, 4)):
            pt = layout.hex_center(HexCoord(r, c))
            self.assertTrue(0.0 < pt[0] < 1.0 and 0.0 < pt[1] < 1.0)

    def test_T2_F3_03_crop_video_to_client_arbitrary_resolutions(self):
        crop_fn = helpers.require_symbol("mt_layout", "crop_video_to_client")
        for h, w in ((1280, 720), (2160, 1216)):
            frame = np.full((h, w, 3), 128, dtype=np.uint8)
            out = crop_fn(frame)
            self.assertEqual(out.ndim, 3)
            self.assertEqual(out.shape[2], 3)
            self.assertGreater(out.shape[0], 0)
            self.assertGreater(out.shape[1], 0)

    def test_T2_F3_04_pairwise_non_overlap_interactive_slots(self):
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")
        points: list[tuple[float, float]] = []
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                points.append(tuple(layout.hex_center(HexCoord(r, c))))
        points.extend(tuple(p) for p in layout.bench_slot_centers)
        points.extend(tuple(p) for p in layout.shop_slot_centers)
        points.append(tuple(layout.inventory_item_slot))

        min_dist = min(
            math.hypot(points[i][0] - points[j][0], points[i][1] - points[j][1])
            for i in range(len(points))
            for j in range(i + 1, len(points))
        )
        self.assertGreater(min_dist, 0.04)

    def test_T2_F3_05_unit_popup_buttons_distinct(self):
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")
        pts = [
            tuple(layout.unit_sell_button),
            tuple(layout.unit_unequip_button),
            tuple(layout.unit_popup_dismiss_point),
        ]
        for x, y in pts:
            self.assertTrue(0.0 < x < 1.0 and 0.0 < y < 1.0)
        self.assertEqual(len(set(pts)), 3)


class TestF4VisionTier1(unittest.TestCase):
    @needs_recordings
    def test_T1_F4_01_read_returns_valid_schema_and_under_15ms(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        self.assertTrue(helpers.BANK_PATH.is_file(), f"Missing calibrated bank: {helpers.BANK_PATH}")
        reader = ScreenReader(template_path=helpers.BANK_PATH)

        sample_secs = (1.0, 11.8, 25.0, 30.5, 39.0, 70.0, 81.0, 182.0, 205.0, 207.5)
        frames = [helpers.load_video_client_frame(sec) for sec in sample_secs]

        warm = reader.read(frames[0])
        self.assertIsInstance(warm, ScreenObservation)

        elapsed_ms: list[float] = []
        for frame in frames:
            t0 = time.perf_counter()
            obs = reader.read(frame)
            elapsed_ms.append((time.perf_counter() - t0) * 1000.0)
            self.assertIsInstance(obs, ScreenObservation)
            self.assertIsInstance(obs.mode, ScreenMode)
            self.assertEqual(len(obs.shop), 3)
            self.assertEqual(len(obs.bench_slots), 5)

        mean_ms = sum(elapsed_ms) / len(elapsed_ms)
        self.assertLess(mean_ms, 15.0, f"ScreenReader.read mean latency {mean_ms:.2f}ms >= 15ms")

    @needs_recordings
    def test_T1_F4_02_round1_deploy_frame_shop_elixir_cap(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        TROOPS = helpers.require_symbol("mt_data", "TROOPS")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        obs = reader.read(helpers.load_video_client_frame(26.2))

        self.assertEqual(obs.mode, ScreenMode.DEPLOY)
        self.assertIsInstance(obs.elixir, int)
        self.assertGreaterEqual(obs.elixir, 0)
        self.assertIsInstance(obs.team_cap, int)
        self.assertGreaterEqual(obs.team_cap, 2)
        for offer in obs.shop:
            if offer.troop_id is not None:
                self.assertTrue(offer.troop_id in TROOPS or offer.troop_id == "unknown")
            if offer.cost is not None:
                self.assertIn(offer.cost, (2, 3, 4, 5))

    @needs_recordings
    def test_T1_F4_03_quest1_and_quest2_modal_detection(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        QUEST_REWARDS = helpers.require_symbol("mt_data", "QUEST_REWARDS")
        reader = ScreenReader(template_path=helpers.BANK_PATH)

        for sec, expected_choices in (
            (8.0, {"steady_income", "extra_elixir"}),
            (182.0, {"random_recruit", "ace_emblem"}),
        ):
            obs = reader.read(helpers.load_video_client_frame(sec))
            self.assertEqual(obs.mode, ScreenMode.QUEST_CHOICE, f"Expected QUEST_CHOICE at {sec}s, got {obs.mode}")
            self.assertIsNotNone(obs.quest_options)
            self.assertEqual(len(obs.quest_options), 2)
            self.assertEqual([q.index for q in obs.quest_options], [0, 1])
            seen_ids = {q.reward_id for q in obs.quest_options if q.reward_id is not None}
            for rid in seen_ids:
                self.assertIn(rid, QUEST_REWARDS)
            self.assertTrue(bool(seen_ids & expected_choices), f"Expected overlap with {expected_choices}, got {seen_ids}")

    @needs_recordings
    def test_T1_F4_04_overlay_flags_damage_scouting_unit_popup(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)

        obs_dmg = reader.read(helpers.load_video_client_frame(25.0))
        self.assertTrue(obs_dmg.damage_panel_open)

        obs_scout = reader.read(helpers.load_video_client_frame(140.0))
        self.assertTrue(obs_scout.scouting_back_visible)
        self.assertEqual(obs_scout.mode, ScreenMode.SCOUTING)

        obs_popup = reader.read(helpers.load_video_client_frame(81.0))
        self.assertTrue(obs_popup.unit_popup_open)
        self.assertEqual(obs_popup.mode, ScreenMode.UNIT_POPUP)

    @needs_recordings
    def test_T1_F4_05_inventory_item_and_upgrade_arrow_detection(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)

        obs_jar = reader.read(helpers.load_video_client_frame(24.0))
        self.assertTrue(obs_jar.has_inventory_item)
        self.assertIn(obs_jar.inventory_item_id, {"lumberjacks_jar", "unknown_item"})

        obs_emblem = reader.read(helpers.load_video_client_frame(190.0))
        self.assertTrue(obs_emblem.has_inventory_item)
        self.assertEqual(obs_emblem.inventory_item_id, "ace_emblem")

        obs_upgrade = reader.read(helpers.load_video_client_frame(207.5))
        self.assertTrue(any(o.has_upgrade_arrow for o in obs_upgrade.shop))


class TestF4VisionTier2(unittest.TestCase):
    @needs_recordings
    def test_T2_F4_01_darkened_shop_cards_recognized_via_normalization(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)

        bright = helpers.load_video_client_frame(1.0)
        obs_bright = reader.read(bright)
        bright_ids = [o.troop_id for o in obs_bright.shop]

        dimmed = bright.copy()
        y0 = int(0.84 * dimmed.shape[0])
        dimmed[y0:, :, :] = np.clip(dimmed[y0:, :, :].astype(np.float32) * 0.38, 0, 255).astype(np.uint8)
        obs_dim = reader.read(dimmed)
        dim_ids = [o.troop_id for o in obs_dim.shop]

        for b_id, d_id in zip(bright_ids, dim_ids):
            if b_id is not None and b_id != "unknown":
                self.assertEqual(d_id, b_id)

        # Also ensure real darkened shop frame from video reads cleanly
        obs_video_dim = reader.read(helpers.load_video_client_frame(50.0))
        self.assertIsInstance(obs_video_dim, ScreenObservation)
        self.assertEqual(len(obs_video_dim.shop), 3)

    @needs_recordings
    def test_T2_F4_02_damage_panel_occlusion_still_detects_deploy_mode(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)

        obs = reader.read(helpers.load_video_client_frame(70.0))
        self.assertTrue(obs.damage_panel_open)
        self.assertEqual(obs.mode, ScreenMode.DEPLOY)

    @needs_recordings
    def test_T2_F4_03_unknown_unseen_card_and_item_fallback(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")
        reader = ScreenReader(template_path=helpers.BANK_PATH)

        frame = helpers.load_video_client_frame(1.0)
        h, w = frame.shape[:2]
        rng = np.random.default_rng(12345)

        # Occlude shop slot 0 portrait & inventory slot with unseen synthetic noise
        sx, sy = layout.shop_slot_centers[0]
        cx, cy = int(sx * w), int(sy * h)
        x0, x1 = max(0, cx - 45), min(w, cx + 45)
        y0, y1 = max(0, cy - 45), min(h, cy + 45)
        frame[y0:y1, x0:x1] = rng.integers(0, 255, size=(y1 - y0, x1 - x0, 3), dtype=np.uint8)

        ix, iy = layout.inventory_item_slot
        icx, icy = int(ix * w), int(iy * h)
        ix0, ix1 = max(0, icx - 24), min(w, icx + 24)
        iy0, iy1 = max(0, icy - 24), min(h, icy + 24)
        frame[iy0:iy1, ix0:ix1] = rng.integers(0, 255, size=(iy1 - iy0, ix1 - ix0, 3), dtype=np.uint8)

        obs = reader.read(frame)
        self.assertIsInstance(obs, ScreenObservation)
        self.assertIn(obs.shop[0].troop_id, {"unknown", None})
        self.assertIn(obs.inventory_item_id, {"unknown_item", "unknown", None})

    def test_T2_F4_04_blank_frame_and_missing_bank_graceful_degradation(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        blank = np.zeros((1094, 608, 3), dtype=np.uint8)

        for path in (None, Path("does_not_exist_bank_xyz.npz")):
            reader = ScreenReader(template_path=path)
            obs = reader.read(blank)
            self.assertIsInstance(obs, ScreenObservation)
            self.assertEqual(len(obs.shop), 3)
            self.assertEqual(len(obs.bench_slots), 5)

    @needs_recordings
    def test_T2_F4_05_non_contiguous_array_accepted(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)
        frame = helpers.load_video_client_frame(1.0)
        non_contig = np.asfortranarray(frame)
        self.assertFalse(non_contig.flags["C_CONTIGUOUS"])
        obs = reader.read(non_contig)
        self.assertIsInstance(obs, ScreenObservation)
        self.assertEqual(len(obs.shop), 3)


class TestF5CalibrateVideoTier1(unittest.TestCase):
    @needs_recordings
    def test_T1_F5_01_calibrate_generates_bank_and_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bank_out = tmp_dir / "bank.npz"
            preview_out = tmp_dir / "layout_preview.jpg"
            rc, stdout, stderr = _run_calibrate_build(helpers.VIDEO_PATH, bank_out, preview_out)
            self.assertEqual(rc, 0, f"calibrate_video failed:\n{stdout}\n{stderr}")
            self.assertTrue(bank_out.is_file(), f"Missing generated bank: {bank_out}")
            self.assertTrue(preview_out.is_file(), f"Missing generated preview: {preview_out}")

            with np.load(str(bank_out), allow_pickle=True) as data:
                self.assertGreater(len(data.files), 0)
            img = cv2.imread(str(preview_out))
            self.assertIsNotNone(img)
            self.assertGreater(img.shape[0], 100)
            self.assertGreater(img.shape[1], 100)

    def test_T1_F5_02_bank_template_ids_match_mt_data(self):
        TROOPS = helpers.require_symbol("mt_data", "TROOPS")
        ITEMS = helpers.require_symbol("mt_data", "ITEMS")
        QUEST_REWARDS = helpers.require_symbol("mt_data", "QUEST_REWARDS")
        BOARD_MODIFIER_IDS = helpers.require_symbol("mt_data", "BOARD_MODIFIER_IDS")
        BUILDING_MODIFIER_IDS = helpers.require_symbol("mt_data", "BUILDING_MODIFIER_IDS")
        self.assertTrue(helpers.BANK_PATH.is_file(), f"Missing calibrated bank: {helpers.BANK_PATH}")

        ids = _extract_bank_ids(helpers.BANK_PATH)
        self.assertGreater(len(ids), 0, "Could not extract any template IDs from bank.npz")
        self.assertNotIn("archers", ids)
        valid_ids = (
            set(TROOPS)
            | set(ITEMS)
            | set(QUEST_REWARDS)
            | set(BOARD_MODIFIER_IDS)
            | set(BUILDING_MODIFIER_IDS)
            | {"unknown", "unknown_item"}
        )
        for tid in ids:
            self.assertRegex(tid, helpers.SNAKE_CASE_RE)
            self.assertIn(tid, valid_ids, f"Bank template ID '{tid}' missing from mt_data")

    @needs_recordings
    def test_T1_F5_03_append_template_from_screenshot_preserves_prior(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        self.assertTrue(helpers.BANK_PATH.is_file(), f"Missing calibrated bank: {helpers.BANK_PATH}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bank_copy = tmp_dir / "bank.npz"
            shutil.copy2(helpers.BANK_PATH, bank_copy)
            before_ids = _extract_bank_ids(bank_copy)

            png_path = tmp_dir / "barbarian_shot.png"
            frame = helpers.load_video_client_frame(1.0)
            cv2.imwrite(str(png_path), frame[:, :, ::-1])

            args = helpers.discover_calibrate_append_command(bank_copy, png_path, "barbarian", is_video=False)
            proc = helpers.run_python_cli("tools/calibrate_video.py", args)
            self.assertEqual(proc.returncode, 0, f"Append CLI failed: {args}\n{proc.stdout}\n{proc.stderr}")

            after_ids = _extract_bank_ids(bank_copy)
            self.assertTrue(before_ids.issubset(after_ids), "Prior templates were lost after append")
            self.assertIn("barbarian", after_ids)
            reader = ScreenReader(template_path=bank_copy)
            self.assertIsInstance(reader.read(frame), ScreenObservation)

    @needs_recordings
    def test_T1_F5_04_append_template_from_second_video_non_destructive(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        self.assertTrue(helpers.BANK_PATH.is_file(), f"Missing calibrated bank: {helpers.BANK_PATH}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bank_copy = tmp_dir / "bank.npz"
            shutil.copy2(helpers.BANK_PATH, bank_copy)
            before_ids = _extract_bank_ids(bank_copy)

            vid_path = helpers.write_synthetic_mp4(tmp_dir / "extra.mp4", size=(616, 1130), fps=10.0, num_frames=10)
            args = helpers.discover_calibrate_append_command(
                bank_copy,
                vid_path,
                "executioner",
                is_video=True,
                time_sec=0.2,
            )
            proc = helpers.run_python_cli("tools/calibrate_video.py", args)
            self.assertEqual(proc.returncode, 0, f"Video append CLI failed: {args}\n{proc.stdout}\n{proc.stderr}")

            after_ids = _extract_bank_ids(bank_copy)
            self.assertTrue(before_ids.issubset(after_ids))
            reader = ScreenReader(template_path=bank_copy)
            self.assertIsInstance(reader.read(helpers.load_video_client_frame(1.0)), ScreenObservation)

    @needs_recordings
    def test_T1_F5_05_layout_preview_contains_drawn_overlays(self):
        self.assertTrue(helpers.LAYOUT_PREVIEW_PATH.is_file(), f"Missing {helpers.LAYOUT_PREVIEW_PATH}")
        preview = cv2.imread(str(helpers.LAYOUT_PREVIEW_PATH))
        self.assertIsNotNone(preview)
        self.assertGreater(preview.shape[0], 100)
        self.assertGreater(preview.shape[1], 100)

        raw = helpers.load_video_client_frame(1.0)[:, :, ::-1]
        if preview.shape == raw.shape:
            diff = float(np.abs(preview.astype(np.int16) - raw.astype(np.int16)).mean())
            self.assertGreater(diff, 0.5)


class TestF5CalibrateVideoTier2(unittest.TestCase):
    def test_T2_F5_01_missing_video_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bank_out = tmp_dir / "bank.npz"
            preview_out = tmp_dir / "preview.jpg"
            rc, stdout, stderr = _run_calibrate_build(
                tmp_dir / "does_not_exist.mp4",
                bank_out,
                preview_out,
            )
            self.assertNotEqual(rc, 0)
            self.assertNotEqual(rc, 2)
            combined = (stdout + "\n" + stderr).lower()
            self.assertNotIn("invalid choice", combined)
            self.assertNotIn("unrecognized arguments", combined)
            self.assertTrue(
                any(tok in combined for tok in ("unable to open", "not found", "missing", "video", "error")),
                f"Expected video/calibration error, got:\n{stdout}\n{stderr}",
            )
            self.assertFalse(bank_out.exists())
            self.assertFalse(preview_out.exists())

    def test_T2_F5_02_empty_zero_byte_video_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            empty_vid = tmp_dir / "empty.mp4"
            empty_vid.write_bytes(b"")
            bank_out = tmp_dir / "bank.npz"
            preview_out = tmp_dir / "preview.jpg"
            rc, stdout, stderr = _run_calibrate_build(
                empty_vid,
                bank_out,
                preview_out,
            )
            self.assertNotEqual(rc, 0)
            self.assertNotEqual(rc, 2)
            combined = (stdout + "\n" + stderr).lower()
            self.assertNotIn("invalid choice", combined)
            self.assertNotIn("unrecognized arguments", combined)
            self.assertTrue(
                any(tok in combined for tok in ("unable to open", "empty", "video", "error")),
                f"Expected video/calibration error, got:\n{stdout}\n{stderr}",
            )
            self.assertFalse(bank_out.exists())
            self.assertFalse(preview_out.exists())

    @needs_recordings
    def test_T2_F5_03_duplicate_template_append_idempotent(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        self.assertTrue(helpers.BANK_PATH.is_file(), f"Missing calibrated bank: {helpers.BANK_PATH}")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bank_copy = tmp_dir / "bank.npz"
            shutil.copy2(helpers.BANK_PATH, bank_copy)
            png_path = tmp_dir / "dup.png"
            frame = helpers.load_video_client_frame(1.0)
            cv2.imwrite(str(png_path), frame[:, :, ::-1])

            args = helpers.discover_calibrate_append_command(
                bank_copy,
                png_path,
                "archer",
                is_video=False,
                append_variant=True,
            )
            for _ in range(2):
                proc = helpers.run_python_cli("tools/calibrate_video.py", args)
                self.assertEqual(proc.returncode, 0, f"Duplicate append failed: {args}\n{proc.stderr}")

            ids = _extract_bank_ids(bank_copy)
            self.assertIn("archer", ids)
            self.assertNotIn("archers", ids)
            reader = ScreenReader(template_path=bank_copy)
            self.assertIsInstance(reader.read(frame), ScreenObservation)

    @needs_recordings
    def test_T2_F5_04_custom_nonexistent_output_subdir(self):
        with tempfile.TemporaryDirectory() as tmp:
            nested = Path(tmp) / "a" / "b" / "c"
            rc, stdout, stderr = _run_calibrate_build(
                helpers.VIDEO_PATH,
                nested / "bank.npz",
                nested / "layout_preview.jpg",
            )
            self.assertEqual(rc, 0, f"Nested subdir output failed:\n{stdout}\n{stderr}")
            self.assertTrue((nested / "bank.npz").is_file())
            self.assertTrue((nested / "layout_preview.jpg").is_file())

    def test_T2_F5_05_no_archers_plural_key_in_bank(self):
        self.assertTrue(helpers.BANK_PATH.is_file(), f"Missing calibrated bank: {helpers.BANK_PATH}")
        with np.load(str(helpers.BANK_PATH), allow_pickle=True) as data:
            for key in data.files:
                self.assertNotIn("archers", key.lower())
        self.assertNotIn("archers", _extract_bank_ids(helpers.BANK_PATH))


class TestVisionLayoutIntegrationTier3(unittest.TestCase):
    def test_T3_01_layout_points_map_inside_game_window_bounds(self):
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")
        bounds = (0, 0, 608, 1094)
        all_pts = (
            [layout.hex_center(HexCoord(r, c)) for r in range(GRID_ROWS) for c in range(GRID_COLS)]
            + list(layout.bench_slot_centers)
            + list(layout.shop_slot_centers)
            + [
                layout.inventory_item_slot,
                layout.damage_close_button,
                layout.scouting_back_button,
                layout.unit_sell_button,
                layout.unit_unequip_button,
                layout.unit_popup_dismiss_point,
            ]
            + list(layout.quest_option_points)
        )
        with helpers.forbid_win32_calls():
            win = helpers.make_mocked_game_window(bounds=bounds)
            with helpers.patch_window_sleep():
                for pt in all_pts:
                    win.tap(bounds, pt, jitter=0.0, hold_s=0.0)

            for px, py in win._test_state["cursor_history"]:
                self.assertTrue(0 <= px < 608 and 0 <= py < 1094, f"Mapped pixel {(px, py)} out of bounds")
                self.assertTrue(win.owns((px, py)))

    @needs_recordings
    def test_T3_02_capture_cli_extract_crop_to_screen_reader_pipeline(self):
        crop_fn = helpers.require_symbol("mt_layout", "crop_video_to_client")
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        reader = ScreenReader(template_path=helpers.BANK_PATH)

        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "extracted.png"
            proc = helpers.run_python_cli(
                "capture_cli.py",
                ["--extract-video", str(helpers.VIDEO_PATH), "--time", "1.0", "--out", str(out_png)],
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            bgr = cv2.imread(str(out_png))
            self.assertIsNotNone(bgr)
            self.assertEqual(bgr.shape, (1094, 608, 3))
            rgb = crop_fn(bgr[:, :, ::-1].copy())
            obs_cli = reader.read(rgb)
            obs_direct = reader.read(helpers.load_video_client_frame(1.0))
            self.assertEqual(obs_cli.mode, obs_direct.mode)
            self.assertEqual([o.troop_id for o in obs_cli.shop], [o.troop_id for o in obs_direct.shop])

    @needs_recordings
    def test_T3_03_calibrate_append_barbarian_to_screen_reader_and_mt_data(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        TROOPS = helpers.require_symbol("mt_data", "TROOPS")
        self.assertIn("barbarian", TROOPS)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bank_copy = tmp_dir / "bank.npz"
            shutil.copy2(helpers.BANK_PATH, bank_copy)
            png_path = tmp_dir / "barbarian.png"
            frame = helpers.load_video_client_frame(1.0)
            cv2.imwrite(str(png_path), frame[:, :, ::-1])

            args = helpers.discover_calibrate_append_command(bank_copy, png_path, "barbarian", is_video=False)
            proc = helpers.run_python_cli("tools/calibrate_video.py", args)
            self.assertEqual(proc.returncode, 0, proc.stderr)

            ids = _extract_bank_ids(bank_copy)
            self.assertIn("barbarian", ids)
            for tid in ids:
                if tid in helpers.CANONICAL_TROOPS:
                    self.assertIn(tid, TROOPS)
            reader = ScreenReader(template_path=bank_copy)
            self.assertIsInstance(reader.read(frame), ScreenObservation)


class TestTier5AdversarialVisionAndCalibrate(unittest.TestCase):
    @needs_recordings
    def test_T5_full_shop_card_unaffordable_when_elixir_lt_2_and_cost_none(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")
        reader = ScreenReader(template_path=helpers.BANK_PATH)

        bright_786 = helpers.load_video_client_frame(786.0 / 30.0)
        base_2226 = helpers.load_video_client_frame(2226.0 / 30.0).copy()
        sx0, sy0, sx1, sy1 = layout.to_pixel_rect(layout.shop_card_rects[0], 608, 1094)
        base_2226[sy0:sy1, sx0:sx1] = bright_786[sy0:sy1, sx0:sx1]
        cx0, cy0, cx1, cy1 = layout.to_pixel_rect(layout.shop_cost_badge_rects[0], 608, 1094)
        base_2226[cy0:cy1, cx0:cx1] = (255, 140, 20)

        obs = reader.read(base_2226)
        self.assertEqual(obs.elixir, 0)
        self.assertIsNone(obs.shop[0].cost)
        self.assertFalse(obs.shop[0].affordable)

    def test_T5_calibrate_cli_errors_have_no_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bank_copy = tmp_dir / "bank.npz"
            shutil.copy2(helpers.BANK_PATH, bank_copy)

            for args in (
                ["calibrate", "--video", str(tmp_dir / "missing.mp4"), "--bank", str(tmp_dir / "b.npz"), "--preview", str(tmp_dir / "p.jpg")],
                ["preview", "--image", str(tmp_dir / "missing.png"), "--out", str(tmp_dir / "p.jpg")],
                ["add-troop", "--id", "barbarian", "--video", str(helpers.VIDEO_PATH), "--frame", "999999", "--slot", "0", "--bank", str(bank_copy)],
            ):
                proc = helpers.run_python_cli("tools/calibrate_video.py", args)
                self.assertEqual(proc.returncode, 1, f"Expected exit code 1 for {args}, got {proc.returncode}")
                self.assertNotIn("Traceback", proc.stdout + proc.stderr)
                self.assertIn("Error:", proc.stderr)


if __name__ == "__main__":
    unittest.main()
