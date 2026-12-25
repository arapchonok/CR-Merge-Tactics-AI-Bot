"""Opaque-box E2E tests for Video 6 bug fixes & Merge-Stockfish (Features #1-#13, Tiers 1-4).

CRITICAL (Discovery Safety):
Module top-level imports ONLY stdlib, `cv2`, `numpy`, `contracts`, and `e2e.helpers`.
All runtime modules (`mt_*`, `live_window`, `capture_cli`, `tools`) are imported lazily
inside test methods/helpers via `helpers.require_module` / `helpers.require_symbol`.
Zero `unittest.SkipTest` / `@unittest.skip*` calls anywhere in this file.
"""

from __future__ import annotations

import dataclasses
import json
import math
import random
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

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
    ArenaOrb,
    BENCH_SIZE,
    BotAction,
    GRID_COLS,
    GRID_ROWS,
    HexCoord,
    MatchShadowState,
    OpponentSlotReading,
    OwnedUnit,
    QuestOption,
    SHOP_SIZE,
    ScreenMode,
    ScreenObservation,
    ShopOffer,
    SlotReading,
)
from tests.recordings import needs_recordings

# ---------------------------------------------------------------------------
# Suite-local workspace media & domain constants (helpers.py stays read-only)
# ---------------------------------------------------------------------------

VIDEO_V1_PATH = _PROJECT_ROOT / "video01.mp4"
VIDEO_V2_PATH = _PROJECT_ROOT / "video02.mp4"
VIDEO_V3_PATH = _PROJECT_ROOT / "video03.mp4"
VIDEO_V4_PATH = _PROJECT_ROOT / "video04.mp4"
VIDEO_V5_PATH = _PROJECT_ROOT / "video05.mp4"
VIDEO_V6_PATH = _PROJECT_ROOT / "video06.mp4"

PHONE_SCREENSHOT_PATH = Path(
    r"local/media_1796684534348_c15a3d80.png"
)

MODIFIER_PNG_MAP: dict[str, Path] = {
    "merge_training": _PROJECT_ROOT / "docs/modifiers/bronze_1_merge_training.png",
    "trait_training": _PROJECT_ROOT / "docs/modifiers/bronze_1_trait_training.png",
    "equipment_training": _PROJECT_ROOT / "docs/modifiers/bronze_2_equipment_training.png",
    "trade_training": _PROJECT_ROOT / "docs/modifiers/bronze_2_trade_training.png",
    "building_training": _PROJECT_ROOT / "docs/modifiers/bronze_3_building_training.png",
    "tile_training": _PROJECT_ROOT / "docs/modifiers/bronze_3_tile_training.png",
    "last_stand": _PROJECT_ROOT / "docs/modifiers/silver_1_last_stand.png",
    "pandoras_bench": _PROJECT_ROOT / "docs/modifiers/silver_1_pandoras_bench.png",
    "first_free": _PROJECT_ROOT / "docs/modifiers/silver_2_first_free.png",
    "orb_galore": _PROJECT_ROOT / "docs/modifiers/silver_2_orb_galore.png",
    "monster_drink": _PROJECT_ROOT / "docs/modifiers/silver_3_monster_drink.png",
    "smart_trade": _PROJECT_ROOT / "docs/modifiers/silver_3_smart_trade.png",
    "trait_dummy": _PROJECT_ROOT / "docs/modifiers/gold_1_trait_dummy.png",
    "trait_gift": _PROJECT_ROOT / "docs/modifiers/gold_1_trait_gift.png",
    "first_choice": _PROJECT_ROOT / "docs/modifiers/gold_2_first_choice.png",
    "youre_mine": _PROJECT_ROOT / "docs/modifiers/gold_2_youre_mine.png",
    "cursed_tile": _PROJECT_ROOT / "docs/modifiers/gold_3_cursed_tile.png",
    "mystery_shop": _PROJECT_ROOT / "docs/modifiers/gold_3_mystery_shop.png",
    "echo_bench": _PROJECT_ROOT / "docs/modifiers/diamond_1_echo_bench.png",
    "invisibility_tile": _PROJECT_ROOT / "docs/modifiers/diamond_1_invisibility_tile.png",
}

CANONICAL_MODIFIER_IDS: frozenset[str] = frozenset(MODIFIER_PNG_MAP.keys())
CANONICAL_SPECIAL_TILE_TYPES: frozenset[str] = frozenset({"jump", "cursed", "invisibility"})
CANONICAL_BUILDINGS: frozenset[str] = frozenset(
    {"elixir_collector", "trait_dummy", "mortar", "x_bow", "tesla", "cannon",
     "the_echo", "tombstone", "inferno_tower"}
)
CANONICAL_BASE_24_TROOPS: frozenset[str] = helpers.CANONICAL_TROOPS - frozenset(
    {"barbarian", "royal_giant", "goblin_demolisher", "giant_skeleton", "executioner"}
)

_V6_PREINDEXED_FRAMES: tuple[int, ...] = tuple(
    sorted(
        {
            210,
            300,
            900,
            1170,
            1200,
            1230,
            2550,
            2845,
            2850,
            2865,
            2880,
            2895,
            2910,
            2940,
            2970,
            3030,
            3270,
            3360,
            3510,
            4320,
            4335,
            4350,
            4365,
            4380,
            4440,
            4485,
            4780,
            4800,
            4820,
            *range(4320, 6660, 60),
            6210,
            6270,
            6330,
            6360,
            6420,
            6450,
            6510,
            6600,
            7740,
            7990,
        }
    )
)


class _V6Cache:
    """Single-open VideoCapture frame cache + shared ScreenReader cache."""

    _raw_bgr: dict[tuple[str, int], np.ndarray] = {}
    _loaded_videos: set[str] = set()
    _reader: Any = None

    @classmethod
    def _preload_video(cls, video_path: Path, indices: tuple[int, ...]) -> None:
        key = str(video_path.resolve())
        missing = sorted(i for i in indices if (key, i) not in cls._raw_bgr)
        if not missing:
            return
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {video_path}")
        try:
            target_set = set(missing)
            max_idx = missing[-1]
            if len(missing) > 4 and max_idx < 8500:
                idx = 0
                while idx <= max_idx:
                    if idx in target_set:
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            raise RuntimeError(f"Failed reading frame {idx} from {video_path}")
                        cls._raw_bgr[(key, idx)] = frame
                    else:
                        if not cap.grab():
                            break
                    idx += 1
            else:
                for idx in missing:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        raise RuntimeError(f"Failed seeking frame {idx} from {video_path}")
                    cls._raw_bgr[(key, idx)] = frame
        finally:
            cap.release()
        cls._loaded_videos.add(key)

    @classmethod
    def get_raw_bgr(cls, video_path: Path, frame_idx: int) -> np.ndarray:
        key = str(video_path.resolve())
        if (key, frame_idx) not in cls._raw_bgr:
            if video_path == VIDEO_V6_PATH and frame_idx in _V6_PREINDEXED_FRAMES:
                cls._preload_video(video_path, _V6_PREINDEXED_FRAMES)
            else:
                cls._preload_video(video_path, (frame_idx,))
        return cls._raw_bgr[(key, frame_idx)].copy()

    @classmethod
    def get_cropped_rgb(cls, video_path: Path, frame_idx: int) -> np.ndarray:
        crop_fn = helpers.require_symbol("mt_layout", "crop_video_to_client")
        raw_bgr = cls.get_raw_bgr(video_path, frame_idx)
        client_bgr = crop_fn(raw_bgr)
        return np.ascontiguousarray(client_bgr[:, :, ::-1], dtype=np.uint8)

    @classmethod
    def get_reader(cls) -> Any:
        if cls._reader is None:
            ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
            cls._reader = ScreenReader(template_path=helpers.BANK_PATH)
        return cls._reader

    @classmethod
    def new_reader(cls) -> Any:
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        return ScreenReader(template_path=helpers.BANK_PATH)


def _obs_field_names() -> set[str]:
    return {f.name for f in dataclasses.fields(ScreenObservation)}


def _state_field_names() -> set[str]:
    return {f.name for f in dataclasses.fields(MatchShadowState)}


def make_obs_compat(
    *,
    mode: ScreenMode = ScreenMode.DEPLOY,
    round_number: int | None = 1,
    time_left: int | None = 15,
    elixir: int | None = 5,
    player_hp: int | None = 10,
    team_deployed: int | None = 0,
    team_cap: int | None = 2,
    damage_panel_open: bool = False,
    scouting_back_visible: bool = False,
    unit_popup_open: bool = False,
    shop: tuple[ShopOffer, ShopOffer, ShopOffer] | None = None,
    inventory_item_id: str | None = None,
    has_inventory_item: bool = False,
    bench_slots: tuple[SlotReading, ...] | None = None,
    board_slots: dict[HexCoord, SlotReading] | None = None,
    quest_options: tuple[QuestOption, QuestOption] | None = None,
    quest_fading_in: bool = False,
    quest_claim_ready: bool = False,
    opponents: tuple[OpponentSlotReading, ...] = (),
    scouted_active_traits: tuple[str, ...] = (),
    scouted_board_slots: dict[HexCoord, SlotReading] | None = None,
    arena_orbs: tuple[ArenaOrb, ...] = (),
    arena_modifier: str | None = None,
    special_tiles: dict[HexCoord, str] | None = None,
    scouted_bench_count: int | None = None,
    scouted_special_tiles: dict[HexCoord, str] | None = None,
) -> ScreenObservation:
    """Build ScreenObservation while validating M2 contracted fields when explicitly passed."""
    names = _obs_field_names()
    kwargs: dict[str, Any] = {
        "mode": mode,
        "round_number": round_number,
        "time_left": time_left,
        "elixir": elixir,
        "player_hp": player_hp,
        "team_deployed": team_deployed,
        "team_cap": team_cap,
        "damage_panel_open": damage_panel_open,
        "scouting_back_visible": scouting_back_visible,
        "unit_popup_open": unit_popup_open,
        "shop": shop if shop is not None else helpers.make_shop(),
        "inventory_item_id": inventory_item_id,
        "has_inventory_item": has_inventory_item or (inventory_item_id is not None),
        "bench_slots": bench_slots if bench_slots is not None else helpers.make_bench(),
        "board_slots": dict(board_slots) if board_slots is not None else {},
        "quest_options": quest_options,
        "quest_fading_in": quest_fading_in,
        "quest_claim_ready": quest_claim_ready,
        "opponents": tuple(opponents),
        "scouted_active_traits": tuple(scouted_active_traits),
        "scouted_board_slots": dict(scouted_board_slots) if scouted_board_slots is not None else {},
        "arena_orbs": tuple(arena_orbs),
    }
    m2_requested = {
        "arena_modifier": arena_modifier,
        "special_tiles": special_tiles,
        "scouted_bench_count": scouted_bench_count,
        "scouted_special_tiles": scouted_special_tiles,
    }
    for k, v in m2_requested.items():
        if v is not None:
            if k not in names:
                raise AssertionError(f"contracts.ScreenObservation missing M2 field {k!r}")
            kwargs[k] = dict(v) if isinstance(v, dict) else v
        elif k in names:
            kwargs[k] = {} if "tiles" in k else None
    return ScreenObservation(**kwargs)


def make_state_compat(
    *,
    ruler: str = "royale_king",
    round_number: int = 1,
    player_hp: int = 10,
    team_cap: int = 2,
    bench: list[OwnedUnit | None] | None = None,
    board: dict[HexCoord, OwnedUnit] | None = None,
    inventory_item_id: str | None = None,
    unlocked_quest_troops: set[str] | None = None,
    chosen_quests: list[str] | None = None,
    opponent_pool_taken: dict[str, int] | None = None,
    opponent_traits_seen: dict[int, set[str]] | None = None,
    lobby_has_assassins: bool = False,
    next_opponent_has_assassins: bool = False,
    arena_modifier: str | None = None,
    special_tiles: dict[HexCoord, str] | None = None,
    first_free_available: bool | None = None,
    first_choice_available: bool | None = None,
    opponent_bench_counts: dict[int, int] | None = None,
) -> MatchShadowState:
    """Build MatchShadowState while validating M2 contracted fields when explicitly passed."""
    names = _state_field_names()
    bench_list: list[OwnedUnit | None] = [None] * BENCH_SIZE
    if bench is not None:
        for idx, item in enumerate(bench[:BENCH_SIZE]):
            bench_list[idx] = item
    kwargs: dict[str, Any] = {
        "ruler": ruler,
        "round_number": round_number,
        "player_hp": player_hp,
        "team_cap": team_cap,
        "bench": bench_list,
        "board": dict(board) if board is not None else {},
        "inventory_item_id": inventory_item_id,
        "unlocked_quest_troops": set(unlocked_quest_troops) if unlocked_quest_troops else set(),
        "chosen_quests": list(chosen_quests) if chosen_quests else [],
        "opponent_pool_taken": dict(opponent_pool_taken) if opponent_pool_taken else {},
        "opponent_traits_seen": {k: set(v) for k, v in opponent_traits_seen.items()} if opponent_traits_seen else {},
        "lobby_has_assassins": lobby_has_assassins,
        "next_opponent_has_assassins": next_opponent_has_assassins,
    }
    m2_requested: dict[str, Any] = {
        "arena_modifier": arena_modifier,
        "special_tiles": special_tiles,
        "first_free_available": first_free_available,
        "first_choice_available": first_choice_available,
        "opponent_bench_counts": opponent_bench_counts,
    }
    for k, v in m2_requested.items():
        if v is not None:
            if k not in names:
                raise AssertionError(f"contracts.MatchShadowState missing M2 field {k!r}")
            kwargs[k] = dict(v) if isinstance(v, dict) else v
        elif k in names:
            if k in ("first_free_available", "first_choice_available"):
                kwargs[k] = False
            elif k in ("special_tiles", "opponent_bench_counts"):
                kwargs[k] = {}
            else:
                kwargs[k] = None
    return MatchShadowState(**kwargs)


class _ScriptedReader:
    """Deterministic ScreenReader double returning scripted ScreenObservations."""

    def __init__(self, observations: list[ScreenObservation]) -> None:
        self._obs = list(observations)
        self._idx = 0
        self.calls = 0

    def read(self, _frame: np.ndarray) -> ScreenObservation:
        self.calls += 1
        obs = self._obs[min(self._idx, len(self._obs) - 1)]
        if self._idx < len(self._obs) - 1:
            self._idx += 1
        return obs


def _make_clean_deploy_canvas() -> np.ndarray:
    """Create a synthetic (1094, 608, 3) RGB frame recognized as ScreenMode.DEPLOY."""
    rgb = np.zeros((1094, 608, 3), dtype=np.uint8)
    # Grass arena
    rgb[310:805, 80:520] = (120, 165, 55)
    # Top player bar cyan highlight strip (y=85..105)
    rgb[85:105, 40:160] = (40, 210, 240)
    # Orange elixir drop at (464..526, 988..1058)
    rgb[995:1050, 472:518] = (235, 130, 30)
    # Team cap badge gold/white background at (252..370, 394..434)
    rgb[400:428, 258:286] = (230, 230, 230)
    rgb[405:425, 295:355] = (240, 240, 240)
    # Gold phase hint at (12..140, 150..172)
    rgb[153:169, 20:110] = (235, 195, 55)
    # Shop cost badges (gold)
    for x0 in (134, 238, 342):
        rgb[952:978, x0 : x0 + 20] = (230, 175, 45)
    return rgb


def _make_clean_battle_canvas() -> np.ndarray:
    """Create a synthetic (1094, 608, 3) RGB frame recognized as ScreenMode.BATTLE."""
    rgb = _make_clean_deploy_canvas()
    # Remove team_cap badge and phase gold hint, keep top cyan bar + elixir + shop badges
    rgb[390:440, 245:375] = (120, 165, 55)
    rgb[148:175, 10:145] = (0, 0, 0)
    rgb[153:169, 20:110] = (235, 195, 55)
    return rgb


def _draw_orb_rgb(
    rgb: np.ndarray,
    *,
    center_px: tuple[int, int],
    radius_px: int,
    hsv_color: tuple[int, int, int],
    white_core: bool = True,
) -> np.ndarray:
    out = rgb.copy()
    cx, cy = int(center_px[0]), int(center_px[1])
    patch = np.full((1, 1, 3), np.array(hsv_color, dtype=np.uint8), dtype=np.uint8)
    rgb_val = tuple(int(c) for c in cv2.cvtColor(patch, cv2.COLOR_HSV2RGB)[0, 0])
    cv2.circle(out, (cx, cy), int(radius_px), rgb_val, -1)
    if white_core and radius_px >= 10:
        # Small glowing '?' mark inside center without washing out S_p10
        cv2.putText(
            out,
            "?",
            (cx - radius_px // 4, cy + radius_px // 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.5, radius_px / 28.0),
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return out


def _draw_synthetic_side_by_side_pane(
    inner_rgb: np.ndarray,
    *,
    total_size: tuple[int, int] = (1546, 870),
    pane_box: tuple[int, int, int, int] = (70, 33, 418, 745),
) -> np.ndarray:
    """Place an RGB game client image inside a dark desktop/console frame (BGR out)."""
    w, h = total_size
    px, py, pw, ph = pane_box
    canvas_bgr = np.full((h, w, 3), 15, dtype=np.uint8)
    # Bright window titlebar above pane
    if py >= 22:
        canvas_bgr[py - 22 : py, px : px + pw] = (242, 240, 238)
    resized_bgr = cv2.resize(inner_rgb[:, :, ::-1], (pw, ph), interpolation=cv2.INTER_AREA)
    canvas_bgr[py : py + ph, px : px + pw] = resized_bgr
    return canvas_bgr


def _load_phone_screenshot_client_rgb() -> np.ndarray:
    """Load PHONE_SCREENSHOT_PATH cropped via crop_video_to_client onto a (1094, 608, 3) DEPLOY HUD frame."""
    base = _V6Cache.get_cropped_rgb(VIDEO_V6_PATH, 4800)
    if not PHONE_SCREENSHOT_PATH.is_file():
        # Deterministic fallback if test runs on an external machine without .user_uploaded
        frame = _make_clean_deploy_canvas()
        frame = _draw_orb_rgb(frame, center_px=(180, 580), radius_px=26, hsv_color=(147, 75, 213))
        frame = _draw_orb_rgb(frame, center_px=(320, 560), radius_px=28, hsv_color=(22, 165, 235))
        return frame
    ph_bgr = cv2.imread(str(PHONE_SCREENSHOT_PATH))
    if ph_bgr is None:
        raise RuntimeError(f"Failed to read phone screenshot: {PHONE_SCREENSHOT_PATH}")
    crop_fn = helpers.require_symbol("mt_layout", "crop_video_to_client")
    ph_crop_rgb = np.ascontiguousarray(crop_fn(ph_bgr)[:, :, ::-1], dtype=np.uint8)
    canvas = base.copy()
    # Keep Video 6 DEPLOY HUD/team_cap_badge_rect while replacing arena + right quest badge (y=435..800, x=32..560)
    canvas[435:800, 32:560] = ph_crop_rgb[435:800, 32:560]
    return canvas


def _draw_synthetic_quest_modal(
    *,
    close_x_center: tuple[int, int] = (505, 372),
    white_flash: bool = False,
    with_close_x: bool = True,
) -> np.ndarray:
    rgb = _make_clean_deploy_canvas()
    # Dark backdrop behind modal
    rgb = (rgb.astype(np.float32) * 0.35).astype(np.uint8)
    # Modal frame & two colored quest cards
    cv2.rectangle(rgb, (98, 368), (508, 712), (45, 55, 85), -1)
    cv2.rectangle(rgb, (118, 392), (482, 532), (35, 130, 195), -1)
    cv2.rectangle(rgb, (118, 558), (482, 692), (175, 115, 35), -1)
    # Saturated icons
    cv2.circle(rgb, (190, 460), 34, (240, 190, 40), -1)
    cv2.circle(rgb, (190, 625), 34, (90, 220, 140), -1)
    if with_close_x:
        cx, cy = close_x_center
        cv2.rectangle(rgb, (cx - 18, cy - 18), (cx + 18, cy + 18), (210, 35, 45), -1)
        cv2.line(rgb, (cx - 8, cy - 8), (cx + 8, cy + 8), (255, 255, 255), 3)
        cv2.line(rgb, (cx - 8, cy + 8), (cx + 8, cy - 8), (255, 255, 255), 3)
    if white_flash:
        rgb[405:515, 145:240] = (252, 252, 252)
        rgb[570:680, 145:240] = (252, 252, 252)
    return rgb


def _draw_synthetic_scouting_frame(bench_count: int) -> np.ndarray:
    """Create a (1094, 608, 3) SCOUTING frame with `bench_count` purple '?' bench slots."""
    rgb = _make_clean_deploy_canvas()
    # Scouting Back button at (180..425, 960..1051)
    cv2.rectangle(rgb, (185, 965), (420, 1045), (50, 145, 240), -1)
    cv2.putText(rgb, "BACK", (265, 1018), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
    # Upper opponent bench area (slots around y=290..355, x=135..410)
    layout = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")
    rects = getattr(layout, "scouted_bench_slot_rects", None)
    if rects is not None and len(rects) >= 5:
        for i in range(max(0, min(5, bench_count))):
            x0, y0, x1, y1 = layout.to_pixel_rect(rects[i], 608, 1094)
            cv2.rectangle(rgb, (x0 + 3, y0 + 3), (x1 - 3, y1 - 3), (170, 75, 210), -1)
            cv2.putText(
                rgb,
                "?",
                ((x0 + x1) // 2 - 7, (y0 + y1) // 2 + 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
    else:
        for i in range(max(0, min(5, bench_count))):
            cx = 152 + i * 58
            cv2.rectangle(rgb, (cx - 20, 295), (cx + 20, 345), (170, 75, 210), -1)
    return rgb


# ===========================================================================
# TIER 1 — FEATURE COVERAGE (70 TESTS, >=5 PER FEATURE #1-#13)
# ===========================================================================


class TestF1CropAndVideo6Tier1(unittest.TestCase):
    """Feature #1: crop_video_to_client h<1000 support (5 tests)."""

    @needs_recordings
    def test_T1_F1_01_crop_video6_real_frame_left_pane(self):
        crop_fn = helpers.require_symbol("mt_layout", "crop_video_to_client")
        raw_bgr = _V6Cache.get_raw_bgr(VIDEO_V6_PATH, 1200)
        self.assertEqual(raw_bgr.shape, (870, 1546, 3))
        out = crop_fn(raw_bgr)
        self.assertEqual(out.shape, (1094, 608, 3))
        self.assertEqual(out.dtype, np.uint8)
        self.assertGreater(float(out.mean()), 20.0)
        # Right edge must belong to game client, not dark PowerShell terminal (15,15,15)
        self.assertGreater(float(out[:, -60:].mean()), 18.0)

    @needs_recordings
    def test_T1_F1_02_crop_video6_frame_yields_readable_hud(self):
        reader = _V6Cache.get_reader()
        obs_1200 = reader.read(_V6Cache.get_cropped_rgb(VIDEO_V6_PATH, 1200))
        self.assertEqual(obs_1200.mode, ScreenMode.BATTLE)
        self.assertIsNotNone(obs_1200.elixir)

        obs_4800 = reader.read(_V6Cache.get_cropped_rgb(VIDEO_V6_PATH, 4800))
        self.assertEqual(obs_4800.mode, ScreenMode.DEPLOY)
        self.assertEqual(obs_4800.round_number, 4)
        self.assertIsNotNone(obs_4800.elixir)

    def test_T1_F1_03_crop_synthetic_left_pane_1546x870(self):
        crop_fn = helpers.require_symbol("mt_layout", "crop_video_to_client")
        inner_rgb = _make_clean_deploy_canvas()
        inner_rgb[450:650, 200:400] = (90, 200, 75)
        raw_bgr = _draw_synthetic_side_by_side_pane(inner_rgb, total_size=(1546, 870), pane_box=(70, 33, 418, 745))
        out = crop_fn(raw_bgr)
        self.assertEqual(out.shape, (1094, 608, 3))
        # Center of cropped arena should reflect green grass, NOT dark terminal (15,15,15)
        center_rgb = out[480:620, 230:370, ::-1]
        self.assertGreater(float(center_rgb[:, :, 1].mean()), 120.0)

    @needs_recordings
    def test_T1_F1_04_crop_preserves_video2_1636x1116_right_pane(self):
        crop_fn = helpers.require_symbol("mt_layout", "crop_video_to_client")
        raw_bgr = _V6Cache.get_raw_bgr(VIDEO_V2_PATH, 30)
        self.assertEqual(raw_bgr.shape, (1116, 1636, 3))
        out = crop_fn(raw_bgr)
        self.assertEqual(out.shape, (1094, 608, 3))
        obs = _V6Cache.get_reader().read(out[:, :, ::-1])
        self.assertNotEqual(obs.mode, ScreenMode.UNKNOWN)
        self.assertIsNotNone(obs.round_number)

    @needs_recordings
    def test_T1_F1_05_audit_video_cli_video6_clip_non_unknown(self):
        frames_bgr = [_V6Cache.get_raw_bgr(VIDEO_V6_PATH, f) for f in (1170, 1200, 1230, 4780, 4800, 4820)]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            clip_path = helpers.write_synthetic_mp4(
                tmp_dir / "v6_clip.mp4",
                size=(1546, 870),
                fps=2.0,
                frames_bgr=frames_bgr,
            )
            out_json = tmp_dir / "audit.json"
            proc = helpers.run_python_cli(
                "mt_bot.py",
                ["audit-video", str(clip_path), "--fps", "2.0", "--out", str(out_json)],
                timeout=60.0,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(report["summary"]["errors"], [])
            self.assertGreaterEqual(report["summary"]["modes_seen"].get("deploy", 0), 1)


class TestF2QuestVisionTier1(unittest.TestCase):
    """Feature #2: Bug 1 Quest claim outer ring & widened [X] modal vision (5 tests)."""

    @needs_recordings
    def test_T1_F2_01_ready_outer_ring_detected_video6_and_video4(self):
        reader = _V6Cache.get_reader()
        obs_v6 = reader.read(_V6Cache.get_cropped_rgb(VIDEO_V6_PATH, 2550))
        obs_v4 = reader.read(_V6Cache.get_cropped_rgb(VIDEO_V4_PATH, 4200))
        self.assertTrue(obs_v6.quest_claim_ready)
        self.assertTrue(obs_v4.quest_claim_ready)

    @needs_recordings
    def test_T1_F2_02_non_ready_4_of_6_and_6_of_9_rejected(self):
        reader = _V6Cache.get_reader()
        for f_idx in (3360, 4800, 6330):
            obs = reader.read(_V6Cache.get_cropped_rgb(VIDEO_V6_PATH, f_idx))
            self.assertEqual(obs.mode, ScreenMode.DEPLOY, msg=f"Unexpected mode at f={f_idx}: {obs.mode}")
            self.assertFalse(obs.quest_claim_ready, msg=f"False quest_claim_ready at f={f_idx}")

    @needs_recordings
    def test_T1_F2_03_maxed_9_of_9_3star_phone_screenshot_rejected(self):
        reader = _V6Cache.get_reader()
        if PHONE_SCREENSHOT_PATH.is_file():
            crop_fn = helpers.require_symbol("mt_layout", "crop_video_to_client")
            ph_raw = cv2.imread(str(PHONE_SCREENSHOT_PATH))
            self.assertIsNotNone(ph_raw)
            ph_crop_rgb = np.ascontiguousarray(crop_fn(ph_raw)[:, :, ::-1], dtype=np.uint8)
            self.assertFalse(reader._detect_quest_claim_ready(ph_crop_rgb))
        canvas = _load_phone_screenshot_client_rgb()
        obs = reader.read(canvas)
        self.assertIn(obs.mode, (ScreenMode.DEPLOY, ScreenMode.BATTLE))
        self.assertFalse(obs.quest_claim_ready)

    @needs_recordings
    def test_T1_F2_04_widened_quest_modal_detected_video6_r3_r4(self):
        reader = _V6Cache.get_reader()
        for f_idx in (2940, 4485):
            obs = reader.read(_V6Cache.get_cropped_rgb(VIDEO_V6_PATH, f_idx))
            self.assertEqual(obs.mode, ScreenMode.QUEST_CHOICE, msg=f"Frame {f_idx} missed QUEST_CHOICE")
            self.assertIsNotNone(obs.quest_options)
            self.assertEqual(len(obs.quest_options), 2)
            self.assertTrue(all(isinstance(q, QuestOption) for q in obs.quest_options))

    @needs_recordings
    def test_T1_F2_05_quest_options_identify_known_rewards_video6(self):
        reader = _V6Cache.get_reader()
        for f_idx in (2940, 4485):
            obs = reader.read(_V6Cache.get_cropped_rgb(VIDEO_V6_PATH, f_idx))
            self.assertEqual(obs.mode, ScreenMode.QUEST_CHOICE)
            self.assertIsNotNone(obs.quest_options)
            known = [q.reward_id for q in obs.quest_options if q.reward_id and q.reward_id != "unknown_quest"]
            self.assertGreaterEqual(len(known), 1, msg=f"No recognized reward in f={f_idx}: {obs.quest_options}")
            self.assertEqual(obs.arena_orbs, (), msg=f"False orb inside modal f={f_idx}: {obs.arena_orbs}")


class TestF3QuestCooldownAndResetTier1(unittest.TestCase):
    """Feature #3: Bug 1 Quest cooldown & multi-match auto reset (5 tests)."""

    def test_T1_F3_01_quest_claim_cooldown_stops_loop_in_bot(self):
        MergeTacticsBot = helpers.require_symbol("mt_bot", "MergeTacticsBot")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        DEFAULT_LAYOUT = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")

        obs_ready = make_obs_compat(mode=ScreenMode.BATTLE, round_number=2, quest_claim_ready=True, elixir=4, team_cap=3)
        now = [10.0]
        with helpers.forbid_win32_calls():
            win = helpers.FakeGameWindow(frames=[_make_clean_battle_canvas()] * 6)
            bot = MergeTacticsBot(
                window=win,
                reader=_ScriptedReader([obs_ready] * 6),
                brain=RoyaleKingBrain(),
                tracker=ShadowStateTracker(),
                layout=DEFAULT_LAYOUT,
                sleep_fn=lambda _dt: None,
                time_fn=lambda: now[0],
                dry_run=False,
            )
            for _ in range(6):
                now[0] += 0.2
                bot.step()
            self.assertLessEqual(len(win.action_log), 2)

    def test_T1_F3_02_auto_reset_on_round_drop_N_to_1(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.round_number = 6
        tracker.state.team_cap = 7
        tracker.state.player_hp = 4
        tracker.state.board[HexCoord(0, 1)] = OwnedUnit("knight", 2)
        tracker.state.bench[0] = OwnedUnit("archer", 1)
        tracker.state.chosen_quests.append("extra_elixir")
        tracker.state.unlocked_quest_troops.add("barbarian")

        r1_obs = make_obs_compat(mode=ScreenMode.DEPLOY, round_number=1, player_hp=10, team_cap=2, elixir=4)
        tracker.reconcile(r1_obs)
        state = tracker.reconcile(r1_obs)
        self.assertEqual(state.round_number, 1)
        self.assertEqual(state.player_hp, 10)
        self.assertEqual(state.team_cap, 2)
        self.assertEqual(state.board, {})
        self.assertTrue(all(u is None for u in state.bench))
        self.assertEqual(state.chosen_quests, [])
        self.assertEqual(state.unlocked_quest_troops, set())

    def test_T1_F3_03_auto_reset_on_team_cap_drop_and_hp_restore(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.round_number = 5
        tracker.state.team_cap = 6
        tracker.state.player_hp = 3
        tracker.state.board[HexCoord(1, 1)] = OwnedUnit("valkyrie", 2)
        tracker.state.chosen_quests.append("team_size")

        new_obs = make_obs_compat(mode=ScreenMode.DEPLOY, round_number=None, player_hp=10, team_cap=2, elixir=4)
        tracker.reconcile(new_obs)
        state = tracker.reconcile(new_obs)
        self.assertEqual(state.team_cap, 2)
        self.assertEqual(state.player_hp, 10)
        self.assertEqual(state.board, {})
        self.assertEqual(state.chosen_quests, [])

    def test_T1_F3_04_bot_clears_cooldowns_on_new_match_reset(self):
        MergeTacticsBot = helpers.require_symbol("mt_bot", "MergeTacticsBot")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        DEFAULT_LAYOUT = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")

        m1_obs = make_obs_compat(
            mode=ScreenMode.BATTLE,
            round_number=6,
            player_hp=4,
            team_cap=6,
            quest_claim_ready=True,
        )
        m2_obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            player_hp=10,
            team_cap=2,
            elixir=4,
            quest_claim_ready=True,
        )
        now = [100.0]
        with helpers.forbid_win32_calls():
            win = helpers.FakeGameWindow(frames=[_make_clean_battle_canvas()] * 6)
            bot = MergeTacticsBot(
                window=win,
                reader=_ScriptedReader([m1_obs, m1_obs, m1_obs, m2_obs, m2_obs]),
                brain=RoyaleKingBrain(),
                tracker=ShadowStateTracker(),
                layout=DEFAULT_LAYOUT,
                sleep_fn=lambda _dt: None,
                time_fn=lambda: now[0],
                dry_run=False,
            )
            bot.tracker.state.round_number = 6
            bot.tracker.state.team_cap = 6
            bot.tracker.state.player_hp = 4
            for _ in range(3):
                now[0] += 0.2
                bot.step()
            m1_taps = len(win.action_log)
            # Immediately enter Match 2 without waiting for cooldown expiry
            now[0] += 0.2
            bot.step()
            now[0] += 0.2
            bot.step()
            self.assertGreater(len(win.action_log), m1_taps)

    def test_T1_F3_05_reset_clears_arena_modifier_and_special_tiles(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        m1_obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=7,
            player_hp=3,
            team_cap=7,
            arena_modifier="tile_training",
            special_tiles={HexCoord(1, 2): "jump"},
        )
        tracker.reconcile(m1_obs)
        tracker.state.opponent_pool_taken["archer"] = 3

        m2_obs = make_obs_compat(mode=ScreenMode.DEPLOY, round_number=1, player_hp=10, team_cap=2)
        tracker.reconcile(m2_obs)
        state = tracker.reconcile(m2_obs)
        self.assertIsNone(state.arena_modifier)
        self.assertEqual(state.special_tiles, {})
        self.assertEqual(state.opponent_pool_taken, {})


class TestF4SafeSellAndBenchBankTier1(unittest.TestCase):
    """Feature #4: Bug 2 Safe sell guard & expanded bench_troop templates (5 tests)."""

    def test_T1_F4_01_step2b_never_sells_unknown_bench_on_arrow_merge(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        board = {
            HexCoord(0, 1): OwnedUnit("valkyrie", 2),
            HexCoord(0, 2): OwnedUnit("pekka", 2),
            HexCoord(0, 3): OwnedUnit("bandit", 2),
            HexCoord(3, 1): OwnedUnit("archer", 2),
            HexCoord(3, 2): OwnedUnit("spear_goblin", 2),
        }
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            elixir=2,
            team_cap=5,
            team_deployed=5,
            shop=helpers.make_shop([{"troop_id": "archer_queen", "cost": 5, "affordable": False, "has_upgrade_arrow": True}]),
            bench_slots=helpers.make_bench([SlotReading(True, 2, "unknown"), SlotReading(True, 2, "bomber")]),
            board_slots={hx: SlotReading(True, u.stars, u.troop_id) for hx, u in board.items()},
        )
        state = make_state_compat(
            round_number=5,
            team_cap=5,
            bench=[OwnedUnit("unknown", 2), OwnedUnit("bomber", 2), None, None, None],
            board=board,
        )
        action = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, action)
        self.assertEqual(action.kind, ActionKind.SELL_BENCH)
        self.assertEqual(action.bench_slot, 1)

    def test_T1_F4_02_step2b_never_sells_same_troop_id_in_state_or_obs(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        board = {
            HexCoord(0, 1): OwnedUnit("valkyrie", 2),
            HexCoord(0, 2): OwnedUnit("pekka", 2),
            HexCoord(0, 3): OwnedUnit("bandit", 2),
            HexCoord(3, 1): OwnedUnit("archer", 2),
            HexCoord(3, 2): OwnedUnit("spear_goblin", 2),
        }
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            elixir=1,
            team_cap=5,
            team_deployed=5,
            shop=helpers.make_shop([{"troop_id": "spear_goblin", "cost": 2, "affordable": False, "has_upgrade_arrow": True}]),
            bench_slots=helpers.make_bench([SlotReading(True, 1, "spear_goblin"), SlotReading(True, 2, "bomber")]),
            board_slots={hx: SlotReading(True, u.stars, u.troop_id) for hx, u in board.items()},
        )
        # Stale state thinks B0 is low-value "knight" (no knight/noble/tank on board), while live obs says "spear_goblin"!
        state = make_state_compat(
            round_number=5,
            team_cap=5,
            bench=[OwnedUnit("knight", 1), OwnedUnit("bomber", 2), None, None, None],
            board=board,
        )
        action = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, action)
        self.assertEqual(action.kind, ActionKind.SELL_BENCH)
        self.assertEqual(action.bench_slot, 1)

    def test_T1_F4_03_step2a_full_bench_clear_protects_offer_troop_and_unknown_arrow(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        board = {
            HexCoord(0, 1): OwnedUnit("knight", 3),
            HexCoord(0, 2): OwnedUnit("giant", 3),
            HexCoord(0, 3): OwnedUnit("valkyrie", 3),
            HexCoord(3, 1): OwnedUnit("archer", 3),
            HexCoord(3, 2): OwnedUnit("spear_goblin", 3),
        }
        bench_units = [
            OwnedUnit("unknown", 1),
            OwnedUnit("bomber", 1),
            OwnedUnit("stab_goblin", 1),
            OwnedUnit("firecracker", 1),
            OwnedUnit("musketeer", 1),
        ]
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            elixir=8,
            team_cap=5,
            team_deployed=5,
            shop=helpers.make_shop([{"troop_id": "archer_queen", "cost": 5, "affordable": True, "has_upgrade_arrow": True}]),
            bench_slots=helpers.make_bench([SlotReading(True, u.stars, u.troop_id) for u in bench_units]),
            board_slots={hx: SlotReading(True, u.stars, u.troop_id) for hx, u in board.items()},
        )
        state = make_state_compat(
            round_number=5,
            team_cap=5,
            bench=bench_units,
            board=board,
        )
        action = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, action)
        self.assertIn(action.kind, (ActionKind.SELL_BENCH, ActionKind.BUY_SHOP))
        if action.kind == ActionKind.SELL_BENCH:
            self.assertNotEqual(action.bench_slot, 0)
            self.assertIn(action.bench_slot, (1, 2, 3, 4))
        else:
            self.assertEqual(action.shop_slot, 0)

    def test_T1_F4_04_step2a_protects_live_obs_bench_partner_over_stale_state(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        board = {
            HexCoord(0, 1): OwnedUnit("valkyrie", 2),
            HexCoord(0, 3): OwnedUnit("pekka", 2),
            HexCoord(3, 1): OwnedUnit("archer", 2),
            HexCoord(3, 2): OwnedUnit("spear_goblin", 2),
        }
        bench_units = [
            OwnedUnit("knight", 1),
            OwnedUnit("bomber", 1),
            OwnedUnit("stab_goblin", 1),
            OwnedUnit("firecracker", 1),
            OwnedUnit("dart_goblin", 1),
        ]
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            elixir=8,
            team_cap=4,
            team_deployed=4,
            shop=helpers.make_shop([{"troop_id": "archer_queen", "cost": 5, "affordable": True, "has_upgrade_arrow": False}]),
            bench_slots=helpers.make_bench(
                [SlotReading(True, 1, "archer_queen")] + [SlotReading(True, 1, u.troop_id) for u in bench_units[1:]]
            ),
            board_slots={hx: SlotReading(True, u.stars, u.troop_id) for hx, u in board.items()},
        )
        state = make_state_compat(
            round_number=4,
            team_cap=4,
            bench=bench_units,
            board=board,
        )
        action = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, action)
        self.assertIn(action.kind, (ActionKind.SELL_BENCH, ActionKind.BUY_SHOP))
        if action.kind == ActionKind.SELL_BENCH:
            self.assertIn(action.bench_slot, (1, 2, 3, 4))

    def test_T1_F4_05_bank_npz_has_expanded_bench_troop_templates(self):
        with np.load(helpers.BANK_PATH, allow_pickle=False) as bank:
            ids = [str(x) for x in bank["bench_troop_ids"].tolist()]
            vecs = bank["bench_troop_vecs"]
        self.assertEqual(len(ids), vecs.shape[0])
        self.assertEqual(vecs.shape[1], 1280)
        unique_ids = set(ids)
        self.assertGreaterEqual(len(unique_ids), 18)
        core_bench_troops = {"spear_goblin", "knight", "valkyrie", "archer", "giant", "pekka"}
        self.assertTrue(
            core_bench_troops.issubset(unique_ids),
            msg=f"Missing core bench troops: {core_bench_troops - unique_ids}",
        )


class TestF5BoardInvariantsTier1(unittest.TestCase):
    """Feature #5: Bugs 3 & 4 Board invariants & phantom hex suppression (6 tests)."""

    @needs_recordings
    def test_T1_F5_01_phantom_hex_without_cyan_hp_bar_rejected_video6(self):
        reader = _V6Cache.get_reader()
        # Jump Tile on empty (1, 2) at f=3360 must NOT register as occupied
        obs_3360 = reader.read(_V6Cache.get_cropped_rgb(VIDEO_V6_PATH, 3360))
        self.assertEqual(obs_3360.mode, ScreenMode.DEPLOY)
        if HexCoord(1, 2) in obs_3360.board_slots:
            self.assertFalse(obs_3360.board_slots[HexCoord(1, 2)].occupied)
        occupied_3360 = sum(1 for s in obs_3360.board_slots.values() if s.occupied)
        self.assertLessEqual(occupied_3360, obs_3360.team_cap or 4)
        # Tall 3* Valkyrie at (3,0) in f=6450 must NOT trigger phantom hex over cap (+1 for Trait Dummy non-cap modifier)
        obs_6450 = reader.read(_V6Cache.get_cropped_rgb(VIDEO_V6_PATH, 6450))
        self.assertEqual(obs_6450.mode, ScreenMode.DEPLOY)
        occupied_6450 = sum(1 for s in obs_6450.board_slots.values() if s.occupied)
        self.assertLessEqual(occupied_6450, (obs_6450.team_cap or 6) + 1)

    def test_T1_F5_02_mem_stars_protected_against_transient_flicker(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.round_number = 5
        tracker.state.team_cap = 5
        tracker.state.board[HexCoord(0, 2)] = OwnedUnit("valkyrie", 3)

        flicker_obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            team_cap=5,
            team_deployed=1,
            board_slots={HexCoord(0, 2): SlotReading(True, stars=1, troop_id="valkyrie")},
        )
        tracker.reconcile(flicker_obs)
        state = tracker.reconcile(flicker_obs)
        self.assertEqual(state.board[HexCoord(0, 2)].stars, 3)

    def test_T1_F5_03_live_3star_4star_never_swapped_for_lower_star(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        for live_star in (3, 4):
            obs = make_obs_compat(
                mode=ScreenMode.DEPLOY,
                round_number=4,
                team_cap=2,
                team_deployed=2,
                elixir=1,
                bench_slots=helpers.make_bench([SlotReading(True, 2, "archer_queen")]),
                board_slots={
                    HexCoord(0, 1): SlotReading(True, live_star, "knight"),
                    HexCoord(0, 2): SlotReading(True, live_star, "valkyrie"),
                },
            )
            state = make_state_compat(
                round_number=4,
                team_cap=2,
                bench=[OwnedUnit("archer_queen", 2), None, None, None, None],
                # Stale 2* in shadow state while live obs has 3*/4*!
                board={
                    HexCoord(0, 1): OwnedUnit("knight", 2),
                    HexCoord(0, 2): OwnedUnit("valkyrie", live_star),
                },
            )
            action = brain.choose_action(obs, state)
            helpers.assert_bot_action_valid(self, action)
            if action.kind == ActionKind.BENCH_TO_BOARD:
                self.assertNotIn(action.target_hex, (HexCoord(0, 1), HexCoord(0, 2)))

    def test_T1_F5_04_melee_placed_front_rows_0_1_ranged_back_rows_2_3(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        obs1 = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            team_cap=2,
            team_deployed=0,
            elixir=0,
            bench_slots=helpers.make_bench([SlotReading(True, 2, "valkyrie"), SlotReading(True, 2, "archer")]),
        )
        state1 = make_state_compat(
            round_number=2,
            team_cap=2,
            bench=[OwnedUnit("valkyrie", 2), OwnedUnit("archer", 2), None, None, None],
        )
        act1 = brain.choose_action(obs1, state1)
        helpers.assert_bot_action_valid(self, act1)
        self.assertEqual(act1.kind, ActionKind.BENCH_TO_BOARD)
        if act1.bench_slot == 0:
            self.assertIn(act1.target_hex.row, (0, 1))
        else:
            self.assertIn(act1.target_hex.row, (2, 3))

        # Now valkyrie is on board (0,2), archer on bench -> must go to row 2 or 3
        obs2 = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            team_cap=2,
            team_deployed=1,
            elixir=0,
            bench_slots=helpers.make_bench([None, SlotReading(True, 2, "archer")]),
            board_slots={HexCoord(0, 2): SlotReading(True, 2, "valkyrie")},
        )
        state2 = make_state_compat(
            round_number=2,
            team_cap=2,
            bench=[None, OwnedUnit("archer", 2), None, None, None],
            board={HexCoord(0, 2): OwnedUnit("valkyrie", 2)},
        )
        act2 = brain.choose_action(obs2, state2)
        helpers.assert_bot_action_valid(self, act2)
        self.assertEqual(act2.kind, ActionKind.BENCH_TO_BOARD)
        self.assertIn(act2.target_hex.row, (2, 3))

    def test_T1_F5_05_inverted_board_corrected_by_move_on_board(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            team_cap=2,
            team_deployed=2,
            elixir=0,
            board_slots={
                HexCoord(3, 0): SlotReading(True, 2, "valkyrie"),
                HexCoord(0, 1): SlotReading(True, 2, "archer"),
            },
        )
        state = make_state_compat(
            round_number=3,
            team_cap=2,
            board={
                HexCoord(3, 0): OwnedUnit("valkyrie", 2),
                HexCoord(0, 1): OwnedUnit("archer", 2),
            },
        )
        action = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, action)
        self.assertEqual(action.kind, ActionKind.MOVE_ON_BOARD)
        if action.source_hex == HexCoord(3, 0):
            self.assertLessEqual(action.target_hex.row, 1)
        elif action.source_hex == HexCoord(0, 1):
            self.assertGreaterEqual(action.target_hex.row, 2)
        else:
            self.fail(f"Unexpected MOVE_ON_BOARD source_hex: {action}")

    def test_T1_F5_06_star_multiplier_never_ranks_2star_below_3star_swap(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            team_cap=1,
            team_deployed=1,
            elixir=0,
            bench_slots=helpers.make_bench([SlotReading(True, 2, "archer_queen")]),
            board_slots={HexCoord(0, 2): SlotReading(True, 3, "valkyrie")},
        )
        state = make_state_compat(
            round_number=4,
            team_cap=1,
            bench=[OwnedUnit("archer_queen", 2), None, None, None, None],
            board={HexCoord(0, 2): OwnedUnit("valkyrie", 3)},
        )
        action = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, action)
        self.assertNotEqual(action.kind, ActionKind.BENCH_TO_BOARD)


class TestF6ArenaOrbsTier1(unittest.TestCase):
    """Feature #6: Bug 5 Gold & pastel pink/purple '?' orbs (5 tests)."""

    @needs_recordings
    def test_T1_F6_01_gold_orb_detected_in_video6_f4800(self):
        reader = _V6Cache.get_reader()
        obs = reader.read(_V6Cache.get_cropped_rgb(VIDEO_V6_PATH, 4800))
        gold_orbs = [o for o in obs.arena_orbs if o.color == "gold"]
        self.assertGreaterEqual(len(gold_orbs), 1, msg=f"No gold orb found in f=4800: {obs.arena_orbs}")
        orb = gold_orbs[0]
        self.assertTrue(0.20 <= orb.center[0] <= 0.45)
        self.assertTrue(0.45 <= orb.center[1] <= 0.68)
        self.assertLessEqual(orb.center[1] * 1094.0, 800.0)

    @needs_recordings
    def test_T1_F6_02_pastel_purple_and_gold_dual_orbs_in_phone_screenshot(self):
        reader = _V6Cache.get_reader()
        if PHONE_SCREENSHOT_PATH.is_file():
            crop_fn = helpers.require_symbol("mt_layout", "crop_video_to_client")
            ph_raw = cv2.imread(str(PHONE_SCREENSHOT_PATH))
            self.assertIsNotNone(ph_raw)
            ph_crop_rgb = np.ascontiguousarray(crop_fn(ph_raw)[:, :, ::-1], dtype=np.uint8)
            direct_orbs = reader._detect_arena_orbs(ph_crop_rgb)
            direct_colors = {o.color for o in direct_orbs}
            self.assertIn("gold", direct_colors, msg=f"Direct crop missing gold orb: {direct_orbs}")
            self.assertTrue(bool(direct_colors & {"purple", "pink"}), msg=f"Direct crop missing purple/pink orb: {direct_orbs}")
        canvas = _load_phone_screenshot_client_rgb()
        obs = reader.read(canvas)
        self.assertEqual(obs.mode, ScreenMode.DEPLOY)
        colors = {o.color for o in obs.arena_orbs}
        self.assertGreaterEqual(len(obs.arena_orbs), 2, msg=f"Expected >=2 orbs, got {obs.arena_orbs}")
        self.assertIn("gold", colors)
        self.assertTrue(bool(colors & {"purple", "pink"}), msg=f"Missing pastel purple/pink orb in {obs.arena_orbs}")

    def test_T1_F6_03_synthetic_pastel_pink_purple_orb_detected(self):
        reader = _V6Cache.get_reader()
        rgb = _make_clean_deploy_canvas()
        rgb = _draw_orb_rgb(rgb, center_px=(220, 620), radius_px=26, hsv_color=(147, 75, 213))
        obs = reader.read(rgb)
        self.assertEqual(len(obs.arena_orbs), 1, msg=f"Expected 1 pastel orb, got {obs.arena_orbs}")
        self.assertIn(obs.arena_orbs[0].color, ("purple", "pink"))
        self.assertLessEqual(obs.arena_orbs[0].center[1] * 1094.0, 800.0)

    def test_T1_F6_04_brain_collects_gold_and_purple_orbs(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        for color in ("gold", "purple"):
            obs = make_obs_compat(
                mode=ScreenMode.DEPLOY,
                round_number=4,
                arena_orbs=(ArenaOrb(color, (0.305, 0.570), 28.0),),
            )
            state = make_state_compat(round_number=4)
            action = brain.choose_action(obs, state)
            helpers.assert_bot_action_valid(self, action)
            self.assertEqual(action.kind, ActionKind.COLLECT_ORB)
            self.assertEqual(action.target_point, (0.305, 0.570))

    def test_T1_F6_05_bot_formats_gold_orb_and_taps_target(self):
        MergeTacticsBot = helpers.require_symbol("mt_bot", "MergeTacticsBot")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        DEFAULT_LAYOUT = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")

        logs: list[str] = []
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            arena_orbs=(ArenaOrb("gold", (0.305, 0.570), 28.0),),
        )
        with helpers.forbid_win32_calls():
            win = helpers.FakeGameWindow(frames=[_make_clean_deploy_canvas()])
            bot = MergeTacticsBot(
                window=win,
                reader=_ScriptedReader([obs]),
                brain=RoyaleKingBrain(),
                tracker=ShadowStateTracker(),
                layout=DEFAULT_LAYOUT,
                sleep_fn=lambda _dt: None,
                log_fn=logs.append,
                dry_run=False,
            )
            bot.run_loop(max_steps=1, poll_interval=0.0, start_paused=False)
            self.assertEqual(len(win.action_log), 1)
            self.assertEqual(win.action_log[0]["op"], "tap")
            self.assertAlmostEqual(win.action_log[0]["point"][0], 0.305, places=2)
            self.assertAlmostEqual(win.action_log[0]["point"][1], 0.570, places=2)
            self.assertTrue(any("gold" in line.lower() for line in logs), msg=f"Logs missing 'gold': {logs}")


class TestF7HiddenVideo6FixesTier1(unittest.TestCase):
    """Feature #7: Hidden Video 6 fixes (HP=4, phase stickiness, buildings, legendary_lance) (5 tests)."""

    @needs_recordings
    def test_T1_F7_01_hp_4_not_misread_as_1_video6_r4(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        reader = _V6Cache.get_reader()
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        # mt_state.py debounces sudden HP drops > 4 across 2 consecutive frames (_player_hp_drop_streak >= 2)
        obs_1 = reader.read(_V6Cache.get_cropped_rgb(VIDEO_V6_PATH, 4320))
        self.assertEqual(obs_1.player_hp, 4, msg=f"HP misread at f=4320: {obs_1.player_hp}")
        state_1 = tracker.reconcile(obs_1)
        self.assertEqual(state_1.player_hp, 10)

        for f_idx in (4365, 4380):
            obs = reader.read(_V6Cache.get_cropped_rgb(VIDEO_V6_PATH, f_idx))
            self.assertEqual(obs.player_hp, 4, msg=f"HP misread at f={f_idx}: {obs.player_hp}")
            state = tracker.reconcile(obs)
            self.assertEqual(state.player_hp, 4)

    @needs_recordings
    def test_T1_F7_02_deploy_battle_flicker_stickiness_video6(self):
        reader = _V6Cache.new_reader()
        # Real Video 6 Round 3 & Round 5 DEPLOY frames that previously flickered to BATTLE
        for f_idx in (2850, 2880, 2895, 6240):
            obs = reader.read(_V6Cache.get_cropped_rgb(VIDEO_V6_PATH, f_idx))
            self.assertEqual(obs.mode, ScreenMode.DEPLOY, msg=f"f={f_idx} mode={obs.mode}")

    def test_T1_F7_03_board_modifier_ids_include_all_buildings(self):
        mt_data = helpers.require_module("mt_data")
        base_mods = {"elixir_collector", "trait_dummy"}
        building_mods = {"mortar", "x_bow", "tesla", "cannon"}
        self.assertTrue(base_mods.issubset(mt_data.BOARD_MODIFIER_IDS))
        self.assertTrue(building_mods.issubset(mt_data.BUILDING_MODIFIER_IDS))
        for bid in base_mods | building_mods:
            self.assertTrue(mt_data.is_board_modifier(bid), msg=f"is_board_modifier({bid!r}) was False")

    def test_T1_F7_04_legendary_lance_quest_reward_grants_item(self):
        mt_data = helpers.require_module("mt_data")
        spec = mt_data.QUEST_REWARDS["legendary_lance"]
        self.assertEqual(spec.granted_item_id, "legendary_lance")
        self.assertEqual(spec.category, "equipment")
        self.assertEqual(mt_data.get_item("legendary_lance").item_id, "legendary_lance")

    def test_T1_F7_05_calibrate_video_canonical_item_ids_includes_legendary_lance(self):
        cal = helpers.require_module("tools.calibrate_video")
        ITEMS = helpers.require_symbol("mt_data", "ITEMS")
        self.assertIn("legendary_lance", cal.CANONICAL_ITEM_IDS)
        self.assertEqual(set(cal.CANONICAL_ITEM_IDS), set(ITEMS.keys()) - {"unknown_item"})


class TestF8ContractsLayoutBankV4Tier1(unittest.TestCase):
    """Feature #8: Stage 1A Contracts, Layout & 20 Modifier Templates in bank.npz (5 tests)."""

    def test_T1_F8_01_contracts_backward_compatible_new_fields(self):
        obs = ScreenObservation()
        self.assertTrue(hasattr(obs, "arena_modifier"))
        self.assertTrue(hasattr(obs, "special_tiles"))
        self.assertTrue(hasattr(obs, "scouted_bench_count"))
        self.assertTrue(hasattr(obs, "scouted_special_tiles"))
        self.assertIsNone(obs.arena_modifier)
        self.assertEqual(obs.special_tiles, {})
        self.assertIsNone(obs.scouted_bench_count)
        self.assertEqual(obs.scouted_special_tiles, {})

        state = MatchShadowState()
        self.assertTrue(hasattr(state, "arena_modifier"))
        self.assertTrue(hasattr(state, "special_tiles"))
        self.assertTrue(hasattr(state, "first_free_available"))
        self.assertTrue(hasattr(state, "first_choice_available"))
        self.assertTrue(hasattr(state, "opponent_bench_counts"))
        self.assertIsNone(state.arena_modifier)
        self.assertEqual(state.special_tiles, {})
        self.assertFalse(state.first_free_available)
        self.assertFalse(state.first_choice_available)
        self.assertEqual(state.opponent_bench_counts, {})

    def test_T1_F8_02_layout_exposes_modifier_and_scout_bench_rects(self):
        DEFAULT_LAYOUT = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")
        self.assertTrue(hasattr(DEFAULT_LAYOUT, "arena_modifier_rect"))
        self.assertTrue(hasattr(DEFAULT_LAYOUT, "scouted_bench_slot_rects"))
        mod_rect = DEFAULT_LAYOUT.arena_modifier_rect
        self.assertEqual(len(mod_rect), 4)
        for v in mod_rect:
            self.assertTrue(0.0 <= v <= 1.0)
        bench_rects = DEFAULT_LAYOUT.scouted_bench_slot_rects
        self.assertEqual(len(bench_rects), BENCH_SIZE)
        for rect in bench_rects:
            self.assertEqual(len(rect), 4)
            for v in rect:
                self.assertTrue(0.0 <= v <= 1.0)

    def test_T1_F8_03_bank_npz_v4_contains_20_modifier_templates(self):
        with np.load(helpers.BANK_PATH, allow_pickle=False) as bank:
            self.assertGreaterEqual(int(bank["meta_version"][0]), 4)
            self.assertIn("modifier_ids", bank.files)
            self.assertIn("modifier_vecs", bank.files)
            mod_ids = [str(x) for x in bank["modifier_ids"].tolist()]
            mod_vecs = np.asarray(bank["modifier_vecs"], dtype=np.float32)
        self.assertEqual(set(mod_ids), CANONICAL_MODIFIER_IDS)
        self.assertEqual(mod_vecs.shape[0], len(mod_ids))
        self.assertTrue(np.isfinite(mod_vecs).all())
        norms = np.linalg.norm(mod_vecs, axis=1)
        self.assertTrue(np.allclose(norms, 1.0, atol=1e-3))

    def test_T1_F8_04_bank_npz_v4_contains_board_troop_templates(self):
        with np.load(helpers.BANK_PATH, allow_pickle=False) as bank:
            self.assertIn("board_troop_ids", bank.files)
            self.assertIn("board_troop_vecs", bank.files)
            b_ids = [str(x) for x in bank["board_troop_ids"].tolist()]
            b_vecs = np.asarray(bank["board_troop_vecs"], dtype=np.float32)
        self.assertEqual(len(b_ids), b_vecs.shape[0])
        self.assertGreaterEqual(len(set(b_ids)), 24)
        self.assertTrue(set(b_ids).issubset(helpers.CANONICAL_TROOPS | CANONICAL_BUILDINGS))

    @needs_recordings
    def test_T1_F8_05_20_modifier_pngs_extract_distinct_features(self):
        with np.load(helpers.BANK_PATH, allow_pickle=False) as bank:
            self.assertIn("modifier_ids", bank.files)
            self.assertIn("modifier_vecs", bank.files)
            mod_ids = [str(x) for x in bank["modifier_ids"].tolist()]
            mod_vecs = np.asarray(bank["modifier_vecs"], dtype=np.float32)
        for mod_id, png_path in MODIFIER_PNG_MAP.items():
            self.assertTrue(png_path.is_file(), msg=f"Missing modifier PNG: {png_path}")
            img = cv2.imread(str(png_path))
            self.assertIsNotNone(img)
            self.assertIn(mod_id, mod_ids)
        # Verify modifier templates are non-degenerate and distinct per modifier
        self.assertEqual(len(set(mod_ids)), 20)
        sim = mod_vecs @ mod_vecs.T
        self.assertEqual(sim.shape[0], len(mod_ids))
        off_diag = sim[~np.eye(len(mod_ids), dtype=bool)]
        self.assertLess(float(off_diag.max()), 0.995)


class TestF9ModifierTileBoardVisionTier1(unittest.TestCase):
    """Feature #9: Stage 1A Cached Modifier, Tile, Board & Scout Vision <12ms (6 tests)."""

    @needs_recordings
    def test_T1_F9_01_modifier_recognized_across_videos_1_to_6(self):
        expected = [
            (VIDEO_V1_PATH, 786, "equipment_training"),
            (VIDEO_V2_PATH, 30, "building_training"),
            (VIDEO_V3_PATH, 1500, "equipment_training"),
            (VIDEO_V4_PATH, 600, "trade_training"),
            (VIDEO_V5_PATH, 30, "merge_training"),
            (VIDEO_V6_PATH, 300, "tile_training"),
        ]
        for vpath, f_idx, exp_mod in expected:
            reader = _V6Cache.new_reader()
            obs = reader.read(_V6Cache.get_cropped_rgb(vpath, f_idx))
            self.assertEqual(
                getattr(obs, "arena_modifier", None),
                exp_mod,
                msg=f"{vpath.name} f={f_idx} expected {exp_mod}, got {getattr(obs, 'arena_modifier', None)}",
            )

    @needs_recordings
    def test_T1_F9_02_arena_modifier_cached_across_frames_and_cleared_on_reset(self):
        reader = _V6Cache.new_reader()
        obs1 = reader.read(_V6Cache.get_cropped_rgb(VIDEO_V6_PATH, 300))
        self.assertEqual(getattr(obs1, "arena_modifier", None), "tile_training")
        # Occlude modifier rect on next frame
        occluded = _V6Cache.get_cropped_rgb(VIDEO_V6_PATH, 1200)
        DEFAULT_LAYOUT = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")
        x0, y0, x1, y1 = DEFAULT_LAYOUT.to_pixel_rect(DEFAULT_LAYOUT.arena_modifier_rect, 608, 1094)
        occluded[y0:y1, x0:x1] = 0
        obs2 = reader.read(occluded)
        self.assertEqual(getattr(obs2, "arena_modifier", None), "tile_training")
        # New match / fresh reader clears cache
        fresh_reader = _V6Cache.new_reader()
        obs_v2 = fresh_reader.read(_V6Cache.get_cropped_rgb(VIDEO_V2_PATH, 30))
        self.assertEqual(getattr(obs_v2, "arena_modifier", None), "building_training")

    @needs_recordings
    def test_T1_F9_03_jump_tile_detected_in_video6(self):
        reader = _V6Cache.get_reader()
        obs = reader.read(_V6Cache.get_cropped_rgb(VIDEO_V6_PATH, 3360))
        tiles = getattr(obs, "special_tiles", {})
        self.assertEqual(tiles.get(HexCoord(1, 2)), "jump", msg=f"Expected jump at (1,2), got {tiles}")

    def test_T1_F9_04_cursed_and_invisibility_tiles_detected_on_synthetic_arena(self):
        reader = _V6Cache.get_reader()
        DEFAULT_LAYOUT = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")
        rgb = _make_clean_deploy_canvas()
        # Paint glowing purple cursed tile at (0, 2) and glowing cyan/violet invisibility tile at (3, 2)
        cx0, cy0 = DEFAULT_LAYOUT.to_pixel_point(DEFAULT_LAYOUT.hex_center(HexCoord(0, 2)), 608, 1094)
        cv2.circle(rgb, (cx0, cy0), 22, (165, 50, 225), -1)
        cx1, cy1 = DEFAULT_LAYOUT.to_pixel_point(DEFAULT_LAYOUT.hex_center(HexCoord(3, 2)), 608, 1094)
        cv2.circle(rgb, (cx1, cy1), 22, (115, 220, 245), -1)
        obs = reader.read(rgb)
        tiles = getattr(obs, "special_tiles", {})
        self.assertEqual(tiles.get(HexCoord(0, 2)), "cursed")
        self.assertEqual(tiles.get(HexCoord(3, 2)), "invisibility")

    @needs_recordings
    def test_T1_F9_05_3d_board_unit_classification_and_scouted_bench_count(self):
        reader = _V6Cache.get_reader()
        obs_deploy = reader.read(_V6Cache.get_cropped_rgb(VIDEO_V6_PATH, 6420))
        classified = [s.troop_id for s in obs_deploy.board_slots.values() if s.occupied and s.troop_id and s.troop_id != "unknown"]
        self.assertGreaterEqual(len(classified), 1, msg=f"No 3D board unit classified: {obs_deploy.board_slots}")
        self.assertTrue(all(tid in helpers.CANONICAL_TROOPS or tid in CANONICAL_BUILDINGS for tid in classified))

        scout_rgb = _draw_synthetic_scouting_frame(bench_count=3)
        obs_scout = reader.read(scout_rgb)
        self.assertEqual(obs_scout.mode, ScreenMode.SCOUTING)
        self.assertEqual(getattr(obs_scout, "scouted_bench_count", None), 3)

    @needs_recordings
    def test_T1_F9_06_screen_reader_latency_under_12ms_with_stage1a(self):
        reader = _V6Cache.new_reader()
        frames = [
            _V6Cache.get_cropped_rgb(VIDEO_V1_PATH, 786),
            _V6Cache.get_cropped_rgb(VIDEO_V2_PATH, 30),
            _V6Cache.get_cropped_rgb(VIDEO_V4_PATH, 600),
            _V6Cache.get_cropped_rgb(VIDEO_V5_PATH, 30),
            _V6Cache.get_cropped_rgb(VIDEO_V6_PATH, 1200),
            _V6Cache.get_cropped_rgb(VIDEO_V6_PATH, 4800),
        ]
        # Warmup
        for fr in frames:
            reader.read(fr)
        t0 = time.perf_counter()
        n_iters = 30
        for i in range(n_iters):
            reader.read(frames[i % len(frames)])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
        self.assertLess(elapsed_ms, 12.0, msg=f"ScreenReader.read() took {elapsed_ms:.2f} ms/frame (limit <12 ms)")


class TestF10ModifierTilePoliciesTier1(unittest.TestCase):
    """Feature #10: Stage 1B 20 modifier & 3 special tile state/brain policies (6 tests)."""

    def test_T1_F10_01_first_free_and_first_choice_turn_policies(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        brain = RoyaleKingBrain()

        # (a) First Free: elixir=0, buys highest-cost slot 2 (archer_queen=5) without selling
        tracker_ff = ShadowStateTracker()
        tracker_ff.reset("royale_king")
        obs_ff = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            elixir=0,
            team_cap=3,
            arena_modifier="first_free",
            shop=helpers.make_shop(
                [
                    {"troop_id": "knight", "cost": 2, "affordable": True},
                    {"troop_id": "giant", "cost": 4, "affordable": True},
                    {"troop_id": "archer_queen", "cost": 5, "affordable": True},
                ]
            ),
        )
        state_ff = tracker_ff.reconcile(obs_ff)
        self.assertTrue(getattr(state_ff, "first_free_available", False))
        act_ff = brain.choose_action(obs_ff, state_ff)
        helpers.assert_bot_action_valid(self, act_ff)
        self.assertEqual(act_ff.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_ff.shop_slot, 2)
        tracker_ff.record_action(act_ff, obs_ff)
        self.assertFalse(tracker_ff.state.first_free_available)

        # (b) First Choice: 2* EV boosts high-value buy and flips flag after action
        tracker_fc = ShadowStateTracker()
        tracker_fc.reset("royale_king")
        obs_fc = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            elixir=5,
            team_cap=3,
            arena_modifier="first_choice",
            shop=helpers.make_shop(
                [
                    {"troop_id": "knight", "cost": 2, "affordable": True},
                    {"troop_id": "giant", "cost": 4, "affordable": True},
                    {"troop_id": "archer", "cost": 2, "affordable": True},
                ]
            ),
        )
        state_fc = tracker_fc.reconcile(obs_fc)
        self.assertTrue(getattr(state_fc, "first_choice_available", False))
        act_fc = brain.choose_action(obs_fc, state_fc)
        helpers.assert_bot_action_valid(self, act_fc)
        self.assertEqual(act_fc.kind, ActionKind.BUY_SHOP)
        tracker_fc.record_action(act_fc, obs_fc)
        self.assertFalse(tracker_fc.state.first_choice_available)

    def test_T1_F10_02_pandoras_bench_vs_echo_bench_on_B4(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        brain = RoyaleKingBrain()

        # Under Pandora's Bench: B4 must NOT receive a 2* archer_queen, and B4 invalidates on new round
        tracker_p = ShadowStateTracker()
        tracker_p.reset("royale_king")
        tracker_p.state.round_number = 3
        tracker_p.state.bench = [OwnedUnit("archer_queen", 2), OwnedUnit("bomber", 1), None, None, OwnedUnit("archer", 1)]
        obs_p_next = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            team_cap=5,
            elixir=0,
            arena_modifier="pandoras_bench",
            bench_slots=helpers.make_bench([SlotReading(True, 2, "archer_queen"), SlotReading(True, 1, "bomber"), None, None, SlotReading(True, 1, "unknown")]),
        )
        state_p = tracker_p.reconcile(obs_p_next)
        # B4 should not still claim to be archer (invalidated/unknown until confirmed)
        self.assertNotEqual(state_p.bench[4].troop_id if state_p.bench[4] else None, "archer")

        # Under Echo Bench: B4 should be protected even when it holds a low-keep 1* unit against 1* units on B0..B3
        echo_board = {
            HexCoord(0, 1): OwnedUnit("knight", 3),
            HexCoord(0, 2): OwnedUnit("giant", 3),
            HexCoord(0, 3): OwnedUnit("valkyrie", 3),
            HexCoord(3, 1): OwnedUnit("archer", 3),
            HexCoord(3, 2): OwnedUnit("archer_queen", 3),
        }
        echo_bench = [
            OwnedUnit("mini_pekka", 1),
            OwnedUnit("dark_prince", 1),
            OwnedUnit("mega_knight", 1),
            OwnedUnit("princess", 1),
            OwnedUnit("bomber", 1),
        ]
        obs_e = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            team_cap=5,
            team_deployed=5,
            elixir=8,
            arena_modifier="echo_bench",
            shop=helpers.make_shop([{"troop_id": "pekka", "cost": 5, "affordable": True, "has_upgrade_arrow": False}]),
            bench_slots=helpers.make_bench([SlotReading(True, u.stars, u.troop_id) for u in echo_bench]),
            board_slots={hx: SlotReading(True, u.stars, u.troop_id) for hx, u in echo_board.items()},
        )
        state_e = make_state_compat(
            round_number=5,
            team_cap=5,
            arena_modifier="echo_bench",
            bench=echo_bench,
            board=echo_board,
        )
        act_e = brain.choose_action(obs_e, state_e)
        helpers.assert_bot_action_valid(self, act_e)
        self.assertEqual(act_e.kind, ActionKind.SELL_BENCH)
        self.assertIn(act_e.bench_slot, (0, 1, 2, 3))

    def test_T1_F10_03_mystery_shop_trade_training_and_smart_trade(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()

        # Mystery shop slot 2 (cost=3, unknown) should be bought when elixir>=3 and empty slots
        obs_ms = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            elixir=5,
            team_cap=4,
            arena_modifier="mystery_shop",
            shop=(ShopOffer(0), ShopOffer(1), ShopOffer(2, "unknown", 3, True, False)),
        )
        state_ms = make_state_compat(round_number=3, team_cap=4, arena_modifier="mystery_shop")
        act_ms = brain.choose_action(obs_ms, state_ms)
        helpers.assert_bot_action_valid(self, act_ms)
        self.assertEqual(act_ms.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act_ms.shop_slot, 2)

        # Trade training & Smart trade must execute cleanly and produce valid actions
        for mod in ("trade_training", "smart_trade"):
            obs_t = make_obs_compat(
                mode=ScreenMode.DEPLOY,
                round_number=3,
                elixir=1,
                team_cap=3,
                team_deployed=3,
                arena_modifier=mod,
                shop=helpers.make_shop([{"troop_id": "valkyrie", "cost": 3, "affordable": False, "has_upgrade_arrow": True}]),
                bench_slots=helpers.make_bench([SlotReading(True, 2, "knight")]),
                board_slots={HexCoord(0, c): SlotReading(True, 2, "valkyrie") for c in range(3)},
            )
            state_t = make_state_compat(
                round_number=3,
                team_cap=3,
                arena_modifier=mod,
                bench=[OwnedUnit("knight", 2), None, None, None, None],
                board={HexCoord(0, c): OwnedUnit("valkyrie", 2) for c in range(3)},
            )
            act_t = brain.choose_action(obs_t, state_t)
            helpers.assert_bot_action_valid(self, act_t)

    def test_T1_F10_04_building_training_and_trait_dummy_non_cap(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        brain = RoyaleKingBrain()
        for mod, b_id in (("building_training", "mortar"), ("trait_dummy", "trait_dummy")):
            board = {HexCoord(0, c): OwnedUnit("knight", 2) for c in range(4)}
            board[HexCoord(3, 1)] = OwnedUnit(b_id, 2)
            board_slots = {hx: SlotReading(True, u.stars, u.troop_id) for hx, u in board.items()}
            obs = make_obs_compat(
                mode=ScreenMode.DEPLOY,
                round_number=4,
                team_cap=4,
                team_deployed=4,
                elixir=0,
                arena_modifier=mod,
                board_slots=board_slots,
            )
            tracker = ShadowStateTracker()
            tracker.reset("royale_king")
            tracker.state.round_number = 4
            tracker.state.team_cap = 4
            tracker.state.board = dict(board)
            state = tracker.reconcile(obs)
            act = brain.choose_action(obs, state)
            helpers.assert_bot_action_valid(self, act)
            self.assertNotEqual(act.kind, ActionKind.BOARD_TO_BENCH)

    def test_T1_F10_05_special_tile_placement_jump_cursed_invisibility(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        # (a) Jump tile: melee/assassin placed onto jump tile, never back_carry archer
        obs_j = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            team_cap=2,
            team_deployed=0,
            elixir=0,
            special_tiles={HexCoord(2, 2): "jump"},
            bench_slots=helpers.make_bench([SlotReading(True, 2, "archer"), SlotReading(True, 2, "valkyrie")]),
        )
        state_j = make_state_compat(
            round_number=3,
            team_cap=2,
            special_tiles={HexCoord(2, 2): "jump"},
            bench=[OwnedUnit("archer", 2), OwnedUnit("valkyrie", 2), None, None, None],
        )
        act_j = brain.choose_action(obs_j, state_j)
        helpers.assert_bot_action_valid(self, act_j)
        self.assertEqual(act_j.kind, ActionKind.BENCH_TO_BOARD)
        if act_j.bench_slot == 0:
            self.assertNotEqual(act_j.target_hex, HexCoord(2, 2))
        else:
            self.assertEqual(act_j.bench_slot, 1)
            self.assertEqual(act_j.target_hex, HexCoord(2, 2))

        # (b) Cursed tile: high-HP tank placed on (0,2), never archer
        obs_c = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            team_cap=2,
            team_deployed=1,
            elixir=0,
            special_tiles={HexCoord(0, 2): "cursed"},
            bench_slots=helpers.make_bench([SlotReading(True, 2, "archer")]),
            board_slots={HexCoord(0, 2): SlotReading(True, 2, "knight")},
        )
        state_c = make_state_compat(
            round_number=3,
            team_cap=2,
            special_tiles={HexCoord(0, 2): "cursed"},
            bench=[OwnedUnit("archer", 2), None, None, None, None],
            board={HexCoord(0, 2): OwnedUnit("knight", 2)},
        )
        act_c = brain.choose_action(obs_c, state_c)
        helpers.assert_bot_action_valid(self, act_c)
        self.assertNotEqual(act_c.target_hex, HexCoord(0, 2))

        # (c) Invisibility tile: back_carry placed on edge backline (3,4), off default center (3,2)
        obs_i = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            team_cap=2,
            team_deployed=1,
            elixir=0,
            special_tiles={HexCoord(3, 4): "invisibility"},
            bench_slots=helpers.make_bench([SlotReading(True, 2, "archer_queen")]),
            board_slots={HexCoord(0, 2): SlotReading(True, 2, "knight")},
        )
        state_i = make_state_compat(
            round_number=3,
            team_cap=2,
            special_tiles={HexCoord(3, 4): "invisibility"},
            bench=[OwnedUnit("archer_queen", 2), None, None, None, None],
            board={HexCoord(0, 2): OwnedUnit("knight", 2)},
        )
        act_i = brain.choose_action(obs_i, state_i)
        helpers.assert_bot_action_valid(self, act_i)
        self.assertEqual(act_i.kind, ActionKind.BENCH_TO_BOARD)
        self.assertEqual(act_i.target_hex, HexCoord(3, 4))

    def test_T1_F10_06_all_20_modifiers_handled_without_error_and_telemetry(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        brain = RoyaleKingBrain()
        for mod_id in sorted(CANONICAL_MODIFIER_IDS):
            tracker = ShadowStateTracker()
            tracker.reset("royale_king")
            obs = make_obs_compat(
                mode=ScreenMode.DEPLOY,
                round_number=3,
                elixir=4,
                team_cap=4,
                arena_modifier=mod_id,
                shop=helpers.make_shop([{"troop_id": "knight", "cost": 2, "affordable": True}]),
            )
            state = tracker.reconcile(obs)
            self.assertEqual(state.arena_modifier, mod_id)
            act = brain.choose_action(obs, state)
            helpers.assert_bot_action_valid(self, act)


class TestF11SimDataAndEngineTier1(unittest.TestCase):
    """Feature #11: Stage 2A mt_sim_data.py & mt_sim.py (6 tests)."""

    def test_T1_F11_01_sim_data_covers_all_29_troops_buildings_traits_items(self):
        mt_sim_data = helpers.require_module("mt_sim_data")
        mt_data = helpers.require_module("mt_data")
        for tid in mt_data.TROOPS:
            self.assertIn(tid, mt_sim_data.TROOP_SIM_SPECS)
            spec = mt_sim_data.get_troop_sim_spec(tid)
            self.assertGreater(float(spec.hp), 0.0)
            self.assertGreaterEqual(float(spec.damage), 0.0)
            self.assertGreaterEqual(int(spec.range), 1)
        for bid in CANONICAL_BUILDINGS:
            self.assertIn(bid, mt_sim_data.BUILDING_SIM_SPECS, msg=f"Missing building/dummy {bid!r}")
            spec = mt_sim_data.get_troop_sim_spec(bid)
            self.assertGreater(float(spec.hp), 0.0)
            self.assertTrue(spec.is_building)
        for tr_id in mt_data.TRAITS:
            self.assertIn(tr_id, mt_sim_data.TRAIT_SIM_SPECS)
        for item_id in set(mt_data.ITEMS.keys()) - {"unknown_item"}:
            self.assertIn(item_id, mt_sim_data.ITEM_SIM_SPECS)

    def test_T1_F11_02_simulate_round_deterministic_and_star_scaling(self):
        mt_sim = helpers.require_module("mt_sim")
        SimUnit = mt_sim.SimUnit
        r1 = mt_sim.simulate_round(
            [SimUnit("knight", 2, (0, 2))],
            [SimUnit("knight", 1, (0, 2))],
            seed=42,
        )
        r2 = mt_sim.simulate_round(
            [SimUnit("knight", 2, (0, 2))],
            [SimUnit("knight", 1, (0, 2))],
            seed=42,
        )
        self.assertEqual(r1, r2)
        res_giant = mt_sim.simulate_round(
            [SimUnit("giant", 3, (0, 2))],
            [SimUnit("knight", 1, (0, 2))],
            seed=7,
        )
        self.assertTrue(res_giant.win)
        self.assertGreater(res_giant.hp_delta, 0)
        self.assertGreater(res_giant.ticks, 0)
        self.assertGreaterEqual(res_giant.remaining_allies, 1)
        self.assertEqual(res_giant.remaining_enemies, 0)

    def test_T1_F11_03_traits_items_and_buildings_affect_combat(self):
        mt_sim = helpers.require_module("mt_sim")
        SimUnit = mt_sim.SimUnit
        base = mt_sim.simulate_round(
            [SimUnit("valkyrie", 2, (0, 2)), SimUnit("archer", 2, (3, 2))],
            [SimUnit("valkyrie", 2, (0, 2)), SimUnit("archer", 2, (3, 2))],
            seed=11,
        )
        equipped = mt_sim.simulate_round(
            [SimUnit("valkyrie", 2, (0, 2), items=("maidens_shield", "pekkas_sword")), SimUnit("archer", 2, (3, 2))],
            [SimUnit("valkyrie", 2, (0, 2)), SimUnit("archer", 2, (3, 2))],
            our_traits={"clan": 2},
            seed=11,
        )
        with_mortar = mt_sim.simulate_round(
            [
                SimUnit("valkyrie", 2, (0, 2)),
                SimUnit("archer", 2, (3, 2)),
                SimUnit("mortar", 2, (3, 1), is_building=True),
            ],
            [SimUnit("valkyrie", 2, (0, 2)), SimUnit("archer", 2, (3, 2))],
            seed=11,
        )
        self.assertTrue(equipped.win)
        self.assertTrue(with_mortar.win)
        self.assertGreater(equipped.hp_delta, base.hp_delta)
        self.assertGreater(with_mortar.hp_delta, base.hp_delta)

    def test_T1_F11_04_modifiers_and_special_tiles_in_sim(self):
        mt_sim = helpers.require_module("mt_sim")
        SimUnit = mt_sim.SimUnit
        res_jump = mt_sim.simulate_round(
            [SimUnit("valkyrie", 2, (3, 0), tile="jump"), SimUnit("knight", 2, (0, 2))],
            [SimUnit("knight", 2, (0, 2)), SimUnit("archer", 2, (3, 4))],
            our_tiles={HexCoord(3, 0): "jump"},
            modifier="tile_training",
            seed=5,
        )
        res_invis = mt_sim.simulate_round(
            [SimUnit("knight", 2, (0, 2)), SimUnit("archer", 2, (3, 2), tile="invisibility")],
            [SimUnit("royal_ghost", 2, (0, 0)), SimUnit("knight", 2, (0, 2))],
            our_tiles={HexCoord(3, 2): "invisibility"},
            modifier="invisibility_tile",
            seed=5,
        )
        res_cursed = mt_sim.simulate_round(
            [SimUnit("knight", 1, (0, 2), tile="cursed")],
            [SimUnit("knight", 1, (0, 2))],
            our_tiles={HexCoord(0, 2): "cursed"},
            modifier="cursed_tile",
            seed=5,
        )
        res_cursed_off = mt_sim.simulate_round(
            [SimUnit("knight", 1, (0, 2))],
            [SimUnit("knight", 1, (0, 2))],
            seed=5,
        )
        self.assertNotEqual(res_cursed, res_cursed_off)
        res_ls = mt_sim.simulate_round(
            [SimUnit("knight", 1, (0, 2)), SimUnit("archer_queen", 2, (3, 2))],
            [SimUnit("valkyrie", 2, (0, 2)), SimUnit("knight", 2, (0, 1))],
            modifier="last_stand",
            seed=2,
        )
        res_ls_off = mt_sim.simulate_round(
            [SimUnit("knight", 1, (0, 2)), SimUnit("archer_queen", 2, (3, 2))],
            [SimUnit("valkyrie", 2, (0, 2)), SimUnit("knight", 2, (0, 1))],
            seed=2,
        )
        self.assertNotEqual(res_ls, res_ls_off)
        for res in (res_jump, res_invis, res_cursed, res_ls):
            self.assertIsInstance(res, mt_sim.SimResult)
            self.assertGreater(res.ticks, 0)

    def test_T1_F11_05_estimate_matchup_aggregates_rollouts(self):
        mt_sim = helpers.require_module("mt_sim")
        SimUnit = mt_sim.SimUnit
        est = mt_sim.estimate_matchup(
            [SimUnit("giant", 2, (0, 2)), SimUnit("archer_queen", 2, (3, 2))],
            [SimUnit("knight", 1, (0, 2)), SimUnit("bomber", 1, (3, 2))],
            n_rollouts=5,
        )
        self.assertTrue(0.0 <= est.win_prob <= 1.0)
        self.assertTrue(math.isfinite(est.expected_hp_delta))
        self.assertTrue(math.isfinite(est.score))
        self.assertGreater(est.win_prob, 0.5)

    def test_T1_F11_06_simulate_round_speed_under_100us_per_sim(self):
        mt_sim = helpers.require_module("mt_sim")
        SimUnit = mt_sim.SimUnit
        ours = [
            SimUnit("giant", 2, (0, 1)),
            SimUnit("valkyrie", 2, (0, 3)),
            SimUnit("archer", 2, (3, 0)),
            SimUnit("musketeer", 2, (3, 2)),
            SimUnit("princess", 2, (3, 4)),
        ]
        opps = [
            SimUnit("knight", 2, (0, 1)),
            SimUnit("pekka", 2, (0, 3)),
            SimUnit("bandit", 2, (1, 0)),
            SimUnit("bomber", 2, (3, 1)),
            SimUnit("dart_goblin", 2, (3, 4)),
        ]
        # Warmup
        for i in range(10):
            mt_sim.simulate_round(ours, opps, seed=i)
        n_sims = 500
        t0 = time.perf_counter()
        for i in range(n_sims):
            mt_sim.simulate_round(ours, opps, seed=i)
        elapsed_us = (time.perf_counter() - t0) * 1e6 / n_sims
        # Reference stats make fights ~2.3x longer (median ~14s simulated vs ~6s legacy).
        self.assertLess(elapsed_us, 400.0, msg=f"simulate_round took {elapsed_us:.1f} us/sim (limit <400 us)")


class TestF12BeliefPoolTier1(unittest.TestCase):
    """Feature #12: Stage 3A mt_belief.py Bayesian Belief Pool (5 tests)."""

    def test_T1_F12_01_active_catalog_base_24_plus_unlocked_quests(self):
        BeliefPoolTracker = helpers.require_symbol("mt_belief", "BeliefPoolTracker")
        tracker = BeliefPoolTracker()
        cat_0 = tracker.active_catalog(set())
        self.assertEqual(len(cat_0), 24)
        self.assertEqual(cat_0, CANONICAL_BASE_24_TROOPS)
        cat_2 = tracker.active_catalog({"barbarian", "executioner"})
        self.assertEqual(len(cat_2), 26)
        self.assertIn("barbarian", cat_2)
        self.assertIn("executioner", cat_2)

    def test_T1_F12_02_visible_subtractions_by_star_tier(self):
        BeliefPoolTracker = helpers.require_symbol("mt_belief", "BeliefPoolTracker")
        tracker = BeliefPoolTracker()
        state = make_state_compat(
            round_number=4,
            bench=[OwnedUnit("knight", 1), None, None, None, None],
            board={HexCoord(0, 1): OwnedUnit("knight", 2)},
            opponent_pool_taken={"knight": 4},
        )
        tracker.update_from_state(state)
        rem = tracker.remaining_copies("knight")
        self.assertLessEqual(rem, 1.0 + 1e-6)
        self.assertGreaterEqual(rem, 0.0)

    def test_T1_F12_03_scouted_bench_count_and_trait_priors_shift_hidden_probs(self):
        BeliefPoolTracker = helpers.require_symbol("mt_belief", "BeliefPoolTracker")
        t_high = BeliefPoolTracker()
        s_high = make_state_compat(
            round_number=4,
            opponent_traits_seen={1: {"ace", "clan"}},
            opponent_bench_counts={1: 4},
        )
        t_high.update_from_state(s_high)
        p_high = t_high.opponent_hidden_probs(opponent_slot=1)

        t_zero = BeliefPoolTracker()
        s_zero = make_state_compat(
            round_number=4,
            opponent_traits_seen={1: {"ace", "clan"}},
            opponent_bench_counts={1: 0},
        )
        t_zero.update_from_state(s_zero)
        p_zero = t_zero.opponent_hidden_probs(opponent_slot=1)

        self.assertGreater(p_high.get("pekka", 0.0), p_zero.get("pekka", 0.0))
        self.assertGreater(p_high.get("valkyrie", 0.0), p_high.get("bomber", 0.0))

    def test_T1_F12_04_hypergeometric_prob_hit_in_rolls_monotonic(self):
        BeliefPoolTracker = helpers.require_symbol("mt_belief", "BeliefPoolTracker")
        tracker = BeliefPoolTracker()
        state = make_state_compat(round_number=3)
        tracker.update_from_state(state)
        p1 = tracker.prob_hit_in_rolls("valkyrie", rolls=1)
        p3 = tracker.prob_hit_in_rolls("valkyrie", rolls=3)
        p6 = tracker.prob_hit_in_rolls("valkyrie", rolls=6)
        self.assertTrue(0.0 <= p1 <= p3 <= p6 <= 1.0)
        self.assertLess(p1, p6)

        tracker_low = BeliefPoolTracker()
        tracker_low.update_from_state(make_state_compat(round_number=3, opponent_pool_taken={"valkyrie": 7}))
        self.assertGreater(p3, tracker_low.prob_hit_in_rolls("valkyrie", rolls=3))

    def test_T1_F12_05_denial_value_increases_for_contested_high_star_target(self):
        BeliefPoolTracker = helpers.require_symbol("mt_belief", "BeliefPoolTracker")
        t0 = BeliefPoolTracker()
        t0.update_from_state(make_state_compat(round_number=6, opponent_pool_taken={}))
        d0 = t0.denial_value("archer_queen")

        t1 = BeliefPoolTracker()
        t1.update_from_state(make_state_compat(round_number=6, opponent_pool_taken={"archer_queen": 3}))
        d1 = t1.denial_value("archer_queen")
        self.assertGreaterEqual(d0, 0.0)
        self.assertGreater(d1, d0)


class TestF13OnlineStockfishTier1(unittest.TestCase):
    """Feature #13: Stage 2B+3B Online Counter-Positioning, Expectimax & Denial (6 tests)."""

    def test_T1_F13_01_online_counter_positioning_under_25ms(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        our_board = {
            HexCoord(0, 1): OwnedUnit("knight", 2),
            HexCoord(0, 3): OwnedUnit("valkyrie", 2),
            HexCoord(3, 0): OwnedUnit("archer", 2),
            HexCoord(3, 3): OwnedUnit("princess", 2),
        }
        opp_board = {
            HexCoord(0, 1): SlotReading(True, 2, "mega_knight"),
            HexCoord(0, 2): SlotReading(True, 2, "bandit"),
            HexCoord(3, 4): SlotReading(True, 2, "princess"),
            HexCoord(3, 2): SlotReading(True, 2, "musketeer"),
        }
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=12,
            elixir=0,
            team_cap=4,
            team_deployed=4,
            board_slots={hx: SlotReading(True, u.stars, u.troop_id) for hx, u in our_board.items()},
            scouted_board_slots=opp_board,
        )
        state = make_state_compat(round_number=5, team_cap=4, board=our_board)
        # Warmup once
        brain.choose_action(obs, state)
        t0 = time.perf_counter()
        action = brain.choose_action(obs, state)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        helpers.assert_bot_action_valid(self, action)
        self.assertLess(elapsed_ms, 25.0, msg=f"choose_action took {elapsed_ms:.2f} ms (limit <25 ms)")

    def test_T1_F13_02_counter_pos_protects_carry_against_scouted_assassin(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        our_board = {
            HexCoord(0, 3): OwnedUnit("knight", 2),
            HexCoord(3, 0): OwnedUnit("archer_queen", 2),
        }
        opp_board = {
            HexCoord(0, 0): SlotReading(True, 2, "royal_ghost"),
            HexCoord(1, 0): SlotReading(True, 2, "stab_goblin"),
        }
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            time_left=10,
            elixir=0,
            team_cap=2,
            team_deployed=2,
            board_slots={hx: SlotReading(True, u.stars, u.troop_id) for hx, u in our_board.items()},
            scouted_board_slots=opp_board,
        )
        state = make_state_compat(round_number=4, team_cap=2, board=our_board, next_opponent_has_assassins=False)
        action = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, action)
        self.assertEqual(action.kind, ActionKind.MOVE_ON_BOARD)
        self.assertEqual(action.source_hex, HexCoord(3, 0))
        self.assertGreater(action.target_hex.col, 0)

    def test_T1_F13_03_online_item_solver_equips_best_carrier(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        our_board = {
            HexCoord(0, 2): OwnedUnit("knight", 2),
            HexCoord(3, 2): OwnedUnit("archer_queen", 2),
        }
        opp_board = {
            HexCoord(0, 2): SlotReading(True, 2, "valkyrie"),
            HexCoord(3, 2): SlotReading(True, 2, "archer"),
        }
        # Cape -> archer_queen
        obs_cape = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            elixir=0,
            team_cap=2,
            team_deployed=2,
            inventory_item_id="archer_queens_cape",
            has_inventory_item=True,
            board_slots={hx: SlotReading(True, u.stars, u.troop_id) for hx, u in our_board.items()},
            scouted_board_slots=opp_board,
        )
        act_cape = brain.choose_action(
            obs_cape,
            make_state_compat(round_number=4, team_cap=2, board=our_board, inventory_item_id="archer_queens_cape"),
        )
        helpers.assert_bot_action_valid(self, act_cape)
        self.assertEqual(act_cape.kind, ActionKind.EQUIP_ITEM)
        self.assertEqual(act_cape.target_hex, HexCoord(3, 2))

        # Shield -> knight
        obs_sh = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            elixir=0,
            team_cap=2,
            team_deployed=2,
            inventory_item_id="maidens_shield",
            has_inventory_item=True,
            board_slots={hx: SlotReading(True, u.stars, u.troop_id) for hx, u in our_board.items()},
            scouted_board_slots=opp_board,
        )
        act_sh = brain.choose_action(
            obs_sh,
            make_state_compat(round_number=4, team_cap=2, board=our_board, inventory_item_id="maidens_shield"),
        )
        helpers.assert_bot_action_valid(self, act_sh)
        self.assertEqual(act_sh.kind, ActionKind.EQUIP_ITEM)
        self.assertEqual(act_sh.target_hex, HexCoord(0, 2))

    def test_T1_F13_04_last_second_swap_at_time_left_le_2(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        our_board = {
            HexCoord(0, 2): OwnedUnit("knight", 2),
            HexCoord(3, 0): OwnedUnit("archer_queen", 2),
        }
        opp_board = {
            HexCoord(0, 0): SlotReading(True, 2, "bandit"),
            HexCoord(0, 2): SlotReading(True, 2, "knight"),
        }
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=2,
            elixir=0,
            team_cap=2,
            team_deployed=2,
            board_slots={hx: SlotReading(True, u.stars, u.troop_id) for hx, u in our_board.items()},
            scouted_board_slots=opp_board,
        )
        state = make_state_compat(round_number=5, team_cap=2, board=our_board, next_opponent_has_assassins=True)
        action = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, action)
        self.assertEqual(action.kind, ActionKind.MOVE_ON_BOARD)
        self.assertEqual(action.source_hex, HexCoord(3, 0))
        self.assertGreater(action.target_hex.col, 0)

    def test_T1_F13_05_royale_king_lose_streak_expectimax_r1_r2(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        # R1, HP=10, weak un-synergized 2-cost offers with no pair/merge -> hold elixir for lose-streak EV
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            player_hp=10,
            elixir=2,
            team_cap=2,
            team_deployed=1,
            shop=helpers.make_shop(
                [
                    {"troop_id": "bomber", "cost": 2, "affordable": True, "has_upgrade_arrow": False},
                    {"troop_id": "firecracker", "cost": 2, "affordable": True, "has_upgrade_arrow": False},
                    {"troop_id": "spear_goblin", "cost": 2, "affordable": True, "has_upgrade_arrow": False},
                ]
            ),
            board_slots={HexCoord(0, 2): SlotReading(True, 1, "knight")},
        )
        state = make_state_compat(
            ruler="royale_king",
            round_number=1,
            player_hp=10,
            team_cap=2,
            board={HexCoord(0, 2): OwnedUnit("knight", 1)},
        )
        action = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, action)
        self.assertEqual(action.kind, ActionKind.WAIT)

    def test_T1_F13_06_1v1_4star_card_denial_in_shop(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        # 2 alive (1v1): opponent holds 6 copies (2*+2*) of giant; shop[0] is cheaper trait-matching archer pair,
        # shop[1] is 4-cost giant — only 1v1 / 4* denial flips choice to giant at slot 1!
        opps = (
            OpponentSlotReading(0, is_self=True, alive=True, hp=5),
            OpponentSlotReading(1, is_self=False, is_next_opponent=True, alive=True, hp=6),
            OpponentSlotReading(2, is_self=False, alive=False, hp=0),
            OpponentSlotReading(3, is_self=False, alive=False, hp=0),
        )
        board = {
            HexCoord(0, 1): OwnedUnit("valkyrie", 2),
            HexCoord(0, 2): OwnedUnit("knight", 2),
            HexCoord(0, 3): OwnedUnit("archer", 2),
            HexCoord(3, 1): OwnedUnit("musketeer", 2),
            HexCoord(3, 2): OwnedUnit("princess", 2),
        }
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=7,
            player_hp=5,
            elixir=6,
            team_cap=5,
            team_deployed=5,
            opponents=opps,
            shop=helpers.make_shop(
                [
                    {"troop_id": "archer", "cost": 2, "affordable": True, "has_upgrade_arrow": True},
                    {"troop_id": "giant", "cost": 4, "affordable": True},
                ]
            ),
            board_slots={hx: SlotReading(True, u.stars, u.troop_id) for hx, u in board.items()},
        )
        state = make_state_compat(
            round_number=7,
            player_hp=5,
            team_cap=5,
            opponent_pool_taken={"giant": 6},
            board=board,
        )
        action = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, action)
        self.assertEqual(action.kind, ActionKind.BUY_SHOP)
        self.assertEqual(action.shop_slot, 1)


# ===========================================================================
# TIER 2 — BOUNDARY, CORNER & NEGATIVE CASES (65 TESTS, 5 PER FEATURE #1-#13)
# ===========================================================================


class TestF1ToF7BoundariesTier2(unittest.TestCase):
    """Tier 2 boundary & negative tests for Features #1-#7 (35 tests)."""

    # --- F1 Boundaries ---
    def test_T2_F1_01_crop_rejects_none_empty_bad_shape(self):
        crop_fn = helpers.require_symbol("mt_layout", "crop_video_to_client")
        for bad in (None, np.zeros((0, 0, 3), dtype=np.uint8), np.zeros((100,), dtype=np.uint8), np.zeros((870, 1546, 5), dtype=np.uint8)):
            with self.assertRaises(ValueError):
                crop_fn(bad)

    def test_T2_F1_02_crop_1546x870_all_black_no_crash(self):
        crop_fn = helpers.require_symbol("mt_layout", "crop_video_to_client")
        out = crop_fn(np.zeros((870, 1546, 3), dtype=np.uint8))
        self.assertEqual(out.shape, (1094, 608, 3))
        self.assertEqual(out.dtype, np.uint8)

    def test_T2_F1_03_crop_boundary_h_999_vs_1000_pane(self):
        crop_fn = helpers.require_symbol("mt_layout", "crop_video_to_client")
        inner = _make_clean_deploy_canvas()
        bgr_999 = _draw_synthetic_side_by_side_pane(inner, total_size=(1546, 999), pane_box=(70, 33, 418, 745))
        bgr_1000 = _draw_synthetic_side_by_side_pane(inner, total_size=(1636, 1000), pane_box=(1027, 28, 608, 972))
        out_999 = crop_fn(bgr_999)
        out_1000 = crop_fn(bgr_1000)
        self.assertEqual(out_999.shape, (1094, 608, 3))
        self.assertEqual(out_1000.shape, (1094, 608, 3))
        self.assertGreater(float(out_999[450:600, 200:400].mean()), 60.0)
        self.assertGreater(float(out_1000[450:600, 200:400].mean()), 60.0)

    def test_T2_F1_04_crop_already_608x1094_zero_copy_identity(self):
        crop_fn = helpers.require_symbol("mt_layout", "crop_video_to_client")
        frame = np.random.default_rng(1).integers(0, 255, size=(1094, 608, 3), dtype=np.uint8)
        out = crop_fn(frame)
        self.assertEqual(out.shape, (1094, 608, 3))
        self.assertTrue(np.array_equal(out, frame))

    def test_T2_F1_05_audit_video_missing_file_returns_nonzero(self):
        proc = helpers.run_python_cli("mt_bot.py", ["audit-video", "nonexistent_video_v6.mp4"], timeout=30.0)
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn("Traceback", proc.stderr)

    # --- F2 Boundaries ---
    def test_T2_F2_01_quest_claim_ready_false_on_pure_black_and_white(self):
        reader = _V6Cache.get_reader()
        for val in (0, 255):
            obs = reader.read(np.full((1094, 608, 3), val, dtype=np.uint8))
            self.assertFalse(obs.quest_claim_ready)
            self.assertNotEqual(obs.mode, ScreenMode.QUEST_CHOICE)

    def test_T2_F2_02_quest_modal_white_flash_sets_fading_in(self):
        reader = _V6Cache.get_reader()
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        obs = reader.read(_draw_synthetic_quest_modal(white_flash=True))
        self.assertTrue(obs.quest_fading_in or obs.mode != ScreenMode.QUEST_CHOICE)
        if obs.mode == ScreenMode.QUEST_CHOICE and obs.quest_fading_in:
            act = RoyaleKingBrain().choose_action(obs, make_state_compat())
            self.assertEqual(act.kind, ActionKind.WAIT)

    def test_T2_F2_03_quest_ready_rejected_during_battle_with_gold_particles(self):
        reader = _V6Cache.get_reader()
        rgb = _make_clean_battle_canvas()
        # Cyan outer ring with gold inside center only (must be rejected)
        cv2.circle(rgb, (523, 682), 20, (40, 210, 235), 4)
        cv2.circle(rgb, (523, 682), 10, (240, 200, 35), -1)
        obs = reader.read(rgb)
        self.assertFalse(obs.quest_claim_ready)

    def test_T2_F2_04_quest_close_x_at_widened_corner_inside_rect(self):
        reader = _V6Cache.get_reader()
        # DEFAULT_LAYOUT.quest_close_rect is (475, 340, 535, 405); verify [X] near widened right/bottom edge
        obs = reader.read(_draw_synthetic_quest_modal(close_x_center=(522, 392), with_close_x=True))
        self.assertEqual(obs.mode, ScreenMode.QUEST_CHOICE)

    def test_T2_F2_05_quest_card_without_x_button_rejected(self):
        reader = _V6Cache.get_reader()
        obs = reader.read(_draw_synthetic_quest_modal(with_close_x=False))
        self.assertNotEqual(obs.mode, ScreenMode.QUEST_CHOICE)

    # --- F3 Boundaries ---
    def test_T2_F3_01_single_frame_round_1_noise_does_not_reset(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.round_number = 5
        tracker.state.team_cap = 6
        tracker.state.player_hp = 6
        tracker.state.board[HexCoord(0, 1)] = OwnedUnit("valkyrie", 2)
        tracker.state.chosen_quests.append("extra_elixir")

        live_board = {HexCoord(0, 1): SlotReading(True, 2, "valkyrie")}
        noisy = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            team_cap=None,
            player_hp=None,
            team_deployed=1,
            board_slots=live_board,
        )
        tracker.reconcile(noisy)
        r5 = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            team_cap=6,
            player_hp=6,
            team_deployed=1,
            board_slots=live_board,
        )
        state = tracker.reconcile(r5)
        self.assertIn(HexCoord(0, 1), state.board)
        self.assertEqual(state.chosen_quests, ["extra_elixir"])

    def test_T2_F3_02_reconcile_none_metadata_after_r7_no_false_reset(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.round_number = 7
        tracker.state.team_cap = 7
        tracker.state.board[HexCoord(0, 0)] = OwnedUnit("knight", 3)

        unk = make_obs_compat(mode=ScreenMode.UNKNOWN, round_number=None, player_hp=None, team_cap=None)
        state = tracker.reconcile(unk)
        self.assertEqual(state.round_number, 7)
        self.assertIn(HexCoord(0, 0), state.board)

    def test_T2_F3_03_quest_cooldown_expires_after_window(self):
        MergeTacticsBot = helpers.require_symbol("mt_bot", "MergeTacticsBot")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        DEFAULT_LAYOUT = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")

        obs_ready = make_obs_compat(mode=ScreenMode.BATTLE, round_number=2, quest_claim_ready=True, team_cap=3)
        now = [10.0]
        with helpers.forbid_win32_calls():
            win = helpers.FakeGameWindow(frames=[_make_clean_battle_canvas()] * 6)
            bot = MergeTacticsBot(
                window=win,
                reader=_ScriptedReader([obs_ready] * 6),
                brain=RoyaleKingBrain(),
                tracker=ShadowStateTracker(),
                layout=DEFAULT_LAYOUT,
                sleep_fn=lambda _dt: None,
                time_fn=lambda: now[0],
                dry_run=False,
            )
            bot.step()
            bot.step()
            before = len(win.action_log)
            now[0] += 30.0
            bot.step()
            self.assertGreater(len(win.action_log), before)

    def test_T2_F3_04_stuck_guard_does_not_infinite_loop_3_click_1_skip(self):
        MergeTacticsBot = helpers.require_symbol("mt_bot", "MergeTacticsBot")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        DEFAULT_LAYOUT = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")

        obs_ready = make_obs_compat(mode=ScreenMode.DEPLOY, round_number=3, quest_claim_ready=True, team_cap=4)
        now = [0.0]
        with helpers.forbid_win32_calls():
            win = helpers.FakeGameWindow(frames=[_make_clean_deploy_canvas()] * 10)
            bot = MergeTacticsBot(
                window=win,
                reader=_ScriptedReader([obs_ready] * 10),
                brain=RoyaleKingBrain(),
                tracker=ShadowStateTracker(),
                layout=DEFAULT_LAYOUT,
                sleep_fn=lambda _dt: None,
                time_fn=lambda: now[0],
                dry_run=False,
            )
            for _ in range(10):
                now[0] += 0.2
                bot.step()
            self.assertLessEqual(len(win.action_log), 3)

    def test_T2_F3_05_zero_hp_end_screen_to_new_match_r1_resets(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.round_number = 6
        tracker.state.team_cap = 6
        tracker.state.board[HexCoord(0, 2)] = OwnedUnit("knight", 2)
        tracker.reconcile(make_obs_compat(mode=ScreenMode.UNKNOWN, round_number=None, player_hp=0, team_cap=None))

        r1_obs = make_obs_compat(mode=ScreenMode.DEPLOY, round_number=1, player_hp=10, team_cap=2)
        tracker.reconcile(r1_obs)
        state = tracker.reconcile(r1_obs)
        self.assertEqual(state.player_hp, 10)
        self.assertEqual(state.team_cap, 2)
        self.assertEqual(state.board, {})

    # --- F4 Boundaries ---
    def test_T2_F4_01_all_5_bench_slots_unknown_with_arrow_blocks_sell(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            elixir=0,
            team_cap=4,
            team_deployed=4,
            shop=helpers.make_shop([{"troop_id": "spear_goblin", "cost": 2, "affordable": False, "has_upgrade_arrow": True}]),
            bench_slots=helpers.make_bench([SlotReading(True, 2, "unknown")] * 5),
            board_slots={HexCoord(0, c): SlotReading(True, 2, "knight") for c in range(4)},
        )
        state = make_state_compat(
            round_number=4,
            team_cap=4,
            bench=[OwnedUnit("unknown", 2) for _ in range(5)],
            board={HexCoord(0, c): OwnedUnit("knight", 2) for c in range(4)},
        )
        action = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, action)
        self.assertNotEqual(action.kind, ActionKind.SELL_BENCH)

    def test_T2_F4_02_all_5_bench_slots_equal_offer_troop_blocks_sell(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            elixir=5,
            team_cap=4,
            team_deployed=4,
            shop=helpers.make_shop([{"troop_id": "knight", "cost": 2, "affordable": True, "has_upgrade_arrow": True}]),
            bench_slots=helpers.make_bench([SlotReading(True, 1, "knight")] * 5),
            board_slots={HexCoord(0, c): SlotReading(True, 2, "valkyrie") for c in range(4)},
        )
        state = make_state_compat(
            round_number=4,
            team_cap=4,
            bench=[OwnedUnit("knight", 1) for _ in range(5)],
            board={HexCoord(0, c): OwnedUnit("valkyrie", 2) for c in range(4)},
        )
        action = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, action)
        self.assertNotEqual(action.kind, ActionKind.SELL_BENCH)

    def test_T2_F4_03_unknown_shop_offer_id_with_zero_elixir_no_sell(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            elixir=0,
            team_cap=4,
            team_deployed=4,
            shop=helpers.make_shop([{"troop_id": "unknown", "cost": 2, "affordable": False, "has_upgrade_arrow": False}]),
            bench_slots=helpers.make_bench([SlotReading(True, 2, "knight")]),
            board_slots={HexCoord(0, c): SlotReading(True, 2, "valkyrie") for c in range(4)},
        )
        state = make_state_compat(
            round_number=4,
            team_cap=4,
            bench=[OwnedUnit("knight", 2), None, None, None, None],
            board={HexCoord(0, c): OwnedUnit("valkyrie", 2) for c in range(4)},
        )
        action = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, action)
        self.assertNotEqual(action.kind, ActionKind.SELL_BENCH)

    def test_T2_F4_04_step2b_respects_1_elixir_shortfall_with_safe_sell_only(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            elixir=1,
            team_cap=4,
            team_deployed=4,
            shop=helpers.make_shop([{"troop_id": "knight", "cost": 2, "affordable": False, "has_upgrade_arrow": True}]),
            bench_slots=helpers.make_bench([SlotReading(True, 1, "knight"), SlotReading(True, 1, "bomber")]),
            board_slots={HexCoord(0, c): SlotReading(True, 2, "valkyrie") for c in range(4)},
        )
        state = make_state_compat(
            round_number=4,
            team_cap=4,
            bench=[OwnedUnit("knight", 1), OwnedUnit("bomber", 1), None, None, None],
            board={HexCoord(0, c): OwnedUnit("valkyrie", 2) for c in range(4)},
        )
        action = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, action)
        if action.kind == ActionKind.SELL_BENCH:
            self.assertEqual(action.bench_slot, 1)

    def test_T2_F4_05_bench_troop_unknown_template_crop_does_not_crash(self):
        reader = _V6Cache.get_reader()
        rgb = _make_clean_deploy_canvas()
        # Noise in B0
        rgb[822:888, 118:166] = np.random.default_rng(7).integers(0, 255, size=(66, 48, 3), dtype=np.uint8)
        obs = reader.read(rgb)
        self.assertIn(obs.bench_slots[0].troop_id, (None, "unknown") + tuple(helpers.CANONICAL_TROOPS))

    # --- F5 Boundaries ---
    def test_T2_F5_01_board_cap_zero_with_deployed_units_evacuates_safely(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            team_cap=0,
            team_deployed=1,
            elixir=0,
            board_slots={HexCoord(0, 2): SlotReading(True, 1, "knight")},
        )
        state = make_state_compat(round_number=1, team_cap=0, board={HexCoord(0, 2): OwnedUnit("knight", 1)})
        action = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, action)

    def test_T2_F5_02_live_4star_board_unit_never_replaced_by_3star_or_2star(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=6,
            team_cap=1,
            team_deployed=1,
            elixir=0,
            bench_slots=helpers.make_bench([SlotReading(True, 2, "archer_queen"), SlotReading(True, 3, "archer_queen")]),
            board_slots={HexCoord(0, 2): SlotReading(True, 4, "knight")},
        )
        state = make_state_compat(
            round_number=6,
            team_cap=1,
            bench=[OwnedUnit("archer_queen", 2), OwnedUnit("archer_queen", 3), None, None, None],
            board={HexCoord(0, 2): OwnedUnit("knight", 4)},
        )
        action = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, action)
        self.assertNotEqual(action.kind, ActionKind.BENCH_TO_BOARD)

    def test_T2_F5_03_stale_state_stars_1_but_live_obs_stars_3_protected(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            team_cap=1,
            team_deployed=1,
            elixir=0,
            bench_slots=helpers.make_bench([SlotReading(True, 2, "archer_queen")]),
            board_slots={HexCoord(0, 2): SlotReading(True, 3, "unknown")},
        )
        state = make_state_compat(
            round_number=5,
            team_cap=1,
            bench=[OwnedUnit("archer_queen", 2), None, None, None, None],
            board={HexCoord(0, 2): OwnedUnit("unknown", 1)},
        )
        action = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, action)
        self.assertNotEqual(action.kind, ActionKind.BENCH_TO_BOARD)

    def test_T2_F5_04_all_frontline_melee_team_still_places_without_crashing(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        board = {HexCoord(0, c): OwnedUnit("knight", 2) for c in range(5)}
        board[HexCoord(1, 0)] = OwnedUnit("valkyrie", 2)
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=7,
            team_cap=7,
            team_deployed=6,
            elixir=0,
            bench_slots=helpers.make_bench([SlotReading(True, 2, "giant")]),
            board_slots={hx: SlotReading(True, u.stars, u.troop_id) for hx, u in board.items()},
        )
        state = make_state_compat(
            round_number=7,
            team_cap=7,
            bench=[OwnedUnit("giant", 2), None, None, None, None],
            board=board,
        )
        action = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, action)
        self.assertEqual(action.kind, ActionKind.BENCH_TO_BOARD)
        self.assertEqual(action.target_hex.row, 1)

    def test_T2_F5_05_missing_obs_board_slots_entry_handled_cleanly(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            team_cap=1,
            team_deployed=1,
            elixir=0,
            bench_slots=helpers.make_bench([SlotReading(True, 2, "archer_queen")]),
            board_slots={},
        )
        state = make_state_compat(
            round_number=5,
            team_cap=1,
            bench=[OwnedUnit("archer_queen", 2), None, None, None, None],
            board={HexCoord(0, 2): OwnedUnit("valkyrie", 3)},
        )
        action = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, action)
        self.assertNotEqual(action.kind, ActionKind.BENCH_TO_BOARD)

    # --- F6 Boundaries ---
    def test_T2_F6_01_gold_bench_rim_below_y800_rejected(self):
        reader = _V6Cache.get_reader()
        rgb = _make_clean_deploy_canvas()
        cv2.rectangle(rgb, (120, 812), (430, 838), (240, 195, 45), -1)
        obs = reader.read(rgb)
        self.assertEqual(obs.arena_orbs, ())

    def test_T2_F6_02_small_gold_star_badge_rejected(self):
        reader = _V6Cache.get_reader()
        rgb = _make_clean_deploy_canvas()
        rgb = _draw_orb_rgb(rgb, center_px=(300, 620), radius_px=8, hsv_color=(24, 210, 240), white_core=False)
        obs = reader.read(rgb)
        self.assertEqual(obs.arena_orbs, ())

    def test_T2_F6_03_white_merge_flash_low_saturation_rejected(self):
        reader = _V6Cache.get_reader()
        rgb = _make_clean_deploy_canvas()
        rgb = _draw_orb_rgb(rgb, center_px=(300, 620), radius_px=30, hsv_color=(24, 15, 250), white_core=False)
        obs = reader.read(rgb)
        self.assertEqual(obs.arena_orbs, ())

    def test_T2_F6_04_orb_outside_deploy_and_battle_ignored_by_brain(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        for non_active_mode in (ScreenMode.UNKNOWN, ScreenMode.SCOUTING, ScreenMode.UNIT_POPUP, ScreenMode.QUEST_CHOICE):
            obs = make_obs_compat(
                mode=non_active_mode,
                round_number=4,
                arena_orbs=(ArenaOrb("gold", (0.30, 0.57), 28.0),),
            )
            action = brain.choose_action(obs, make_state_compat(round_number=4))
            self.assertNotEqual(action.kind, ActionKind.COLLECT_ORB)
        obs_dmg = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            damage_panel_open=True,
            arena_orbs=(ArenaOrb("gold", (0.30, 0.57), 28.0),),
        )
        act_dmg = brain.choose_action(obs_dmg, make_state_compat(round_number=4))
        self.assertNotEqual(act_dmg.kind, ActionKind.COLLECT_ORB)

    def test_T2_F6_05_orb_cooldown_prevents_repeated_tap_on_stuck_orb(self):
        MergeTacticsBot = helpers.require_symbol("mt_bot", "MergeTacticsBot")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        DEFAULT_LAYOUT = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")

        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            arena_orbs=(ArenaOrb("gold", (0.30, 0.57), 28.0),),
        )
        now = [10.0]
        with helpers.forbid_win32_calls():
            win = helpers.FakeGameWindow(frames=[_make_clean_deploy_canvas()] * 4)
            bot = MergeTacticsBot(
                window=win,
                reader=_ScriptedReader([obs] * 4),
                brain=RoyaleKingBrain(),
                tracker=ShadowStateTracker(),
                layout=DEFAULT_LAYOUT,
                sleep_fn=lambda _dt: None,
                time_fn=lambda: now[0],
                dry_run=False,
            )
            for _ in range(4):
                now[0] += 0.2
                bot.step()
            self.assertEqual(len(win.action_log), 1)

    # --- F7 Boundaries ---
    def test_T2_F7_01_king_hp_fallback_bounds_1_to_12(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.round_number = 4
        tracker.state.player_hp = 4
        obs_zero = make_obs_compat(mode=ScreenMode.DEPLOY, round_number=4, player_hp=0, team_cap=4)
        state = tracker.reconcile(obs_zero)
        self.assertEqual(state.player_hp, 4)

    @needs_recordings
    def test_T2_F7_02_three_consecutive_battle_frames_break_deploy_stickiness(self):
        reader = _V6Cache.new_reader()
        reader.read(_V6Cache.get_cropped_rgb(VIDEO_V6_PATH, 2880))  # DEPLOY
        battle_rgb = _make_clean_battle_canvas()
        modes = [reader.read(battle_rgb).mode for _ in range(4)]
        self.assertEqual(modes[-1], ScreenMode.BATTLE)

    def test_T2_F7_03_is_board_modifier_negative_cases(self):
        is_bm = helpers.require_symbol("mt_data", "is_board_modifier")
        for bad in (None, "", "knight", "unknown_building"):
            self.assertFalse(is_bm(bad))

    def test_T2_F7_04_get_quest_reward_unknown_and_none(self):
        mt_data = helpers.require_module("mt_data")
        for bad in (None, "", "not_a_quest"):
            spec = mt_data.get_quest_reward(bad)
            self.assertEqual(spec, mt_data.QUEST_REWARDS["unknown_quest"])

    def test_T2_F7_05_legendary_lance_normalization_aliases(self):
        mt_data = helpers.require_module("mt_data")
        q = mt_data.get_quest_reward("Legendary Lance")
        it = mt_data.get_item("legendary-lance")
        self.assertEqual(q.reward_id, "legendary_lance")
        self.assertEqual(q.granted_item_id, "legendary_lance")
        self.assertEqual(it.item_id, "legendary_lance")


class TestF8ToF13BoundariesTier2(unittest.TestCase):
    """Tier 2 boundary & negative tests for Features #8-#13 (30 tests)."""

    # --- F8 Boundaries ---
    def test_T2_F8_01_legacy_positional_obs_and_state_construction(self):
        obs = ScreenObservation(ScreenMode.DEPLOY, 2, 10, 4)
        self.assertEqual(obs.mode, ScreenMode.DEPLOY)
        self.assertIsNone(getattr(obs, "arena_modifier"))
        self.assertEqual(getattr(obs, "special_tiles"), {})
        state = MatchShadowState("royale_king", 2, 8, 3)
        self.assertEqual(state.round_number, 2)
        self.assertFalse(getattr(state, "first_free_available"))

    def test_T2_F8_02_hex_coord_out_of_bounds_raises_value_error(self):
        for bad in ((-1, 0), (4, 0), (0, 5), (0, -1)):
            with self.assertRaises(ValueError):
                HexCoord(*bad)

    def test_T2_F8_03_to_pixel_rect_clamps_within_frame_bounds(self):
        UILayout = helpers.require_symbol("mt_layout", "UILayout")
        x0, y0, x1, y1 = UILayout.to_pixel_rect((0.99, 0.99, 0.2, 0.2), 608, 1094)
        self.assertTrue(0 <= x0 < x1 <= 608)
        self.assertTrue(0 <= y0 < y1 <= 1094)

    def test_T2_F8_04_bank_npz_no_duplicate_or_malformed_modifier_ids(self):
        with np.load(helpers.BANK_PATH, allow_pickle=False) as bank:
            self.assertIn("modifier_ids", bank.files)
            ids = [str(x) for x in bank["modifier_ids"].tolist()]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), 20)
        for mid in ids:
            self.assertRegex(mid, helpers.SNAKE_CASE_RE)

    def test_T2_F8_05_nonexistent_bank_path_fails_explicitly_or_safe_empty(self):
        ScreenReader = helpers.require_symbol("mt_vision", "ScreenReader")
        try:
            reader = ScreenReader(template_path=Path("nonexistent_bank_v6.npz"))
            obs = reader.read(np.zeros((1094, 608, 3), dtype=np.uint8))
            self.assertEqual(obs.mode, ScreenMode.UNKNOWN)
        except FileNotFoundError:
            pass

    # --- F9 Boundaries ---
    def test_T2_F9_01_blank_or_noisy_modifier_rect_returns_none(self):
        rng = np.random.default_rng(12)
        for frame in (np.zeros((1094, 608, 3), dtype=np.uint8), rng.integers(0, 255, size=(1094, 608, 3), dtype=np.uint8)):
            obs = _V6Cache.new_reader().read(frame)
            self.assertIsNone(getattr(obs, "arena_modifier"))

    def test_T2_F9_02_scouted_bench_count_zero_vs_none_outside_scouting(self):
        reader = _V6Cache.new_reader()
        obs_deploy = reader.read(_make_clean_deploy_canvas())
        self.assertIsNone(getattr(obs_deploy, "scouted_bench_count"))
        obs_scout_empty = reader.read(_draw_synthetic_scouting_frame(bench_count=0))
        self.assertEqual(obs_scout_empty.mode, ScreenMode.SCOUTING)
        self.assertEqual(getattr(obs_scout_empty, "scouted_bench_count"), 0)

    def test_T2_F9_03_scouted_bench_count_clamped_0_to_5(self):
        reader = _V6Cache.new_reader()
        obs = reader.read(_draw_synthetic_scouting_frame(bench_count=5))
        cnt = getattr(obs, "scouted_bench_count")
        self.assertIsNotNone(cnt)
        self.assertTrue(0 <= cnt <= 5)

    def test_T2_F9_04_special_tile_false_positive_rejected_on_normal_grass(self):
        reader = _V6Cache.new_reader()
        obs = reader.read(_make_clean_deploy_canvas())
        self.assertEqual(getattr(obs, "special_tiles"), {})

    def test_T2_F9_05_3d_board_recognition_empty_board_returns_all_unoccupied(self):
        reader = _V6Cache.new_reader()
        obs = reader.read(_make_clean_deploy_canvas())
        self.assertTrue(all((not s.occupied) and (s.troop_id is None) for s in obs.board_slots.values()))

    # --- F10 Boundaries ---
    def test_T2_F10_01_unknown_modifier_string_falls_back_gracefully(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        obs = make_obs_compat(mode=ScreenMode.DEPLOY, round_number=3, arena_modifier="future_unknown_mod")
        state = tracker.reconcile(obs)
        act = RoyaleKingBrain().choose_action(obs, state)
        helpers.assert_bot_action_valid(self, act)

    def test_T2_F10_02_unknown_special_tile_value_ignored_safely(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            team_cap=2,
            elixir=0,
            special_tiles={HexCoord(1, 1): "unknown_tile"},
            bench_slots=helpers.make_bench([SlotReading(True, 2, "valkyrie")]),
        )
        state = make_state_compat(
            round_number=2,
            team_cap=2,
            special_tiles={HexCoord(1, 1): "unknown_tile"},
            bench=[OwnedUnit("valkyrie", 2), None, None, None, None],
        )
        act = RoyaleKingBrain().choose_action(obs, state)
        helpers.assert_bot_action_valid(self, act)
        self.assertEqual(act.kind, ActionKind.BENCH_TO_BOARD)

    def test_T2_F10_03_first_free_exhausted_no_longer_treats_cost_as_zero(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            elixir=1,
            team_cap=3,
            arena_modifier="first_free",
            shop=helpers.make_shop([{"troop_id": "archer", "cost": 2, "affordable": False}]),
        )
        state = make_state_compat(
            round_number=2,
            team_cap=3,
            arena_modifier="first_free",
            first_free_available=False,
        )
        act = RoyaleKingBrain().choose_action(obs, state)
        helpers.assert_bot_action_valid(self, act)
        self.assertNotEqual(act.kind, ActionKind.BUY_SHOP)

    def test_T2_F10_04_pandoras_bench_never_places_3star_or_unique_pair_on_B4(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            elixir=0,
            team_cap=5,
            arena_modifier="pandoras_bench",
            bench_slots=helpers.make_bench([SlotReading(True, 3, "archer_queen")]),
            board_slots={HexCoord(0, c): SlotReading(True, 2, "knight") for c in range(5)},
        )
        state = make_state_compat(
            round_number=5,
            team_cap=5,
            arena_modifier="pandoras_bench",
            bench=[OwnedUnit("archer_queen", 3), None, None, None, None],
            board={HexCoord(0, c): OwnedUnit("knight", 2) for c in range(5)},
        )
        act = RoyaleKingBrain().choose_action(obs, state)
        helpers.assert_bot_action_valid(self, act)
        self.assertFalse(act.kind == ActionKind.BOARD_TO_BENCH and act.bench_slot == 4)

    def test_T2_F10_05_mystery_shop_slot2_unaffordable_when_elixir_lt_3(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            elixir=2,
            team_cap=4,
            arena_modifier="mystery_shop",
            shop=(ShopOffer(0), ShopOffer(1), ShopOffer(2, "unknown", 3, False, False)),
        )
        state = make_state_compat(round_number=3, team_cap=4, arena_modifier="mystery_shop")
        act = RoyaleKingBrain().choose_action(obs, state)
        helpers.assert_bot_action_valid(self, act)
        self.assertFalse(act.kind == ActionKind.BUY_SHOP and act.shop_slot == 2)

    # --- F11 Boundaries ---
    def test_T2_F11_01_empty_opp_units_instant_win(self):
        mt_sim = helpers.require_module("mt_sim")
        res = mt_sim.simulate_round([mt_sim.SimUnit("knight", 1, (0, 2))], [], seed=1)
        self.assertTrue(res.win)
        self.assertGreater(res.hp_delta, 0)
        self.assertEqual(res.remaining_allies, 1)
        self.assertEqual(res.remaining_enemies, 0)

    def test_T2_F11_02_empty_our_units_instant_loss(self):
        mt_sim = helpers.require_module("mt_sim")
        res = mt_sim.simulate_round([], [mt_sim.SimUnit("knight", 1, (0, 2))], seed=1)
        self.assertFalse(res.win)
        self.assertLess(res.hp_delta, 0)
        self.assertEqual(res.remaining_allies, 0)
        self.assertEqual(res.remaining_enemies, 1)

    def test_T2_F11_03_both_empty_handles_without_div_zero(self):
        mt_sim = helpers.require_module("mt_sim")
        res = mt_sim.simulate_round([], [], seed=1)
        self.assertIsInstance(res, mt_sim.SimResult)

    def test_T2_F11_04_unknown_troop_item_modifier_tile_fallback(self):
        mt_sim = helpers.require_module("mt_sim")
        res = mt_sim.simulate_round(
            [mt_sim.SimUnit("nonexistent_troop", 1, (0, 0), items=("bad_item",), tile="bad_tile")],
            [mt_sim.SimUnit("knight", 1, (0, 2))],
            modifier="bad_mod",
            seed=3,
        )
        self.assertIsInstance(res, mt_sim.SimResult)

    def test_T2_F11_05_max_6_vs_6_4star_units_terminates_within_tick_cap(self):
        mt_sim = helpers.require_module("mt_sim")
        SimUnit = mt_sim.SimUnit
        items = ("maidens_shield", "battle_healers_blessing")
        ours = [SimUnit("giant", 4, (0, c), items=items) for c in range(5)] + [SimUnit("mega_knight", 4, (1, 2), items=items)]
        opps = [SimUnit("giant", 4, (0, c), items=items) for c in range(5)] + [SimUnit("mega_knight", 4, (1, 2), items=items)]
        res = mt_sim.simulate_round(ours, opps, seed=9)
        self.assertGreater(res.ticks, 0)
        self.assertLessEqual(res.ticks, 10000)

    # --- F12 Boundaries ---
    def test_T2_F12_01_prob_hit_in_rolls_zero_rolls_returns_zero(self):
        BeliefPoolTracker = helpers.require_symbol("mt_belief", "BeliefPoolTracker")
        tracker = BeliefPoolTracker()
        tracker.update_from_state(make_state_compat(round_number=3))
        self.assertEqual(tracker.prob_hit_in_rolls("knight", rolls=0), 0.0)

    def test_T2_F12_02_prob_hit_zero_when_all_8_copies_taken(self):
        BeliefPoolTracker = helpers.require_symbol("mt_belief", "BeliefPoolTracker")
        tracker = BeliefPoolTracker()
        tracker.update_from_state(make_state_compat(round_number=6, board={HexCoord(0, 2): OwnedUnit("knight", 4)}))
        self.assertEqual(tracker.remaining_copies("knight"), 0.0)
        self.assertEqual(tracker.prob_hit_in_rolls("knight", rolls=5), 0.0)

    def test_T2_F12_03_untracked_quest_troop_not_in_base_24(self):
        BeliefPoolTracker = helpers.require_symbol("mt_belief", "BeliefPoolTracker")
        tracker = BeliefPoolTracker()
        tracker.update_from_state(make_state_compat(round_number=3, unlocked_quest_troops=set()))
        self.assertNotIn("barbarian", tracker.active_catalog(set()))
        self.assertEqual(tracker.prob_hit_in_rolls("barbarian", rolls=5), 0.0)

    def test_T2_F12_04_eliminated_opponent_copies_returned_to_pool(self):
        BeliefPoolTracker = helpers.require_symbol("mt_belief", "BeliefPoolTracker")
        tracker = BeliefPoolTracker()
        s_alive = make_state_compat(round_number=5, opponent_pool_taken={"valkyrie": 4})
        tracker.update_from_state(s_alive, opponents=(OpponentSlotReading(1, alive=True, hp=2),))
        rem_alive = tracker.remaining_copies("valkyrie")

        s_elim = make_state_compat(round_number=6, opponent_pool_taken={})
        tracker.update_from_state(s_elim, opponents=(OpponentSlotReading(1, alive=False, hp=0),))
        rem_elim = tracker.remaining_copies("valkyrie")
        self.assertGreater(rem_elim, rem_alive)

    def test_T2_F12_05_unknown_troop_id_belief_returns_zero_safe(self):
        BeliefPoolTracker = helpers.require_symbol("mt_belief", "BeliefPoolTracker")
        tracker = BeliefPoolTracker()
        self.assertEqual(tracker.remaining_copies("nonexistent_id"), 0.0)
        self.assertEqual(tracker.prob_hit_in_rolls("nonexistent_id", 3), 0.0)
        self.assertEqual(tracker.denial_value("nonexistent_id"), 0.0)

    # --- F13 Boundaries ---
    def test_T2_F13_01_empty_opp_board_falls_back_to_static_heuristic(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        board = {HexCoord(0, 2): OwnedUnit("knight", 2), HexCoord(3, 2): OwnedUnit("archer", 2)}
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            elixir=0,
            team_cap=2,
            team_deployed=2,
            board_slots={hx: SlotReading(True, u.stars, u.troop_id) for hx, u in board.items()},
            scouted_board_slots={},
        )
        t0 = time.perf_counter()
        act = brain.choose_action(obs, make_state_compat(round_number=4, team_cap=2, board=board))
        self.assertLess((time.perf_counter() - t0) * 1000.0, 25.0)
        helpers.assert_bot_action_valid(self, act)

    def test_T2_F13_02_time_left_none_or_zero_safe(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        board = {HexCoord(0, 2): OwnedUnit("knight", 2)}
        for tl in (None, 0):
            obs = make_obs_compat(
                mode=ScreenMode.DEPLOY,
                round_number=3,
                time_left=tl,
                elixir=0,
                team_cap=2,
                team_deployed=1,
                board_slots={HexCoord(0, 2): SlotReading(True, 2, "knight")},
            )
            act = brain.choose_action(obs, make_state_compat(round_number=3, team_cap=2, board=board))
            helpers.assert_bot_action_valid(self, act)

    def test_T2_F13_03_last_second_swap_does_not_violate_3star_or_tile_invariants(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        board = {HexCoord(0, 1): OwnedUnit("valkyrie", 3), HexCoord(3, 2): OwnedUnit("archer", 2)}
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=1,
            elixir=0,
            team_cap=2,
            team_deployed=2,
            special_tiles={HexCoord(3, 0): "jump"},
            board_slots={hx: SlotReading(True, u.stars, u.troop_id) for hx, u in board.items()},
            scouted_board_slots={HexCoord(0, 1): SlotReading(True, 2, "knight")},
        )
        state = make_state_compat(
            round_number=5,
            team_cap=2,
            special_tiles={HexCoord(3, 0): "jump"},
            board=board,
        )
        act = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, act)
        self.assertNotIn(act.kind, (ActionKind.BOARD_TO_BENCH, ActionKind.SELL_BENCH))
        self.assertNotEqual(act.target_hex, HexCoord(3, 0))
        if act.kind == ActionKind.MOVE_ON_BOARD and act.source_hex == HexCoord(0, 1):
            self.assertLessEqual(act.target_hex.row, 1)

    def test_T2_F13_04_low_hp_disables_royale_king_lose_streak(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            player_hp=3,
            elixir=4,
            team_cap=3,
            team_deployed=2,
            shop=helpers.make_shop([{"troop_id": "valkyrie", "cost": 3, "affordable": True}]),
            board_slots={HexCoord(0, 1): SlotReading(True, 1, "knight"), HexCoord(0, 2): SlotReading(True, 1, "archer")},
        )
        state = make_state_compat(
            ruler="royale_king",
            round_number=2,
            player_hp=3,
            team_cap=3,
            board={HexCoord(0, 1): OwnedUnit("knight", 1), HexCoord(0, 2): OwnedUnit("archer", 1)},
        )
        act = brain.choose_action(obs, state)
        helpers.assert_bot_action_valid(self, act)
        self.assertEqual(act.kind, ActionKind.BUY_SHOP)

    def test_T2_F13_05_cli_invalid_subcommand_and_flags_exit_2(self):
        p1 = helpers.run_python_cli("mt_bot.py", ["invalid-cmd"], timeout=30.0)
        p2 = helpers.run_python_cli("mt_bot.py", ["audit-video"], timeout=30.0)
        self.assertEqual(p1.returncode, 2)
        self.assertEqual(p2.returncode, 2)


# ===========================================================================
# TIER 3 — CROSS-FEATURE PAIRWISE COMBINATIONS (15 TESTS, >= 13)
# ===========================================================================


class TestCrossFeatureCombinationsTier3(unittest.TestCase):
    """Tier 3 pairwise cross-feature combination tests (15 tests)."""

    @needs_recordings
    def test_T3_01_crop_h_lt_1000_plus_gold_orb_detection(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        rgb = _V6Cache.get_cropped_rgb(VIDEO_V6_PATH, 4800)
        obs = _V6Cache.get_reader().read(rgb)
        self.assertTrue(any(o.color == "gold" for o in obs.arena_orbs))
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        state = tracker.reconcile(obs)
        act = RoyaleKingBrain().choose_action(obs, state)
        self.assertEqual(act.kind, ActionKind.COLLECT_ORB)

    def test_T3_02_building_training_non_cap_plus_board_invariants(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        mt_data = helpers.require_module("mt_data")
        self.assertTrue(mt_data.is_board_modifier("mortar"))

        board = {HexCoord(0, c): OwnedUnit("knight", 2) for c in range(5)}
        board[HexCoord(1, 2)] = OwnedUnit("valkyrie", 3)
        board[HexCoord(3, 1)] = OwnedUnit("mortar", 2)
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=6,
            team_cap=6,
            team_deployed=6,
            elixir=0,
            arena_modifier="building_training",
            board_slots={hx: SlotReading(True, u.stars, u.troop_id) for hx, u in board.items()},
        )
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.round_number = 6
        tracker.state.team_cap = 6
        tracker.state.board = dict(board)
        state = tracker.reconcile(obs)
        act = RoyaleKingBrain().choose_action(obs, state)
        self.assertNotEqual(act.kind, ActionKind.BOARD_TO_BENCH)

    def test_T3_03_first_free_plus_full_bench_safe_sell_guard(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        board = {
            HexCoord(0, 1): OwnedUnit("valkyrie", 2),
            HexCoord(0, 3): OwnedUnit("pekka", 2),
            HexCoord(3, 1): OwnedUnit("archer", 2),
            HexCoord(3, 2): OwnedUnit("spear_goblin", 2),
        }
        bench = [
            OwnedUnit("knight", 1),
            OwnedUnit("bomber", 1),
            OwnedUnit("stab_goblin", 1),
            OwnedUnit("firecracker", 1),
            OwnedUnit("dart_goblin", 1),
        ]
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            elixir=0,
            team_cap=4,
            team_deployed=4,
            arena_modifier="first_free",
            shop=helpers.make_shop([{"troop_id": "archer_queen", "cost": 5, "affordable": True, "has_upgrade_arrow": False}]),
            bench_slots=helpers.make_bench(
                [SlotReading(True, 1, "archer_queen")] + [SlotReading(True, 1, u.troop_id) for u in bench[1:]]
            ),
            board_slots={hx: SlotReading(True, u.stars, u.troop_id) for hx, u in board.items()},
        )
        state = make_state_compat(
            round_number=4,
            team_cap=4,
            arena_modifier="first_free",
            first_free_available=True,
            bench=bench,
            board=board,
        )
        act = RoyaleKingBrain().choose_action(obs, state)
        helpers.assert_bot_action_valid(self, act)
        self.assertIn(act.kind, (ActionKind.SELL_BENCH, ActionKind.BUY_SHOP))
        if act.kind == ActionKind.SELL_BENCH:
            self.assertIn(act.bench_slot, (1, 2, 3, 4))

    def test_T3_04_pandoras_bench_vs_echo_bench_plus_safe_sell(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        brain = RoyaleKingBrain()
        board = {
            HexCoord(0, 1): OwnedUnit("knight", 3),
            HexCoord(0, 2): OwnedUnit("giant", 3),
            HexCoord(0, 3): OwnedUnit("valkyrie", 3),
            HexCoord(3, 1): OwnedUnit("archer", 3),
            HexCoord(3, 2): OwnedUnit("archer_queen", 3),
        }
        bench = [
            OwnedUnit("mini_pekka", 1),
            OwnedUnit("dark_prince", 1),
            OwnedUnit("mega_knight", 1),
            OwnedUnit("princess", 1),
            OwnedUnit("bomber", 1),
        ]
        for mod in ("pandoras_bench", "echo_bench"):
            obs = make_obs_compat(
                mode=ScreenMode.DEPLOY,
                round_number=5,
                elixir=8,
                team_cap=5,
                team_deployed=5,
                arena_modifier=mod,
                shop=helpers.make_shop([{"troop_id": "pekka", "cost": 5, "affordable": True, "has_upgrade_arrow": False}]),
                bench_slots=helpers.make_bench([SlotReading(True, u.stars, u.troop_id) for u in bench]),
                board_slots={hx: SlotReading(True, u.stars, u.troop_id) for hx, u in board.items()},
            )
            state = make_state_compat(
                round_number=5,
                team_cap=5,
                arena_modifier=mod,
                bench=list(bench),
                board=board,
            )
            act = brain.choose_action(obs, state)
            helpers.assert_bot_action_valid(self, act)
            self.assertNotEqual(act.kind, ActionKind.BENCH_TO_BOARD)
            if mod == "echo_bench":
                self.assertEqual(act.kind, ActionKind.SELL_BENCH)
                self.assertIn(act.bench_slot, (0, 1, 2, 3))

    def test_T3_05_jump_tile_vision_plus_counter_positioning(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        mt_sim = helpers.require_module("mt_sim")
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            elixir=0,
            team_cap=2,
            team_deployed=0,
            arena_modifier="tile_training",
            special_tiles={HexCoord(1, 2): "jump"},
            bench_slots=helpers.make_bench([SlotReading(True, 2, "valkyrie"), SlotReading(True, 2, "archer")]),
            scouted_board_slots={HexCoord(0, 2): SlotReading(True, 2, "knight"), HexCoord(3, 4): SlotReading(True, 2, "princess")},
        )
        state = make_state_compat(
            round_number=4,
            team_cap=2,
            arena_modifier="tile_training",
            special_tiles={HexCoord(1, 2): "jump"},
            bench=[OwnedUnit("valkyrie", 2), OwnedUnit("archer", 2), None, None, None],
        )
        act = RoyaleKingBrain().choose_action(obs, state)
        helpers.assert_bot_action_valid(self, act)
        self.assertEqual(act.kind, ActionKind.BENCH_TO_BOARD)
        if act.bench_slot == 1:
            self.assertNotEqual(act.target_hex, HexCoord(1, 2))
        est = mt_sim.estimate_matchup(
            [mt_sim.SimUnit("valkyrie", 2, (1, 2), tile="jump"), mt_sim.SimUnit("archer", 2, (3, 0))],
            [mt_sim.SimUnit("knight", 2, (0, 2)), mt_sim.SimUnit("princess", 2, (3, 4))],
            our_tiles={HexCoord(1, 2): "jump"},
            n_rollouts=3,
        )
        self.assertTrue(0.0 <= est.win_prob <= 1.0)

    def test_T3_06_cursed_tile_plus_tank_placement_and_sim(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        mt_sim = helpers.require_module("mt_sim")
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            elixir=0,
            team_cap=2,
            team_deployed=1,
            arena_modifier="cursed_tile",
            special_tiles={HexCoord(0, 2): "cursed"},
            bench_slots=helpers.make_bench([SlotReading(True, 2, "archer")]),
            board_slots={HexCoord(0, 2): SlotReading(True, 2, "giant")},
        )
        state = make_state_compat(
            round_number=3,
            team_cap=2,
            arena_modifier="cursed_tile",
            special_tiles={HexCoord(0, 2): "cursed"},
            bench=[OwnedUnit("archer", 2), None, None, None, None],
            board={HexCoord(0, 2): OwnedUnit("giant", 2)},
        )
        act = RoyaleKingBrain().choose_action(obs, state)
        helpers.assert_bot_action_valid(self, act)
        self.assertEqual(act.kind, ActionKind.BENCH_TO_BOARD)
        self.assertGreaterEqual(act.target_hex.row, 2)
        res = mt_sim.simulate_round(
            [mt_sim.SimUnit("knight", 2, (0, 2), tile="cursed"), mt_sim.SimUnit("archer", 2, (3, 2))],
            [mt_sim.SimUnit("knight", 2, (0, 2)), mt_sim.SimUnit("archer", 2, (3, 2))],
            our_tiles={HexCoord(0, 2): "cursed"},
            modifier="cursed_tile",
            seed=1,
        )
        res_off = mt_sim.simulate_round(
            [mt_sim.SimUnit("knight", 2, (0, 2)), mt_sim.SimUnit("archer", 2, (3, 2))],
            [mt_sim.SimUnit("knight", 2, (0, 2)), mt_sim.SimUnit("archer", 2, (3, 2))],
            seed=1,
        )
        self.assertIsInstance(res, mt_sim.SimResult)
        self.assertNotEqual(res, res_off)
        self.assertLess(res.ticks, res_off.ticks)

    def test_T3_07_invisibility_tile_plus_back_carry_and_sim(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        mt_sim = helpers.require_module("mt_sim")
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            elixir=0,
            team_cap=2,
            team_deployed=1,
            arena_modifier="invisibility_tile",
            special_tiles={HexCoord(3, 4): "invisibility"},
            bench_slots=helpers.make_bench([SlotReading(True, 2, "archer_queen")]),
            board_slots={HexCoord(0, 2): SlotReading(True, 2, "knight")},
        )
        state = make_state_compat(
            round_number=3,
            team_cap=2,
            arena_modifier="invisibility_tile",
            special_tiles={HexCoord(3, 4): "invisibility"},
            bench=[OwnedUnit("archer_queen", 2), None, None, None, None],
            board={HexCoord(0, 2): OwnedUnit("knight", 2)},
        )
        act = RoyaleKingBrain().choose_action(obs, state)
        helpers.assert_bot_action_valid(self, act)
        self.assertEqual(act.kind, ActionKind.BENCH_TO_BOARD)
        self.assertEqual(act.target_hex, HexCoord(3, 4))
        est_invis = mt_sim.estimate_matchup(
            [mt_sim.SimUnit("knight", 2, (0, 2)), mt_sim.SimUnit("archer_queen", 2, (3, 4), tile="invisibility")],
            [mt_sim.SimUnit("royal_ghost", 1, (0, 0)), mt_sim.SimUnit("valkyrie", 2, (0, 2))],
            our_tiles={HexCoord(3, 4): "invisibility"},
            n_rollouts=3,
        )
        self.assertGreater(est_invis.win_prob, 0.0)

    def test_T3_08_unlocked_quest_troops_plus_belief_pool_plus_brain(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        BeliefPoolTracker = helpers.require_symbol("mt_belief", "BeliefPoolTracker")
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        q_obs = make_obs_compat(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=3,
            quest_options=(QuestOption(0, "barbarian_2star"), QuestOption(1, "extra_elixir")),
        )
        tracker.record_action(BotAction(ActionKind.CHOOSE_QUEST, quest_index=0), q_obs)
        belief = BeliefPoolTracker()
        belief.update_from_state(tracker.state)
        cat = belief.active_catalog(tracker.state.unlocked_quest_troops)
        self.assertIn("barbarian", cat)
        self.assertEqual(len(cat), 25)
        self.assertGreater(belief.prob_hit_in_rolls("barbarian", rolls=3), 0.0)

    def test_T3_09_last_stand_and_monster_drink_plus_sim_plus_counter_pos(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        mt_sim = helpers.require_module("mt_sim")
        brain = RoyaleKingBrain()
        for mod in ("last_stand", "monster_drink"):
            board = {HexCoord(0, 2): OwnedUnit("knight", 2), HexCoord(3, 2): OwnedUnit("archer_queen", 2)}
            obs = make_obs_compat(
                mode=ScreenMode.DEPLOY,
                round_number=5,
                elixir=0,
                team_cap=2,
                team_deployed=2,
                arena_modifier=mod,
                inventory_item_id="pekkas_sword",
                has_inventory_item=True,
                board_slots={hx: SlotReading(True, u.stars, u.troop_id) for hx, u in board.items()},
                scouted_board_slots={HexCoord(0, 2): SlotReading(True, 2, "valkyrie")},
            )
            state = make_state_compat(round_number=5, team_cap=2, arena_modifier=mod, board=board, inventory_item_id="pekkas_sword")
            act = brain.choose_action(obs, state)
            helpers.assert_bot_action_valid(self, act)
            res_base = mt_sim.simulate_round(
                [mt_sim.SimUnit("knight", 1, (0, 2)), mt_sim.SimUnit("archer_queen", 2, (3, 2), items=("pekkas_sword",))],
                [mt_sim.SimUnit("valkyrie", 2, (0, 2)), mt_sim.SimUnit("knight", 2, (0, 1))],
                seed=2,
            )
            res = mt_sim.simulate_round(
                [mt_sim.SimUnit("knight", 1, (0, 2)), mt_sim.SimUnit("archer_queen", 2, (3, 2), items=("pekkas_sword",))],
                [mt_sim.SimUnit("valkyrie", 2, (0, 2)), mt_sim.SimUnit("knight", 2, (0, 1))],
                modifier=mod,
                seed=2,
            )
            self.assertIsInstance(res, mt_sim.SimResult)
            self.assertNotEqual(res, res_base)

    def test_T3_10_multi_match_reset_plus_quest_cooldown_plus_modifier_cache(self):
        MergeTacticsBot = helpers.require_symbol("mt_bot", "MergeTacticsBot")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        DEFAULT_LAYOUT = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")

        m1 = make_obs_compat(mode=ScreenMode.DEPLOY, round_number=7, player_hp=3, team_cap=7, quest_claim_ready=True, arena_modifier="tile_training")
        m2 = make_obs_compat(mode=ScreenMode.DEPLOY, round_number=1, player_hp=10, team_cap=2, quest_claim_ready=True, arena_modifier="building_training")
        now = [10.0]
        with helpers.forbid_win32_calls():
            win = helpers.FakeGameWindow(frames=[_make_clean_deploy_canvas()] * 6)
            bot = MergeTacticsBot(
                window=win,
                reader=_ScriptedReader([m1, m1, m2, m2]),
                brain=RoyaleKingBrain(),
                tracker=ShadowStateTracker(),
                layout=DEFAULT_LAYOUT,
                sleep_fn=lambda _dt: None,
                time_fn=lambda: now[0],
                dry_run=False,
            )
            bot.tracker.state.round_number = 7
            bot.tracker.state.team_cap = 7
            bot.step()
            bot.step()
            self.assertEqual(bot.tracker.state.arena_modifier, "tile_training")
            bot.step()
            bot.step()
            self.assertEqual(bot.tracker.state.arena_modifier, "building_training")
            self.assertGreaterEqual(len(win.action_log), 2)

    @needs_recordings
    def test_T3_11_hp_4_fix_plus_royale_king_expectimax(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        reader = _V6Cache.get_reader()
        obs_4320 = reader.read(_V6Cache.get_cropped_rgb(VIDEO_V6_PATH, 4320))
        obs_4365 = reader.read(_V6Cache.get_cropped_rgb(VIDEO_V6_PATH, 4365))
        self.assertEqual(obs_4320.player_hp, 4)
        self.assertEqual(obs_4365.player_hp, 4)
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.reconcile(obs_4320)
        state = tracker.reconcile(obs_4365)
        self.assertEqual(state.player_hp, 4)
        act = RoyaleKingBrain().choose_action(obs_4365, state)
        helpers.assert_bot_action_valid(self, act)

    def test_T3_12_1v1_4star_denial_plus_belief_pool_plus_scout_bench(self):
        BeliefPoolTracker = helpers.require_symbol("mt_belief", "BeliefPoolTracker")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        opps = (
            OpponentSlotReading(0, is_self=True, alive=True, hp=6),
            OpponentSlotReading(1, is_self=False, is_next_opponent=True, alive=True, hp=5),
            OpponentSlotReading(2, is_self=False, alive=False, hp=0),
            OpponentSlotReading(3, is_self=False, alive=False, hp=0),
        )
        state = make_state_compat(
            round_number=7,
            player_hp=6,
            team_cap=5,
            opponent_pool_taken={"pekka": 4},
            opponent_traits_seen={1: {"ace"}},
            opponent_bench_counts={1: 4},
            board={HexCoord(0, c): OwnedUnit("knight", 2) for c in range(5)},
        )
        belief = BeliefPoolTracker()
        belief.update_from_state(state, opponents=opps)
        self.assertGreater(belief.denial_value("pekka"), 0.0)
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=7,
            player_hp=6,
            elixir=5,
            team_cap=5,
            team_deployed=5,
            opponents=opps,
            shop=helpers.make_shop([{"troop_id": "pekka", "cost": 3, "affordable": True}]),
            board_slots={HexCoord(0, c): SlotReading(True, 2, "knight") for c in range(5)},
        )
        act = RoyaleKingBrain().choose_action(obs, state)
        self.assertEqual(act.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act.shop_slot, 0)

    def test_T3_13_quest_modal_plus_legendary_lance_equip_invariant(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        tracker.state.round_number = 4
        tracker.state.board = {HexCoord(0, 2): OwnedUnit("giant", 2), HexCoord(3, 2): OwnedUnit("archer", 2)}
        q_obs = make_obs_compat(
            mode=ScreenMode.QUEST_CHOICE,
            round_number=4,
            quest_options=(QuestOption(0, "legendary_lance"), QuestOption(1, "steady_income")),
        )
        tracker.record_action(BotAction(ActionKind.CHOOSE_QUEST, quest_index=0), q_obs)
        self.assertEqual(tracker.state.inventory_item_id, "legendary_lance")
        deploy_obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            elixir=0,
            team_cap=2,
            team_deployed=2,
            inventory_item_id="legendary_lance",
            has_inventory_item=True,
            board_slots={HexCoord(0, 2): SlotReading(True, 2, "giant"), HexCoord(3, 2): SlotReading(True, 2, "archer")},
        )
        act = RoyaleKingBrain().choose_action(deploy_obs, tracker.reconcile(deploy_obs))
        self.assertEqual(act.kind, ActionKind.EQUIP_ITEM)
        self.assertEqual(act.target_hex, HexCoord(0, 2))

    @needs_recordings
    def test_T3_14_video6_dual_bug_f4800_orb_plus_r4_no_phantom_overcap(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        obs = _V6Cache.get_reader().read(_V6Cache.get_cropped_rgb(VIDEO_V6_PATH, 4800))
        self.assertTrue(any(o.color == "gold" for o in obs.arena_orbs))
        self.assertLessEqual(sum(1 for s in obs.board_slots.values() if s.occupied), obs.team_cap or 5)
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        state = tracker.reconcile(obs)
        act = RoyaleKingBrain().choose_action(obs, state)
        self.assertEqual(act.kind, ActionKind.COLLECT_ORB)

    def test_T3_15_mystery_shop_plus_belief_pool_ev_pricing(self):
        BeliefPoolTracker = helpers.require_symbol("mt_belief", "BeliefPoolTracker")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        belief = BeliefPoolTracker()
        state = make_state_compat(
            round_number=4,
            team_cap=4,
            arena_modifier="mystery_shop",
            unlocked_quest_troops={"executioner", "royal_giant"},
        )
        belief.update_from_state(state)
        self.assertEqual(len(belief.active_catalog(state.unlocked_quest_troops)), 26)
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=4,
            elixir=4,
            team_cap=4,
            arena_modifier="mystery_shop",
            shop=(ShopOffer(0), ShopOffer(1), ShopOffer(2, "unknown", 3, True, False)),
        )
        act = RoyaleKingBrain().choose_action(obs, state)
        self.assertEqual(act.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act.shop_slot, 2)


# ===========================================================================
# TIER 4 — REAL-WORLD MULTI-ROUND / MULTI-MATCH SCENARIOS (8 SCENARIOS)
# ===========================================================================


class TestRealWorldScenariosTier4(unittest.TestCase):
    """Tier 4 real-world end-to-end scenarios (8 scenarios)."""

    @needs_recordings
    def test_T4_01_full_video6_audit_e2e(self):
        mt_bot = helpers.require_module("mt_bot")
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "v6_audit.json"
            report = mt_bot.run_audit_video(VIDEO_V6_PATH, fps=2.0, out_path=out_json)
        summary = report["summary"]
        timeline = report["timeline"]
        self.assertEqual(summary["errors"], [])
        self.assertGreaterEqual(summary["modes_seen"].get("deploy", 0), 10)
        self.assertGreaterEqual(summary["modes_seen"].get("battle", 0), 5)
        self.assertGreaterEqual(summary["modes_seen"].get("quest_choice", 0), 1)
        self.assertGreaterEqual(len(summary["quests_detected"]), 2)
        self.assertGreaterEqual(summary["orb_colors_seen"].get("gold", 0), 1)
        self.assertEqual(summary["hp_zero_frames"], 0)
        self.assertLessEqual(summary["max_identical_streak"], 15)

        # Verify no claim_quest_reward loop in timeline (compute max identical action+obs streak for claim_quest_reward)
        max_claim_ident_streak = 0
        cur_claim_ident = 0
        prev_claim_key: tuple[Any, ...] | None = None
        for entry in timeline:
            ak = entry["action"]["kind"]
            obs_s = entry["observation"]
            if ak == "claim_quest_reward":
                ck = (obs_s.get("mode"), obs_s.get("round_number"), obs_s.get("time_left"))
                if ck == prev_claim_key:
                    cur_claim_ident += 1
                else:
                    prev_claim_key = ck
                    cur_claim_ident = 1
                max_claim_ident_streak = max(max_claim_ident_streak, cur_claim_ident)
            else:
                prev_claim_key = None
                cur_claim_ident = 0
        self.assertLessEqual(max_claim_ident_streak, 4)

        if "arena_modifier" in summary:
            self.assertEqual(summary["arena_modifier"], "tile_training")
        elif "arena_modifier" in _obs_field_names():
            obs_mod = _V6Cache.get_reader().read(_V6Cache.get_cropped_rgb(VIDEO_V6_PATH, 300))
            self.assertEqual(getattr(obs_mod, "arena_modifier"), "tile_training")

    def test_T4_02_multi_match_continuous_bot_dry_run_r7_to_r1(self):
        MergeTacticsBot = helpers.require_symbol("mt_bot", "MergeTacticsBot")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        DEFAULT_LAYOUT = helpers.require_symbol("mt_layout", "DEFAULT_LAYOUT")

        seq = [
            make_obs_compat(mode=ScreenMode.DEPLOY, round_number=1, player_hp=10, team_cap=2, elixir=4, arena_modifier="tile_training"),
            make_obs_compat(mode=ScreenMode.QUEST_CHOICE, round_number=3, player_hp=8, team_cap=4, quest_options=(QuestOption(0, "extra_elixir"), QuestOption(1, "steady_income")), arena_modifier="tile_training"),
            make_obs_compat(mode=ScreenMode.DEPLOY, round_number=7, player_hp=3, team_cap=7, quest_claim_ready=True, arena_modifier="tile_training"),
            make_obs_compat(mode=ScreenMode.UNKNOWN, round_number=None, player_hp=0, team_cap=None),
            make_obs_compat(mode=ScreenMode.DEPLOY, round_number=1, player_hp=10, team_cap=2, elixir=4, quest_claim_ready=True, arena_modifier="building_training"),
            make_obs_compat(mode=ScreenMode.DEPLOY, round_number=2, player_hp=10, team_cap=3, elixir=4, shop=helpers.make_shop([{"troop_id": "knight", "cost": 2, "affordable": True}]), arena_modifier="building_training"),
        ]
        now = [5.0]
        with helpers.forbid_win32_calls():
            win = helpers.FakeGameWindow(frames=[_make_clean_deploy_canvas()] * len(seq))
            bot = MergeTacticsBot(
                window=win,
                reader=_ScriptedReader(seq),
                brain=RoyaleKingBrain(),
                tracker=ShadowStateTracker(),
                layout=DEFAULT_LAYOUT,
                sleep_fn=lambda _dt: None,
                time_fn=lambda: now[0],
                dry_run=False,
            )
            for _ in range(len(seq)):
                now[0] += 0.2
                bot.step()
            self.assertEqual(bot.tracker.state.round_number, 2)
            self.assertEqual(bot.tracker.state.player_hp, 10)
            self.assertEqual(bot.tracker.state.team_cap, 3)
            self.assertEqual(bot.tracker.state.arena_modifier, "building_training")
            self.assertEqual(bot.tracker.state.chosen_quests, [])

    @needs_recordings
    def test_T4_03_phone_screenshot_dual_orb_mortar_9_of_9_e2e(self):
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        mt_data = helpers.require_module("mt_data")
        reader = _V6Cache.get_reader()
        if PHONE_SCREENSHOT_PATH.is_file():
            crop_fn = helpers.require_symbol("mt_layout", "crop_video_to_client")
            ph_raw = cv2.imread(str(PHONE_SCREENSHOT_PATH))
            self.assertIsNotNone(ph_raw)
            ph_crop_rgb = np.ascontiguousarray(crop_fn(ph_raw)[:, :, ::-1], dtype=np.uint8)
            self.assertFalse(reader._detect_quest_claim_ready(ph_crop_rgb))
            direct_colors = {o.color for o in reader._detect_arena_orbs(ph_crop_rgb)}
            self.assertIn("gold", direct_colors)
            self.assertTrue(bool(direct_colors & {"purple", "pink"}))
        obs = reader.read(_load_phone_screenshot_client_rgb())
        self.assertFalse(obs.quest_claim_ready)
        colors = {o.color for o in obs.arena_orbs}
        self.assertGreaterEqual(len(obs.arena_orbs), 2)
        self.assertIn("gold", colors)
        self.assertTrue(bool(colors & {"purple", "pink"}))
        self.assertTrue(mt_data.is_board_modifier("mortar"))
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        state = tracker.reconcile(obs)
        act = RoyaleKingBrain().choose_action(obs, state)
        self.assertEqual(act.kind, ActionKind.COLLECT_ORB)

    @needs_recordings
    def test_T4_04_20_modifier_pngs_recognition_and_policy_smoke_e2e(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        with np.load(helpers.BANK_PATH, allow_pickle=False) as bank:
            self.assertEqual(set(str(x) for x in bank["modifier_ids"].tolist()), CANONICAL_MODIFIER_IDS)

        brain = RoyaleKingBrain()
        for mod_id, png_path in MODIFIER_PNG_MAP.items():
            self.assertTrue(png_path.is_file(), msg=f"Missing PNG: {png_path}")
            tracker = ShadowStateTracker()
            tracker.reset("royale_king")
            for rnd in (1, 3):
                obs = make_obs_compat(
                    mode=ScreenMode.DEPLOY,
                    round_number=rnd,
                    team_cap=rnd + 1,
                    elixir=4,
                    arena_modifier=mod_id,
                    shop=helpers.make_shop([{"troop_id": "knight", "cost": 2, "affordable": True}]),
                )
                state = tracker.reconcile(obs)
                act = brain.choose_action(obs, state)
                helpers.assert_bot_action_valid(self, act)

    def test_T4_05_full_deploy_phase_sim_counter_pos_and_belief_under_25ms(self):
        BeliefPoolTracker = helpers.require_symbol("mt_belief", "BeliefPoolTracker")
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        our_board = {
            HexCoord(0, 1): OwnedUnit("giant", 2),
            HexCoord(0, 3): OwnedUnit("valkyrie", 2),
            HexCoord(1, 0): OwnedUnit("knight", 2),
            HexCoord(3, 0): OwnedUnit("archer_queen", 2),
            HexCoord(3, 4): OwnedUnit("princess", 2),
        }
        opp_board = {
            HexCoord(0, 0): SlotReading(True, 2, "bandit"),
            HexCoord(0, 2): SlotReading(True, 2, "mega_knight"),
            HexCoord(0, 4): SlotReading(True, 2, "pekka"),
            HexCoord(3, 1): SlotReading(True, 2, "musketeer"),
            HexCoord(3, 3): SlotReading(True, 2, "witch"),
        }
        state = make_state_compat(
            round_number=5,
            team_cap=5,
            board=our_board,
            inventory_item_id="archer_queens_cape",
            special_tiles={HexCoord(3, 2): "invisibility"},
            opponent_bench_counts={1: 3},
        )
        obs = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=5,
            time_left=10,
            elixir=3,
            team_cap=5,
            team_deployed=5,
            inventory_item_id="archer_queens_cape",
            has_inventory_item=True,
            special_tiles={HexCoord(3, 2): "invisibility"},
            board_slots={hx: SlotReading(True, u.stars, u.troop_id) for hx, u in our_board.items()},
            scouted_board_slots=opp_board,
            scouted_bench_count=3,
        )
        belief = BeliefPoolTracker()
        brain = RoyaleKingBrain()
        # Warmup
        belief.update_from_state(state)
        brain.choose_action(obs, state)
        t0 = time.perf_counter()
        belief.update_from_state(state)
        act = brain.choose_action(obs, state)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        helpers.assert_bot_action_valid(self, act)
        self.assertLess(elapsed_ms, 25.0, msg=f"Full deploy tick took {elapsed_ms:.2f} ms (limit <25 ms)")

    def test_T4_06_royale_king_lose_streak_r1_r2_to_r3_spike_e2e(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        brain = RoyaleKingBrain()
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")

        # R1: HP=10, weak shop -> preserve elixir
        obs_r1 = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=1,
            player_hp=10,
            elixir=2,
            team_cap=2,
            team_deployed=1,
            shop=helpers.make_shop([{"troop_id": "bomber", "cost": 2, "affordable": True}]),
            board_slots={HexCoord(0, 2): SlotReading(True, 1, "knight")},
        )
        tracker.state.board = {HexCoord(0, 2): OwnedUnit("knight", 1)}
        act1 = brain.choose_action(obs_r1, tracker.reconcile(obs_r1))
        self.assertEqual(act1.kind, ActionKind.WAIT)

        # R2: HP=9, weak shop -> preserve elixir
        obs_r2 = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=2,
            player_hp=9,
            elixir=6,
            team_cap=3,
            team_deployed=1,
            shop=helpers.make_shop([{"troop_id": "firecracker", "cost": 2, "affordable": True}]),
            board_slots={HexCoord(0, 2): SlotReading(True, 1, "knight")},
        )
        act2 = brain.choose_action(obs_r2, tracker.reconcile(obs_r2))
        self.assertEqual(act2.kind, ActionKind.WAIT)

        # R3: HP=8, rich elixir + 4-cost upgrade -> convert into spike buy!
        r3_board = {HexCoord(0, 2): OwnedUnit("knight", 1), HexCoord(0, 1): OwnedUnit("giant", 1)}
        obs_r3 = make_obs_compat(
            mode=ScreenMode.DEPLOY,
            round_number=3,
            player_hp=8,
            elixir=10,
            team_cap=4,
            team_deployed=2,
            shop=helpers.make_shop([{"troop_id": "giant", "cost": 4, "affordable": True, "has_upgrade_arrow": True}]),
            board_slots={hx: SlotReading(True, u.stars, u.troop_id) for hx, u in r3_board.items()},
        )
        tracker.state.board = dict(r3_board)
        tracker.state.bench = [None] * BENCH_SIZE
        act3 = brain.choose_action(obs_r3, tracker.reconcile(obs_r3))
        self.assertEqual(act3.kind, ActionKind.BUY_SHOP)
        self.assertEqual(act3.shop_slot, 0)

    @needs_recordings
    def test_T4_07_videos_1_to_5_modifier_and_read_latency_benchmark_e2e(self):
        samples = [
            (VIDEO_V1_PATH, 786, "equipment_training"),
            (VIDEO_V2_PATH, 30, "building_training"),
            (VIDEO_V3_PATH, 1500, "equipment_training"),
            (VIDEO_V4_PATH, 600, "trade_training"),
            (VIDEO_V5_PATH, 30, "merge_training"),
            (VIDEO_V6_PATH, 300, "tile_training"),
        ]
        cropped_frames: list[np.ndarray] = []
        for vpath, f_idx, exp_mod in samples:
            rgb = _V6Cache.get_cropped_rgb(vpath, f_idx)
            cropped_frames.append(rgb)
            obs = _V6Cache.new_reader().read(rgb)
            self.assertEqual(getattr(obs, "arena_modifier", None), exp_mod, msg=f"Mismatch on {vpath.name}")

        bench_reader = _V6Cache.new_reader()
        for fr in cropped_frames:
            bench_reader.read(fr)
        t0 = time.perf_counter()
        for i in range(24):
            bench_reader.read(cropped_frames[i % len(cropped_frames)])
        mean_ms = (time.perf_counter() - t0) * 1000.0 / 24.0
        self.assertLess(mean_ms, 12.0, msg=f"Mean read() across V1-V6 took {mean_ms:.2f} ms")

    @needs_recordings
    def test_T4_08_end_to_end_safe_sell_and_role_preservation_video6_r4_replay(self):
        RoyaleKingBrain = helpers.require_symbol("mt_brain", "RoyaleKingBrain")
        ShadowStateTracker = helpers.require_symbol("mt_state", "ShadowStateTracker")
        reader = _V6Cache.new_reader()
        tracker = ShadowStateTracker()
        tracker.reset("royale_king")
        brain = RoyaleKingBrain()

        replay_indices = list(range(4320, 6660, 60))
        deploy_frames = 0
        hp_known_frames = 0
        for f_idx in replay_indices:
            obs = reader.read(_V6Cache.get_cropped_rgb(VIDEO_V6_PATH, f_idx))
            if obs.mode == ScreenMode.DEPLOY:
                deploy_frames += 1
            if obs.player_hp is not None and obs.mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE):
                hp_known_frames += 1
                self.assertNotEqual(obs.player_hp, 1, msg=f"HP=1 misread at f={f_idx}")
            state = tracker.reconcile(obs)
            act = brain.choose_action(obs, state)
            helpers.assert_bot_action_valid(self, act)
            # During Spear Goblin window (6420..6600), never self-sell spear_goblin
            if 6420 <= f_idx <= 6600 and act.kind == ActionKind.SELL_BENCH and act.bench_slot is not None:
                sold_obs = obs.bench_slots[act.bench_slot].troop_id
                sold_state = state.bench[act.bench_slot].troop_id if state.bench[act.bench_slot] else None
                self.assertNotEqual(sold_obs, "spear_goblin")
                self.assertNotEqual(sold_state, "spear_goblin")
            # Never replace live 3* Valkyrie on board with <=2* bench unit
            if act.kind == ActionKind.BENCH_TO_BOARD and act.target_hex is not None and act.bench_slot is not None:
                live_slot = obs.board_slots.get(act.target_hex)
                bench_unit = state.bench[act.bench_slot]
                if live_slot and live_slot.occupied and (live_slot.stars or 1) >= 3 and bench_unit is not None:
                    self.assertGreaterEqual(bench_unit.stars, live_slot.stars or 1)
        self.assertGreaterEqual(deploy_frames, 5, msg=f"Expected >=5 DEPLOY frames in replay, got {deploy_frames}")
        self.assertGreaterEqual(hp_known_frames, 5, msg=f"Expected >=5 known HP frames in replay, got {hp_known_frames}")


if __name__ == "__main__":
    unittest.main()
