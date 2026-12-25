"""Calibrate template bank (assets/templates/bank.npz) and layout preview from video or screenshots."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from contracts import ARENA_MODIFIER_IDS, BENCH_SIZE, GRID_COLS, GRID_ROWS, SHOP_SIZE, HexCoord
from mt_layout import CLIENT_HEIGHT, CLIENT_WIDTH, DEFAULT_LAYOUT, UILayout, crop_video_to_client
from mt_vision import (
    DEFAULT_BANK_PATH,
    GLYPH_FEATURE_DIM,
    PATCH_FEATURE_DIM,
    TRAIT_FEATURE_DIM,
    _segment_glyph_boxes,
    _segment_quest_title_boxes,
    extract_glyph_feature,
    extract_patch_feature,
    extract_trait_feature,
)

DEFAULT_VIDEO_PATH = _ROOT / "video01.mp4"
DEFAULT_VIDEO2_PATH = _ROOT / "video02.mp4"
DEFAULT_VIDEO3_PATH = _ROOT / "video03.mp4"
DEFAULT_VIDEO4_PATH = _ROOT / "video04.mp4"
DEFAULT_VIDEO5_PATH = _ROOT / "video05.mp4"
DEFAULT_VIDEO6_PATH = _ROOT / "video06.mp4"
DEFAULT_VIDEO7_PATH = _ROOT / "video07.mp4"
DEFAULT_VIDEO8_PATH = _ROOT / "video08.mp4"
DEFAULT_VIDEO9_PATH = _ROOT / "video09.mp4"
DEFAULT_VIDEO10_PATH = _ROOT / "video10.mp4"
DEFAULT_VIDEO11_PATH = _ROOT / "video11.mp4"
DEFAULT_VIDEO12_PATH = _ROOT / "video12.mp4"
DEFAULT_VIDEO13_PATH = _ROOT / "video13.mp4"
DEFAULT_PREVIEW_PATH = _ROOT / "assets" / "templates" / "layout_preview.jpg"

CANONICAL_TROOP_IDS: tuple[str, ...] = (
    # Clan
    "archer",
    "barbarian",
    "valkyrie",
    "giant",
    "archer_queen",
    # Noble
    "knight",
    "musketeer",
    "royal_giant",
    "princess",
    "golden_knight",
    # Goblin
    "stab_goblin",
    "spear_goblin",
    "dart_goblin",
    "goblin_demolisher",
    "goblin_machine",
    # Undead
    "bomber",
    "giant_skeleton",
    "royal_ghost",
    "witch",
    "skeleton_king",
    # Forest
    "firecracker",
    "magic_archer",
    "bandit",
    "boss_bandit",
    # Ace
    "pekka",
    "dark_prince",
    "executioner",
    "mini_pekka",
    "mega_knight",
)

CANONICAL_ITEM_IDS: tuple[str, ...] = (
    # Equipment (15)
    "lumberjacks_jar",
    "maidens_shield",
    "princes_lance",
    "legendary_lance",
    "valkyries_axe",
    "pekkas_sword",
    "archer_queens_cape",
    "dagger",
    "dragon_scale",
    "battle_healers_blessing",
    "mage_wand",
    "controllers_enchantment",
    "fishermans_hook",
    "legendary_shield",
    "legendary_axe",
    # Emblems (12)
    "ace_emblem",
    "clan_emblem",
    "noble_emblem",
    "goblin_emblem",
    "undead_emblem",
    "forest_emblem",
    "ranger_emblem",
    "tank_emblem",
    "warrior_emblem",
    "superstar_emblem",
    "assassin_emblem",
    "blaster_emblem",
)

CANONICAL_QUEST_IDS: tuple[str, ...] = (
    "steady_income",
    "extra_elixir",
    "random_recruit",
    "hidden_recruit",
    "team_size",
    "merge_elixir",
    "merge_more",
    "trait_dummy",
    "legendary_lance",
    "unknown_quest",
    *CANONICAL_ITEM_IDS,
    *CANONICAL_TROOP_IDS,
    *(f"{tid}_{stars}star" for tid in CANONICAL_TROOP_IDS for stars in (1, 2, 3)),
)

CANONICAL_MODIFIER_IDS: tuple[str, ...] = tuple(sorted(ARENA_MODIFIER_IDS))
CANONICAL_BOARD_TROOP_IDS: tuple[str, ...] = CANONICAL_TROOP_IDS + (
    "elixir_collector",
    "trait_dummy",
    "mortar",
    "x_bow",
    "tesla",
    "cannon",
)

_MODIFIER_PNG_MAP: dict[str, Path] = {
    "merge_training": _ROOT / "docs/modifiers/bronze_1_merge_training.png",
    "trait_training": _ROOT / "docs/modifiers/bronze_1_trait_training.png",
    "equipment_training": _ROOT / "docs/modifiers/bronze_2_equipment_training.png",
    "trade_training": _ROOT / "docs/modifiers/bronze_2_trade_training.png",
    "building_training": _ROOT / "docs/modifiers/bronze_3_building_training.png",
    "tile_training": _ROOT / "docs/modifiers/bronze_3_tile_training.png",
    "last_stand": _ROOT / "docs/modifiers/silver_1_last_stand.png",
    "pandoras_bench": _ROOT / "docs/modifiers/silver_1_pandoras_bench.png",
    "first_free": _ROOT / "docs/modifiers/silver_2_first_free.png",
    "orb_galore": _ROOT / "docs/modifiers/silver_2_orb_galore.png",
    "monster_drink": _ROOT / "docs/modifiers/silver_3_monster_drink.png",
    "smart_trade": _ROOT / "docs/modifiers/silver_3_smart_trade.png",
    "trait_dummy": _ROOT / "docs/modifiers/gold_1_trait_dummy.png",
    "trait_gift": _ROOT / "docs/modifiers/gold_1_trait_gift.png",
    "first_choice": _ROOT / "docs/modifiers/gold_2_first_choice.png",
    "youre_mine": _ROOT / "docs/modifiers/gold_2_youre_mine.png",
    "cursed_tile": _ROOT / "docs/modifiers/gold_3_cursed_tile.png",
    "mystery_shop": _ROOT / "docs/modifiers/gold_3_mystery_shop.png",
    "echo_bench": _ROOT / "docs/modifiers/diamond_1_echo_bench.png",
    "invisibility_tile": _ROOT / "docs/modifiers/diamond_1_invisibility_tile.png",
}

_FORBIDDEN_ALIASES: dict[str, str] = {
    "archers": "archer",
    "stab_goblins": "stab_goblin",
    "spear_goblins": "spear_goblin",
    "dart_goblins": "dart_goblin",
    "allied_advance": "team_size",
    "lumberjack_jar": "lumberjacks_jar",
}


def validate_canonical_id(raw_id: str, category: str) -> str:
    """Validate and enforce exact snake_case IDs matching mt_data.py."""
    cleaned = raw_id.strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned in _FORBIDDEN_ALIASES:
        canonical = _FORBIDDEN_ALIASES[cleaned]
        raise ValueError(
            f"Invalid {category} ID {raw_id!r}: use canonical snake_case ID {canonical!r} (never {cleaned!r})."
        )
    if category == "troop":
        valid = CANONICAL_TROOP_IDS
    elif category == "board_troop":
        valid = CANONICAL_BOARD_TROOP_IDS
    elif category == "modifier":
        valid = CANONICAL_MODIFIER_IDS
    elif category == "item":
        valid = CANONICAL_ITEM_IDS
    elif category == "quest":
        valid = CANONICAL_QUEST_IDS
    else:
        raise ValueError(f"Unknown category: {category}")
    if cleaned not in valid:
        raise ValueError(
            f"Unknown {category} ID {raw_id!r}. Must be one of canonical Season 12 IDs: {', '.join(valid)}."
        )
    return cleaned


def _load_rgb_frame_from_image(image_path: Path) -> np.ndarray:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")
    client_bgr = crop_video_to_client(bgr)
    return cv2.cvtColor(client_bgr, cv2.COLOR_BGR2RGB)


def _load_rgb_frame_from_video(
    video_path: Path, *, frame_idx: int | None = None, time_s: float | None = None
) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    try:
        if frame_idx is None:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            frame_idx = max(0, int(round((time_s or 0.0) * fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            raise RuntimeError(f"Unable to read frame {frame_idx} from {video_path}")
        client_bgr = crop_video_to_client(bgr)
        return cv2.cvtColor(client_bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def _resolve_rgb_frame(args: argparse.Namespace) -> np.ndarray:
    if getattr(args, "image", None):
        return _load_rgb_frame_from_image(Path(args.image))
    video = Path(getattr(args, "video", None) or DEFAULT_VIDEO_PATH)
    return _load_rgb_frame_from_video(
        video,
        frame_idx=getattr(args, "frame", None),
        time_s=getattr(args, "time", None),
    )


def _read_bank_dict(bank_path: Path) -> dict[str, tuple[list[str], np.ndarray]]:
    state: dict[str, tuple[list[str], np.ndarray]] = {
        "troop": ([], np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)),
        "bench_troop": ([], np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)),
        "board_troop": ([], np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)),
        "popup_troop": ([], np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)),
        "trait": ([], np.zeros((0, TRAIT_FEATURE_DIM), dtype=np.float32)),
        "item": ([], np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)),
        "quest": ([], np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)),
        "modifier": ([], np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)),
        "digit": ([], np.zeros((0, GLYPH_FEATURE_DIM), dtype=np.float32)),
        "quest_char": ([], np.zeros((0, GLYPH_FEATURE_DIM), dtype=np.float32)),
    }
    if not bank_path.is_file():
        return state
    with np.load(bank_path, allow_pickle=False) as data:
        if "troop_ids" in data and "troop_vecs" in data and len(data["troop_ids"]) > 0:
            state["troop"] = ([str(x) for x in data["troop_ids"].tolist()], np.asarray(data["troop_vecs"], dtype=np.float32))
        if "bench_troop_ids" in data and "bench_troop_vecs" in data and len(data["bench_troop_ids"]) > 0:
            state["bench_troop"] = (
                [str(x) for x in data["bench_troop_ids"].tolist()],
                np.asarray(data["bench_troop_vecs"], dtype=np.float32),
            )
        if "board_troop_ids" in data and "board_troop_vecs" in data and len(data["board_troop_ids"]) > 0:
            state["board_troop"] = (
                [str(x) for x in data["board_troop_ids"].tolist()],
                np.asarray(data["board_troop_vecs"], dtype=np.float32),
            )
        if "popup_troop_ids" in data and "popup_troop_vecs" in data and len(data["popup_troop_ids"]) > 0:
            state["popup_troop"] = (
                [str(x) for x in data["popup_troop_ids"].tolist()],
                np.asarray(data["popup_troop_vecs"], dtype=np.float32),
            )
        if "trait_ids" in data and "trait_vecs" in data and len(data["trait_ids"]) > 0:
            state["trait"] = (
                [str(x) for x in data["trait_ids"].tolist()],
                np.asarray(data["trait_vecs"], dtype=np.float32),
            )
        if "left_trait_ids" in data and "left_trait_vecs" in data:
            state["left_trait"] = (data["left_trait_ids"].tolist(), np.asarray(data["left_trait_vecs"], dtype=np.float32))
        if "item_ids" in data and "item_vecs" in data and len(data["item_ids"]) > 0:
            state["item"] = ([str(x) for x in data["item_ids"].tolist()], np.asarray(data["item_vecs"], dtype=np.float32))
        if "quest_ids" in data and "quest_vecs" in data and len(data["quest_ids"]) > 0:
            state["quest"] = ([str(x) for x in data["quest_ids"].tolist()], np.asarray(data["quest_vecs"], dtype=np.float32))
        if "modifier_ids" in data and "modifier_vecs" in data and len(data["modifier_ids"]) > 0:
            state["modifier"] = ([str(x) for x in data["modifier_ids"].tolist()], np.asarray(data["modifier_vecs"], dtype=np.float32))
        if "digit_chars" in data and "digit_vecs" in data and len(data["digit_chars"]) > 0:
            state["digit"] = ([str(x) for x in data["digit_chars"].tolist()], np.asarray(data["digit_vecs"], dtype=np.float32))
        if "quest_char_chars" in data and "quest_char_vecs" in data and len(data["quest_char_chars"]) > 0:
            state["quest_char"] = (
                [str(x) for x in data["quest_char_chars"].tolist()],
                np.asarray(data["quest_char_vecs"], dtype=np.float32),
            )
    return state


def _save_bank_dict(bank_path: Path, state: dict[str, tuple[list[str], np.ndarray]]) -> None:
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    t_ids, t_vecs = state["troop"]
    bt_ids, bt_vecs = state.get("bench_troop", ([], np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)))
    bdt_ids, bdt_vecs = state.get("board_troop", ([], np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)))
    pt_ids, pt_vecs = state.get("popup_troop", ([], np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)))
    tr_ids, tr_vecs = state.get("trait", ([], np.zeros((0, TRAIT_FEATURE_DIM), dtype=np.float32)))
    # These icons are sourced from FlightRecorder, not the bootstrap videos.
    if "left_trait" not in state and bank_path.is_file():
        state["left_trait"] = _read_bank_dict(bank_path).get(
            "left_trait", ([], np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32))
        )
    lt_ids, lt_vecs = state.get("left_trait", ([], np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)))
    i_ids, i_vecs = state["item"]
    q_ids, q_vecs = state["quest"]
    m_ids, m_vecs = state.get("modifier", ([], np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)))
    d_ids, d_vecs = state["digit"]
    qc_ids, qc_vecs = state.get("quest_char", ([], np.zeros((0, GLYPH_FEATURE_DIM), dtype=np.float32)))
    np.savez_compressed(
        bank_path,
        meta_version=np.array([4], dtype=np.int32),
        troop_ids=np.array(t_ids, dtype=np.str_),
        troop_vecs=np.asarray(t_vecs, dtype=np.float32),
        bench_troop_ids=np.array(bt_ids, dtype=np.str_),
        bench_troop_vecs=np.asarray(bt_vecs, dtype=np.float32),
        board_troop_ids=np.array(bdt_ids, dtype=np.str_),
        board_troop_vecs=np.asarray(bdt_vecs, dtype=np.float32),
        popup_troop_ids=np.array(pt_ids, dtype=np.str_),
        popup_troop_vecs=np.asarray(pt_vecs, dtype=np.float32),
        trait_ids=np.array(tr_ids, dtype=np.str_),
        trait_vecs=np.asarray(tr_vecs, dtype=np.float32),
        left_trait_ids=np.array(lt_ids, dtype=np.str_),
        left_trait_vecs=np.asarray(lt_vecs, dtype=np.float32),
        item_ids=np.array(i_ids, dtype=np.str_),
        item_vecs=np.asarray(i_vecs, dtype=np.float32),
        quest_ids=np.array(q_ids, dtype=np.str_),
        quest_vecs=np.asarray(q_vecs, dtype=np.float32),
        modifier_ids=np.array(m_ids, dtype=np.str_),
        modifier_vecs=np.asarray(m_vecs, dtype=np.float32),
        digit_chars=np.array(d_ids, dtype=np.str_),
        digit_vecs=np.asarray(d_vecs, dtype=np.float32),
        quest_char_chars=np.array(qc_ids, dtype=np.str_),
        quest_char_vecs=np.asarray(qc_vecs, dtype=np.float32),
    )


def _upsert_vector(
    state: dict[str, tuple[list[str], np.ndarray]],
    key: str,
    label: str,
    vec: np.ndarray,
    *,
    overwrite: bool,
    append_variant: bool,
) -> None:
    labels, vecs = state[key]
    exists = label in labels
    if exists and not overwrite and not append_variant:
        raise ValueError(
            f"ID {label!r} already exists in '{key}' bank (pass --overwrite to replace or --append-variant to add a variant)."
        )
    vec_2d = vec.reshape(1, -1).astype(np.float32)
    if exists and overwrite:
        keep_idx = [i for i, existing in enumerate(labels) if existing != label]
        labels = [labels[i] for i in keep_idx]
        vecs = vecs[keep_idx] if keep_idx else np.zeros((0, vec.shape[0]), dtype=np.float32)

    labels.append(label)
    vecs = np.vstack([vecs, vec_2d]) if vecs.shape[0] > 0 else vec_2d
    state[key] = (labels, vecs)


def _slice_rect(rgb: np.ndarray, rect: tuple[float, float, float, float], layout: UILayout) -> np.ndarray:
    x0, y0, x1, y1 = layout.to_pixel_rect(rect, CLIENT_WIDTH, CLIENT_HEIGHT)
    return rgb[y0:y1, x0:x1]


def render_layout_preview(
    rgb: np.ndarray,
    out_path: Path = DEFAULT_PREVIEW_PATH,
    layout: UILayout = DEFAULT_LAYOUT,
) -> Path:
    """Render an annotated BGR debug image showing all layout coordinates on a 608x1094 client frame."""
    bgr = cv2.cvtColor(crop_video_to_client(rgb), cv2.COLOR_RGB2BGR).copy()

    # 1. All 20 board hexes (4x5)
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            px, py = layout.to_pixel_point(layout.hex_center(HexCoord(r, c)), CLIENT_WIDTH, CLIENT_HEIGHT)
            cv2.circle(bgr, (px, py), 5, (0, 0, 255), -1)
            cv2.circle(bgr, (px, py), 7, (255, 255, 255), 1)
            cv2.putText(
                bgr,
                f"{r},{c}",
                (px - 13, py + 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )

    # 2. 5 bench slots & 3D sprite ROIs
    for idx, pt in enumerate(layout.bench_slot_centers):
        bx0, by0, bx1, by1 = layout.to_pixel_rect(layout.bench_sprite_rects[idx], CLIENT_WIDTH, CLIENT_HEIGHT)
        cv2.rectangle(bgr, (bx0, by0), (bx1, by1), (80, 220, 80), 1)
        px, py = layout.to_pixel_point(pt, CLIENT_WIDTH, CLIENT_HEIGHT)
        cv2.circle(bgr, (px, py), 5, (0, 255, 0), -1)
        cv2.putText(bgr, f"B{idx}", (px - 10, py - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1, cv2.LINE_AA)

    # 2b. Top player scouting tap points & scouting left trait ROIs
    for idx, pt in enumerate(layout.top_player_slot_points):
        px, py = layout.to_pixel_point(pt, CLIENT_WIDTH, CLIENT_HEIGHT)
        cv2.circle(bgr, (px, py), 5, (255, 220, 0), -1)
        cv2.putText(bgr, f"P{idx}", (px + 6, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 220, 0), 1, cv2.LINE_AA)
    for tr_rect in layout.scouting_trait_icon_rects:
        tx0, ty0, tx1, ty1 = layout.to_pixel_rect(tr_rect, CLIENT_WIDTH, CLIENT_HEIGHT)
        cv2.rectangle(bgr, (tx0, ty0), (tx1, ty1), (200, 180, 255), 1)

    # 3. 3 shop slots: card box, portrait box, cost box, arrow box, trait boxes, tap center
    for s in range(SHOP_SIZE):
        x0, y0, x1, y1 = layout.to_pixel_rect(layout.shop_card_rects[s], CLIENT_WIDTH, CLIENT_HEIGHT)
        cv2.rectangle(bgr, (x0, y0), (x1, y1), (255, 200, 0), 1)
        px0, py0, px1, py1 = layout.to_pixel_rect(layout.shop_portrait_rects[s], CLIENT_WIDTH, CLIENT_HEIGHT)
        cv2.rectangle(bgr, (px0, py0), (px1, py1), (0, 255, 0), 1)
        cx0, cy0, cx1, cy1 = layout.to_pixel_rect(layout.shop_cost_digit_rects[s], CLIENT_WIDTH, CLIENT_HEIGHT)
        cv2.rectangle(bgr, (cx0, cy0), (cx1, cy1), (0, 165, 255), 1)
        ax0, ay0, ax1, ay1 = layout.to_pixel_rect(layout.shop_arrow_rects[s], CLIENT_WIDTH, CLIENT_HEIGHT)
        cv2.rectangle(bgr, (ax0, ay0), (ax1, ay1), (0, 255, 128), 1)
        for tr_rect in (layout.shop_trait_left_rects[s], layout.shop_trait_right_rects[s]):
            tx0, ty0, tx1, ty1 = layout.to_pixel_rect(tr_rect, CLIENT_WIDTH, CLIENT_HEIGHT)
            cv2.rectangle(bgr, (tx0, ty0), (tx1, ty1), (255, 128, 255), 1)
        sx, sy = layout.to_pixel_point(layout.shop_slot_centers[s], CLIENT_WIDTH, CLIENT_HEIGHT)
        cv2.drawMarker(bgr, (sx, sy), (0, 255, 255), cv2.MARKER_CROSS, 10, 1)

    # 4. Inventory slot + HUD ROIs
    rect_specs = [
        (layout.arena_orb_rect, (120, 255, 180), "ORBS"),
        (layout.inventory_slot_rect, (255, 0, 255), "INV"),
        (layout.elixir_drop_rect, (0, 140, 255), "DROP"),
        (layout.elixir_digit_rect, (0, 215, 255), "ELX"),
        (layout.time_left_rect, (255, 255, 0), "TIME"),
        (layout.team_cap_pawn_rect, (255, 200, 100), "PAWN"),
        (layout.team_cap_text_rect, (255, 255, 255), "CAP"),
        (layout.king_hp_badge_rect, (0, 255, 255), "HP"),
        (layout.damage_close_rect, (0, 0, 255), "DMG_X"),
    ]
    for rect, color, label in rect_specs:
        x0, y0, x1, y1 = layout.to_pixel_rect(rect, CLIENT_WIDTH, CLIENT_HEIGHT)
        cv2.rectangle(bgr, (x0, y0), (x1, y1), color, 1)
        cv2.putText(bgr, label, (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)

    # 5. Interactive UI / modal buttons
    btn_specs = [
        (layout.damage_close_button, (0, 0, 255), "DMG_X"),
        (layout.scouting_back_button, (255, 200, 0), "BACK"),
        (layout.unit_sell_button, (0, 255, 0), "SELL_1B"),
        (layout.unit_sell_button_equipped, (0, 200, 100), "SELL_2B"),
        (layout.unit_unequip_button, (0, 255, 255), "UNEQUIP"),
        (layout.unit_popup_dismiss_point, (200, 200, 200), "DISMISS"),
        (layout.quest_option_points[0], (255, 100, 255), "Q0"),
        (layout.quest_option_points[1], (255, 100, 255), "Q1"),
    ]
    for pt, color, label in btn_specs:
        px, py = layout.to_pixel_point(pt, CLIENT_WIDTH, CLIENT_HEIGHT)
        cv2.circle(bgr, (px, py), 4, color, -1)
        cv2.putText(bgr, label, (px + 6, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), bgr)
    return out_path


# Verified cursor-free frames from video01.mp4
_VIDEO_TROOP_SOURCES: tuple[tuple[str, int, int], ...] = (
    # Bright full-size shop frames
    ("royal_ghost", 0, 0),
    ("mega_knight", 0, 1),
    ("goblin_machine", 0, 2),
    ("goblin_machine", 546, 0),
    ("pekka", 546, 1),
    ("archer", 786, 0),
    ("bomber", 786, 1),
    ("skeleton_king", 786, 2),
    ("mini_pekka", 1050, 0),
    ("magic_archer", 1065, 1),
    ("magic_archer", 5310, 0),
    ("archer_queen", 2022, 0),
    ("musketeer", 2022, 1),
    ("bandit", 2022, 2),
    ("giant", 5718, 1),
    ("dark_prince", 2190, 1),
    ("golden_knight", 3600, 0),
    ("firecracker", 3600, 1),
    ("valkyrie", 3600, 2),
    ("boss_bandit", 6160, 1),
    ("princess", 5718, 0),
    ("dart_goblin", 6168, 0),
    # Dimmed variants for extra robustness
    ("goblin_machine", 144, 0),
    ("pekka", 144, 1),
    ("royal_ghost", 144, 2),
    ("archer_queen", 1242, 0),
    ("musketeer", 1242, 1),
    ("bandit", 1242, 2),
    ("giant", 2088, 0),
    ("golden_knight", 2226, 0),
    ("firecracker", 2226, 1),
    ("valkyrie", 2226, 2),
    ("boss_bandit", 3690, 0),
    ("dart_goblin", 6276, 1),
)

_VIDEO_ITEM_SOURCES: tuple[tuple[str, int], ...] = (
    ("lumberjacks_jar", 546),
    ("lumberjacks_jar", 660),
    ("ace_emblem", 5490),
    ("ace_emblem", 5796),
)

_VIDEO_QUEST_SOURCES: tuple[tuple[str, int, int], ...] = (
    ("steady_income", 210, 0),
    ("steady_income", 240, 0),
    ("extra_elixir", 210, 1),
    ("random_recruit", 5490, 0),
    ("ace_emblem", 5490, 1),
    ("team_size", 5535, 0),
    ("pekka", 5535, 1),
)

# Verified cursor-free frames from video02.mp4 (side-by-side v2)
_VIDEO2_TROOP_SOURCES: tuple[tuple[str, int, int], ...] = (
    ("knight", 3240, 0),
    ("spear_goblin", 3810, 2),
    ("witch", 2100, 2),
    ("stab_goblin", 4320, 2),
    ("giant", 330, 0),
    ("royal_ghost", 330, 1),
    ("magic_archer", 330, 2),
    ("skeleton_king", 2100, 0),
    ("princess", 2100, 1),
    ("musketeer", 3810, 0),
    ("archer", 3240, 2),
    ("bandit", 4200, 0),
    ("goblin_machine", 4200, 1),
)

_VIDEO2_QUEST_SOURCES: tuple[tuple[str, int, int], ...] = (
    ("knight", 3630, 0),
    ("extra_elixir", 3630, 1),
    ("trait_dummy", 5310, 0),
    ("merge_more", 5310, 1),
    ("legendary_lance", 5460, 0),
    ("giant_3star", 5460, 1),
)

_VIDEO2_QUEST_RECRUIT_SOURCES: tuple[tuple[str, int, int], ...] = (
    ("knight", 3630, 0),
    ("giant", 5460, 1),
)

# Verified cursor-free frames from video03.mp4 (side-by-side v3, 1720x1108)
_VIDEO3_TROOP_SOURCES: tuple[tuple[str, int, int], ...] = (
    ("giant", 240, 0),
    ("golden_knight", 240, 1),
    ("valkyrie", 240, 2),
    ("princess", 330, 0),
    ("stab_goblin", 330, 1),
    ("spear_goblin", 330, 2),
    ("archer_queen", 1500, 0),
    ("musketeer", 1500, 1),
    ("mini_pekka", 1500, 2),
    ("dark_prince", 2370, 0),
    ("valkyrie", 2370, 1),
    ("archer", 2370, 2),
    ("dark_prince", 2970, 0),
    ("goblin_machine", 2970, 1),
    ("giant", 2970, 2),
    ("valkyrie", 4620, 0),
    ("dark_prince", 4620, 1),
    ("golden_knight", 4620, 2),
    ("royal_ghost", 4920, 0),
    ("bomber", 4920, 1),
    ("skeleton_king", 4920, 2),
    ("royal_ghost", 5655, 0),
    ("bomber", 5655, 1),
    ("skeleton_king", 5655, 2),
    ("witch", 6060, 0),
    ("goblin_machine", 6060, 1),
    ("bomber", 6060, 2),
    ("dart_goblin", 6165, 0),
    ("royal_ghost", 6165, 1),
    ("stab_goblin", 6165, 2),
    ("boss_bandit", 6240, 0),
    ("mega_knight", 6240, 1),
    ("royal_ghost", 6240, 2),
    ("witch", 6630, 0),
    ("firecracker", 6630, 1),
    ("pekka", 6630, 2),
)

_VIDEO3_ITEM_SOURCES: tuple[tuple[str, int], ...] = (
    ("princes_lance", 555),
    ("princes_lance", 720),
    ("princes_lance", 1200),
    ("princes_lance", 1500),
    ("pekkas_sword", 5880),
    ("pekkas_sword", 6060),
    ("pekkas_sword", 6240),
    ("pekkas_sword", 6825),
)

_VIDEO3_QUEST_SOURCES: tuple[tuple[str, int, int], ...] = (
    ("steady_income", 5730, 0),
    ("pekkas_sword", 5730, 1),
    ("random_recruit", 5820, 0),
    ("valkyrie_2star", 5820, 1),
)

_VIDEO3_QUEST_RECRUIT_SOURCES: tuple[tuple[str, int, int], ...] = (
    ("valkyrie", 5820, 1),
)

# 3D bench troop sprite sources across Video 1, Video 2, and Video 3 (troop_id, frame_idx, bench_slot)
_VIDEO_BENCH_TROOP_SOURCES: tuple[tuple[str, int, int], ...] = (
    ("mega_knight", 540, 0),
    ("archer", 1080, 0),
    ("mini_pekka", 1080, 1),
    ("archer", 2022, 0),
    ("mini_pekka", 2022, 1),
    ("giant", 2250, 0),
    ("giant", 5796, 0),
    ("knight", 3600, 1),
    ("knight", 5796, 1),
    ("dark_prince", 3750, 2),
    ("valkyrie", 3840, 2),
    ("valkyrie", 5796, 3),
    ("bandit", 5700, 2),
    ("bandit", 5796, 2),
    ("bandit", 6090, 2),
    ("firecracker", 6120, 3),
)

_VIDEO2_BENCH_TROOP_SOURCES: tuple[tuple[str, int, int], ...] = (
    ("golden_knight", 3960, 0),
    ("valkyrie", 4260, 0),
    ("dart_goblin", 7080, 0),
    ("spear_goblin", 7200, 1),
    ("dart_goblin", 7320, 0),
)

_VIDEO3_BENCH_TROOP_SOURCES: tuple[tuple[str, int, int], ...] = (
    ("pekka", 1500, 0),
    ("valkyrie", 2970, 0),
    ("musketeer", 2970, 1),
    ("valkyrie", 3900, 0),
    ("musketeer", 3900, 1),
    ("dark_prince", 3900, 2),
    ("bomber", 3900, 4),
    ("valkyrie", 4620, 0),
    ("musketeer", 4620, 1),
    ("dark_prince", 4620, 2),
    ("stab_goblin", 4620, 3),
    ("archer", 4620, 4),
    ("goblin_machine", 6240, 0),
    ("musketeer", 6240, 1),
    ("dark_prince", 6240, 2),
    ("royal_ghost", 6240, 3),
    ("archer", 6240, 4),
    ("goblin_machine", 6630, 0),
    ("valkyrie", 6630, 3),
    ("archer", 6630, 4),
)

# Top-bar trait popup & scouting left-column trait icon sources (frame_idx, player_or_trait_slot, trait_id)
_VIDEO_POPUP_TRAIT_SOURCES: tuple[tuple[int, int, str], ...] = (
    (660, 1, "warrior"),
    (750, 3, "tank"),
    (840, 3, "ace"),
    (2070, 2, "superstar"),
    (2160, 1, "noble"),
    (2160, 3, "ranger"),
    (2280, 3, "assassin"),
)
_VIDEO_SCOUT_TRAIT_SOURCES: tuple[tuple[int, int, str], ...] = (
    (630, 0, "undead"),
    (4200, 0, "ace"),
    (4200, 1, "tank"),
    (4200, 2, "noble"),
    (4200, 3, "ranger"),
)
_VIDEO2_POPUP_TRAIT_SOURCES: tuple[tuple[int, int, str], ...] = (
    (900, 2, "clan"),
    (2160, 0, "warrior"),
    (3660, 2, "assassin"),
)
_VIDEO3_POPUP_TRAIT_SOURCES: tuple[tuple[int, int, str], ...] = (
    (390, 2, "blaster"),
    (1380, 1, "forest"),
    (1740, 3, "undead"),
    (2970, 1, "goblin"),
    (4080, 2, "assassin"),
    (4350, 0, "assassin"),
)

# Top-bar 2*/3* troop popup icon sources (frame_idx, player_slot, troop_id)
_VIDEO_POPUP_TROOP_SOURCES: tuple[tuple[int, int, str], ...] = (
    (600, 2, "bandit"),
    (720, 2, "firecracker"),
    (1140, 1, "mega_knight"),
    (2070, 1, "stab_goblin"),
    (2280, 1, "archer"),
    (2340, 1, "knight"),
    (3750, 3, "archer"),
    (5340, 1, "princess"),
    (6240, 0, "golden_knight"),
)
_VIDEO2_POPUP_TROOP_SOURCES: tuple[tuple[int, int, str], ...] = (
    (1020, 2, "stab_goblin"),
    (2310, 0, "giant"),
)
_VIDEO3_POPUP_TROOP_SOURCES: tuple[tuple[int, int, str], ...] = (
    (2400, 2, "knight"),
    (3900, 1, "spear_goblin"),
    (5685, 1, "valkyrie"),
    (6060, 1, "bomber"),
)

# Verified 3D bench sprites & scouting trait icons from v4 (video04.mp4) and v5 (video05.mp4)
_VIDEO4_BENCH_TROOP_SOURCES: tuple[tuple[str, int, int], ...] = (
    ("bomber", 1560, 0),
    ("firecracker", 4680, 0),
)
_VIDEO4_SCOUT_TRAIT_SOURCES: tuple[tuple[int, int, str], ...] = (
    (1380, 0, "ranger"),
    (1380, 1, "noble"),
    (2700, 0, "ace"),
    (4140, 0, "ace"),
    (4140, 1, "assassin"),
)
_VIDEO5_BENCH_TROOP_SOURCES: tuple[tuple[str, int, int], ...] = (
    ("pekka", 930, 0),
    ("spear_goblin", 2580, 0),
    ("knight", 3540, 0),
    ("spear_goblin", 3600, 2),
    ("spear_goblin", 3646, 2),
    ("firecracker", 3695, 0),
    ("spear_goblin", 3695, 2),
    ("spear_goblin", 4200, 2),
    ("firecracker", 4200, 3),
)
_VIDEO5_SCOUT_TRAIT_SOURCES: tuple[tuple[int, int, str], ...] = (
    (870, 0, "noble"),
    (870, 1, "blaster"),
    (2070, 0, "goblin"),
    (3615, 0, "noble"),
    (3615, 1, "blaster"),
)

_VIDEO6_BENCH_TROOP_SOURCES: tuple[tuple[str, int, int], ...] = (
    ("knight", 300, 0),
    ("archer", 4950, 1),
    ("stab_goblin", 6420, 2),
)

_VIDEO7_BENCH_TROOP_SOURCES: tuple[tuple[str, int, int], ...] = (
    ("boss_bandit", 1500, 0),
    ("mini_pekka", 1500, 2),
    ("spear_goblin", 2700, 2),
)

_VIDEO8_BENCH_TROOP_SOURCES: tuple[tuple[str, int, int], ...] = (
    ("stab_goblin", 1230, 0),
    ("stab_goblin", 1230, 1),
    ("bomber", 1230, 2),
    ("archer", 3600, 1),
    ("archer", 5400, 3),
    ("stab_goblin", 5400, 4),
)

_VIDEO9_BENCH_TROOP_SOURCES: tuple[tuple[str, int, int], ...] = (
    ("magic_archer", 1500, 0),
    ("boss_bandit", 2700, 1),
    ("magic_archer", 2700, 3),
    ("dart_goblin", 5850, 0),
    ("mega_knight", 5850, 1),
    ("mini_pekka", 6300, 0),
    ("mega_knight", 6300, 1),
    ("stab_goblin", 6300, 2),
    ("royal_ghost", 6300, 4),
    ("knight", 7800, 0),
    ("goblin_machine", 9750, 2),
)

_VIDEO10_BENCH_TROOP_SOURCES: tuple[tuple[str, int, int], ...] = (
    ("royal_ghost", 900, 0),
    ("knight", 900, 1),
    ("dart_goblin", 900, 2),
    ("spear_goblin", 900, 3),
    ("pekka", 1650, 4),
    ("archer", 2100, 0),
)

_VIDEO11_BENCH_TROOP_SOURCES: tuple[tuple[str, int, int], ...] = (
    ("firecracker", 4350, 1),
    ("firecracker", 4350, 4),
    ("dart_goblin", 4500, 2),
    ("mini_pekka", 4500, 3),
)

_VIDEO12_BENCH_TROOP_SOURCES: tuple[tuple[str, int, int], ...] = (
    ("musketeer", 8400, 0),
    ("firecracker", 8400, 1),
    ("dark_prince", 8400, 3),
    ("spear_goblin", 8400, 4),
    ("bomber", 10440, 3),
)

_VIDEO13_BENCH_TROOP_SOURCES: tuple[tuple[str, int, int], ...] = (
    ("dark_prince", 3000, 0),
    ("boss_bandit", 3000, 4),
    ("dark_prince", 8835, 2),
    ("pekka", 8835, 3),
    ("spear_goblin", 8940, 1),
    ("dark_prince", 8940, 2),
    ("goblin_machine", 10920, 0),
    ("spear_goblin", 10920, 1),
    ("archer", 10920, 4),
    ("knight", 13800, 0),
    ("dart_goblin", 13800, 2),
)

_VIDEO12_QUEST_SOURCES: tuple[tuple[str, int, int], ...] = (
    ("extra_elixir", 2340, 0),
    ("fishermans_hook", 2340, 1),
)

_VIDEO13_QUEST_SOURCES: tuple[tuple[str, int, int], ...] = (
    ("valkyries_axe", 1500, 0),
    ("random_recruit", 1500, 1),
    ("trait_dummy", 2430, 0),
    ("merge_more", 2430, 1),
)

# Verified own-board and scouted-board 3D grass-background troop/building sources:
# (video_tag, frame_idx, row, col, canonical_id, is_scout)
_BOARD_TROOP_SOURCES: tuple[tuple[str, int, int, int, str, bool], ...] = (
    # Own board (V1..V6)
    ("v1", 5796, 0, 0, "pekka", False),
    ("v1", 5796, 0, 1, "mega_knight", False),
    ("v1", 5796, 0, 2, "bandit", False),
    ("v1", 5796, 0, 3, "dark_prince", False),
    ("v1", 5796, 1, 0, "mini_pekka", False),
    ("v1", 5796, 3, 2, "archer_queen", False),
    ("v1", 6120, 3, 2, "archer_queen", False),
    ("v2", 2160, 0, 1, "giant", False),
    ("v2", 2160, 0, 2, "valkyrie", False),
    ("v2", 2160, 3, 2, "archer", False),
    ("v2", 6000, 0, 0, "goblin_machine", False),
    ("v2", 6000, 0, 1, "giant", False),
    ("v2", 6000, 0, 2, "golden_knight", False),
    ("v2", 6000, 3, 0, "musketeer", False),
    ("v2", 6000, 3, 1, "elixir_collector", False),
    ("v2", 6000, 3, 2, "trait_dummy", False),
    ("v2", 6000, 3, 3, "musketeer", False),
    ("v2", 7200, 3, 2, "trait_dummy", False),
    ("v3", 6240, 0, 0, "valkyrie", False),
    ("v3", 6240, 0, 2, "valkyrie", False),
    ("v3", 6240, 0, 3, "knight", False),
    ("v3", 6240, 3, 2, "spear_goblin", False),
    ("v3", 6240, 3, 3, "bomber", False),
    ("v3", 6630, 0, 0, "royal_ghost", False),
    ("v4", 1800, 3, 1, "princess", False),
    ("v4", 4200, 0, 1, "mega_knight", False),
    ("v4", 4200, 0, 2, "mini_pekka", False),
    ("v4", 4200, 3, 1, "princess", False),
    ("v4", 4200, 3, 3, "firecracker", False),
    ("v5", 240, 0, 1, "dark_prince", False),
    ("v5", 3600, 0, 1, "goblin_machine", False),
    ("v5", 3600, 3, 0, "golden_knight", False),
    ("v5", 3600, 3, 1, "musketeer", False),
    ("v5", 3600, 3, 2, "dart_goblin", False),
    ("v6", 6420, 0, 0, "skeleton_king", False),
    ("v6", 6420, 0, 2, "knight", False),
    ("v6", 6420, 3, 0, "valkyrie", False),
    ("v6", 6420, 3, 2, "archer_queen", False),
    # Own board (V7..V11 upscaled live windows)
    ("v7", 4260, 0, 2, "mega_knight", False),
    ("v7", 4260, 3, 1, "princess", False),
    ("v7", 6600, 0, 1, "boss_bandit", False),
    ("v7", 6600, 0, 4, "archer", False),
    ("v8", 2250, 0, 1, "stab_goblin", False),
    ("v8", 2250, 0, 2, "knight", False),
    ("v8", 5400, 0, 1, "royal_ghost", False),
    ("v8", 5400, 3, 2, "spear_goblin", False),
    ("v9", 1500, 0, 1, "boss_bandit", False),
    ("v9", 2700, 3, 1, "spear_goblin", False),
    ("v9", 4350, 0, 2, "magic_archer", False),
    ("v9", 5850, 3, 1, "princess", False),
    ("v9", 6300, 0, 2, "magic_archer", False),
    ("v9", 6300, 3, 3, "firecracker", False),
    ("v9", 7800, 3, 0, "bomber", False),
    ("v9", 9750, 0, 2, "magic_archer", False),
    ("v9", 9750, 0, 3, "knight", False),
    ("v10", 540, 0, 2, "stab_goblin", False),
    ("v10", 540, 3, 2, "dart_goblin", False),
    ("v10", 900, 3, 0, "spear_goblin", False),
    ("v10", 2100, 3, 0, "dart_goblin", False),
    ("v11", 540, 3, 1, "spear_goblin", False),
    ("v11", 1440, 0, 2, "stab_goblin", False),
    ("v11", 1440, 3, 1, "spear_goblin", False),
    ("v11", 2850, 3, 0, "stab_goblin", False),
    ("v11", 4500, 0, 1, "stab_goblin", False),
    ("v11", 4500, 0, 2, "boss_bandit", False),
    ("v12", 7920, 0, 3, "golden_knight", False),
    ("v12", 7920, 3, 1, "magic_archer", False),
    ("v12", 7920, 3, 3, "archer", False),
    ("v12", 9570, 3, 4, "princess", False),
    ("v12", 10440, 3, 2, "firecracker", False),
    ("v12", 10440, 3, 4, "archer", False),
    ("v13", 540, 3, 2, "mortar", False),
    ("v13", 600, 3, 0, "mortar", False),
    ("v13", 1800, 0, 2, "mortar", False),
    ("v13", 1800, 3, 2, "executioner", False),
    ("v13", 1950, 0, 1, "boss_bandit", False),
    ("v13", 2565, 0, 2, "mortar", False),
    ("v13", 3000, 0, 2, "mortar", False),
    ("v13", 3000, 3, 2, "executioner", False),
    ("v13", 7050, 0, 0, "mini_pekka", False),
    ("v13", 8835, 0, 0, "mini_pekka", False),
    ("v13", 8835, 0, 3, "goblin_machine", False),
    ("v13", 8835, 0, 4, "stab_goblin", False),
    ("v13", 8940, 0, 4, "stab_goblin", False),
    ("v13", 10320, 3, 0, "princess", False),
    ("v13", 10680, 3, 1, "archer", False),
    ("v13", 10920, 0, 2, "mini_pekka", False),
    ("v13", 10920, 3, 0, "princess", False),
    ("v13", 13800, 0, 2, "mini_pekka", False),
    ("v13", 13800, 0, 3, "pekka", False),
    ("v13", 13800, 3, 0, "princess", False),
    ("v13", 13800, 3, 1, "dart_goblin", False),
    ("v13", 13800, 3, 2, "spear_goblin", False),
    ("v13", 13800, 3, 4, "archer", False),
    ("v13", 14145, 3, 4, "archer", False),
    # Scouted opponent board (front-facing sprites)
    ("v1", 4200, 0, 3, "mega_knight", True),
    ("v1", 4200, 2, 1, "executioner", True),
    ("v1", 4200, 2, 3, "musketeer", True),
    ("v1", 4200, 3, 4, "magic_archer", True),
    ("v5", 870, 1, 2, "knight", True),
    ("v5", 870, 3, 0, "firecracker", True),
    ("v5", 870, 3, 4, "princess", True),
    ("v5", 3615, 1, 1, "golden_knight", True),
    ("v5", 3615, 1, 2, "knight", True),
    ("v5", 3615, 3, 0, "firecracker", True),
    ("v5", 3615, 3, 2, "musketeer", True),
    ("v5", 3615, 3, 4, "princess", True),
)


def _extract_modifier_icon_patch(png_path: Path) -> np.ndarray | None:
    """Extract the inner icon patch from the tooltip-selected cyan hex in a modifier PNG."""
    bgr = cv2.imread(str(png_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    cyan = cv2.inRange(hsv, (85, 100, 130), (105, 255, 255))
    nc, _, stats, _ = cv2.connectedComponentsWithStats(cyan, connectivity=8)
    cands: list[tuple[int, int, int, int]] = []
    for i in range(1, nc):
        x, y, w, h, area = stats[i]
        if 36 <= w <= 56 and 42 <= h <= 64 and area >= 800:
            cands.append((int(x), int(y), int(w), int(h)))
    if not cands:
        return None
    best: tuple[int, int, int, int] | None = None
    best_wh = -1
    for hx, hy, hw, hh in cands:
        strip = rgb[max(0, hy - 18) : hy, hx + hw // 4 : hx + 3 * hw // 4]
        wh = int(np.count_nonzero(strip.min(axis=2) >= 220)) if strip.size else 0
        if wh > best_wh:
            best_wh = wh
            best = (hx, hy, hw, hh)
    if best is None:
        return None
    hx, hy, hw, hh = best
    return rgb[hy + 8 : hy + hh - 8, hx + 6 : hx + hw - 6]


def _extract_board_unit_patch(
    rgb: np.ndarray, layout: UILayout, row: int, col: int, *, scout: bool = False
) -> np.ndarray | None:
    """Extract HP-bar-relative 48x64 3D sprite crop from a board or scouted-board hex."""
    if not scout:
        cx, cy = layout.to_pixel_point(layout.hex_center(HexCoord(row, col)), CLIENT_WIDTH, CLIENT_HEIGHT)
        hhw = int(round(layout.board_hp_search_half_w * CLIENT_WIDTH))
        hdt = int(round(layout.board_hp_search_dy_top * CLIENT_HEIGHT))
        hdb = int(round(layout.board_hp_search_dy_bot * CLIENT_HEIGHT))
        wx0 = max(0, cx - hhw)
        wx1 = min(CLIENT_WIDTH, max(wx0 + 1, cx + hhw + 2))
        wy0 = max(0, cy + hdt)
        wy1 = min(CLIENT_HEIGHT, max(wy0 + 1, cy + hdb))
        hp_hsv = cv2.cvtColor(rgb[wy0:wy1, wx0:wx1], cv2.COLOR_RGB2HSV)
        cyan_win = cv2.inRange(hp_hsv, (88, 120, 140), (112, 255, 255))
        row_sums = cyan_win.sum(axis=1)
        if row_sums.size == 0:
            return None
        best_ry = int(np.argmax(row_sums))
        u3 = cyan_win[max(0, best_ry - 1) : min(cyan_win.shape[0], best_ry + 2)].any(axis=0)
        cols = np.flatnonzero(u3)
        if cols.size == 0:
            return None
        u3_span = int(cols[-1] - cols[0] + 1)
        if not ((int(row_sums[best_ry]) >= 2800 and u3_span >= 20) or (int(cols.size) >= 15 and u3_span >= 22)):
            return None
        bar_x0 = wx0 + int(cols[0])
        bar_y = wy0 + best_ry
    else:
        sx0, sy0, sx1, sy1 = layout.to_pixel_rect(layout.scouting_board_rect, CLIENT_WIDTH, CLIENT_HEIGHT)
        sb_hsv = cv2.cvtColor(rgb[sy0:sy1, sx0:sx1], cv2.COLOR_RGB2HSV)
        red_m = cv2.inRange(sb_hsv, (0, 120, 120), (12, 255, 255)) | cv2.inRange(
            sb_hsv, (162, 120, 120), (180, 255, 255)
        )
        nc, _, stats, _ = cv2.connectedComponentsWithStats(red_m, connectivity=8)
        hx, hy = layout.to_pixel_point(layout.scouted_hex_center(HexCoord(row, col)), CLIENT_WIDTH, CLIENT_HEIGHT)
        best_bar: tuple[int, int] | None = None
        best_d2 = 54.0 * 54.0
        for idx in range(1, nc):
            bx, by, bw, bh, area = stats[idx]
            if bw >= 26 and 4 <= bh <= 14 and area >= 95 and bw >= 2.2 * bh:
                fx = float(sx0 + bx) + 0.35 * float(bw)
                fy = float(sy0 + by) + 76.0
                d2 = (fx - float(hx)) ** 2 + (fy - float(hy)) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_bar = (sx0 + int(bx), sy0 + int(by))
        if best_bar is None:
            return None
        bar_x0, bar_y = best_bar

    bcx = bar_x0 + 18
    py0 = max(0, bar_y + 8)
    py1 = min(CLIENT_HEIGHT, bar_y + 72)
    px0 = max(0, bcx - 24)
    px1 = min(CLIENT_WIDTH, bcx + 24)
    if py1 - py0 < 16 or px1 - px0 < 16:
        return None
    return rgb[py0:py1, px0:px1]


def _extract_topbar_popup_crops(
    rgb: np.ndarray, slot: int
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return (trait_icon_34x34, troop_portrait_26x28) inside a top-bar white popup card."""
    slot_w = CLIENT_WIDTH // 4
    x0 = slot * slot_w
    slot_rgb = rgb[:92, x0 : x0 + slot_w]
    core = slot_rgb[14:78, 34:118].min(axis=2) >= 220
    if int(np.count_nonzero(core)) < 480:
        return None, None
    ys, xs = np.nonzero(core)
    bx0, by0 = 34 + int(xs.min()), 14 + int(ys.min())
    bx1, by1 = 34 + int(xs.max()), 14 + int(ys.max())
    if (bx1 - bx0) < 44 or (by1 - by0) < 44:
        return None, None
    cx = (bx0 + bx1) // 2
    trait_crop = slot_rgb[by0 + 4 : min(92, by0 + 38), max(0, cx - 17) : min(slot_w, cx + 17)]
    troop_crop = slot_rgb[by0 + 7 : min(92, by0 + 33), max(0, cx - 14) : min(slot_w, cx + 14)]
    return trait_crop, troop_crop


def _load_frames_dict(video_path: Path, frame_indices: set[int]) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    cache: dict[int, np.ndarray] = {}
    cur_pos = -1000
    try:
        for fidx in sorted(frame_indices):
            if 0 <= cur_pos <= fidx and (fidx - cur_pos) <= 90:
                while cur_pos < fidx:
                    if not cap.grab():
                        raise RuntimeError(f"Failed to grab up to frame {fidx} from {video_path}")
                    cur_pos += 1
                ok, bgr = cap.read()
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                ok, bgr = cap.read()
            if not ok or bgr is None:
                raise RuntimeError(f"Failed to read frame {fidx} from {video_path}")
            cur_pos = fidx + 1
            cache[fidx] = cv2.cvtColor(crop_video_to_client(bgr), cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
    return cache


def calibrate_from_video(
    video_path: Path = DEFAULT_VIDEO_PATH,
    bank_path: Path = DEFAULT_BANK_PATH,
    preview_path: Path = DEFAULT_PREVIEW_PATH,
    layout: UILayout = DEFAULT_LAYOUT,
    video2_path: Path | None = None,
    video3_path: Path | None = None,
    video4_path: Path | None = None,
    video5_path: Path | None = None,
    video6_path: Path | None = None,
) -> Path:
    """Build assets/templates/bank.npz and layout_preview.jpg from reference match videos."""
    needed_frames: set[int] = {5796}
    for _, fidx, _ in _VIDEO_TROOP_SOURCES:
        needed_frames.add(fidx)
    for _, fidx in _VIDEO_ITEM_SOURCES:
        needed_frames.add(fidx)
    for _, fidx, _ in _VIDEO_QUEST_SOURCES:
        needed_frames.add(fidx)
    for _, fidx, _ in _VIDEO_BENCH_TROOP_SOURCES:
        needed_frames.add(fidx)
    for fidx, _, _ in _VIDEO_POPUP_TRAIT_SOURCES:
        needed_frames.add(fidx)
    for fidx, _, _ in _VIDEO_SCOUT_TRAIT_SOURCES:
        needed_frames.add(fidx)
    for fidx, _, _ in _VIDEO_POPUP_TROOP_SOURCES:
        needed_frames.add(fidx)
    for vtag, fidx, _, _, _, _ in _BOARD_TROOP_SOURCES:
        if vtag == "v1":
            needed_frames.add(fidx)

    time_digit_frames = {
        546: "20",
        576: "19",
        606: "18",
        636: "17",
        666: "16",
        696: "15",
        726: "14",
        756: "13",
        786: "12",
        816: "11",
        846: "10",
    }
    elixir_digit_frames = {0: "5", 546: "7", 786: "11", 2190: "4", 2226: "0"}
    cost_digit_frames = {0: ("3", "4", "4"), 786: ("2", "2", "5")}
    team_cap_frames = {546: "1/3", 735: "2/3", 2088: "4/4", 3600: "4/5", 3690: "5/5", 5796: "6/6"}
    v1_topbar_hp_entries: tuple[tuple[int, int, str], ...] = (
        (0, 0, "10"),
        (540, 3, "7"),
        (4200, 0, "8"),
        (4200, 1, "7"),
        (4200, 2, "5"),
        (4200, 3, "4"),
        (5796, 3, "1"),
    )
    v1_quest_title_frames = {
        240: ((0, "SteadyIncome"), (1, "ExtraElixir")),
        5460: ((0, "RandomRecruit"), (1, "AceEmblem")),
        5520: ((0, "AlliedAdvance"),),
    }

    for fset in (
        time_digit_frames,
        elixir_digit_frames,
        cost_digit_frames,
        team_cap_frames,
        v1_quest_title_frames,
    ):
        needed_frames.update(fset.keys())
    needed_frames.update(fidx for fidx, _, _ in v1_topbar_hp_entries)

    rgb_cache = _load_frames_dict(video_path, needed_frames)

    troop_ids: list[str] = []
    troop_vecs: list[np.ndarray] = []
    for tid, fidx, slot in _VIDEO_TROOP_SOURCES:
        canonical = validate_canonical_id(tid, "troop")
        patch = _slice_rect(rgb_cache[fidx], layout.shop_portrait_rects[slot], layout)
        troop_ids.append(canonical)
        troop_vecs.append(extract_patch_feature(patch))

    bench_troop_ids: list[str] = []
    bench_troop_vecs: list[np.ndarray] = []
    for tid, fidx, bslot in _VIDEO_BENCH_TROOP_SOURCES:
        canonical = validate_canonical_id(tid, "troop")
        patch = _slice_rect(rgb_cache[fidx], layout.bench_sprite_rects[bslot], layout)
        bench_troop_ids.append(canonical)
        bench_troop_vecs.append(extract_patch_feature(patch))

    trait_ids: list[str] = []
    trait_vecs: list[np.ndarray] = []
    for fidx, pslot, tr_id in _VIDEO_POPUP_TRAIT_SOURCES:
        t_crop, _ = _extract_topbar_popup_crops(rgb_cache[fidx], pslot)
        if t_crop is not None:
            vec = extract_trait_feature(t_crop)
            if float(np.linalg.norm(vec)) > 0.5:
                trait_ids.append(tr_id)
                trait_vecs.append(vec)
    for fidx, kslot, tr_id in _VIDEO_SCOUT_TRAIT_SOURCES:
        t_crop = _slice_rect(rgb_cache[fidx], layout.scouting_trait_icon_rects[kslot], layout)
        vec = extract_trait_feature(t_crop)
        if float(np.linalg.norm(vec)) > 0.5:
            trait_ids.append(tr_id)
            trait_vecs.append(vec)

    popup_troop_ids: list[str] = []
    popup_troop_vecs: list[np.ndarray] = []
    for fidx, pslot, tid in _VIDEO_POPUP_TROOP_SOURCES:
        canonical = validate_canonical_id(tid, "troop")
        _, p_crop = _extract_topbar_popup_crops(rgb_cache[fidx], pslot)
        if p_crop is not None and p_crop.size > 0:
            popup_troop_ids.append(canonical)
            popup_troop_vecs.append(extract_patch_feature(p_crop))

    item_ids: list[str] = []
    item_vecs: list[np.ndarray] = []
    for iid, fidx in _VIDEO_ITEM_SOURCES:
        canonical = validate_canonical_id(iid, "item")
        patch = _slice_rect(rgb_cache[fidx], layout.inventory_slot_rect, layout)
        item_ids.append(canonical)
        item_vecs.append(extract_patch_feature(patch))

    quest_ids: list[str] = []
    quest_vecs: list[np.ndarray] = []
    for qid, fidx, opt_idx in _VIDEO_QUEST_SOURCES:
        canonical = validate_canonical_id(qid, "quest")
        patch = _slice_rect(rgb_cache[fidx], layout.quest_icon_rects[opt_idx], layout)
        quest_ids.append(canonical)
        quest_vecs.append(extract_patch_feature(patch))

    digit_chars: list[str] = []
    digit_vecs: list[np.ndarray] = []
    quest_char_chars: list[str] = []
    quest_char_vecs: list[np.ndarray] = []

    for fidx, expected in time_digit_frames.items():
        roi = _slice_rect(rgb_cache[fidx], layout.time_left_rect, layout)
        boxes = _segment_glyph_boxes(roi, v_thresh=195, s_max=80, min_h=8, min_area=12)
        if len(boxes) == len(expected):
            for ch, b in zip(expected, boxes):
                digit_chars.append(ch)
                digit_vecs.append(extract_glyph_feature(b[4]))

    for fidx, expected in elixir_digit_frames.items():
        roi = _slice_rect(rgb_cache[fidx], layout.elixir_digit_rect, layout)
        boxes = _segment_glyph_boxes(roi, v_thresh=205, s_max=75, min_h=12, min_area=20)
        if len(boxes) == len(expected):
            for ch, b in zip(expected, boxes):
                digit_chars.append(ch)
                digit_vecs.append(extract_glyph_feature(b[4]))

    for fidx, costs in cost_digit_frames.items():
        for slot, expected in enumerate(costs):
            roi = _slice_rect(rgb_cache[fidx], layout.shop_cost_digit_rects[slot], layout)
            boxes = _segment_glyph_boxes(roi, v_thresh=195, s_max=80, min_h=8, min_area=10)
            if len(boxes) == len(expected):
                for ch, b in zip(expected, boxes):
                    digit_chars.append(ch)
                    digit_vecs.append(extract_glyph_feature(b[4]))

    for fidx, expected in team_cap_frames.items():
        roi = _slice_rect(rgb_cache[fidx], layout.team_cap_text_rect, layout)
        boxes = _segment_glyph_boxes(
            roi, v_thresh=115, s_max=150, local_contrast=True, min_h=9, min_area=14
        )
        if len(boxes) == len(expected):
            for ch, b in zip(expected, boxes):
                digit_chars.append(ch)
                digit_vecs.append(extract_glyph_feature(b[4]))

    slot_w = CLIENT_WIDTH // 4
    for fidx, slot, expected in v1_topbar_hp_entries:
        x0 = slot * slot_w
        roi = rgb_cache[fidx][75:97, x0 + int(slot_w * 0.70) : min(CLIENT_WIDTH, x0 + slot_w + 5)]
        boxes = _segment_glyph_boxes(roi, v_thresh=190, s_max=75, min_h=7, min_area=9)
        if len(boxes) == len(expected):
            for ch, b in zip(expected, boxes):
                digit_chars.append(ch)
                digit_vecs.append(extract_glyph_feature(b[4]))

    for fidx, items in v1_quest_title_frames.items():
        for opt_idx, expected in items:
            roi = _slice_rect(rgb_cache[fidx], layout.quest_title_rects[opt_idx], layout)
            boxes = _segment_quest_title_boxes(roi)
            if len(boxes) == len(expected):
                for ch, b in zip(expected, boxes):
                    quest_char_chars.append(ch)
                    quest_char_vecs.append(extract_glyph_feature(b[4]))

    # Extract star-tier digit '3' from v1 quest 5520 opt 1 ("Get a 3-Star copy...")
    desc_roi_5520 = _slice_rect(rgb_cache[5520], layout.quest_desc_rects[1], layout)
    desc_boxes_5520 = _segment_glyph_boxes(desc_roi_5520[:26], v_thresh=185, s_max=95, min_h=7, min_area=8)
    star_3_boxes = [b for b in desc_boxes_5520 if 45 <= b[0] <= 58 and b[1] <= 6 and (b[3] - b[1]) >= 10]
    if len(star_3_boxes) == 1:
        quest_char_chars.append("3")
        quest_char_vecs.append(extract_glyph_feature(star_3_boxes[0][4]))

    # Optional secondary calibration from side-by-side v2 recording
    if video2_path is None and video_path == DEFAULT_VIDEO_PATH and DEFAULT_VIDEO2_PATH.is_file():
        video2_path = DEFAULT_VIDEO2_PATH

    v2_cache: dict[int, np.ndarray] = {}
    if video2_path is not None and video2_path.is_file():
        v2_needed: set[int] = set()
        for _, fidx, _ in _VIDEO2_TROOP_SOURCES:
            v2_needed.add(fidx)
        for _, fidx, _ in _VIDEO2_QUEST_SOURCES:
            v2_needed.add(fidx)
        for _, fidx, _ in _VIDEO2_QUEST_RECRUIT_SOURCES:
            v2_needed.add(fidx)
        for _, fidx, _ in _VIDEO2_BENCH_TROOP_SOURCES:
            v2_needed.add(fidx)
        for fidx, _, _ in _VIDEO2_POPUP_TRAIT_SOURCES:
            v2_needed.add(fidx)
        for fidx, _, _ in _VIDEO2_POPUP_TROOP_SOURCES:
            v2_needed.add(fidx)
        for vtag, fidx, _, _, _, _ in _BOARD_TROOP_SOURCES:
            if vtag == "v2":
                v2_needed.add(fidx)

        v2_elixir_frames = {
            0: "2",
            840: "7",
            900: "3",
            2100: "8",
            2280: "4",
            2310: "0",
            2340: "1",
            3600: "13",
            3720: "16",
            3810: "14",
            3840: "11",
            3960: "6",
            5850: "10",
            5910: "5",
        }
        v2_team_cap_frames = {0: "2/2", 900: "3/3", 2160: "4/4", 3840: "5/5", 6000: "6/6"}
        v2_topbar_hp_frames: tuple[tuple[int, int, str], ...] = (
            (0, 0, "10"),
            (0, 1, "10"),
            (0, 2, "10"),
            (0, 3, "12"),
            (480, 0, "10"),
            (480, 1, "10"),
            (480, 2, "10"),
            (5850, 2, "1"),
        )
        v2_quest_title_frames = {
            3630: ((0, "Knight"), (1, "ExtraElixir")),
            5310: ((0, "TraitDummy"), (1, "MergeMore")),
            5460: ((1, "Giant"),),
        }
        v2_needed.update(v2_elixir_frames.keys())
        v2_needed.update(v2_team_cap_frames.keys())
        v2_needed.update(fidx for fidx, _, _ in v2_topbar_hp_frames)
        v2_needed.update(v2_quest_title_frames.keys())

        v2_cache = _load_frames_dict(video2_path, v2_needed)

        for tid, fidx, slot in _VIDEO2_TROOP_SOURCES:
            canonical = validate_canonical_id(tid, "troop")
            patch = _slice_rect(v2_cache[fidx], layout.shop_portrait_rects[slot], layout)
            troop_ids.append(canonical)
            troop_vecs.append(extract_patch_feature(patch))

        for tid, fidx, opt_idx in _VIDEO2_QUEST_RECRUIT_SOURCES:
            canonical = validate_canonical_id(tid, "troop")
            patch = _slice_rect(v2_cache[fidx], layout.quest_recruit_portrait_rects[opt_idx], layout)
            troop_ids.append(canonical)
            troop_vecs.append(extract_patch_feature(patch))

        for tid, fidx, bslot in _VIDEO2_BENCH_TROOP_SOURCES:
            canonical = validate_canonical_id(tid, "troop")
            patch = _slice_rect(v2_cache[fidx], layout.bench_sprite_rects[bslot], layout)
            bench_troop_ids.append(canonical)
            bench_troop_vecs.append(extract_patch_feature(patch))

        for fidx, pslot, tr_id in _VIDEO2_POPUP_TRAIT_SOURCES:
            t_crop, _ = _extract_topbar_popup_crops(v2_cache[fidx], pslot)
            if t_crop is not None:
                vec = extract_trait_feature(t_crop)
                if float(np.linalg.norm(vec)) > 0.5:
                    trait_ids.append(tr_id)
                    trait_vecs.append(vec)

        for fidx, pslot, tid in _VIDEO2_POPUP_TROOP_SOURCES:
            canonical = validate_canonical_id(tid, "troop")
            _, p_crop = _extract_topbar_popup_crops(v2_cache[fidx], pslot)
            if p_crop is not None and p_crop.size > 0:
                popup_troop_ids.append(canonical)
                popup_troop_vecs.append(extract_patch_feature(p_crop))

        for qid, fidx, opt_idx in _VIDEO2_QUEST_SOURCES:
            canonical = validate_canonical_id(qid, "quest")
            patch = _slice_rect(v2_cache[fidx], layout.quest_icon_rects[opt_idx], layout)
            quest_ids.append(canonical)
            quest_vecs.append(extract_patch_feature(patch))

        for fidx, expected in v2_elixir_frames.items():
            roi = _slice_rect(v2_cache[fidx], layout.elixir_digit_rect, layout)
            boxes = _segment_glyph_boxes(roi, v_thresh=205, s_max=75, min_h=12, min_area=20)
            if len(boxes) == len(expected):
                for ch, b in zip(expected, boxes):
                    digit_chars.append(ch)
                    digit_vecs.append(extract_glyph_feature(b[4]))

        for fidx, expected in v2_team_cap_frames.items():
            roi = _slice_rect(v2_cache[fidx], layout.team_cap_text_rect, layout)
            boxes = _segment_glyph_boxes(
                roi, v_thresh=115, s_max=150, local_contrast=True, min_h=9, min_area=14
            )
            if len(boxes) == len(expected):
                for ch, b in zip(expected, boxes):
                    digit_chars.append(ch)
                    digit_vecs.append(extract_glyph_feature(b[4]))

        for fidx, slot, expected in v2_topbar_hp_frames:
            x0 = slot * slot_w
            roi = v2_cache[fidx][75:97, x0 + int(slot_w * 0.70) : min(CLIENT_WIDTH, x0 + slot_w + 5)]
            boxes = _segment_glyph_boxes(roi, v_thresh=190, s_max=75, min_h=7, min_area=9)
            if len(boxes) == len(expected):
                for ch, b in zip(expected, boxes):
                    digit_chars.append(ch)
                    digit_vecs.append(extract_glyph_feature(b[4]))

        for fidx, items in v2_quest_title_frames.items():
            for opt_idx, expected in items:
                roi = _slice_rect(v2_cache[fidx], layout.quest_title_rects[opt_idx], layout)
                boxes = _segment_quest_title_boxes(roi)
                if len(boxes) == len(expected):
                    for ch, b in zip(expected, boxes):
                        quest_char_chars.append(ch)
                        quest_char_vecs.append(extract_glyph_feature(b[4]))

        # Extract star-tier digits '1' and '3' from v2 quest descriptions ("Get a X-Star copy...")
        for fidx, opt_idx, star_ch in ((3630, 0, "1"), (5460, 1, "3")):
            d_roi = _slice_rect(v2_cache[fidx], layout.quest_desc_rects[opt_idx], layout)
            d_boxes = _segment_glyph_boxes(d_roi[:26], v_thresh=185, s_max=95, min_h=7, min_area=8)
            star_boxes = [b for b in d_boxes if 45 <= b[0] <= 58 and b[1] <= 6 and (b[3] - b[1]) >= 10]
            if len(star_boxes) == 1:
                quest_char_chars.append(star_ch)
                quest_char_vecs.append(extract_glyph_feature(star_boxes[0][4]))

    # Optional tertiary calibration from side-by-side v3 recording (1720x1108)
    if video3_path is None and video_path == DEFAULT_VIDEO_PATH and DEFAULT_VIDEO3_PATH.is_file():
        video3_path = DEFAULT_VIDEO3_PATH

    v3_cache: dict[int, np.ndarray] = {}
    if video3_path is not None and video3_path.is_file():
        v3_needed: set[int] = set()
        for _, fidx, _ in _VIDEO3_TROOP_SOURCES:
            v3_needed.add(fidx)
        for _, fidx in _VIDEO3_ITEM_SOURCES:
            v3_needed.add(fidx)
        for _, fidx, _ in _VIDEO3_QUEST_SOURCES:
            v3_needed.add(fidx)
        for _, fidx, _ in _VIDEO3_QUEST_RECRUIT_SOURCES:
            v3_needed.add(fidx)
        for _, fidx, _ in _VIDEO3_BENCH_TROOP_SOURCES:
            v3_needed.add(fidx)
        for fidx, _, _ in _VIDEO3_POPUP_TRAIT_SOURCES:
            v3_needed.add(fidx)
        for fidx, _, _ in _VIDEO3_POPUP_TROOP_SOURCES:
            v3_needed.add(fidx)
        for vtag, fidx, _, _, _, _ in _BOARD_TROOP_SOURCES:
            if vtag == "v3":
                v3_needed.add(fidx)

        v3_topbar_hp_frames: tuple[tuple[int, int, str], ...] = (
            (1200, 0, "10"),
            (1200, 1, "10"),
            (1200, 2, "8"),
            (1200, 3, "7"),
            (2970, 0, "10"),
            (2970, 1, "7"),
            (2970, 2, "6"),
            (2970, 3, "4"),
            (3900, 0, "10"),
            (3900, 1, "4"),
            (3900, 2, "3"),
            (5730, 0, "10"),
            (5730, 1, "2"),
            (5730, 2, "2"),
        )
        v3_quest_title_frames = {
            5730: ((0, "SteadyIncome"),),
            5820: ((0, "RandomRecruit"), (1, "Valkyrie")),
        }
        v3_needed.update(fidx for fidx, _, _ in v3_topbar_hp_frames)
        v3_needed.update(v3_quest_title_frames.keys())

        v3_cache = _load_frames_dict(video3_path, v3_needed)

        for tid, fidx, slot in _VIDEO3_TROOP_SOURCES:
            canonical = validate_canonical_id(tid, "troop")
            patch = _slice_rect(v3_cache[fidx], layout.shop_portrait_rects[slot], layout)
            troop_ids.append(canonical)
            troop_vecs.append(extract_patch_feature(patch))

        for tid, fidx, opt_idx in _VIDEO3_QUEST_RECRUIT_SOURCES:
            canonical = validate_canonical_id(tid, "troop")
            patch = _slice_rect(v3_cache[fidx], layout.quest_recruit_portrait_rects[opt_idx], layout)
            troop_ids.append(canonical)
            troop_vecs.append(extract_patch_feature(patch))

        for iid, fidx in _VIDEO3_ITEM_SOURCES:
            canonical = validate_canonical_id(iid, "item")
            patch = _slice_rect(v3_cache[fidx], layout.inventory_slot_rect, layout)
            item_ids.append(canonical)
            item_vecs.append(extract_patch_feature(patch))

        for qid, fidx, opt_idx in _VIDEO3_QUEST_SOURCES:
            canonical = validate_canonical_id(qid, "quest")
            patch = _slice_rect(v3_cache[fidx], layout.quest_icon_rects[opt_idx], layout)
            quest_ids.append(canonical)
            quest_vecs.append(extract_patch_feature(patch))

        for tid, fidx, bslot in _VIDEO3_BENCH_TROOP_SOURCES:
            canonical = validate_canonical_id(tid, "troop")
            patch = _slice_rect(v3_cache[fidx], layout.bench_sprite_rects[bslot], layout)
            bench_troop_ids.append(canonical)
            bench_troop_vecs.append(extract_patch_feature(patch))

        for fidx, pslot, tr_id in _VIDEO3_POPUP_TRAIT_SOURCES:
            t_crop, _ = _extract_topbar_popup_crops(v3_cache[fidx], pslot)
            if t_crop is not None:
                vec = extract_trait_feature(t_crop)
                if float(np.linalg.norm(vec)) > 0.5:
                    trait_ids.append(tr_id)
                    trait_vecs.append(vec)

        for fidx, pslot, tid in _VIDEO3_POPUP_TROOP_SOURCES:
            canonical = validate_canonical_id(tid, "troop")
            _, p_crop = _extract_topbar_popup_crops(v3_cache[fidx], pslot)
            if p_crop is not None and p_crop.size > 0:
                popup_troop_ids.append(canonical)
                popup_troop_vecs.append(extract_patch_feature(p_crop))

        for fidx, slot, expected in v3_topbar_hp_frames:
            x0 = slot * slot_w
            roi = v3_cache[fidx][75:97, x0 + int(slot_w * 0.70) : min(CLIENT_WIDTH, x0 + slot_w + 5)]
            boxes = _segment_glyph_boxes(roi, v_thresh=190, s_max=75, min_h=7, min_area=9)
            if len(boxes) == len(expected):
                for ch, b in zip(expected, boxes):
                    digit_chars.append(ch)
                    digit_vecs.append(extract_glyph_feature(b[4]))

        for fidx, items in v3_quest_title_frames.items():
            for opt_idx, expected in items:
                roi = _slice_rect(v3_cache[fidx], layout.quest_title_rects[opt_idx], layout)
                boxes = _segment_quest_title_boxes(roi)
                if len(boxes) == len(expected):
                    for ch, b in zip(expected, boxes):
                        quest_char_chars.append(ch)
                        quest_char_vecs.append(extract_glyph_feature(b[4]))

        # Extract star-tier digit '2' from v3 quest 5820 opt 1 ("Get a 2-Star copy of this unit")
        d_roi_5820 = _slice_rect(v3_cache[5820], layout.quest_desc_rects[1], layout)
        d_boxes_5820 = _segment_glyph_boxes(d_roi_5820[:26], v_thresh=185, s_max=95, min_h=7, min_area=8)
        star_2_boxes = [b for b in d_boxes_5820 if 42 <= b[0] <= 60 and b[1] <= 6 and (b[3] - b[1]) >= 9]
        if len(star_2_boxes) == 1:
            quest_char_chars.append("2")
            quest_char_vecs.append(extract_glyph_feature(star_2_boxes[0][4]))

    # Optional v4 calibration (1626x1066 OBS-cropped side-by-side)
    if video4_path is None and video_path == DEFAULT_VIDEO_PATH and DEFAULT_VIDEO4_PATH.is_file():
        video4_path = DEFAULT_VIDEO4_PATH

    v4_cache: dict[int, np.ndarray] = {}
    if video4_path is not None and video4_path.is_file():
        v4_needed: set[int] = set()
        for _, fidx, _ in _VIDEO4_BENCH_TROOP_SOURCES:
            v4_needed.add(fidx)
        for fidx, _, _ in _VIDEO4_SCOUT_TRAIT_SOURCES:
            v4_needed.add(fidx)
        for vtag, fidx, _, _, _, _ in _BOARD_TROOP_SOURCES:
            if vtag == "v4":
                v4_needed.add(fidx)
        v4_cache = _load_frames_dict(video4_path, v4_needed)
        for tid, fidx, bslot in _VIDEO4_BENCH_TROOP_SOURCES:
            canonical = validate_canonical_id(tid, "troop")
            patch = _slice_rect(v4_cache[fidx], layout.bench_sprite_rects[bslot], layout)
            bench_troop_ids.append(canonical)
            bench_troop_vecs.append(extract_patch_feature(patch))
        for fidx, kslot, tr_id in _VIDEO4_SCOUT_TRAIT_SOURCES:
            t_crop = _slice_rect(v4_cache[fidx], layout.scouting_trait_icon_rects[kslot], layout)
            vec = extract_trait_feature(t_crop)
            if float(np.linalg.norm(vec)) > 0.5:
                trait_ids.append(tr_id)
                trait_vecs.append(vec)

    # Optional v5 calibration (1440x1110 side-by-side)
    if video5_path is None and video_path == DEFAULT_VIDEO_PATH and DEFAULT_VIDEO5_PATH.is_file():
        video5_path = DEFAULT_VIDEO5_PATH

    v5_cache: dict[int, np.ndarray] = {}
    if video5_path is not None and video5_path.is_file():
        v5_needed: set[int] = set()
        for _, fidx, _ in _VIDEO5_BENCH_TROOP_SOURCES:
            v5_needed.add(fidx)
        for fidx, _, _ in _VIDEO5_SCOUT_TRAIT_SOURCES:
            v5_needed.add(fidx)
        for vtag, fidx, _, _, _, _ in _BOARD_TROOP_SOURCES:
            if vtag == "v5":
                v5_needed.add(fidx)
        v5_cache = _load_frames_dict(video5_path, v5_needed)
        for tid, fidx, bslot in _VIDEO5_BENCH_TROOP_SOURCES:
            canonical = validate_canonical_id(tid, "troop")
            patch = _slice_rect(v5_cache[fidx], layout.bench_sprite_rects[bslot], layout)
            bench_troop_ids.append(canonical)
            bench_troop_vecs.append(extract_patch_feature(patch))
        for fidx, kslot, tr_id in _VIDEO5_SCOUT_TRAIT_SOURCES:
            t_crop = _slice_rect(v5_cache[fidx], layout.scouting_trait_icon_rects[kslot], layout)
            vec = extract_trait_feature(t_crop)
            if float(np.linalg.norm(vec)) > 0.5:
                trait_ids.append(tr_id)
                trait_vecs.append(vec)

    # Optional v6 calibration (1546x870 side-by-side)
    if video6_path is None and video_path == DEFAULT_VIDEO_PATH and DEFAULT_VIDEO6_PATH.is_file():
        video6_path = DEFAULT_VIDEO6_PATH

    v6_cache: dict[int, np.ndarray] = {}
    if video6_path is not None and video6_path.is_file():
        v6_needed: set[int] = set()
        for _, fidx, _ in _VIDEO6_BENCH_TROOP_SOURCES:
            v6_needed.add(fidx)
        for vtag, fidx, _, _, _, _ in _BOARD_TROOP_SOURCES:
            if vtag == "v6":
                v6_needed.add(fidx)
        v6_cache = _load_frames_dict(video6_path, v6_needed)
        for tid, fidx, bslot in _VIDEO6_BENCH_TROOP_SOURCES:
            canonical = validate_canonical_id(tid, "troop")
            patch = _slice_rect(v6_cache[fidx], layout.bench_sprite_rects[bslot], layout)
            bench_troop_ids.append(canonical)
            bench_troop_vecs.append(extract_patch_feature(patch))

    # Optional v7..v13 calibration (20261208-*.mp4 upscaled live windows)
    extra_video_specs = (
        ("v7", DEFAULT_VIDEO7_PATH, _VIDEO7_BENCH_TROOP_SOURCES, (), ()),
        ("v8", DEFAULT_VIDEO8_PATH, _VIDEO8_BENCH_TROOP_SOURCES, (), ()),
        ("v9", DEFAULT_VIDEO9_PATH, _VIDEO9_BENCH_TROOP_SOURCES, (), ()),
        ("v10", DEFAULT_VIDEO10_PATH, _VIDEO10_BENCH_TROOP_SOURCES, (), ()),
        ("v11", DEFAULT_VIDEO11_PATH, _VIDEO11_BENCH_TROOP_SOURCES, ((4500, 2, "3"),), ()),
        ("v12", DEFAULT_VIDEO12_PATH, _VIDEO12_BENCH_TROOP_SOURCES, (), _VIDEO12_QUEST_SOURCES),
        ("v13", DEFAULT_VIDEO13_PATH, _VIDEO13_BENCH_TROOP_SOURCES, (), _VIDEO13_QUEST_SOURCES),
    )
    extra_caches: dict[str, dict[int, np.ndarray]] = {}
    if video_path == DEFAULT_VIDEO_PATH:
        for vtag, vpath, bench_srcs, hp_srcs, q_srcs in extra_video_specs:
            if not vpath.is_file():
                continue
            v_needed: set[int] = {fidx for _, fidx, _ in bench_srcs}
            v_needed.update(fidx for fidx, _, _ in hp_srcs)
            v_needed.update(fidx for _, fidx, _ in q_srcs)
            if vtag == "v13":
                v_needed.add(1545)
            for btag, fidx, _, _, _, _ in _BOARD_TROOP_SOURCES:
                if btag == vtag:
                    v_needed.add(fidx)
            if not v_needed:
                continue
            vcache = _load_frames_dict(vpath, v_needed)
            extra_caches[vtag] = vcache
            for tid, fidx, bslot in bench_srcs:
                canonical = validate_canonical_id(tid, "troop")
                patch = _slice_rect(vcache[fidx], layout.bench_sprite_rects[bslot], layout)
                bench_troop_ids.append(canonical)
                bench_troop_vecs.append(extract_patch_feature(patch))
            for qid, fidx, opt_idx in q_srcs:
                canonical = validate_canonical_id(qid, "quest")
                patch = _slice_rect(vcache[fidx], layout.quest_icon_rects[opt_idx], layout)
                quest_ids.append(canonical)
                quest_vecs.append(extract_patch_feature(patch))
            for fidx, slot, expected in hp_srcs:
                x0 = slot * slot_w
                roi = vcache[fidx][75:97, x0 + int(slot_w * 0.70) : min(CLIENT_WIDTH, x0 + slot_w + 16)]
                boxes = [
                    b
                    for b in _segment_glyph_boxes(roi, v_thresh=175, s_max=85, min_h=6, min_area=7)
                    if 5 <= b[1] <= 14 and b[3] >= 14
                ]
                if len(boxes) == len(expected):
                    for ch, b in zip(expected, boxes):
                        if (b[2] - b[0]) < 3 or int(b[4].min()) > 0:
                            continue
                        digit_chars.append(ch)
                        digit_vecs.append(extract_glyph_feature(b[4]))
            if vtag == "v11" and 4500 in vcache:
                k_boxes = _segment_glyph_boxes(
                    vcache[4500][766:780, 512:528], v_thresh=165, s_max=85, min_h=5, min_area=5
                )
                if len(k_boxes) == 1 and (k_boxes[0][2] - k_boxes[0][0]) >= 3:
                    digit_chars.append("3")
                    digit_vecs.append(extract_glyph_feature(k_boxes[0][4]))

    # 3D grass-background board & scouted-board troop/building templates
    video_caches = {
        "v1": rgb_cache,
        "v2": v2_cache,
        "v3": v3_cache,
        "v4": v4_cache,
        "v5": v5_cache,
        "v6": v6_cache,
        **extra_caches,
    }
    board_troop_ids: list[str] = []
    board_troop_vecs: list[np.ndarray] = []
    for vtag, fidx, row, col, tid, is_scout in _BOARD_TROOP_SOURCES:
        vcache = video_caches.get(vtag, {})
        if fidx not in vcache:
            continue
        canonical = validate_canonical_id(tid, "board_troop")
        patch = _extract_board_unit_patch(vcache[fidx], layout, row, col, scout=is_scout)
        if patch is not None and patch.size > 0:
            board_troop_ids.append(canonical)
            board_troop_vecs.append(extract_patch_feature(patch))
    if "v13" in extra_caches and 1545 in extra_caches["v13"]:
        b_mortar_patch = _slice_rect(extra_caches["v13"][1545], layout.bench_sprite_rects[0], layout)
        if b_mortar_patch is not None and b_mortar_patch.size > 0:
            board_troop_ids.append(validate_canonical_id("mortar", "board_troop"))
            board_troop_vecs.append(extract_patch_feature(b_mortar_patch))

    # 20 Arena Modifier cyan-hex icon templates from reference PNGs
    modifier_ids: list[str] = []
    modifier_vecs: list[np.ndarray] = []
    for mod_id in CANONICAL_MODIFIER_IDS:
        png_path = _MODIFIER_PNG_MAP.get(mod_id)
        if png_path is not None and png_path.is_file():
            patch = _extract_modifier_icon_patch(png_path)
            if patch is not None and patch.size > 0:
                modifier_ids.append(mod_id)
                modifier_vecs.append(extract_patch_feature(patch))

    state = {
        "troop": (troop_ids, np.stack(troop_vecs, axis=0).astype(np.float32)),
        "bench_troop": (
            bench_troop_ids,
            np.stack(bench_troop_vecs, axis=0).astype(np.float32)
            if bench_troop_vecs
            else np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32),
        ),
        "board_troop": (
            board_troop_ids,
            np.stack(board_troop_vecs, axis=0).astype(np.float32)
            if board_troop_vecs
            else np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32),
        ),
        "popup_troop": (
            popup_troop_ids,
            np.stack(popup_troop_vecs, axis=0).astype(np.float32)
            if popup_troop_vecs
            else np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32),
        ),
        "trait": (
            trait_ids,
            np.stack(trait_vecs, axis=0).astype(np.float32)
            if trait_vecs
            else np.zeros((0, TRAIT_FEATURE_DIM), dtype=np.float32),
        ),
        "item": (item_ids, np.stack(item_vecs, axis=0).astype(np.float32)),
        "quest": (quest_ids, np.stack(quest_vecs, axis=0).astype(np.float32)),
        "modifier": (
            modifier_ids,
            np.stack(modifier_vecs, axis=0).astype(np.float32)
            if modifier_vecs
            else np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32),
        ),
        "digit": (digit_chars, np.stack(digit_vecs, axis=0).astype(np.float32)),
        "quest_char": (
            quest_char_chars,
            np.stack(quest_char_vecs, axis=0).astype(np.float32)
            if quest_char_vecs
            else np.zeros((0, GLYPH_FEATURE_DIM), dtype=np.float32),
        ),
    }
    _save_bank_dict(bank_path, state)
    render_layout_preview(rgb_cache[5796], out_path=preview_path, layout=layout)
    return bank_path


def _add_source_args(parser: argparse.ArgumentParser) -> None:
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", type=str, help="Path to screenshot PNG/JPG.")
    src.add_argument("--video", type=str, help="Path to video file.")
    parser.add_argument("--time", type=float, default=None, help="Timestamp in seconds (for --video).")
    parser.add_argument("--frame", type=int, default=None, help="Frame index (for --video).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="calibrate_video.py",
        description="Build or incrementally extend assets/templates/bank.npz and layout_preview.jpg.",
    )
    sub = parser.add_subparsers(dest="command")

    p_cal = sub.add_parser("calibrate", help="Calibrate full bank.npz and layout_preview.jpg from reference videos.")
    p_cal.add_argument("--video", type=str, default=str(DEFAULT_VIDEO_PATH))
    p_cal.add_argument("--video2", type=str, default=None, help="Optional secondary v2 side-by-side video.")
    p_cal.add_argument("--video3", type=str, default=None, help="Optional tertiary v3 side-by-side video.")
    p_cal.add_argument("--video4", type=str, default=None, help="Optional v4 side-by-side video.")
    p_cal.add_argument("--video5", type=str, default=None, help="Optional v5 side-by-side video.")
    p_cal.add_argument("--video6", type=str, default=None, help="Optional v6 side-by-side video.")
    p_cal.add_argument("--bank", type=str, default=str(DEFAULT_BANK_PATH))
    p_cal.add_argument("--preview", type=str, default=str(DEFAULT_PREVIEW_PATH))

    p_tr = sub.add_parser("add-troop", help="Add or update a shop troop portrait template.")
    p_tr.add_argument("--id", required=True, help="Canonical snake_case troop ID (e.g. 'archer', never 'archers').")
    _add_source_args(p_tr)
    p_tr.add_argument("--slot", type=int, choices=[0, 1, 2], required=True, help="Shop slot index (0, 1, or 2).")
    p_tr.add_argument("--bank", type=str, default=str(DEFAULT_BANK_PATH))
    p_tr.add_argument("--overwrite", action="store_true", help="Overwrite existing templates for this ID.")
    p_tr.add_argument("--append-variant", action="store_true", help="Append an additional reference variant for this ID.")

    p_bt = sub.add_parser("add-bench-troop", help="Add or update a bench 3D troop sprite template.")
    p_bt.add_argument("--id", required=True, help="Canonical snake_case troop ID (e.g. 'archer', never 'archers').")
    _add_source_args(p_bt)
    p_bt.add_argument("--slot", type=int, choices=[0, 1, 2, 3, 4], required=True, help="Bench slot index (0..4).")
    p_bt.add_argument("--bank", type=str, default=str(DEFAULT_BANK_PATH))
    p_bt.add_argument("--overwrite", action="store_true", help="Overwrite existing templates for this ID.")
    p_bt.add_argument("--append-variant", action="store_true", help="Append an additional reference variant for this ID.")

    p_it = sub.add_parser("add-item", help="Add or update an inventory item/emblem template.")
    p_it.add_argument("--id", required=True, help="Canonical snake_case item ID.")
    _add_source_args(p_it)
    p_it.add_argument("--bank", type=str, default=str(DEFAULT_BANK_PATH))
    p_it.add_argument("--overwrite", action="store_true")
    p_it.add_argument("--append-variant", action="store_true")

    p_qu = sub.add_parser("add-quest", help="Add or update a quest reward icon template.")
    p_qu.add_argument("--id", required=True, help="Canonical snake_case quest reward ID.")
    _add_source_args(p_qu)
    p_qu.add_argument("--option", type=int, choices=[0, 1], required=True, help="Quest option index (0=upper, 1=lower).")
    p_qu.add_argument("--bank", type=str, default=str(DEFAULT_BANK_PATH))
    p_qu.add_argument("--overwrite", action="store_true")
    p_qu.add_argument("--append-variant", action="store_true")

    p_dg = sub.add_parser("add-digit", help="Add or update a digit ('0'..'9' or '/') glyph template.")
    p_dg.add_argument("--char", required=True, choices=[*"0123456789", "/"], help="Glyph character.")
    _add_source_args(p_dg)
    p_dg.add_argument(
        "--region",
        required=True,
        choices=["elixir", "time_left", "cost", "team_cap"],
        help="HUD region to segment the glyph from.",
    )
    p_dg.add_argument("--slot", type=int, choices=[0, 1, 2], default=0, help="Shop slot when --region cost.")
    p_dg.add_argument("--index", type=int, default=0, help="Segmented glyph index in reading order.")
    p_dg.add_argument("--bank", type=str, default=str(DEFAULT_BANK_PATH))
    p_dg.add_argument("--overwrite", action="store_true")
    p_dg.add_argument("--append-variant", action="store_true")

    p_pv = sub.add_parser("preview", help="Render layout_preview.jpg from an image or video frame.")
    _add_source_args(p_pv)
    p_pv.add_argument("--out", type=str, default=str(DEFAULT_PREVIEW_PATH))

    p_ls = sub.add_parser("list", help="Print calibrated counts and IDs in bank.npz.")
    p_ls.add_argument("--bank", type=str, default=str(DEFAULT_BANK_PATH))

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = args.command or "calibrate"
    layout = DEFAULT_LAYOUT

    try:
        if cmd == "calibrate":
            video = Path(getattr(args, "video", str(DEFAULT_VIDEO_PATH)))
            raw_v2 = getattr(args, "video2", None)
            video2 = Path(raw_v2) if raw_v2 else None
            raw_v3 = getattr(args, "video3", None)
            video3 = Path(raw_v3) if raw_v3 else None
            raw_v4 = getattr(args, "video4", None)
            video4 = Path(raw_v4) if raw_v4 else None
            raw_v5 = getattr(args, "video5", None)
            video5 = Path(raw_v5) if raw_v5 else None
            raw_v6 = getattr(args, "video6", None)
            video6 = Path(raw_v6) if raw_v6 else None
            bank = Path(getattr(args, "bank", str(DEFAULT_BANK_PATH)))
            preview = Path(getattr(args, "preview", str(DEFAULT_PREVIEW_PATH)))
            calibrate_from_video(
                video_path=video,
                bank_path=bank,
                preview_path=preview,
                layout=layout,
                video2_path=video2,
                video3_path=video3,
                video4_path=video4,
                video5_path=video5,
                video6_path=video6,
            )
            state = _read_bank_dict(bank)
            print(
                f"Calibrated {bank} & {preview}: "
                f"troops={len(set(state['troop'][0]))} ({len(state['troop'][0])} vecs), "
                f"bench_troops={len(set(state['bench_troop'][0]))} ({len(state['bench_troop'][0])} vecs), "
                f"board_troops={len(set(state['board_troop'][0]))} ({len(state['board_troop'][0])} vecs), "
                f"popup_troops={len(set(state['popup_troop'][0]))} ({len(state['popup_troop'][0])} vecs), "
                f"traits={len(set(state['trait'][0]))} ({len(state['trait'][0])} vecs), "
                f"items={len(set(state['item'][0]))}, "
                f"quests={len(set(state['quest'][0]))}, "
                f"modifiers={len(set(state['modifier'][0]))}, "
                f"digits={len(set(state['digit'][0]))} ({len(state['digit'][0])} vecs), "
                f"quest_chars={len(set(state['quest_char'][0]))} ({len(state['quest_char'][0])} vecs)"
            )
            return 0

        if cmd == "list":
            bank = Path(args.bank)
            if not bank.is_file():
                print(f"Bank not found: {bank}", file=sys.stderr)
                return 1
            state = _read_bank_dict(bank)
            for key in ("troop", "bench_troop", "board_troop", "popup_troop", "trait", "item", "quest", "modifier", "digit", "quest_char"):
                counts = Counter(state[key][0])
                print(f"{key} ({len(counts)} unique, {len(state[key][0])} vecs): {dict(sorted(counts.items()))}")
            return 0

        if cmd == "preview":
            rgb = _resolve_rgb_frame(args)
            out = render_layout_preview(rgb, out_path=Path(args.out), layout=layout)
            print(f"Wrote layout preview: {out}")
            return 0

        bank = Path(args.bank)
        state = _read_bank_dict(bank)
        rgb = _resolve_rgb_frame(args)

        if cmd == "add-troop":
            tid = validate_canonical_id(args.id, "troop")
            vec = extract_patch_feature(_slice_rect(rgb, layout.shop_portrait_rects[args.slot], layout))
            _upsert_vector(
                state,
                "troop",
                tid,
                vec,
                overwrite=args.overwrite,
                append_variant=args.append_variant,
            )
            _save_bank_dict(bank, state)
            print(f"Saved troop {tid!r} into {bank}")
            return 0

        if cmd == "add-bench-troop":
            tid = validate_canonical_id(args.id, "troop")
            vec = extract_patch_feature(_slice_rect(rgb, layout.bench_sprite_rects[args.slot], layout))
            _upsert_vector(
                state,
                "bench_troop",
                tid,
                vec,
                overwrite=args.overwrite,
                append_variant=args.append_variant,
            )
            _save_bank_dict(bank, state)
            print(f"Saved bench_troop {tid!r} into {bank}")
            return 0

        if cmd == "add-item":
            iid = validate_canonical_id(args.id, "item")
            vec = extract_patch_feature(_slice_rect(rgb, layout.inventory_slot_rect, layout))
            _upsert_vector(
                state,
                "item",
                iid,
                vec,
                overwrite=args.overwrite,
                append_variant=args.append_variant,
            )
            _save_bank_dict(bank, state)
            print(f"Saved item {iid!r} into {bank}")
            return 0

        if cmd == "add-quest":
            qid = validate_canonical_id(args.id, "quest")
            vec = extract_patch_feature(_slice_rect(rgb, layout.quest_icon_rects[args.option], layout))
            _upsert_vector(
                state,
                "quest",
                qid,
                vec,
                overwrite=args.overwrite,
                append_variant=args.append_variant,
            )
            _save_bank_dict(bank, state)
            print(f"Saved quest {qid!r} into {bank}")
            return 0

        if cmd == "add-digit":
            if args.region == "elixir":
                roi = _slice_rect(rgb, layout.elixir_digit_rect, layout)
                boxes = _segment_glyph_boxes(roi, v_thresh=205, s_max=75, min_h=12, min_area=20)
            elif args.region == "time_left":
                roi = _slice_rect(rgb, layout.time_left_rect, layout)
                boxes = _segment_glyph_boxes(roi, v_thresh=195, s_max=80, min_h=8, min_area=12)
            elif args.region == "cost":
                roi = _slice_rect(rgb, layout.shop_cost_digit_rects[args.slot], layout)
                boxes = _segment_glyph_boxes(roi, v_thresh=195, s_max=80, min_h=8, min_area=10)
            else:
                roi = _slice_rect(rgb, layout.team_cap_text_rect, layout)
                boxes = _segment_glyph_boxes(
                    roi, v_thresh=115, s_max=150, local_contrast=True, min_h=9, min_area=14
                )
            if not (0 <= args.index < len(boxes)):
                raise ValueError(
                    f"Glyph index {args.index} out of range for region {args.region!r} (found {len(boxes)} glyphs)."
                )
            vec = extract_glyph_feature(boxes[args.index][4])
            _upsert_vector(
                state,
                "digit",
                args.char,
                vec,
                overwrite=args.overwrite,
                append_variant=args.append_variant,
            )
            _save_bank_dict(bank, state)
            print(f"Saved digit {args.char!r} into {bank}")
            return 0
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
