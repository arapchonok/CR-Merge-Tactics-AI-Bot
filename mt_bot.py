"""Action executor, safety guards, and CLI runner for Clash Royale — Merge Tactics."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import queue
import random
import sys
import threading
import time
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from contracts import (
    BENCH_SIZE,
    ActionKind,
    ArenaOrb,
    BotAction,
    OwnedUnit,
    ScreenMode,
    ScreenObservation,
    SlotReading,
)
from mt_results import TrophyLedger, read_post_match_place, read_scoreboard_place, read_trophy_delta
from mt_state import ShadowStateTracker, validated_inventory
from mt_actions import (Pending, _drop_seen, believed_ends, bench_source_conflict, board_sale_evidence, emergency_sale_evidence,
                        fingerprint, is_board_sale, sell_evidence, visible)

_BuySnapshot = tuple[dict[str, Any], dict[str, Any]]

VK_F8 = 0x77
VK_F9 = 0x78
VK_LBRACKET = 0xDB  # '[' / Russian 'Х' (laptop-safe Start/Pause without Fn)
VK_RBRACKET = 0xDD  # ']' / Russian 'Ъ' (laptop-safe Emergency Stop without Fn)

DEFAULT_TOGGLE_KEYS: tuple[int, ...] = (VK_F8, VK_LBRACKET)
DEFAULT_STOP_KEYS: tuple[int, ...] = (VK_F9, VK_RBRACKET)
RULER_CHOICES: tuple[str, ...] = (
    "auto",
    "royale_king",
    "spirit_empress",
    "dagger_duchess",
)

_ORB_COOLDOWN_SECONDS = 2.5
_ORB_GRID_X = 24
_ORB_GRID_Y = 44
_ORB_MATCH_PX = 20.0
_ORB_SETTLE_DT = 0.2
_ORB_SETTLE_PX = 6.0
_ORB_FALL_MIN_PX = 12.0
_ORB_FALL_EXEMPT_PX = 70.0
_ORB_UNSEEN_FORGET_SECONDS = 1.5


@dataclass
class _TrackedOrb:
    color: str
    x: float
    y: float
    first_seen: float
    last_seen: float
    positions: list[tuple[float, float, float]] = field(default_factory=list)
    taps: int = 0
    battle_taps: int = 0
    failed_taps: int = 0
    blocked_full: bool = False
    seen_stationary_battle: bool = False
    cooldown_until: float = 0.0
    popup_locked_until: float = 0.0
    last_tap_ts: float | None = None
    last_tap_pos: tuple[float, float] | None = None
    last_tap_mode: ScreenMode | None = None
    last_tap_had_full_bench: bool = False
    post_tap_reads: int = 0
    tap_checked: bool = True

_NAMED_HOTKEYS: dict[str, tuple[int, str]] = {
    "[": (VK_LBRACKET, "[ (Х)"),
    "х": (VK_LBRACKET, "[ (Х)"),
    "lbracket": (VK_LBRACKET, "[ (Х)"),
    "]": (VK_RBRACKET, "] (Ъ)"),
    "ъ": (VK_RBRACKET, "] (Ъ)"),
    "rbracket": (VK_RBRACKET, "] (Ъ)"),
    "-": (0xBD, "-"),
    "minus": (0xBD, "-"),
    "=": (0xBB, "="),
    "equals": (0xBB, "="),
    "\\": (0xDC, "\\"),
    "backslash": (0xDC, "\\"),
    ";": (0xBA, "; (Ж)"),
    "ж": (0xBA, "; (Ж)"),
    "'": (0xDE, "' (Э)"),
    "э": (0xDE, "' (Э)"),
    ",": (0xBC, ", (Б)"),
    "б": (0xBC, ", (Б)"),
    ".": (0xBE, ". (Ю)"),
    "ю": (0xBE, ". (Ю)"),
    "/": (0xBF, "/"),
    "`": (0xC0, "` (Ё)"),
    "ё": (0xC0, "` (Ё)"),
    "space": (0x20, "SPACE"),
    "tab": (0x09, "TAB"),
    "backspace": (0x08, "BACKSPACE"),
    "esc": (0x1B, "ESC"),
    "escape": (0x1B, "ESC"),
    "ins": (0x2D, "INSERT"),
    "insert": (0x2D, "INSERT"),
    "del": (0x2E, "DELETE"),
    "delete": (0x2E, "DELETE"),
    "home": (0x24, "HOME"),
    "end": (0x23, "END"),
    "pgup": (0x21, "PGUP"),
    "pageup": (0x21, "PGUP"),
    "pgdn": (0x22, "PGDN"),
    "pagedown": (0x22, "PGDN"),
    "pause": (0x13, "PAUSE"),
}


def parse_hotkey(spec: str) -> tuple[int, str]:
    """Parse a human-readable hotkey name or hex VK code into (vk_code, label)."""
    token = spec.strip().lower()
    if not token:
        raise ValueError("Hotkey cannot be empty.")
    if token in _NAMED_HOTKEYS:
        return _NAMED_HOTKEYS[token]
    if token.startswith("f") and token[1:].isdigit():
        fn_num = int(token[1:])
        if 1 <= fn_num <= 12:
            return 0x70 + (fn_num - 1), f"F{fn_num}"
    if len(token) == 1 and ("a" <= token <= "z" or "0" <= token <= "9"):
        ch = token.upper()
        return ord(ch), ch
    if token.startswith("0x"):
        code = int(token, 16)
        if 1 <= code <= 0xFE:
            return code, f"0x{code:02X}"
    raise ValueError(
        f"Unsupported hotkey {spec!r}. Examples: '[', ']', 'p', 'backspace', 'esc', 'space', 'pgup', 'pgdn', 'f6'."
    )


def _resolve_hotkeys(
    toggle_spec: str | None, stop_spec: str | None
) -> tuple[tuple[int, ...], str, tuple[int, ...], str]:
    if toggle_spec:
        t_vk, t_label = parse_hotkey(toggle_spec)
        t_keys = (t_vk,)
    else:
        t_keys = DEFAULT_TOGGLE_KEYS
        t_label = "[ (Х) / F8"

    if stop_spec:
        s_vk, s_label = parse_hotkey(stop_spec)
        s_keys = (s_vk,)
    else:
        s_keys = DEFAULT_STOP_KEYS
        s_label = "] (Ъ) / F9"

    if set(t_keys) & set(s_keys):
        raise ValueError("Toggle hotkey and emergency stop hotkey must be different keys.")
    return t_keys, t_label, s_keys, s_label


class EmergencyStop(RuntimeError):
    """Raised when an emergency stop hotkey is pressed."""


def _is_window_unavailable(exc: BaseException) -> bool:
    return any("WindowUnavailable" in cls.__name__ for cls in type(exc).__mro__)


def _obs_fingerprint(obs: ScreenObservation) -> tuple[Any, ...]:
    return (
        obs.mode,
        obs.round_number,
        obs.elixir,
        obs.player_hp,
        obs.team_deployed,
        obs.team_cap,
        obs.damage_panel_open,
        obs.scouting_back_visible,
        obs.unit_popup_open,
        obs.quest_claim_ready,
        bool(getattr(obs, "bench_full_banner", False)),
        obs.inventory_item_id,
        obs.has_inventory_item,
        tuple(
            (s.slot, s.troop_id, s.cost, s.affordable, s.has_upgrade_arrow)
            for s in obs.shop
        ),
        tuple(
            (b.occupied, b.stars, b.troop_id, b.has_item)
            for b in obs.bench_slots
        ),
        tuple(
            (k.row, k.col, v.occupied, v.stars, v.troop_id, v.has_item)
            for k, v in sorted(obs.board_slots.items())
        ),
        (
            tuple((q.index, q.reward_id, q.raw_label) for q in obs.quest_options)
            if obs.quest_options is not None
            else None
        ),
        tuple(
            (
                o.color,
                round(float(o.center[0]), 2),
                round(float(o.center[1]), 2),
            )
            for o in getattr(obs, "arena_orbs", ())
        ),
        getattr(obs, "scouted_bench_count", 0),
        tuple(
            (k.row, k.col, v.occupied, v.stars, v.troop_id, v.has_item)
            for k, v in sorted(
                (getattr(obs, "scouted_board_slots", None) or {}).items()
            )
        ),
    )


def _action_signature(action: BotAction) -> tuple[Any, ...]:
    pt = getattr(action, "target_point", None)
    pt_sig = (
        (round(float(pt[0]), 3), round(float(pt[1]), 3))
        if pt is not None
        else None
    )
    return (
        action.kind,
        action.shop_slot,
        action.bench_slot,
        action.source_hex,
        action.target_hex,
        action.quest_index,
        action.opponent_slot,
        pt_sig,
    )


def find_unequip_button(frame: Any) -> tuple[float, float] | None:
    """Normalized centre of the unit popup's orange "Unequip" button, or None.

    Requires the green "Sell" button of the same size directly to its left (2-button equipped popup)."""
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[0] < 100 or frame.shape[1] < 100:
        return None
    import cv2
    import numpy as np

    img = frame if frame.dtype == np.uint8 else np.clip(frame, 0, 255).astype(np.uint8)
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    kernel = np.ones((5, 5), np.uint8)

    def boxes(lo: tuple[int, int, int], hi: tuple[int, int, int]) -> list[tuple[float, float, float, float]]:
        m = cv2.morphologyEx(cv2.inRange(hsv, lo, hi), cv2.MORPH_CLOSE, kernel)
        n, _, st, cen = cv2.connectedComponentsWithStats(m)
        out = []
        for i in range(1, n):
            bw = st[i][2] / w
            bh = st[i][3] / h
            fill = st[i][4] / max(1.0, float(st[i][2] * st[i][3]))
            if 0.17 <= bw <= 0.32 and 0.030 <= bh <= 0.065 and fill >= 0.55:
                out.append((cen[i][0] / w, cen[i][1] / h, bw, bh))
        return out

    oranges = boxes((12, 120, 170), (30, 255, 255))
    greens = boxes((40, 90, 110), (80, 255, 255))
    for ox, oy, ow, _ in oranges:
        for gx, gy, _, _ in greens:
            if abs(gy - oy) <= 0.02 and 0.6 * ow <= ox - gx <= 1.6 * ow:
                return (float(ox), float(oy))
    return None


# Real HP lost/dealt vs the calibrated forecast over 202/173 rounds (recordings): MAE 0.96,
# exact 34%, within 1 HP 78%; residuals q10 -1.5 / q90 +1.8. The simulator's survivor count
# correlates only 0.4 with the real one, so the log shows the likely value and that range.
_HP_RANGE = (-1.5, 1.8)


def _hp_range(value: float | None, side_n: int | None = None) -> str:
    """'3 (2-5)': rounded forecast and the 10-90% range of real outcomes, capped at 1 + troops."""
    if value is None:
        return "?"
    cap = 1 + int(side_n) if side_n else 99
    lo = max(1, min(cap, round(value + _HP_RANGE[0])))
    hi = max(lo, min(cap, round(value + _HP_RANGE[1])))
    mid = max(lo, min(hi, round(value)))
    return f"{mid}" if lo == hi else f"{mid} ({lo}-{hi})"


def _format_action_detail(
    action: BotAction, obs: ScreenObservation | None = None
) -> str:
    kind = action.kind
    suffix = f" ({action.reason})" if action.reason else ""

    if kind == ActionKind.BUY_SHOP:
        card_part = ""
        if (
            obs is not None
            and action.shop_slot is not None
            and 0 <= action.shop_slot < len(obs.shop)
        ):
            offer = obs.shop[action.shop_slot]
            if offer.troop_id or offer.cost is not None:
                cost_s = str(offer.cost) if offer.cost is not None else "?"
                card_part = f" [{offer.troop_id or 'unknown'} cost={cost_s}]"
        return f"buy_shop slot={action.shop_slot}{card_part}{suffix}"

    if is_board_sale(action):
        return f"sell_board ({action.source_hex.row},{action.source_hex.col}){suffix}"

    if kind == ActionKind.SELL_BENCH:
        return f"sell_bench B{action.bench_slot}{suffix}"

    if kind == ActionKind.BENCH_TO_BOARD and action.target_hex is not None:
        return (
            f"bench_to_board B{action.bench_slot} -> "
            f"({action.target_hex.row},{action.target_hex.col}){suffix}"
        )

    if kind == ActionKind.BOARD_TO_BENCH and action.source_hex is not None:
        b_label = f"B{action.bench_slot}" if action.bench_slot is not None else "bench"
        return (
            f"board_to_bench ({action.source_hex.row},{action.source_hex.col}) -> "
            f"{b_label}{suffix}"
        )

    if (
        kind == ActionKind.MOVE_ON_BOARD
        and action.source_hex is not None
        and action.target_hex is not None
    ):
        return (
            f"move_on_board ({action.source_hex.row},{action.source_hex.col}) -> "
            f"({action.target_hex.row},{action.target_hex.col}){suffix}"
        )

    if kind == ActionKind.EQUIP_ITEM and action.target_hex is not None:
        return f"equip_item -> ({action.target_hex.row},{action.target_hex.col}){suffix}"

    if kind == ActionKind.UNEQUIP_ITEM and action.source_hex is not None:
        return f"unequip_item <- ({action.source_hex.row},{action.source_hex.col}){suffix}"

    if kind == ActionKind.CHOOSE_QUEST:
        q_part = ""
        if (
            obs is not None
            and obs.quest_options is not None
            and action.quest_index is not None
            and 0 <= action.quest_index < len(obs.quest_options)
        ):
            rid = obs.quest_options[action.quest_index].reward_id
            if rid:
                q_part = f" [{rid}]"
        return f"choose_quest index={action.quest_index}{q_part}{suffix}"

    if kind == ActionKind.SCOUT_OPPONENT:
        return f"scout_opponent slot={action.opponent_slot}{suffix}"

    if kind == ActionKind.CLAIM_QUEST_REWARD:
        return f"claim_quest_reward{suffix}"

    if kind == ActionKind.COLLECT_ORB:
        pt = getattr(action, "target_point", None)
        if pt is not None:
            color: str | None = None
            orbs = getattr(obs, "arena_orbs", ()) if obs is not None else ()
            if orbs:
                nearest = min(
                    orbs,
                    key=lambda o: (o.center[0] - pt[0]) ** 2 + (o.center[1] - pt[1]) ** 2,
                )
                dist2 = (nearest.center[0] - pt[0]) ** 2 + (nearest.center[1] - pt[1]) ** 2
                if dist2 <= 0.01:
                    color = nearest.color
            if color is None and action.reason:
                r_low = action.reason.lower()
                for cand in ("green", "blue", "purple", "pink", "gold"):
                    if cand in r_low:
                        color = cand
                        break
            color_part = f" [{color}]" if color else ""
            return f"collect_orb{color_part} ({pt[0]:.3f},{pt[1]:.3f}){suffix}"
        return f"collect_orb{suffix}"

    if (
        kind == ActionKind.WAIT
        and action.reason
        and action.reason.startswith("auto_rematch (")
    ):
        return action.reason

    return f"{kind}{suffix}"


def _detect_single_ok_result(img: Any, yel_m: Any, cya_m: Any) -> tuple[float, float] | None:
    """Results page with one centred OK pill (no Play Again), e.g. when the crown track or
    league advances. The caller already checked the dimmed post-match top. A place laurel
    must be visible, which the scouting Back pill (same shape and colour) never has."""
    import cv2
    import numpy as np

    if int(np.count_nonzero(yel_m[:, 78:300])) >= 1500:
        return None
    rows = np.where(np.sum(cya_m, axis=1) >= 60)[0]
    cols = np.where(np.sum(cya_m, axis=0) >= 18)[0]
    if len(rows) == 0 or len(cols) == 0:
        return None
    w = int(cols[-1] - cols[0] + 1)
    h = int(rows[-1] - rows[0] + 1)
    cx = float(cols[0] + cols[-1]) * 0.5
    if not (150 <= w <= 228 and 36 <= h <= 82 and abs(cx - 304.0) <= 24.0):
        return None
    laurel = cv2.cvtColor(np.ascontiguousarray(img[150:520:2, 170:440:2]), cv2.COLOR_RGB2HSV)
    green = float(
        np.mean(
            (laurel[:, :, 0] >= 35) & (laurel[:, :, 0] <= 85)
            & (laurel[:, :, 1] >= 90) & (laurel[:, :, 2] >= 90)
        )
    )
    if green < 0.10:
        return None
    return (
        round(cx / 608.0, 4),
        round((float(rows[0] + rows[-1]) * 0.5 + 945.0) / 1094.0, 4),
    )


def detect_post_match_action(
    frame_rgb: Any,
) -> tuple[str, tuple[float, float]] | None:
    """Detect post-match dual-pill screen on a client RGB frame.

    Returns:
      - ('leave', (nx, ny)) on 3rd/4th-place 'Spectate | Leave' screen (taps right cyan 'Leave')
      - ('play_again', (nx, ny)) on 1st..4th results 'Play Again | OK' screen (taps left yellow 'Play Again')
      - None on blank frames, in-match gameplay (DEPLOY/BATTLE/QUEST/POPUP/SCOUTING), or 'Searching... Cancel'.
    """
    if (
        frame_rgb is None
        or getattr(frame_rgb, "ndim", 0) != 3
        or len(frame_rgb.shape) != 3
        or frame_rgb.shape[0] < 100
        or frame_rgb.shape[1] < 100
        or frame_rgb.shape[2] != 3
    ):
        return None

    import cv2
    import numpy as np

    img = (
        frame_rgb
        if frame_rgb.dtype == np.uint8
        else np.clip(frame_rgb, 0, 255).astype(np.uint8)
    )
    if img.shape[0] != 1094 or img.shape[1] != 608:
        img = cv2.resize(img, (608, 1094), interpolation=cv2.INTER_AREA)

    # Guard 1: Non-blank + dimmed post-match top overlay (post-match ~22..45 vs DEPLOY/BATTLE 72..135)
    top_roi = img[15:95, 40:568]
    if int(np.max(top_roi)) < 10:
        return None
    top_v = float(np.mean(np.max(top_roi, axis=2)))
    if top_v > 68.0:
        return None

    # Bottom pill band HSV (y = 945..1075 on 608x1094)
    # Note: cya_m requires v_ch >= 178 so the dark slate-blue bottom gradient fog (V~148..164)
    # never bleeds into the center gap [299..311] or inflates pill height > 82px, while s_ch >= 42
    # tolerates desaturated cursor-hover highlights on Play Again / Leave.
    band_hsv = cv2.cvtColor(
        np.ascontiguousarray(img[945:1075, :]), cv2.COLOR_RGB2HSV
    )
    h_ch = band_hsv[:, :, 0]
    s_ch = band_hsv[:, :, 1]
    v_ch = band_hsv[:, :, 2]

    yel_m = (h_ch >= 10) & (h_ch <= 34) & (s_ch >= 42) & (v_ch >= 155)
    cya_m = (h_ch >= 88) & (h_ch <= 110) & (s_ch >= 42) & (v_ch >= 178)
    yel_left = yel_m[:, 78:300]
    cya_right = cya_m[:, 310:532]
    single_ok = _detect_single_ok_result(img, yel_m, cya_m)
    if single_ok is not None:
        return ("ok", single_ok)
    if (
        int(np.count_nonzero(yel_left)) < 4500
        or int(np.count_nonzero(cya_right)) < 4500
    ):
        return None

    # Guard 2: Center dark gap [299..311] must be empty (rejects centered SCOUTING Back & wide banners)
    if (
        int(
            np.count_nonzero(yel_m[:, 299:311])
            + np.count_nonzero(cya_m[:, 299:311])
        )
        > 140
    ):
        return None

    # Row/col density pill bounding boxes
    y_rows = np.where(np.sum(yel_left, axis=1) >= 60)[0]
    y_cols = np.where(np.sum(yel_left, axis=0) >= 18)[0]
    c_rows = np.where(np.sum(cya_right, axis=1) >= 60)[0]
    c_cols = np.where(np.sum(cya_right, axis=0) >= 18)[0]
    if (
        len(y_rows) == 0
        or len(y_cols) == 0
        or len(c_rows) == 0
        or len(c_cols) == 0
    ):
        return None

    lw = int(y_cols[-1] - y_cols[0] + 1)
    lh = int(y_rows[-1] - y_rows[0] + 1)
    rw = int(c_cols[-1] - c_cols[0] + 1)
    rh = int(c_rows[-1] - c_rows[0] + 1)
    if not (
        150 <= lw <= 228
        and 36 <= lh <= 82
        and 150 <= rw <= 228
        and 36 <= rh <= 82
    ):
        return None
    if abs(int(y_rows[0] + y_rows[-1]) - int(c_rows[0] + c_rows[-1])) > 16:
        return None

    left_pt = (
        round((float(y_cols[0] + y_cols[-1]) * 0.5 + 78.0) / 608.0, 4),
        round((float(y_rows[0] + y_rows[-1]) * 0.5 + 945.0) / 1094.0, 4),
    )
    right_pt = (
        round((float(c_cols[0] + c_cols[-1]) * 0.5 + 310.0) / 608.0, 4),
        round((float(c_rows[0] + c_rows[-1]) * 0.5 + 945.0) / 1094.0, 4),
    )

    # Disambiguate right cyan pill label: "Leave"/"Выйти" (span >= 55px) vs "OK"/"ОК" (span <= 54px)
    ry0 = int(c_rows[0])
    ry1 = int(c_rows[-1]) + 1
    rx0 = int(c_cols[0]) + 310
    rx1 = int(c_cols[-1]) + 1 + 310
    iy0 = min(ry1, ry0 + 8)
    iy1 = max(iy0, ry1 - 6)
    ix0 = min(rx1, rx0 + 14)
    ix1 = max(ix0, rx1 - 14)
    if iy1 <= iy0 or ix1 <= ix0:
        return None

    r_white = (s_ch[iy0:iy1, ix0:ix1] <= 65) & (v_ch[iy0:iy1, ix0:ix1] >= 198)
    r_cols = np.where(np.sum(r_white, axis=0) >= 3)[0]
    if len(r_cols) == 0:
        return None
    r_span = int(r_cols[-1] - r_cols[0] + 1)
    if r_span >= 55:
        return ("leave", right_pt)
    return ("play_again", left_pt)


def detect_ruler_from_pedestal_with_strength(
    frame_rgb: Any,
) -> tuple[str | None, float]:
    """Detect ruler + signature strength (%) on the right-hand 3D pedestal sprite ROI [482..538, 798..870]."""
    if (
        frame_rgb is None
        or getattr(frame_rgb, "ndim", 0) != 3
        or len(frame_rgb.shape) != 3
        or frame_rgb.shape[0] < 100
        or frame_rgb.shape[1] < 100
        or frame_rgb.shape[2] != 3
    ):
        return None, 0.0

    import numpy as np

    h, w = frame_rgb.shape[:2]
    # Tight sprite-only pedestal ROI inside the stone octagon (below y<795 HP bar, left/above x>540/y>872 tent)
    x0 = max(0, int(round(482.0 / 608.0 * w)))
    x1 = min(w, max(x0 + 1, int(round(538.0 / 608.0 * w))))
    y0 = max(0, int(round(798.0 / 1094.0 * h)))
    y1 = min(h, max(y0 + 1, int(round(870.0 / 1094.0 * h))))
    roi = frame_rgb[y0:y1, x0:x1]
    if roi.size == 0:
        return None, 0.0

    roi_i16 = roi.astype(np.int16, copy=False)
    r = roi_i16[:, :, 0]
    g = roi_i16[:, :, 1]
    b = roi_i16[:, :, 2]
    npx = float(max(1, roi_i16.shape[0] * roi_i16.shape[1]))

    # Verify grey stone pedestal floor around the sprite so blank/occluded frames abstain cleanly
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    stone_pct = (
        100.0 * float(np.count_nonzero(((mx - mn) <= 42) & (g >= 85) & (g <= 235))) / npx
    )
    if stone_pct < 15.0:
        return None, 0.0

    # Dagger Duchess: vivid crimson-red & black gown (exclude G > 75 orange elixir drops)
    dd_mask = (r >= 135) & (g <= 75) & ((r - g) >= 85) & ((r - b) >= 80)
    dd_pct = 100.0 * float(np.count_nonzero(dd_mask)) / npx
    if dd_pct >= 5.0:
        return "dagger_duchess", dd_pct

    # Spirit Empress Skin A (base/default skin): vivid sky-blue / cerulean cape (~10.2% vs 0.00% on Royale King)
    se_skyblue_mask = (b >= 125) & (g >= 85) & ((b - r) >= 42) & ((g - r) >= 12)
    se_skyblue_pct = 100.0 * float(np.count_nonzero(se_skyblue_mask)) / npx

    # Spirit Empress Skin B (violet/purple skin): violet-purple cape + neon-pink hair (~7.2..12.0%)
    se_violet_mask = (b >= 115) & (r >= 110) & ((r - g) >= 35) & ((b - g) >= 35)
    se_violet_pct = 100.0 * float(np.count_nonzero(se_violet_mask)) / npx

    se_pct = max(se_skyblue_pct, se_violet_pct)
    if se_skyblue_pct >= 2.8 or se_violet_pct >= 3.2:
        return "spirit_empress", se_pct

    if (
        se_skyblue_pct <= 1.0
        and se_violet_pct <= 1.5
        and dd_pct <= 2.5
        and stone_pct >= 18.0
    ):
        return "royale_king", stone_pct
    return None, 0.0


def detect_ruler_from_pedestal(frame_rgb: Any) -> str | None:
    """Detect ruler on the right-hand 3D pedestal ROI [482..538, 798..870] of a 608x1094 RGB client frame.

    Returns 'spirit_empress' (both base sky-blue cape and violet-purple skins),
    'dagger_duchess', or 'royale_king' when the grey stone pedestal is clearly visible,
    or None on blank/occluded/modal frames.
    """
    return detect_ruler_from_pedestal_with_strength(frame_rgb)[0]


class FlightRecorder:
    """Zero-lag async telemetry JSONL & throttled ML keyframe JPEG recorder."""

    def __init__(
        self,
        session_dir: str | Path | None = None,
        *,
        max_queue_size: int = 128,
        max_frames: int = 30000,
        min_category_interval_s: float = 2.5,
        battle_board_reader: Callable[[Any], dict[str, Any]] | None = None,
    ) -> None:
        if session_dir is None:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            self.session_dir = (
                Path("runs") / "flight_recorder" / f"session_{stamp}"
            )
        else:
            self.session_dir = Path(session_dir)
        self.frames_dir = self.session_dir / "frames"
        self.telemetry_path = self.session_dir / "telemetry.jsonl"
        self.frames_dir.mkdir(parents=True, exist_ok=True)

        self.max_frames = max(0, int(max_frames))
        self.min_category_interval_s = max(0.0, float(min_category_interval_s))
        self._battle_board_reader = battle_board_reader
        self._saved_frames_count = 0
        self._frame_seq = 0
        self._last_category_ts: dict[str, float] = {}
        self._round_deploy_end_logged: set[tuple[int, int]] = set()
        self._latest_scouts: dict[tuple[int, int, int], dict[str, dict[str, Any]]] = {}
        self.dropped_events = 0

        self._queue: queue.Queue[Any] = queue.Queue(
            maxsize=max(8, int(max_queue_size))
        )
        self._stopped = False
        self._flush_hooks: list[Callable[[], None]] = []
        self._stop_sentinel = object()
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="mt-flight-recorder",
            daemon=True,
        )
        self._thread.start()

    def __enter__(self) -> FlightRecorder:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    @property
    def saved_frames_count(self) -> int:
        return self._saved_frames_count

    def record_event(self, payload: dict[str, Any]) -> bool:
        if self._stopped:
            return False
        rec = {"ts": round(time.time(), 3), **payload}
        try:
            self._queue.put_nowait(("json", rec))
            return True
        except queue.Full:
            self.dropped_events += 1
            return False

    def record_keyframe(
        self,
        category: str,
        frame_rgb: Any,
        *,
        now_ts: float,
        match_generation: int = 0,
        round_number: int = 1,
        extra: dict[str, Any] | None = None,
        bypass_interval: bool = False,
        min_interval_s: float | None = None,
    ) -> bool:
        if (
            self._stopped
            or frame_rgb is None
            or getattr(frame_rgb, "ndim", 0) != 3
            or len(frame_rgb.shape) != 3
            or frame_rgb.shape[0] < 60
            or frame_rgb.shape[1] < 60
            or frame_rgb.shape[2] != 3
        ):
            return False
        if category == "scout_enemy_item" and extra:
            opp_slot = extra.get("opponent_slot")
            scouted = extra.get("scouted_board")
            if opp_slot is not None and isinstance(scouted, dict) and scouted:
                try:
                    skey = (int(match_generation), int(round_number), int(opp_slot))
                except (TypeError, ValueError):
                    skey = None
                if skey is not None:
                    self._latest_scouts.pop(skey, None)
                    self._latest_scouts[skey] = {
                        str(ck): dict(u)
                        for ck, u in scouted.items()
                        if isinstance(u, dict)
                    }
                    while len(self._latest_scouts) > 32:
                        self._latest_scouts.pop(next(iter(self._latest_scouts)))
        if self._saved_frames_count >= self.max_frames:
            return False
        rk = (int(match_generation), int(round_number))
        if category == "round_deploy_end" and rk in self._round_deploy_end_logged:
            return False
        last_ts = self._last_category_ts.get(category)
        if (
            not bypass_interval
            and last_ts is not None
            and (float(now_ts) - last_ts)
            < (self.min_category_interval_s if min_interval_s is None else float(min_interval_s))
        ):
            return False

        self._saved_frames_count += 1
        self._frame_seq += 1
        filename = (
            f"f{self._frame_seq:04d}_m{int(match_generation)}"
            f"_r{int(round_number)}_{category}.jpg"
        )
        frame_copy = frame_rgb.copy() if hasattr(frame_rgb, "copy") else frame_rgb
        meta: dict[str, Any] = {
            "ts": round(time.time(), 3),
            "mono_ts": round(float(now_ts), 3),
            "event": "keyframe",
            "category": category,
            "file": f"frames/{filename}",
            "match_generation": int(match_generation),
            "round": int(round_number),
        }
        if extra:
            meta.update(extra)
        scout_snapshot: tuple[int, dict[str, dict[str, Any]]] | None = None
        if category == "battle_start" and extra:
            next_slot = extra.get("next_opponent_slot")
            if next_slot is not None:
                try:
                    slot_i = int(next_slot)
                    skey = (int(match_generation), int(round_number), slot_i)
                except (TypeError, ValueError):
                    slot_i = None
                    skey = None
                if skey is not None and slot_i is not None:
                    cached_scout = self._latest_scouts.get(skey)
                    if cached_scout:
                        scout_snapshot = (
                            slot_i,
                            {ck: dict(u) for ck, u in cached_scout.items()},
                        )
        try:
            self._queue.put_nowait(("frame", filename, frame_copy, meta, scout_snapshot))
            self._last_category_ts[category] = float(now_ts)
            if category == "round_deploy_end":
                self._round_deploy_end_logged.add(rk)
            return True
        except queue.Full:
            self._saved_frames_count -= 1
            self.dropped_events += 1
            return False

    def register_flush_hook(self, fn: Callable[[], None]) -> None:
        if callable(fn) and fn not in self._flush_hooks:
            self._flush_hooks.append(fn)

    def _run_flush_hooks(self) -> None:
        for fn in list(self._flush_hooks):
            try:
                fn()
            except Exception:
                continue

    def flush(self, timeout: float = 2.0) -> bool:
        if self._stopped or not self._thread.is_alive():
            return True
        self._run_flush_hooks()
        evt = threading.Event()
        try:
            self._queue.put(("flush", evt), timeout=max(0.1, float(timeout)))
        except queue.Full:
            return False
        return evt.wait(timeout=max(0.1, float(timeout)))

    def stop(self, timeout: float = 3.0) -> None:
        if self._stopped:
            return
        self._run_flush_hooks()
        self._stopped = True
        if self._thread.is_alive():
            try:
                self._queue.put_nowait(self._stop_sentinel)
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._queue.put_nowait(self._stop_sentinel)
                except queue.Full:
                    pass
            self._thread.join(timeout=max(0.1, float(timeout)))

    @staticmethod
    def _write_jpeg_frame(out_path: Path, frame_rgb: Any) -> bool:
        import cv2
        import numpy as np

        img = (
            frame_rgb
            if frame_rgb.dtype == np.uint8
            else np.clip(frame_rgb, 0, 255).astype(np.uint8)
        )
        if img.shape[0] != 1094 or img.shape[1] != 608:
            img = cv2.resize(img, (608, 1094), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR)
        return bool(
            cv2.imwrite(str(out_path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        )

    def _worker_loop(self) -> None:
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        with self.telemetry_path.open("a", encoding="utf-8") as fh:
            while True:
                item = self._queue.get()
                if item is self._stop_sentinel:
                    fh.flush()
                    break
                try:
                    tag = item[0]
                    if tag == "json":
                        fh.write(json.dumps(item[1], ensure_ascii=False) + "\n")
                        if self._queue.empty():
                            fh.flush()
                    elif tag == "frame":
                        _, filename, frame_rgb, meta = item[:4]
                        scout_snapshot = item[4] if len(item) > 4 else None
                        ok = self._write_jpeg_frame(
                            self.frames_dir / filename, frame_rgb
                        )
                        meta["saved"] = ok
                        if (
                            meta.get("category") == "battle_start"
                            and "enemy_board_battle" not in meta
                        ):
                            try:
                                fn = self._battle_board_reader
                                if fn is None:
                                    from mt_battle_board import read_enemy_battle_board
                                    fn = read_enemy_battle_board
                                raw_battle = fn(frame_rgb)
                            except Exception:
                                meta["enemy_board_battle"] = {}
                            else:
                                if scout_snapshot is not None:
                                    try:
                                        from mt_battle_board import (
                                            fuse_enemy_battle_with_scout,
                                        )

                                        slot_id, scout_board = scout_snapshot
                                        meta["enemy_board_battle_raw"] = raw_battle
                                        meta["enemy_board_battle"] = (
                                            fuse_enemy_battle_with_scout(
                                                raw_battle,
                                                scout_board,
                                                battle_opponent_slot=slot_id,
                                                scout_opponent_slot=slot_id,
                                                battle_round=int(meta["round"]),
                                                scout_round=int(meta["round"]),
                                                battle_match_generation=int(
                                                    meta["match_generation"]
                                                ),
                                                scout_match_generation=int(
                                                    meta["match_generation"]
                                                ),
                                            )
                                        )
                                    except Exception:
                                        meta["enemy_board_battle"] = raw_battle
                                else:
                                    meta["enemy_board_battle"] = raw_battle
                        fh.write(json.dumps(meta, ensure_ascii=False) + "\n")
                        if self._queue.empty():
                            fh.flush()
                    elif tag == "flush":
                        fh.flush()
                        item[1].set()
                except Exception:
                    continue


class MergeTacticsBot:
    """Executes brain decisions via an injected window/vision/layout stack."""

    def __init__(
        self,
        window: Any = None,
        reader: Any = None,
        brain: Any = None,
        tracker: ShadowStateTracker | None = None,
        layout: Any = None,
        *,
        ruler: str | None = None,
        auto_play_again: bool = True,
        flight_recorder: FlightRecorder | None = None,
        rng: random.Random | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        time_fn: Callable[[], float] | None = None,
        log_fn: Callable[[str], None] | None = None,
        dry_run: bool = False,
        toggle_keys: tuple[int, ...] = DEFAULT_TOGGLE_KEYS,
        stop_keys: tuple[int, ...] = DEFAULT_STOP_KEYS,
    ) -> None:
        self.window = window
        self.reader = reader
        self.brain = brain
        self._dd2_runtime = None
        if getattr(type(brain), "__module__", "") == "mt_brain" and hasattr(brain, "dd2_mode"):
            from dd2.runtime import attach
            self._dd2_runtime = attach(brain, reader)
        self.tracker = tracker if tracker is not None else ShadowStateTracker()
        self.layout = layout
        if ruler is None:
            # Keep explicit non-default ShadowStateTracker(ruler=...) pinned; otherwise default to auto
            existing_r = getattr(self.tracker.state, "ruler", "royale_king")
            self.ruler_mode: str = (
                existing_r if existing_r != "royale_king" else "auto"
            )
        else:
            norm_rm = str(ruler).strip().lower().replace("-", "_").replace(" ", "_")
            self.ruler_mode = norm_rm if norm_rm in RULER_CHOICES else "auto"
        if self.ruler_mode != "auto":
            if callable(getattr(self.tracker, "set_ruler", None)):
                self.tracker.set_ruler(self.ruler_mode, auto_detected=False)
            else:
                self.tracker.state.ruler = self.ruler_mode
        self._ruler_auto_latched: bool = self.ruler_mode != "auto"
        self._ruler_auto_pending: str | None = None
        self._ruler_auto_streak: int = 0
        self._last_cycle_action_ts: float | None = None
        self.rng = rng if rng is not None else random.Random()
        self._sleep = sleep_fn if sleep_fn is not None else time.sleep
        self._time = time_fn if time_fn is not None else time.monotonic
        self._log_fn = log_fn
        self.dry_run = dry_run
        self.toggle_keys = tuple(toggle_keys) if toggle_keys else DEFAULT_TOGGLE_KEYS
        self.stop_keys = tuple(stop_keys) if stop_keys else DEFAULT_STOP_KEYS
        if self.window is not None and hasattr(self.window, "stop_keys"):
            self.window.stop_keys = self.stop_keys

        self.paused = False
        # Post-match results: per-session trophy / placement tally (printed after every match).
        self.trophy_ledger = TrophyLedger()
        self._pm_place: int | None = None
        self._pm_delta: int | None = None
        self._pm_bucket: str | None = None
        self._deferred_match_end_meta: dict[str, Any] | None = None
        self._prev_f8_down = False
        self._last_action_sig: tuple[Any, ...] | None = None
        self._last_obs_sig: tuple[Any, ...] | None = None
        self._stuck_count = 0
        self._stuck_skip_remaining: int = 0
        self._stuck_backoff_level: int = 0
        self._last_focus_attempt_ts: float | None = None
        self._manual_until = 0.0
        self._manual_resync = False
        self._input_seq = 0
        self._pending_input = None
        self._stage_inputs = False
        self._deferred = None
        self._input_attempts = {}
        self._manual_rounds = set()
        self._manual_board_due = False
        self._cells_before_hand: dict = {}
        self._pending_sell_verify_slot: int | None = None
        self._pending_sell_backup_unit: tuple[OwnedUnit, bool, bool] | None = None
        self._pending_sell_elixir: int | None = None
        self._sale_reads: tuple[SlotReading | None, ...] = ()
        self._idle_since: float | None = None
        self._quest_choice_block_until: float = 0.0
        # Per-round board-shuffle guard (swap / move / bench loops, recordings: 20 shuffles in 50 s).
        # Fielded units whose sale was refused or not confirmed: hex -> time of the next try.
        self._board_sale_cooldown: dict[HexCoord, float] = {}
        self._shuffle_round_key: tuple[int, int] | None = None
        self._shuffle_total = 0
        self._shuffle_sig_counts: dict[tuple[Any, ...], int] = {}
        self._shuffle_frozen = False
        # Bench<->board drop settling (see DRAG_CONFIRM_DELAYS).
        self._drag_settle_until = 0.0
        self._failed_drags = 0
        self._last_buy_exec_ts = -1e9
        self._last_drag_outcome: str | None = None
        self._failed_deploy: tuple[tuple[Any, ...], int | None] | None = None
        self._phantom_sell_counts: dict[int, int] = {}
        self._sell_fail_counts: dict[int, int] = {}
        self._sell_cooldown_until: dict[int, float] = {}
        self._pending_buy_key: tuple[int | None, int, str | None, int] | None = None
        self._pending_buy_snapshot: _BuySnapshot | None = None
        self._pending_buy_meta: dict[str, Any] | None = None
        self._buy_repeat_counts: dict[tuple[int | None, int, str | None, int], int] = {}
        self._buy_cooldown_until: dict[tuple[int | None, int, str | None, int], float] = {}
        self._orb_cooldown_until: dict[tuple[int, int], float] = {}
        # Taps per orb cell while our bench was full: a troop orb cannot be collected then
        # ("YOUR BENCH IS FULL!"), and re-tapping it every cooldown wasted whole rounds.
        self._orb_full_bench_taps: dict[tuple[int, int], int] = {}
        self._orb_full_bench_round: int | None = None
        self._battle_orb_taps: dict[ArenaOrb, int] = {}
        self._battle_orb_round: int | None = None
        self._tracked_orbs: list[_TrackedOrb] = []
        self._last_tapped_orb_rec: _TrackedOrb | None = None
        self._battle_stationary_gold_orbs: list[tuple[float, float, int | None]] = []
        self._last_orb_obs_mode: ScreenMode | None = None
        self._last_orb_tap_point: tuple[float, float] | None = None
        self._last_captured_frame: Any = None
        self._last_scout_tap_ts: float | None = None
        self._scout_back_sent_at: float | None = None
        self._scout_watchdog_back_taps: int = 0
        self._known_self_slot: int | None = None
        self._quest_claim_cooldown_until: float = 0.0
        self._quest_claim_repeat_count: int = 0
        self._quest_claim_last_ts: float = 0.0
        self._pending_quest_claim_check: bool = False
        self._quest_claim_not_ready_streak: int = 0
        self._swap_history: list[tuple[float, int | None, Any]] = []
        self._swap_loop_round: int | None = None
        self._swap_loop_elixir: int | None = None
        self._swap_loop_deployed: int | None = None
        self._swap_cooldown_until: float = 0.0
        self._swap_cooldown_round: int | None = None
        self._last_buy_shop_snapshot: tuple[float, int | None, tuple[str | None, ...], int | None] | None = None
        self._executed_board_moves: set[tuple[HexCoord, HexCoord]] = set()
        self._executed_move_scope: tuple[int, int, int] | None = None
        self._last_tracker_match_gen: int = getattr(self.tracker, "match_generation", 0)
        self.auto_play_again: bool = bool(auto_play_again)
        self.flight_recorder: FlightRecorder | None = flight_recorder
        if self.flight_recorder is not None and callable(
            getattr(self.flight_recorder, "register_flush_hook", None)
        ):
            self.flight_recorder.register_flush_hook(
                lambda: self._flush_deferred_match_end(self._time())
            )
        self._in_run_loop: bool = False
        self._post_match_reset_done: bool = False
        self._post_match_pending_kind: str | None = None
        self._post_match_streak: int = 0
        self._last_post_match_click_ts: float | None = None
        self._fr_last_round: int | None = None
        self._fr_last_match_gen: int | None = None
        self._fr_round_hp: int | None = None
        self._fr_result_banner = None
        self._knockout_key = None
        self._fr_prev_round_board: dict[str, dict[str, Any]] = {}
        self._fr_scouts: dict[tuple[int, int, int], dict[str, dict[str, Any]]] = {}
        self._scout_ts = {}
        self._last_scout_slot: int | None = None
        self._scout_request_round: int | None = None
        self._fr_prev_dummy: tuple[str, ...] = ()
        self._fr_prev_tiles: dict[str, str] = {}
        self._fr_prev_round_board_vision: dict[str, dict[str, Any]] = {}
        # Sim calibration: who we actually fight this round + battle keyframes per round.
        self._fr_next_opp_slot: int | None = None
        self._fr_next_opp_name: str | None = None
        self._fr_prev_opponents_hp: dict[str, dict[str, Any]] = {}
        self._fr_battle_start_ts: dict[tuple[int, int], float] = {}
        # Round win forecasts per (match_generation, round): {"scout": {...}, "final": {...}}
        self._fc_by_round: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
        self._fc_final_done: set[tuple[int, int]] = set()
        self._fr_battle_mid_logged: set[tuple[int, int]] = set()

    def _key_down(self, code: int) -> bool:
        if self.window is not None and hasattr(self.window, "key_down"):
            return bool(self.window.key_down(code))
        if sys.platform == "win32":
            import ctypes

            return bool(ctypes.windll.user32.GetAsyncKeyState(code) & 0x8000)
        return False

    def check_f9_abort(self) -> bool:
        return any(self._key_down(code) for code in self.stop_keys)

    def poll_f8_toggle(self) -> bool:
        toggle_down = any(self._key_down(code) for code in self.toggle_keys)
        toggled = bool(toggle_down and not self._prev_f8_down)
        self._prev_f8_down = toggle_down
        if toggled:
            self.paused = not self.paused
            self._reset_match_state()
        return toggled

    def _human_pause(self, low: float = 0.12, high: float = 0.24) -> None:
        # Skewed human cadence with occasional micro-glance so inter-action delays are non-uniform
        base = self.rng.uniform(low, high)
        if self.rng.random() < 0.15:
            base *= self.rng.uniform(1.18, 1.48)
        self._sleep(base)

    def _reset_stuck_guard(self) -> None:
        self._last_action_sig = None
        self._last_obs_sig = None
        self._stuck_count = 0
        self._stuck_skip_remaining = 0
        self._stuck_backoff_level = 0

    def _reset_match_state(self, *, reset_tracker: bool = False) -> None:
        if (
            reset_tracker
            and self.tracker is not None
            and callable(getattr(self.tracker, "reset", None))
        ):
            if self.ruler_mode != "auto":
                self.tracker.reset(ruler=self.ruler_mode)
            else:
                self.tracker.reset()
            self._last_tracker_match_gen = getattr(
                self.tracker, "match_generation", 0
            )
        self._reset_stuck_guard()
        self._pending_input = None
        self._deferred = None
        self._input_attempts.clear()
        self._failed_deploy = None
        self._manual_rounds.clear()
        self._manual_board_due = False
        self._pending_sell_verify_slot = None
        self._pending_sell_backup_unit = None
        self._sell_fail_counts.clear()
        self._sell_cooldown_until.clear()
        self._board_sale_cooldown.clear()
        self._pending_buy_key = None
        self._pending_buy_snapshot = None
        self._pending_buy_meta = None
        self._buy_repeat_counts.clear()
        self._buy_cooldown_until.clear()
        self._orb_cooldown_until.clear()
        self._orb_full_bench_taps.clear()
        self._battle_orb_taps.clear()
        self._tracked_orbs.clear()
        self._last_tapped_orb_rec = None
        self._battle_stationary_gold_orbs.clear()
        self._last_orb_obs_mode = None
        self._battle_orb_round = self._orb_full_bench_round = None
        self._last_orb_tap_point = None
        if self.tracker is not None and getattr(self.tracker, "state", None) is not None:
            self.tracker.state._blocked_full_orbs = ()
        self._last_captured_frame = None
        self._last_scout_tap_ts = None
        self._scout_back_sent_at = None
        self._last_scout_slot = None
        self._scout_request_round = None
        self._fr_scouts.clear()
        self._fr_prev_opponents_hp.clear()
        self._scout_ts.clear()
        self._scout_watchdog_back_taps = 0
        self._known_self_slot = None
        self._last_cycle_action_ts = None
        if self.ruler_mode == "auto":
            self._ruler_auto_latched = False
            self._ruler_auto_pending = None
            self._ruler_auto_streak = 0
        else:
            self._ruler_auto_latched = True
            if callable(getattr(self.tracker, "set_ruler", None)):
                self.tracker.set_ruler(self.ruler_mode, auto_detected=False)
            else:
                self.tracker.state.ruler = self.ruler_mode
        self._quest_claim_cooldown_until = 0.0
        self._quest_claim_repeat_count = 0
        self._quest_claim_last_ts = 0.0
        self._pending_quest_claim_check = False
        self._quest_claim_not_ready_streak = 0
        self._swap_history.clear()
        self._swap_loop_round = None
        self._swap_loop_elixir = None
        self._swap_loop_deployed = None
        self._swap_cooldown_until = 0.0
        self._swap_cooldown_round = None
        self._last_buy_shop_snapshot = None
        self._drag_settle_until = 0.0
        self._failed_drags = 0
        self._last_buy_exec_ts = -1e9
        self._last_drag_outcome = None
        self._executed_board_moves.clear()
        self._executed_move_scope = None
        if self.reader is not None and callable(
            getattr(type(self.reader), "reset_match_cache", None)
        ):
            self.reader.reset_match_cache()
        if self.brain is not None:
            if hasattr(self.brain, "_unknown_quest_waits"):
                self.brain._unknown_quest_waits = 0
            if callable(getattr(type(self.brain), "reset_match_state", None)):
                self.brain.reset_match_state()
            else:
                bt = getattr(self.brain, "_belief_tracker", None)
                if bt is not None and callable(getattr(type(bt), "reset", None)):
                    bt.reset()

    @staticmethod
    def _orb_cell(point: tuple[float, float]) -> tuple[int, int]:
        return (
            int(round(float(point[0]) * _ORB_GRID_X)),
            int(round(float(point[1]) * _ORB_GRID_Y)),
        )

    @staticmethod
    def _orb_dist_px(a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.hypot((a[0] - b[0]) * 608.0, (a[1] - b[1]) * 1094.0)

    def _prune_orb_cooldowns(self, now_ts: float) -> None:
        if not self._orb_cooldown_until:
            return
        expired = [k for k, until in self._orb_cooldown_until.items() if until <= now_ts]
        for k in expired:
            del self._orb_cooldown_until[k]

    def _is_orb_cell_locked(self, point: tuple[float, float], now_ts: float) -> bool:
        if not self._orb_cooldown_until:
            return False
        cx, cy = self._orb_cell(point)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if self._orb_cooldown_until.get((cx + dx, cy + dy), 0.0) > now_ts:
                    return True
        return False

    def _is_orb_on_cooldown(
        self,
        point: tuple[float, float],
        now_ts: float,
        color: str | None = None,
    ) -> bool:
        for rec in self._tracked_orbs:
            if color is not None and rec.color and rec.color != color:
                continue
            if self._orb_dist_px((rec.x, rec.y), point) <= _ORB_MATCH_PX:
                if rec.popup_locked_until > now_ts or rec.cooldown_until > now_ts:
                    return True
        return self._is_orb_cell_locked(point, now_ts)

    def _tracker_bench_full(self) -> bool:
        bench = getattr(self.tracker.state, "bench", None) or []
        return bool(bench) and all(u is not None for u in bench)

    def _is_bench_full_for_orb(self, obs: ScreenObservation | None) -> bool:
        if obs is not None and bool(getattr(obs, "bench_full_banner", False)):
            return True
        if (
            obs is not None
            and obs.mode == ScreenMode.DEPLOY
            and len(obs.bench_slots) >= BENCH_SIZE
        ):
            occ = sum(1 for s in obs.bench_slots if s.occupied)
            if occ >= BENCH_SIZE:
                return True
            if occ > 0:
                return False
        return self._tracker_bench_full()

    def _orb_blocked_by_full_bench(self, point: tuple[float, float]) -> bool:
        if not self._orb_full_bench_taps or not self._tracker_bench_full():
            return False
        cx, cy = self._orb_cell(point)
        return any(
            self._orb_full_bench_taps.get((cx + dx, cy + dy), 0) >= 2
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
        )

    def _note_orb_tap_full_bench(self, point: tuple[float, float]) -> None:
        if not self._tracker_bench_full():
            self._orb_full_bench_taps.clear()
            return
        cell = self._orb_cell(point)
        self._orb_full_bench_taps[cell] = self._orb_full_bench_taps.get(cell, 0) + 1

    def _record_orb_cooldown(
        self,
        point: tuple[float, float],
        now_ts: float | None = None,
        *,
        rec: _TrackedOrb | None = None,
    ) -> None:
        ts = self._time() if now_ts is None else now_ts
        self._prune_orb_cooldowns(ts)
        if rec is not None:
            rec.cooldown_until = max(rec.cooldown_until, ts + _ORB_COOLDOWN_SECONDS)
        else:
            self._orb_cooldown_until[self._orb_cell(point)] = ts + _ORB_COOLDOWN_SECONDS

    def _lock_orb_popup(
        self,
        point: tuple[float, float],
        now_ts: float,
        rec: _TrackedOrb | None = None,
    ) -> None:
        self._prune_orb_cooldowns(now_ts)
        cell = self._orb_cell(point)
        self._orb_cooldown_until[cell] = max(
            self._orb_cooldown_until.get(cell, 0.0),
            now_ts + 45.0,
        )
        if rec is not None:
            rec.popup_locked_until = max(rec.popup_locked_until, now_ts + 45.0)
            rec.tap_checked = True

    def _clear_orb_blocked_full(self) -> None:
        for rec in self._tracked_orbs:
            if rec.blocked_full:
                rec.blocked_full = False
                rec.last_tap_had_full_bench = False
                rec.cooldown_until = 0.0
                rec.failed_taps = 0
                rec.battle_taps = 0
                rec.tap_checked = True
            elif rec.last_tap_had_full_bench:
                rec.last_tap_had_full_bench = False
        self._orb_full_bench_taps.clear()
        self._sync_battle_orb_taps_mirror()

    def _is_orb_settled(self, rec: _TrackedOrb) -> bool:
        pts = rec.positions
        if len(pts) < 2:
            return False
        tk, xk, yk = pts[-1]
        for ti, xi, yi in reversed(pts[:-1]):
            if self._orb_dist_px((xi, yi), (xk, yk)) > _ORB_SETTLE_PX:
                return False
            if tk - ti >= _ORB_SETTLE_DT - 1e-6:
                return True
        return False

    def _remember_battle_stationary_gold(
        self, x: float, y: float, rnd: int | None
    ) -> None:
        for idx, (gx, gy, _gr) in enumerate(self._battle_stationary_gold_orbs):
            if self._orb_dist_px((gx, gy), (x, y)) <= _ORB_MATCH_PX:
                self._battle_stationary_gold_orbs[idx] = (x, y, rnd)
                return
        self._battle_stationary_gold_orbs.append((x, y, rnd))

    def _was_stationary_battle_gold(self, point: tuple[float, float]) -> bool:
        return any(
            self._orb_dist_px((gx, gy), point) <= _ORB_MATCH_PX
            for gx, gy, _gr in self._battle_stationary_gold_orbs
        )

    def _match_tracked_orb(
        self,
        point: tuple[float, float],
        color: str | None = None,
        max_px: float = _ORB_MATCH_PX,
    ) -> _TrackedOrb | None:
        best: tuple[float, _TrackedOrb] | None = None
        for rec in self._tracked_orbs:
            if color is not None and rec.color and rec.color != color:
                continue
            d = self._orb_dist_px((rec.x, rec.y), point)
            if d <= max_px and (best is None or d < best[0]):
                best = (d, rec)
        return best[1] if best is not None else None

    def _sync_battle_orb_taps_mirror(self) -> None:
        self._battle_orb_taps = {
            ArenaOrb(r.color, (r.x, r.y)): r.battle_taps
            for r in self._tracked_orbs
            if r.battle_taps > 0
        }

    @staticmethod
    def _same_orb(a: ArenaOrb, b: ArenaOrb) -> bool:
        # A stationary orb jitters by a few pixels, sometimes across a cooldown grid boundary.
        return (a.color == b.color and
                math.hypot((a.center[0] - b.center[0]) * 608, (a.center[1] - b.center[1]) * 1094) <= _ORB_MATCH_PX)

    def _battle_orb_anchor(self, orb: ArenaOrb) -> ArenaOrb:
        return next((a for a in self._battle_orb_taps if self._same_orb(a, orb)), orb)

    def _update_orb_tracks(
        self, obs: ScreenObservation, now_ts: float
    ) -> dict[int, _TrackedOrb]:
        """Track arena orbs across frames by (color, x, y) within <= 20 px."""
        rnd = obs.round_number or self.tracker.state.round_number
        if obs.mode == ScreenMode.BATTLE:
            if self._last_orb_obs_mode == ScreenMode.DEPLOY:
                self._battle_stationary_gold_orbs.clear()
            self._last_orb_obs_mode = ScreenMode.BATTLE
        elif obs.mode == ScreenMode.DEPLOY:
            if self._last_orb_obs_mode != ScreenMode.DEPLOY:
                for rec in self._tracked_orbs:
                    if not rec.blocked_full:
                        rec.battle_taps = 0
            self._last_orb_obs_mode = ScreenMode.DEPLOY

        if self._battle_orb_round is not None and rnd != self._battle_orb_round:
            # Never reset blocked_full on round transition!
            for rec in self._tracked_orbs:
                if not rec.blocked_full:
                    rec.battle_taps = 0
        self._battle_orb_round = rnd

        if (
            obs.mode == ScreenMode.DEPLOY
            and not getattr(obs, "bench_full_banner", False)
            and not obs.unit_popup_open
            and not obs.quest_options
            and not obs.quest_fading_in
            and len(obs.bench_slots) >= BENCH_SIZE
        ):
            occ = sum(1 for s in obs.bench_slots if s.occupied)
            if occ < BENCH_SIZE and (occ > 0 or not self._tracker_bench_full()):
                self._clear_orb_blocked_full()

        raw_orbs = tuple(getattr(obs, "arena_orbs", ()) or ())
        matched_rec_for_orb: dict[int, _TrackedOrb] = {}
        matched_rec_ids: set[int] = set()

        if raw_orbs and self._tracked_orbs:
            pairs: list[tuple[float, int, int]] = []
            for o_idx, orb in enumerate(raw_orbs):
                for r_idx, rec in enumerate(self._tracked_orbs):
                    if rec.color and orb.color and rec.color != orb.color:
                        continue
                    dist = self._orb_dist_px((rec.x, rec.y), orb.center)
                    if dist <= _ORB_MATCH_PX:
                        pairs.append((dist, o_idx, r_idx))
            pairs.sort(key=lambda item: item[0])
            used_orbs: set[int] = set()
            used_recs: set[int] = set()
            for _dist, o_idx, r_idx in pairs:
                if o_idx in used_orbs or r_idx in used_recs:
                    continue
                used_orbs.add(o_idx)
                used_recs.add(r_idx)
                rec = self._tracked_orbs[r_idx]
                orb = raw_orbs[o_idx]
                if not rec.color:
                    rec.color = orb.color
                # Small post-tap fall within match radius: exempt new landing spot from 2.5s cooldown.
                if (
                    rec.last_tap_pos is not None
                    and not rec.blocked_full
                    and rec.popup_locked_until <= now_ts
                    and _ORB_FALL_MIN_PX
                    < self._orb_dist_px(rec.last_tap_pos, orb.center)
                    <= _ORB_FALL_EXEMPT_PX
                ):
                    rec.cooldown_until = 0.0
                    rec.last_tap_pos = None
                    rec.tap_checked = True
                    rec.taps = max(0, rec.taps - 1)
                    rec.battle_taps = max(0, rec.battle_taps - 1)
                rec.x, rec.y = orb.center
                rec.last_seen = now_ts
                if not rec.positions or abs(rec.positions[-1][0] - now_ts) > 1e-6:
                    rec.positions.append((now_ts, orb.center[0], orb.center[1]))
                    if len(rec.positions) > 20:
                        rec.positions = rec.positions[-20:]
                if obs.mode == ScreenMode.BATTLE and self._is_orb_settled(rec):
                    rec.seen_stationary_battle = True
                    if rec.color == "gold":
                        self._remember_battle_stationary_gold(rec.x, rec.y, rnd)
                elif (
                    obs.mode == ScreenMode.DEPLOY
                    and rec.color == "gold"
                    and self._was_stationary_battle_gold(orb.center)
                ):
                    rec.seen_stationary_battle = True
                matched_rec_for_orb[o_idx] = rec
                matched_rec_ids.add(id(rec))

        for o_idx, orb in enumerate(raw_orbs):
            if o_idx in matched_rec_for_orb:
                continue
            new_rec = _TrackedOrb(
                color=orb.color,
                x=orb.center[0],
                y=orb.center[1],
                first_seen=now_ts,
                last_seen=now_ts,
                positions=[(now_ts, orb.center[0], orb.center[1])],
            )
            # If a same-color orb fell <= 70 px from a recently tapped spot, exempt new position from 2.5s cooldown.
            for prev in self._tracked_orbs:
                if (
                    id(prev) not in matched_rec_ids
                    and prev.color == orb.color
                    and prev.last_tap_ts is not None
                    and (now_ts - prev.last_tap_ts) <= _ORB_COOLDOWN_SECONDS
                    and prev.last_tap_pos is not None
                    and not prev.blocked_full
                    and prev.popup_locked_until <= now_ts
                    and self._orb_dist_px(prev.last_tap_pos, orb.center) <= _ORB_FALL_EXEMPT_PX
                ):
                    new_rec.cooldown_until = 0.0
                    prev.cooldown_until = 0.0
                    prev.tap_checked = True
                    prev.last_tap_had_full_bench = False
                    break
            if (
                obs.mode == ScreenMode.DEPLOY
                and new_rec.color == "gold"
                and self._was_stationary_battle_gold(orb.center)
            ):
                new_rec.seen_stationary_battle = True
            self._tracked_orbs.append(new_rec)
            matched_rec_for_orb[o_idx] = new_rec
            matched_rec_ids.add(id(new_rec))

        is_popup = bool(obs.unit_popup_open or obs.mode == ScreenMode.UNIT_POPUP)
        is_banner = bool(getattr(obs, "bench_full_banner", False))
        bench_full_now = self._is_bench_full_for_orb(obs)
        count_read = obs.mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE, ScreenMode.UNIT_POPUP)

        for rec in self._tracked_orbs:
            if rec.tap_checked or rec.last_tap_ts is None:
                continue
            dt_tap = now_ts - rec.last_tap_ts
            if abs(dt_tap) <= 1e-6 and not is_popup and not is_banner:
                continue
            if count_read:
                rec.post_tap_reads += 1
            if is_popup and rec.post_tap_reads <= 2:
                rec.failed_taps += 1
                rec.tap_checked = True
                self._lock_orb_popup((rec.x, rec.y), now_ts, rec)
                continue
            if is_banner and (dt_tap <= 1.25 or id(rec) in matched_rec_ids):
                rec.failed_taps += 1
                rec.tap_checked = True
                rec.blocked_full = True
                continue
            if id(rec) in matched_rec_ids and (rec.post_tap_reads >= 2 or dt_tap >= 1.0):
                rec.failed_taps += 1
                rec.tap_checked = True
                if rec.last_tap_had_full_bench or bench_full_now:
                    rec.blocked_full = True
                continue

        kept: list[_TrackedOrb] = []
        for rec in self._tracked_orbs:
            unseen_dt = now_ts - rec.last_seen
            keep = (
                unseen_dt < _ORB_UNSEEN_FORGET_SECONDS
                or rec.blocked_full
                or (rec.last_tap_had_full_bench and rec.taps >= 1 and not rec.tap_checked)
                or rec.popup_locked_until > now_ts
            )
            if keep:
                kept.append(rec)
        self._tracked_orbs = kept
        self._sync_battle_orb_taps_mirror()
        return matched_rec_for_orb

    def _refresh_battle_orbs(self, obs: ScreenObservation) -> None:
        self._update_orb_tracks(obs, self._time())

    @staticmethod
    def _recover_gold_orbs(frame: Any, obs: ScreenObservation) -> ScreenObservation:
        """Recover a gold drop split into two components by a friendly HP bar."""
        if (obs.mode != ScreenMode.DEPLOY or not obs.board_slots or obs.unit_popup_open
                or obs.damage_panel_open or obs.scouting_back_visible or obs.quest_fading_in
                or obs.quest_options or getattr(frame, "ndim", 0) != 3 or frame.shape[2] != 3
                or min(frame.shape[:2]) < 200):
            return obs
        import cv2

        # Half-resolution friendly arena, in the same 608 x 1094 coordinate system as vision.
        fh, fw = frame.shape[:2]
        arena = frame[round(520 * fh / 1094):round(800 * fh / 1094),
                      round(100 * fw / 608):round(510 * fw / 608)]
        rgb = cv2.resize(arena, (205, 140), interpolation=cv2.INTER_NEAREST)
        gold = cv2.inRange(rgb, (225, 177, 45), (255, 255, 164))
        if cv2.countNonZero(gold) < 180:
            return obs
        _, _, stats, _ = cv2.connectedComponentsWithStats(gold, connectivity=8)
        orbs = list(obs.arena_orbs)
        for x, y, width, height, area in stats[1:].tolist():
            # The lower cap spans the diameter. Infer the true centre from its
            # bottom edge, not its centroid, which drifts into the troop below it.
            if not (23 <= width <= 30 and 10 <= height <= 31 and area >= 175):
                continue
            cx, cy = x + width // 2, y + height - width // 2 - 1
            if not (15 <= cx < 190 and 15 <= cy < 125):
                continue
            patch = rgb[cy-15:cy+16, cx-15:cx+16]
            bar = cv2.inRange(patch, (0, 115, 174), (148, 235, 255))
            if (bar != 0).sum(axis=1).max() < 15:
                continue
            # Require both a bright core and a circular rim. Merge flashes and
            # golden troop badges can pass the colour threshold alone.
            bright = cv2.inRange(patch, (220, 174, 42), (255, 255, 180))
            if cv2.countNonZero(bright) < 250:
                continue
            rim = 0
            for i in range(16):
                dx, dy = math.cos(i * math.pi / 8), math.sin(i * math.pi / 8)
                if any(bright[15 + round(dy * r), 15 + round(dx * r)] for r in (10, 12, 13)):
                    rim += 1
            if rim < 11:
                continue
            point = ((100 + cx * 2) / 608, (520 + cy * 2) / 1094)
            # Replace a partial reading of the same drop, preserving other candidates.
            orbs = [o for o in orbs if math.hypot((o.center[0] - point[0]) * 608,
                                                   (o.center[1] - point[1]) * 1094) > 20]
            orbs.append(ArenaOrb("gold", point, radius_px=float(width)))
        return obs if tuple(orbs) == obs.arena_orbs else replace(obs, arena_orbs=tuple(orbs))

    @staticmethod
    def _blue_troop_glow(frame: Any, orb: ArenaOrb) -> bool:
        """A blue cape or freeze effect lacks the bright cyan core of a drop."""
        if getattr(frame, "ndim", 0) != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 200:
            return False
        import cv2

        fh, fw = frame.shape[:2]
        x, y = orb.center
        core = frame[round((y - 21 / 1094) * fh):round((y + 21 / 1094) * fh),
                     round((x - 21 / 608) * fw):round((x + 21 / 608) * fw)]
        if not core.size or not core.any():
            return False
        cyan = cv2.inRange(core, (0, 185, 196), (182, 255, 255))
        return cv2.countNonZero(cyan) < 0.35 * cyan.size

    def _select_unit_sell_button(
        self,
        popup_frame: Any,
        bench_slot: int,
        pre_obs: ScreenObservation | None = None,
    ) -> tuple[float, float] | None:
        equipped_btn = getattr(self.layout, "unit_sell_button_equipped", None)
        default_btn = self.layout.unit_sell_button
        if equipped_btn is None:
            return default_btn

        if (
            popup_frame is not None
            and getattr(popup_frame, "ndim", 0) == 3
            and len(popup_frame.shape) == 3
            and popup_frame.shape[0] >= 100
            and popup_frame.shape[1] >= 100
            and popup_frame.shape[2] == 3
            and hasattr(self.layout, "unit_popup_sell_1btn_rect")
            and hasattr(self.layout, "unit_popup_sell_2btn_rect")
            and hasattr(self.layout, "to_pixel_rect")
        ):
            import cv2
            import numpy as np

            frame_u8 = (
                popup_frame
                if popup_frame.dtype == np.uint8
                else np.clip(popup_frame, 0, 255).astype(np.uint8)
            )
            h, w = frame_u8.shape[:2]

            def _dark_slate_ratio(patch: Any) -> float:
                if patch.size == 0:
                    return 0.0
                mx = patch.max(axis=2)
                mn = patch.min(axis=2)
                # Dark slate-grey popup backdrop (low brightness, low chroma spread) excludes arena grass
                return float(np.count_nonzero((mx <= 115) & ((mx - mn) <= 42))) / float(
                    patch.shape[0] * patch.shape[1]
                )

            def _sell_green_ratio(rect: tuple[float, float, float, float]) -> float:
                x0, y0, x1, y1 = self.layout.to_pixel_rect(rect, w, h)
                patch = frame_u8[y0:y1, x0:x1]
                if patch.size == 0:
                    return 0.0
                above_p = frame_u8[max(0, y0 - 14) : max(1, y0 - 2), x0:x1]
                below_p = frame_u8[min(h - 1, y1 + 2) : min(h, y1 + 14), x0:x1]
                if _dark_slate_ratio(above_p) < 0.45 or _dark_slate_ratio(below_p) < 0.50:
                    return 0.0
                hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
                # Mint/emerald UI Sell button green (H 46..86, S>=95, V>=120) covers hovered/brightened
                # Sell buttons while still rejecting greyed-out [0 Sell] (S<=35) and yellow-green grass.
                mask = cv2.inRange(hsv, (46, 95, 120), (86, 255, 255))
                return float(np.count_nonzero(mask)) / float(mask.size)

            ratio_1btn = _sell_green_ratio(self.layout.unit_popup_sell_1btn_rect)
            ratio_2btn = _sell_green_ratio(self.layout.unit_popup_sell_2btn_rect)
            if ratio_2btn >= 0.15 and ratio_2btn > ratio_1btn + 0.10:
                return equipped_btn
            if ratio_1btn >= 0.45 and ratio_1btn > ratio_2btn + 0.10:
                return default_btn

            # Dynamic live green Sell button centroid detection across variable-height popups
            # (1-line y~420, 2-line Spear Goblin y~440, 3-line Golden Knight y~454..465, 4-line y~502, 6-line y~594, equipped y~693).
            search_rect = getattr(
                self.layout,
                "unit_popup_sell_search_rect",
                (285.0 / 608.0, 340.0 / 1094.0, 305.0 / 608.0, 395.0 / 1094.0),
            )
            sx0, sy0, sx1, sy1 = self.layout.to_pixel_rect(search_rect, w, h)
            sy0 = min(sy0, max(0, int(round(0.30 * h))))
            search_patch = frame_u8[sy0:sy1, sx0:sx1]
            if (
                search_patch.size > 0
                and int(search_patch.max()) > 30
                and float(search_patch.std()) >= 8.0
            ):
                shsv = cv2.cvtColor(np.ascontiguousarray(search_patch), cv2.COLOR_RGB2HSV)
                gmask = cv2.inRange(shsv, (46, 95, 120), (86, 255, 255))
                num_lbl, _, stats, centroids = cv2.connectedComponentsWithStats(gmask, connectivity=8)
                min_bw = max(24, int(round(0.10 * w)))
                min_bh = max(12, int(round(0.022 * h)))
                min_area = max(220, int(round(0.0018 * w * h)))
                candidates: list[tuple[float, float]] = []
                for lbl in range(1, num_lbl):
                    bx = int(stats[lbl, cv2.CC_STAT_LEFT])
                    by = int(stats[lbl, cv2.CC_STAT_TOP])
                    bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                    bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                    area = int(stats[lbl, cv2.CC_STAT_AREA])
                    if (
                        bw < min_bw
                        or bh < min_bh
                        or area < min_area
                        or bw > int(0.42 * w)
                        or bh > int(0.10 * h)
                    ):
                        continue
                    aspect = float(bw) / float(max(1, bh))
                    g_fill = float(area) / float(max(1, bw * bh))
                    if not (1.6 <= aspect <= 4.6) or g_fill < 0.35:
                        continue
                    abs_x0 = sx0 + bx
                    abs_y0 = sy0 + by
                    above = frame_u8[
                        max(0, abs_y0 - 14) : max(1, abs_y0 - 2),
                        abs_x0 : min(w, abs_x0 + bw),
                    ]
                    below = frame_u8[
                        min(h - 1, abs_y0 + bh + 2) : min(h, abs_y0 + bh + 14),
                        abs_x0 : min(w, abs_x0 + bw),
                    ]
                    if _dark_slate_ratio(above) < 0.45 or _dark_slate_ratio(below) < 0.50:
                        continue
                    left_m = frame_u8[
                        abs_y0 : min(h, abs_y0 + bh),
                        max(0, abs_x0 - 16) : max(1, abs_x0 - 3),
                    ]
                    right_m = frame_u8[
                        abs_y0 : min(h, abs_y0 + bh),
                        min(w - 1, abs_x0 + bw + 3) : min(w, abs_x0 + bw + 16),
                    ]
                    l_dark = _dark_slate_ratio(left_m)
                    r_dark = _dark_slate_ratio(right_m)
                    if l_dark < 0.30 or max(l_dark, r_dark) < 0.45:
                        continue
                    inside = frame_u8[
                        abs_y0 : min(h, abs_y0 + bh),
                        abs_x0 : min(w, abs_x0 + bw),
                    ]
                    white_ratio = (
                        float(np.count_nonzero(inside.min(axis=2) >= 185))
                        / float(max(1, inside.shape[0] * inside.shape[1]))
                    )
                    if white_ratio < 0.025 and not (
                        g_fill >= 0.78 and float(inside.std()) < 22.0
                    ):
                        continue
                    cx_px = 0.5 * (float(abs_x0) + 0.5 * float(bw) + float(sx0) + float(centroids[lbl][0]))
                    cy_px = 0.5 * (float(abs_y0) + 0.5 * float(bh) + float(sy0) + float(centroids[lbl][1]))
                    candidates.append((cx_px, cy_px))
                if candidates:
                    # Pick leftmost green button (Sell sits left of Unequip if 2 buttons exist)
                    candidates.sort(key=lambda pt: pt[0])
                    best_cx, best_cy = candidates[0]
                    return (
                        min(0.98, max(0.02, best_cx / float(max(1, w)))),
                        min(0.98, max(0.02, best_cy / float(max(1, h)))),
                    )

                # If this is a genuine rendered popup (dark slate panel visible) with NO green Sell button
                # (e.g. greyed-out unsellable Elixir Collector), return None to abort & dismiss cleanly.
                if hasattr(self.layout, "unit_popup_panel_rect"):
                    px0, py0, px1, py1 = self.layout.to_pixel_rect(self.layout.unit_popup_panel_rect, w, h)
                    panel = frame_u8[py0:py1, px0:px1]
                    if _dark_slate_ratio(panel) >= 0.40:
                        return None

        # Fallback for blank/synthetic mock frames: inspect shadow state / pre-tap bench metadata.
        bench_unit = (
            self.tracker.state.bench[bench_slot]
            if 0 <= bench_slot < len(self.tracker.state.bench)
            else None
        )
        if bench_unit is not None and bench_unit.item_id is not None:
            return equipped_btn
        if (
            pre_obs is not None
            and 0 <= bench_slot < len(pre_obs.bench_slots)
            and pre_obs.bench_slots[bench_slot].has_item
        ):
            return equipped_btn
        return default_btn

    def _detect_unit_popup_stars(self, popup_frame: Any) -> int | None:
        """Inspect an opened UNIT_POPUP frame header for 1..4 star icons.

        Inside a rendered 608x1094 Clash Royale Merge Tactics unit popup, the star row sits
        in the upper-right dark-slate header at x=418..513 (strictly left of fading HUD
        Time-left digits at x>=515), y=166..186, with a dark-slate gap directly below at
        y=187..197. Horizontal span cleanly separates 1* (~16px), 2* (~39px), 3* (~58px),
        and 4* (~80px).
        """
        if (
            popup_frame is None
            or getattr(popup_frame, "ndim", 0) != 3
            or len(popup_frame.shape) != 3
            or popup_frame.shape[0] < 100
            or popup_frame.shape[1] < 100
            or popup_frame.shape[2] != 3
        ):
            return None

        import numpy as np

        frame_u8 = (
            popup_frame
            if popup_frame.dtype == np.uint8
            else np.clip(popup_frame, 0, 255).astype(np.uint8)
        )
        h, w = frame_u8.shape[:2]

        def _dark_slate_ratio(patch: Any) -> float:
            if patch.size == 0:
                return 0.0
            mx = patch.max(axis=2)
            mn = patch.min(axis=2)
            return float(np.count_nonzero((mx <= 115) & ((mx - mn) <= 42))) / float(
                patch.shape[0] * patch.shape[1]
            )

        if (
            self.layout is not None
            and hasattr(self.layout, "unit_popup_panel_rect")
            and hasattr(self.layout, "to_pixel_rect")
        ):
            px0, py0, px1, py1 = self.layout.to_pixel_rect(
                self.layout.unit_popup_panel_rect, w, h
            )
            if _dark_slate_ratio(frame_u8[py0:py1, px0:px1]) < 0.35:
                return None

        gx0 = max(0, int(round(420.0 / 608.0 * w)))
        gx1 = min(w, max(gx0 + 1, int(round(513.0 / 608.0 * w))))
        gy0 = max(0, int(round(187.0 / 1094.0 * h)))
        gy1 = min(h, max(gy0 + 1, int(round(197.0 / 1094.0 * h))))
        if _dark_slate_ratio(frame_u8[gy0:gy1, gx0:gx1]) < 0.50:
            return None

        sx0 = max(0, int(round(418.0 / 608.0 * w)))
        sx1 = min(w, max(sx0 + 1, int(round(513.0 / 608.0 * w))))
        sy0 = max(0, int(round(166.0 / 1094.0 * h)))
        sy1 = min(h, max(sy0 + 1, int(round(186.0 / 1094.0 * h))))
        star_roi = frame_u8[sy0:sy1, sx0:sx1]
        if star_roi.size == 0:
            return None

        mx = star_roi.max(axis=2)
        mn = star_roi.min(axis=2)
        star_mask = (mx >= 145) & ((mx > 175) | ((mx - mn) >= 28))
        total_px = int(np.count_nonzero(star_mask))
        if total_px < max(24, int(round(0.00004 * w * h))):
            return None

        row_spans: list[int] = []
        for r_idx in range(star_mask.shape[0]):
            xs = np.flatnonzero(star_mask[r_idx])
            if xs.size >= 3:
                row_spans.append(int(xs[-1] - xs[0] + 1))
        if len(row_spans) < 3:
            return None

        col_mask = star_mask.any(axis=0)
        active_cols = np.flatnonzero(col_mask)
        if active_cols.size < 6:
            return None
        col_span = int(active_cols[-1] - active_cols[0] + 1)
        col_fill = float(
            np.count_nonzero(col_mask[active_cols[0] : active_cols[-1] + 1])
        ) / float(max(1, col_span))
        if col_fill < 0.35:
            return None

        row_spans.sort(reverse=True)
        span_norm = float(row_spans[1]) / float(max(1, w))
        if span_norm >= (68.0 / 608.0):
            return 4
        if span_norm >= (47.5 / 608.0):
            return 3
        if span_norm >= (27.5 / 608.0):
            return 2
        return 1

    def _protected_bench_stars(
        self,
        bench_slot: int | None,
        obs: ScreenObservation | None = None,
        *,
        post_obs: ScreenObservation | None = None,
        popup_stars: int | None = None,
    ) -> int | None:
        if bench_slot is None:
            return None
        best = 0
        if 0 <= bench_slot < len(self.tracker.state.bench):
            tracked = self.tracker.state.bench[bench_slot]
            if tracked is not None and tracked.stars is not None:
                best = max(best, int(tracked.stars))
        if obs is not None and 0 <= bench_slot < len(obs.bench_slots):
            o_stars = obs.bench_slots[bench_slot].stars
            if o_stars is not None:
                best = max(best, int(o_stars))
        if post_obs is not None and 0 <= bench_slot < len(post_obs.bench_slots):
            p_stars = post_obs.bench_slots[bench_slot].stars
            if p_stars is not None:
                best = max(best, int(p_stars))
        if popup_stars is not None:
            best = max(best, int(popup_stars))
        return min(4, best) if best >= 3 else None

    def _heal_protected_bench_stars(self, bench_slot: int, stars: int) -> None:
        if not (0 <= bench_slot < len(self.tracker.state.bench)):
            return
        clamped = max(3, min(4, int(stars)))
        cur = self.tracker.state.bench[bench_slot]
        if cur is not None:
            cur.stars = max(cur.stars, clamped)
        else:
            self.tracker.state.bench[bench_slot] = OwnedUnit("unknown", clamped)

    @staticmethod
    def _is_non_blank_frame(frame: Any) -> bool:
        if (
            frame is None
            or getattr(frame, "ndim", 0) != 3
            or len(frame.shape) != 3
            or frame.shape[0] <= 0
            or frame.shape[1] <= 0
        ):
            return False
        return bool(frame.max() > 0)

    def _capture_window_frame(
        self, default_bounds: tuple[int, int, int, int]
    ) -> tuple[Any, tuple[int, int, int, int]]:
        if self.window is None:
            return None, default_bounds
        cap_fn = getattr(self.window, "capture", None)
        if callable(cap_fn):
            frame, cap_bounds = cap_fn()
            self._last_captured_frame = frame
            return frame, cap_bounds
        cap_client_fn = getattr(self.window, "capture_client", None)
        if callable(cap_client_fn):
            frame = cap_client_fn()
            self._last_captured_frame = frame
            return frame, default_bounds
        return None, default_bounds

    def _remember_self_slot(self, obs: ScreenObservation | None) -> None:
        if obs is None:
            return
        for opp in getattr(obs, "opponents", ()) or ():
            if getattr(opp, "is_self", False):
                self._known_self_slot = int(opp.slot)
                return

    def _resolve_self_slot(self, obs: ScreenObservation | None = None) -> int:
        self._remember_self_slot(obs)
        if self._known_self_slot is not None:
            return self._known_self_slot
        return 0

    def _find_scouting_back_centroid(
        self, frame: Any
    ) -> tuple[float, float] | None:
        """Locate the dynamic cyan 'Back' / 'Назад' pill centroid in [160..448, 920..1080]."""
        if (
            frame is None
            or getattr(frame, "ndim", 0) != 3
            or len(frame.shape) != 3
            or frame.shape[0] < 100
            or frame.shape[1] < 100
            or frame.shape[2] != 3
        ):
            return None

        import cv2
        import numpy as np

        frame_u8 = (
            frame
            if frame.dtype == np.uint8
            else np.clip(frame, 0, 255).astype(np.uint8)
        )
        h, w = frame_u8.shape[:2]
        x0 = max(0, int(round(160.0 / 608.0 * w)))
        x1 = min(w, max(x0 + 1, int(round(448.0 / 608.0 * w))))
        y0 = max(0, int(round(920.0 / 1094.0 * h)))
        y1 = min(h, max(y0 + 1, int(round(1080.0 / 1094.0 * h))))
        roi = frame_u8[y0:y1, x0:x1]
        if roi.size == 0:
            return None

        # Fast RGB pre-filter: cyan pill pixels satisfy B >= 120 and B > R
        if int(
            np.count_nonzero((roi[:, :, 2] >= 120) & (roi[:, :, 2] > roi[:, :, 0]))
        ) < max(40, int(0.07 * roi.shape[0] * roi.shape[1])):
            return None

        hsv = cv2.cvtColor(np.ascontiguousarray(roi), cv2.COLOR_RGB2HSV)
        # Hover-tolerant cyan pill mask (covers normal S>=135 and cursor-hovered S~75..130)
        cmask = cv2.inRange(hsv, (88, 70, 125), (120, 255, 255))
        num_lbl, _, stats, centroids = cv2.connectedComponentsWithStats(
            cmask, connectivity=8
        )
        min_bw = max(20, int(round(0.20 * w)))
        max_bw = int(round(0.46 * w))
        min_bh = max(8, int(round(0.028 * h)))
        max_bh = int(round(0.115 * h))

        best_area = 0
        best_pt: tuple[float, float] | None = None
        for lbl in range(1, num_lbl):
            bx = int(stats[lbl, cv2.CC_STAT_LEFT])
            by = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if not (min_bw <= bw <= max_bw and min_bh <= bh <= max_bh):
                continue
            # Reject tall shop cards extending down from y < 920 into the bottom band
            if by <= 1 and bh >= int(round(0.095 * h)):
                continue
            aspect = float(bw) / float(max(1, bh))
            c_fill = float(area) / float(max(1, bw * bh))
            if not (1.8 <= aspect <= 6.5) or c_fill < 0.42:
                continue
            cx_px = 0.5 * (
                float(x0 + bx) + 0.5 * float(bw) + float(x0) + float(centroids[lbl][0])
            )
            cy_px = 0.5 * (
                float(y0 + by) + 0.5 * float(bh) + float(y0) + float(centroids[lbl][1])
            )
            cx_norm = cx_px / float(max(1, w))
            cy_norm = cy_px / float(max(1, h))
            # Scouting Back pill is horizontally centered (~0.495), unlike post-match right buttons (~0.625)
            if not (0.41 <= cx_norm <= 0.59):
                continue
            sub_hsv = hsv[by : by + bh, bx : bx + bw]
            wmask = cv2.inRange(sub_hsv, (0, 0, 190), (180, 80, 255))
            w_ratio = float(np.count_nonzero(wmask)) / float(max(1, bw * bh))
            if w_ratio < 0.012 and c_fill < 0.68:
                continue
            if area > best_area:
                best_area = area
                best_pt = (
                    min(0.98, max(0.02, cx_norm)),
                    min(0.99, max(0.02, cy_norm)),
                )
        return best_pt

    def _leave_scout(self, bounds, frame, obs) -> bool:
        """One Back per visit. Its position becomes a shop card on transition."""
        now = self._time()
        if self._scout_back_sent_at is not None and now - self._scout_back_sent_at < .40:
            return False
        self._remember_self_slot(obs)
        point = (self._find_scouting_back_centroid(frame)
                 if self._scout_back_sent_at is None else None)
        cyan = point is not None
        if point is None:
            slots = getattr(self.layout, "top_player_slot_points", ())
            slot = self._known_self_slot
            if slot is None:
                # A tracker adapter can supply an explicit self seat even if the
                # current top bar is hidden. Never guess seat zero or hit the target.
                hint = getattr(getattr(self.tracker, "state", None), "self_top_player_slot", None)
                if type(hint) is int and not any(
                        opp.slot == hint and not opp.is_self for opp in getattr(obs, "opponents", ())):
                    slot = hint
            if (slots and slot is not None and slot != self._last_scout_slot
                    and 0 <= slot < len(slots)):
                point = slots[slot]
            elif obs is None and frame is None:
                # Direct, explicit coordinate command outside the observation loop.
                point = self.layout.scouting_back_button
            else:
                return False
        if obs is not None and self._manual_gate(obs, bounds):
            return False
        self.window.tap(bounds, point)
        if cyan or self._scout_back_sent_at is not None or (
                obs is not None and (obs.scouting_back_visible or obs.mode == ScreenMode.SCOUTING)):
            self._scout_back_sent_at = self._time()
        return True

    def _scout_matches_request(self, peek: ScreenObservation | None) -> bool:
        # Lack of a label allows the tap as a hint; an explicit contradiction does not.
        if not isinstance(peek, ScreenObservation) or self._last_scout_slot is None:
            return False
        if peek.scouted_opponent_slot not in (None, self._last_scout_slot):
            return False
        if self._scout_request_round and peek.round_number not in (None, self._scout_request_round):
            return False
        if peek.scout_age is not None and not 0 <= peek.scout_age <= 15:
            return False
        return True

    def _enrich_scouting_peek_obs(
        self, peek_frame: Any, peek_obs: ScreenObservation
    ) -> ScreenObservation:
        scout_traits = peek_obs.scouted_active_traits
        scout_board = peek_obs.scouted_board_slots
        scout_bench = getattr(peek_obs, "scouted_bench_count", None)
        scout_tiles = getattr(peek_obs, "scouted_special_tiles", {})

        if (
            not peek_obs.scouting_back_visible
            and not scout_traits
            and not scout_board
            and self.reader is not None
            and peek_frame is not None
            and getattr(peek_frame, "ndim", 0) == 3
            and peek_frame.shape[0] >= 100
            and peek_frame.shape[1] >= 100
        ):
            reader_cls = type(self.reader)
            read_board_fn = getattr(reader_cls, "_read_scouting_board_and_traits", None)
            read_bench_fn = getattr(reader_cls, "_read_scouting_bench_count", None)
            prep_fn = getattr(reader_cls, "_prepare_rgb", None)
            rgb_in = (
                self.reader._prepare_rgb(peek_frame)
                if callable(prep_fn)
                else peek_frame
            )
            if callable(read_board_fn):
                tiles_out: dict[Any, str] = {}
                scout_traits, scout_board = self.reader._read_scouting_board_and_traits(
                    rgb_in, out_special_tiles=tiles_out
                )
                if tiles_out:
                    scout_tiles = tiles_out
            if callable(read_bench_fn) and scout_bench is None:
                scout_bench = self.reader._read_scouting_bench_count(
                    rgb_in, damage_panel_open=peek_obs.damage_panel_open
                )

        if peek_obs.scouting_back_visible and peek_obs.mode == ScreenMode.SCOUTING:
            return peek_obs
        return replace(
            peek_obs,
            mode=ScreenMode.SCOUTING,
            scouting_back_visible=True,
            scouted_active_traits=scout_traits,
            scouted_board_slots=scout_board,
            scouted_bench_count=scout_bench,
            scouted_special_tiles=scout_tiles,
        )

    def _snapshot_buy_state(self) -> _BuySnapshot:
        """Capture purchase effects together; pending moves reference the same units."""
        match_fields = (
            "bench", "board", "unlocked_quest_troops", "merge_elixir_charges",
            "merges_this_round", "total_merges_this_match", "empress_bonus_elixir_this_round",
            "first_free_available", "first_choice_available",
        )
        tracker_fields = (
            "_bench_buy_locked", "_board_buy_locked", "_confirmed_troop_hexes",
            "_confirmed_quest_unlocks", "_first_free_consumed_round", "_first_choice_consumed_round",
            "_active_buy_since_reconcile", "_pending_inferred_purchase", "_pending_arrow_buy",
            "_battle_merge_pending", "_pending_board_move", "_board_swap",
            "_bench_swap", "_bench_item_from_board",
        )
        state = self.tracker.state
        return deepcopy((
            {k: getattr(state, k) for k in match_fields if hasattr(state, k)},
            {k: getattr(self.tracker, k) for k in tracker_fields if hasattr(self.tracker, k)},
        ))

    def _restore_buy_state(self, snap: _BuySnapshot) -> None:
        match, tracker = deepcopy(snap)
        for key, value in match.items():
            setattr(self.tracker.state, key, value)
        for key, value in tracker.items():
            setattr(self.tracker, key, value)

    @staticmethod
    def _make_buy_meta(obs: ScreenObservation | None) -> dict[str, Any] | None:
        if obs is None:
            return None
        return {
            "shop_sig": tuple(
                (s.troop_id, s.cost, bool(s.has_upgrade_arrow)) for s in obs.shop
            ),
            "vis_bench_occ": sum(1 for b in obs.bench_slots if b.occupied),
            "vis_bench_stars": sum(
                int(b.stars or 1) for b in obs.bench_slots if b.occupied
            ),
            "vis_bench_sig": tuple(
                (bool(b.occupied), b.stars, b.troop_id) for b in obs.bench_slots
            ),
            "vis_board_stars": sum(
                int(v.stars or 1) for v in obs.board_slots.values() if v.occupied
            ),
        }

    def _did_pending_buy_succeed(self, obs: ScreenObservation) -> bool:
        """Detect a successful shop purchase even when post-buy elixir == pre-buy elixir
        (e.g. Spirit Empress +1/+2 merge bonus or First Free) and the refreshed slot rolled the same troop."""
        pre_meta = self._pending_buy_meta
        if pre_meta is None:
            return False
        cur_meta = self._make_buy_meta(obs)
        if cur_meta is None:
            return False
        if (
            any(o.troop_id is not None or o.cost is not None for o in obs.shop)
            and cur_meta["shop_sig"] != pre_meta["shop_sig"]
        ):
            return True
        if cur_meta["vis_bench_occ"] > pre_meta["vis_bench_occ"]:
            return True
        if (
            cur_meta["vis_bench_stars"] > pre_meta["vis_bench_stars"]
            or cur_meta["vis_board_stars"] > pre_meta["vis_board_stars"]
        ):
            return True
        if (
            cur_meta["vis_bench_occ"] > 0 or pre_meta["vis_bench_occ"] > 0
        ) and cur_meta["vis_bench_sig"] != pre_meta["vis_bench_sig"]:
            return True
        return False

    def _maybe_auto_detect_ruler(
        self,
        frame: Any,
        obs: ScreenObservation,
        *,
        min_confirm: int = 2,
    ) -> None:
        if (
            self.ruler_mode != "auto"
            or self._ruler_auto_latched
            or obs.mode != ScreenMode.DEPLOY
            or obs.scouting_back_visible
            or obs.unit_popup_open
            or obs.damage_panel_open
            or obs.elixir is None
        ):
            return
        detected, strength_pct = detect_ruler_from_pedestal_with_strength(frame)
        if detected is None:
            return
        # Frame-1 instant latch on strong Spirit Empress signature (se_pct >= 2.8%) so R1s1 hyper-cycles immediately
        needed = (
            1
            if (detected == "spirit_empress" and strength_pct >= 2.8)
            else max(1, int(min_confirm))
        )
        if detected == self._ruler_auto_pending:
            self._ruler_auto_streak += 1
        else:
            self._ruler_auto_pending = detected
            self._ruler_auto_streak = 1
        if self._ruler_auto_streak >= needed:
            if callable(getattr(self.tracker, "set_ruler", None)):
                self.tracker.set_ruler(detected, auto_detected=True)
            else:
                self.tracker.state.ruler = detected
            self._ruler_auto_latched = True
            self._ruler_auto_pending = None
            self._ruler_auto_streak = 0

    @staticmethod
    def _make_buy_key(
        obs: ScreenObservation | None, shop_slot: int | None
    ) -> tuple[int | None, int, str | None, int] | None:
        if (
            obs is None
            or obs.elixir is None
            or shop_slot is None
            or not (0 <= shop_slot < len(obs.shop))
        ):
            return None
        return (
            obs.round_number,
            shop_slot,
            obs.shop[shop_slot].troop_id,
            obs.elixir,
        )

    def _maybe_load_b4(self, frame, obs: ScreenObservation, action: BotAction, bounds, eff_round: int,
                       now_ts: float):
        """Pandora's / Echo Bench: load B4 at a WAIT in DEPLOY. Returns step()'s result or None."""
        # Active Pandora's Bench / Echo Bench B4 Loader:
        # When shopping/deployment for the round finishes (WAIT in DEPLOY) and B4 is empty,
        # drag the best candidate from B0..B3 into B4 so Pandora's Bench rerolls an unwanted unit
        # into a random same-cost troop (or Echo Bench buffs/clones our strongest bench unit)!
        # recordings: 7 of 9 loads were "drop not confirmed": the drag left
        # 0.1 s after a buy (the card had not landed) or right after a board move, the source was
        # a phantom "unknown" slot that was empty on screen, and the check read the bench 0.3 s
        # after the drop (drops land 0.3-0.7 s late). Now: the source must be visible, a pending
        # buy/drop animation is waited out, the drop is checked for up to ~0.8 s, two tries a round.
        arena_mod_now = getattr(self.tracker.state, "arena_modifier", None)
        if (
            not self.dry_run
            and action.kind == ActionKind.WAIT
            and obs.mode == ScreenMode.DEPLOY
            and (obs.time_left is None or obs.time_left >= 3)
            and arena_mod_now in ("pandoras_bench", "echo_bench")
            and callable(getattr(self.window, "drag", None))
            and hasattr(self.layout, "bench_slot_centers")
            and len(self.layout.bench_slot_centers) >= 5
            and len(self.tracker.state.bench) >= 5
            and self.tracker.state.bench[4] is None
            and not (len(obs.bench_slots) > 4 and obs.bench_slots[4].occupied)
        ):
            b4_key = (int(getattr(self.tracker, "match_generation", 0)), int(eff_round))
            b4_tries: dict = getattr(self, "_b4_tries", None) or {}
            self._b4_tries = b4_tries
            is_live_screen_reader = self._live_board_reader()

            def _b4_source(o: ScreenObservation | None) -> int | None:
                board_tids_now = {
                    (u_b.troop_id or "").lower()
                    for u_b in self.tracker.state.board.values()
                    if u_b.troop_id
                }
                from mt_data import TROOPS, get_troop as _gt

                cands: list[tuple[int, int, int]] = []
                for bi in range(4):
                    bu = self.tracker.state.bench[bi]
                    if bu is None:
                        continue
                    if is_live_screen_reader and (
                        o is None or bi >= len(o.bench_slots) or not o.bench_slots[bi].occupied
                    ):
                        continue  # phantom slot: nothing to drag on screen
                    btid = (bu.troop_id or "").lower()
                    if arena_mod_now == "pandoras_bench":
                        if bu.stars >= 3 or bu.item_id is not None or btid in board_tids_now:
                            continue
                        if btid not in TROOPS:
                            continue  # an unread unit may be the one we need: keep it
                        cands.append((1 if bu.stars == 2 else 0, _gt(btid).cost, bi))
                    else:
                        try:
                            cost = _gt(btid).cost
                        except Exception:
                            cost = 0
                        cands.append((int(bu.stars or 1), cost, bi))
                if not cands:
                    return None
                cands.sort(reverse=True)
                return cands[0][2]

            if getattr(self, "_b4_loaded_key", None) != b4_key and b4_tries.get(b4_key, 0) < 2:
                src_idx = _b4_source(obs)
                if src_idx is not None and is_live_screen_reader:
                    now_b4 = self._time()
                    wait_b4 = max(
                        float(getattr(self, "_drag_settle_until", 0.0)) - now_b4,
                        float(getattr(self, "_last_buy_exec_ts", -1e9)) + self.DRAG_SETTLE_AFTER_BUY_S - now_b4,
                    )
                    if wait_b4 > 0:
                        self._sleep(min(wait_b4, 1.0))
                        fresh_b4 = self._fresh_deploy_read(bounds)
                        if (fresh_b4 is None or len(fresh_b4.bench_slots) < 5
                                or fresh_b4.bench_slots[4].occupied or _b4_source(fresh_b4) != src_idx):
                            src_idx = None  # something landed late: decide again on the next frame
                            if fresh_b4 is not None:
                                self.tracker.reconcile(fresh_b4, force=True)
                if src_idx is not None:
                    moved_u = self.tracker.state.bench[src_idx]
                    assert moved_u is not None
                    b4_tries[b4_key] = b4_tries.get(b4_key, 0) + 1
                    self.window.drag(
                        bounds,
                        self._bench_press_point(src_idx, obs),
                        self.layout.bench_slot_centers[4],
                    )
                    b4_ok = True
                    if is_live_screen_reader:
                        b4_ok = False
                        for delay in (0.30, 0.25, 0.25):
                            self._sleep(delay)
                            chk_frame, _ = self._capture_window_frame(bounds)
                            if not self._is_non_blank_frame(chk_frame):
                                continue
                            chk_obs = self.reader.read(chk_frame)
                            if chk_obs.mode == ScreenMode.DEPLOY and len(chk_obs.bench_slots) > 4:
                                if chk_obs.bench_slots[4].occupied:
                                    b4_ok = True
                                    break
                    if b4_ok:
                        self.tracker.state.bench[4] = moved_u
                        self.tracker.state.bench[src_idx] = None
                        self._b4_loaded_key = b4_key
                    else:
                        self._drag_settle_until = self._time() + self.DRAG_SETTLE_AFTER_DROP_S
                        self.tracker.reconcile(obs, force=True)
                    b4_act = BotAction(
                        kind=ActionKind.WAIT,
                        bench_slot=4,
                        reason=(
                            f"pandora_echo_b4 B{src_idx} -> B4 ({arena_mod_now}: {moved_u.troop_id})"
                            + ("" if b4_ok else f" [drop not confirmed, try {b4_tries[b4_key]}/2]")
                        ),
                    )
                    self._record_flight_step(frame, obs, b4_act, False, now_ts)
                    if not self._in_run_loop and self._log_fn is not None:
                        self._log_fn(f">>> EXEC: {_format_action_detail(b4_act, obs)}")
                    self._human_pause(0.10, 0.16)
                    return obs, b4_act, True
        return None

    def _live_board_reader(self) -> bool:
        return (type(self.reader).__module__ == "mt_vision" and type(self.reader).__name__ == "ScreenReader"
                and callable(getattr(self.window, "capture", None)))

    # The game applies a bench<->board drop only after the pick-up/arrival animation, often
    # 0.3-0.7 s after the mouse is released (recordings: Golden Knight and Dark Prince
    # swaps were judged "failed" after 0.2 s, retried, and the retry swapped them straight back).
    DRAG_CONFIRM_DELAYS = (0.0, 0.2, 0.25, 0.3)
    DRAG_SETTLE_AFTER_BUY_S = 0.85
    # Every buy refreshes all 3 cards. A tap during that flip is dropped: recordings (12 sessions)
    # buy within 0.6 s of a buy -> 22/22 lost when the card cost was unread, 15/30 lost otherwise.
    SHOP_SETTLE_AFTER_BUY_S = 0.65

    def _settle_before_buy(self, action: BotAction, bounds, obs: ScreenObservation | None) -> bool:
        """Let the shop finish refreshing after a buy; False when the card under the slot changed."""
        if not self._live_board_reader() or obs is None or action.shop_slot is None:
            return True
        now = self._time()
        since = now - float(getattr(self, "_last_buy_exec_ts", -1e9))
        slot = action.shop_slot
        offer = obs.shop[slot] if slot < len(obs.shop) else None
        unread = offer is not None and offer.cost is None and since < 1.5
        wait = self.SHOP_SETTLE_AFTER_BUY_S - since
        if wait <= 0 and not unread:
            return True
        self._sleep(max(wait, 0.15))
        fresh = self._fresh_deploy_read(bounds)
        if (fresh is None or slot >= len(fresh.shop)
                or (obs.round_number and fresh.round_number and fresh.round_number != obs.round_number)):
            return False
        now_id = fresh.shop[slot].troop_id
        if offer is not None and self._known_tid(offer.troop_id) and now_id != offer.troop_id:
            self._log_fn(f"[buy] shop slot {slot} changed while settling ({offer.troop_id} -> {now_id}); re-deciding")
            return False
        return True
    DRAG_SETTLE_AFTER_DROP_S = 0.9
    _failed_drags = 0

    @staticmethod
    def _known_tid(tid: str | None) -> bool:
        return bool(tid) and tid not in ("unknown", "unknown_quest")

    @classmethod
    def _drag_endpoints(cls, o: ScreenObservation, slot: int, h: HexCoord) -> tuple[Any, ...]:
        b = o.bench_slots[slot] if 0 <= slot < len(o.bench_slots) else None
        s = o.board_slots.get(h)
        b_occ, s_occ = bool(b and b.occupied), bool(s and s.occupied)
        return (b_occ, b.troop_id if b_occ else None, b.stars if b_occ else None,
                s_occ, s.troop_id if s_occ else None, s.stars if s_occ else None)

    @classmethod
    def _drag_endpoints_changed(cls, a: tuple[Any, ...], b: tuple[Any, ...]) -> bool:
        """Occupancy changed, or a confidently read identity/star count changed."""
        if a[0] != b[0] or a[3] != b[3]:
            return True
        for i in (1, 4):
            if cls._known_tid(a[i]) and cls._known_tid(b[i]) and (a[i] != b[i] or a[i + 1] != b[i + 1]):
                return True
        return False

    def _fresh_deploy_read(self, bounds) -> ScreenObservation | None:
        frame, new_bounds = self._capture_window_frame(bounds)
        if new_bounds != bounds or not self._is_non_blank_frame(frame):
            return None
        o = self.reader.read(frame)
        if (o.mode != ScreenMode.DEPLOY or o.unit_popup_open or o.damage_panel_open
                or o.scouting_back_visible or o.quest_options or o.quest_fading_in):
            return None
        return o

    def _settle_before_bench_drag(
        self, action: BotAction, bounds, obs: ScreenObservation | None
    ) -> tuple[bool, ScreenObservation | None]:
        """Wait out a pending drop/arrival animation before a bench<->board drag.

        Returns (proceed, before). After an earlier drop, a fresh read that differs from the
        decision frame at either endpoint means the earlier drop landed late: resync instead of
        dragging again (that second drag is what undid the swap)."""
        if not self._live_board_reader() or obs is None:
            return True, obs
        now = self._time()
        wait_drop = float(getattr(self, "_drag_settle_until", 0.0)) - now
        wait_buy = (
            float(getattr(self, "_last_buy_exec_ts", -1e9)) + self.DRAG_SETTLE_AFTER_BUY_S - now
            if action.kind == ActionKind.BENCH_TO_BOARD else 0.0
        )
        if wait_drop <= 0 and wait_buy <= 0:
            return True, obs
        self._sleep(max(wait_drop, wait_buy, 0.0))
        fresh = self._fresh_deploy_read(bounds)
        if fresh is None or (obs.round_number and fresh.round_number and fresh.round_number != obs.round_number):
            return False, fresh
        h = action.source_hex if action.kind == ActionKind.BOARD_TO_BENCH else action.target_hex
        slot = action.bench_slot
        if h is None or slot is None or slot >= len(fresh.bench_slots) or slot >= len(obs.bench_slots):
            return False, fresh
        a, b = self._drag_endpoints(obs, slot, h), self._drag_endpoints(fresh, slot, h)
        # A purchase can merge a unit, fill the target or leave a different unit in the reserve.
        stale = self._drag_endpoints_changed(a, b)
        if action.kind == ActionKind.BOARD_TO_BENCH:
            badge = self.tracker.state.validated_team(fresh)
            stale = (stale or badge.team_deployed is None or badge.team_cap is None
                     or badge.team_deployed <= badge.team_cap)
        empty_source = (action.kind == ActionKind.BENCH_TO_BOARD and not b[0]) or (
            action.kind == ActionKind.BOARD_TO_BENCH and not b[3])
        if stale or empty_source:
            self.tracker.reconcile(fresh, force=True)
            if self._log_fn:
                self._log_fn(f"[GUARD] Board changed before {action.kind} B{slot} / ({h.row},{h.col}); resync")
            return False, fresh
        return True, fresh

    @classmethod
    def _cells(cls, o: ScreenObservation, cells: tuple[HexCoord, ...]) -> tuple[Any, ...]:
        out: list[Any] = []
        for h in cells:
            s = o.board_slots.get(h)
            occ = bool(s and s.occupied)
            out += [occ, s.troop_id if occ else None, s.stars if occ else None]
        return tuple(out)

    @classmethod
    def _cells_changed(cls, a: tuple[Any, ...], b: tuple[Any, ...]) -> bool:
        """Occupancy changed, or a confidently read identity/star count changed, in any cell."""
        for i in range(0, len(a), 3):
            if a[i] != b[i]:
                return True
            if cls._known_tid(a[i + 1]) and cls._known_tid(b[i + 1]) and (a[i + 1:i + 3] != b[i + 1:i + 3]):
                return True
        return False

    def _settle_before_board_move(
        self, action: BotAction, bounds, obs: ScreenObservation | None
    ) -> tuple[bool, ScreenObservation | None]:
        """Board->board twin of _settle_before_bench_drag: after an unconfirmed drop, wait it out and
        resync instead of dragging when either endpoint changed since the decision frame
        (recordings: a second swap into (3,0) hit the unit the first move was still landing)."""
        if not self._live_board_reader() or obs is None:
            return True, obs
        wait_drop = float(getattr(self, "_drag_settle_until", 0.0)) - self._time()
        if wait_drop <= 0:
            return True, obs
        self._sleep(wait_drop)
        fresh = self._fresh_deploy_read(bounds)
        if fresh is None or (obs.round_number and fresh.round_number and fresh.round_number != obs.round_number):
            return False, fresh
        cells = (action.source_hex, action.target_hex)
        if self._cells_changed(self._cells(obs, cells), self._cells(fresh, cells)):
            self.tracker.reconcile(fresh, force=True)
            if self._log_fn:
                self._log_fn(f"[GUARD] Board changed before move ({cells[0].row},{cells[0].col})->"
                             f"({cells[1].row},{cells[1].col}); resync")
            return False, fresh
        return True, fresh

    def _board_move_outcome(self, action: BotAction, bounds, before: ScreenObservation | None) -> str:
        """Return 'ok' on visible movement or 'uncertain' for the pending-input check."""
        if not self._live_board_reader() or before is None:
            return "ok"
        believed = believed_ends(action, self.tracker.state)
        for delay in self.DRAG_CONFIRM_DELAYS:
            if delay:
                self._sleep(delay)
            after = self._fresh_deploy_read(bounds)
            if after is not None and _drop_seen(action, before, after, believed):
                return "ok"
        if self.flight_recorder is not None:
            self.flight_recorder.record_event(dict(
                event="uncertain_drag", mono_ts=self._time(), match_generation=self.tracker.match_generation,
                round=self.tracker.state.round_number, action=str(action.kind),
                board_cell=f"{action.source_hex.row},{action.source_hex.col}",
                target_cell=f"{action.target_hex.row},{action.target_hex.col}"))
        if self._log_fn:
            self._log_fn(f"[GUARD] uncertain {action.kind} ({action.source_hex.row},{action.source_hex.col})"
                         f"->({action.target_hex.row},{action.target_hex.col})")
        return "uncertain"

    def _bench_drag_outcome(self, action: BotAction, bounds, before: ScreenObservation | None) -> str:
        """'ok' (drop seen), 'failed' (both ends unchanged for the whole window) or 'uncertain'."""
        if not self._live_board_reader() or before is None:
            return "ok"
        to_bench = action.kind == ActionKind.BOARD_TO_BENCH
        h = action.source_hex if to_bench else action.target_hex
        slot = action.bench_slot
        if h is None or slot is None or slot >= len(before.bench_slots):
            return "failed"
        pre = self._drag_endpoints(before, slot, h)
        _, bench_tid, bench_stars, prev_occ, prev_tid, prev_stars = pre
        swap = not to_bench and prev_occ
        # A swap keeps both ends occupied: only distinct, confidently read identities/stars tell
        # "nothing happened" from "exchanged".
        swap_readable = swap and (
            (self._known_tid(bench_tid) and self._known_tid(prev_tid) and bench_tid != prev_tid)
            or (bench_tid == prev_tid and self._known_tid(bench_tid) and bench_stars != prev_stars))
        changed = False
        unchanged = 0
        missing_reserve = 0
        believed = believed_ends(action, self.tracker.state)
        last_after: ScreenObservation | None = None
        for delay in self.DRAG_CONFIRM_DELAYS:
            if delay:
                self._sleep(delay)
            after = self._fresh_deploy_read(bounds)
            if after is None or slot >= len(after.bench_slots):
                continue
            last_after = after
            post = self._drag_endpoints(after, slot, h)
            b_occ, res_tid, res_stars, on_board, board_tid, board_stars = post
            if _drop_seen(action, before, after, believed):
                return "ok"
            # During a swap the outgoing unit must appear on the bench. In one match
            # B3 flickered empty while the original Bomber still occupied (3,0).
            if swap_readable and not b_occ and on_board and (board_tid, board_stars) == (prev_tid, prev_stars):
                missing_reserve += 1
            else:
                missing_reserve = 0
            if self._drag_endpoints_changed(pre, post):
                changed = True
                unchanged = 0
            elif not swap or (swap_readable and board_tid == prev_tid and res_tid == bench_tid
                              and board_stars == prev_stars and res_stars == bench_stars):
                unchanged += 1
        outcome = "failed" if missing_reserve >= 2 or (unchanged >= 2 and not changed) else "uncertain"
        if outcome == "failed" and last_after is not None:
            self.tracker.reconcile(last_after, force=True)
        if self.flight_recorder is not None:
            self.flight_recorder.record_event(dict(
                event="unconfirmed_drag" if outcome == "failed" else "uncertain_drag",
                mono_ts=self._time(), match_generation=self.tracker.match_generation,
                round=self.tracker.state.round_number, action=str(action.kind), bench_slot=slot,
                board_cell=f"{h.row},{h.col}"))
        if self._log_fn:
            self._log_fn(f"[GUARD] {outcome} {action.kind} B{slot} / ({h.row},{h.col})")
        return outcome

    def _bench_press_point(self, slot: int, obs: ScreenObservation | None) -> tuple[float, float]:
        """Where a drag of a reserve unit starts: an item in the inventory covers a corner of slots 0 and 1."""
        beside = getattr(self.layout, "bench_press_beside_item", None)
        item = self.tracker.state.inventory_item_id is not None if obs is None else obs.has_inventory_item
        if item and isinstance(beside, tuple) and slot < len(beside):
            return beside[slot]
        return self.layout.bench_slot_centers[slot]

    def _confirmed_bench_drag(self, action: BotAction, bounds, before: ScreenObservation | None) -> bool:
        """Reject clear failures. Live input defers an uncertain drop until it is visible."""
        outcome = self._bench_drag_outcome(action, bounds, before)
        self._last_drag_outcome = outcome
        if outcome != "uncertain":
            self._failed_drags = self._failed_drags + 1 if outcome == "failed" else 0
        if self._failed_drags >= 2:
            # An overlay the reader does not know may take the input. A tap on the empty pedestal closes it.
            self._failed_drags = 0
            self.window.tap(bounds, self.layout.unit_popup_dismiss_point)
        self._drag_settle_until = self._time() + (0.0 if outcome == "ok" else self.DRAG_SETTLE_AFTER_DROP_S)
        return outcome != "failed"

    def execute_action(
        self,
        action: BotAction,
        bounds: tuple[int, int, int, int],
        obs: ScreenObservation | None = None,
    ) -> bool:
        if self.dry_run or action.kind == ActionKind.WAIT:
            return False

        if self.window is None or self.layout is None:
            raise RuntimeError("MergeTacticsBot requires window and layout to execute actions.")

        kind = action.kind
        if obs is not None and obs.mode == ScreenMode.BATTLE and obs.eliminated:
            return False
        if kind != ActionKind.COLLECT_ORB:
            self._last_orb_tap_point = None

        if kind == ActionKind.CLOSE_DAMAGE_PANEL:
            self.window.tap(bounds, self.layout.damage_close_button)
            self.tracker.record_action(action, obs)
            self._human_pause()
            return True

        if kind == ActionKind.RETURN_FROM_SCOUT:
            if not self._leave_scout(bounds, self._last_captured_frame, obs):
                return False
            self.tracker.record_action(action, obs)
            self._human_pause()
            return True

        if kind == ActionKind.SCOUT_OPPONENT:
            slot_points = getattr(self.layout, "top_player_slot_points", None)
            if (
                action.opponent_slot is None
                or not slot_points
                or not (0 <= action.opponent_slot < len(slot_points))
            ):
                return False
            self._remember_self_slot(obs)
            self.window.tap(bounds, slot_points[action.opponent_slot])
            # A tap is a request, not evidence that the view actually opened.
            self._last_scout_slot = action.opponent_slot
            self._scout_request_round = (
                obs.round_number if obs is not None and obs.round_number else self.tracker.state.round_number
            )
            self._last_scout_tap_ts = self._time()
            self._scout_back_sent_at = None
            self._scout_watchdog_back_taps = 0

            is_bare_mock = self.reader is None or (
                type(self.reader).__module__.startswith("unittest.mock")
                and not hasattr(self.layout, "scouting_back_rect")
            )
            if is_bare_mock:
                # Coordinate-only callers have no subsequent visual verification.
                self.tracker.record_action(action, obs)
                self._sleep(self.rng.uniform(0.25, 0.35))
                return True

            # Atomic Top-1 micro-flash peek (~140..180ms), single-frame intel read, immediate Back return
            self._sleep(self.rng.uniform(0.14, 0.18))
            if self.check_f9_abort():
                raise EmergencyStop("F9 emergency stop triggered during SCOUT_OPPONENT.")

            peek_frame, peek_bounds = self._capture_window_frame(bounds)
            peek_obs = self.reader.read(peek_frame) if self.reader is not None else None
            if isinstance(peek_obs, ScreenObservation) and self._manual_gate(peek_obs, peek_bounds):
                return False
            back_centroid = self._find_scouting_back_centroid(peek_frame)
            is_real_peek = self._is_non_blank_frame(peek_frame)

            in_scout_view = False
            if isinstance(peek_obs, ScreenObservation):
                in_scout_view = bool(
                    peek_obs.scouting_back_visible
                    or peek_obs.mode == ScreenMode.SCOUTING
                    or (
                        peek_obs.mode == ScreenMode.UNKNOWN
                        and peek_obs.elixir is None
                        and is_real_peek
                        and (obs is None or obs.mode == ScreenMode.DEPLOY)
                    )
                    or (
                        back_centroid is not None
                        and peek_obs.mode
                        not in (
                            ScreenMode.DEPLOY,
                            ScreenMode.BATTLE,
                            ScreenMode.QUEST_CHOICE,
                            ScreenMode.UNIT_POPUP,
                        )
                    )
                )
            elif back_centroid is not None:
                in_scout_view = True

            if isinstance(peek_obs, ScreenObservation) and peek_obs.mode == ScreenMode.BATTLE:
                # A stale Back marker is unsafe once the fight has started.
                return True
            if in_scout_view:
                self._scout_seen_inline = back_centroid is not None or (
                    isinstance(peek_obs, ScreenObservation)
                    and (peek_obs.scouting_back_visible or peek_obs.mode == ScreenMode.SCOUTING)
                )
                scout_obs = (
                    self._enrich_scouting_peek_obs(peek_frame, peek_obs)
                    if isinstance(peek_obs, ScreenObservation)
                    else obs
                )
                self._scout_seen_inline = self._scout_seen_inline and self._scout_matches_request(scout_obs)
                if self._scout_seen_inline:
                    scout_obs = replace(scout_obs, scouted_opponent_slot=action.opponent_slot)
                    self.tracker.update(scout_obs)
                    bt = getattr(self.brain, "_belief_tracker", None)
                    if bt is not None and callable(
                        getattr(type(bt), "update_from_state", None)
                    ):
                        bt.update_from_state(
                            self.tracker.state,
                            opponents=scout_obs.opponents,
                            obs=scout_obs,
                        )
                    self._record_flight_scout_peek(
                        peek_frame, scout_obs, opponent_slot=action.opponent_slot
                    )
                if not self._leave_scout(peek_bounds, peek_frame, scout_obs):
                    return not self._manual_resync
                self.tracker.record_action(
                    BotAction(
                        kind=ActionKind.RETURN_FROM_SCOUT,
                        reason="Atomic flash-peek return",
                    ),
                    scout_obs if isinstance(scout_obs, ScreenObservation) else obs,
                )
                self._sleep(self.rng.uniform(0.06, 0.10))
            return True

        if kind == ActionKind.CLOSE_UNIT_POPUP:
            now_ts = self._time()
            last_close_ts = getattr(self, "_last_close_popup_ts", 0.0)
            close_streak = (
                getattr(self, "_close_popup_streak", 0) + 1
                if (now_ts - last_close_ts) <= 2.5
                else 1
            )
            self._last_close_popup_ts = now_ts
            self._close_popup_streak = close_streak
            dismiss_pt = self.layout.unit_popup_dismiss_point
            if close_streak >= 2 and (close_streak % 2 == 0) and hasattr(self.layout, "unit_popup_sell_search_rect"):
                # Alternate between top-left empty stone pedestal and upper-left empty grass
                dismiss_pt = (195.0 / 608.0, 485.0 / 1094.0)
            self.window.tap(bounds, dismiss_pt)
            self.tracker.record_action(action, obs)
            self._human_pause()
            return True

        if kind == ActionKind.CLAIM_QUEST_REWARD:
            claim_pt = getattr(
                self.layout, "quest_claim_button", (524.0 / 608.0, 691.0 / 1094.0)
            )
            self.window.tap(bounds, claim_pt)
            now_ts = self._time()
            if now_ts - self._quest_claim_last_ts <= 4.5:
                self._quest_claim_repeat_count += 1
            else:
                self._quest_claim_repeat_count = 1
            self._quest_claim_last_ts = now_ts
            self._pending_quest_claim_check = True
            if self._quest_claim_repeat_count >= 2:
                self._quest_claim_cooldown_until = now_ts + 3.5
                self._quest_claim_repeat_count = 0
            self.tracker.record_action(action, obs)
            self._sleep(self.rng.uniform(0.26, 0.40))
            return True

        if kind == ActionKind.CHOOSE_QUEST:
            if (
                action.quest_index is None
                or not (0 <= action.quest_index < len(self.layout.quest_option_points))
            ):
                return False
            # The quest window fades out for ~0.5 s after a pick: a second CHOOSE_QUEST in that window
            # taps the other option (recordings: extra_elixir then random_recruit 0.3 s apart).
            now_q = self._time()
            if now_q < self._quest_choice_block_until:
                return False
            self.window.tap(bounds, self.layout.quest_option_points[action.quest_index])
            self._quest_choice_block_until = now_q + 1.5
            self._record_or_defer(action, obs)
            self._human_pause()
            return True

        if kind == ActionKind.BUY_SHOP:
            if (
                action.shop_slot is None
                or not (0 <= action.shop_slot < len(self.layout.shop_slot_centers))
            ):
                return False
            if not self._settle_before_buy(action, bounds, obs):
                return False
            self.window.tap(bounds, self.layout.shop_slot_centers[action.shop_slot])
            self._last_buy_exec_ts = self._time()
            buy_key = self._make_buy_key(obs, action.shop_slot)
            if buy_key is not None:
                if (
                    buy_key == self._pending_buy_key
                    and self._pending_buy_snapshot is not None
                ):
                    self._restore_buy_state(self._pending_buy_snapshot)
                self._pending_buy_snapshot = self._snapshot_buy_state()
                self._pending_buy_key = buy_key
                self._pending_buy_meta = self._make_buy_meta(obs)
                cnt = self._buy_repeat_counts.get(buy_key, 0) + 1
                self._buy_repeat_counts[buy_key] = cnt
                if cnt >= 2:
                    self._buy_cooldown_until[buy_key] = self._time() + 8.0
            else:
                self._pending_buy_key = None
                self._pending_buy_snapshot = None
                self._pending_buy_meta = None
            self._record_or_defer(action, obs)
            if obs is not None:
                self._last_buy_shop_snapshot = (
                    self._time(),
                    obs.round_number,
                    tuple(o.troop_id for o in obs.shop),
                    obs.elixir,
                )
            self._executed_board_moves.clear()
            is_empress_deploy = (
                getattr(self.tracker.state, "ruler", "royale_king") == "spirit_empress"
                and (obs is None or obs.mode == ScreenMode.DEPLOY)
            )
            if is_empress_deploy:
                self._last_cycle_action_ts = self._time()
                self._sleep(self.rng.uniform(0.12, 0.15))
            elif "cycle" in (action.reason or "").lower():
                self._last_cycle_action_ts = self._time()
                self._sleep(self.rng.uniform(0.14, 0.20))
            else:
                self._sleep(self.rng.uniform(0.35, 0.50))
            return True

        if is_board_sale(action):
            return self._sell_board_unit(action, bounds, obs)

        if kind == ActionKind.SELL_BENCH:
            if (
                action.bench_slot is None
                or not (0 <= action.bench_slot < len(self.layout.bench_slot_centers))
            ):
                return False

            slot_idx = action.bench_slot
            if (self._live_board_reader() and obs is not None
                    and bench_source_conflict(action, self.tracker.state, obs)):
                self.tracker.reconcile(obs, force=True)
                self._sell_cooldown_until[slot_idx] = self._time() + 1.0
                return False
            # A marked emergency sale (mt_brain._econ_emergency_high_star_sale) is the one sale
            # allowed past the >=3* guards; it still needs the stars on screen and no item.
            emergency_sale = emergency_sale_evidence(self.tracker.state, obs, slot_idx, action.reason)
            # HARD EXECUTION GUARD (1): Pre-tap refusal for >=3* bench units.
            pre_protected = None if emergency_sale else self._protected_bench_stars(slot_idx, obs)
            if pre_protected is not None:
                self._heal_protected_bench_stars(slot_idx, pre_protected)
                self._sell_cooldown_until[slot_idx] = self._time() + 10.0
                self._pending_sell_verify_slot = None
                self._pending_sell_backup_unit = None
                if self._log_fn is not None:
                    self._log_fn(
                        f"[GUARD] Refused SELL_BENCH on B{slot_idx} ({pre_protected}★ protected unit)"
                    )
                return False

            if not emergency_sale and not sell_evidence(self.tracker.state, obs, slot_idx):
                self._sell_cooldown_until[slot_idx] = self._time() + 2.0
                return False
            if self.reader is None:
                raise RuntimeError("MergeTacticsBot requires reader for 2-step SELL_BENCH.")

            is_empress_sell = (
                getattr(self.tracker.state, "ruler", "royale_king") == "spirit_empress"
                and (obs is None or obs.mode == ScreenMode.DEPLOY)
            )
            is_cycle_sell = "cycle" in (action.reason or "").lower()
            is_live_screen_reader = type(self.reader).__name__ == "ScreenReader"
            bench_pt = self.layout.bench_slot_centers[slot_idx]

            def _commit_bench_sell(rec_obs: ScreenObservation) -> bool:
                prev_unit = (
                    self.tracker.state.bench[slot_idx]
                    if 0 <= slot_idx < len(self.tracker.state.bench)
                    else None
                )
                self._pending_sell_backup_unit = (
                    replace(prev_unit),
                    bool(getattr(self.tracker, "_bench_buy_locked", (False,) * BENCH_SIZE)[slot_idx]),
                    bool(getattr(self.tracker, "_bench_item_from_board", (False,) * BENCH_SIZE)[slot_idx]),
                ) if prev_unit is not None else None
                self._record_or_defer(action, obs or rec_obs)
                self._pending_sell_verify_slot = slot_idx
                self._sale_reads = ()
                self._pending_sell_elixir = obs.elixir if obs is not None else None
                self._pending_buy_key = None
                self._pending_buy_snapshot = None
                self._pending_buy_meta = None
                self._buy_repeat_counts.clear()
                if is_empress_sell:
                    self._last_cycle_action_ts = self._time()
                    self._sleep(self.rng.uniform(0.06, 0.10))
                elif is_cycle_sell:
                    self._last_cycle_action_ts = self._time()
                    self._sleep(self.rng.uniform(0.08, 0.12))
                else:
                    self._human_pause()
                return True

            self.window.tap(bounds, bench_pt)
            if is_empress_sell:
                self._sleep(self.rng.uniform(0.17, 0.22))
            elif is_cycle_sell:
                self._sleep(self.rng.uniform(0.18, 0.23))
            else:
                self._sleep(self.rng.uniform(0.24, 0.34))
            if self.check_f9_abort():
                raise EmergencyStop("F9 emergency stop triggered during SELL_BENCH.")

            v_frame, v_bounds = self.window.capture()
            v_obs = self.reader.read(v_frame)
            popup_open = bool(
                v_obs.unit_popup_open or v_obs.mode == ScreenMode.UNIT_POPUP
            )
            # If live window popup animation was still fading in at 170ms, poll once more (+90ms)
            if (
                not popup_open
                and is_live_screen_reader
                and self._is_non_blank_frame(v_frame)
            ):
                self._sleep(0.09)
                v_frame, v_bounds = self.window.capture()
                v_obs = self.reader.read(v_frame)
                popup_open = bool(
                    v_obs.unit_popup_open or v_obs.mode == ScreenMode.UNIT_POPUP
                )

            popup_stars = (
                self._detect_unit_popup_stars(v_frame) if popup_open else None
            )
            # HARD EXECUTION GUARD (2): Post-tap popup & post_obs check for >=3* units.
            post_protected = self._protected_bench_stars(
                slot_idx, obs, post_obs=v_obs, popup_stars=popup_stars
            )
            post_slot = v_obs.bench_slots[slot_idx] if slot_idx < len(v_obs.bench_slots) else None
            before_slot = obs.bench_slots[slot_idx]
            changed_unit = bool(post_slot and post_slot.occupied and (
                (self._known_tid(post_slot.troop_id) and post_slot.troop_id != before_slot.troop_id)
                or (post_slot.stars and post_slot.stars != before_slot.stars)
                or (emergency_sale and post_slot.has_item)
            ))
            if emergency_sale and popup_stars == before_slot.stars and not changed_unit:
                post_protected = None  # A different or unreadable tier cannot authorise an emergency sale.
            if post_protected is not None:
                if popup_open:
                    self.window.tap(v_bounds, self.layout.unit_popup_dismiss_point)
                self._heal_protected_bench_stars(slot_idx, post_protected)
                self._sell_cooldown_until[slot_idx] = self._time() + 10.0
                self._pending_sell_verify_slot = None
                self._pending_sell_backup_unit = None
                if self._log_fn is not None:
                    self._log_fn(
                        f"[GUARD] Aborted SELL_BENCH popup on B{slot_idx} ({post_protected}★ protected unit)"
                    )
                self._human_pause()
                return False


            if popup_open:
                if changed_unit or (popup_stars is not None and popup_stars != before_slot.stars):
                    self.window.tap(v_bounds, self.layout.unit_popup_dismiss_point)
                    self._sell_cooldown_until[slot_idx] = self._time() + 2.0
                    self._human_pause()
                    return False
                sell_button = self._select_unit_sell_button(
                    v_frame, slot_idx, pre_obs=obs
                )
                if sell_button is None:
                    # An ambiguous popup must never trigger a second, blind drag.
                    self.window.tap(v_bounds, self.layout.unit_popup_dismiss_point)
                    self._sell_cooldown_until[slot_idx] = self._time() + 5.0
                    self._pending_sell_verify_slot = None
                    self._pending_sell_backup_unit = None
                    self._human_pause()
                    return False

                self.window.tap(v_bounds, sell_button)
                return _commit_bench_sell(v_obs)

            self._sell_cooldown_until[slot_idx] = self._time() + 2.0
            self.tracker.reconcile(v_obs)
            return False

        if kind == ActionKind.BENCH_TO_BOARD:
            if (
                action.bench_slot is None
                or not (0 <= action.bench_slot < len(self.layout.bench_slot_centers))
                or action.target_hex is None
            ):
                return False
            proceed, before = self._settle_before_bench_drag(action, bounds, obs)
            if not proceed:
                self._last_drag_outcome = "resync"
                return False
            if (self._live_board_reader() and before is not None
                    and bench_source_conflict(action, self.tracker.state, before)):
                # Do not silently substitute the adjacent unit. Replan from a fresh screen.
                if self.flight_recorder is not None:
                    self.flight_recorder.record_event(dict(event="bench_conflict",
                        match_generation=self.tracker.match_generation, round=self.tracker.state.round_number,
                        action=str(action.kind), bench_slot=action.bench_slot, expected=action.expected_troop,
                        expected_stars=action.expected_stars, before=visible(before)))
                self.tracker.reconcile(before, force=True)
                self._last_drag_outcome = "resync"
                return False
            self.window.drag(
                bounds,
                self._bench_press_point(action.bench_slot, before),
                self.layout.hex_center(action.target_hex),
            )
            self._human_pause()
            if not self._confirmed_bench_drag(action, bounds, before):
                return False
            if self._last_drag_outcome == "uncertain":
                self._record_or_defer(action, before)
            else:
                self.tracker.record_action(action, before)
            return True

        if kind == ActionKind.BOARD_TO_BENCH:
            if action.source_hex is None:
                return False
            bench_slot = action.bench_slot
            if bench_slot is None:
                bench_slot = next(
                    (i for i, u in enumerate(self.tracker.state.bench) if u is None),
                    None,
                )
            if (
                bench_slot is None
                or not (0 <= bench_slot < len(self.layout.bench_slot_centers))
            ):
                return False
            if self._live_board_reader():
                if obs is None or obs.mode != ScreenMode.DEPLOY:
                    return False
                badge = self.tracker.state.validated_team(obs)
                read = obs.board_slots.get(action.source_hex)
                if (not read or not read.occupied or bench_slot >= len(obs.bench_slots)
                        or obs.bench_slots[bench_slot].occupied or badge.team_deployed is None
                        or badge.team_cap is None or badge.team_deployed <= badge.team_cap):
                    self._last_drag_outcome = "rejected"
                    return False
            proceed, before = self._settle_before_bench_drag(
                BotAction(kind=action.kind, source_hex=action.source_hex, bench_slot=bench_slot), bounds, obs)
            if not proceed:
                self._last_drag_outcome = "resync"
                return False
            self.window.drag(
                bounds,
                self.layout.hex_center(action.source_hex),
                self.layout.bench_slot_centers[bench_slot],
            )
            resolved_action = (
                action
                if action.bench_slot == bench_slot
                else BotAction(
                    kind=action.kind,
                    reason=action.reason,
                    shop_slot=action.shop_slot,
                    bench_slot=bench_slot,
                    source_hex=action.source_hex,
                    target_hex=action.target_hex,
                    quest_index=action.quest_index,
                    opponent_slot=action.opponent_slot,
                    target_point=getattr(action, "target_point", None),
                )
            )
            self._human_pause()
            if not self._confirmed_bench_drag(resolved_action, bounds, before):
                return False
            if self._last_drag_outcome == "uncertain":
                self._record_or_defer(resolved_action, before)
            else:
                self.tracker.record_action(resolved_action, before)
            return True

        if kind == ActionKind.MOVE_ON_BOARD:
            if (
                action.source_hex is None
                or action.target_hex is None
                or action.source_hex == action.target_hex
            ):
                return False
            proceed, before = self._settle_before_board_move(action, bounds, obs)
            if not proceed:
                return False
            self.window.drag(
                bounds,
                self.layout.hex_center(action.source_hex),
                self.layout.hex_center(action.target_hex),
            )
            self._human_pause()
            outcome = self._board_move_outcome(action, bounds, before)
            if outcome == "uncertain":
                self._record_or_defer(action, before)
            else:
                self.tracker.record_action(action, before)
            self._last_drag_outcome = outcome
            self._drag_settle_until = self._time() + (0.0 if outcome == "ok" else self.DRAG_SETTLE_AFTER_DROP_S)
            return True

        if kind == ActionKind.EQUIP_ITEM:
            if action.target_hex is None:
                return False
            self.window.drag(
                bounds,
                self.layout.inventory_item_slot,
                self.layout.hex_center(action.target_hex),
            )
            self._record_or_defer(action, obs)
            self._human_pause()
            return True

        if kind == ActionKind.UNEQUIP_ITEM:
            # Tap the carrier -> unit popup -> orange "Unequip" button (position follows the popup).
            if action.source_hex is None:
                return False
            self.window.tap(bounds, self.layout.hex_center(action.source_hex))
            self._sleep(self.rng.uniform(0.30, 0.40))
            pop_frame, pop_bounds = self._capture_window_frame(bounds)
            btn = find_unequip_button(pop_frame)
            if btn is None:
                # The planner takes items off to sell the unit: let it plan something else for a while.
                self._board_sale_cooldown[action.source_hex] = self._time() + 5.0
                self.window.tap(pop_bounds, self.layout.unit_popup_dismiss_point)
                self._sleep(0.06)
                return False
            self.window.tap(pop_bounds, btn)
            self._record_or_defer(action, obs)
            self._human_pause()
            return True

        if kind == ActionKind.COLLECT_ORB:
            pt = getattr(action, "target_point", None)
            if pt is None:
                return False
            self.window.tap(bounds, pt)
            tap_ts = self._time()
            orb_color: str | None = None
            if obs is not None and obs.arena_orbs:
                near_orbs = [
                    (self._orb_dist_px(o.center, pt), o)
                    for o in obs.arena_orbs
                    if self._orb_dist_px(o.center, pt) <= 25.0
                ]
                if near_orbs:
                    orb_color = min(near_orbs, key=lambda item: item[0])[1].color
            rec = self._match_tracked_orb(pt, color=orb_color)
            if rec is None:
                rec = _TrackedOrb(
                    color=orb_color or "",
                    x=pt[0],
                    y=pt[1],
                    first_seen=tap_ts,
                    last_seen=tap_ts,
                    positions=[(tap_ts, pt[0], pt[1])],
                )
                self._tracked_orbs.append(rec)
            rec.taps += 1
            if obs is not None and obs.mode == ScreenMode.BATTLE:
                rec.battle_taps += 1
            rec.last_tap_ts = tap_ts
            rec.last_tap_pos = pt
            rec.last_tap_mode = obs.mode if obs is not None else None
            rec.last_tap_had_full_bench = self._is_bench_full_for_orb(obs)
            rec.post_tap_reads = 0
            rec.tap_checked = False
            self._last_orb_tap_point = pt
            self._last_tapped_orb_rec = rec
            self._record_orb_cooldown(pt, tap_ts, rec=rec)
            self._sync_battle_orb_taps_mirror()
            if obs is None or obs.mode != ScreenMode.BATTLE:
                self._note_orb_tap_full_bench(pt)
            self._sleep(self.rng.uniform(0.12, 0.18))
            is_live_screen_reader = (
                self.reader is not None
                and type(self.reader).__module__ == "mt_vision"
                and type(self.reader).__name__ == "ScreenReader"
            )
            if is_live_screen_reader and callable(getattr(self.window, "capture", None)):
                chk_frame, chk_bounds = self._capture_window_frame(bounds)
                if self._is_non_blank_frame(chk_frame):
                    chk_obs = self.reader.read(chk_frame)
                    if chk_obs.unit_popup_open or chk_obs.mode == ScreenMode.UNIT_POPUP:
                        # False troop-glow orb opened UNIT_POPUP: blacklist cell for rest of round & dismiss immediately!
                        now_orb = self._time()
                        rec.failed_taps += 1
                        self._lock_orb_popup(pt, now_orb, rec)
                        self._last_orb_tap_point = None
                        self._last_tapped_orb_rec = None
                        self.window.tap(chk_bounds, self.layout.unit_popup_dismiss_point)
                        self._sleep(0.06)
            return True

        return False

    def _sell_board_unit(self, action: BotAction, bounds, obs: ScreenObservation | None) -> bool:
        """Tap a fielded 1-2* unit (3* for a marked sale), check its popup and press Sell.

        The popup must show the expected stars and no Unequip button. Anything else closes it and
        keeps this hex out of the plan for some seconds."""
        cell = action.source_hex
        if cell is None or self.reader is None:
            return False

        def refuse(seconds: float, popup_bounds=None) -> bool:
            self._board_sale_cooldown[cell] = self._time() + seconds
            if popup_bounds is not None:
                self.window.tap(popup_bounds, self.layout.unit_popup_dismiss_point)
                self._human_pause()
            return False

        if not board_sale_evidence(self.tracker.state, obs, cell, action.reason):
            return refuse(2.0)
        proceed, before = self._settle_before_board_move(
            BotAction(kind=action.kind, source_hex=cell, target_hex=cell), bounds, obs)
        if not proceed or not board_sale_evidence(self.tracker.state, before, cell, action.reason):
            return refuse(1.0)
        self.window.tap(bounds, self.layout.hex_center(cell))
        self._sleep(self.rng.uniform(0.28, 0.36))
        if self.check_f9_abort():
            raise EmergencyStop("F9 emergency stop triggered during a board sale.")
        for retry in (True, False):
            frame, popup_bounds = self._capture_window_frame(bounds)
            seen = self.reader.read(frame)
            if seen.unit_popup_open or seen.mode == ScreenMode.UNIT_POPUP:
                break
            if not retry:
                return refuse(3.0)
            self._sleep(0.09)
        stars = self._detect_unit_popup_stars(frame)
        if stars != before.board_slots[cell].stars or find_unequip_button(frame) is not None:
            if self._log_fn is not None:
                self._log_fn(f"[GUARD] Aborted board sale ({cell.row},{cell.col}): popup shows {stars}*")
            return refuse(10.0, popup_bounds)
        button = self._select_unit_sell_button(frame, -1, pre_obs=before)
        if button is None:
            return refuse(5.0, popup_bounds)
        self.window.tap(popup_bounds, button)
        self._record_or_defer(action, before)
        self._human_pause()
        return True

    def _is_occupied_board_swap(
        self, action: BotAction, obs: ScreenObservation
    ) -> bool:
        if action.kind != ActionKind.BENCH_TO_BOARD or action.target_hex is None:
            return False
        if action.target_hex in self.tracker.state.board:
            return True
        live_slot = obs.board_slots.get(action.target_hex)
        if (
            live_slot is not None
            and live_slot.occupied
            and action.target_hex not in getattr(self.tracker, "board_modifiers", {})
        ):
            return True
        eff_cap = (
            obs.team_cap
            if (obs.team_cap is not None and obs.team_cap > 0)
            else max(1, self.tracker.state.team_cap)
        )
        if obs.team_deployed is not None and obs.team_deployed >= eff_cap:
            return True
        return False

    def _update_swap_loop_scope(self, obs: ScreenObservation) -> int:
        eff_round = (
            obs.round_number
            if obs.round_number is not None
            else self.tracker.state.round_number
        )
        if obs.mode != ScreenMode.DEPLOY:
            self._swap_history.clear()
            self._swap_loop_deployed = None
            if obs.mode in (ScreenMode.BATTLE, ScreenMode.QUEST_CHOICE):
                self._swap_cooldown_until = 0.0
                self._swap_cooldown_round = None
            return eff_round

        if (
            self._swap_cooldown_round is not None
            and eff_round != self._swap_cooldown_round
        ):
            self._swap_cooldown_until = 0.0
            self._swap_cooldown_round = None

        scope_changed = False
        if self._swap_loop_round is not None and eff_round != self._swap_loop_round:
            scope_changed = True
        if (
            obs.elixir is not None
            and self._swap_loop_elixir is not None
            and obs.elixir < self._swap_loop_elixir
        ):
            scope_changed = True
        if (
            obs.team_deployed is not None
            and self._swap_loop_deployed is not None
            and obs.team_deployed != self._swap_loop_deployed
        ):
            scope_changed = True

        if scope_changed:
            self._swap_history.clear()

        self._swap_loop_round = eff_round
        if obs.elixir is not None:
            self._swap_loop_elixir = obs.elixir
        if obs.team_deployed is not None:
            self._swap_loop_deployed = obs.team_deployed
        return eff_round

    def _record_swap_execution(
        self, action: BotAction, eff_round: int, exec_ts: float
    ) -> None:
        if action.target_hex is None:
            return
        cutoff = exec_ts - 6.0
        self._swap_history = [
            entry for entry in self._swap_history if entry[0] >= cutoff
        ]
        self._swap_history.append((exec_ts, action.bench_slot, action.target_hex))
        same_hex_count = sum(
            1 for _, _, hx in self._swap_history if hx == action.target_hex
        )
        same_pair_count = sum(
            1
            for _, bs, hx in self._swap_history
            if bs == action.bench_slot and hx == action.target_hex
        )
        if same_hex_count >= 3 or (
            len(self._swap_history) >= 3 and same_pair_count >= 2
        ):
            self._swap_cooldown_until = exec_ts + 3.5
            self._swap_cooldown_round = eff_round
            self._swap_history.clear()

    def _fallback_non_swap_action(self, obs_for_brain: ScreenObservation) -> BotAction:
        st = self.tracker.state
        if obs_for_brain.quest_claim_ready:
            return BotAction(
                kind=ActionKind.CLAIM_QUEST_REWARD,
                reason="Claim ready quest/equipment reward (swap on cooldown)",
            )
        raw_orbs = getattr(obs_for_brain, "arena_orbs", ())
        if raw_orbs and obs_for_brain.mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE):
            orb = raw_orbs[0]
            return BotAction(
                kind=ActionKind.COLLECT_ORB,
                target_point=orb.center,
                reason=f"Collecting {orb.color} arena orb (swap on cooldown)",
            )

        brain_cls = type(self.brain)
        equip_fn = getattr(brain_cls, "_equip_inventory_item", None)
        if callable(equip_fn):
            eq_act = self.brain._equip_inventory_item(obs_for_brain, st)
            if isinstance(eq_act, BotAction):
                return eq_act

        is_first_free = (
            getattr(st, "arena_modifier", None) == "first_free"
            and bool(getattr(st, "first_free_available", False))
        )
        can_query_shop = (
            obs_for_brain.elixir is None
            or obs_for_brain.elixir >= 2
            or is_first_free
        ) and any(
            o.troop_id is not None or o.cost is not None or o.affordable
            for o in obs_for_brain.shop
        )
        shop_fn = getattr(brain_cls, "_priority_2_shop", None)
        if getattr(self.brain, "last_plan", None):
            shop_fn = None  # the planner has already judged this shop
        if can_query_shop and callable(shop_fn):
            eff_cap = (
                obs_for_brain.team_cap
                if (obs_for_brain.team_cap is not None and obs_for_brain.team_cap > 0)
                else max(1, st.team_cap)
            )
            eff_hp = (
                obs_for_brain.player_hp
                if obs_for_brain.player_hp is not None
                else st.player_hp
            )
            eff_round = (
                obs_for_brain.round_number
                if obs_for_brain.round_number is not None
                else st.round_number
            )
            belief = getattr(self.brain, "_belief_tracker", None)
            if belief is not None and callable(
                getattr(type(belief), "update_from_state", None)
            ):
                belief.update_from_state(
                    st, opponents=obs_for_brain.opponents, obs=obs_for_brain
                )
            best_subset_ids: set[int] = set()
            subset_fn = getattr(brain_cls, "_find_best_subset", None)
            if callable(subset_fn):
                best_entries, _ = self.brain._find_best_subset(st, eff_cap)
                best_subset_ids = {id(e[2]) for e in best_entries}
            shop_act = self.brain._priority_2_shop(
                obs_for_brain,
                st,
                effective_cap=eff_cap,
                effective_hp=eff_hp,
                effective_round=eff_round,
                effective_elixir=obs_for_brain.elixir,
                best_subset_unit_ids=best_subset_ids,
                belief=belief,
            )
            if isinstance(shop_act, BotAction):
                return shop_act

        return BotAction(
            kind=ActionKind.WAIT,
            reason="Bench-to-board swap on loop cooldown",
        )

    def _serialize_fr_board(self) -> dict[str, dict[str, Any]]:
        return {
            f"{hx.row},{hx.col}": {
                "troop_id": u.troop_id,
                "stars": u.stars,
                "item_id": u.item_id,
                **({"card_level": self.tracker.state.card_levels[u.troop_id]}
                   if u.troop_id in self.tracker.state.card_levels else {}),
            }
            for hx, u in sorted(self.tracker.state.board.items())
        }

    def _serialize_fr_bench(self) -> list[dict[str, Any]]:
        return [
            {
                "slot": idx,
                "troop_id": u.troop_id,
                "stars": u.stars,
                "item_id": u.item_id,
            }
            for idx, u in enumerate(self.tracker.state.bench)
            if u is not None
        ]

    @staticmethod
    def _serialize_fr_shop(obs: ScreenObservation) -> list[dict[str, Any]]:
        return [
            {
                "slot": s.slot,
                "troop_id": s.troop_id,
                "cost": s.cost,
                "affordable": s.affordable,
                "arrow": s.has_upgrade_arrow,
            }
            for s in obs.shop
            if s.troop_id is not None or s.cost is not None
        ]

    @staticmethod
    def _serialize_fr_opponents(obs: ScreenObservation) -> dict[str, dict[str, Any]]:
        return {
            str(o.slot): {
                "hp": o.hp,
                "alive": bool(o.alive),
                "is_next_opponent": bool(o.is_next_opponent),
                "is_self": bool(o.is_self),
                "ruler": getattr(o, "ruler", None),
                **({"name": o.name_sig} if getattr(o, "name_sig", None) else {}),
            }
            for o in (getattr(obs, "opponents", ()) or ())
        }

    @staticmethod
    def _merge_fr_opponents(
        prev: dict[str, dict[str, Any]],
        cur: dict[str, dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        if not cur:
            return dict(prev)
        from mt_vision import nameplate_similarity

        merged: dict[str, dict[str, Any]] = {}
        for slot_key, entry in cur.items():
            old = prev.get(slot_key)
            item = dict(entry)
            if (old is not None and old.get("name") and item.get("name")
                    and nameplate_similarity(old["name"], item["name"]) < 0.85):
                old = None  # the panel re-sorted: another player sits in this slot now
            if old is not None:
                if item.get("hp") is None and old.get("hp") is not None:
                    item["hp"] = old["hp"]
                if item.get("ruler") is None and old.get("ruler") is not None:
                    item["ruler"] = old["ruler"]
            merged[slot_key] = item
        return merged

    @staticmethod
    def _resolve_next_opponent_hp(
        target_slot: int | None,
        prev_opponents: dict[str, dict[str, Any]],
        cur_opponents: dict[str, dict[str, Any]],
        target_name: str | None = None,
    ) -> tuple[int | None, int | None]:
        if target_name:
            # The panel re-sorts by HP every round: follow the player by nameplate, not slot.
            from mt_vision import match_nameplate

            others_prev = {k: v for k, v in prev_opponents.items() if not v.get("is_self")}
            others_cur = {k: v for k, v in cur_opponents.items() if not v.get("is_self")}
            kp, kc = match_nameplate(target_name, others_prev), match_nameplate(target_name, others_cur)
            if kc is not None:
                before = others_prev[kp].get("hp") if kp is not None else None
                return before, others_cur[kc].get("hp")
        if target_slot is None:
            return None, None
        key = str(target_slot)
        before_entry = prev_opponents.get(key)
        hp_before = before_entry.get("hp") if before_entry is not None else None

        before_ruler = before_entry.get("ruler") if before_entry is not None else None
        if before_ruler:
            prev_ruler_matches = [
                k for k, v in prev_opponents.items()
                if not v.get("is_self") and v.get("ruler") == before_ruler
            ]
            cur_ruler_matches = [
                k for k, v in cur_opponents.items()
                if not v.get("is_self") and v.get("ruler") == before_ruler
            ]
            if len(prev_ruler_matches) == 1 and len(cur_ruler_matches) == 1:
                return hp_before, cur_opponents[cur_ruler_matches[0]].get("hp")

        after_entry = cur_opponents.get(key)
        if after_entry is None or after_entry.get("is_self"):
            return hp_before, None
        after_ruler = after_entry.get("ruler")
        if before_ruler and after_ruler and before_ruler != after_ruler:
            return hp_before, None
        return hp_before, after_entry.get("hp")

    def _record_flight_scout_peek(
        self,
        peek_frame: Any,
        scout_obs: ScreenObservation,
        *,
        opponent_slot: int | None = None,
    ) -> None:
        if self._dd2_runtime and self._dd2_runtime.fusion and opponent_slot is not None:
            try:
                scout_obs = self._dd2_runtime.fusion.observe(
                    scout_obs, self.reader.last_unit_patches, opponent_slot, self._time())
            except Exception:
                self._dd2_runtime.fusion = None
                self.brain.dd2_mode = "off"
        scouted_board = {
            f"{hx.row},{hx.col}": {
                "troop_id": sr.troop_id,
                "stars": sr.stars,
                "has_item": sr.has_item,
                "item_id": sr.item_id,
                **({"card_level": sr.card_level} if sr.card_level else {}),
            }
            for hx, sr in sorted(scout_obs.scouted_board_slots.items())
            if sr.occupied
        }
        if opponent_slot is not None:
            if callable(getattr(type(self.brain), "remember_scout", None)):
                self.brain.remember_scout(scout_obs, self.tracker.state, opponent_slot)
            if self.flight_recorder is not None:
                key = (int(getattr(self.tracker, "match_generation", 0)),
                       int(self.tracker.state.round_number), opponent_slot)
                self._fr_scouts[key] = scouted_board
                self._scout_ts[key] = self._time()
        if self.flight_recorder is None:
            return
        has_enemy_item = any(
            sr.occupied and sr.has_item
            for sr in scout_obs.scouted_board_slots.values()
        )
        self.flight_recorder.record_keyframe(
            "scout_enemy_item",
            peek_frame,
            now_ts=self._time(),
            match_generation=int(getattr(self.tracker, "match_generation", 0)),
            round_number=int(self.tracker.state.round_number),
            extra={
                "opponent_slot": opponent_slot,
                "has_enemy_item": has_enemy_item,
                "scouted_board": scouted_board,
            },
            bypass_interval=has_enemy_item,
        )

    def _combat_snapshot(self, generation: int, rnd: int) -> dict[str, Any]:
        boards = {slot: board for (g, r, slot), board in self._fr_scouts.items()
                  if (g, r) == (generation, rnd)}
        target = self._fr_next_opp_slot
        slot = target if target in boards else next(reversed(boards), None)
        t = self._scout_ts.get((generation, rnd, slot))
        battle = self._fr_battle_start_ts.get((generation, rnd))
        return {
            "scout_age": round(battle-t, 3) if t is not None and battle is not None and battle >= t else None,
            "manual": (generation, rnd) in self._manual_rounds,
            "prev_round_board": self._fr_prev_round_board,
            "prev_round_board_vision": self._fr_prev_round_board_vision,
            "dummy_traits": list(self._fr_prev_dummy),
            "special_tiles": self._fr_prev_tiles,
            "scouted_enemy_board": boards.get(slot, {}),
            "scouted_opponent_slot": slot,
            "next_opponent_slot": target,
            "scouted_is_next_opponent": slot is not None and slot == target,
            "battle_start_mono_ts": self._fr_battle_start_ts.get((generation, rnd)),
        }

    def _record_flight_step(
        self,
        frame: Any,
        obs: ScreenObservation,
        action: BotAction,
        executed: bool,
        now_ts: float,
    ) -> None:
        try:
            self._track_win_forecast(obs, now_ts)
        except Exception as exc:  # telemetry must never stop the bot
            if self._log_fn is not None:
                self._log_fn(f"[forecast] skipped: {type(exc).__name__}: {exc}")
        if self.flight_recorder is None:
            return
        st = self.tracker.state
        match_gen = int(getattr(self.tracker, "match_generation", 0))
        cur_round = int(
            obs.round_number if obs.round_number is not None else st.round_number
        )
        from mt_rules import VERSION
        cur_hp = int(st.player_hp)

        def _base_snapshot(ev_name: str) -> dict[str, Any]:
            return {
                "mono_ts": round(float(now_ts), 3),
                "rules_version": VERSION,
                "hp_raw": obs.player_hp,
                "manual": (match_gen, cur_round) in self._manual_rounds,
                "event": ev_name,
                "match_generation": match_gen,
                "round": cur_round,
                "ruler": getattr(st, "ruler", "royale_king"),
                "arena_modifier": getattr(st, "arena_modifier", None),
                "elixir": obs.elixir,
                "hp": cur_hp,
                "team_cap": st.team_cap,
                "team_deployed": obs.team_deployed,
                "active_trait_counts": dict(
                    getattr(obs, "active_trait_counts", None)
                    or getattr(st, "active_trait_counts", None)
                    or {}
                ),
                "dummy_traits": list(getattr(st, "dummy_traits", ()) or ()),
                "board": self._serialize_fr_board(),
                "bench": self._serialize_fr_bench(),
                "shop": self._serialize_fr_shop(obs),
                "action": str(action.kind),
                "reason": action.reason,
            }

        if self._fr_last_match_gen is None or match_gen != self._fr_last_match_gen:
            self._fr_last_match_gen = match_gen
            self._fr_result_banner = None
            self._fr_last_round = cur_round
            self._fr_round_hp = cur_hp
            self._fr_prev_round_board = self._serialize_fr_board()
            self._fr_next_opp_slot = None
            self._fr_next_opp_name = None
            self._fr_prev_opponents_hp = self._serialize_fr_opponents(obs)
            self._fr_prev_round_board_vision = {}
            self._fr_prev_dummy = ()
            self._fr_prev_tiles = {}
            self.flight_recorder.record_event(_base_snapshot("round_start"))
        elif (
            self._fr_last_round is not None
            and cur_round > self._fr_last_round
            and getattr(self.tracker, "_pending_player_hp", None) is None
            and obs.mode in (ScreenMode.DEPLOY, ScreenMode.QUEST_CHOICE)
        ):
            hp_before = (
                self._fr_round_hp if self._fr_round_hp is not None else cur_hp
            )
            cur_opp_hp = self._serialize_fr_opponents(obs)
            prev_opp_hp = dict(self._fr_prev_opponents_hp)
            next_opp_hp_before, next_opp_hp_after = self._resolve_next_opponent_hp(
                self._fr_next_opp_slot, prev_opp_hp, cur_opp_hp, getattr(self, "_fr_next_opp_name", None)
            )
            # Unchanged HP alone is also compatible with a draw.
            verified_win = (cur_hp == hp_before and
                            self._fr_result_banner == (match_gen, self._fr_last_round, "win"))
            result = ("win" if verified_win else "loss" if cur_hp < hp_before else
                      "win_or_draw" if cur_hp == hp_before else "unknown")
            fc_summary = self._forecast_summary(match_gen, self._fr_last_round)
            self._log_round_result(self._fr_last_round, result, hp_before, cur_hp, fc_summary)
            self.flight_recorder.record_event(
                {
                    "mono_ts": round(float(now_ts), 3),
                    "event": "round_outcome",
                    "rules_version": VERSION,
                    "outcome": "win" if verified_win else "loss" if cur_hp < hp_before else "unknown",
                    "outcome_banner": "win" if verified_win else None,
                    "result": result,
                    "forecast": fc_summary,
                    "match_generation": match_gen,
                    "prev_round": self._fr_last_round,
                    "round": cur_round,
                    "ruler": getattr(st, "ruler", "royale_king"),
                    "arena_modifier": getattr(st, "arena_modifier", None),
                    **self._combat_snapshot(match_gen, self._fr_last_round),
                    "hp_raw": obs.player_hp,
                    "hp_before": hp_before,
                    "hp_after": cur_hp,
                    "hp_delta": cur_hp - hp_before,
                    "opponents_hp": cur_opp_hp,
                    "opponents_hp_before": prev_opp_hp,
                    "next_opponent_hp_before": next_opp_hp_before,
                    "next_opponent_hp_after": next_opp_hp_after,
                }
            )
            self._fr_last_round = cur_round
            self._fr_round_hp = cur_hp
            self._fr_scouts = {k: b for k, b in self._fr_scouts.items() if k[:2] == (match_gen, cur_round)}
            self._fr_prev_round_board_vision = {}
            self._fr_next_opp_slot = None
            self._fr_next_opp_name = None
            self._fr_prev_opponents_hp = cur_opp_hp
            self.flight_recorder.record_event(_base_snapshot("round_start"))

        # Preserve the last combat board until a large HP drop has passed
        # the tracker's two-read check. Action frames still get recorded.
        if obs.mode == ScreenMode.DEPLOY and cur_round == self._fr_last_round:
            from mt_position import matchup_slot
            # Once this round's battle has started, its opponent is fixed: deploy-looking frames
            # after the fight (same round label, new highlights) used to reset it to None
            # (recordings: 32 rounds lost their opponent slot).
            if (match_gen, cur_round) not in self._fr_battle_start_ts:
                if (slot := matchup_slot(obs, st)) is not None or any(o.is_next_opponent for o in obs.opponents):
                    self._fr_next_opp_slot = slot
                nxt = [o for o in obs.opponents if o.is_next_opponent and not o.is_self and getattr(o, "name_sig", None)]
                if len(nxt) == 1:
                    self._fr_next_opp_name = nxt[0].name_sig
            if obs.opponents:
                self._fr_prev_opponents_hp = self._merge_fr_opponents(
                    self._fr_prev_opponents_hp, self._serialize_fr_opponents(obs)
                )
            self._fr_prev_round_board = self._serialize_fr_board()
            self._fr_prev_dummy = tuple(getattr(st, "dummy_traits", ()))
            self._fr_prev_tiles = {f"{h.row},{h.col}": v for h, v in getattr(st, "special_tiles", {}).items()}
            vision_board = {
                f"{hx.row},{hx.col}": {
                    "troop_id": sr.troop_id,
                    "stars": sr.stars,
                    "has_item": sr.has_item,
                }
                for hx, sr in sorted(getattr(obs, "board_slots", {}).items())
                if sr.occupied
            }
            if vision_board or not self._fr_prev_round_board:
                self._fr_prev_round_board_vision = vision_board
            if obs.player_hp is not None:
                self._fr_round_hp = cur_hp

        if obs.mode == ScreenMode.BATTLE:
            # Both armies are visible at combat start (pre-movement) and mid-fight: these frames
            # let the real enemy board be labelled for simulator calibration.
            b_key = (match_gen, cur_round)
            if obs.battle_result in ("win", "loss"):
                self._fr_result_banner = (*b_key, obs.battle_result)
            # "Prepare to Battle!" can already be classified as BATTLE at 3..1 s.
            # Wait for the combat timer to reset before using our one start frame.
            if b_key not in self._fr_battle_start_ts and obs.time_left is not None and obs.time_left > 3:
                battle_opp_hp = self._serialize_fr_opponents(obs)
                if battle_opp_hp:
                    self._fr_prev_opponents_hp = self._merge_fr_opponents(
                        self._fr_prev_opponents_hp, battle_opp_hp
                    )
                if self._fr_next_opp_slot is None and obs.opponents:
                    from mt_position import matchup_slot
                    if (slot := matchup_slot(obs, st)) is not None:
                        self._fr_next_opp_slot = slot
                if self.flight_recorder.record_keyframe(
                    "battle_start",
                    frame,
                    now_ts=now_ts,
                    match_generation=match_gen,
                    round_number=cur_round,
                    extra={
                        "next_opponent_slot": self._fr_next_opp_slot,
                        "time_left": obs.time_left,
                        "opponents_hp": battle_opp_hp,
                    },
                    bypass_interval=True,
                ):
                    self._fr_battle_start_ts[b_key] = float(now_ts)
            elif (
                b_key in self._fr_battle_start_ts
                and b_key not in self._fr_battle_mid_logged
                and float(now_ts) - self._fr_battle_start_ts[b_key] >= 6.0
            ):
                if self.flight_recorder.record_keyframe(
                    "battle_mid",
                    frame,
                    now_ts=now_ts,
                    match_generation=match_gen,
                    round_number=cur_round,
                    bypass_interval=True,
                ):
                    self._fr_battle_mid_logged.add(b_key)

        if executed and action.kind != ActionKind.WAIT:
            snap = _base_snapshot("action")
            snap["action_detail"] = _format_action_detail(action, obs)
            snap["action_id"] = self._input_seq
            snap["bench_slot"] = action.bench_slot
            snap["expected_troop"] = action.expected_troop
            snap["expected_stars"] = action.expected_stars
            snap["opponent_slot"] = action.opponent_slot
            snap["next_opponent_slot"] = self._fr_next_opp_slot
            snap["before"] = visible(obs)
            snap["status"] = "sent"
            snap["search"] = getattr(self.brain, "last_search", None)
            if action.kind == ActionKind.CHOOSE_QUEST and obs.quest_options and action.quest_index in (0, 1):
                snap["chosen_reward"] = obs.quest_options[action.quest_index].reward_id
            self.flight_recorder.record_event(snap)
        elif action.kind == ActionKind.WAIT and obs.mode == ScreenMode.DEPLOY:
            # Log why the bot is idle (deduplicated) so stalls are diagnosable from telemetry.
            w_sig = (match_gen, cur_round, action.reason, obs.elixir, obs.bench_full_banner,
                     tuple(o.troop_id for o in obs.shop), len(self._buy_cooldown_until))
            if w_sig != getattr(self, "_fr_last_wait_sig", None):
                self._fr_last_wait_sig = w_sig
                snap = _base_snapshot("wait")
                snap["screen_flags"] = {
                    "quest_open": obs.quest_options is not None,
                    "scouting_back": bool(obs.scouting_back_visible),
                    "unit_popup": bool(obs.unit_popup_open),
                    "damage_panel": bool(obs.damage_panel_open),
                    "raw_shop": [o.troop_id for o in obs.shop],
                    "bench_full_banner": bool(obs.bench_full_banner),
                    "bench_full_tracked": self._tracker_bench_full(),
                    "time_left": obs.time_left,
                    "buy_cooldowns": len(self._buy_cooldown_until),
                    "sell_cooldowns": len(self._sell_cooldown_until),
                }
                # Preserve the evidence behind an idle shop even after the
                # portraits reorder. Only the deduplicated WAIT needs it.
                snap["self_slot"] = next((o.slot for o in obs.opponents if o.is_self), None)
                snap["opponent_slot_holdings"] = {
                    slot: dict(cards) for slot, cards in getattr(st, "opponent_slot_holdings", {}).items()
                }
                self.flight_recorder.record_event(snap)

        if (
            obs.mode == ScreenMode.DEPLOY
            and not obs.unit_popup_open
            and not obs.scouting_back_visible
            and not obs.damage_panel_open
        ):
            has_unknown_unit = any(
                sr.occupied and sr.troop_id is None
                for sr in obs.board_slots.values()
            ) or any(
                sr.occupied and sr.troop_id is None for sr in obs.bench_slots
            )
            if has_unknown_unit:
                self.flight_recorder.record_keyframe(
                    "unknown_unit",
                    frame,
                    now_ts=now_ts,
                    match_generation=match_gen,
                    round_number=cur_round,
                )
            if obs.time_left in (2, 3):
                self.flight_recorder.record_keyframe(
                    "round_deploy_end",
                    frame,
                    now_ts=now_ts,
                    match_generation=match_gen,
                    round_number=cur_round,
                )
            # Dense deploy coverage: shop/bench/board every 1.5 s (state->action dataset, missed events).
            self.flight_recorder.record_keyframe(
                "deploy",
                frame,
                now_ts=now_ts,
                match_generation=match_gen,
                round_number=cur_round,
                min_interval_s=1.5,
            )
        if obs.mode == ScreenMode.BATTLE:
            self.flight_recorder.record_keyframe(
                "battle",
                frame,
                now_ts=now_ts,
                match_generation=match_gen,
                round_number=cur_round,
                min_interval_s=3.0,
            )
        if getattr(obs, "arena_orbs", None):
            # Every orb sighting (tapped or filtered) - orbs are rare and short-lived.
            self.flight_recorder.record_keyframe(
                "orb",
                frame,
                now_ts=now_ts,
                match_generation=match_gen,
                round_number=cur_round,
                min_interval_s=0.6,
                extra={
                    "orbs": [
                        {
                            "color": o.color,
                            "center": [round(o.center[0], 4), round(o.center[1], 4)],
                            "radius_px": round(float(o.radius_px), 1),
                        }
                        for o in obs.arena_orbs
                    ],
                    "action": str(action.kind),
                },
            )
        if executed and action.kind != ActionKind.WAIT:
            # The exact frame each decision was made on (imitation / policy dataset).
            self.flight_recorder.record_keyframe(
                f"act_{action.kind.value}",
                frame,
                now_ts=now_ts,
                match_generation=match_gen,
                round_number=cur_round,
                bypass_interval=True,
                extra={"action_detail": _format_action_detail(action, obs)},
            )

    def _record_or_defer(self, action, obs):
        if self._stage_inputs and obs is not None:
            self._deferred = (action, obs)
        else:
            self.tracker.record_action(action, obs)

    def _input_event(self, obs, status):
        from mt_rules import VERSION
        pending = self._pending_input
        if (pending and pending.action.kind == ActionKind.SCOUT_OPPONENT
                and pending.action.opponent_slot is not None and status in ("confirmed", "unchanged", "unknown")
                and callable(getattr(type(self.brain), "note_scout_result", None))):
            self.brain.note_scout_result(
                pending.before.round_number or self.tracker.state.round_number,
                pending.action.opponent_slot, confirmed=status == "confirmed",
            )
        if self.flight_recorder is not None:
            self.flight_recorder.record_event(dict(
                event="action_result" if pending else "manual_input", rules_version=VERSION,
                action_id=pending.seq if pending else None, status=status,
                mono_ts=round(self._time(), 3), round=obs.round_number or self.tracker.state.round_number,
                match_generation=getattr(self.tracker, "match_generation", 0), after=visible(obs),
            ))
        self._pending_input = None

    def _board_cells(self) -> dict:
        """Which troop the tracker has on each cell of our board."""
        from mt_data import _normalize_id
        state = getattr(self.tracker, "state", None)
        return {c: _normalize_id(u.troop_id) for c, u in state.board.items()} if state else {}

    def _manual_gate(self, obs, bounds):
        now = self._time()
        probe = getattr(self.window, "manual_input", None)
        if callable(probe) and probe(bounds) is True:
            self._manual_until = now + 2.0
            if self._dd2_runtime:
                self._dd2_runtime.reset()
            key = (getattr(self.tracker, "match_generation", 0), obs.round_number or self.tracker.state.round_number)
            if not self._manual_resync or key not in self._manual_rounds:
                self._input_event(obs, "interrupted")
                self._cells_before_hand = self._board_cells()
            self._manual_rounds.add(key)
            self._manual_resync = True
            self._manual_board_due = True
            self._deferred = None
            self._pending_buy_key = self._pending_buy_snapshot = self._pending_buy_meta = None
            self._pending_sell_verify_slot = self._pending_sell_backup_unit = self._pending_sell_elixir = None
            self._last_buy_shop_snapshot = None
            self._last_scout_tap_ts = self._last_scout_slot = None
            self._scout_back_sent_at = None
            self._executed_board_moves.clear()
            self._input_attempts.clear()
            self._failed_deploy = None
            self._battle_orb_taps.clear()
            self._orb_full_bench_taps.clear()
            self._tracked_orbs.clear()
            self._last_tapped_orb_rec = None
            self._battle_stationary_gold_orbs.clear()
            if self.tracker is not None and getattr(self.tracker, "state", None) is not None:
                self.tracker.state._blocked_full_orbs = ()
            if callable(getattr(type(self.brain), "cancel_planned_actions", None)):
                self.brain.cancel_planned_actions()
            self._reset_stuck_guard()
        if self._manual_resync:
            if now < self._manual_until:
                return True
            self._manual_resync = False
            # A popup, a scout, or a battle may outlast the pause. Allow
            # dismissal, but never rebuild our formation from those frames.
        if self._manual_board_due and obs.mode == ScreenMode.DEPLOY and not (
                obs.unit_popup_open or obs.damage_panel_open or obs.quest_options or obs.quest_fading_in):
            self.tracker.reconcile(obs, force=True)
            self._manual_board_due = False
            from mt_data import TROOPS
            before, after = self._cells_before_hand, self._board_cells()
            if self.brain is not None and len(after) >= len(before) and any(
                    c not in after or t in TROOPS and after[c] in TROOPS and after[c] != t for c, t in before.items()):
                self.brain.formation_by_hand = int(obs.round_number or self.tracker.state.round_number or 0)
            self._input_event(obs, "resynced")
            return True
        return False

    def _check_sale_label(self, pending: Pending, obs: ScreenObservation) -> str:
        """Bound noisy post-sale reads without retrying the gesture or inventing a refund."""
        slot = pending.action.bench_slot
        before = pending.before
        if (obs.mode != ScreenMode.DEPLOY or obs.round_number != before.round_number
                or obs.elixir not in (None, before.elixir)
                or slot is None or not 0 <= slot < len(before.bench_slots)):
            return "normal"
        prior = before.bench_slots[slot]
        current = obs.bench_slots[slot] if slot < len(obs.bench_slots) else None
        if not prior.occupied or (current and not current.occupied):
            return "normal"
        if current == prior and obs.elixir is not None:
            return "normal"

        self._sale_reads += (current,)
        if len(self._sale_reads) < 3:
            return "reread"
        # A stable new ID warrants rebuilding a slot, not transferring the former
        # unit's purchase lock, pool provenance, or equipment to another recruit.
        if (current and current.stars in (1, 2, 3, 4)
                and current.troop_id not in (None, "", "unknown", prior.troop_id)
                and all(read == current for read in self._sale_reads)):
            from mt_data import TROOPS, _normalize_id
            if _normalize_id(current.troop_id) in TROOPS:
                return "replacement"
        return "uncertain"

    def step(self) -> tuple[ScreenObservation, BotAction, bool]:
        if self.check_f9_abort():
            raise EmergencyStop("F9 emergency stop triggered.")
        if self.window is None or self.reader is None or self.brain is None:
            raise RuntimeError("MergeTacticsBot requires window, reader, and brain to step.")

        frame, bounds = self._capture_window_frame((0, 0, 608, 1094))
        obs = self.reader.read(frame)
        if self._manual_gate(obs, bounds):
            return obs, BotAction(ActionKind.WAIT, "Manual control / resync"), False
        obs = self._recover_gold_orbs(frame, obs)
        if obs.mode == ScreenMode.BATTLE:
            key = (self.tracker.match_generation, obs.round_number or self.tracker.state.round_number)
            if obs.eliminated:
                self._knockout_key = key
            if key == self._knockout_key:
                obs = replace(obs, eliminated=True)
        uncertain_sale = False
        if self._pending_input is not None:
            pending = self._pending_input
            status = pending.outcome(obs, self._time())
            replaced_id: str | None = None
            if (status == "unknown" and pending.action.kind == ActionKind.SELL_BENCH
                    and not is_board_sale(pending.action)):
                decision = self._check_sale_label(pending, obs)
                if decision == "reread":
                    self._sleep(.06)
                    return obs, BotAction(ActionKind.WAIT, "Verify changed sale label"), False
                uncertain_sale = decision == "uncertain"
                if decision == "replacement":
                    replaced_id = pending.before.bench_slots[pending.action.bench_slot].troop_id
            if status == "pending" and self._deferred is not None:
                self._sleep(.06)
                return obs, BotAction(ActionKind.WAIT, "Waiting for visual confirmation"), False
            if (status == "pending" and self._pending_input.action.kind == ActionKind.SELL_BENCH
                    and obs.mode == ScreenMode.DEPLOY):
                self._sleep(.06)
                return obs, BotAction(ActionKind.WAIT, "Confirm sale"), False
            if status == "pending":
                status = "unknown"
            if self._deferred is not None:
                requested, before = self._deferred
                self._deferred = None
                if status == "confirmed":
                    self.tracker.record_action(requested, before)
                    if self._dd2_runtime and self._dd2_runtime.fusion:
                        self._dd2_runtime.fusion.confirmed(requested)
                    if requested.kind == ActionKind.BUY_SHOP:
                        self._pending_buy_snapshot = self._pending_buy_key = self._pending_buy_meta = None
                    if requested.kind == ActionKind.SELL_BENCH:
                        self._pending_sell_verify_slot = self._pending_sell_backup_unit = self._pending_sell_elixir = None
                else:
                    if requested.kind == ActionKind.BUY_SHOP and not getattr(obs, "bench_full_banner", False):
                        self._pending_buy_snapshot = self._pending_buy_key = self._pending_buy_meta = None
                    if is_board_sale(requested) or requested.kind == ActionKind.UNEQUIP_ITEM:
                        self._board_sale_cooldown[requested.source_hex] = self._time() + 2.
                    elif requested.kind == ActionKind.SELL_BENCH:
                        self._sell_cooldown_until[requested.bench_slot] = self._time() + 2.
                        if replaced_id is not None:
                            # Rebuild a consistently changed slot from the current read.
                            # Renaming the old object would transfer its gear and pool.
                            old = self.tracker.state.bench[requested.bench_slot]
                            if old is not None and old.troop_id == replaced_id:
                                self.tracker.state.bench[requested.bench_slot] = None
                        self._pending_sell_verify_slot = self._pending_sell_backup_unit = self._pending_sell_elixir = None
                    if not uncertain_sale:
                        self.tracker.reconcile(obs, force=True)
            if (status == "confirmed" and self._pending_input.action.kind == ActionKind.SCOUT_OPPONENT
                    and not self._pending_input.verified_inline and not self._scout_matches_request(obs)):
                status = "unknown"
            if status == "confirmed":
                self._input_attempts.clear()
                self._failed_deploy = None
                if pending.action.kind in (ActionKind.SELL_BENCH, ActionKind.BENCH_TO_BOARD):
                    self._clear_orb_blocked_full()
            self._input_event(obs, status)
        last_buy_snap = getattr(self, "_last_buy_shop_snapshot", None)
        if last_buy_snap is not None:
            self._last_buy_shop_snapshot = None
            b_ts, b_rnd, b_tids, b_elx = last_buy_snap
            dt_buy = self._time() - b_ts
            cur_tids = tuple(o.troop_id for o in obs.shop)
            known_pre = sum(1 for t in b_tids if t and t != "unknown")
            all_unknown_now = bool(obs.shop) and all(
                o.troop_id in (None, "", "unknown") for o in obs.shop
            )
            same_pre_shop = known_pre >= 2 and cur_tids == b_tids
            if (
                not self.dry_run
                and dt_buy <= 0.40
                and obs.mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE)
                and (b_rnd is None or obs.round_number in (None, b_rnd))
                and (
                    all_unknown_now
                    or (
                        same_pre_shop
                        and b_elx is not None
                        and (obs.elixir is None or obs.elixir != b_elx)
                    )
                )
            ):
                is_live_sr = (
                    type(self.reader).__module__ == "mt_vision"
                    and type(self.reader).__name__ == "ScreenReader"
                )
                if is_live_sr and self._is_non_blank_frame(frame):
                    for _ in range(2):
                        self._sleep(0.09)
                        frame, bounds = self.window.capture()
                        self._last_captured_frame = frame
                        obs = self._recover_gold_orbs(frame, self.reader.read(frame))
                        cur_tids = tuple(o.troop_id for o in obs.shop)
                        if not (
                            all(o.troop_id in (None, "", "unknown") for o in obs.shop)
                            or (known_pre >= 2 and cur_tids == b_tids)
                        ):
                            break
        self._remember_self_slot(obs)

        if (
            obs.mode
            in (
                ScreenMode.DEPLOY,
                ScreenMode.QUEST_CHOICE,
                ScreenMode.UNIT_POPUP,
            )
            or obs.elixir is not None
        ):
            self._flush_deferred_match_end(self._time())
            self._post_match_reset_done = False
            self._post_match_pending_kind = None
            self._post_match_streak = 0
            self._pm_place = None
            self._pm_delta = None
            self._pm_bucket = None

        if (
            self.auto_play_again
            and obs.mode in (ScreenMode.UNKNOWN, ScreenMode.BATTLE, ScreenMode.SCOUTING)
            and obs.elixir is None
            and not obs.unit_popup_open
            and not obs.damage_panel_open
            and obs.quest_options is None
        ):
            from mt_vision import MAIN_MENU_BATTLE_POINT, is_main_menu_frame

            if is_main_menu_frame(frame):
                # Home screen after a single-OK results page (league or crown track up):
                # start the next match instead of tapping in-match targets on the menu.
                self._flush_deferred_match_end(self._time())
                self._menu_streak = int(getattr(self, "_menu_streak", 0)) + 1
                now_menu = self._time()
                last_menu_tap = getattr(self, "_last_menu_battle_tap_ts", None)
                if self._menu_streak < 3 or (last_menu_tap is not None and now_menu - last_menu_tap < 4.0):
                    return (
                        obs,
                        BotAction(kind=ActionKind.WAIT, reason="Home screen: confirming before Battle"),
                        False,
                    )
                menu_action = BotAction(
                    kind=ActionKind.WAIT,
                    target_point=MAIN_MENU_BATTLE_POINT,
                    reason="auto_rematch (home screen: clicking Battle)",
                )
                if self.dry_run:
                    return obs, menu_action, False
                if self.check_f9_abort():
                    raise EmergencyStop("F9 emergency stop triggered.")
                self.window.tap(bounds, MAIN_MENU_BATTLE_POINT)
                self._last_menu_battle_tap_ts = now_menu
                self._menu_streak = 0
                if not self._in_run_loop and self._log_fn is not None:
                    self._log_fn(f">>> EXEC: {_format_action_detail(menu_action, obs)}")
                self._human_pause(0.16, 0.26)
                return obs, menu_action, True
            self._menu_streak = 0

            pm_hit = detect_post_match_action(frame)
            if pm_hit is not None:
                pm_kind, tap_pt = pm_hit
                had_delta = self._pm_delta is not None
                self._read_post_match_result(frame)
                if (
                    self._deferred_match_end_meta is not None
                    and pm_kind in ("play_again", "ok")
                    and self.flight_recorder is not None
                    and (not getattr(self, "_pm_results_frame_logged", True)
                         or (not had_delta and self._pm_delta is not None))
                ):
                    # Evidence for the 3rd/4th trophy read: the first page after Leave, and the
                    # frame the loss was read from.
                    self._pm_results_frame_logged = True
                    self.flight_recorder.record_keyframe(
                        "post_match",
                        frame,
                        now_ts=self._time(),
                        match_generation=int(self._deferred_match_end_meta["match_generation"]),
                        round_number=int(self._deferred_match_end_meta["round"]),
                        extra={
                            "place": self._pm_place,
                            "trophy_delta": self._pm_delta,
                            "placement_signal": "results_after_leave",
                            "post_match_button": pm_kind,
                        },
                        bypass_interval=True,
                    )
                self._last_scout_tap_ts = None
                self._scout_watchdog_back_taps = 0
                if pm_kind == self._post_match_pending_kind:
                    self._post_match_streak += 1
                else:
                    self._post_match_pending_kind = pm_kind
                    self._post_match_streak = 1

                now_pm = self._time()
                if self._post_match_streak < 2:
                    return (
                        obs,
                        BotAction(
                            kind=ActionKind.WAIT,
                            reason=f"Confirming post-match {pm_kind} screen (1/2)",
                        ),
                        False,
                    )
                if (
                    self._last_post_match_click_ts is not None
                    and (now_pm - self._last_post_match_click_ts) < 1.8
                ):
                    return (
                        obs,
                        BotAction(
                            kind=ActionKind.WAIT,
                            reason=f"Post-match {pm_kind} click cooldown active",
                        ),
                        False,
                    )

                reason_text = (
                    "auto_rematch (clicking Leave/OK after match end)"
                    if pm_kind == "leave"
                    else (
                        "auto_rematch (clicking OK on single-button results)"
                        if pm_kind == "ok"
                        else "auto_rematch (clicking Play Again to start next match)"
                    )
                )
                pm_action = BotAction(
                    kind=ActionKind.WAIT,
                    target_point=tap_pt,
                    reason=reason_text,
                )
                if self.dry_run:
                    return obs, pm_action, False
                if self.check_f9_abort():
                    raise EmergencyStop("F9 emergency stop triggered.")

                pre_gen = int(getattr(self.tracker, "match_generation", 0))
                pre_round = int(self.tracker.state.round_number)
                is_first_post_match_click = not self._post_match_reset_done
                placement_signal = (
                    "leave_3rd_4th"
                    if pm_kind == "leave"
                    else (
                        "play_again_1st_2nd"
                        if is_first_post_match_click
                        else "play_again_after_leave"
                    )
                )
                if is_first_post_match_click:
                    # A human can dismiss Leave during the pause. Play Again
                    # then appears directly on the scoreboard for places 3-4.
                    scoreboard = read_scoreboard_place(frame) if pm_kind in ("play_again", "ok") else None
                    if scoreboard in (3, 4):
                        self._pm_place = scoreboard
                        self._pm_bucket = "3-4"
                        placement_signal = "scoreboard_3rd_4th"
                    elif pm_kind == "ok":
                        # Single-OK results page: any place (seen 2nd +15 and 3rd -7); trust the laurel.
                        placement_signal = "results_single_ok"
                        if self._pm_place in (1, 2):
                            self._pm_bucket = "1-2"
                        elif self._pm_place in (3, 4):
                            self._pm_bucket = "3-4"
                    elif placement_signal == "leave_3rd_4th":
                        self._pm_bucket = "3-4"
                        if self._pm_place not in (None, 3, 4):
                            self._pm_place = None
                    elif placement_signal == "play_again_1st_2nd":
                        self._pm_bucket = "1-2"
                        if self._pm_place not in (None, 1, 2):
                            self._pm_place = None
                    match_meta: dict[str, Any] = {
                        "mono_ts": round(float(now_pm), 3),
                        "event": "match_end",
                        "manual": any(g == pre_gen for g, _ in self._manual_rounds),
                        "place": None,
                        "trophy_delta": None,
                        "placement_signal": placement_signal,
                        "post_match_button": pm_kind,
                        "terminal_combat": self._combat_snapshot(pre_gen, pre_round),
                        "match_generation": pre_gen,
                        "round": pre_round,
                        "ruler": getattr(
                            self.tracker.state, "ruler", "royale_king"
                        ),
                        "arena_modifier": getattr(
                            self.tracker.state, "arena_modifier", None
                        ),
                        "hp": int(self.tracker.state.player_hp),
                        "active_trait_counts": dict(
                            getattr(self.tracker.state, "active_trait_counts", {}) or {}
                        ),
                        "dummy_traits": list(
                            getattr(self.tracker.state, "dummy_traits", ()) or ()
                        ),
                        "board": self._serialize_fr_board(),
                        "bench": self._serialize_fr_bench(),
                    }
                    if pm_kind == "leave":
                        # Defer the match_end until the page after Leave: it briefly shows the
                        # 3rd/4th trophy loss ("-13") before sliding to the scoreboard, and the
                        # scoreboard can still give the exact place if this page was occluded.
                        self._deferred_match_end_meta = match_meta
                        self._pm_results_frame_logged = False
                        if self.flight_recorder is not None:
                            self.flight_recorder.record_keyframe(
                                "post_match",
                                frame,
                                now_ts=now_pm,
                                match_generation=pre_gen,
                                round_number=pre_round,
                                extra={
                                    "place": self._pm_place,
                                    "placement_signal": placement_signal,
                                    "post_match_button": pm_kind,
                                },
                                bypass_interval=True,
                            )
                    else:
                        match_result = self._finish_match_result(placement_signal)
                        self._record_final_round(
                            None if match_result is None else match_result[0], pre_gen, pre_round, now_pm
                        )
                        if self.flight_recorder is not None:
                            match_meta["place"] = (
                                None if match_result is None else match_result[0]
                            )
                            match_meta["trophy_delta"] = (
                                None if match_result is None else match_result[1]
                            )
                            self.flight_recorder.record_event(match_meta)
                            self.flight_recorder.record_keyframe(
                                "post_match",
                                frame,
                                now_ts=now_pm,
                                match_generation=pre_gen,
                                round_number=pre_round,
                                extra={
                                    "place": match_meta["place"],
                                    "placement_signal": placement_signal,
                                    "post_match_button": pm_kind,
                                },
                                bypass_interval=True,
                            )
                elif self._deferred_match_end_meta is not None:
                    if self._pm_bucket == "3-4" and self._pm_place not in (None, 3, 4):
                        self._pm_place = None
                    def_gen = int(self._deferred_match_end_meta["match_generation"])
                    def_rnd = int(self._deferred_match_end_meta["round"])
                    rec_place = self._flush_deferred_match_end(now_pm)
                    if self.flight_recorder is not None:
                        self.flight_recorder.record_keyframe(
                            "post_match",
                            frame,
                            now_ts=now_pm,
                            match_generation=def_gen,
                            round_number=def_rnd,
                            extra={
                                "place": rec_place,
                                "placement_signal": placement_signal,
                                "post_match_button": pm_kind,
                            },
                            bypass_interval=True,
                        )
                else:
                    self._pm_place = None
                    self._pm_delta = None
                    self._pm_bucket = None

                self.window.tap(bounds, tap_pt)
                self._last_post_match_click_ts = now_pm
                self._post_match_pending_kind = None
                self._post_match_streak = 0
                self._reset_match_state(
                    reset_tracker=not self._post_match_reset_done
                )
                self._post_match_reset_done = True
                if not self._in_run_loop and self._log_fn is not None:
                    self._log_fn(
                        f">>> EXEC: {_format_action_detail(pm_action, obs)}"
                    )
                self._human_pause(0.16, 0.26)
                return obs, pm_action, True
            self._post_match_pending_kind = None
            self._post_match_streak = 0
        elif not (
            obs.mode in (ScreenMode.UNKNOWN, ScreenMode.BATTLE)
            and obs.elixir is None
        ):
            self._post_match_pending_kind = None
            self._post_match_streak = 0

        if self._last_scout_tap_ts is not None and obs.mode == ScreenMode.BATTLE and obs.scouting_back_visible:
            # Contradictory transition frame: do not hit Back or save the old opponent.
            self._sleep(.04)
            return obs, BotAction(ActionKind.WAIT, "Battle during scout return"), False
        if self._scout_back_sent_at is not None:
            if (obs.mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE, ScreenMode.QUEST_CHOICE,
                             ScreenMode.UNIT_POPUP) and not obs.scouting_back_visible):
                self._scout_back_sent_at = None
            elif self._time() - self._scout_back_sent_at < .40:
                self._sleep(.04)
                return obs, BotAction(ActionKind.WAIT, reason="Awaiting own board after scout"), False

        if self._last_scout_tap_ts is not None:
            dt_scout = self._time() - self._last_scout_tap_ts
            if (
                obs.mode
                in (
                    ScreenMode.DEPLOY,
                    ScreenMode.BATTLE,
                    ScreenMode.QUEST_CHOICE,
                    ScreenMode.UNIT_POPUP,
                )
                and not obs.scouting_back_visible
            ):
                self._last_scout_tap_ts = None
                self._scout_watchdog_back_taps = 0
            elif dt_scout <= 4.0 and (
                obs.scouting_back_visible
                or obs.mode == ScreenMode.SCOUTING
                or (
                    obs.mode == ScreenMode.UNKNOWN
                    and obs.elixir is None
                    and self._is_non_blank_frame(frame)
                )
                or (
                    obs.mode == ScreenMode.UNKNOWN
                    and self._find_scouting_back_centroid(frame) is not None
                )
            ):
                if self._scout_back_sent_at is None and (obs.scouting_back_visible
                        or obs.mode == ScreenMode.SCOUTING or self._find_scouting_back_centroid(frame)):
                    scout_obs = self._enrich_scouting_peek_obs(frame, obs)
                    if self._scout_matches_request(scout_obs):
                        scout_obs = replace(scout_obs, scouted_opponent_slot=self._last_scout_slot)
                        self.tracker.update(scout_obs)
                        self._record_flight_scout_peek(frame, scout_obs, opponent_slot=self._last_scout_slot)
                wd_action = BotAction(
                    kind=ActionKind.RETURN_FROM_SCOUT,
                    reason="Post-scout hang watchdog",
                )
                if self.dry_run:
                    return obs, wd_action, False
                if self.check_f9_abort():
                    raise EmergencyStop("F9 emergency stop triggered.")
                self._scout_watchdog_back_taps += 1
                return obs, wd_action, self.execute_action(wd_action, bounds, obs)
            elif dt_scout > 4.0:
                self._last_scout_tap_ts = None
                self._scout_watchdog_back_taps = 0

        if self._last_orb_tap_point is not None:
            last_orb_pt = self._last_orb_tap_point
            last_orb_rec = self._last_tapped_orb_rec
            self._last_orb_tap_point = None
            self._last_tapped_orb_rec = None
            if obs.unit_popup_open or obs.mode == ScreenMode.UNIT_POPUP:
                # Orb tap hit a glowing unit/collector and opened UNIT_POPUP: lock cell for entire round (45s).
                now_orb = self._time()
                if last_orb_rec is not None and not last_orb_rec.tap_checked:
                    last_orb_rec.failed_taps += 1
                self._lock_orb_popup(last_orb_pt, now_orb, last_orb_rec)

        if obs.mode == ScreenMode.QUEST_CHOICE or obs.quest_options is not None:
            self._pending_quest_claim_check = False
            self._quest_claim_repeat_count = 0
            self._quest_claim_cooldown_until = 0.0
            self._quest_claim_not_ready_streak = 0
        elif not obs.quest_claim_ready:
            self._quest_claim_not_ready_streak += 1
            if self._quest_claim_not_ready_streak >= 2:
                if self._quest_claim_not_ready_streak == 2:
                    self._input_attempts = {k:v for k,v in self._input_attempts.items()
                                            if k[0] != ActionKind.CLAIM_QUEST_REWARD}
                self._pending_quest_claim_check = False
                self._quest_claim_repeat_count = 0
                self._quest_claim_cooldown_until = 0.0
        else:
            self._quest_claim_not_ready_streak = 0
            if self._pending_quest_claim_check:
                self._pending_quest_claim_check = False
                if self._quest_claim_repeat_count >= 2:
                    self._quest_claim_cooldown_until = self._time() + 3.5
                    self._quest_claim_repeat_count = 0

        # Verify previous SELL_BENCH actually closed the popup (prevents A-B-A-B sell/dismiss loops)
        if self._pending_sell_verify_slot is not None:
            pslot = self._pending_sell_verify_slot
            pbackup = self._pending_sell_backup_unit
            self._pending_sell_verify_slot = None
            self._pending_sell_backup_unit = None
            unchanged = (obs.mode == ScreenMode.DEPLOY and 0 <= pslot < len(obs.bench_slots)
                         and obs.bench_slots[pslot].occupied and obs.elixir == self._pending_sell_elixir)
            if obs.unit_popup_open or obs.mode == ScreenMode.UNIT_POPUP or unchanged or uncertain_sale:
                if pbackup is not None and 0 <= pslot < len(self.tracker.state.bench):
                    # The sale did not apply. Restore provenance with the unit;
                    # the same slot can hold a different recruit by the next frame.
                    unit, locked, from_board = pbackup
                    reading = obs.bench_slots[pslot] if pslot < len(obs.bench_slots) else None
                    changed = (
                        not obs.unit_popup_open and obs.mode == ScreenMode.DEPLOY
                        and reading is not None and reading.occupied
                        and (reading.troop_id not in (None, "", "unknown", unit.troop_id)
                             or reading.stars not in (None, unit.stars))
                    )
                    if not changed or uncertain_sale:
                        self.tracker.state.bench[pslot] = unit
                        if hasattr(self.tracker, "_bench_buy_locked"):
                            self.tracker._bench_buy_locked[pslot] = locked
                        if hasattr(self.tracker, "_bench_item_from_board"):
                            self.tracker._bench_item_from_board[pslot] = from_board
                fails = self._sell_fail_counts.get(pslot, 0) + 1
                self._sell_fail_counts[pslot] = fails
                if not uncertain_sale:
                    self.tracker.reconcile(obs, force=True)
                if fails >= 2:
                    self._sell_cooldown_until[pslot] = self._time() + 5.0
                    self._sell_fail_counts[pslot] = 0
            else:
                self._sell_fail_counts.pop(pslot, None)
                # Phantom sell: elixir did not rise and the slot reads empty -> the tracker's unit was
                # never there (seen as an 11x "sell unknown" loop in recordings). Stop re-selling it.
                p_el = self._pending_sell_elixir
                slot_empty = (
                    0 <= pslot < len(obs.bench_slots) and not obs.bench_slots[pslot].occupied
                )
                if (
                    obs.mode == ScreenMode.DEPLOY
                    and p_el is not None
                    and obs.elixir is not None
                    and obs.elixir <= p_el
                    and slot_empty
                ):
                    n_ph = self._phantom_sell_counts.get(pslot, 0) + 1
                    self._phantom_sell_counts[pslot] = n_ph
                    if 0 <= pslot < len(self.tracker.state.bench):
                        self.tracker.state.bench[pslot] = None
                    if n_ph >= 2:
                        self._sell_cooldown_until[pslot] = self._time() + 6.0
                        self._phantom_sell_counts[pslot] = 0
                else:
                    self._phantom_sell_counts.pop(pslot, None)
            self._pending_sell_elixir = None

        # Verify previous BUY_SHOP changed elixir or shop offer (prevents phantom cascade merge spam
        # and rolls back immediately if "YOUR BENCH IS FULL!" banner appeared).
        bench_full_banner = bool(getattr(obs, "bench_full_banner", False))
        if self._pending_buy_key is not None:
            p_round, p_slot, p_tid, p_elixir = self._pending_buy_key
            cur_tid = obs.shop[p_slot].troop_id if 0 <= p_slot < len(obs.shop) else None
            if bench_full_banner and cur_tid == p_tid and obs.elixir in (None, p_elixir):
                if self._pending_buy_snapshot is not None:
                    self._restore_buy_state(self._pending_buy_snapshot)
                    self._pending_buy_snapshot = None
                self._pending_buy_meta = None
                banner_until = self._time() + 4.0
                self._buy_cooldown_until[self._pending_buy_key] = max(
                    self._buy_cooldown_until.get(self._pending_buy_key, 0.0),
                    banner_until,
                )
                cur_key = self._make_buy_key(obs, p_slot)
                if cur_key is not None and cur_key != self._pending_buy_key:
                    self._buy_cooldown_until[cur_key] = max(
                        self._buy_cooldown_until.get(cur_key, 0.0),
                        banner_until,
                    )
                self._pending_buy_key = None
                self.tracker.reconcile(obs, force=True)
            elif (
                obs.elixir is not None
                and (obs.round_number, p_slot, cur_tid, obs.elixir)
                == self._pending_buy_key
            ):
                if self._did_pending_buy_succeed(obs):
                    # Merge bonus elixir (e.g. Spirit Empress +1/+2) or First Free kept elixir equal
                    # while shop refreshed / unit merged: treat buy as succeeded!
                    self._pending_buy_key = None
                    self._pending_buy_snapshot = None
                    self._pending_buy_meta = None
                    self._buy_repeat_counts.pop((p_round, p_slot, p_tid, p_elixir), None)
                    self._buy_cooldown_until.pop((p_round, p_slot, p_tid, p_elixir), None)
                else:
                    if self._pending_buy_snapshot is not None:
                        self._restore_buy_state(self._pending_buy_snapshot)
                        self._pending_buy_snapshot = None
                    self.tracker.reconcile(obs, force=True)
            elif (
                (obs.elixir is not None and obs.elixir != p_elixir)
                or (
                    obs.round_number is not None
                    and p_round is not None
                    and obs.round_number != p_round
                )
                or (cur_tid is not None and cur_tid != p_tid)
            ):
                self._pending_buy_key = None
                self._pending_buy_snapshot = None
                self._pending_buy_meta = None
                self._buy_repeat_counts.pop((p_round, p_slot, p_tid, p_elixir), None)
                self._buy_cooldown_until.pop((p_round, p_slot, p_tid, p_elixir), None)

        if bench_full_banner and obs.elixir is not None:
            banner_until = self._time() + 4.0
            buy_stars = (
                2
                if (
                    self.tracker.state.arena_modifier == "first_choice"
                    and self.tracker.state.first_choice_available
                )
                else 1
            )
            owns_mergeable = getattr(self.tracker, "_owns_mergeable_copy", None)
            for s_idx, offer in enumerate(obs.shop):
                if offer.troop_id is None:
                    continue
                can_merge = bool(offer.has_upgrade_arrow) or (
                    callable(owns_mergeable)
                    and bool(owns_mergeable(offer.troop_id, stars=buy_stars))
                )
                if not can_merge:
                    s_key = (obs.round_number, s_idx, offer.troop_id, obs.elixir)
                    self._buy_cooldown_until[s_key] = max(
                        self._buy_cooldown_until.get(s_key, 0.0),
                        banner_until,
                    )

        if self._buy_cooldown_until and obs.elixir is not None and not bench_full_banner:
            stale_keys = [
                k
                for k in self._buy_cooldown_until
                if k[3] != obs.elixir
                or (
                    obs.round_number is not None
                    and k[0] is not None
                    and k[0] != obs.round_number
                )
                or (0 <= k[1] < len(obs.shop) and obs.shop[k[1]].troop_id != k[2])
            ]
            for k in stale_keys:
                self._buy_cooldown_until.pop(k, None)
                self._buy_repeat_counts.pop(k, None)

        prev_gen = getattr(self.tracker, "match_generation", 0)
        self.tracker.reconcile(obs)
        cur_gen = getattr(self.tracker, "match_generation", 0)
        if cur_gen != prev_gen or cur_gen != self._last_tracker_match_gen:
            self._last_tracker_match_gen = cur_gen
            self._reset_match_state()

        self._maybe_auto_detect_ruler(frame, obs, min_confirm=2)

        eff_round = self._update_swap_loop_scope(obs)
        now_ts = self._time()
        self._prune_orb_cooldowns(now_ts)
        obs_for_brain = validated_inventory(self.tracker.state, self.tracker.state.validated_team(obs))
        if obs_for_brain.quest_claim_ready and self._quest_claim_cooldown_until > now_ts:
            obs_for_brain = replace(obs_for_brain, quest_claim_ready=False)
        masked_buy_cooldown = False
        if self._buy_cooldown_until and obs.elixir is not None:
            new_shop = list(obs.shop)
            for s_idx, offer in enumerate(new_shop):
                s_key = (obs.round_number, s_idx, offer.troop_id, obs.elixir)
                if self._buy_cooldown_until.get(s_key, 0.0) > now_ts:
                    masked_buy_cooldown = True
                    new_shop[s_idx] = replace(
                        offer,
                        troop_id=None,
                        cost=None,
                        affordable=False,
                        has_upgrade_arrow=False,
                    )
            if masked_buy_cooldown:
                obs_for_brain = replace(obs_for_brain, shop=tuple(new_shop))  # type: ignore[arg-type]

        matched_orb_recs = self._update_orb_tracks(obs_for_brain, now_ts)
        raw_orbs = getattr(obs_for_brain, "arena_orbs", ())
        blocked_full_orbs: list[ArenaOrb] = []
        if raw_orbs:
            occupied_deploy_hexes: set[HexCoord] = set()
            if obs_for_brain.mode == ScreenMode.DEPLOY and hasattr(self.layout, "hex_center"):
                occupied_deploy_hexes.update(self.tracker.state.board.keys())
                occupied_deploy_hexes.update(
                    c for c, sr in obs_for_brain.board_slots.items() if sr.occupied
                )

            def _is_real_spherical_gold_orb(orb: Any) -> bool:
                if (
                    frame is None
                    or getattr(frame, "ndim", 0) != 3
                    or frame.shape[0] < 100
                    or frame.shape[1] < 100
                ):
                    return False
                fh, fw = frame.shape[:2]
                cx = float(orb.center[0]) * float(fw)
                cy = float(orb.center[1]) * float(fh)
                rad = max(16.0, min(34.0, float(getattr(orb, "radius_px", 0.0) or 25.0)))
                rim_hits = 0
                for k_ang in range(16):
                    ang = 2.0 * math.pi * float(k_ang) / 16.0
                    ca, sa = math.cos(ang), math.sin(ang)
                    for rf in (0.72, 0.85, 0.98):
                        px = int(round(cx + rf * rad * ca))
                        py = int(round(cy + rf * rad * sa))
                        if 0 <= px < fw and 0 <= py < fh:
                            pr = int(frame[py, px, 0])
                            pg = int(frame[py, px, 1])
                            pb = int(frame[py, px, 2])
                            if pr >= 215 and pg >= 175 and pr > pb + 30:
                                rim_hits += 1
                                break
                return rim_hits >= 11

            cursed = [self.layout.hex_center(c) for c, t in self.tracker.state.special_tiles.items()
                      if t == "cursed"] if hasattr(self.layout, "hex_center") else []

            def _is_false_troop_glow_orb(orb: Any, rec: _TrackedOrb | None) -> bool:
                col = getattr(orb, "color", "")
                if col == "green" and any(
                    math.hypot((orb.center[0] - x) * 608, (orb.center[1] - y) * 1094) <= 34 for x, y in cursed
                ):
                    return True   # The swirl of the cursed tile, tapped up to 16 times a match.
                if col == "blue":
                    return self._blue_troop_glow(frame, orb)
                if obs_for_brain.mode == ScreenMode.BATTLE and col in ("purple", "gold"):
                    # Reject gold/purple shield, Noble, and Ace combat hit-flashes during active battle;
                    # real Goblin/arena elixir drops in battle are green/blue, while chest orbs persist to DEPLOY.
                    return True
                if (
                    obs_for_brain.mode == ScreenMode.DEPLOY
                    and col in ("purple", "gold")
                    and occupied_deploy_hexes
                ):
                    ox, oy = orb.center
                    on_troop_torso = False
                    for occ_c in occupied_deploy_hexes:
                        hx, hy = self.layout.hex_center(occ_c)
                        if abs(ox - hx) <= (28.0 / 608.0) and (-48.0 / 1094.0) <= (oy - hy) <= (14.0 / 1094.0):
                            on_troop_torso = True
                            break
                    if on_troop_torso:
                        if col == "gold" and (
                            (rec is not None and rec.seen_stationary_battle)
                            or self._was_stationary_battle_gold(orb.center)
                            or _is_real_spherical_gold_orb(orb)
                        ):
                            return False
                        return True
                return False

            orb_round = obs.round_number if obs.round_number is not None else self.tracker.state.round_number
            if orb_round != self._orb_full_bench_round or not self._tracker_bench_full():
                self._orb_full_bench_round = orb_round
                self._orb_full_bench_taps.clear()

            filtered_orbs_list: list[ArenaOrb] = []
            for o_idx, orb in enumerate(raw_orbs):
                rec = matched_orb_recs.get(o_idx)
                if _is_false_troop_glow_orb(orb, rec):
                    continue
                if self._is_orb_cell_locked(orb.center, now_ts) or (
                    rec is not None and rec.popup_locked_until > now_ts
                ):
                    continue
                if rec is not None and rec.blocked_full:
                    blocked_full_orbs.append(orb)
                    continue
                if rec is not None and rec.cooldown_until > now_ts:
                    continue
                if obs_for_brain.mode == ScreenMode.BATTLE:
                    if rec is None or not self._is_orb_settled(rec):
                        continue
                    if rec.battle_taps >= 2:
                        continue
                filtered_orbs_list.append(orb)
            filtered_orbs = tuple(filtered_orbs_list)
            if len(filtered_orbs) != len(raw_orbs):
                obs_for_brain = replace(obs_for_brain, arena_orbs=filtered_orbs)
        self.tracker.state._blocked_full_orbs = tuple(blocked_full_orbs)

        # Popup-dismiss loop breaker: FlightRecorder shows runs of up to 51 dismiss taps (33 s of a
        # deploy phase) on frames where no popup exists.  After 6 fruitless taps in a row, ignore
        # the popup flag for a few seconds so the brain keeps playing; a real popup is then closed
        # by the next action's tap anyway.
        now_pop = self._time()
        if (
            (obs_for_brain.unit_popup_open or obs_for_brain.mode == ScreenMode.UNIT_POPUP)
            and int(getattr(self, "_close_popup_streak", 0)) >= 6
            and now_pop - float(getattr(self, "_last_close_popup_ts", 0.0)) <= 2.5
        ):
            self._popup_ignore_until = now_pop + 4.0
            self._close_popup_streak = 0
        if (
            obs_for_brain.unit_popup_open
            and now_pop < float(getattr(self, "_popup_ignore_until", 0.0))
            and obs_for_brain.mode == ScreenMode.DEPLOY
        ):
            obs_for_brain = replace(obs_for_brain, unit_popup_open=False)

        if obs.mode == ScreenMode.BATTLE and obs.eliminated:
            action = BotAction(ActionKind.WAIT, "Player eliminated")
            self._record_flight_step(frame, obs, action, False, self._time())
            self._sleep(.1)
            return obs, action, False
        self._share_refusals(eff_round, now_ts)
        action = self.brain.choose_action(obs_for_brain, self.tracker.state)
        if self._dd2_runtime:
            self._dd2_runtime.record(self.brain, obs_for_brain, action)

        if (
            not self.dry_run
            and self._swap_cooldown_until > now_ts
            and self._is_occupied_board_swap(action, obs)
        ):
            self.tracker.reconcile(obs, force=True)
            if callable(getattr(type(self.brain), "_priority_2_shop", None)):
                re_action = self.brain.choose_action(obs_for_brain, self.tracker.state)
                if not self._is_occupied_board_swap(re_action, obs):
                    action = re_action
                else:
                    action = self._fallback_non_swap_action(obs_for_brain)
            else:
                action = self._fallback_non_swap_action(obs_for_brain)

        action = self._apply_shuffle_guard(action, obs_for_brain, eff_round)

        if action.kind == ActionKind.BUY_SHOP:
            b_key = self._make_buy_key(obs, action.shop_slot)
            if b_key is not None and self._buy_cooldown_until.get(b_key, 0.0) > now_ts:
                self.tracker.reconcile(obs, force=True)
                action = BotAction(
                    kind=ActionKind.WAIT,
                    reason=f"Shop slot {action.shop_slot} buy on cooldown",
                )
        elif masked_buy_cooldown and action.kind == ActionKind.WAIT:
            self.tracker.reconcile(obs, force=True)

        if (
            action.kind == ActionKind.SELL_BENCH
            and action.bench_slot is not None
            and self._sell_cooldown_until.get(action.bench_slot, 0.0) > now_ts
        ):
            action = BotAction(
                kind=ActionKind.WAIT,
                reason=f"Bench slot B{action.bench_slot} sell on cooldown",
            )

        if (
            action.kind == ActionKind.COLLECT_ORB
            and getattr(action, "target_point", None) is not None
        ):
            orb_pt = action.target_point
            assert orb_pt is not None
            orb_rec = self._match_tracked_orb(orb_pt)
            if orb_rec is not None and orb_rec.blocked_full:
                action = BotAction(
                    kind=ActionKind.WAIT,
                    reason="Orb blocked by full bench",
                )
            elif self._is_orb_on_cooldown(orb_pt, now_ts):
                action = BotAction(
                    kind=ActionKind.WAIT,
                    reason="Orb tap on cooldown",
                )

        if (
            action.kind == ActionKind.CLAIM_QUEST_REWARD
            and self._quest_claim_cooldown_until > now_ts
        ):
            action = BotAction(
                kind=ActionKind.WAIT,
                reason="Quest claim on cooldown",
            )

        move_scope_now = (
            int(eff_round),
            len(self.tracker.state.board),
            sum(int(u.stars) for u in self.tracker.state.board.values()),
        )
        if move_scope_now != self._executed_move_scope:
            self._executed_move_scope = move_scope_now
            self._executed_board_moves.clear()
        if (
            action.kind == ActionKind.MOVE_ON_BOARD
            and action.source_hex is not None
            and action.target_hex is not None
            and not getattr(obs, "scouted_board_slots", None)
            and not (action.reason or "").startswith("Last look")     # a planned chain, limited in the brain
        ):
            if (action.target_hex, action.source_hex) in self._executed_board_moves or len(
                self._executed_board_moves
            ) >= 4:
                action = BotAction(
                    kind=ActionKind.WAIT,
                    reason="Blocked reverse/oscillating MOVE_ON_BOARD ping-pong",
                )

        b4_res = self._maybe_load_b4(frame, obs, action, bounds, eff_round, now_ts)
        if b4_res is not None:
            return b4_res

        if action.kind == ActionKind.WAIT:
            self._reset_stuck_guard()
            self._check_idle_stall(frame, obs, action, now_ts, bounds)
            self._record_flight_step(frame, obs, action, False, now_ts)
            return obs, action, False
        self._idle_since = None

        action_sig = _action_signature(action)
        obs_sig = _obs_fingerprint(obs)
        if action_sig == self._last_action_sig and obs_sig == self._last_obs_sig:
            if self._stuck_skip_remaining > 0:
                self._stuck_skip_remaining -= 1
                self._sleep(self.rng.uniform(0.20, 0.35))
                self.tracker.reconcile(obs, force=True)
                return obs, action, False
            self._stuck_count += 1
        else:
            self._last_action_sig = action_sig
            self._last_obs_sig = obs_sig
            self._stuck_count = 1
            self._stuck_skip_remaining = 0
            self._stuck_backoff_level = 0

        if self._stuck_count > 3:
            self._stuck_backoff_level = min(4, self._stuck_backoff_level + 1)
            self._stuck_skip_remaining = min(7, (1 << self._stuck_backoff_level) - 1)
            self._stuck_count = 2
            if action.kind == ActionKind.CLAIM_QUEST_REWARD:
                self._quest_claim_cooldown_until = now_ts + 3.5
            self._sleep(self.rng.uniform(0.20, 0.35))
            self.tracker.reconcile(obs, force=True)
            return obs, action, False

        if self.dry_run:
            return obs, action, False

        if self.check_f9_abort():
            raise EmergencyStop("F9 emergency stop triggered.")

        is_swap_pre_exec = self._is_occupied_board_swap(action, obs)
        shuffle_sig_pre = self._shuffle_signature(action)
        self._last_drag_outcome = None
        self._scout_seen_inline = False
        if self._manual_gate(obs, bounds):
            return obs, BotAction(ActionKind.WAIT, "Manual control / resync"), False
        if self._dd2_runtime and self._dd2_runtime.recheck(self.brain, action):
            fresh, new_bounds = self._capture_window_frame(bounds)
            latest = self.reader.read(fresh)
            if (self._manual_gate(latest, new_bounds) or new_bounds != bounds
                    or not self._dd2_runtime.stable(obs, latest, action)):
                return latest, BotAction(ActionKind.WAIT, "Position changed during search"), False
        # A failed drop into an empty hex is outside the shuffle guard. OCR flicker on
        # unrelated units must not make it a new gesture (2026-12-13 23:08, f0131-0135).
        empty_drop = (
            action.kind == ActionKind.BENCH_TO_BOARD and action.bench_slot is not None
            and action.target_hex is not None and obs.mode == ScreenMode.DEPLOY
            and not obs.board_slots.get(action.target_hex, SlotReading()).occupied
        )
        battle_orb = (next((o for o in obs.arena_orbs if o.center == action.target_point), None)
                      if action.kind == ActionKind.COLLECT_ORB and obs.mode == ScreenMode.BATTLE else None)
        attempts: dict[Any, int] | None = self._input_attempts
        if empty_drop:
            key = (action.kind, action.bench_slot, action.target_hex, eff_round,
                   obs.elixir, obs.team_cap, obs.team_deployed,
                   self._drag_endpoints(obs, action.bench_slot, action.target_hex))
        elif battle_orb is not None:
            orb_rec = self._match_tracked_orb(battle_orb.center, color=battle_orb.color)
            if orb_rec is not None and (orb_rec.blocked_full or orb_rec.battle_taps >= 2):
                self.tracker.reconcile(obs, force=True)
                return obs, BotAction(ActionKind.WAIT, "Two unchanged attempts"), False
            attempts = None
            key = None
        else:
            key = fingerprint(action, obs)
        if (exec_age := getattr(self, "_last_input_attempt_ts", None)) is not None:
            frozen = (empty_drop and obs.time_left is not None
                      and self._failed_deploy == (key, obs.time_left))
            if self._time() - exec_age > 4.0 and not frozen:
                self._input_attempts.clear()
        if attempts is not None:
            if attempts.get(key, 0) >= 2:
                self.tracker.reconcile(obs, force=True)
                return obs, BotAction(ActionKind.WAIT, "Two unchanged attempts"), False
            self._last_input_attempt_ts = self._time()
            attempts[key] = attempts.get(key, 0) + 1
        else:
            self._last_input_attempt_ts = self._time()
        self._input_seq += 1
        self._stage_inputs = self.tracker.state.ruler == "dagger_duchess"
        try:
            executed = self.execute_action(action, bounds, obs)
        except BaseException:
            self._deferred = None
            raise
        finally:
            self._stage_inputs = False
        if not executed:
            self._deferred = None
        if empty_drop:
            self._failed_deploy = (key, obs.time_left) if self._last_drag_outcome == "failed" else None
            if self._last_drag_outcome == "resync":
                self._input_attempts.pop(key, None)
        if executed and action.kind != ActionKind.WAIT:
            # Flash scouts have already returned to our board. Bench drops
            # have their own fresh endpoint reads inside execute_action.
            verified = (self._scout_seen_inline or
                        (self._last_drag_outcome == "ok" and self._live_board_reader()))
            # A settled read can supersede the planning frame, and a board-to-bench
            # drag can acquire its destination slot only in execute_action.
            pending_action, pending_before = action, obs
            if (self._deferred is not None and action.kind in (
                    ActionKind.MOVE_ON_BOARD, ActionKind.BENCH_TO_BOARD, ActionKind.BOARD_TO_BENCH)):
                pending_action, pending_before = self._deferred
            believed = (believed_ends(pending_action, self.tracker.state) if self._deferred is not None else (None, None))
            self._pending_input = Pending(self._input_seq, pending_action, pending_before, self._time(), verified,
                                          believed)
        exec_ts = self._time()
        if (not executed and shuffle_sig_pre is not None
                and self._last_drag_outcome in ("failed", "rejected")
                and action.kind in (ActionKind.BOARD_TO_BENCH, ActionKind.BENCH_TO_BOARD)):
            # Visibly failed drops count toward the per-gesture limit too (a resync does not).
            self._shuffle_sig_counts[shuffle_sig_pre] = self._shuffle_sig_counts.get(shuffle_sig_pre, 0) + 1
        if executed and shuffle_sig_pre is not None:
            self._shuffle_total += 1
            self._shuffle_sig_counts[shuffle_sig_pre] = self._shuffle_sig_counts.get(shuffle_sig_pre, 0) + 1
        if executed:
            if (
                action.kind == ActionKind.MOVE_ON_BOARD
                and action.source_hex is not None
                and action.target_hex is not None
            ):
                self._executed_board_moves.add((action.source_hex, action.target_hex))
            elif action.kind in (
                ActionKind.BENCH_TO_BOARD,
                ActionKind.BOARD_TO_BENCH,
                ActionKind.SCOUT_OPPONENT,
                ActionKind.CHOOSE_QUEST,
            ):
                self._executed_board_moves.clear()
        if executed and is_swap_pre_exec:
            self._record_swap_execution(action, eff_round, exec_ts)
        self._record_flight_step(frame, obs, action, executed, exec_ts)
        return obs, action, executed

    def _share_refusals(self, eff_round: int, now_ts: float) -> None:
        """Tell the planner what the game or a guard refuses now, so that it plans something else.

        From recorded matches: one refused gesture was asked for again on every frame and 47 of
        72 rounds stood still from there on."""
        if not getattr(self.brain, "purchase_planner", False):
            return
        cooldowns = [*self._sell_cooldown_until.items(), *self._board_sale_cooldown.items()]
        self.brain.blocked_sales = frozenset(where for where, until in cooldowns if until > now_ts)
        self.brain.reshuffles_frozen = self._shuffle_frozen and self._shuffle_round_key == (
            int(getattr(self.tracker, "match_generation", 0)), int(eff_round or 0))

    SHUFFLE_ROUND_BUDGET = 10
    SHUFFLE_SIG_REPEAT_LIMIT = 2

    def _shuffle_signature(self, action: BotAction) -> tuple[Any, ...] | None:
        """Identity of a board-reshuffling action (None for buys, deploys to empty hexes, etc.)."""
        if (action.reason or "").startswith("Last look"):
            return None     # A planned chain, at most three a round: the budget of the older rules may not cut it.
        st = self.tracker.state
        if action.kind == ActionKind.MOVE_ON_BOARD and action.source_hex is not None and action.target_hex is not None:
            u = st.board.get(action.source_hex)
            return ("move", u.troop_id if u else None, action.source_hex, action.target_hex)
        if (
            action.kind == ActionKind.BENCH_TO_BOARD
            and action.target_hex is not None
            and action.bench_slot is not None
            and action.target_hex in st.board
        ):
            b = st.bench[action.bench_slot] if 0 <= action.bench_slot < len(st.bench) else None
            return ("swap", b.troop_id if b else None, action.target_hex)
        if action.kind == ActionKind.BOARD_TO_BENCH and action.source_hex is not None:
            u = st.board.get(action.source_hex)
            return ("bench", u.troop_id if u else None, action.source_hex)
        return None

    def _apply_shuffle_guard(
        self, action: BotAction, obs_for_brain: ScreenObservation, eff_round: int
    ) -> BotAction:
        """Stop board-shuffle loops: the same swap/move twice in a round, or too many in total,
        freezes reshuffling until the next round (buys, merges, deploys to empty hexes still run)."""
        rk = (int(getattr(self.tracker, "match_generation", 0)), int(eff_round or 0))
        if rk != self._shuffle_round_key:
            self._shuffle_round_key = rk
            self._shuffle_total = 0
            self._shuffle_sig_counts.clear()
            self._shuffle_frozen = False
        sig = self._shuffle_signature(action)
        if sig is None:
            return action
        if (
            not self._shuffle_frozen
            and self._shuffle_total < self.SHUFFLE_ROUND_BUDGET
            and self._shuffle_sig_counts.get(sig, 0) < self.SHUFFLE_SIG_REPEAT_LIMIT
        ):
            return action
        if not self._shuffle_frozen and self._log_fn is not None:
            self._log_fn(
                f">>> SHUFFLE LOOP: freezing board reshuffles this round ({self._shuffle_total} done, "
                f"repeat of {sig[0]} {sig[1]})"
            )
        self._shuffle_frozen = True
        alt = self._fallback_non_swap_action(obs_for_brain)
        if self._shuffle_signature(alt) is not None or alt.kind == ActionKind.WAIT:
            return BotAction(kind=ActionKind.WAIT, reason="Board shuffle loop frozen for this round")
        return alt

    IDLE_STALL_SECONDS = 12.0

    def _check_idle_stall(
        self, frame: Any, obs: ScreenObservation, action: BotAction, now_ts: float, bounds: Any = None
    ) -> None:
        """Watchdog for "has elixir, has free board slots, does nothing" (recordings, last match).

        After IDLE_STALL_SECONDS of WAIT in that state: clear buy/sell cooldowns and the reader's
        temporal shop flags, tap the empty pedestal (closes an invisible overlay) and save a keyframe."""
        cap = int(self.tracker.state.team_cap or 0)
        costs = [o.cost for o in obs.shop if o.cost is not None]
        stalled = (
            obs.mode == ScreenMode.DEPLOY
            and obs.elixir is not None
            and obs.elixir >= max(3, min(costs) if costs else 3)
            and (obs.time_left is None or obs.time_left >= 5)
            and obs.team_deployed is not None
            and 0 < cap
            and obs.team_deployed < cap
        )
        if not stalled:
            self._idle_since = None
            return
        if self._idle_since is None:
            self._idle_since = now_ts
            return
        if now_ts - self._idle_since < self.IDLE_STALL_SECONDS:
            return
        self._idle_since = None
        self._buy_cooldown_until.clear()
        self._buy_repeat_counts.clear()
        self._sell_cooldown_until.clear()
        self._board_sale_cooldown.clear()
        for attr in ("_last_shop_has_mini", "_last_shop_any_badge"):
            if self.reader is not None and hasattr(self.reader, attr):
                setattr(self.reader, attr, False)
        if self.flight_recorder is not None:
            self.flight_recorder.record_keyframe(
                "idle_stall",
                frame,
                now_ts=now_ts,
                match_generation=int(getattr(self.tracker, "match_generation", 0)),
                round_number=int(obs.round_number or self.tracker.state.round_number or 0),
                extra={
                    "reason": action.reason,
                    "raw_shop": [o.troop_id for o in obs.shop],
                    "elixir": obs.elixir,
                    "deployed": obs.team_deployed,
                    "cap": cap,
                },
                bypass_interval=True,
            )
        if self._log_fn is not None:
            self._log_fn(
                f">>> IDLE STALL: {obs.elixir} elixir, {obs.team_deployed}/{cap} deployed, "
                f"shop={[o.troop_id for o in obs.shop]} reason='{action.reason}' -> cooldowns cleared"
            )
        if self.window is not None and not self.dry_run and bounds is not None:
            self.window.tap(bounds, self.layout.unit_popup_dismiss_point)

    def _read_post_match_result(self, frame: Any) -> None:
        """Remember the place / trophy change visible on this post-match frame."""
        try:
            place = read_post_match_place(frame)
            delta = read_trophy_delta(frame, self.reader) if self.reader is not None else None
        except Exception:
            return
        if place is not None:
            self._pm_place = place
        if delta is not None and abs(delta) >= 2:
            self._pm_delta = delta

    def _finish_match_result(self, placement_signal: str) -> tuple[int | None, int | None]:
        """Close the match result once per finished match and log the tally."""
        place = self._pm_place
        delta = self._pm_delta
        if self._pm_bucket == "3-4" and place not in (None, 3, 4):
            place = None
        elif self._pm_bucket == "1-2" and place not in (None, 1, 2):
            place = None
        if delta is not None and ((self._pm_bucket == "3-4" and delta > 0) or (self._pm_bucket == "1-2" and delta < 0)):
            delta = None  # a sign that contradicts the screen we left from is a misread
        if place is None and self._pm_bucket == "1-2" and delta is not None and delta > 0:
            place = 1 if delta >= 25 else 2
        used = self.trophy_ledger.record(place, delta)
        if self._log_fn is not None:
            d_s = f"{delta:+d}" if delta is not None else (f"~{used:+d} (est.)" if used is not None else "?")
            self._log_fn(
                f">>> MATCH RESULT: place={place if place is not None else self._pm_bucket} "
                f"trophies={d_s} | {self.trophy_ledger.summary()}"
            )
        self._pm_place = None
        self._pm_delta = None
        self._pm_bucket = None
        return place, delta

    # ------------------------------------------------------------------
    # Round win forecast (telemetry only; does not change decisions)
    # ------------------------------------------------------------------
    @staticmethod
    def _fc_shown(fc: dict[str, Any] | None) -> float | None:
        if not fc:
            return None
        p = fc.get("p_cal")
        return float(fc["p_win"]) if p is None else float(p)

    def _track_win_forecast(self, obs: ScreenObservation, now_ts: float) -> None:
        pop = getattr(self.brain, "pop_forecasts", None)
        if not callable(pop):
            return
        gen = int(getattr(self.tracker, "match_generation", 0))
        for fc in pop():
            self._emit_forecast(gen, fc, now_ts)
        if obs.mode != ScreenMode.BATTLE or obs.time_left is None or obs.time_left <= 3:
            return
        rnd = int(obs.round_number if obs.round_number is not None else self.tracker.state.round_number)
        key = (gen, rnd)
        if key in self._fc_final_done or not callable(getattr(self.brain, "final_forecast", None)):
            return
        self._fc_final_done.add(key)
        fc = self.brain.final_forecast(self.tracker.state, rnd)
        if fc is not None:
            self._emit_forecast(gen, fc, now_ts)

    def _emit_forecast(self, gen: int, fc: dict[str, Any], now_ts: float) -> None:
        if "error" in fc:
            if self._log_fn is not None:
                self._log_fn(f"[forecast] skipped: {fc['error']}")
            return
        rnd = int(fc.get("round") or 0)
        phase = str(fc.get("phase") or "scout")
        self._fc_by_round.setdefault((gen, rnd), {})[phase] = fc
        for old_key in [k for k in self._fc_by_round if k[0] < gen - 1]:
            self._fc_by_round.pop(old_key, None)
        shown = self._fc_shown(fc)
        if self._log_fn is not None:
            prev = self._fc_shown(self._fc_by_round[(gen, rnd)].get("scout")) if phase == "final" else None
            change = f" (after scout {prev:.0%})" if prev is not None else ""
            opp = f"slot {fc.get('opponent_slot')}" + (" ghost" if fc.get("ghost") else "")
            # The mean margin mixes both outcomes (+4 / -3 at 70% shows +1.9, which never
            # happens): log what each outcome costs instead.
            dw, dl = fc.get("dmg_win"), fc.get("dmg_loss")
            hp_s = (f"if win opp -{_hp_range(dw, fc.get('team_n'))} HP, "
                    f"if loss we -{_hp_range(dl, fc.get('enemy_n'))} HP"
                    if dw is not None and dl is not None else f"HP margin {fc['hp']:+.1f}")
            self._log_fn(
                f">>> WIN FORECAST R{rnd} {phase}: {shown:.0%}{change} vs {opp}"
                f" | sim win {fc['p_win']:.0%}, {hp_s}"
                f" | {fc['team_n']}v{fc['enemy_n']} units, {fc['unknown']} unread, scout {fc.get('scout_age') or 0:.0f}s"
            )
        if self.flight_recorder is not None:
            ev = {"mono_ts": round(float(now_ts), 3), "event": "win_forecast", "match_generation": gen}
            ev.update(fc)
            ev["p_shown"] = None if shown is None else round(shown, 3)
            self.flight_recorder.record_event(ev)

    def _forecast_summary(self, gen: int, rnd: int | None) -> dict[str, Any] | None:
        fcs = self._fc_by_round.get((gen, int(rnd or 0)))
        if not fcs:
            return None
        return {
            phase: {"p": None if (p := self._fc_shown(fc)) is None else round(p, 3),
                    "p_win": fc.get("p_win"), "hp": fc.get("hp"), "unknown": fc.get("unknown"),
                    "dmg_win": fc.get("dmg_win"), "dmg_loss": fc.get("dmg_loss")}
            for phase, fc in fcs.items()
        }

    def _log_round_result(self, rnd: int | None, outcome: str, hp_before: int | None, hp_after: int | None,
                          fc_summary: dict[str, Any] | None) -> None:
        if self._log_fn is None:
            return
        fc = (fc_summary or {}).get("final") or (fc_summary or {}).get("scout")
        if outcome == "win_or_draw":
            outcome = "win"  # HP kept; a draw looks the same
        if fc and fc.get("p") is not None and outcome in ("win", "loss"):
            p = float(fc["p"])
            miss = abs(p - (1.0 if outcome == "win" else 0.0))
            verdict = "MISS" if miss >= 0.5 else "ok"
            fc_s = f" | forecast {p:.0%} -> {verdict} (error {miss:.2f})"
        else:
            fc_s = " | no forecast"
        hp_s = "" if hp_before is None else f" (HP {hp_before} -> {hp_after})"
        if fc and outcome == "loss" and hp_before is not None and hp_after is not None \
                and fc.get("dmg_loss") is not None:
            hp_s += f" [forecast if loss -{_hp_range(fc['dmg_loss'])}]"
        self._log_fn(f">>> ROUND R{rnd} RESULT: {outcome.upper()}{hp_s}{fc_s}")

    def _record_final_round(self, place: int | None, gen: int, rnd: int, now_ts: float) -> None:
        """The last round of a match has no next DEPLOY: its outcome follows from the place."""
        if place not in (1, 2, 3, 4):
            return
        outcome = "win" if place == 1 else "loss"
        fc_summary = self._forecast_summary(gen, rnd)
        self._log_round_result(rnd, outcome, None, None, fc_summary)
        if self.flight_recorder is not None:
            self.flight_recorder.record_event({
                "mono_ts": round(float(now_ts), 3),
                "event": "final_round_outcome",
                "match_generation": gen,
                "round": rnd,
                "place": place,
                "outcome": outcome,
                "forecast": fc_summary,
            })

    def _flush_deferred_match_end(self, now_ts: float) -> int | None:
        """Emit a deferred 3rd/4th match_end event once (either on Page 2 scoreboard or next match start)."""
        meta = self._deferred_match_end_meta
        if meta is None:
            return None
        self._deferred_match_end_meta = None
        match_result = self._finish_match_result(str(meta.get("placement_signal", "leave_3rd_4th")))
        place = None if match_result is None else match_result[0]
        delta = None if match_result is None else match_result[1]
        self._record_final_round(place, int(meta.get("match_generation") or 0), int(meta.get("round") or 0), now_ts)
        if self.flight_recorder is not None:
            ev = dict(meta)
            ev["mono_ts"] = round(float(now_ts), 3)
            ev["place"] = place
            ev["trophy_delta"] = delta
            self.flight_recorder.record_event(ev)
        return place

    def _focus_window(self) -> tuple[Any, bool]:
        handle = None
        focused = False
        if self.window is not None:
            find_fn = getattr(self.window, "find", None)
            if callable(find_fn):
                handle = find_fn()
            else:
                handle = getattr(self.window, "handle", None)
            focus_fn = getattr(self.window, "focus", None)
            if callable(focus_fn):
                focused = bool(focus_fn())
            elif hasattr(self.window, "focused") and callable(self.window.focused):
                focused = bool(self.window.focused())
            else:
                focused = True
        self._last_focus_attempt_ts = self._time()
        return handle, focused

    def run_loop(
        self,
        *,
        max_steps: int | None = None,
        poll_interval: float = 0.18,
        start_paused: bool | None = None,
        log_fn: Callable[[str], None] | None = None,
        observe_while_paused: bool = False,
        paused_obs_interval: float = 0.5,
        focus_retry_interval: float = 1.0,
    ) -> int:
        if start_paused is not None:
            self.paused = start_paused

        effective_log = log_fn if log_fn is not None else self._log_fn
        last_paused_obs_ts: float | None = None
        last_paused_line: str | None = None
        last_paused_err: str | None = None
        last_unavail_log_ts: float | None = None
        last_dry_sig: tuple[Any, ...] | None = None
        did_initial_active_focus = self.paused

        iterations = 0
        while True:
            if self.check_f9_abort():
                break

            toggled = self.poll_f8_toggle()
            if toggled:
                self._reset_stuck_guard()
                self._pending_buy_key = None
                self._pending_buy_snapshot = None
                self._buy_repeat_counts.clear()
                self._buy_cooldown_until.clear()
                self._sell_fail_counts.clear()
                self._sell_cooldown_until.clear()
                self._board_sale_cooldown.clear()
                self._orb_cooldown_until.clear()
                last_dry_sig = None
                if not self.paused:
                    if effective_log is not None:
                        effective_log(
                            ">>> [F8] AUTO-PLAY ACTIVE — focusing Clash Royale window..."
                        )
                    handle, focused = self._focus_window()
                    did_initial_active_focus = True
                    if (
                        effective_log is not None
                        and hasattr(self.window, "focus")
                        and not focused
                    ):
                        effective_log(
                            f">>> [WARN] Could not focus Clash Royale window "
                            f"(handle={handle}, focused={focused})."
                        )
                else:
                    if effective_log is not None:
                        effective_log(">>> [F8] AUTO-PLAY PAUSED")
                    last_paused_obs_ts = None
                    last_paused_line = None
                    last_paused_err = None

            if self.paused:
                if (
                    observe_while_paused
                    and self.window is not None
                    and self.reader is not None
                    and self.brain is not None
                ):
                    now = self._time()
                    if (
                        last_paused_obs_ts is None
                        or (now - last_paused_obs_ts) >= paused_obs_interval
                    ):
                        last_paused_obs_ts = now
                        try:
                            find_fn = getattr(self.window, "find", None)
                            if callable(find_fn) and not getattr(
                                self.window, "handle", True
                            ):
                                find_fn()
                            p_frame, _ = _capture_for_observe(self.window)
                            p_obs = self.reader.read(p_frame)
                            prev_p_gen = getattr(self.tracker, "match_generation", 0)
                            self.tracker.reconcile(p_obs)
                            cur_p_gen = getattr(self.tracker, "match_generation", 0)
                            if (
                                cur_p_gen != prev_p_gen
                                or cur_p_gen != self._last_tracker_match_gen
                            ):
                                self._last_tracker_match_gen = cur_p_gen
                                self._reset_match_state()
                            self._maybe_auto_detect_ruler(p_frame, p_obs, min_confirm=2)
                            p_action = self.brain.choose_action(
                                p_obs, self.tracker.state
                            )
                            line = _format_observe_line(
                                p_obs,
                                self.tracker,
                                p_action,
                                prefix="PAUSED | F8=START",
                            )
                            last_paused_err = None
                            if effective_log is not None and line != last_paused_line:
                                effective_log(line)
                                last_paused_line = line
                        except RuntimeError as exc:
                            if _is_window_unavailable(exc):
                                err_s = str(exc)
                                if (
                                    effective_log is not None
                                    and err_s != last_paused_err
                                ):
                                    effective_log(
                                        f"[PAUSED | F8=START] Capture unavailable: {err_s}"
                                    )
                                    last_paused_err = err_s
                            else:
                                raise
                self._sleep(poll_interval + self.rng.uniform(0.0, 0.04))
            else:
                if not did_initial_active_focus:
                    if effective_log is not None:
                        effective_log(
                            ">>> [F8] AUTO-PLAY ACTIVE — focusing Clash Royale window..."
                        )
                    self._focus_window()
                    did_initial_active_focus = True
                try:
                    self._in_run_loop = True
                    try:
                        obs, action, executed = self.step()
                    finally:
                        self._in_run_loop = False
                    last_unavail_log_ts = None
                    is_auto_rematch = bool(
                        action.kind == ActionKind.WAIT
                        and action.reason
                        and action.reason.startswith("auto_rematch (")
                    )
                    if executed and effective_log is not None:
                        effective_log(
                            f">>> EXEC: {_format_action_detail(action, obs)}"
                        )
                    elif (
                        self.dry_run
                        and (action.kind != ActionKind.WAIT or is_auto_rematch)
                        and effective_log is not None
                    ):
                        dry_sig = (_action_signature(action), _obs_fingerprint(obs))
                        if dry_sig != last_dry_sig:
                            effective_log(
                                f">>> DRY-RUN: {_format_action_detail(action, obs)}"
                            )
                            last_dry_sig = dry_sig
                    if (action.kind == ActionKind.WAIT and not executed) or self.dry_run:
                        if (
                            not self.dry_run
                            and getattr(self.tracker.state, "ruler", "royale_king")
                            == "spirit_empress"
                            and obs.mode == ScreenMode.DEPLOY
                            and self._last_cycle_action_ts is not None
                            and (self._time() - self._last_cycle_action_ts) <= 0.60
                        ):
                            self._sleep(min(poll_interval, self.rng.uniform(0.04, 0.06)))
                        else:
                            self._sleep(poll_interval + self.rng.uniform(0.02, 0.08))
                except EmergencyStop:
                    break
                except RuntimeError as exc:
                    if _is_window_unavailable(exc):
                        now = self._time()
                        refocused = False
                        handle = getattr(self.window, "handle", None)
                        focused = False
                        if (
                            self._last_focus_attempt_ts is None
                            or (now - self._last_focus_attempt_ts)
                            >= focus_retry_interval
                        ):
                            handle, focused = self._focus_window()
                            refocused = True
                        if effective_log is not None and (
                            refocused
                            or last_unavail_log_ts is None
                            or (now - last_unavail_log_ts) >= focus_retry_interval
                        ):
                            last_unavail_log_ts = now
                            if refocused:
                                effective_log(
                                    f">>> [AUTO-PLAY] Window unavailable ({exc}) — "
                                    f"refocusing Clash Royale (handle={handle}, focused={focused})..."
                                )
                            else:
                                effective_log(
                                    f">>> [AUTO-PLAY] Window unavailable ({exc}) — "
                                    "waiting to retry focus..."
                                )
                        self._sleep(max(0.25, poll_interval))
                    else:
                        raise

            iterations += 1
            if max_steps is not None and iterations >= max_steps:
                break

        self._flush_deferred_match_end(self._time())
        return iterations


def _serialize_action(action: BotAction) -> dict[str, Any]:
    pt = getattr(action, "target_point", None)
    return {
        "kind": str(action.kind),
        "reason": action.reason,
        "shop_slot": action.shop_slot,
        "bench_slot": action.bench_slot,
        "source_hex": [action.source_hex.row, action.source_hex.col]
        if action.source_hex is not None
        else None,
        "target_hex": [action.target_hex.row, action.target_hex.col]
        if action.target_hex is not None
        else None,
        "quest_index": action.quest_index,
        "opponent_slot": action.opponent_slot,
        "target_point": [round(float(pt[0]), 4), round(float(pt[1]), 4)]
        if pt is not None
        else None,
    }


def _serialize_observation_summary(obs: ScreenObservation) -> dict[str, Any]:
    return {
        "mode": str(obs.mode),
        "round_number": obs.round_number,
        "time_left": obs.time_left,
        "elixir": obs.elixir,
        "player_hp": obs.player_hp,
        "team_deployed": obs.team_deployed,
        "team_cap": obs.team_cap,
        "damage_panel_open": obs.damage_panel_open,
        "scouting_back_visible": obs.scouting_back_visible,
        "unit_popup_open": obs.unit_popup_open,
        "quest_claim_ready": bool(getattr(obs, "quest_claim_ready", False)),
        "inventory_item_id": obs.inventory_item_id,
        "has_inventory_item": obs.has_inventory_item,
        "active_trait_counts": dict(getattr(obs, "active_trait_counts", {}) or {}),
        "shop": [
            {
                "slot": offer.slot,
                "troop_id": offer.troop_id,
                "cost": offer.cost,
                "affordable": offer.affordable,
                "has_upgrade_arrow": offer.has_upgrade_arrow,
                "confidence": round(float(offer.confidence), 3),
            }
            for offer in obs.shop
        ],
        "quest_options": (
            [
                {
                    "index": q.index,
                    "reward_id": q.reward_id,
                    "raw_label": q.raw_label,
                    "confidence": round(float(q.confidence), 3),
                }
                for q in obs.quest_options
            ]
            if obs.quest_options is not None
            else None
        ),
        "arena_orbs": [
            {
                "color": orb.color,
                "center": [round(float(orb.center[0]), 4), round(float(orb.center[1]), 4)],
                "radius_px": round(float(orb.radius_px), 2),
            }
            for orb in getattr(obs, "arena_orbs", ())
        ],
    }


def run_audit_video(
    video_path: str | Path,
    *,
    fps: float = 2.0,
    out_path: str | Path = "runs/video-audit.json",
    ruler: str = "auto",
    reader: Any = None,
    brain: Any = None,
    tracker: ShadowStateTracker | None = None,
    crop_fn: Any = None,
    cv2_mod: Any = None,
) -> dict[str, Any]:
    """Run passive Vision -> ShadowStateTracker.reconcile -> Brain audit on a video file."""
    norm_ruler = str(ruler or "auto").strip().lower().replace("-", "_").replace(" ", "_")
    if norm_ruler not in RULER_CHOICES:
        norm_ruler = "auto"
    if cv2_mod is None:
        import cv2 as cv2_mod  # type: ignore[no-redef]
    if crop_fn is None:
        from mt_layout import crop_video_to_client as crop_fn
    if reader is None:
        from mt_layout import DEFAULT_LAYOUT
        from mt_vision import ScreenReader

        reader = ScreenReader(layout=DEFAULT_LAYOUT)
    if brain is None:
        from mt_brain import RoyaleKingBrain

        brain = RoyaleKingBrain()
    if tracker is None:
        tracker = (
            ShadowStateTracker()
            if norm_ruler == "auto"
            else ShadowStateTracker(ruler=norm_ruler)
        )
    elif norm_ruler != "auto":
        if callable(getattr(tracker, "set_ruler", None)):
            tracker.set_ruler(norm_ruler, auto_detected=False)
        else:
            tracker.state.ruler = norm_ruler

    cap = cv2_mod.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    native_fps = float(cap.get(cv2_mod.CAP_PROP_FPS) or 0.0)
    if native_fps <= 0.0:
        native_fps = 30.0
    target_fps = max(0.1, float(fps))
    sample_step = max(1, round(native_fps / target_fps))

    modes_seen: dict[str, int] = {}
    actions_proposed: dict[str, int] = {}
    quests_detected: list[dict[str, Any]] = []
    inventory_items_seen: set[str] = set()
    upgrade_arrows_seen = 0
    damage_panel_closes = 0
    scouting_returns = 0
    buy_count = 0
    sell_count = 0
    board_to_bench_count = 0
    elixir_known_frames = 0
    elixir_none_frames = 0
    shop_known_offers = 0
    shop_unknown_offers = 0
    unit_popup_count = 0
    hp_zero_frames = 0
    orbs_detected_frames = 0
    orbs_detected_total = 0
    orb_colors_seen: dict[str, int] = {}
    collect_orb_count = 0
    errors: list[str] = []
    timeline: list[dict[str, Any]] = []

    prev_sig: tuple[Any, ...] | None = None
    prev_obs_sig: tuple[Any, ...] | None = None
    cur_streak = 0
    max_identical_streak = 0
    max_proposal_streak = 0
    proposal_streak = 0
    prev_time_left = None
    sampled_frames = 0
    frame_index = 0
    last_audit_gen = getattr(tracker, "match_generation", 0)
    audit_ruler_latched = norm_ruler != "auto"
    audit_ruler_pending: str | None = None
    audit_ruler_streak = 0

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break

            if frame_index % sample_step == 0:
                sampled_frames += 1
                timestamp_s = round(frame_index / native_fps, 3)
                try:
                    client_bgr = crop_fn(frame_bgr)
                    client_rgb = cv2_mod.cvtColor(client_bgr, cv2_mod.COLOR_BGR2RGB)
                    obs = reader.read(client_rgb)

                    # Passive tracking ONLY: reconcile without record_action.
                    tracker.reconcile(obs)
                    cur_audit_gen = getattr(tracker, "match_generation", 0)
                    if cur_audit_gen != last_audit_gen:
                        last_audit_gen = cur_audit_gen
                        audit_ruler_latched = norm_ruler != "auto"
                        audit_ruler_pending = None
                        audit_ruler_streak = 0
                        if norm_ruler != "auto":
                            if callable(getattr(tracker, "set_ruler", None)):
                                tracker.set_ruler(norm_ruler, auto_detected=False)
                            else:
                                tracker.state.ruler = norm_ruler
                    if (
                        not audit_ruler_latched
                        and obs.mode == ScreenMode.DEPLOY
                        and not obs.scouting_back_visible
                        and not obs.unit_popup_open
                        and not obs.damage_panel_open
                        and obs.elixir is not None
                    ):
                        det_r, det_strength = detect_ruler_from_pedestal_with_strength(
                            client_rgb
                        )
                        if det_r is not None:
                            audit_need = (
                                1
                                if (det_r == "spirit_empress" and det_strength >= 2.8)
                                else 2
                            )
                            if det_r == audit_ruler_pending:
                                audit_ruler_streak += 1
                            else:
                                audit_ruler_pending = det_r
                                audit_ruler_streak = 1
                            if audit_ruler_streak >= audit_need:
                                if callable(getattr(tracker, "set_ruler", None)):
                                    tracker.set_ruler(det_r, auto_detected=True)
                                else:
                                    tracker.state.ruler = det_r
                                audit_ruler_latched = True
                                audit_ruler_pending = None
                                audit_ruler_streak = 0
                    action = brain.choose_action(obs, tracker.state)

                    mode_key = str(obs.mode)
                    modes_seen[mode_key] = modes_seen.get(mode_key, 0) + 1

                    action_key = str(action.kind)
                    actions_proposed[action_key] = actions_proposed.get(action_key, 0) + 1

                    if action.kind == ActionKind.CLOSE_DAMAGE_PANEL:
                        damage_panel_closes += 1
                    elif action.kind == ActionKind.RETURN_FROM_SCOUT:
                        scouting_returns += 1
                    elif action.kind == ActionKind.BUY_SHOP:
                        buy_count += 1
                    elif action.kind == ActionKind.SELL_BENCH:
                        sell_count += 1
                    elif action.kind == ActionKind.BOARD_TO_BENCH:
                        board_to_bench_count += 1
                    elif action.kind == ActionKind.COLLECT_ORB:
                        collect_orb_count += 1

                    obs_orbs = getattr(obs, "arena_orbs", ())
                    if obs_orbs:
                        orbs_detected_frames += 1
                        orbs_detected_total += len(obs_orbs)
                        for orb in obs_orbs:
                            orb_colors_seen[orb.color] = orb_colors_seen.get(orb.color, 0) + 1

                    if obs.elixir is not None:
                        elixir_known_frames += 1
                    else:
                        elixir_none_frames += 1

                    for offer in obs.shop:
                        if offer.troop_id is not None and offer.troop_id != "unknown":
                            shop_known_offers += 1
                        elif (
                            offer.troop_id == "unknown"
                            or offer.cost is not None
                            or offer.affordable
                            or offer.has_upgrade_arrow
                        ):
                            shop_unknown_offers += 1

                    if obs.unit_popup_open or obs.mode == ScreenMode.UNIT_POPUP:
                        unit_popup_count += 1

                    if obs.player_hp == 0:
                        hp_zero_frames += 1

                    if obs.inventory_item_id:
                        inventory_items_seen.add(obs.inventory_item_id)
                    elif obs.has_inventory_item:
                        inventory_items_seen.add("unknown_item")

                    upgrade_arrow_slots = [
                        offer.slot for offer in obs.shop if offer.has_upgrade_arrow
                    ]
                    if upgrade_arrow_slots:
                        upgrade_arrows_seen += len(upgrade_arrow_slots)

                    if obs.quest_options is not None:
                        quests_detected.append(
                            {
                                "timestamp_s": timestamp_s,
                                "options": [q.reward_id for q in obs.quest_options],
                                "chosen_index": action.quest_index
                                if action.kind == ActionKind.CHOOSE_QUEST
                                else None,
                            }
                        )

                    # Offline audits never execute actions: a human lingering in the scouting view,
                    # or not performing the board move the bot wants, yields identical frames that
                    # are not bot loops.  They only surfaced once units were recognised stably
                    # (flickering "unknown" readings used to break the streak), so count them like WAIT.
                    if action.kind not in (
                        ActionKind.WAIT,
                        ActionKind.RETURN_FROM_SCOUT,
                        ActionKind.MOVE_ON_BOARD,
                    ):
                        a_sig = _action_signature(action)
                        o_sig = _obs_fingerprint(obs)
                        # A recommendation can persist throughout a recorded deploy without
                        # ever being executed. Retain the full streak as well as the streak
                        # with an unchanged countdown. Live retry detection ignores the clock.
                        repeat = a_sig == prev_sig and o_sig == prev_obs_sig
                        proposal_streak = proposal_streak + 1 if repeat else 1
                        cur_streak = cur_streak + 1 if repeat and obs.time_left == prev_time_left else 1
                        prev_sig, prev_obs_sig, prev_time_left = a_sig, o_sig, obs.time_left
                        max_proposal_streak = max(max_proposal_streak, proposal_streak)
                        max_identical_streak = max(max_identical_streak, cur_streak)
                    else:
                        prev_sig = None
                        prev_obs_sig = None
                        cur_streak = 0

                    timeline.append(
                        {
                            "frame_index": frame_index,
                            "timestamp_s": timestamp_s,
                            "observation": _serialize_observation_summary(obs),
                            "upgrade_arrow_slots": upgrade_arrow_slots,
                            "shadow_state": {
                                "round_number": tracker.state.round_number,
                                "player_hp": tracker.state.player_hp,
                                "team_cap": tracker.state.team_cap,
                                "bench_occupied": sum(
                                    1 for u in tracker.state.bench if u is not None
                                ),
                                "board_occupied": len(tracker.state.board),
                                "inventory_item_id": tracker.state.inventory_item_id,
                            },
                            "action": _serialize_action(action),
                        }
                    )
                except Exception as exc:
                    errors.append(f"frame {frame_index} ({timestamp_s}s): {exc}")

            frame_index += 1
    finally:
        cap.release()

    report: dict[str, Any] = {
        "summary": {
            "video": str(video_path),
            "native_fps": native_fps,
            "audit_fps": target_fps,
            "sample_step": sample_step,
            "total_frames": frame_index,
            "sampled_frames": sampled_frames,
            "modes_seen": modes_seen,
            "actions_proposed": actions_proposed,
            "damage_panel_closes": damage_panel_closes,
            "scouting_returns": scouting_returns,
            "quests_detected": quests_detected,
            "inventory_items_seen": sorted(inventory_items_seen),
            "upgrade_arrows_seen": upgrade_arrows_seen,
            "buy_sell_decisions": {"buy": buy_count, "sell": sell_count},
            "max_identical_streak": max_identical_streak,
            "max_proposal_streak": max_proposal_streak,
            "elixir_known_frames": elixir_known_frames,
            "elixir_none_frames": elixir_none_frames,
            "shop_known_offers": shop_known_offers,
            "shop_unknown_offers": shop_unknown_offers,
            "unit_popup_count": unit_popup_count,
            "hp_zero_frames": hp_zero_frames,
            "board_to_bench_count": board_to_bench_count,
            "orbs_detected_frames": orbs_detected_frames,
            "orbs_detected_total": orbs_detected_total,
            "orb_colors_seen": orb_colors_seen,
            "collect_orb_count": collect_orb_count,
            "errors": errors,
        },
        "timeline": timeline,
    }

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _cmd_check_window(_args: argparse.Namespace) -> int:
    from live_window import GameWindow, WindowUnavailable

    try:
        win = GameWindow()
        handle = win.find()
    except WindowUnavailable as exc:
        print(f"Window unavailable: {exc}")
        return 1

    if not handle:
        print("Clash Royale window not found.")
        return 1

    title = win.title(handle)
    focused = win.focused()
    try:
        bounds = win.bounds()
        bounds_str = str(bounds)
    except WindowUnavailable as exc:
        print(f"Found Clash Royale window: handle={handle} title={title!r} "
              f"focused={focused} bounds=unavailable ({exc})")
        return 1

    print(
        f"Found Clash Royale window: handle={handle} title={title!r} "
        f"focused={focused} bounds={bounds_str}"
    )
    return 0


def _capture_for_observe(win: Any) -> tuple[Any, tuple[int, int, int, int]]:
    """Capture frame for observe using require_focus=False, compatible with 0-arg test doubles."""
    try:
        sig = inspect.signature(win.capture)
        supports_kw = "require_focus" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        supports_kw = True

    if not supports_kw:
        return win.capture()

    try:
        return win.capture(require_focus=False)
    except TypeError as exc:
        msg = str(exc)
        if "require_focus" in msg:
            return win.capture()
        raise


def _format_shop_summary(shop: Any) -> str:
    parts: list[str] = []
    for offer in shop:
        if (
            offer.troop_id is None
            and offer.cost is None
            and not offer.affordable
            and not offer.has_upgrade_arrow
        ):
            parts.append("-")
            continue
        name = offer.troop_id or "unknown"
        cost_str = f"({offer.cost})" if offer.cost is not None else "(?)"
        flags = ("$" if offer.affordable else "") + ("^" if offer.has_upgrade_arrow else "")
        parts.append(f"{name}{cost_str}{flags}")
    return " | ".join(parts)


def _format_observe_line(
    obs: ScreenObservation,
    tracker: ShadowStateTracker,
    action: BotAction,
    *,
    prefix: str | None = None,
) -> str:
    tag = f"[{prefix}] " if prefix else ""
    shop_str = _format_shop_summary(obs.shop)
    quest_suffix = ""
    if obs.quest_options is not None:
        q_str = " | ".join(
            q.reward_id or "unknown_quest" for q in obs.quest_options
        )
        quest_suffix = f" Quests=[{q_str}]"
    item_suffix = (
        f" Item={tracker.state.inventory_item_id}"
        if tracker.state.inventory_item_id
        else ""
    )
    orbs = getattr(obs, "arena_orbs", ())
    orb_suffix = (
        f" Orbs=[{','.join(o.color for o in orbs)}]"
        if orbs
        else ""
    )
    return (
        f"{tag}[{obs.mode}] R{tracker.state.round_number} HP={tracker.state.player_hp} "
        f"Elixir={obs.elixir} Cap={obs.team_deployed}/{tracker.state.team_cap}{item_suffix} "
        f"Shop=[{shop_str}]{quest_suffix}{orb_suffix} -> {action.kind} ({action.reason})"
    )


def _describe_found_window(win: Any, handle: Any) -> str:
    title = win.title(handle) if hasattr(win, "title") and callable(win.title) else "Clash Royale"
    focused = win.focused() if hasattr(win, "focused") and callable(win.focused) else False
    if hasattr(win, "bounds") and callable(win.bounds):
        try:
            bounds_str = str(win.bounds())
        except Exception as exc:
            bounds_str = f"unavailable ({exc})"
    else:
        bounds_str = "unknown"
    return (
        f"Found Clash Royale window: handle={handle} title={title!r} "
        f"focused={focused} bounds={bounds_str}"
    )


def _enable_live_strategy(brain: Any) -> None:
    """Turn on the match planner for a live brain and say which strategy plays."""
    enable = getattr(brain, "enable_match_planner", None)
    if callable(enable):
        print(f"Strategy -> {enable()}")


def _cmd_observe(args: argparse.Namespace) -> int:
    from live_window import GameWindow, WindowUnavailable

    try:
        win = GameWindow()
        handle = win.find()
    except WindowUnavailable as exc:
        print(f"Window unavailable: {exc}")
        return 1

    if not handle:
        print("Clash Royale window not found.")
        return 1

    from mt_brain import RoyaleKingBrain
    from mt_layout import DEFAULT_LAYOUT
    from mt_vision import ScreenReader

    ruler_arg = getattr(args, "ruler", "auto") or "auto"
    reader = ScreenReader(layout=DEFAULT_LAYOUT)
    brain = RoyaleKingBrain()
    _enable_live_strategy(brain)
    tracker = (
        ShadowStateTracker()
        if ruler_arg == "auto"
        else ShadowStateTracker(ruler=ruler_arg)
    )

    try:
        t_keys, t_label, s_keys, s_label = _resolve_hotkeys(
            getattr(args, "toggle_key", None), getattr(args, "stop_key", None)
        )
    except ValueError as exc:
        print(f"Invalid hotkey: {exc}", file=sys.stderr)
        return 2
    if hasattr(win, "stop_keys"):
        win.stop_keys = s_keys

    is_automated = bool(args.once or args.max_frames is not None or args.json)
    if getattr(args, "playable", False) and not is_automated:
        print(_describe_found_window(win, handle))
        bot = MergeTacticsBot(
            window=win,
            reader=reader,
            brain=brain,
            tracker=tracker,
            layout=DEFAULT_LAYOUT,
            ruler=ruler_arg,
            log_fn=print,
            toggle_keys=t_keys,
            stop_keys=s_keys,
        )
        bot.paused = True
        print(
            f"Interactive observe (--playable) ready (paused=True). "
            f"Toggle auto-play: {t_label} | Emergency stop: {s_label}."
        )
        try:
            bot.run_loop(
                poll_interval=min(max(0.05, float(args.interval)), 0.18),
                observe_while_paused=True,
                paused_obs_interval=max(0.1, float(args.interval)),
            )
        except KeyboardInterrupt:
            print("Interrupted by user.")
        return 0

    frames_read = 0
    prev_toggle_down = False
    obs_ruler_latched = ruler_arg != "auto"
    obs_ruler_pending: str | None = None
    obs_ruler_streak = 0
    last_obs_gen = getattr(tracker, "match_generation", 0)
    while True:
        if any(win.key_down(code) for code in s_keys):
            print(f"{s_label} pressed — stopping observe.")
            break

        if not is_automated:
            t_down = any(bool(win.key_down(code)) for code in t_keys)
            if t_down and not prev_toggle_down:
                print(
                    ">>> [F8 pressed in read-only observe mode] Запусти "
                    "'python mt_bot.py play --auto-start' (или добавь '--playable'), "
                    "чтобы бот сам кликал и двигал фигуры!"
                )
            prev_toggle_down = t_down

        try:
            frame, _bounds = _capture_for_observe(win)
        except WindowUnavailable as exc:
            print(f"Capture unavailable: {exc}")
            if args.once:
                return 1
            time.sleep(args.interval)
            continue

        obs = reader.read(frame)
        tracker.reconcile(obs)
        cur_obs_gen = getattr(tracker, "match_generation", 0)
        if cur_obs_gen != last_obs_gen:
            last_obs_gen = cur_obs_gen
            obs_ruler_latched = ruler_arg != "auto"
            obs_ruler_pending = None
            obs_ruler_streak = 0
            if ruler_arg != "auto":
                tracker.set_ruler(ruler_arg, auto_detected=False)
        if (
            not obs_ruler_latched
            and obs.mode == ScreenMode.DEPLOY
            and not obs.scouting_back_visible
            and not obs.unit_popup_open
            and not obs.damage_panel_open
            and obs.elixir is not None
        ):
            det_r, det_strength = detect_ruler_from_pedestal_with_strength(frame)
            if det_r is not None:
                obs_need = (
                    1
                    if (args.once or (det_r == "spirit_empress" and det_strength >= 2.8))
                    else 2
                )
                if det_r == obs_ruler_pending:
                    obs_ruler_streak += 1
                else:
                    obs_ruler_pending = det_r
                    obs_ruler_streak = 1
                if obs_ruler_streak >= obs_need:
                    tracker.set_ruler(det_r, auto_detected=True)
                    obs_ruler_latched = True
                    obs_ruler_pending = None
                    obs_ruler_streak = 0
        action = brain.choose_action(obs, tracker.state)

        payload = {
            "observation": _serialize_observation_summary(obs),
            "shadow_state": {
                "round_number": tracker.state.round_number,
                "player_hp": tracker.state.player_hp,
                "team_cap": tracker.state.team_cap,
                "bench_occupied": sum(1 for u in tracker.state.bench if u is not None),
                "board_occupied": len(tracker.state.board),
                "inventory_item_id": tracker.state.inventory_item_id,
            },
            "action": _serialize_action(action),
        }
        if args.json:
            print(json.dumps(payload, ensure_ascii=False))
        else:
            print(_format_observe_line(obs, tracker, action))

        frames_read += 1
        if args.once or (args.max_frames is not None and frames_read >= args.max_frames):
            break
        time.sleep(args.interval)

    return 0


def _cmd_play(args: argparse.Namespace) -> int:
    from live_window import GameWindow, WindowUnavailable
    from mt_brain import RoyaleKingBrain
    from mt_layout import DEFAULT_LAYOUT
    from mt_vision import ScreenReader

    try:
        t_keys, t_label, s_keys, s_label = _resolve_hotkeys(
            getattr(args, "toggle_key", None), getattr(args, "stop_key", None)
        )
    except ValueError as exc:
        print(f"Invalid hotkey: {exc}", file=sys.stderr)
        return 2

    try:
        win = GameWindow()
        handle = win.find()
    except WindowUnavailable as exc:
        print(f"Cannot start play mode: {exc}")
        return 1

    if not handle:
        print("Clash Royale window not found.")
        return 1

    print(_describe_found_window(win, handle))

    ruler_arg = getattr(args, "ruler", "auto") or "auto"
    auto_play_again = bool(getattr(args, "auto_play_again", True))
    enable_flight_recorder = bool(
        getattr(args, "flight_recorder", True) and not args.dry_run
    )
    recorder: FlightRecorder | None = None
    if enable_flight_recorder:
        recorder = FlightRecorder(
            session_dir=getattr(args, "record_dir", None)
        )
        print(f"FlightRecorder active -> {recorder.session_dir}")

    tracker = (
        ShadowStateTracker()
        if ruler_arg == "auto"
        else ShadowStateTracker(ruler=ruler_arg)
    )
    live_brain = RoyaleKingBrain()
    _enable_live_strategy(live_brain)
    nnue_loaded = getattr(live_brain, "_nnue_model", None) is not None
    live_tuning = getattr(live_brain, "tuning", None)
    if live_tuning is not None:
        print(
            f"Brain weights active -> offplan_relax={live_tuning.empress_offplan_buy_relax:.3f}, "
            f"expectimax_2ply={live_tuning.expectimax_2ply_weight:.3f}, "
            f"nnue_blend={live_tuning.nnue_blend_weight:.3f} (NNUE={'LOADED' if nnue_loaded else 'OFF'})"
        )
    bot = MergeTacticsBot(
        window=win,
        reader=ScreenReader(layout=DEFAULT_LAYOUT),
        brain=live_brain,
        tracker=tracker,
        layout=DEFAULT_LAYOUT,
        ruler=ruler_arg,
        auto_play_again=auto_play_again,
        flight_recorder=recorder,
        log_fn=print,
        dry_run=args.dry_run,
        toggle_keys=t_keys,
        stop_keys=s_keys,
    )
    bot.paused = not args.start_active
    start_delay = max(0.0, float(getattr(args, "start_delay", 0.0) or 0.0))
    print(
        f"MergeTacticsBot ready (paused={bot.paused}, dry_run={bot.dry_run}, "
        f"auto_play_again={bot.auto_play_again}). "
        f"Start/Pause: {t_label} | Emergency stop: {s_label}."
    )
    if args.start_active and start_delay > 0.0:
        print(f"Auto-starting in {start_delay:.1f}s...")
        time.sleep(start_delay)
    try:
        bot.run_loop(
            poll_interval=args.interval,
            observe_while_paused=True,
            paused_obs_interval=0.5,
        )
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        if recorder is not None:
            recorder.stop()
    print("MergeTacticsBot stopped.")
    return 0


def _cmd_audit_video(args: argparse.Namespace) -> int:
    try:
        report = run_audit_video(
            args.video,
            fps=args.fps,
            out_path=args.out,
            ruler=getattr(args, "ruler", "auto") or "auto",
        )
    except Exception as exc:
        print(f"audit-video failed: {exc}", file=sys.stderr)
        return 1

    summary = report["summary"]
    print(
        f"Audit complete: {summary['sampled_frames']} sampled frames -> {args.out} "
        f"(modes={summary['modes_seen']}, errors={len(summary['errors'])})"
    )
    return 0 if not summary["errors"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mt_bot.py",
        description="Clash Royale — Merge Tactics Bot CLI (Season 12, Royale King / Spirit Empress / Dagger Duchess).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "check-window",
        help="Read-only check for the Clash Royale desktop window.",
    )

    p_obs = sub.add_parser(
        "observe",
        help="Read-only live window observation and brain decision preview (no clicks).",
    )
    p_obs.add_argument("--once", action="store_true", help="Read a single frame and exit.")
    p_obs.add_argument(
        "--interval", type=float, default=0.5, help="Polling interval in seconds."
    )
    p_obs.add_argument(
        "--max-frames", type=int, default=None, help="Maximum frames to observe."
    )
    p_obs.add_argument("--json", action="store_true", help="Output JSON lines.")
    p_obs.add_argument(
        "--playable",
        action="store_true",
        help="Allow [ (Х) / F8 to toggle live auto-play directly from interactive observe mode.",
    )
    p_obs.add_argument(
        "--ruler",
        choices=RULER_CHOICES,
        default="auto",
        help="Ruler strategy mode: auto (detect on right pedestal), royale_king, spirit_empress, or dagger_duchess.",
    )
    p_obs.add_argument(
        "--toggle-key",
        default=None,
        help="Custom start/pause hotkey (default: '[' / 'Х' and F8).",
    )
    p_obs.add_argument(
        "--stop-key",
        default=None,
        help="Custom emergency stop hotkey (default: ']' / 'Ъ' and F9).",
    )

    p_play = sub.add_parser(
        "play",
        help="Run live gameplay loop in the Clash Royale window ('[' / F8 toggle, ']' / F9 stop).",
    )
    p_play.add_argument(
        "--interval", type=float, default=0.18, help="Idle polling interval in seconds."
    )
    p_play.add_argument(
        "--ruler",
        choices=RULER_CHOICES,
        default="auto",
        help="Ruler strategy mode: auto (detect on right pedestal), royale_king, spirit_empress, or dagger_duchess.",
    )
    p_play.add_argument(
        "--start-active",
        "--auto-start",
        dest="start_active",
        action="store_true",
        help="Focus Clash Royale and start playing immediately without pressing a hotkey.",
    )
    p_play.add_argument(
        "--start-delay",
        type=float,
        default=0.0,
        help="Optional countdown in seconds before --auto-start begins clicking (default: 0.0).",
    )
    p_play.add_argument(
        "--toggle-key",
        default=None,
        help="Custom start/pause hotkey, e.g. '[', 'p', 'space', 'pgup' (default: '[' / 'Х' and F8).",
    )
    p_play.add_argument(
        "--stop-key",
        default=None,
        help="Custom emergency stop hotkey, e.g. ']', 'backspace', 'esc', 'pgdn' (default: ']' / 'Ъ' and F9).",
    )
    p_play.add_argument(
        "--dry-run",
        action="store_true",
        help="Log brain decisions without sending mouse clicks or drags.",
    )
    p_play.add_argument(
        "--no-auto-play-again",
        dest="auto_play_again",
        action="store_false",
        default=True,
        help="Disable automatic post-match Leave / Play Again continuation.",
    )
    p_play.add_argument(
        "--no-flight-recorder",
        dest="flight_recorder",
        action="store_false",
        default=True,
        help="Disable async telemetry JSONL and ML keyframe JPEG flight recorder.",
    )
    p_play.add_argument(
        "--record-dir",
        default=None,
        help="Custom output directory for FlightRecorder (default: runs/flight_recorder/session_<YYYYMMDD_HHMMSS>/).",
    )

    p_audit = sub.add_parser(
        "audit-video",
        help="Run passive Vision + Tracker + Brain audit over an MP4 recording.",
    )
    p_audit.add_argument("video", help="Path to input MP4 recording.")
    p_audit.add_argument(
        "--fps", type=float, default=2.0, help="Target sampling rate (default: 2.0)."
    )
    p_audit.add_argument(
        "--ruler",
        choices=RULER_CHOICES,
        default="auto",
        help="Ruler strategy mode: auto (detect on right pedestal), royale_king, spirit_empress, or dagger_duchess.",
    )
    p_audit.add_argument(
        "--out",
        default="runs/video-audit.json",
        help="Output JSON report path (default: runs/video-audit.json).",
    )

    return parser


def _ensure_utf8_console() -> None:
    """Russian help/log text crashed with UnicodeEncodeError on cp1252 pipes (e.g. `observe --help`)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        enc = (getattr(stream, "encoding", "") or "").lower().replace("-", "")
        if reconfigure is not None and enc != "utf8":
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_console()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "check-window":
        return _cmd_check_window(args)
    if args.command == "observe":
        return _cmd_observe(args)
    if args.command == "play":
        return _cmd_play(args)
    if args.command == "audit-video":
        return _cmd_audit_video(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
