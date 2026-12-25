"""Enemy half-board reader for Clash Royale: Merge Tactics `battle_start` frames.

Reads opponent units positioned on the upper 4x5 hex grid (`row` 0..3 from
frontline near river to backline, `col` 0..4 left-to-right, matching
`assets/dd2_battles.json` and `mt_sim.opp_to_global`) from a 608x1094 client
RGB frame captured at combat start.

Handles `battle_start`-specific visual artifacts that break the standard
scouting-mode reader:
- White shield bar segments splitting red HP bars into `[red][white][level]`.
- The yellow-green `"Start!"` combat-start banner overlapping row-0 HP bars
  (both splitting bars mid-span and clipping the left end of troop bars) and
  casting yellow-green glare over adjacent star badges.
- Sprite artwork (e.g. pink/red hair) touching the left side of a red HP bar.
- Curved reddish arena/structure sprites (e.g. mortar wooden rims) that fail
  horizontal bar continuity checks.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from contracts import GRID_COLS, GRID_ROWS, HexCoord
from mt_data import TROOPS, is_board_modifier
from mt_layout import (
    CLIENT_HEIGHT,
    CLIENT_WIDTH,
    DEFAULT_LAYOUT,
    UILayout,
    crop_video_to_client,
)
from mt_rival_reader import BADGE_RIGHT, RivalReader
from mt_vision import (
    DEFAULT_BANK_PATH,
    PATCH_FEATURE_DIM,
    _bank_sims,
    _best_per_id_grouped,
    _classify_scout_stars,
    _detect_board_item,
    _extract_patch_features_batch,
    _group_bank,
    _occlusion_veto,
)

# Canonical full troop HP bar width (bar + right-side level box) at 608x1094.
_TROOP_BAR_FULL_W = 44
_TROOP_BAR_TRIM_W = 45

# Primary and secondary (high-margin) cosine similarity gates for troop IDs.
_PRIMARY_TROOP_THRESHOLD = 0.58
_PRIMARY_TROOP_MARGIN = 0.05
_SECONDARY_TROOP_THRESHOLD = 0.52
_SECONDARY_TROOP_MARGIN = 0.09
_SECONDARY_OCCLUSION_MARGIN = 0.08
BATTLE_MIN_GAP = 0.20
_RIVAL_READER: tuple[RivalReader | None] | None = None


@dataclass(frozen=True)
class _BattleBoardBank:
    """Immutable read-only view of board troop & occlusion prototype vectors."""

    troop_vecs: np.ndarray
    troop_unique_ids: list[str]
    troop_starts: np.ndarray
    occ_vecs: np.ndarray


_BANK_LOCK = threading.Lock()
_DEFAULT_BANK_CACHE: dict[Path, _BattleBoardBank] = {}


def _empty_bank() -> _BattleBoardBank:
    return _BattleBoardBank(
        troop_vecs=np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32),
        troop_unique_ids=[],
        troop_starts=np.zeros((0,), dtype=np.int64),
        occ_vecs=np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32),
    )


def _load_default_bank(path: Path = DEFAULT_BANK_PATH) -> _BattleBoardBank:
    """Thread-safely load only board troop & occlusion vectors from bank.npz."""
    key = Path(path).resolve()
    cached = _DEFAULT_BANK_CACHE.get(key)
    if cached is not None:
        return cached
    with _BANK_LOCK:
        cached = _DEFAULT_BANK_CACHE.get(key)
        if cached is not None:
            return cached
        bank = _empty_bank()
        if key.is_file():
            try:
                with np.load(key, allow_pickle=False) as data:
                    occ_vecs = np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
                    if (
                        "board_occlusion_vecs" in data
                        and data["board_occlusion_vecs"].ndim == 2
                        and data["board_occlusion_vecs"].shape[1] == PATCH_FEATURE_DIM
                    ):
                        occ_vecs = np.asarray(data["board_occlusion_vecs"], dtype=np.float32)
                    if (
                        "board_troop_ids" in data
                        and "board_troop_vecs" in data
                        and len(data["board_troop_ids"]) > 0
                    ):
                        raw_ids = [str(x) for x in data["board_troop_ids"].tolist()]
                        raw_vecs = np.asarray(data["board_troop_vecs"], dtype=np.float32)
                        _, grouped_vecs, uniq_ids, starts = _group_bank(raw_ids, raw_vecs)
                        bank = _BattleBoardBank(
                            troop_vecs=grouped_vecs,
                            troop_unique_ids=uniq_ids,
                            troop_starts=starts,
                            occ_vecs=occ_vecs,
                        )
            except Exception:
                bank = _empty_bank()
        _DEFAULT_BANK_CACHE[key] = bank
        return bank


def _resolve_bank(reader: Any) -> _BattleBoardBank:
    """Extract read-only board troop bank from an optional ScreenReader, else lazy-load."""
    if reader is not None:
        vecs = getattr(reader, "_board_troop_vecs", None)
        uniq = getattr(reader, "_board_troop_unique_ids", None)
        starts = getattr(reader, "_board_troop_starts", None)
        occ = getattr(reader, "_board_occ_vecs", None)
        if (
            isinstance(vecs, np.ndarray)
            and isinstance(uniq, list)
            and isinstance(starts, np.ndarray)
            and isinstance(occ, np.ndarray)
        ):
            return _BattleBoardBank(
                troop_vecs=vecs,
                troop_unique_ids=uniq,
                troop_starts=starts,
                occ_vecs=occ,
            )
    return _load_default_bank()


def _resolve_geometry(
    reader: Any, layout: UILayout | None
) -> tuple[tuple[int, int, int, int], tuple[tuple[tuple[int, int], ...], ...]]:
    """Return `(scouting_board_rect_px, scout_hex_px[row][col])`."""
    if layout is None and reader is not None:
        r_rect = getattr(reader, "_r_scouting_board", None)
        r_hex = getattr(reader, "_scout_hex_px", None)
        if (
            isinstance(r_rect, tuple)
            and len(r_rect) == 4
            and isinstance(r_hex, (tuple, list))
            and len(r_hex) == GRID_ROWS
        ):
            return r_rect, tuple(tuple((int(pt[0]), int(pt[1])) for pt in row) for row in r_hex)
    lay = layout if layout is not None else getattr(reader, "layout", None)
    if not isinstance(lay, UILayout):
        lay = DEFAULT_LAYOUT
    rect = lay.to_pixel_rect(lay.scouting_board_rect, CLIENT_WIDTH, CLIENT_HEIGHT)
    hex_px = tuple(
        tuple(
            lay.to_pixel_point(lay.scouted_hex_center(HexCoord(r, c)), CLIENT_WIDTH, CLIENT_HEIGHT)
            for c in range(GRID_COLS)
        )
        for r in range(GRID_ROWS)
    )
    return rect, hex_px


def _normalize_client_rgb(frame_rgb: Any) -> np.ndarray | None:
    """Validate and normalize an input RGB frame to uint8 (1094, 608, 3)."""
    if (
        frame_rgb is None
        or not isinstance(frame_rgb, np.ndarray)
        or frame_rgb.ndim != 3
        or frame_rgb.shape[0] < 60
        or frame_rgb.shape[1] < 60
        or frame_rgb.shape[2] != 3
    ):
        return None
    img = (
        frame_rgb
        if frame_rgb.dtype == np.uint8
        else np.clip(frame_rgb, 0, 255).astype(np.uint8)
    )
    if img.shape[0] == CLIENT_HEIGHT and img.shape[1] == CLIENT_WIDTH:
        return img
    return crop_video_to_client(img)


def _build_start_banner_mask(sb_hsv: np.ndarray, sx0: int, sy0: int) -> np.ndarray:
    """Detect pixels of the centered yellow-green 'Start!' battle banner and its dark outline."""
    h, w = sb_hsv.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    y0 = max(0, 520 - sy0)
    y1 = min(h, 582 - sy0)
    x0 = max(0, 232 - sx0)
    x1 = min(w, 382 - sx0)
    if y1 <= y0 or x1 <= x0:
        return mask
    roi = sb_hsv[y0:y1, x0:x1]
    # 'Start!' text has high value (V >= 175) and spans warm orange-yellow (H=14)
    # at the bottom gradient to bright lime yellow-green (H=45) at the top.
    letters = cv2.inRange(roi, (14, 95, 175), (45, 255, 255))
    if int(np.count_nonzero(letters)) < 250:
        return mask
    dark = cv2.inRange(roi, (0, 0, 0), (180, 255, 100))
    letters_dil = cv2.dilate(letters, np.ones((7, 7), dtype=np.uint8))
    mask[y0:y1, x0:x1] = letters | (dark & letters_dil)
    return mask


def _detect_enemy_bars(
    sb_hsv: np.ndarray,
    scouting_rect: tuple[int, int, int, int],
) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
    """Detect enemy red HP bars `(bar_x0, bar_y, bw, bh)` on a battle_start upper board."""
    sx0, sy0, _, _ = scouting_rect
    red_m = cv2.inRange(sb_hsv, (0, 120, 120), (12, 255, 255)) | cv2.inRange(
        sb_hsv, (162, 120, 120), (180, 255, 255)
    )
    white_m = cv2.inRange(sb_hsv, (0, 0, 165), (180, 85, 255))
    start_zone = _build_start_banner_mask(sb_hsv, sx0, sy0)

    nc, components, stats, _ = cv2.connectedComponentsWithStats(red_m, connectivity=8)

    std_bars: list[tuple[int, int, int, int]] = []
    recovered_bars: list[tuple[int, int, int, int]] = []
    left_frags: list[tuple[int, int, int, int, int, int]] = []
    right_boxes: list[tuple[int, int, int, int, int, int]] = []
    start_frags: list[tuple[int, int, int, int, int, int]] = []

    for idx in range(1, nc):
        bx, by, bw, bh, area = (int(v) for v in stats[idx])
        gx, gy = sx0 + bx, sy0 + by
        part = components[by : by + bh, bx : bx + bw] == idx
        row_counts = np.count_nonzero(part, axis=1)
        max_row = int(row_counts.max()) if row_counts.size else 0

        # Form A: standard unshielded horizontal red HP bar (require >=24px single-row continuity
        # so curved reddish sprites like mortar wooden rims are rejected).
        if bw >= 26 and 4 <= bh <= 14 and area >= 95 and bw >= 2.2 * bh and max_row >= 24:
            if bw > 50 and bh >= 10:
                # Pink/red sprite merged onto the left end of a troop bar with a level box.
                gx = gx + bw - _TROOP_BAR_TRIM_W
                bw = _TROOP_BAR_TRIM_W
            std_bars.append((gx, gy, bw, bh))
            continue

        # Wide/tall component where red/pink sprite artwork touches a real HP bar.
        if 30 <= bw <= 95 and 10 <= bh <= 40 and area >= 155:
            dense = row_counts >= 28
            if 4 <= int(np.count_nonzero(dense)) <= 10:
                starts = np.flatnonzero(dense[:-3] & dense[1:-2] & dense[2:-1] & dense[3:])
                for st in starts:
                    counts = np.count_nonzero(part[st : st + 4], axis=0)
                    core = counts >= 3
                    edges = np.flatnonzero(np.diff(np.r_[False, core, False]))
                    runs = edges[1::2] - edges[::2]
                    if runs.size and int(runs.max()) >= 28:
                        bi = int(runs.argmax())
                        r0 = int(edges[2 * bi])
                        r1 = int(edges[2 * bi + 1])
                        rlen = r1 - r0
                        box_h = 6
                        if (
                            st + 8 <= bh
                            and np.count_nonzero(part[st : min(bh, st + 12), max(r0, r1 - 14) : r1])
                            >= 45
                        ):
                            box_h = min(12, bh - st)
                        bar_x0 = gx + r0
                        if rlen > 50 and box_h >= 10:
                            bar_x0 = gx + r1 - _TROOP_BAR_TRIM_W
                            rlen = _TROOP_BAR_TRIM_W
                        recovered_bars.append((bar_x0, gy + int(st), rlen, box_h))
                        break
            continue

        # Candidate pieces for shielded or 'Start!'-split bars.
        if 14 <= bw <= 32 and 4 <= bh <= 12 and area >= 60 and max_row >= max(14, int(0.75 * bw)):
            left_frags.append((gx, gy, bw, bh, area, idx))
        if 8 <= bw <= 16 and 6 <= bh <= 15 and area >= 40:
            right_boxes.append((gx, gy, bw, bh, area, idx))
        if 5 <= bw <= 26 and 4 <= bh <= 12 and area >= 14:
            y0_l = max(0, by - 2)
            y1_l = min(sb_hsv.shape[0], by + bh + 2)
            x0_l = max(0, bx - 4)
            x1_l = min(sb_hsv.shape[1], bx + bw + 4)
            if int(np.count_nonzero(start_zone[y0_l:y1_l, x0_l:x1_l])) >= 12:
                start_frags.append((gx, gy, bw, bh, area, idx))

    # Form B: stitch shielded troop bars (`[left_red][white_shield / Start!][right_level_box]`).
    used_left: set[int] = set()
    used_right: set[int] = set()
    for li, (lx, ly, lw, lh, _, lidx) in enumerate(left_frags):
        for ri, (rx, ry, rw, rh, _, ridx) in enumerate(right_boxes):
            if ri in used_right or lidx == ridx:
                continue
            if abs(ly - ry) > 3:
                continue
            gap = rx - (lx + lw)
            total_w = (rx + rw) - lx
            if not (2 <= gap <= 18 and 38 <= total_w <= 52):
                continue
            gy0 = max(0, min(ly, ry) - sy0)
            gy1 = min(sb_hsv.shape[0], gy0 + min(lh, 7))
            gx0 = max(0, (lx + lw) - sx0)
            gx1 = min(sb_hsv.shape[1], rx - sx0)
            if gy1 > gy0 and gx1 > gx0:
                gap_area = float((gy1 - gy0) * (gx1 - gx0))
                w_ratio = float(np.count_nonzero(white_m[gy0:gy1, gx0:gx1])) / gap_area
                s_ratio = float(np.count_nonzero(start_zone[gy0:gy1, gx0:gx1])) / gap_area
                if w_ratio >= 0.35 or s_ratio >= 0.35:
                    used_left.add(li)
                    used_right.add(ri)
                    recovered_bars.append((lx, min(ly, ry), total_w, max(lh, rh)))
                    break

    # Form C: stitch collinear red bar fragments split by 'Start!' letter strokes.
    used_sf: set[int] = set()
    used_comp_ids = {left_frags[li][5] for li in used_left} | {
        right_boxes[ri][5] for ri in used_right
    }
    start_frags.sort(key=lambda f: (f[0], f[1]))
    for i1, (x1, y1, w1, h1, a1, id1) in enumerate(start_frags):
        if i1 in used_sf or id1 in used_comp_ids:
            continue
        group = [(i1, x1, y1, w1, h1, a1)]
        gx0, gy0, gx1, gy1 = x1, y1, x1 + w1, y1 + h1
        for i2, (x2, y2, w2, h2, a2, id2) in enumerate(start_frags):
            if i2 <= i1 or i2 in used_sf or id2 in used_comp_ids:
                continue
            if abs(y2 - gy0) <= 3 and 0 < x2 - gx1 <= 18 and (x2 + w2) - gx0 <= 50:
                sg_y0 = max(0, min(gy0, y2) - sy0)
                sg_y1 = min(sb_hsv.shape[0], sg_y0 + 6)
                sg_x0 = max(0, gx1 - sx0)
                sg_x1 = min(sb_hsv.shape[1], x2 - sx0)
                if sg_y1 > sg_y0 and sg_x1 > sg_x0:
                    gap_area = float((sg_y1 - sg_y0) * (sg_x1 - sg_x0))
                    if float(np.count_nonzero(start_zone[sg_y0:sg_y1, sg_x0:sg_x1])) / gap_area >= 0.30:
                        group.append((i2, x2, y2, w2, h2, a2))
                        gx1 = max(gx1, x2 + w2)
                        gy0 = min(gy0, y2)
                        gy1 = max(gy1, y2 + h2)
        if len(group) >= 2:
            tot_w = gx1 - gx0
            tot_a = sum(g[5] for g in group)
            if 28 <= tot_w <= 50 and tot_a >= 75:
                for g in group:
                    used_sf.add(g[0])
                recovered_bars.append((gx0, gy0, tot_w, gy1 - gy0))

    # Standard bars take priority over recovered bars when matching hex cells.
    ordered = sorted(std_bars, key=lambda b: (b[1], b[0])) + sorted(
        recovered_bars, key=lambda b: (b[1], b[0])
    )

    # Left-clip recovery: when 'Start!' cuts off the left end of a troop bar that still
    # has an intact right-side level box (bh >= 10), restore the canonical 44px bar_x0.
    corrected: list[tuple[int, int, int, int]] = []
    for bx0, by0, bw, bh in ordered:
        true_x0 = bx0
        true_w = bw
        if 26 <= bw <= 39 and bh >= 10:
            ly0 = max(0, by0 - 2 - sy0)
            ly1 = min(sb_hsv.shape[0], by0 + bh + 2 - sy0)
            lx0 = max(0, bx0 - 12 - sx0)
            lx1 = min(sb_hsv.shape[1], bx0 + 2 - sx0)
            if (
                ly1 > ly0
                and lx1 > lx0
                and int(np.count_nonzero(start_zone[ly0:ly1, lx0:lx1])) >= 20
            ):
                true_x0 = max(0, (bx0 + bw) - _TROOP_BAR_FULL_W)
                true_w = _TROOP_BAR_FULL_W
        corrected.append((true_x0, by0, true_w, bh))

    return corrected, start_zone


def _classify_battle_stars(
    sr_rgb: np.ndarray,
    sr_hsv: np.ndarray,
    start_crop_mask: np.ndarray | None,
) -> int:
    """Classify 1..4 stars next to an enemy battle_start HP bar, robust to Start! glare."""
    base = int(_classify_scout_stars(sr_rgb, sr_hsv))
    if sr_rgb.shape[0] < 10 or sr_rgb.shape[1] < 16:
        return base

    start_px = (
        int(np.count_nonzero(start_crop_mask))
        if start_crop_mask is not None and start_crop_mask.size
        else 0
    )
    lime_px = int(cv2.countNonZero(cv2.inRange(sr_hsv, (28, 95, 165), (45, 255, 255))))
    top_glow = int(cv2.countNonZero(cv2.inRange(sr_hsv[:3, :], (16, 80, 210), (38, 255, 255))))
    # True 3-star gold badges occupy warm gold hues (H 16..27), distinct from lime 'Start!' text.
    gold_strict = int(cv2.countNonZero(cv2.inRange(sr_hsv, (16, 115, 165), (27, 255, 255))))

    # Upper unoccluded cool blue-silver crown (2-star badge peaks remain above 'Start!' text).
    t_rgb = sr_rgb[:9, -18:].astype(np.int16)
    t_hsv = sr_hsv[:9, -18:]
    cool_m = (
        (t_hsv[:, :, 1] <= 85)
        & (t_hsv[:, :, 2] >= 140)
        & (t_rgb[:, :, 2] >= t_rgb[:, :, 0] - 5)
    )
    ct18 = int(np.count_nonzero(cool_m))
    ct12 = int(np.count_nonzero(cool_m[:, -12:]))

    r12 = sr_rgb[1:13, -12:].astype(np.int16)
    h12 = sr_hsv[1:13, -12:]
    br_r = int(
        np.count_nonzero(
            (r12[:, :, 0] >= 120)
            & (r12[:, :, 0] - r12[:, :, 2] >= 25)
            & (r12[:, :, 0] - r12[:, :, 1] >= 12)
            & (h12[:, :, 1] >= 75)
        )
    )

    has_banner_or_glow = (start_px >= 25) or (lime_px >= 40) or (top_glow >= 18)

    # Under 'Start!' banner or shield flash glare, require strict warm-gold density for 3*.
    if base == 3 and has_banner_or_glow and gold_strict < 42:
        if ct12 >= 12 and ct18 >= 26 and br_r <= 20:
            return 2
        return 1

    # When 'Start!' covers the lower half of a 2* silver badge, recover 2* from its upper crown.
    if base == 1 and start_px >= 25 and gold_strict < 42 and ct12 >= 12 and ct18 >= 26 and br_r <= 12:
        return 2

    return base


def _detect_battle_item(
    rgb: np.ndarray,
    bar_x0: int,
    bar_y: int,
    start_zone: np.ndarray,
    sx0: int,
    sy0: int,
) -> bool:
    """Detect an equipped item badge below an enemy HP bar, suppressing 'Start!' banner FPs."""
    if not _detect_board_item(rgb, bar_x0, bar_y):
        return False

    h, w = rgb.shape[:2]
    iy0 = max(0, bar_y + 9)
    iy1 = min(h, bar_y + 28)
    ix0 = max(0, bar_x0 - 2)
    ix1 = min(w, bar_x0 + 18)
    if iy1 <= iy0 or ix1 <= ix0:
        return False

    ph, pw = iy1 - iy0, ix1 - ix0
    sz_crop = np.zeros((ph, pw), dtype=np.uint8)
    zy0 = max(0, iy0 - sy0)
    zy1 = min(start_zone.shape[0], iy1 - sy0)
    zx0 = max(0, ix0 - sx0)
    zx1 = min(start_zone.shape[1], ix1 - sx0)
    if zy1 > zy0 and zx1 > zx0:
        py_off = max(0, sy0 - iy0)
        px_off = max(0, sx0 - ix0)
        sub = start_zone[zy0:zy1, zx0:zx1]
        sz_crop[py_off : py_off + sub.shape[0], px_off : px_off + sub.shape[1]] = sub

    # No overlap with the 'Start!' banner: preserve _detect_board_item directly.
    if int(np.count_nonzero(sz_crop)) < 25:
        return True

    # Under 'Start!', bright yellow-green text plus its thick black outline trips
    # _detect_board_item's edge and dark_border gates. Real equipment badges have a
    # distinct purple background (H 112..158, disjoint from Start! H 14..45), or dark
    # border pixels outside the banner mask when Start! letters don't dominate the patch.
    patch_hsv = cv2.cvtColor(rgb[iy0:iy1, ix0:ix1], cv2.COLOR_RGB2HSV)
    npx = float(ph * pw)
    purple_bg = float(
        cv2.countNonZero(cv2.inRange(patch_hsv, (112, 55, 0), (158, 255, 180)))
    ) / npx
    if purple_bg >= 0.12:
        return True

    start_letters = int(
        cv2.countNonZero(cv2.inRange(patch_hsv, (14, 95, 175), (45, 255, 255)))
    )
    if start_letters >= 20:
        return False

    dark_mask = cv2.inRange(patch_hsv, (0, 0, 0), (180, 255, 75))
    non_start_dark = float(np.count_nonzero(dark_mask & (sz_crop == 0))) / npx
    return bool(non_start_dark >= 0.13)


def _resolve_rival_reader(reader: Any) -> RivalReader | None:
    """The screen reader's own copy, or one loaded once for calls without a reader."""
    global _RIVAL_READER
    if isinstance(getattr(reader, "_rival_reader", None), RivalReader):
        return reader._rival_reader
    if _RIVAL_READER is None:
        _RIVAL_READER = (RivalReader.load(),)
    return _RIVAL_READER[0]


def _classify_battle_troops(
    rgb: np.ndarray,
    occ_items: list[tuple[HexCoord, int, int, int, bool]],
    bank: _BattleBoardBank,
    rival_reader: RivalReader | None = None,
) -> dict[HexCoord, tuple[str | None, float]]:
    """Classify troop IDs and confidences from sprite patches below detected enemy HP bars."""
    out: dict[HexCoord, tuple[str | None, float]] = {}
    if not occ_items or bank.troop_vecs.shape[0] == 0:
        return {coord: (None, 0.0) for coord, _, _, _, _ in occ_items}

    patches: list[np.ndarray] = []
    for _, bar_x0, bar_y, _, _ in occ_items:
        bcx = bar_x0 + 18
        py0 = max(0, bar_y + 8)
        py1 = min(CLIENT_HEIGHT, bar_y + 72)
        px0 = max(0, bcx - 24)
        px1 = min(CLIENT_WIDTH, bcx + 24)
        patches.append(rgb[py0:py1, px0:px1])

    feats = _extract_patch_features_batch(patches)
    sims = _bank_sims(feats, bank.troop_vecs)
    occ_sims = _bank_sims(feats, bank.occ_vecs)

    for k, (coord, _, _, _, _) in enumerate(occ_items):
        tid, conf = _best_per_id_grouped(
            sims[k],
            bank.troop_unique_ids,
            bank.troop_starts,
            threshold=_PRIMARY_TROOP_THRESHOLD,
            margin_threshold=_PRIMARY_TROOP_MARGIN,
            fallback_id="unknown",
        )
        if tid != "unknown" and _occlusion_veto(conf, occ_sims[k]):
            tid = "unknown"

        # Mildly 'Start!'-occluded sprites can dip slightly below 0.58 while still beating
        # every other troop in the bank by >= 0.09 with a strict occlusion veto.
        if tid == "unknown":
            tid2, conf2 = _best_per_id_grouped(
                sims[k],
                bank.troop_unique_ids,
                bank.troop_starts,
                threshold=_SECONDARY_TROOP_THRESHOLD,
                margin_threshold=_SECONDARY_TROOP_MARGIN,
                fallback_id="unknown",
            )
            if tid2 != "unknown" and not _occlusion_veto(
                conf2, occ_sims[k], margin_threshold=_SECONDARY_OCCLUSION_MARGIN
            ):
                tid, conf = tid2, conf2

        if tid != "unknown" and (tid in TROOPS or is_board_modifier(tid)):
            out[coord] = (tid, float(conf))
        else:
            out[coord] = (None, float(conf))
    if rival_reader is not None:
        # The 'Start!' letters are new to this reader, so it needs a clearer lead than on a scout.
        for (coord, *_), (name, gap) in zip(occ_items, rival_reader.guess(feats, patches)):
            if name and gap >= BATTLE_MIN_GAP:
                out[coord] = (name, out[coord][1])
    return out


def read_enemy_battle_board(
    frame_rgb: Any,
    reader: Any = None,
    *,
    layout: UILayout | None = None,
) -> dict[str, dict[str, Any]]:
    """Read enemy units on the upper 4x5 hex grid from a `battle_start` RGB frame.

    Parameters
    ----------
    frame_rgb:
        Client RGB image array (608x1094 canonical; other sizes are cropped/resized via
        `mt_layout.crop_video_to_client`).
    reader:
        Optional `ScreenReader` instance whose immutable board troop bank and layout
        geometry are reused without mutating the reader. If `None`, board troop prototypes
        are lazily loaded once from `assets/templates/bank.npz` (thread-safe).
    layout:
        Optional `UILayout` override.

    Returns
    -------
    dict[str, dict[str, Any]]
        Mapping from `"row,col"` (row 0..3 enemy frontline..backline, col 0..4 left..right,
        matching `assets/dd2_battles.json` and `mt_sim.opp_to_global`) to:
        `{"row": int, "col": int, "troop_id": str | None, "stars": int,
          "has_item": bool, "confidence": float}`.
    """
    rgb = _normalize_client_rgb(frame_rgb)
    if rgb is None:
        return {}

    scouting_rect, hex_px = _resolve_geometry(reader, layout)
    sx0, sy0, sx1, sy1 = scouting_rect
    sb_rgb = rgb[sy0:sy1, sx0:sx1]
    if sb_rgb.size == 0:
        return {}

    sb_hsv = cv2.cvtColor(sb_rgb, cv2.COLOR_RGB2HSV)
    bars, start_zone = _detect_enemy_bars(sb_hsv, scouting_rect)
    if not bars:
        return {}

    rival_reader = _resolve_rival_reader(reader)
    occ_items: list[tuple[HexCoord, int, int, int, bool]] = []
    used_coords: set[HexCoord] = set()
    for bar_x0, bar_y, bw, _ in bars:
        sr_y0 = max(0, bar_y - 4)
        sr_y1 = min(CLIENT_HEIGHT, bar_y + 11)
        sr_x0 = max(0, bar_x0 - 24)
        sr_rgb = rgb[sr_y0:sr_y1, sr_x0:bar_x0]
        if sr_y0 >= sy0 and sr_y1 <= sy1 and sr_x0 >= sx0 and bar_x0 <= sx1:
            sr_hsv = sb_hsv[sr_y0 - sy0 : sr_y1 - sy0, sr_x0 - sx0 : bar_x0 - sx0]
        else:
            sr_hsv = cv2.cvtColor(sr_rgb, cv2.COLOR_RGB2HSV) if sr_rgb.size else sr_rgb

        sz_y0 = max(0, sr_y0 - sy0)
        sz_y1 = min(start_zone.shape[0], sr_y1 - sy0)
        sz_x0 = max(0, sr_x0 - sx0)
        sz_x1 = min(start_zone.shape[1], bar_x0 - sx0)
        start_crop = (
            start_zone[sz_y0:sz_y1, sz_x0:sz_x1]
            if (sz_y1 > sz_y0 and sz_x1 > sz_x0)
            else None
        )
        stars = _classify_battle_stars(sr_rgb, sr_hsv, start_crop)
        banner = start_zone[sz_y0:sz_y1, sz_x0 : max(0, bar_x0 + BADGE_RIGHT - sx0)]
        if rival_reader is not None and not banner.any():
            # White and yellow 'Start!' letters look like pearl and gold stars: clear badges only.
            badge = rgb[sr_y0:sr_y1, sr_x0 : bar_x0 + BADGE_RIGHT]
            stars = rival_reader.stars([badge], [stars])[0]
        has_item = _detect_battle_item(rgb, bar_x0, bar_y, start_zone, sx0, sy0)

        foot_x = float(bar_x0) + 0.35 * float(bw)
        foot_y = float(bar_y) + 76.0
        best_coord: HexCoord | None = None
        best_d2 = 54.0 * 54.0
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                cand = HexCoord(r, c)
                if cand in used_coords:
                    continue
                hx, hy = hex_px[r][c]
                d2 = (foot_x - float(hx)) ** 2 + (foot_y - float(hy)) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_coord = cand
        if best_coord is not None:
            used_coords.add(best_coord)
            occ_items.append((best_coord, bar_x0, bar_y, stars, has_item))

    if not occ_items:
        return {}

    bank = _resolve_bank(reader)
    troop_preds = _classify_battle_troops(rgb, occ_items, bank, rival_reader)

    result: dict[str, dict[str, Any]] = {}
    for coord, _, _, stars, has_item in sorted(occ_items, key=lambda x: (x[0].row, x[0].col)):
        tid, conf = troop_preds.get(coord, (None, 0.0))
        result[f"{coord.row},{coord.col}"] = {
            "row": int(coord.row),
            "col": int(coord.col),
            "troop_id": tid,
            "stars": int(stars),
            "has_item": bool(has_item),
            "confidence": round(float(conf), 4),
        }
    return result


def _parse_cell_coords(cell_key: str, unit: dict[str, Any]) -> tuple[int, int] | None:
    if "row" in unit and "col" in unit:
        try:
            row, col = int(unit["row"]), int(unit["col"])
            if 0 <= row < GRID_ROWS and 0 <= col < GRID_COLS:
                return row, col
            return None
        except (TypeError, ValueError):
            return None
    try:
        r_s, c_s = str(cell_key).split(",", 1)
        row, col = int(r_s), int(c_s)
        if 0 <= row < GRID_ROWS and 0 <= col < GRID_COLS:
            return row, col
    except (TypeError, ValueError):
        return None
    return None


def _clean_troop_id(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    tid = val.strip()
    if not tid or tid == "unknown":
        return None
    return tid


def _clean_stars(val: Any, default: int = 1) -> int:
    if val is None:
        return default
    try:
        return max(1, min(4, int(val)))
    except (TypeError, ValueError):
        return default


def fuse_enemy_battle_with_scout(
    battle_board: dict[str, dict[str, Any]] | None,
    scout_board: dict[str, dict[str, Any]] | None,
    *,
    recover_missing_row0: bool = True,
    battle_opponent_slot: int | None = None,
    scout_opponent_slot: int | None = None,
    battle_round: int | None = None,
    scout_round: int | None = None,
    battle_match_generation: int | None = None,
    scout_match_generation: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Fuse a `battle_start` enemy board reading with a same-round `scout_enemy_item` reading.

    Preserves all existing `(row, col, troop_id, stars, has_item, confidence)` fields and adds
    an `"id_source"` provenance tag (`"battle"` / `"scout_fused"` / `"scout_recovered"`):

    - Never overwrites already-confident `battle_board` troop IDs.
    - Fills `troop_id is None` cells from `scout_board` at the exact same `(row, col)` when
      stars are compatible (same star, +1 merge upgrade, or `Start!`-banner glare under-read
      to 1* on `(0,2)`/`(0,3)` unless that scouted unit moved elsewhere on the board).
    - When `recover_missing_row0=True`:
      * If `battle_board` is completely empty (e.g. Assassin jump on frame 0), recovers the
        full `scout_board` as `"scout_recovered"`.
      * If `len(battle_board) < len(scout_board)` and the board layout is consistent with the
        scout, recovers up to the unit-count deficit of missing row-0 scout cells (preferring
        `Start!`-occluded columns 2 and 3).
    - If opponent slot, round, or match generation metadata are supplied and do not match,
      fusion is skipped and only normalized `battle_board` entries are returned.
    """
    result: dict[str, dict[str, Any]] = {}
    if isinstance(battle_board, dict):
        for cell_key, unit in battle_board.items():
            if not isinstance(unit, dict):
                continue
            rc = _parse_cell_coords(str(cell_key), unit)
            if rc is None:
                continue
            row, col = rc
            canon_key = f"{row},{col}"
            try:
                conf = round(float(unit.get("confidence", 0.0) or 0.0), 4)
            except (TypeError, ValueError):
                conf = 0.0
            result[canon_key] = {
                "row": row,
                "col": col,
                "troop_id": _clean_troop_id(unit.get("troop_id")),
                "stars": _clean_stars(unit.get("stars"), default=1),
                "has_item": bool(unit.get("has_item", False)),
                "confidence": conf,
                "id_source": "battle",
            }

    def _sorted_result() -> dict[str, dict[str, Any]]:
        return dict(sorted(result.items(), key=lambda kv: (kv[1]["row"], kv[1]["col"])))

    # Enforce metadata match whenever caller provides slot, round, or match_generation.
    if (
        battle_opponent_slot is not None or scout_opponent_slot is not None
    ) and battle_opponent_slot != scout_opponent_slot:
        return _sorted_result()
    if (
        battle_round is not None or scout_round is not None
    ) and battle_round != scout_round:
        return _sorted_result()
    if (
        battle_match_generation is not None or scout_match_generation is not None
    ) and battle_match_generation != scout_match_generation:
        return _sorted_result()

    if not isinstance(scout_board, dict) or not scout_board:
        return _sorted_result()

    scout_norm: dict[str, tuple[int, int, str | None, int | None, bool]] = {}
    for cell_key, unit in scout_board.items():
        if not isinstance(unit, dict):
            continue
        rc = _parse_cell_coords(str(cell_key), unit)
        if rc is None:
            continue
        row, col = rc
        canon_key = f"{row},{col}"
        raw_stars = unit.get("stars")
        s_star = _clean_stars(raw_stars, default=1) if raw_stars is not None else None
        scout_norm[canon_key] = (
            row,
            col,
            _clean_troop_id(unit.get("troop_id")),
            s_star,
            bool(unit.get("has_item", False)),
        )

    if not scout_norm:
        return _sorted_result()

    # Detect units that clearly relocated to another cell in battle_board so we don't
    # copy their old identity onto a lower-star replacement at their former hex.
    moved_tids: set[tuple[str, int]] = set()
    for b_key, b_unit in result.items():
        b_tid = b_unit["troop_id"]
        if b_tid is None:
            continue
        s_entry = scout_norm.get(b_key)
        if s_entry is None or s_entry[2] != b_tid:
            moved_tids.add((b_tid, b_unit["stars"]))

    # Fusion A: fill missing troop_id on battle-detected cells at matching (row, col).
    for b_key, b_unit in result.items():
        if b_unit["troop_id"] is not None:
            continue
        s_entry = scout_norm.get(b_key)
        if s_entry is None:
            continue
        row, col, s_tid, s_star, _ = s_entry
        if s_tid is None:
            continue

        b_star = b_unit["stars"]
        in_start_zone = row == 0 and col in (2, 3)

        if s_star is None:
            compatible = True
        elif (s_tid, s_star) in moved_tids and b_star < s_star:
            compatible = False
        elif 0 <= (b_star - s_star) <= 1:
            compatible = True
        elif in_start_zone and b_star == 1 and s_star >= 2:
            compatible = True
        else:
            compatible = False

        if compatible:
            b_unit["troop_id"] = s_tid
            b_unit["id_source"] = "scout_fused"
            if in_start_zone and b_star == 1 and s_star is not None and s_star >= 2:
                b_unit["stars"] = s_star

    if not recover_missing_row0:
        return _sorted_result()

    # Fusion B (empty board): recover entire scout board when battle_start saw 0 units
    # (e.g. Assassin jump on frame 0).
    if len(result) == 0:
        for s_key, (row, col, s_tid, s_star, s_has_item) in scout_norm.items():
            result[s_key] = {
                "row": row,
                "col": col,
                "troop_id": s_tid,
                "stars": s_star if s_star is not None else 1,
                "has_item": s_has_item,
                "confidence": 0.0,
                "id_source": "scout_recovered",
            }
        return _sorted_result()

    # Fusion B (row-0 occlusion): recover missing frontline scout cells up to the
    # unit-count deficit when the overall board layout is consistent with the scout.
    deficit = len(scout_norm) - len(result)
    if deficit <= 0:
        return _sorted_result()

    overlap = len(set(result) & set(scout_norm))
    if len(result) >= 2 and overlap * 2 < len(result):
        return _sorted_result()

    missing_row0: list[tuple[int, int, str, tuple[int, int, str | None, int | None, bool]]] = []
    for s_key, entry in scout_norm.items():
        if s_key in result:
            continue
        row, col = entry[0], entry[1]
        if row == 0:
            prio = 0 if col in (2, 3) else (1 if col in (1, 4) else 2)
            missing_row0.append((prio, col, s_key, entry))

    missing_row0.sort(key=lambda x: (x[0], x[1]))
    for _, _, s_key, (row, col, s_tid, s_star, s_has_item) in missing_row0[:deficit]:
        result[s_key] = {
            "row": row,
            "col": col,
            "troop_id": s_tid,
            "stars": s_star if s_star is not None else 1,
            "has_item": s_has_item,
            "confidence": 0.0,
            "id_source": "scout_recovered",
        }

    return _sorted_result()


def enemy_board_to_global(board: dict[str, dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Map `read_enemy_battle_board` output to global 0..39 hex indices via `opp_to_global`."""
    from mt_sim import opp_to_global

    out: dict[int, dict[str, Any]] = {}
    for cell_key, unit in board.items():
        if "row" in unit and "col" in unit:
            row, col = int(unit["row"]), int(unit["col"])
        else:
            r_s, c_s = cell_key.split(",")
            row, col = int(r_s), int(c_s)
        out[opp_to_global(row, col)] = dict(unit)
    return out
