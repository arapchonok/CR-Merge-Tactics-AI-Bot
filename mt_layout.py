"""Normalized 9:16 UI geometry and client cropping for Clash Royale: Merge Tactics."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from contracts import GRID_COLS, GRID_ROWS, HexCoord, NormPoint, NormRect

# Exact client region inside 616x1130 desktop recordings (x, y, w, h).
VIDEO_CLIENT_CROP: tuple[int, int, int, int] = (0, 36, 608, 1094)
CLIENT_WIDTH: int = 608
CLIENT_HEIGHT: int = 1094

_W = float(CLIENT_WIDTH)
_H = float(CLIENT_HEIGHT)


def _np(x: float, y: float) -> NormPoint:
    return (x / _W, y / _H)


def _nr(x0: float, y0: float, x1: float, y1: float) -> NormRect:
    return (x0 / _W, y0 / _H, (x1 - x0) / _W, (y1 - y0) / _H)


def _pad_bottom_edge(arr: np.ndarray, target_h: int) -> np.ndarray:
    missing = target_h - arr.shape[0]
    if missing <= 0:
        return arr
    pad_width = ((0, missing), (0, 0), (0, 0)) if arr.ndim == 3 else ((0, missing), (0, 0))
    return np.pad(arr, pad_width, mode="edge")


def _pad_right_edge(arr: np.ndarray, target_w: int) -> np.ndarray:
    missing = target_w - arr.shape[1]
    if missing <= 0:
        return arr
    pad_width = ((0, 0), (0, missing), (0, 0)) if arr.ndim == 3 else ((0, 0), (0, missing))
    return np.pad(arr, pad_width, mode="constant")


def crop_video_to_client(frame: np.ndarray) -> np.ndarray:
    """Return a clean 608x1094 client-area frame from raw video or window captures.

    - Already (1094, 608, ...): returned unchanged.
    - Legacy (1080, 608, ...): edge-padded by 14 px at bottom (never stretched).
    - Desktop capture v1 (1130, 616, ...) or 1116..1160 x 608..640:
      slices [36 : min(h, 1130), 0 : 608] and pads bottom if < 1094.
    - Side-by-side v2 (w >= 1200, h >= 1000, e.g. 1636x1116):
      locates the right-hand game pane (x_client ~ 1027, or rightmost client edge
      when an emulator sidebar shifts the window right; y_top via white titlebar
      or y_client=1081 blue-bar fallback) and pads edges to (1094, 608).
    - Scaled 9:16 or arbitrary frames: cleanly resized to (608, 1094).
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim not in (2, 3) or frame.size == 0:
        raise ValueError("Expected a non-empty 2D or 3D numpy image array.")
    if frame.ndim == 3 and frame.shape[2] not in (1, 3, 4):
        raise ValueError(f"Unsupported channel count: {frame.shape[2]} (expected 1, 3, or 4).")

    h, w = frame.shape[:2]
    if h == CLIENT_HEIGHT and w == CLIENT_WIDTH:
        return frame

    if h == 1080 and w == CLIENT_WIDTH:
        return _pad_bottom_edge(frame, CLIENT_HEIGHT)

    x, y, cw, ch = VIDEO_CLIENT_CROP
    if 1116 <= h <= 1160 and 608 <= w <= 640:
        crop = frame[y : min(h, y + ch), x : x + cw]
        return _pad_bottom_edge(crop, CLIENT_HEIGHT)

    if w >= 1200 and h >= 1000:
        # Side-by-side desktop capture (e.g. 1636x1116, 1720x1108): locate right game pane.
        # Scan right-to-left up to w-400 so emulator sidebar/volume overlays on the left
        # do not pull x_client leftward or get mistaken for the game pane.
        scan_x0 = max(0, w - 646)
        scan_x1 = max(scan_x0 + 2, w - 400)
        band = frame[100 : min(h, 900), scan_x0:scan_x1]
        col_mean = band.mean(axis=(0, 2)) if band.ndim == 3 else band.mean(axis=0)
        x_client = max(0, w - CLIENT_WIDTH)
        found_x = False
        tb_h = min(h, 12)
        for idx in range(len(col_mean) - 21, 0, -1):
            if (
                col_mean[idx - 1] < 35.0
                and col_mean[idx] >= 40.0
                and float(col_mean[idx + 1 : idx + 21].mean()) >= 45.0
            ):
                cand_x = scan_x0 + idx
                if tb_h >= 4 and cand_x + 1 < w:
                    tb0 = float(frame[:tb_h, cand_x].mean())
                    tb1 = float(frame[:tb_h, cand_x + 1].mean())
                    if tb0 < 180.0 and tb1 >= 180.0:
                        cand_x += 1
                int_x0 = cand_x + 40
                int_x1 = min(w, cand_x + CLIENT_WIDTH - 40)
                if int_x1 > int_x0 and float(frame[100 : min(h, 900), int_x0:int_x1].mean()) < 35.0:
                    continue
                x_client = cand_x
                found_x = True
                break

        if not found_x and tb_h >= 4:
            tb_band = frame[:tb_h, scan_x0:scan_x1]
            tb_col = tb_band.mean(axis=(0, 2)) if tb_band.ndim == 3 else tb_band.mean(axis=0)
            for idx in range(len(tb_col) - 8, 0, -1):
                if (
                    tb_col[idx - 1] < 100.0
                    and tb_col[idx] >= 200.0
                    and float(tb_col[idx + 1 : idx + 7].mean()) >= 200.0
                ):
                    x_client = scan_x0 + idx
                    found_x = True
                    break

        if not found_x:
            full_band = frame[:, scan_x0:scan_x1]
            full_col = full_band.mean(axis=(0, 2)) if full_band.ndim == 3 else full_band.mean(axis=0)
            for idx in range(len(full_col) - 21, 0, -1):
                if (
                    full_col[idx - 1] <= 25.0
                    and (full_col[idx] - full_col[idx - 1]) >= 8.0
                    and float(full_col[idx + 1 : idx + 21].mean()) >= 26.0
                ):
                    cand_x = scan_x0 + idx
                    int_x0 = cand_x + 40
                    int_x1 = min(w, cand_x + CLIENT_WIDTH - 40)
                    if int_x1 > int_x0 and float(frame[:, int_x0:int_x1].mean()) < 24.0:
                        continue
                    x_client = cand_x
                    found_x = True
                    break

        tx0 = x_client + 40
        tx1 = min(w, x_client + CLIENT_WIDTH - 40)
        y_top: int | None = None
        if tx1 > tx0:
            strip = frame[: min(h, 60), tx0:tx1]
            row_min = np.min(strip, axis=(1, 2)) if strip.ndim == 3 else np.min(strip, axis=1)
            row_g = (
                strip[:, :, 1].mean(axis=1)
                if (strip.ndim == 3 and strip.shape[2] >= 2)
                else (strip[:, :, 0].mean(axis=1) if strip.ndim == 3 else strip.mean(axis=1))
            )
            for ry in range(1, len(row_min)):
                if row_min[ry - 1] >= 180 and row_g[ry] < 140.0:
                    y_top = ry
                    break

            if y_top is None and h > 1000 and frame.ndim == 3 and frame.shape[2] >= 3:
                bot = frame[1000:h, tx0:tx1]
                bg = bot[:, :, 1].mean(axis=1)
                bc0 = bot[:, :, 0].mean(axis=1)
                bc2 = bot[:, :, 2].mean(axis=1)
                for by in range(1, len(bg)):
                    if (
                        bg[by - 1] < 110.0
                        and bg[by] >= 130.0
                        and max(bc0[by], bc2[by]) >= 165.0
                        and min(bc0[by], bc2[by]) < 150.0
                    ):
                        y_top = max(0, 1000 + by - 1081)
                        break

        if y_top is None:
            no_white_titlebar = (
                h >= 1000
                and tx1 > tx0
                and float(frame[:8, tx0:tx1].mean()) < 180.0
            )
            if no_white_titlebar and h < CLIENT_HEIGHT:
                # Top/bottom OBS-cropped live window without titlebar (e.g. Video 4 1626x1066, pane ~613..615 wide).
                x_right = min(w, x_client + 632)
                if x_right > x_client + CLIENT_WIDTH:
                    r_band = frame[100 : min(h, 900), x_client + CLIENT_WIDTH - 1 : x_right]
                    rc = r_band.mean(axis=(0, 2)) if r_band.ndim == 3 else r_band.mean(axis=0)
                    for ri in range(1, len(rc)):
                        if float(rc[ri]) < 22.0 and float(rc[ri]) < 0.60 * float(rc[ri - 1]):
                            x_right = x_client + CLIENT_WIDTH - 1 + ri
                            break
                pane_w = x_right - x_client
                top_pad: int | None = None
                if tx1 > tx0 and h >= 115:
                    sep_strip = frame[75:115, tx0 : min(w, x_right - 20)]
                    if sep_strip.size > 0:
                        rm = sep_strip.mean(axis=(1, 2)) if sep_strip.ndim == 3 else sep_strip.mean(axis=1)
                        for sy in range(1, len(rm) - 1):
                            if rm[sy] < 48.0 and (rm[sy + 1] - rm[sy]) >= 14.0 and rm[sy] <= rm[sy - 1]:
                                y_sep = 75 + sy
                                if 88 <= y_sep <= 112:
                                    top_pad = 112 - y_sep
                                    break
                if top_pad is None:
                    top_pad = (CLIENT_HEIGHT - h) // 2 if pane_w > CLIENT_WIDTH + 2 else 0
                pane = frame[: min(h, CLIENT_HEIGHT - top_pad), x_client:x_right]
                if top_pad > 0:
                    pad_top = ((top_pad, 0), (0, 0), (0, 0)) if pane.ndim == 3 else ((top_pad, 0), (0, 0))
                    pane = np.pad(pane, pad_top, mode="edge")
                pane = _pad_bottom_edge(pane, CLIENT_HEIGHT)
                if pane_w < CLIENT_WIDTH:
                    return _pad_right_edge(pane, CLIENT_WIDTH)
                if pane_w <= CLIENT_WIDTH + 2:
                    return pane[:, :CLIENT_WIDTH]
                resized = cv2.resize(pane, (CLIENT_WIDTH, CLIENT_HEIGHT), interpolation=cv2.INTER_AREA)
                if frame.ndim == 3 and resized.ndim == 2:
                    resized = resized[:, :, None]
                return resized

            if no_white_titlebar and x_client > w - CLIENT_WIDTH + 40:
                y_top = 0
            else:
                y_top = max(0, min(28, h - CLIENT_HEIGHT)) if h >= CLIENT_HEIGHT else 28
        crop = frame[y_top : min(h, y_top + CLIENT_HEIGHT), x_client : min(w, x_client + CLIENT_WIDTH)]
        crop = _pad_bottom_edge(crop, CLIENT_HEIGHT)
        return _pad_right_edge(crop, CLIENT_WIDTH)

    if w >= 1000 and h < 1000:
        # Side-by-side desktop capture with h < 1000 (e.g. 1546x870 Video 6):
        # scan bounded 9:16 white titlebar candidates across rows and pick the
        # leftmost pane with confirmed dark bottom boundary (avoids locking onto
        # a right-side window that happens to have a lower white titlebar).
        lo_rw = max(200, int(0.32 * h))
        hi_rw = min(w - 40, int(0.72 * h))
        tb_rows = min(h, 60)

        def _collect_h_lt_1000_candidates(*, edge_split: bool) -> list[tuple[bool, int, int, int, int, int]]:
            cands: list[tuple[bool, int, int, int, int, int]] = []
            for ry in range(tb_rows - 1, -1, -1):
                row_slice = frame[ry]
                if row_slice.ndim == 2:
                    wmask = row_slice[:, :3].min(axis=1) >= 210
                else:
                    wmask = row_slice >= 210
                if edge_split and ry + 2 < h:
                    below = frame[ry + 2 : min(h, ry + 12)]
                    if below.size > 0:
                        if below.ndim == 3:
                            below_mean = below[:, :, :3].mean(axis=(0, 2))
                        else:
                            below_mean = below.mean(axis=0)
                        wmask = wmask & (below_mean < 210.0)
                padded = np.concatenate(([False], wmask, [False]))
                diff = np.diff(padded.astype(np.int8))
                for s_idx, e_idx in zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)):
                    x0 = int(s_idx)
                    x1 = int(e_idx)
                    rw = x1 - x0
                    if not (lo_rw <= rw <= hi_rw) or rw <= 40:
                        continue
                    if any(abs(x0 - cx0) <= 8 and abs(x1 - cx1) <= 8 for _, cx0, _, cx1, _, _ in cands):
                        continue
                    y_t = ry + 1
                    int_y1 = min(h, y_t + 80)
                    int_y0 = min(int_y1, y_t + 10)
                    if int_y1 <= int_y0:
                        continue
                    interior = frame[int_y0:int_y1, x0 + 20 : x1 - 20]
                    if interior.size == 0 or float(interior.mean()) >= 220.0:
                        continue
                    y_scan0 = max(y_t + 100, min(h, int(y_t + 1.74 * rw)))
                    y_scan1 = min(h, int(y_t + 1.88 * rw))
                    y_b = min(h, y_t + round(rw * float(CLIENT_HEIGHT) / float(CLIENT_WIDTH)))
                    has_bot_drop = False
                    if y_scan1 - y_scan0 >= 7:
                        bot_band = frame[y_scan0:y_scan1, x0 + 20 : x1 - 20]
                        rm = bot_band.mean(axis=(1, 2)) if bot_band.ndim == 3 else bot_band.mean(axis=1)
                        for i in range(1, len(rm) - 5):
                            if float(rm[i - 1]) >= 48.0 and bool(np.all(rm[i : i + 6] < 36.0)):
                                y_b = y_scan0 + i
                                has_bot_drop = True
                                break
                    if y_b > y_t + 100 and x1 > x0 + 100:
                        cands.append((has_bot_drop, x0, y_t, x1, rw, y_b))
            return cands

        candidates = _collect_h_lt_1000_candidates(edge_split=False) if hi_rw >= lo_rw else []
        if not candidates and hi_rw >= lo_rw:
            candidates = _collect_h_lt_1000_candidates(edge_split=True)
        if candidates:
            _, x0, y_top, x1, _, y_bot = min(candidates, key=lambda c: (not c[0], c[1], c[2]))
            pane = frame[y_top:y_bot, x0:x1]
            interp = (
                cv2.INTER_AREA
                if (pane.shape[1] > CLIENT_WIDTH or pane.shape[0] > CLIENT_HEIGHT)
                else cv2.INTER_LINEAR
            )
            resized = cv2.resize(pane, (CLIENT_WIDTH, CLIENT_HEIGHT), interpolation=interp)
            if frame.ndim == 3 and resized.ndim == 2:
                resized = resized[:, :, None]
            return resized

    interp = cv2.INTER_AREA if (w > CLIENT_WIDTH or h > CLIENT_HEIGHT) else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (CLIENT_WIDTH, CLIENT_HEIGHT), interpolation=interp)
    if frame.ndim == 3 and resized.ndim == 2:
        resized = resized[:, :, None]
    return resized


# Empirically measured pointy-top hex row geometry on 608x1094 client frame
# (verified against f=4090 cyan grid, f=2250, and f=540 grass transitions).
# Even rows (0, 2) shift right by +0.5*dx; odd rows (1, 3) sit flush left.
_HEX_ROW_PARAMS: tuple[tuple[float, float, float], ...] = (
    (191.5 / _W, 62.8 / _W, 648.5 / _H),  # row 0 (frontline)
    (158.0 / _W, 63.2 / _W, 691.5 / _H),  # row 1
    (189.5 / _W, 63.8 / _W, 737.0 / _H),  # row 2
    (156.5 / _W, 64.2 / _W, 785.0 / _H),  # row 3 (backline)
)

# Upper-half opponent 4x5 battlefield hex geometry during SCOUTING (row 0 = frontline near river, row 3 = backline).
_SCOUT_HEX_ROW_PARAMS: tuple[tuple[float, float, float], ...] = (
    (160.0 / _W, 62.0 / _W, 607.0 / _H),  # opponent row 0 (frontline, flush left)
    (192.5 / _W, 61.2 / _W, 567.0 / _H),  # opponent row 1 (shifted right)
    (163.0 / _W, 60.8 / _W, 528.0 / _H),  # opponent row 2 (flush left)
    (194.0 / _W, 60.0 / _W, 491.0 / _H),  # opponent row 3 (backline, shifted right)
)


@dataclass(frozen=True)
class UILayout:
    """Normalized 0..1 UI click targets and vision ROIs for 9:16 client frames."""

    # Interactive tap/drag points required by mt_bot.py
    damage_close_button: NormPoint = _np(225.0, 146.0)
    scouting_back_button: NormPoint = _np(302.0, 1011.0)
    top_player_slot_points: tuple[NormPoint, NormPoint, NormPoint, NormPoint] = (
        _np(76.0, 48.0),
        _np(228.0, 48.0),
        _np(380.0, 48.0),
        _np(532.0, 48.0),
    )
    unit_sell_button: NormPoint = _np(441.0, 502.0)  # Bench / 1-button 4-line popup default
    unit_sell_button_equipped: NormPoint = _np(364.0, 693.0)  # 2-button equipped layout
    unit_unequip_button: NormPoint = _np(516.0, 693.0)
    unit_popup_dismiss_point: NormPoint = _np(135.0, 365.0)  # Empty top-left stone pedestal (never hits (3,0) unit)
    bench_sell_drop_point: NormPoint = _np(289.5, 1012.0)  # Shop "Drag troops here to sell!" drop zone
    quest_claim_button: NormPoint = _np(524.0, 691.0)
    inventory_item_slot: NormPoint = _np(166.0, 926.0)
    quest_option_points: tuple[NormPoint, NormPoint] = (
        _np(300.0, 463.0),
        _np(300.0, 625.0),
    )
    shop_slot_centers: tuple[NormPoint, NormPoint, NormPoint] = (
        _np(185.5, 1012.0),
        _np(289.5, 1012.0),
        _np(393.5, 1012.0),
    )
    bench_slot_centers: tuple[NormPoint, NormPoint, NormPoint, NormPoint, NormPoint] = (
        _np(142.0, 874.0),
        _np(204.0, 874.0),
        _np(267.0, 874.0),
        _np(330.0, 874.0),
        _np(392.0, 874.0),
    )
    # Slots 0 and 1 while an item lies in the inventory: its icon (145-200, 890-946) covers their lower corner.
    bench_press_beside_item: tuple[NormPoint, NormPoint] = (_np(128.0, 861.0), _np(214.0, 863.0))

    # Shop card ROIs (slots 0..2)
    shop_card_rects: tuple[NormRect, NormRect, NormRect] = (
        _nr(143.0, 958.0, 228.0, 1066.0),
        _nr(247.0, 958.0, 332.0, 1066.0),
        _nr(351.0, 958.0, 436.0, 1066.0),
    )
    shop_portrait_rects: tuple[NormRect, NormRect, NormRect] = (
        _nr(158.0, 968.0, 207.0, 1028.0),
        _nr(262.0, 968.0, 311.0, 1028.0),
        _nr(366.0, 968.0, 415.0, 1028.0),
    )
    shop_minimized_portrait_rects: tuple[NormRect, NormRect, NormRect] = (
        _nr(169.0, 985.0, 198.0, 1021.0),
        _nr(273.0, 985.0, 302.0, 1021.0),
        _nr(377.0, 985.0, 406.0, 1021.0),
    )
    shop_minimized_card_rects: tuple[NormRect, NormRect, NormRect] = (
        _nr(159.0, 975.0, 212.0, 1043.0),
        _nr(263.0, 975.0, 316.0, 1043.0),
        _nr(367.0, 975.0, 420.0, 1043.0),
    )
    shop_trait_left_rects: tuple[NormRect, NormRect, NormRect] = (
        _nr(159.0, 1033.0, 183.0, 1057.0),
        _nr(263.0, 1033.0, 287.0, 1057.0),
        _nr(367.0, 1033.0, 391.0, 1057.0),
    )
    shop_trait_right_rects: tuple[NormRect, NormRect, NormRect] = (
        _nr(187.0, 1033.0, 211.0, 1057.0),
        _nr(291.0, 1033.0, 315.0, 1057.0),
        _nr(395.0, 1033.0, 419.0, 1057.0),
    )
    shop_cost_badge_rects: tuple[NormRect, NormRect, NormRect] = (
        _nr(130.0, 946.0, 157.0, 982.0),
        _nr(234.0, 946.0, 261.0, 982.0),
        _nr(338.0, 946.0, 365.0, 982.0),
    )
    shop_cost_digit_rects: tuple[NormRect, NormRect, NormRect] = (
        _nr(132.0, 950.0, 155.0, 972.0),
        _nr(236.0, 950.0, 259.0, 972.0),
        _nr(340.0, 950.0, 363.0, 972.0),
    )
    shop_minimized_cost_digit_rects: tuple[NormRect, NormRect, NormRect] = (
        _nr(151.0, 968.0, 170.0, 990.0),
        _nr(255.0, 968.0, 274.0, 990.0),
        _nr(359.0, 968.0, 378.0, 990.0),
    )
    shop_arrow_rects: tuple[NormRect, NormRect, NormRect] = (
        _nr(207.0, 948.0, 237.0, 988.0),
        _nr(311.0, 948.0, 341.0, 988.0),
        _nr(415.0, 948.0, 445.0, 988.0),
    )

    # Inventory & HUD ROIs
    inventory_slot_rect: NormRect = _nr(140.0, 900.0, 192.0, 952.0)
    elixir_drop_rect: NormRect = _nr(464.0, 988.0, 526.0, 1058.0)
    elixir_digit_rect: NormRect = _nr(470.0, 1006.0, 520.0, 1058.0)
    arena_modifier_rect: NormRect = _nr(462.0, 957.0, 496.0, 995.0)
    arena_modifier_hex_rect: NormRect = _nr(452.0, 948.0, 504.0, 1004.0)
    time_left_rect: NormRect = _nr(515.0, 150.0, 562.0, 176.0)
    team_cap_badge_rect: NormRect = _nr(252.0, 394.0, 370.0, 434.0)
    team_cap_text_rect: NormRect = _nr(290.0, 407.0, 368.0, 429.0)
    team_cap_pawn_rect: NormRect = _nr(255.0, 396.0, 290.0, 432.0)
    round_label_rect: NormRect = _nr(12.0, 126.0, 76.0, 152.0)
    round_digit_rect: NormRect = _nr(80.0, 126.0, 106.0, 152.0)
    phase_text_rect: NormRect = _nr(12.0, 150.0, 140.0, 172.0)
    bench_full_banner_rect: NormRect = _nr(152.0, 456.0, 458.0, 576.0)

    # Player HP (top 4-player bar + bottom-right king badge fallback)
    top_player_bar_rect: NormRect = _nr(0.0, 0.0, 608.0, 118.0)
    king_hp_badge_rect: NormRect = _nr(508.0, 762.0, 530.0, 776.0)

    # Modal & overlay ROIs
    damage_close_rect: NormRect = _nr(208.0, 126.0, 241.0, 159.0)
    damage_panel_rect: NormRect = _nr(12.0, 130.0, 235.0, 350.0)
    scouting_back_rect: NormRect = _nr(180.0, 960.0, 425.0, 1051.0)
    scouting_back_text_rect: NormRect = _nr(270.0, 985.0, 385.0, 1030.0)
    scouting_board_rect: NormRect = _nr(130.0, 385.0, 485.0, 625.0)
    scouted_bench_slot_rects: tuple[NormRect, NormRect, NormRect, NormRect, NormRect] = (
        _nr(182.0, 296.0, 240.0, 352.0),
        _nr(240.0, 296.0, 298.0, 352.0),
        _nr(298.0, 296.0, 356.0, 352.0),
        _nr(356.0, 296.0, 414.0, 352.0),
        _nr(414.0, 296.0, 472.0, 352.0),
    )
    scouting_trait_column_rect: NormRect = _nr(10.0, 332.0, 68.0, 625.0)
    scouting_trait_icon_rects: tuple[NormRect, ...] = (
        _nr(18.0, 341.0, 48.0, 371.0),
        _nr(18.0, 388.0, 48.0, 418.0),
        _nr(18.0, 435.0, 48.0, 465.0),
        _nr(18.0, 482.0, 48.0, 512.0),
        _nr(18.0, 529.0, 48.0, 559.0),
        _nr(18.0, 576.0, 48.0, 606.0),
    )
    scouting_trait_badge_rects: tuple[NormRect, ...] = (
        _nr(32.0, 360.0, 66.0, 380.0),
        _nr(32.0, 407.0, 66.0, 427.0),
        _nr(32.0, 454.0, 66.0, 474.0),
        _nr(32.0, 501.0, 66.0, 521.0),
        _nr(32.0, 548.0, 66.0, 568.0),
        _nr(32.0, 595.0, 66.0, 615.0),
    )

    unit_popup_hp_bar_rect: NormRect = _nr(296.0, 289.0, 574.0, 298.0)
    unit_popup_header_rect: NormRect = _nr(420.0, 140.0, 580.0, 260.0)
    unit_popup_panel_rect: NormRect = _nr(295.0, 320.0, 580.0, 460.0)
    unit_popup_sell_1btn_rect: NormRect = _nr(368.0, 476.0, 511.0, 527.0)
    unit_popup_sell_2btn_rect: NormRect = _nr(292.0, 668.0, 435.0, 719.0)
    unit_popup_sell_search_rect: NormRect = _nr(285.0, 340.0, 590.0, 735.0)
    quest_claim_ring_rect: NormRect = _nr(500.0, 660.0, 546.0, 704.0)

    quest_close_rect: NormRect = _nr(475.0, 340.0, 535.0, 405.0)
    quest_modal_frame_rect: NormRect = _nr(95.0, 365.0, 510.0, 715.0)
    quest_card_rects: tuple[NormRect, NormRect] = (
        _nr(115.0, 390.0, 485.0, 535.0),
        _nr(115.0, 555.0, 485.0, 695.0),
    )
    quest_icon_rects: tuple[NormRect, NormRect] = (
        _nr(145.0, 405.0, 240.0, 515.0),
        _nr(145.0, 570.0, 240.0, 680.0),
    )
    quest_title_rects: tuple[NormRect, NormRect] = (
        _nr(248.0, 412.0, 472.0, 442.0),
        _nr(248.0, 572.0, 472.0, 601.0),
    )
    quest_desc_rects: tuple[NormRect, NormRect] = (
        _nr(248.0, 456.0, 476.0, 506.0),
        _nr(248.0, 615.0, 476.0, 666.0),
    )
    quest_recruit_portrait_rects: tuple[NormRect, NormRect] = (
        _nr(165.0, 404.0, 214.0, 464.0),
        _nr(165.0, 563.0, 214.0, 623.0),
    )

    # Arena + bench composite crop for fast single HSV conversion
    arena_bench_rect: NormRect = _nr(95.0, 510.0, 505.0, 905.0)
    arena_orb_rect: NormRect = _nr(100.0, 420.0, 510.0, 800.0)

    # Bench geometry (relative to bench_slot_centers[s].x) & 3D sprite ROIs
    bench_hp_y_span: tuple[float, float] = (770.0 / _H, 836.0 / _H)
    bench_hp_half_w: float = 32.0 / _W
    bench_plank_y_span: tuple[float, float] = (852.0 / _H, 892.0 / _H)
    bench_plank_half_w: float = 20.0 / _W
    bench_sprite_rects: tuple[NormRect, NormRect, NormRect, NormRect, NormRect] = (
        _nr(118.0, 822.0, 166.0, 888.0),
        _nr(180.0, 822.0, 228.0, 888.0),
        _nr(243.0, 822.0, 291.0, 888.0),
        _nr(306.0, 822.0, 354.0, 888.0),
        _nr(368.0, 822.0, 416.0, 888.0),
    )

    # Board geometry (relative to hex_center(coord))
    board_grass_half_w: float = 18.0 / _W
    board_grass_dy_top: float = -20.0 / _H
    board_grass_dy_bot: float = 12.0 / _H
    board_hp_search_half_w: float = 24.0 / _W
    board_hp_search_dy_top: float = -108.0 / _H
    board_hp_search_dy_bot: float = -45.0 / _H

    def hex_center(self, coord: HexCoord) -> NormPoint:
        """Return the normalized center of a 4x5 battlefield hex."""
        if not (0 <= coord.row < GRID_ROWS and 0 <= coord.col < GRID_COLS):
            raise ValueError(f"HexCoord out of 4x5 bounds: ({coord.row}, {coord.col})")
        x0, dx, y = _HEX_ROW_PARAMS[coord.row]
        return (x0 + coord.col * dx, y)

    def scouted_hex_center(self, coord: HexCoord) -> NormPoint:
        """Return the normalized center of an opponent's 4x5 upper-arena hex during SCOUTING."""
        if not (0 <= coord.row < GRID_ROWS and 0 <= coord.col < GRID_COLS):
            raise ValueError(f"HexCoord out of 4x5 bounds: ({coord.row}, {coord.col})")
        x0, dx, y = _SCOUT_HEX_ROW_PARAMS[coord.row]
        return (x0 + coord.col * dx, y)

    @staticmethod
    def to_pixel_point(pt: NormPoint, width: int = CLIENT_WIDTH, height: int = CLIENT_HEIGHT) -> tuple[int, int]:
        px = max(0, min(width - 1, int(round(pt[0] * width))))
        py = max(0, min(height - 1, int(round(pt[1] * height))))
        return (px, py)

    @staticmethod
    def to_pixel_rect(
        rect: NormRect, width: int = CLIENT_WIDTH, height: int = CLIENT_HEIGHT
    ) -> tuple[int, int, int, int]:
        x0 = max(0, min(width - 1, int(round(rect[0] * width))))
        y0 = max(0, min(height - 1, int(round(rect[1] * height))))
        x1 = max(x0 + 1, min(width, int(round((rect[0] + rect[2]) * width))))
        y1 = max(y0 + 1, min(height, int(round((rect[1] + rect[3]) * height))))
        return (x0, y0, x1, y1)


DEFAULT_LAYOUT = UILayout()
