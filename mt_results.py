"""Post-match result reading: final place (1-4) and trophy delta (+15 / -8).

Two post-match pages exist:
  * the laurel page (big place digit, a dark pill with a star icon and the trophy change below it);
  * the scoreboard page (4 player rows, ours highlighted yellow; rank number at the right).
Coordinates are fractions of the 608x1094 client frame so other capture sizes scale.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Trophy pill under the laurel: digits (and sign) are white glyphs on a dark pill.
_PILL_DIGITS = (290 / 608, 448 / 1094, 372 / 608, 492 / 1094)
_PILL_FULL = (232 / 608, 440 / 1094, 378 / 608, 498 / 1094)
# Scoreboard rows (rank 1..4), x-span of the player cards.
_ROW_X = (200 / 608, 600 / 608)
_ROW_Y = ((268 / 1094, 378 / 1094), (412 / 1094, 522 / 1094), (557 / 1094, 667 / 1094), (702 / 1094, 812 / 1094))


def _rect(rgb: np.ndarray, frac: tuple[float, float, float, float]) -> np.ndarray:
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = frac
    return rgb[int(y0 * h) : int(y1 * h), int(x0 * w) : int(x1 * w)]


def _has_post_match_dark_vignette(rgb: np.ndarray) -> bool:
    """Post-match overlays dim the left castle wall well below live gameplay brightness."""
    h, w = rgb.shape[:2]
    side = rgb[int(0.20 * h) : int(0.60 * h), int(0.03 * w) : int(0.15 * w)]
    if side.size == 0:
        return False
    return float(np.median(side.max(axis=2))) <= 85.0


def _find_laurel_bbox(rgb: np.ndarray) -> tuple[int, int, int, int] | None:
    """Locate (gx0, gy0, gx1, gy1) of the centered green laurel wreath, or None."""
    import cv2

    if rgb is None or getattr(rgb, "ndim", 0) != 3:
        return None
    h, w = rgb.shape[:2]
    if h < 100 or w < 100 or not _has_post_match_dark_vignette(rgb):
        return None
    x0, x1 = int(0.22 * w), int(0.78 * w)
    y0, y1 = int(0.12 * h), int(0.62 * h)
    sub = rgb[y0:y1, x0:x1]
    if sub.size == 0:
        return None
    hsv = cv2.cvtColor(np.ascontiguousarray(sub), cv2.COLOR_RGB2HSV)
    green = cv2.inRange(hsv, (36, 85, 75), (85, 255, 255))
    ys, xs = np.where(green > 0)
    if len(xs) < int(0.022 * h * w):
        return None
    gx0 = int(np.percentile(xs, 2)) + x0
    gx1 = int(np.percentile(xs, 98)) + x0
    gy0 = int(np.percentile(ys, 2)) + y0
    gy1 = int(np.percentile(ys, 98)) + y0
    gw, gh = gx1 - gx0, gy1 - gy0
    cx_frac = 0.5 * float(gx0 + gx1) / float(w)
    if not (0.26 <= float(gw) / float(w) <= 0.46 and 0.15 <= float(gh) / float(h) <= 0.27):
        return None
    if abs(cx_frac - 0.50) > 0.08:
        return None
    return (gx0, gy0, gx1, gy1)


def read_laurel_place(rgb: np.ndarray) -> int | None:
    """Read final place (1..4) from the big 3D digit inside the green laurel wreath."""
    import cv2

    bbox = _find_laurel_bbox(rgb)
    if bbox is None:
        return None
    gx0, gy0, gx1, gy1 = bbox
    gw, gh = gx1 - gx0, gy1 - gy0
    cx0, cx1 = gx0 + int(0.27 * gw), gx0 + int(0.73 * gw)
    cy0, cy1 = gy0 + int(0.18 * gh), gy0 + int(0.76 * gh)
    d_rgb = rgb[cy0:cy1, cx0:cx1]
    if d_rgb.size == 0:
        return None
    d_hsv = cv2.cvtColor(np.ascontiguousarray(d_rgb), cv2.COLOR_RGB2HSV)
    not_green = cv2.inRange(d_hsv, (36, 85, 70), (85, 255, 255)) == 0
    fg = (d_hsv[:, :, 2] >= 110) & not_green
    fg_cnt = int(np.count_nonzero(fg))
    if fg_cnt < max(40, int(0.15 * d_rgb.shape[0] * d_rgb.shape[1])):
        return None
    r_m, g_m, b_m = (float(v) for v in d_rgb[fg].mean(axis=0))
    _, dxs = np.where(fg)
    dw_frac = float(np.percentile(dxs, 95) - np.percentile(dxs, 5)) / float(max(1, d_rgb.shape[1]))

    # 2nd: cool silver / ice-blue (B > G > R)
    if b_m > r_m + 20.0 and g_m > r_m + 8.0:
        return 2
    # 4th: lavender / purple (B >> R >= G)
    if b_m > g_m + 25.0 and r_m >= g_m - 12.0:
        return 4
    # 1st (narrow gold '1') vs 3rd (wide bronze '3')
    if r_m > b_m + 45.0:
        return 1 if dw_frac < 0.64 else 3
    return None


def read_scoreboard_place(rgb: np.ndarray) -> int | None:
    """Our final place from the yellow-highlighted scoreboard row, or None if not on that page."""
    import cv2

    if rgb is None or getattr(rgb, "ndim", 0) != 3:
        return None
    h, w = rgb.shape[:2]
    if h < 100 or w < 100:
        return None
    fracs: list[float] = []
    for y0, y1 in _ROW_Y:
        roi = rgb[int(y0 * h) : int(y1 * h), int(_ROW_X[0] * w) : int(_ROW_X[1] * w)]
        if roi.size == 0:
            return None
        hsv = cv2.cvtColor(np.ascontiguousarray(roi), cv2.COLOR_RGB2HSV)
        yellow = cv2.inRange(hsv, (15, 120, 170), (35, 255, 255))
        fracs.append(float(np.count_nonzero(yellow)) / float(yellow.size))
    best = int(np.argmax(fracs))
    others = sorted(fracs)[:-1]
    if fracs[best] >= 0.30 and (not others or others[-1] <= 0.15):
        return best + 1

    # Staggered right-to-left slide-in fallback: lower rows enter from x ~ 0.78..0.99 last.
    if _has_post_match_dark_vignette(rgb):
        r_fracs: list[float] = []
        rx0, rx1 = int((475 / 608) * w), int((604 / 608) * w)
        if rx1 > rx0:
            for y0, y1 in _ROW_Y:
                roi_r = rgb[int(y0 * h) : int(y1 * h), rx0:rx1]
                if roi_r.size == 0:
                    return None
                hsv_r = cv2.cvtColor(np.ascontiguousarray(roi_r), cv2.COLOR_RGB2HSV)
                yel_r = cv2.inRange(hsv_r, (15, 120, 170), (35, 255, 255))
                r_fracs.append(float(np.count_nonzero(yel_r)) / float(yel_r.size))
            r_best = int(np.argmax(r_fracs))
            r_others = sorted(r_fracs)[:-1]
            if r_fracs[r_best] >= 0.36 and (not r_others or r_others[-1] <= 0.10):
                return r_best + 1
    return None


def read_post_match_place(rgb: np.ndarray) -> int | None:
    """Read exact final place (1..4) from either the laurel page or the scoreboard page."""
    place = read_laurel_place(rgb)
    if place is not None:
        return place
    return read_scoreboard_place(rgb)


def _pill_present_rect(rgb: np.ndarray, pill_frac: tuple[float, float, float, float]) -> bool:
    import cv2

    roi = _rect(rgb, pill_frac)
    if roi.size == 0:
        return False
    dark = float(np.count_nonzero(roi.max(axis=2) <= 68)) / float(roi.shape[0] * roi.shape[1])
    hsv = cv2.cvtColor(np.ascontiguousarray(roi), cv2.COLOR_RGB2HSV)
    star = float(np.count_nonzero(cv2.inRange(hsv, (8, 100, 130), (30, 255, 255)))) / float(roi.size / 3)
    return dark >= 0.22 and star >= 0.008


def _pill_present(rgb: np.ndarray) -> bool:
    return _pill_present_rect(rgb, _PILL_FULL)


def _locate_pill_digits_frac(rgb: np.ndarray) -> tuple[float, float, float, float] | None:
    import cv2

    # Never read a scoreboard player card as a laurel trophy pill.
    if read_scoreboard_place(rgb) is not None:
        return None
    bbox = _find_laurel_bbox(rgb)
    if bbox is not None:
        # During the reward animation the pill slides independently of
        # the wreath. A fixed window can clip +14 into a plausible "31".
        h, w = rgb.shape[:2]
        top = bbox[3] + round(24 * h / 1094)
        patch = rgb[top:top + round(100 * h / 1094), round(240 * w / 608):round(300 * w / 608)]
        if patch.size:
            hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
            star = cv2.inRange(hsv, (8, 45, 35), (30, 255, 255))
            ys, xs = np.nonzero(star)
            if (0.035 <= ys.size / star.size <= 0.20
                    and 0.35 <= np.median(xs) / star.shape[1] <= 0.78):
                center = (top + float(np.median(ys))) / h
                return (296 / 608, center - 22 / 1094, 372 / 608, center + 22 / 1094)
    if _pill_present_rect(rgb, _PILL_FULL):
        return _PILL_DIGITS
    if bbox is None:
        return None
    h = rgb.shape[0]
    _, _, _, gy1 = bbox
    # Shifted laurel (e.g. 3-reward-box layout): trophy pill sits ~24..72px below laurel bottom.
    for dy_px in (56, 48, 36, 68, 24):
        y_top = (gy1 + dy_px) / float(h)
        y_bot = y_top + (58.0 / 1094.0)
        if y_bot >= 0.85:
            continue
        cand_full = (_PILL_FULL[0], y_top, _PILL_FULL[2], y_bot)
        if _pill_present_rect(rgb, cand_full):
            d_top = y_top + (8.0 / 1094.0)
            d_bot = y_top + (52.0 / 1094.0)
            return (_PILL_DIGITS[0], d_top, _PILL_DIGITS[2], d_bot)
    return None


def _glyph_sign(roi: np.ndarray) -> int:
    """Read the leftmost bright glyph. A plus is ~0.6 of the digit height; the minus is a
    small ~6x6 dash (recordings "-13", "-6"), so a flat-or-short leftmost glyph is minus."""
    import cv2

    mx = roi.max(axis=2)
    mn = roi.min(axis=2)
    for thr in (165, 110):
        mask = ((mx >= thr) & ((mx.astype(np.int16) - mn) <= 75)).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        comps = [stats[i] for i in range(1, n) if stats[i][cv2.CC_STAT_AREA] >= 6]
        if comps:
            left = min(comps, key=lambda s: s[cv2.CC_STAT_LEFT])
            bw, bh = int(left[cv2.CC_STAT_WIDTH]), int(left[cv2.CC_STAT_HEIGHT])
            tallest = max(int(c[cv2.CC_STAT_HEIGHT]) for c in comps)
            if bh * 2 < bw or (tallest >= 12 and bh <= 0.42 * tallest):
                return -1
            return 1
    return 1


def _sliding_pill_roi(rgb: np.ndarray) -> np.ndarray | None:
    """Digits of a trophy pill whose results page is sliding off to the left.

    After Leave (3rd/4th place) the laurel page with the loss ("-13") shows only briefly
    and then slides left to the scoreboard. Accept the pill only while its minus sign is
    fully on screen, so a clipped "-13" is never read as "3", and only inside a dark pill."""
    import cv2

    if rgb is None or getattr(rgb, "ndim", 0) != 3 or not _has_post_match_dark_vignette(rgb):
        return None
    if _find_laurel_bbox(rgb) is not None:
        return None
    img = rgb if rgb.shape[:2] == (1094, 608) else cv2.resize(rgb, (608, 1094), interpolation=cv2.INTER_AREA)
    y0 = 430
    band = img[y0:505, :380]
    mx = band.max(axis=2).astype(np.int16)
    mn = band.min(axis=2).astype(np.int16)
    mask = ((mx >= 165) & (mx - mn <= 75)).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = sorted(
        (tuple(int(v) for v in st[i][:4]) for i in range(1, n) if st[i][cv2.CC_STAT_AREA] >= 6),
        key=lambda c: c[0],
    )
    digits = [c for c in comps if 18 <= c[3] <= 32 and 5 <= c[2] <= 26]
    vmax = img.max(axis=2)
    for i, first in enumerate(digits):
        group = [first]
        for d in digits[i + 1:]:
            prev = group[-1]
            if d[0] - (prev[0] + prev[2]) <= 8 and abs(d[1] - first[1]) <= 5:
                group.append(d)
            else:
                break
        if len(group) > 3:
            continue
        cy = first[1] + first[3] / 2.0
        minus = [
            c for c in comps
            if c[3] <= 9 and 4 <= c[2] <= 12 and c[0] >= 2
            and first[0] - 10 <= c[0] + c[2] <= first[0]
            and abs(c[1] + c[3] / 2.0 - cy) <= 5
        ]
        if not minus:
            continue
        m = minus[-1]
        right = group[-1][0] + group[-1][2]
        yc = int(y0 + cy)
        pill_right = vmax[yc - 6:yc + 6, right + 3:right + 12]
        if pill_right.size == 0 or float(np.mean(pill_right)) > 70:
            continue
        if m[0] >= 10:
            pill_left = vmax[yc - 6:yc + 6, m[0] - 8:m[0] - 2]
            if pill_left.size and float(np.mean(pill_left)) > 70:
                continue
        top = y0 + min(g[1] for g in group) - 4
        bot = y0 + max(g[1] + g[3] for g in group) + 4
        return np.ascontiguousarray(img[max(0, top):bot, max(0, m[0] - 3):right + 3])
    return None


def _ocr_pill_digits(roi: np.ndarray, reader: Any) -> int | None:
    """Unsigned pill value. On a fading screen require contrast and two agreeing reads."""
    brightness = roi.max(axis=2)
    white = float(np.percentile(brightness, 95))
    dim = white < 110
    if dim:
        background = float(np.median(brightness))
        if white - background < 16:
            return None
        mono = np.clip((brightness.astype(np.float32) - background) * (245 / (white - background)), 0, 255)
        roi = np.repeat(mono.astype(np.uint8)[:, :, None], 3, axis=2)
    previous = None
    for vt in (205, 155, 110):
        try:
            text = reader._ocr_glyphs(
                roi, allowed="0123456789", v_thresh=vt, s_max=75, min_h=8, min_area=12, hsv_roi=None
            )
        except Exception:
            return None
        if text and text.isdigit():
            val = int(text)
            if val > 99:
                # A leading '+' sometimes OCRs as '4': drop it.
                val = int(text[-2:])
            if val < 2:
                continue
            if not dim or previous == val:
                return val
            previous = val
    return None


def read_trophy_delta(rgb: np.ndarray, reader: Any) -> int | None:
    """Trophy change shown under the laurel (e.g. +15 / -8), using the ScreenReader glyph OCR.

    Also reads the 3rd/4th-place loss while that page slides away after Leave."""
    digits_frac = _locate_pill_digits_frac(rgb)
    if digits_frac is None:
        roi = _sliding_pill_roi(rgb)
        if roi is None or not roi.size:
            return None
        val = _ocr_pill_digits(roi, reader)
        return None if val is None else -val
    roi = np.ascontiguousarray(_rect(rgb, digits_frac))
    if not roi.size:
        return None
    val = _ocr_pill_digits(roi, reader)
    return None if val is None else _glyph_sign(roi) * val


def _loss_estimates_from_env() -> dict[int, int]:
    """Fallback for a 3rd/4th place loss that was not read. The loss is shown only briefly after
    Leave, before that page slides to the scoreboard (read by ``_sliding_pill_roi``). Estimates per
    place come from MT_TROPHY_LOSS, e.g. "3:-6,4:-13" (default: the values seen 2026-12-09)."""
    raw = os.environ.get("MT_TROPHY_LOSS", "3:-6,4:-13")
    out: dict[int, int] = {}
    for part in raw.split(","):
        if ":" not in part:
            continue
        k, v = part.split(":", 1)
        try:
            out[int(k.strip())] = int(v.strip())
        except ValueError:
            continue
    return out


@dataclass
class TrophyLedger:
    """Running per-session trophy and placement tally.

    Trophy changes are read from the screen (3rd/4th: the page right after Leave); unread
    3rd/4th losses fall back to the MT_TROPHY_LOSS estimates."""

    total_delta: int = 0
    matches: int = 0
    places: dict[int, int] = field(default_factory=dict)
    known_deltas: int = 0
    estimated_deltas: int = 0
    unknown_deltas: int = 0
    loss_estimates: dict[int, int] = field(default_factory=_loss_estimates_from_env)

    def record(self, place: int | None, delta: int | None) -> int | None:
        """Add one match; returns the delta used (read or estimated) or None."""
        self.matches += 1
        if place is not None:
            self.places[place] = self.places.get(place, 0) + 1
        if delta is not None:
            self.total_delta += int(delta)
            self.known_deltas += 1
            return int(delta)
        est = self.loss_estimates.get(place) if place is not None else None
        if est is not None:
            self.total_delta += int(est)
            self.estimated_deltas += 1
            return int(est)
        self.unknown_deltas += 1
        return None

    def summary(self) -> str:
        pl = " ".join(f"{k}:{self.places[k]}" for k in sorted(self.places))
        extra = f", {self.estimated_deltas} estimated" if self.estimated_deltas else ""
        extra += f", {self.unknown_deltas} unknown" if self.unknown_deltas else ""
        return (
            f"Session: {self.matches} matches, trophies {self.total_delta:+d} "
            f"({self.known_deltas} read{extra}), places [{pl}]"
        )
