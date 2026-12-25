"""Fast anchor-based RGB vision reader for Clash Royale: Merge Tactics."""

from __future__ import annotations

import difflib
import gc
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

import cv2
import numpy as np

from contracts import (
    ARENA_MODIFIER_IDS,
    BENCH_SIZE,
    GRID_COLS,
    GRID_ROWS,
    OPPONENT_BAR_SIZE,
    SHOP_SIZE,
    ArenaOrb,
    HexCoord,
    NormRect,
    OpponentSlotReading,
    QuestOption,
    ScreenMode,
    ScreenObservation,
    ShopOffer,
    SlotReading,
)
from mt_data import ITEMS, QUEST_REWARDS, TRAITS, TROOPS, is_board_modifier
from mt_layout import CLIENT_HEIGHT, CLIENT_WIDTH, DEFAULT_LAYOUT, UILayout
from mt_rival_reader import BADGE_H, BADGE_LEFT, BADGE_RIGHT, RivalReader

DEFAULT_BANK_PATH = Path(__file__).resolve().parent / "assets" / "templates" / "bank.npz"
RULER_BANK_PATH = Path(__file__).resolve().parent / "assets" / "templates" / "ruler_portraits.npz"
ITEM_BADGE_PATH = Path(__file__).resolve().parent / "assets" / "templates" / "item_badges.npz"
ITEM_BADGE_MIN_SIM = 0.80
ITEM_BADGE_MARGIN = 0.04


def item_badge_feature(padded_rgb: np.ndarray) -> np.ndarray | None:
    """Feature of a board item badge from the crop rgb[bar_y+4:bar_y+33, bar_x0-7:bar_x0+23].

    The crop is re-centred on the badge's purple field: HP bars start at different x for
    different troops, and an off-centre crop misread every rare item as the Dagger."""
    hsv = cv2.cvtColor(padded_rgb, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, (112, 55, 40), (160, 255, 255))
    if cv2.countNonZero(m) < 25:
        return None
    ys, xs = np.nonzero(m)
    cy, cx = int(round(np.median(ys))), int(round(np.median(xs)))
    y0, x0 = cy - 8, cx - 8
    if y0 < 0 or x0 < 0 or y0 + 16 > padded_rgb.shape[0] or x0 + 16 > padded_rgb.shape[1]:
        return None
    q = padded_rgb[y0 + 2 : y0 + 14, x0 + 2 : x0 + 14]
    x = cv2.resize(q, (12, 12), interpolation=cv2.INTER_AREA).astype(np.float32)
    x -= x.reshape(-1, 3).mean(0)
    qh = cv2.cvtColor(q, cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([qh], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel().astype(np.float32)
    a = x.ravel() / (float(np.linalg.norm(x)) + 1e-6)
    h -= h.mean()
    h /= float(np.linalg.norm(h)) + 1e-6
    return np.concatenate([a, 0.8 * h]) / np.sqrt(1.64)
RULER_MIN_SIM = 0.90


def ruler_portrait_feature(slot_bgr: np.ndarray) -> np.ndarray:
    """Feature of a top-panel ruler portrait: slot crop [4:84, 10:140] of a 152 px slot (BGR)."""
    face = cv2.resize(slot_bgr, (130, 80), interpolation=cv2.INTER_AREA)[0:66, 15:115]
    x = cv2.resize(face, (25, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
    x -= x.mean()
    return (x / (float(np.linalg.norm(x)) + 1e-6)).ravel()



PATCH_FEATURE_DIM = 1280  # 16x16 * (1 gray + 1 sobel + 3 chroma)
GLYPH_WIDTH = 12
GLYPH_HEIGHT = 16
GLYPH_FEATURE_DIM = GLYPH_WIDTH * GLYPH_HEIGHT  # 192
TRAIT_FEATURE_DIM = 5 + GLYPH_FEATURE_DIM  # 197 (circular hue/chroma/aspect + 12x16 colored-mask glyph)
_ORB_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_BANNER_DILATE_KERNEL = np.ones((3, 3), dtype=np.uint8)
_TRAIT_PAIR_TO_TROOP: dict[tuple[str, str], str] = {
    (sp.traits[0], sp.traits[1]) if sp.traits[0] < sp.traits[1] else (sp.traits[1], sp.traits[0]): tid
    for tid, sp in TROOPS.items()
    if len(sp.traits) == 2
}
_EMBLEM_TRAIT_TO_ITEM: dict[str, str] = {
    it.granted_trait: iid
    for iid, it in ITEMS.items()
    if it.kind == "emblem" and it.granted_trait in TRAITS
}


def _rgb_scalar_std(rgb_roi: np.ndarray) -> float:
    """Fast scalar std over all (H*W*3) elements using cv2.meanStdDev."""
    mean, stddev = cv2.meanStdDev(rgb_roi)
    m0, m1, m2 = float(mean[0, 0]), float(mean[1, 0]), float(mean[2, 0])
    s0, s1, s2 = float(stddev[0, 0]), float(stddev[1, 0]), float(stddev[2, 0])
    mu = (m0 + m1 + m2) * (1.0 / 3.0)
    e2 = (s0 * s0 + m0 * m0 + s1 * s1 + m1 * m1 + s2 * s2 + m2 * m2) * (1.0 / 3.0)
    var = e2 - mu * mu
    return math.sqrt(var) if var > 0.0 else 0.0


MAIN_MENU_BATTLE_POINT: tuple[float, float] = (305.0 / 608.0, 855.0 / 1094.0)


def is_main_menu_frame(rgb: np.ndarray) -> bool:
    """Merge Tactics home screen: big yellow "Battle" pill, dark bottom nav and resource bars.

    Calibrated on 13 menu frames (yellow 0.74..0.75) vs 3000 in-match frames (max 0.25).
    """
    if rgb is None or getattr(rgb, "ndim", 0) != 3 or rgb.shape[0] < 100 or rgb.shape[1] < 100:
        return False
    img = rgb
    if img.shape[0] != 1094 or img.shape[1] != 608:
        img = cv2.resize(img, (608, 1094), interpolation=cv2.INTER_AREA)
    pill = cv2.cvtColor(np.ascontiguousarray(img[810:900:2, 225:385:2]), cv2.COLOR_RGB2HSV)
    yel = float(np.mean((pill[:, :, 0] >= 12) & (pill[:, :, 0] <= 32) & (pill[:, :, 1] >= 120) & (pill[:, :, 2] >= 200)))
    if yel < 0.55:
        return False
    nav_dark = float(np.mean(img[1000:1090:3, ::4].max(axis=2) < 120))
    top_dark = float(np.mean(img[8:52:2, 230:420:2].max(axis=2) < 90))
    return nav_dark >= 0.30 and top_dark >= 0.45


@lru_cache(maxsize=32)
def _trait_circle_mask(h: int, w: int) -> np.ndarray:
    yy, xx = np.ogrid[:h, :w]
    cy, cx = (h - 1) * 0.5, (w - 1) * 0.5
    rad = min(h, w) * 0.45
    return ((yy - cy) ** 2 + (xx - cx) ** 2) <= (rad * rad)


@lru_cache(maxsize=64)
def _orb_core_disk_mask(bh: int, w: int) -> np.ndarray:
    yy, xx = np.ogrid[:bh, :w]
    rad = 0.40 * float(min(w, bh))
    return ((yy - (bh - 1) * 0.5) ** 2 + (xx - (w - 1) * 0.5) ** 2) <= rad * rad


def _sobel_3x3_batch(grays: np.ndarray) -> np.ndarray:
    """Compute Sobel gradient magnitude on (N, 16, 16) float32 gray patches with reflect-101 borders."""
    p = np.empty((grays.shape[0], 18, 18), dtype=np.float32)
    p[:, 1:-1, 1:-1] = grays
    p[:, 0, 1:-1] = grays[:, 1, :]
    p[:, -1, 1:-1] = grays[:, -2, :]
    p[:, :, 0] = p[:, :, 2]
    p[:, :, -1] = p[:, :, -3]
    gx = (
        -p[:, :-2, :-2]
        + p[:, :-2, 2:]
        - 2.0 * p[:, 1:-1, :-2]
        + 2.0 * p[:, 1:-1, 2:]
        - p[:, 2:, :-2]
        + p[:, 2:, 2:]
    )
    gy = (
        -p[:, :-2, :-2]
        - 2.0 * p[:, :-2, 1:-1]
        - p[:, :-2, 2:]
        + p[:, 2:, :-2]
        + 2.0 * p[:, 2:, 1:-1]
        + p[:, 2:, 2:]
    )
    return np.sqrt(gx * gx + gy * gy)


@lru_cache(maxsize=1)
def _load_scout_prototypes(path: str):
    with np.load(path, allow_pickle=False) as data:
        x, ids, sessions = data["vectors"], data["ids"], data["sessions"]
    if (x.shape != (len(ids), PATCH_FEATURE_DIM) or ids.shape != sessions.shape
            or ids.ndim != 1 or not np.isfinite(x).all()):
        raise ValueError("Invalid scout prototype bank")
    return x, ids, sessions


def _extract_patch_features_batch(patches: list[np.ndarray]) -> np.ndarray:
    """Vectorized 1280-D feature extraction over a batch of RGB patches."""
    n = len(patches)
    if n == 0:
        return np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
    if n == 1:
        return extract_patch_feature(patches[0])[None, :]

    valid_idx: list[int] = []
    buf = np.empty((n, 16, 16, 3), dtype=np.uint8)
    m = 0
    for idx, patch in enumerate(patches):
        if patch.size > 0:
            valid_idx.append(idx)
            if patch.dtype == np.uint8:
                cv2.resize(patch, (16, 16), dst=buf[m], interpolation=cv2.INTER_AREA)
            else:
                buf[m] = cv2.resize(patch, (16, 16), interpolation=cv2.INTER_AREA)
            m += 1

    if m == 0:
        return np.zeros((n, PATCH_FEATURE_DIM), dtype=np.float32)
    if m == 1:
        out = np.zeros((n, PATCH_FEATURE_DIM), dtype=np.float32)
        out[valid_idx[0]] = extract_patch_feature(patches[valid_idx[0]])
        return out

    arr = buf[:m].astype(np.float32)
    gray = 0.299 * arr[:, :, :, 0] + 0.587 * arr[:, :, :, 1] + 0.114 * arr[:, :, :, 2]
    g_mean = gray.sum(axis=(1, 2), keepdims=True) * (1.0 / 256.0)
    gd = gray - g_mean
    g_std = np.sqrt((gd * gd).sum(axis=(1, 2), keepdims=True) * (1.0 / 256.0)) + 1e-5
    g_z = gd / g_std

    sob = _sobel_3x3_batch(gray)
    s_mean = sob.sum(axis=(1, 2), keepdims=True) * (1.0 / 256.0)
    sd = sob - s_mean
    s_std = np.sqrt((sd * sd).sum(axis=(1, 2), keepdims=True) * (1.0 / 256.0)) + 1e-5
    s_z = sd / s_std

    lum = gray[:, :, :, None] + 8.0
    chr_ = arr / lum - 1.0
    c_mean = chr_.sum(axis=(1, 2), keepdims=True) * (1.0 / 256.0)
    cd = chr_ - c_mean
    c_std = np.sqrt((cd * cd).sum(axis=(1, 2), keepdims=True) * (1.0 / 256.0)) + 1e-5
    c_z = cd / c_std

    vecs = np.empty((m, PATCH_FEATURE_DIM), dtype=np.float32)
    vecs[:, :256] = 0.55 * g_z.reshape(m, 256)
    vecs[:, 256:512] = 0.30 * s_z.reshape(m, 256)
    vecs[:, 512:] = 0.25 * c_z.reshape(m, 768)

    norms = np.sqrt((vecs * vecs).sum(axis=1, keepdims=True))
    inv_norms = np.where(norms > 1e-8, 1.0 / np.maximum(norms, 1e-8), 0.0)
    vecs *= inv_norms
    if m == n:
        return vecs
    out = np.zeros((n, PATCH_FEATURE_DIM), dtype=np.float32)
    for src_i, dst_i in enumerate(valid_idx):
        out[dst_i] = vecs[src_i]
    return out


def _bank_sims(feats: np.ndarray, bank_vecs: np.ndarray) -> np.ndarray:
    """Cosine sims (n_feats, n_bank). ``bank @ feats.T`` is ~15x faster than ``feats @ bank.T``
    for the few-query / large-bank shape used per frame, and chunking below M=960 avoids
    OpenBLAS's M>=1024 multithread spin-wait cliff on Windows."""
    n_q = feats.shape[0]
    n_b = bank_vecs.shape[0]
    if n_q == 0 or n_b == 0:
        return np.zeros((n_q, n_b), dtype=np.float32)
    f_T = feats.T
    if n_b <= 960:
        return np.ascontiguousarray((bank_vecs @ f_T).T)
    out = np.empty((n_q, n_b), dtype=np.float32)
    for s0 in range(0, n_b, 896):
        s1 = min(n_b, s0 + 896)
        out[:, s0:s1] = (bank_vecs[s0:s1] @ f_T).T
    return out


def extract_patch_feature(rgb_patch: np.ndarray) -> np.ndarray:
    """Extract a 1280-D illumination-invariant unit vector from an RGB patch."""
    if rgb_patch.size == 0:
        return np.zeros(PATCH_FEATURE_DIM, dtype=np.float32)

    p = cv2.resize(rgb_patch, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
    gray = 0.299 * p[:, :, 0] + 0.587 * p[:, :, 1] + 0.114 * p[:, :, 2]
    g_mean = float(gray.sum()) * (1.0 / 256.0)
    gd = gray - g_mean
    g_flat = gd.ravel()
    g_std = math.sqrt(float(np.dot(g_flat, g_flat)) * (1.0 / 256.0)) + 1e-5
    g_z = gd * (1.0 / g_std)

    gp = np.empty((18, 18), dtype=np.float32)
    gp[1:-1, 1:-1] = gray
    gp[0, 1:-1] = gray[1, :]
    gp[-1, 1:-1] = gray[-2, :]
    gp[:, 0] = gp[:, 2]
    gp[:, -1] = gp[:, -3]
    gx = -gp[:-2, :-2] + gp[:-2, 2:] - 2.0 * gp[1:-1, :-2] + 2.0 * gp[1:-1, 2:] - gp[2:, :-2] + gp[2:, 2:]
    gy = -gp[:-2, :-2] - 2.0 * gp[:-2, 1:-1] - gp[:-2, 2:] + gp[2:, :-2] + 2.0 * gp[2:, 1:-1] + gp[2:, 2:]
    sob = np.sqrt(gx * gx + gy * gy)
    s_mean = float(sob.sum()) * (1.0 / 256.0)
    sd = sob - s_mean
    s_flat = sd.ravel()
    s_std = math.sqrt(float(np.dot(s_flat, s_flat)) * (1.0 / 256.0)) + 1e-5
    s_z = sd * (1.0 / s_std)

    lum = gray[:, :, None] + 8.0
    chr_ = p / lum - 1.0
    c_mean = chr_.sum(axis=(0, 1), keepdims=True) * (1.0 / 256.0)
    cd = chr_ - c_mean
    c_std = np.sqrt((cd * cd).sum(axis=(0, 1), keepdims=True) * (1.0 / 256.0)) + 1e-5
    c_z = cd / c_std

    vec = np.empty(PATCH_FEATURE_DIM, dtype=np.float32)
    vec[:256] = 0.55 * g_z.ravel()
    vec[256:512] = 0.30 * s_z.ravel()
    vec[512:] = 0.25 * c_z.ravel()
    norm = math.sqrt(float(np.dot(vec, vec)))
    if norm > 1e-8:
        vec *= 1.0 / norm
    return vec


def extract_glyph_feature(binary_mask: np.ndarray) -> np.ndarray:
    """Extract a 192-D Z-normalized unit vector from a segmented binary glyph mask."""
    if binary_mask.size == 0:
        return np.zeros(GLYPH_FEATURE_DIM, dtype=np.float32)
    resized = cv2.resize(
        binary_mask.astype(np.float32),
        (GLYPH_WIDTH, GLYPH_HEIGHT),
        interpolation=cv2.INTER_AREA,
    )
    vec = resized.ravel()
    vec = vec - float(vec.mean())
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec.astype(np.float32)


def extract_trait_feature(rgb_patch: np.ndarray, *, hsv_patch: np.ndarray | None = None) -> np.ndarray:
    """Extract a 197-D background-invariant unit vector for a circular trait symbol."""
    if rgb_patch.size == 0 or rgb_patch.shape[0] < 6 or rgb_patch.shape[1] < 6:
        return np.zeros(TRAIT_FEATURE_DIM, dtype=np.float32)
    h, w = rgb_patch.shape[:2]
    in_circ = _trait_circle_mask(h, w)
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb_patch), cv2.COLOR_RGB2HSV) if hsv_patch is None else hsv_patch
    mask = in_circ & (hsv[:, :, 1] >= 75) & (hsv[:, :, 2] >= 85)
    ys, xs = np.nonzero(mask)
    if ys.size < 6:
        return np.zeros(TRAIT_FEATURE_DIM, dtype=np.float32)

    sub_m = mask[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1].astype(np.float32)
    gvec = extract_glyph_feature(sub_m)
    ang = hsv[:, :, 0][mask].astype(np.float32) * (2.0 * np.pi / 180.0)
    c_cos = float(np.cos(ang).mean())
    c_sin = float(np.sin(ang).mean())
    s_m = float(hsv[:, :, 1][mask].mean()) / 255.0
    v_m = float(hsv[:, :, 2][mask].mean()) / 255.0
    h_box = float(ys.max() - ys.min() + 1)
    w_box = float(xs.max() - xs.min() + 1)
    ar = (w_box - h_box) / (w_box + h_box)
    cvec = np.array([c_cos, c_sin, 0.5 * s_m, 0.5 * v_m, 0.6 * ar], dtype=np.float32)
    cvec /= float(np.linalg.norm(cvec)) + 1e-6
    full = np.concatenate([0.65 * cvec, 0.76 * gvec]).astype(np.float32)
    norm = float(np.linalg.norm(full))
    if norm > 1e-8:
        full /= norm
    return full


def _extract_glyph_features_batch(masks: list[np.ndarray]) -> np.ndarray:
    """Vectorized 192-D Z-normalized glyph feature extraction across a batch of masks."""
    n = len(masks)
    if n == 0:
        return np.zeros((0, GLYPH_FEATURE_DIM), dtype=np.float32)
    if n == 1:
        m = masks[0]
        if m.size == 0:
            return np.zeros((1, GLYPH_FEATURE_DIM), dtype=np.float32)
        m_f = m if m.dtype == np.float32 else m.astype(np.float32)
        r = cv2.resize(m_f, (GLYPH_WIDTH, GLYPH_HEIGHT), interpolation=cv2.INTER_AREA).ravel()
        r -= float(r.sum()) * (1.0 / GLYPH_FEATURE_DIM)
        norm = math.sqrt(float(np.dot(r, r)))
        if norm > 1e-8:
            r *= 1.0 / norm
        else:
            r.fill(0.0)
        return r.reshape(1, GLYPH_FEATURE_DIM)

    buf = np.empty((n, GLYPH_HEIGHT, GLYPH_WIDTH), dtype=np.float32)
    for i, m in enumerate(masks):
        if m.size == 0:
            buf[i].fill(0.0)
        else:
            m_f = m if m.dtype == np.float32 else m.astype(np.float32)
            cv2.resize(m_f, (GLYPH_WIDTH, GLYPH_HEIGHT), dst=buf[i], interpolation=cv2.INTER_AREA)
    arr = buf.reshape(n, GLYPH_FEATURE_DIM)
    arr -= arr.sum(axis=1, keepdims=True) * (1.0 / GLYPH_FEATURE_DIM)
    norms = np.sqrt((arr * arr).sum(axis=1, keepdims=True))
    inv_norms = np.where(norms > 1e-8, 1.0 / np.maximum(norms, 1e-8), 0.0)
    arr *= inv_norms
    return arr


def _segment_glyph_boxes(
    rgb_roi: np.ndarray,
    *,
    v_thresh: int = 205,
    s_max: int = 75,
    local_contrast: bool = False,
    min_h: int = 8,
    min_area: int = 12,
    hsv_roi: np.ndarray | None = None,
    precomputed_lc_mask: np.ndarray | None = None,
) -> list[tuple[int, int, int, int, np.ndarray]]:
    """Segment crisp white/translucent HUD glyphs in reading order (x0, y0, x1, y1, mask)."""
    if rgb_roi.size == 0:
        return []
    hsv = cv2.cvtColor(rgb_roi, cv2.COLOR_RGB2HSV) if hsv_roi is None else hsv_roi
    if not local_contrast:
        mask_u8 = cv2.inRange(hsv, (0, 0, v_thresh), (180, s_max, 255))
    else:
        if precomputed_lc_mask is None:
            gray = (
                0.299 * rgb_roi[:, :, 0].astype(np.float32)
                + 0.587 * rgb_roi[:, :, 1].astype(np.float32)
                + 0.114 * rgb_roi[:, :, 2].astype(np.float32)
            )
            bg = cv2.GaussianBlur(gray, (17, 17), 0)
            precomputed_lc_mask = (gray - bg) > 12.0
        mask_u8 = (precomputed_lc_mask & (hsv[:, :, 2] >= v_thresh) & (hsv[:, :, 1] <= s_max)).astype(np.uint8)

    if cv2.countNonZero(mask_u8) < min_area:
        return []
    n_comp, _, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8, ltype=cv2.CV_16U)
    boxes: list[tuple[int, int, int, int, np.ndarray]] = []
    for idx in range(1, n_comp):
        x, y, w, h, area = stats[idx]
        if h >= min_h and w >= 2 and area >= min_area:
            x0, y0, x1, y1 = int(x), int(y), int(x + w), int(y + h)
            boxes.append((x0, y0, x1, y1, mask_u8[y0:y1, x0:x1]))
    if len(boxes) > 1:
        boxes.sort(key=lambda b: b[0])
    return boxes


def _segment_quest_title_boxes(rgb_roi: np.ndarray) -> list[tuple[int, int, int, int, np.ndarray]]:
    """Segment tier-colored quest title glyphs using Value-channel local luminance contrast."""
    if rgb_roi.size == 0:
        return []
    v = rgb_roi.max(axis=2).astype(np.float32)
    bg = cv2.blur(v, (15, 15))
    mask_u8 = (((v - bg) > 22.0) & (v > 185.0)).astype(np.uint8)
    if cv2.countNonZero(mask_u8) < 10:
        return []
    n_comp, _, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8, ltype=cv2.CV_16U)
    boxes: list[tuple[int, int, int, int, np.ndarray]] = []
    for idx in range(1, n_comp):
        x, y, w, h, area = stats[idx]
        if h >= 8 and w >= 2 and area >= 10 and y >= 2 and not (x <= 1 and w <= 6):
            x0, y0, x1, y1 = int(x), int(y), int(x + w), int(y + h)
            sub = (mask_u8[y0:y1, x0:x1] > 0).astype(np.float32)
            boxes.append((x0, y0, x1, y1, sub))
    boxes.sort(key=lambda b: b[0])
    return boxes


def _build_synthetic_quest_font_bank() -> tuple[list[str], np.ndarray]:
    """Build lightweight OpenCV fallback glyph vectors for unseen A-Z, a-z, 0-9 quest letters."""
    chars: list[str] = []
    masks: list[np.ndarray] = []
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    font_specs = (
        (cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2),
        (cv2.FONT_HERSHEY_DUPLEX, 0.8, 2),
        (cv2.FONT_HERSHEY_TRIPLEX, 0.8, 2),
        (cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1),
        (cv2.FONT_HERSHEY_DUPLEX, 0.48, 1),
    )
    for ch in alphabet:
        for font, scale, thick in font_specs:
            canvas = np.zeros((40, 40), dtype=np.uint8)
            cv2.putText(canvas, ch, (6, 30), font, scale, 255, thick, cv2.LINE_AA)
            ys, xs = np.nonzero(canvas > 110)
            if ys.size > 0:
                sub = (canvas[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1] > 110).astype(
                    np.float32
                )
                chars.append(ch)
                masks.append(sub)
    return chars, _extract_glyph_features_batch(masks)


_SYNTHETIC_QUEST_CHARS, _SYNTHETIC_QUEST_VECS = _build_synthetic_quest_font_bank()


def _normalize_alnum(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def _build_canonical_quest_aliases() -> tuple[tuple[str, str], ...]:
    aliases: dict[str, str] = {
        "steadyincome": "steady_income",
        "extraelixir": "extra_elixir",
        "randomrecruit": "random_recruit",
        "hiddenrecruit": "hidden_recruit",
        "newrecruit": "random_recruit",
        "goblin": "stab_goblin",
        "alliedadvance": "team_size",
        "teamsize": "team_size",
        "teamsize1": "team_size",
        "mergeelixir": "merge_elixir",
        "mergemore": "merge_more",
        "traitdummy": "trait_dummy",
        "legendarylance": "legendary_lance",
        # In-game names of trait emblems (several are instruments, not "X Emblem").
        "clanhorn": "clan_emblem",
        "nobletrumpet": "noble_emblem",
        "undeaddrum": "undead_emblem",
        "forestflute": "forest_emblem",
        "goblinlute": "goblin_emblem",
        "duchessdagger": "dagger",
    }
    for item_id, spec in ITEMS.items():
        if item_id != "unknown_item":
            aliases[_normalize_alnum(spec.name)] = item_id
            aliases[_normalize_alnum(item_id)] = item_id
    for troop_id, spec in TROOPS.items():
        aliases[_normalize_alnum(spec.name)] = troop_id
        aliases[_normalize_alnum(troop_id)] = troop_id
    return tuple(sorted(aliases.items(), key=lambda kv: len(kv[0]), reverse=True))


_CANONICAL_QUEST_ALIASES: tuple[tuple[str, str], ...] = _build_canonical_quest_aliases()

_EMBLEM_TRAITS: tuple[str, ...] = tuple(
    sorted({str(spec.granted_trait) for spec in ITEMS.values() if spec.kind == "emblem" and spec.granted_trait}, key=len, reverse=True)
)

@lru_cache(maxsize=512)
def _fuzzy_match_quest_title(raw_text: str) -> tuple[str | None, float]:
    """Fuzzy-match an OCR quest title string against canonical Season 12 quest/troop/item IDs."""
    norm = _normalize_alnum(raw_text)
    if len(norm) < 3:
        return None, 0.0

    best_id: str | None = None
    best_score = 0.0
    for alias, qid in _CANONICAL_QUEST_ALIASES:
        if norm == alias:
            return qid, 1.0
        # Penalize severe length mismatch while rewarding high character sequence alignment
        len_ratio = min(len(norm), len(alias)) / float(max(len(norm), len(alias)))
        if len_ratio < 0.45:
            continue
        seq = difflib.SequenceMatcher(None, norm, alias).ratio()
        score = 0.85 * seq + 0.15 * len_ratio
        if score > best_score:
            best_score = score
            best_id = qid
    return best_id, best_score


def _group_bank(ids: list[str], vecs: np.ndarray) -> tuple[list[str], np.ndarray, list[str], np.ndarray]:
    """Sort a template bank by ID and return (sorted_ids, sorted_vecs, unique_ids, group_starts)."""
    if not ids or vecs.shape[0] == 0:
        return ids, vecs, [], np.zeros(0, dtype=np.intp)
    order = sorted(range(len(ids)), key=ids.__getitem__)
    s_ids = [ids[i] for i in order]
    s_vecs = np.ascontiguousarray(vecs[order])
    unique_ids: list[str] = []
    starts: list[int] = []
    prev: str | None = None
    for i, label in enumerate(s_ids):
        if label != prev:
            unique_ids.append(label)
            starts.append(i)
            prev = label
    return s_ids, s_vecs, unique_ids, np.array(starts, dtype=np.intp)


def _best_per_id_grouped(
    sims: np.ndarray,
    unique_ids: list[str],
    starts: np.ndarray,
    threshold: float,
    margin_threshold: float = 0.08,
    fallback_id: str = "unknown",
) -> tuple[str, float]:
    """Return (best_id, confidence) via vectorized np.maximum.reduceat over a pre-grouped bank."""
    n_ids = len(unique_ids)
    if sims.size == 0 or n_ids == 0:
        return fallback_id, 0.0
    max_per_id = np.maximum.reduceat(sims, starts)
    if n_ids == 1:
        top_score = float(max_per_id[0])
        conf = 0.0 if top_score < 0.0 else (1.0 if top_score > 1.0 else top_score)
        return (unique_ids[0], conf) if top_score >= threshold else (fallback_id, conf)
    top_idx = int(np.argmax(max_per_id))
    top_score = float(max_per_id[top_idx])
    conf = 0.0 if top_score < 0.0 else (1.0 if top_score > 1.0 else top_score)
    if top_score < threshold:
        return fallback_id, conf
    if top_score < 0.85:
        if top_idx == 0:
            second_score = float(max_per_id[1:].max())
        elif top_idx == n_ids - 1:
            second_score = float(max_per_id[:-1].max())
        else:
            second_score = max(float(max_per_id[:top_idx].max()), float(max_per_id[top_idx + 1 :].max()))
        if (top_score - second_score) < margin_threshold:
            return fallback_id, conf
    return unique_ids[top_idx], conf


def _occlusion_veto(troop_conf: float, occ_sims: np.ndarray, margin_threshold: float = 0.05) -> bool:
    """True when a sprite matches the negative occlusion exemplars at least as well as its troop.

    Same decision as adding the occlusion set to the grouped bank as one more id: the troop
    survives only if it beats the occlusion score by the usual margin (below the 0.85 clear-win
    level).  Without it, a unit covered by a merge flash reads as whichever troop template
    happens to look most like a flash (historically Spear Goblin)."""
    if occ_sims.size == 0:
        return False
    occ = float(occ_sims.max())
    return occ >= troop_conf or (troop_conf < 0.85 and troop_conf - occ < margin_threshold)


def _best_per_id(
    sims: np.ndarray,
    ids: list[str],
    threshold: float,
    margin_threshold: float = 0.08,
    fallback_id: str = "unknown",
) -> tuple[str, float]:
    """Return (best_id, confidence) using max-per-ID aggregation and margin fallback."""
    if sims.size == 0 or not ids:
        return fallback_id, 0.0

    best_by_id: dict[str, float] = {}
    for label, score in zip(ids, sims.tolist()):
        prev = best_by_id.get(label)
        if prev is None or score > prev:
            best_by_id[label] = score

    n_ids = len(best_by_id)
    top_id = fallback_id
    top_score = -1e9
    second_score = -1e9
    for label, score in best_by_id.items():
        if score > top_score:
            second_score = top_score
            top_score = score
            top_id = label
        elif score > second_score:
            second_score = score

    conf = 0.0 if top_score < 0.0 else (1.0 if top_score > 1.0 else top_score)
    if top_score < threshold:
        return fallback_id, conf
    if n_ids > 1 and top_score < 0.85 and (top_score - second_score) < margin_threshold:
        return fallback_id, conf
    return top_id, conf


def _classify_stars(sr_hsv: np.ndarray) -> int:
    """Classify 1..4 stars from the star badge region immediately left of an HP bar."""
    if sr_hsv.size == 0:
        return 1
    h, w = sr_hsv.shape[:2]
    rw = min(w, 12)
    bronze_m = cv2.inRange(sr_hsv, (0, 115, 125), (15, 255, 255)) | cv2.inRange(
        sr_hsv, (168, 115, 125), (180, 255, 255)
    )
    bronze = cv2.countNonZero(bronze_m)
    right_bronze = cv2.countNonZero(bronze_m[:, w - rw :]) if rw > 0 else 0

    gold_m = cv2.inRange(sr_hsv, (17, 115, 170), (33, 255, 255))
    gold = cv2.countNonZero(gold_m)
    yellow_glow = False
    if gold >= 28:
        right_gold = cv2.countNonZero(gold_m[:, w - rw :]) if rw > 0 else gold
        edge_gold = (
            cv2.countNonZero(gold_m[0, :]) + cv2.countNonZero(gold_m[-2:, :])
            if h >= 13
            else 0
        )
        g_rows = np.flatnonzero(gold_m.any(axis=1))
        gy_span = int(g_rows[-1] - g_rows[0] + 1) if g_rows.size > 0 else 0
        if h >= 13 and (edge_gold >= max(10, int(0.22 * gold)) or gy_span >= 12):
            # Tall diffuse yellow hex-selection aura / border spanning full vertical window
            gold = 0
            yellow_glow = True
        elif right_bronze >= 12 or right_gold < 10:
            # Disconnected far-left neighbor / hex border while bronze 1* sits next to bar_x0
            gold = 0

    # A purple trait animation from the board can spill over the top of a
    # bench badge. The bronze star right against the HP bar remains visible.
    purple_mask = cv2.inRange(sr_hsv, (125, 100, 140), (165, 255, 255))
    purple = cv2.countNonZero(purple_mask)
    if (right_bronze >= 12 and purple >= 32 and cv2.countNonZero(purple_mask[0]) >= 4
            and cv2.countNonZero(purple_mask[:, w - rw:]) < purple * 0.4):
        return 1
    if gold >= 28:
        return 4 if (purple >= 32 and purple >= gold) else 3
    if purple >= 32:
        return 4

    # Real 4* iridescent diamond badge (★★★★): 15..18px wide pastel champagne + rose-magenta prismatic strip
    if w >= 14 and h >= 8 and bronze < 12:
        core_4 = sr_hsv[1 : max(2, h - 2), max(0, w - 21) :]
        champagne_m = cv2.inRange(core_4, (4, 16, 115), (37, 98, 255))
        rose_m = cv2.inRange(core_4, (148, 18, 90), (180, 98, 255)) | cv2.inRange(
            core_4, (0, 18, 115), (3, 98, 255)
        )
        champagne = cv2.countNonZero(champagne_m)
        rose = cv2.countNonZero(rose_m)
        if champagne >= 14 and rose >= 2 and (champagne + rose) >= 24:
            irid_m = champagne_m | rose_m
            irid_cols = np.flatnonzero(irid_m.any(axis=0))
            irid_rows = np.flatnonzero(irid_m.any(axis=1))
            if (
                irid_cols.size >= 11
                and int(irid_cols[-1] - irid_cols[0] + 1) >= 12
                and irid_rows.size > 0
                and int(irid_rows[-1] - irid_rows[0] + 1) <= 10
            ):
                return 4

    if not yellow_glow and bronze >= 12:
        return 1

    silver = cv2.countNonZero(cv2.inRange(sr_hsv, (0, 0, 170), (180, 62, 255)))
    if yellow_glow and silver < 28 and h >= 6 and w >= 12:
        silver_warm = cv2.countNonZero(
            cv2.inRange(sr_hsv[2 : h - 2, max(0, w - 16) :], (0, 0, 160), (180, 78, 255))
        )
        if silver_warm >= 22 and right_bronze < 10:
            return 2
    if silver >= 30 and bronze < 12:
        return 2
    if bronze >= 12:
        return 1
    if silver >= 28:
        return 2
    if w >= 12 and h >= 8 and bronze < 6 and right_bronze < 4:
        core_2 = sr_hsv[1 : max(2, h - 1), max(0, w - 17) :]
        cool_silv_m = cv2.inRange(core_2, (65, 0, 148), (118, 75, 255)) | cv2.inRange(
            core_2, (0, 0, 165), (180, 45, 255)
        )
        if cv2.countNonZero(cool_silv_m) >= 22:
            cs_cols = np.flatnonzero(cool_silv_m.any(axis=0))
            cs_rows = np.flatnonzero(cool_silv_m.any(axis=1))
            if (
                cs_cols.size >= 9
                and int(cs_cols[-1] - cs_cols[0] + 1) >= 10
                and cs_rows.size > 0
                and int(cs_rows[-1] - cs_rows[0] + 1) <= 9
            ):
                return 2
    return 1


def _scout_bar_offset(core: np.ndarray, height: int) -> int | None:
    """Anchor a badge to the horizontal bar even when red artwork touches it."""
    if height <= 26 and core.size < 52:
        return 0
    # A sprite can extend almost a full hex above the bar. Scattered
    # fragments in a tall component are insufficient evidence of a unit.
    edges = np.flatnonzero(np.diff(np.r_[False, core, False]))
    runs = edges[1::2] - edges[::2]
    if runs.size and runs.max() >= 30:
        return int(edges[2 * runs.argmax()])
    return None if height > 26 else 0


def _scout_strips(hsv: np.ndarray) -> list[tuple[int, int]]:
    """Left upper corners of the red health strips, found by their pure colour.

    The wide red mask also takes star badges, skin and towers, so a bar that touches one of them is no longer
    shaped like a bar and its unit was lost. The strip itself is a much purer red."""
    mask = cv2.inRange(hsv, (0, 185, 125), (6, 255, 255)) | cv2.inRange(hsv, (175, 185, 125), (180, 255, 255))
    stats = cv2.connectedComponentsWithStats(mask, connectivity=4)[2]
    return [(int(x), int(y)) for x, y, w, h, _ in stats[1:] if 30 <= w <= 38 and 3 <= h <= 9]


_TILE_Y, _TILE_X = np.mgrid[-26:27, -31:32]
_TILE_EDGE = np.abs(_TILE_Y) + np.abs(_TILE_X) * 0.5
_TILE_RIM = (np.abs(_TILE_X) <= 30) & (_TILE_EDGE <= 30) & ~((np.abs(_TILE_X) <= 20) & (_TILE_EDGE <= 20))
_TILE_GLOW = ((54, 60, 185), (76, 165, 255))


def _glowing_tile(rgb: np.ndarray, centers: Mapping[HexCoord, tuple[int, int]]) -> HexCoord | None:
    """The hex with a pale green glowing rim, also when a unit stands on it.

    The cursed_tile arena marks one such hex on each side and moves it every round."""
    glow = {}
    for coord, (x, y) in centers.items():
        patch = rgb[max(0, y - 26) : y + 27, max(0, x - 31) : x + 32]
        if patch.shape[:2] == _TILE_RIM.shape:
            glow[coord] = float((cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV), *_TILE_GLOW)[_TILE_RIM] > 0).mean())
    ranked = sorted(glow, key=glow.__getitem__, reverse=True)
    if len(ranked) < 2 or glow[ranked[0]] < max(0.10, 2.0 * glow[ranked[1]]):
        return None
    return ranked[0]


# Parts of an inventory item's description card without text: both sides and the bottom. Its height follows the text.
_ITEM_CARD = ((165, 862, 378, 872), (373, 760, 381, 860), (150, 760, 158, 860))


def _item_card_open(rgb: np.ndarray) -> bool:
    """The description card of the inventory item covers the bench and half of our board.

    A press near the icon opens it. Drags do nothing until a tap elsewhere closes it."""
    for x0, y0, x1, y1 in _ITEM_CARD:
        hsv = cv2.cvtColor(np.ascontiguousarray(rgb[y0:y1, x0:x1]), cv2.COLOR_RGB2HSV)
        if cv2.countNonZero(cv2.inRange(hsv, (108, 10, 62), (152, 100, 118))) < 0.75 * (y1 - y0) * (x1 - x0):
            return False
    return True


def _classify_scout_stars(rgb: np.ndarray, hsv: np.ndarray) -> int:
    """Disambiguate the rightmost star on a scouted red HP bar at client scale."""
    fallback = _classify_stars(hsv)
    if fallback == 3 or rgb.shape != (15, 24, 3):
        return fallback

    # A neighbouring red level label can fill the left half of this crop.
    # On the top row the pink wall also resembles an iridescent badge.
    # Require local contrast and sample the bright centre next to the bar.
    center = cv2.cvtColor(rgb[2:13, 12:23], cv2.COLOR_RGB2GRAY)
    if cv2.meanStdDev(center)[1][0, 0] < 20 or np.count_nonzero(center > 110) < 16:
        return fallback
    core = rgb[4:10, 14:23]
    bright = core.max(axis=2) > 125
    foreground = bright & (core.min(axis=2) > 55)
    if np.count_nonzero(foreground) < 10:
        foreground = bright
    count = np.count_nonzero(foreground)
    if count < 6:
        return fallback
    r, g, b = core[foreground].astype(np.int16).T
    rb, gb, rg = np.median((r - b, g - b, r - g), axis=1)
    # A bronze star can merge with the red bar, leaving only its edge.
    if 12 <= rb < 65 and rg >= 11 and gb < 20:  # Muted bronze
        return 1
    if count < 10:
        return fallback
    right = hsv[:, 12:]
    pale = cv2.countNonZero(cv2.inRange(right, (0, 0, 165), (180, 78, 255)))
    if rb <= 0 and rg <= -8 and pale >= 18:  # Cool silver
        return 2
    if rb >= 75 and gb >= 55 and rg > 0:
        # A horizontal gold badge can overlap a neighbour's level label.
        # Ignore tall gold effects and small fragments of the arena.
        gold = cv2.inRange(hsv[:, 3:], (16, 90, 165), (34, 255, 255))
        if np.count_nonzero(gold.any(axis=0)) >= 15 and np.count_nonzero(gold.any(axis=1)) <= 10:
            return 3
    bronze = cv2.countNonZero(
        cv2.inRange(right, (0, 115, 125), (15, 255, 255))
        | cv2.inRange(right, (168, 115, 125), (180, 255, 255))
    )
    if fallback == 4 and rb >= 65 and rg >= 40 and bronze >= 20:
        return 1
    # Require a wide, pale band before upgrading a reading to four stars.
    if (20 <= rb <= 50 and 16 <= gb <= 42 and -2 <= rg <= 12
            and pale >= 40 and bronze <= 5):
        band = rgb[2:13, 3:].max(axis=2) > 145
        if np.count_nonzero(band.sum(axis=0) >= 3) >= 16:
            return 4
    return fallback


def _detect_board_item(rgb: np.ndarray, bar_x0: int, bar_y: int) -> bool:
    """Detect the framed item badge directly below the left end of a board unit's HP bar."""
    y0 = max(0, bar_y + 9)
    y1 = min(rgb.shape[0], bar_y + 28)
    x0 = max(0, bar_x0 - 2)
    x1 = min(rgb.shape[1], bar_x0 + 18)
    if y1 - y0 < 12 or x1 - x0 < 12:
        return False

    patch = rgb[y0:y1, x0:x1]
    # Purple-on-purple badges (Duchess' Dagger) measure std 42-50 on live frames; the old 55
    # gate hid every equipped dagger, so the tracker forgot carriers and never re-equipped.
    # Edges plus the framed purple/dark colour separate badges from sprites (recordings).
    if _rgb_scalar_std(patch) < 35.0:
        return False

    gray = (
        77 * patch[:, :, 0].astype(np.int16)
        + 150 * patch[:, :, 1].astype(np.int16)
        + 29 * patch[:, :, 2].astype(np.int16)
    ) >> 8
    gx = np.abs(gray[:-1, 1:] - gray[:-1, :-1])
    gy = np.abs(gray[1:, :-1] - gray[:-1, :-1])
    if float(np.count_nonzero((gx + gy) >= 40)) / float(gx.size) < 0.40:
        return False

    patch_hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    npx = patch_hsv.shape[0] * patch_hsv.shape[1]
    purple_bg = float(cv2.countNonZero(cv2.inRange(patch_hsv, (112, 55, 0), (158, 255, 180)))) / float(npx)
    dark_border = float(cv2.countNonZero(cv2.inRange(patch_hsv, (0, 0, 0), (180, 255, 75)))) / float(npx)
    # Badges: purple >= 0.16 (Lance-style icons 0.16-0.18); non-badge sprites with dense
    # edges stay <= 0.06 purple and <= 0.08 dark.
    return bool(purple_bg >= 0.12 or dark_border >= 0.13)


NAMEPLATE_W, NAMEPLATE_H = 64, 8
NAMEPLATE_MATCH = 0.85


def nameplate_signature(top_bar_hsv: np.ndarray, x0: int, slot_w: int) -> str | None:
    """Coarse picture of a player's nameplate text (brightness, 4-bit cells, hex).

    Same player across rounds scores >= 0.96 with ``nameplate_similarity``, different players <= 0.75."""
    h, w = top_bar_hsv.shape[:2]
    if h < 114 or slot_w < 40:
        return None
    crop = top_bar_hsv[98:114, x0 + 8 : min(w, x0 + slot_w - 8), 2]
    if crop.size == 0:
        return None
    small = cv2.resize(crop, (NAMEPLATE_W, NAMEPLATE_H), interpolation=cv2.INTER_AREA).astype(np.float32)
    small = np.clip((small - 110.0) / 80.0, 0.0, 1.0)
    q = np.clip(np.rint(small * 15.0), 0, 15).astype(np.uint8).ravel()
    if int(q.max()) < 6:
        return None  # no text (splash, empty slot)
    return ((q[0::2] << 4) | q[1::2]).tobytes().hex()  # one hex digit per cell, in order


def _nameplate_cells(sig: str) -> np.ndarray:
    b = np.frombuffer(bytes.fromhex(sig), dtype=np.uint8)
    return np.stack([b >> 4, b & 15], axis=1).ravel().astype(np.float32).reshape(NAMEPLATE_H, NAMEPLATE_W)


def nameplate_similarity(a: str | None, b: str | None) -> float:
    """Normalised correlation of two nameplate signatures, best over a +-2 cell shift."""
    if not a or not b or len(a) != len(b) or len(a) != NAMEPLATE_W * NAMEPLATE_H:
        return 0.0
    try:
        x, y = _nameplate_cells(a), _nameplate_cells(b)
    except ValueError:
        return 0.0
    xc = x - x.mean()
    best = 0.0
    for dx in (-2, -1, 0, 1, 2):
        yy = np.roll(y, dx, axis=1)
        yc = yy - yy.mean()
        den = float(np.sqrt((xc * xc).sum() * (yc * yc).sum()))
        if den > 1e-6:
            best = max(best, float((xc * yc).sum()) / den)
    return best


def match_nameplate(target: str | None, candidates: dict, *, threshold: float = NAMEPLATE_MATCH,
                    margin: float = 0.08):
    """Key of the candidate whose ``name`` matches ``target`` (unique, above threshold), else None."""
    if not target:
        return None
    scored = sorted(
        ((nameplate_similarity(target, (v or {}).get("name")), k) for k, v in candidates.items()),
        reverse=True,
    )
    if not scored or scored[0][0] < threshold:
        return None
    if len(scored) > 1 and scored[1][0] > scored[0][0] - margin:
        return None
    return scored[0][1]


# Small white arena-level glyphs at the right edge of a full 44px HP bar.
# Fixed font masks, independent of the star pips on the opposite end.
# Two subpixel alignments of the tiny white numerals. Each row is a 9x6
# digit pair at 608px width, in 4-bit grayscale, without background pixels.
_LEVEL_GLYPHS = (
    ("142036740 486565584 276650196 176640186 266651285 166367761",
     "043016740 275466564 056674055 067674046 066565265 055237761"),
    ("036435100 047445100 037445200 038435100 037435100 014212000",
     "032023000 077278200 077168200 077168200 067158200 067047100"),
    ("022047630 064175872 065051572 055035740 045077400 046487410",
     "042027740 276455563 065005971 076357300 177676100 066566641",
     "046116662 069335376 049202364 039205640 039459600 027467641"),
    ("044068860 187384694 056013682 057004880 046051373 046077771",
     "023026761 057366576 047112476 036002683 036101375 047355576"),
    ("045003550 066006782 056237482 047577493 048678796 036413575",),
    ("036134562 078367641 058368520 048235783 038232375 037136673",
     "034167430 035267420 025156784 036110276 037476464 002035540"),
    ("057217662 069467363 049576462 029577685 029446375 016104651",
     "033058871 045484142 035589871 035696584 046475375 014037651"),
)
_LEVEL_MASKS = tuple(tuple(np.pad(np.array([list(r) for r in glyph.split()], np.float32),1)
                           for glyph in variants) for variants in _LEVEL_GLYPHS)


def _read_card_level(rgb, x, y):
    """Read 10..16 only. Reject clipped, occluded or ambiguous labels."""
    if x < 0 or y < 5:
        return None
    box = rgb[y-5:y+15, x+29:x+49]
    if box.shape[:2] != (20, 20):
        return None
    # Consecutive frames and idle animations frequently have identical number pixels.
    return _decode_level(box.tobytes())


@lru_cache(maxsize=1536)
def _decode_level(pixels):
    rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(20, 20, 3)
    ink = np.minimum(np.minimum(rgb[:, :, 0], rgb[:, :, 1]), rgb[:, :, 2])
    if np.count_nonzero(ink >= 170) < 8:
        return None
    ink = np.maximum(ink.astype(np.float32) - 100, 0)
    scores = [max(float(cv2.matchTemplate(ink, mask, cv2.TM_CCOEFF_NORMED).max()) for mask in variants)
              for variants in _LEVEL_MASKS]
    top, runner = sorted(range(7), key=scores.__getitem__, reverse=True)[:2]
    if scores[top] < .84 or scores[top] - scores[runner] < .034:
        return None
    return 10 + top


def _resolve_single_scout_trait_gap(board, traits):
    """Infer a unique two-trait unit only when both active pairs require it."""
    from dataclasses import replace
    unknown = [c for c, s in board.items() if s.occupied and s.troop_id in (None, "unknown")]
    if len(unknown) != 1 or not traits or board[unknown[0]].has_item:
        return
    known = {s.troop_id for s in board.values() if s.occupied and s.troop_id in TROOPS}
    needed = {t for t in traits if sum(t in TROOPS[k].traits for k in known) == 1}
    if len(needed) != 2:
        return
    choices = [k for k, spec in TROOPS.items() if k not in known and set(spec.traits) == needed]
    if len(choices) == 1:
        c = unknown[0]
        board[c] = replace(board[c], troop_id=choices[0])


def _check_troop_sprite(rgb, x, y, troop):
    # The blond Barbarian has a yellow crown of hair and exposed orange arms.
    # Require both regions and absence of green before overriding a goblin read.
    if troop not in ("stab_goblin", "spear_goblin", "archer"):
        return troop
    crop = rgb[y+13:y+55, x-4:x+39]
    if crop.shape[:2] != (42,43):
        return troop
    if troop == "archer":
        # A merge flash resembles the Archer template. Retain the occupied
        # cell and stars without assigning an identity through the flash.
        return None if cv2.countNonZero(cv2.inRange(crop, (201,)*3, (255,)*3)) > crop.shape[0]*crop.shape[1]//4 else troop
    h, s, v = cv2.split(cv2.cvtColor(crop, cv2.COLOR_RGB2HSV))
    bright = (s > 90) & (v > 195)
    if (np.count_nonzero(bright & (h <= 13)) >= 120
            and np.count_nonzero(bright & (h >= 21) & (h <= 30)) >= 85
            and np.count_nonzero(bright & (h > 30) & (h <= 65)) < 30):
        return "barbarian"
    return troop


def _battle_label(rgb, opponents):
    """Use only the player's own result banner, never a timer or unchanged HP."""
    me = [o.slot for o in opponents if o.is_self]
    if len(me) != 1 or not 0 <= me[0] < 4:
        return None, False
    x = me[0] * 152
    h, s, v = cv2.split(cv2.cvtColor(rgb[97:114, x+34:x+118], cv2.COLOR_RGB2HSV))
    lit = (s > 80) & (v > 150)
    if np.count_nonzero(lit & (h >= 120) & (h <= 150)) >= 150:
        # Ordinary round losses keep the portrait. A knockout also shows the skull.
        skull = rgb[37:79, x+54:x+100].min(axis=2) > 212
        return "loss", bool(np.count_nonzero(skull) > 160)
    cyan = lit & (h >= 80) & (h <= 100)
    ys, xs = np.nonzero(cyan)
    if (215 <= xs.size <= 310 and 27 <= int(xs.max()-xs.min()) <= 32
            and int(ys.max()-ys.min()) >= 9):
        # The player's name is also cyan. WIN has two full-height gaps around I.
        cols = cyan.sum(axis=0)[xs.min():xs.max()+1]
        if (min(cols[13:16]) <= 2 and min(cols[17:21]) <= 2 and max(cols[15:18]) >= 9
                and any(np.count_nonzero(cv2.inRange(
                    cv2.cvtColor(rgb[97:114,i*152+20:i*152+132], cv2.COLOR_RGB2HSV),
                    (120, 81, 151), (150, 255, 255))) > 140 for i in range(4) if i != me[0])):
            return "win", False
    return None, False


class ScreenReader:
    """Sub-15ms anchor-based screen reader for 9:16 RGB Clash Royale frames."""

    def __init__(
        self,
        template_path: Path | str | None = None,
        layout: UILayout = DEFAULT_LAYOUT,
    ) -> None:
        self.layout = layout
        # Dataset tooling hook: when True, read() stores every unit sprite crop it classifies
        # as (kind, key, rgb_patch, stars, predicted_tid) in last_unit_patches.
        self.capture_unit_patches: bool = False
        self.last_unit_patches: list[tuple[str, Any, np.ndarray, int | None, str | None]] = []
        # Rival star badges of the same frame: (crop, stars by the colour rules).
        self.last_star_badges: dict[HexCoord, tuple[np.ndarray, int]] = {}
        self._rival_reader = RivalReader.load()
        resolved_path = DEFAULT_BANK_PATH if template_path is None else Path(template_path)
        self.template_path = resolved_path

        self._troop_ids: list[str] = []
        self._troop_vecs = np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
        self._bench_troop_ids: list[str] = []
        self._bench_troop_vecs = np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
        self._board_troop_ids: list[str] = []
        self._board_troop_vecs = np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
        self._popup_troop_ids: list[str] = []
        self._popup_troop_vecs = np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
        self._ruler_vecs = np.zeros((0, 1200), dtype=np.float32)
        self._ruler_ids = np.zeros((0,), dtype=str)
        self._ruler_votes: dict[str, dict[str, int]] = {}
        self._ruler_sig_cache: dict[str, str | None] = {}
        self._badge_vecs = np.zeros((0, 624), dtype=np.float32)
        self._badge_ids: list[str] = []
        try:
            with np.load(ITEM_BADGE_PATH, allow_pickle=False) as bdata:
                self._badge_vecs = np.asarray(bdata["vecs"], dtype=np.float32)
                self._badge_ids = [str(x) for x in bdata["ids"].tolist()]
        except (OSError, KeyError, ValueError):
            pass
        try:
            with np.load(RULER_BANK_PATH, allow_pickle=False) as rdata:
                self._ruler_vecs = np.asarray(rdata["vecs"], dtype=np.float32)
                self._ruler_ids = np.asarray(rdata["ids"]).astype(str)
        except (OSError, KeyError, ValueError):
            pass
        self._trait_ids: list[str] = []
        self._trait_vecs = np.zeros((0, TRAIT_FEATURE_DIM), dtype=np.float32)
        self._left_trait_ids: list[str] = []
        self._left_trait_vecs = np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
        self._item_ids: list[str] = []
        self._item_vecs = np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
        self._quest_ids: list[str] = []
        self._quest_vecs = np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
        self._modifier_ids: list[str] = []
        self._modifier_vecs = np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
        self._digit_chars: list[str] = []
        self._digit_vecs = np.zeros((0, GLYPH_FEATURE_DIM), dtype=np.float32)
        self._quest_char_chars: list[str] = list(_SYNTHETIC_QUEST_CHARS)
        self._quest_char_vecs = _SYNTHETIC_QUEST_VECS

        self._load_bank(resolved_path)
        self._troop_ids, self._troop_vecs, self._troop_unique_ids, self._troop_starts = _group_bank(
            self._troop_ids, self._troop_vecs
        )
        (
            self._bench_troop_ids,
            self._bench_troop_vecs,
            self._bench_troop_unique_ids,
            self._bench_troop_starts,
        ) = _group_bank(self._bench_troop_ids, self._bench_troop_vecs)
        (
            self._board_troop_ids,
            self._board_troop_vecs,
            self._board_troop_unique_ids,
            self._board_troop_starts,
        ) = _group_bank(self._board_troop_ids, self._board_troop_vecs)
        (
            self._popup_troop_ids,
            self._popup_troop_vecs,
            self._popup_troop_unique_ids,
            self._popup_troop_starts,
        ) = _group_bank(self._popup_troop_ids, self._popup_troop_vecs)
        self._trait_ids, self._trait_vecs, self._trait_unique_ids, self._trait_starts = _group_bank(
            self._trait_ids, self._trait_vecs
        )
        (
            self._left_trait_ids,
            self._left_trait_vecs,
            self._left_trait_unique_ids,
            self._left_trait_starts,
        ) = _group_bank(self._left_trait_ids, self._left_trait_vecs)
        if self._left_trait_vecs.shape[0] > 0:
            lt_shape = self._left_trait_vecs[:, :512].copy()
            lt_norms = np.linalg.norm(lt_shape, axis=1, keepdims=True)
            self._left_trait_shape_vecs = np.where(
                lt_norms > 1e-8, lt_shape / np.maximum(lt_norms, 1e-8), 0.0
            ).astype(np.float32)
        else:
            self._left_trait_shape_vecs = np.zeros((0, 512), dtype=np.float32)
        self._item_ids, self._item_vecs, self._item_unique_ids, self._item_starts = _group_bank(
            self._item_ids, self._item_vecs
        )
        (
            self._modifier_ids,
            self._modifier_vecs,
            self._modifier_unique_ids,
            self._modifier_starts,
        ) = _group_bank(self._modifier_ids, self._modifier_vecs)

        # Precompute pixel ROIs for canonical 608x1094 coordinates
        self._allowed_masks: dict[str, np.ndarray] = {}
        self._allowed_digit_chars: dict[str, list[str]] = {}
        self._allowed_digit_vecs_T: dict[str, np.ndarray] = {}
        self._hp_digit_chars: list[str] = []
        self._hp_digit_vecs = np.zeros((0, GLYPH_FEATURE_DIM), dtype=np.float32)
        if self._digit_chars:
            for key in ("0123456789", "0123456789/", "123456789", "2345", "123", "234567", "46"):
                allowed_set = set(key)
                mask = np.array([ch in allowed_set for ch in self._digit_chars], dtype=bool)
                self._allowed_masks[key] = mask
                if mask.any():
                    self._allowed_digit_chars[key] = [ch for ch, keep in zip(self._digit_chars, mask) if keep]
                    self._allowed_digit_vecs_T[key] = np.ascontiguousarray(self._digit_vecs[mask]).T
            hp_mask = self._allowed_masks["0123456789"]
            if hp_mask.any():
                self._hp_digit_chars = self._allowed_digit_chars["0123456789"]
                self._hp_digit_vecs = np.ascontiguousarray(self._digit_vecs[hp_mask])
        self._troop_vecs_T = self._troop_vecs.T
        self._bench_troop_vecs_T = self._bench_troop_vecs.T
        self._board_troop_vecs_T = self._board_troop_vecs.T
        mod_mask = np.array([is_board_modifier(tid) for tid in self._board_troop_ids], dtype=bool)
        if mod_mask.any():
            b_mod_ids = [tid for tid, keep in zip(self._board_troop_ids, mod_mask) if keep]
            b_mod_vecs = np.ascontiguousarray(self._board_troop_vecs[mod_mask])
            (
                self._board_mod_ids,
                self._board_mod_vecs,
                self._board_mod_unique_ids,
                self._board_mod_starts,
            ) = _group_bank(b_mod_ids, b_mod_vecs)
        else:
            self._board_mod_ids = []
            self._board_mod_vecs = np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
            self._board_mod_unique_ids = []
            self._board_mod_starts = np.zeros((0,), dtype=np.intp)
        self._board_mod_vecs_T = self._board_mod_vecs.T
        self._modifier_vecs_T = self._modifier_vecs.T
        self._digit_vecs_T = self._digit_vecs.T
        self._hp_digit_vecs_T = self._hp_digit_vecs.T
        self._quest_char_vecs_T = self._quest_char_vecs.T
        self._quest_star_mask = np.array([ch in {"1", "2", "3"} for ch in self._quest_char_chars], dtype=bool)
        self._cached_quest_state: tuple[int, int, int] = (-1, -1, 0)
        self._quest_combined_ids: list[str] = []
        self._quest_combined_vecs_T = np.zeros((PATCH_FEATURE_DIM, 0), dtype=np.float32)
        self._last_shop_has_mini = False
        self._last_shop_any_badge: bool | None = None
        self.reset_match_cache()
        self._precompute_rects()
        gc.collect()

    def reset_match_cache(self) -> None:
        """Clear per-match cached HUD values (e.g. active arena modifier)."""
        self._cached_arena_modifier: str | None = None
        self._last_seen_round: int | None = None
        self._last_seen_hp: int | None = None
        self._saw_match_hud: bool = False
        self._pending_round: int | None = None
        self._pending_round_n: int = 0

    def _load_bank(self, path: Path) -> None:
        # Negative "occlusion" exemplars: units hidden under merge/spawn flashes and splashes.
        # They carry no troop id; a sprite that matches them as well as any troop stays unread.
        self._bench_occ_vecs = np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
        self._board_occ_vecs = np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
        if not path.is_file():
            return
        try:
            with np.load(path, allow_pickle=False) as data:
                for kind in ("bench", "board"):
                    key = f"{kind}_occlusion_vecs"
                    if key in data and data[key].ndim == 2 and data[key].shape[1] == PATCH_FEATURE_DIM:
                        setattr(self, f"_{kind}_occ_vecs", np.asarray(data[key], dtype=np.float32))
                if "troop_ids" in data and "troop_vecs" in data and len(data["troop_ids"]) > 0:
                    self._troop_ids = [str(x) for x in data["troop_ids"].tolist()]
                    self._troop_vecs = np.asarray(data["troop_vecs"], dtype=np.float32)
                if "bench_troop_ids" in data and "bench_troop_vecs" in data and len(data["bench_troop_ids"]) > 0:
                    self._bench_troop_ids = [str(x) for x in data["bench_troop_ids"].tolist()]
                    self._bench_troop_vecs = np.asarray(data["bench_troop_vecs"], dtype=np.float32)
                if "board_troop_ids" in data and "board_troop_vecs" in data and len(data["board_troop_ids"]) > 0:
                    self._board_troop_ids = [str(x) for x in data["board_troop_ids"].tolist()]
                    self._board_troop_vecs = np.asarray(data["board_troop_vecs"], dtype=np.float32)
                if "popup_troop_ids" in data and "popup_troop_vecs" in data and len(data["popup_troop_ids"]) > 0:
                    self._popup_troop_ids = [str(x) for x in data["popup_troop_ids"].tolist()]
                    self._popup_troop_vecs = np.asarray(data["popup_troop_vecs"], dtype=np.float32)
                if "trait_ids" in data and "trait_vecs" in data and len(data["trait_ids"]) > 0:
                    self._trait_ids = [str(x) for x in data["trait_ids"].tolist()]
                    self._trait_vecs = np.asarray(data["trait_vecs"], dtype=np.float32)
                if "left_trait_ids" in data and "left_trait_vecs" in data and len(data["left_trait_ids"]) > 0:
                    self._left_trait_ids = [str(x) for x in data["left_trait_ids"].tolist()]
                    self._left_trait_vecs = np.asarray(data["left_trait_vecs"], dtype=np.float32)
                if "item_ids" in data and "item_vecs" in data and len(data["item_ids"]) > 0:
                    self._item_ids = [str(x) for x in data["item_ids"].tolist()]
                    self._item_vecs = np.asarray(data["item_vecs"], dtype=np.float32)
                if "quest_ids" in data and "quest_vecs" in data and len(data["quest_ids"]) > 0:
                    self._quest_ids = [str(x) for x in data["quest_ids"].tolist()]
                    self._quest_vecs = np.asarray(data["quest_vecs"], dtype=np.float32)
                if "modifier_ids" in data and "modifier_vecs" in data and len(data["modifier_ids"]) > 0:
                    self._modifier_ids = [str(x) for x in data["modifier_ids"].tolist()]
                    self._modifier_vecs = np.asarray(data["modifier_vecs"], dtype=np.float32)
                if "digit_chars" in data and "digit_vecs" in data and len(data["digit_chars"]) > 0:
                    self._digit_chars = [str(x) for x in data["digit_chars"].tolist()]
                    self._digit_vecs = np.asarray(data["digit_vecs"], dtype=np.float32)
                if "quest_char_chars" in data and "quest_char_vecs" in data and len(data["quest_char_chars"]) > 0:
                    real_chars = [str(x) for x in data["quest_char_chars"].tolist()]
                    real_vecs = np.asarray(data["quest_char_vecs"], dtype=np.float32)
                    # Real calibrated Supercell-font chars first, with synthetic font fallback for unseen letters
                    self._quest_char_chars = real_chars + list(_SYNTHETIC_QUEST_CHARS)
                    self._quest_char_vecs = np.vstack([real_vecs, _SYNTHETIC_QUEST_VECS])
        except Exception:
            # Corrupted or unreadable bank degrades gracefully to empty vectors.
            self._bench_occ_vecs = np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
            self._board_occ_vecs = np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
            self._troop_ids = []
            self._troop_vecs = np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
            self._bench_troop_ids = []
            self._bench_troop_vecs = np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
            self._board_troop_ids = []
            self._board_troop_vecs = np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
            self._popup_troop_ids = []
            self._popup_troop_vecs = np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
            self._trait_ids = []
            self._trait_vecs = np.zeros((0, TRAIT_FEATURE_DIM), dtype=np.float32)
            self._left_trait_ids = []
            self._left_trait_vecs = np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
            self._item_ids = []
            self._item_vecs = np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
            self._quest_ids = []
            self._quest_vecs = np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
            self._modifier_ids = []
            self._modifier_vecs = np.zeros((0, PATCH_FEATURE_DIM), dtype=np.float32)
            self._digit_chars = []
            self._digit_vecs = np.zeros((0, GLYPH_FEATURE_DIM), dtype=np.float32)
            self._quest_char_chars = list(_SYNTHETIC_QUEST_CHARS)
            self._quest_char_vecs = _SYNTHETIC_QUEST_VECS

    def _r(self, rect: NormRect) -> tuple[int, int, int, int]:
        return self.layout.to_pixel_rect(rect, CLIENT_WIDTH, CLIENT_HEIGHT)

    def _precompute_rects(self) -> None:
        L = self.layout
        self._r_damage_close = self._r(L.damage_close_rect)
        self._r_damage_panel = self._r(L.damage_panel_rect)
        self._r_quest_close = self._r(L.quest_close_rect)
        self._r_quest_modal = self._r(L.quest_modal_frame_rect)
        self._r_quest_cards = tuple(self._r(r) for r in L.quest_card_rects)
        self._r_quest_icons = tuple(self._r(r) for r in L.quest_icon_rects)
        self._r_quest_titles = tuple(self._r(r) for r in L.quest_title_rects)
        self._r_quest_descs = tuple(self._r(r) for r in L.quest_desc_rects)
        self._r_quest_recruit_portraits = tuple(self._r(r) for r in L.quest_recruit_portrait_rects)
        self._r_scouting_back = self._r(L.scouting_back_rect)
        self._r_scouting_text = self._r(L.scouting_back_text_rect)
        self._r_scouting_board = self._r(L.scouting_board_rect)
        self._r_scouted_bench = tuple(
            self._r(r) for r in getattr(L, "scouted_bench_slot_rects", DEFAULT_LAYOUT.scouted_bench_slot_rects)
        )
        self._r_scouted_bench_bbox = (
            min(r[0] for r in self._r_scouted_bench),
            min(r[1] for r in self._r_scouted_bench),
            max(r[2] for r in self._r_scouted_bench),
            max(r[3] for r in self._r_scouted_bench),
        )
        self._r_scouting_trait_icons = tuple(self._r(r) for r in L.scouting_trait_icon_rects)
        self._r_scouting_trait_badges = tuple(self._r(r) for r in L.scouting_trait_badge_rects)
        self._r_unit_hp = self._r(L.unit_popup_hp_bar_rect)
        self._r_unit_hdr = self._r(L.unit_popup_header_rect)
        self._r_unit_panel = self._r(L.unit_popup_panel_rect)
        self._r_unit_sell_1btn = self._r(L.unit_popup_sell_1btn_rect)
        self._r_unit_sell_2btn = self._r(L.unit_popup_sell_2btn_rect)
        self._r_unit_sell_search = self._r(L.unit_popup_sell_search_rect)
        self._r_quest_claim_ring = self._r(
            getattr(L, "quest_claim_ring_rect", DEFAULT_LAYOUT.quest_claim_ring_rect)
        )
        self._r_elixir_drop = self._r(L.elixir_drop_rect)
        self._r_elixir_digit = self._r(L.elixir_digit_rect)
        self._r_arena_modifier = self._r(
            getattr(L, "arena_modifier_rect", DEFAULT_LAYOUT.arena_modifier_rect)
        )
        self._r_arena_modifier_hex = self._r(
            getattr(L, "arena_modifier_hex_rect", DEFAULT_LAYOUT.arena_modifier_hex_rect)
        )
        self._r_time_left = self._r(L.time_left_rect)
        self._r_team_badge = self._r(L.team_cap_badge_rect)
        self._r_team_text = self._r(L.team_cap_text_rect)
        self._r_team_pawn = self._r(L.team_cap_pawn_rect)
        self._r_round_label = self._r(L.round_label_rect)
        self._r_round_digit = self._r(L.round_digit_rect)
        self._r_phase_text = self._r(L.phase_text_rect)
        self._r_bench_full_banner = self._r(
            getattr(L, "bench_full_banner_rect", DEFAULT_LAYOUT.bench_full_banner_rect)
        )
        self._r_top_bar = self._r(L.top_player_bar_rect)
        self._r_king_hp = self._r(L.king_hp_badge_rect)
        self._r_inv = self._r(L.inventory_slot_rect)
        self._r_shop_cards = tuple(self._r(r) for r in L.shop_card_rects)
        self._r_shop_portraits = tuple(self._r(r) for r in L.shop_portrait_rects)
        self._r_shop_min_cards = tuple(self._r(r) for r in L.shop_minimized_card_rects)
        self._r_shop_min_portraits = tuple(self._r(r) for r in L.shop_minimized_portrait_rects)
        self._r_shop_cost_badges = tuple(self._r(r) for r in L.shop_cost_badge_rects)
        self._r_shop_cost_digits = tuple(self._r(r) for r in L.shop_cost_digit_rects)
        self._r_shop_min_cost_digits = tuple(self._r(r) for r in L.shop_minimized_cost_digit_rects)
        self._r_shop_arrows = tuple(self._r(r) for r in L.shop_arrow_rects)
        self._r_shop_trait_left = tuple(self._r(r) for r in L.shop_trait_left_rects)
        self._r_shop_trait_right = tuple(self._r(r) for r in L.shop_trait_right_rects)
        self._r_arena_bench = self._r(L.arena_bench_rect)
        self._r_arena_orb = self._r(getattr(L, "arena_orb_rect", DEFAULT_LAYOUT.arena_orb_rect))
        self._r_bench_sprites = tuple(self._r(r) for r in L.bench_sprite_rects)

        bottom_rects = (
            self._r_elixir_drop,
            self._r_elixir_digit,
            self._r_inv,
            *self._r_shop_cards,
            *self._r_shop_cost_badges,
            *self._r_shop_cost_digits,
            *self._r_shop_min_cards,
            *self._r_shop_min_cost_digits,
            *self._r_shop_arrows,
        )
        self._bottom_bbox = (
            min(r[0] for r in bottom_rects),
            min(r[1] for r in bottom_rects),
            max(r[2] for r in bottom_rects),
            max(r[3] for r in bottom_rects),
        )

        self._bench_px = [self.layout.to_pixel_point(pt, CLIENT_WIDTH, CLIENT_HEIGHT) for pt in L.bench_slot_centers]
        self._hex_px = [
            [
                self.layout.to_pixel_point(L.hex_center(HexCoord(r, c)), CLIENT_WIDTH, CLIENT_HEIGHT)
                for c in range(GRID_COLS)
            ]
            for r in range(GRID_ROWS)
        ]
        self._scout_hex_px = [
            [
                self.layout.to_pixel_point(L.scouted_hex_center(HexCoord(r, c)), CLIENT_WIDTH, CLIENT_HEIGHT)
                for c in range(GRID_COLS)
            ]
            for r in range(GRID_ROWS)
        ]
        # Middles of the drawn tiles, measured on the glowing ones.
        cells = [HexCoord(r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)]
        at = lambda px, h, dx, dy: (int(px[h.row][h.col][0]) + dx, int(px[h.row][h.col][1]) + dy)
        self._tile_px = {h: at(self._hex_px, h, 2, 0) for h in cells}
        self._scout_tile_px = {h: at(self._scout_hex_px, h, 5, -2 - 4 * h.row) for h in cells}

        # Precompute tight bench & board sub-regions so _read_bench_and_board avoids full-arena HSV
        hp_y0 = max(0, int(round(L.bench_hp_y_span[0] * CLIENT_HEIGHT)))
        hp_y1 = min(CLIENT_HEIGHT, max(hp_y0 + 1, int(round(L.bench_hp_y_span[1] * CLIENT_HEIGHT))))
        hp_hw = int(round(L.bench_hp_half_w * CLIENT_WIDTH))
        bhx0 = max(0, min(p[0] - hp_hw for p in self._bench_px))
        bhx1 = min(CLIENT_WIDTH, max(bhx0 + 1, max(p[0] + hp_hw for p in self._bench_px)))
        self._bench_hp_rect = (bhx0, hp_y0, bhx1, hp_y1)
        self._bench_hp_slices = tuple(
            (max(0, p[0] - hp_hw) - bhx0, min(CLIENT_WIDTH, p[0] + hp_hw) - bhx0)
            for p in self._bench_px
        )

        pl_y0 = max(0, int(round(L.bench_plank_y_span[0] * CLIENT_HEIGHT)))
        pl_y1 = min(CLIENT_HEIGHT, max(pl_y0 + 1, int(round(L.bench_plank_y_span[1] * CLIENT_HEIGHT))))
        pl_hw = int(round(L.bench_plank_half_w * CLIENT_WIDTH))
        bpx0 = max(0, min(p[0] - pl_hw for p in self._bench_px))
        bpx1 = min(CLIENT_WIDTH, max(bpx0 + 1, max(p[0] + pl_hw for p in self._bench_px)))
        self._bench_plank_rect = (bpx0, pl_y0, bpx1, pl_y1)
        self._bench_plank_slices = tuple(
            (
                max(0, (max(0, p[0] - pl_hw) - bpx0) // 2),
                max(1, (min(CLIENT_WIDTH, p[0] + pl_hw) - bpx0) // 2),
            )
            for p in self._bench_px
        )

        ghw = int(round(L.board_grass_half_w * CLIENT_WIDTH))
        gdt = int(round(L.board_grass_dy_top * CLIENT_HEIGHT))
        gdb = int(round(L.board_grass_dy_bot * CLIENT_HEIGHT))
        hhw = int(round(L.board_hp_search_half_w * CLIENT_WIDTH))
        hdt = int(round(L.board_hp_search_dy_top * CLIENT_HEIGHT))
        hdb = int(round(L.board_hp_search_dy_bot * CLIENT_HEIGHT))

        all_hex_pts = [pt for row in self._hex_px for pt in row]
        gx0 = max(0, min(pt[0] - ghw for pt in all_hex_pts))
        gx1 = min(CLIENT_WIDTH, max(gx0 + 1, max(pt[0] + ghw for pt in all_hex_pts)))
        gy0 = max(0, min(pt[1] + gdt for pt in all_hex_pts))
        gy1 = min(CLIENT_HEIGHT, max(gy0 + 1, max(pt[1] + gdb for pt in all_hex_pts)))
        self._board_grass_rect = (gx0, gy0, gx1, gy1)

        self._hex_grass_slices: list[list[tuple[int, int, int, int]]] = []
        self._hex_hp_rects: list[list[tuple[int, int, int, int]]] = []
        for r in range(GRID_ROWS):
            row_gs: list[tuple[int, int, int, int]] = []
            row_hp: list[tuple[int, int, int, int]] = []
            for c in range(GRID_COLS):
                cx, cy = self._hex_px[r][c]
                ry0 = max(0, (cy + gdt - gy0) // 2)
                ry1 = max(ry0 + 1, (cy + gdb - gy0) // 2)
                rx0 = max(0, (cx - ghw - gx0) // 2)
                rx1 = max(rx0 + 1, (cx + ghw - gx0) // 2)
                row_gs.append((rx0, ry0, rx1, ry1))

                wy0 = max(0, cy + hdt)
                wy1 = min(CLIENT_HEIGHT, max(wy0 + 1, cy + hdb))
                wx0 = max(0, cx - hhw)
                wx1 = min(CLIENT_WIDTH, max(wx0 + 1, cx + hhw + 2))
                row_hp.append((wx0, wy0, wx1, wy1))
            self._hex_grass_slices.append(row_gs)
            self._hex_hp_rects.append(row_hp)

        all_hp_rects = [rect for row in self._hex_hp_rects for rect in row]
        self._board_hp_bbox = (
            max(0, min(r[0] for r in all_hp_rects) - 36),
            max(0, min(r[1] for r in all_hp_rects) - 6),
            min(CLIENT_WIDTH, max(r[2] for r in all_hp_rects) + 36),
            min(CLIENT_HEIGHT, max(r[3] for r in all_hp_rects) + 12),
        )

        ax0, ay0, ax1, ay1 = self._r_arena_orb
        if (
            ax1 > ax0
            and ay1 > ay0
            and (ax1 - ax0) % 2 == 0
            and (ay1 - ay0) % 2 == 0
            and gx0 >= ax0
            and gy0 >= ay0
            and gx1 <= ax1
            and gy1 <= ay1
            and (gx0 - ax0) % 2 == 0
            and (gy0 - ay0) % 2 == 0
        ):
            sx0 = (gx0 - ax0) // 2
            sy0 = (gy0 - ay0) // 2
            self._arena_grass_subslice: tuple[int, int, int, int] | None = (
                sx0,
                sy0,
                sx0 + (gx1 - gx0 + 1) // 2,
                sy0 + (gy1 - gy0 + 1) // 2,
            )
        else:
            self._arena_grass_subslice = None

    @staticmethod
    def _slice(arr: np.ndarray, rect: tuple[int, int, int, int]) -> np.ndarray:
        x0, y0, x1, y1 = rect
        return arr[y0:y1, x0:x1]

    @staticmethod
    def _shift_rect_y(rect: tuple[int, int, int, int], dy: int) -> tuple[int, int, int, int]:
        if dy == 0:
            return rect
        x0, y0, x1, y1 = rect
        ny0 = max(0, min(CLIENT_HEIGHT - 1, y0 + dy))
        ny1 = max(ny0 + 1, min(CLIENT_HEIGHT, y1 + dy))
        return (x0, ny0, x1, ny1)

    def _ocr_glyphs(
        self,
        rgb_roi: np.ndarray,
        *,
        allowed: str | Iterable[str] | None = None,
        v_thresh: int = 205,
        s_max: int = 75,
        local_contrast: bool = False,
        min_h: int = 8,
        min_area: int = 12,
        min_sim: float = 0.55,
        hsv_roi: np.ndarray | None = None,
        precomputed_lc_mask: np.ndarray | None = None,
    ) -> str:
        if self._digit_vecs.shape[0] == 0:
            return ""
        boxes = _segment_glyph_boxes(
            rgb_roi,
            v_thresh=v_thresh,
            s_max=s_max,
            local_contrast=local_contrast,
            min_h=min_h,
            min_area=min_area,
            hsv_roi=hsv_roi,
            precomputed_lc_mask=precomputed_lc_mask,
        )
        if not boxes:
            return ""

        feats = _extract_glyph_features_batch([b[4] for b in boxes])
        if allowed is not None and isinstance(allowed, str):
            vecs_T = self._allowed_digit_vecs_T.get(allowed)
            if vecs_T is not None:
                sims = feats @ vecs_T
                chars = self._allowed_digit_chars[allowed]
            elif allowed in self._allowed_masks:
                return ""
            else:
                sims = feats @ self._digit_vecs_T
                chars = self._digit_chars
                allowed_set = set(allowed)
                col_mask = np.array([ch in allowed_set for ch in chars], dtype=bool)
                if not col_mask.any():
                    return ""
                sims = np.where(col_mask[None, :], sims, -2.0)
        elif allowed is not None:
            sims = feats @ self._digit_vecs_T
            chars = self._digit_chars
            allowed_set = set(allowed)
            col_mask = np.array([ch in allowed_set for ch in chars], dtype=bool)
            if not col_mask.any():
                return ""
            sims = np.where(col_mask[None, :], sims, -2.0)
        else:
            sims = feats @ self._digit_vecs_T
            chars = self._digit_chars

        out: list[str] = []
        best_indices = sims.argmax(axis=1).tolist()
        for i, best_idx in enumerate(best_indices):
            if float(sims[i, best_idx]) >= min_sim:
                out.append(chars[best_idx])
        return "".join(out)

    def _read_int(
        self,
        rgb_roi: np.ndarray,
        *,
        allowed: str = "0123456789",
        v_thresh: int = 205,
        s_max: int = 75,
        min_h: int = 8,
        min_area: int = 12,
        min_val: int = 0,
        max_val: int = 99,
        hsv_roi: np.ndarray | None = None,
    ) -> int | None:
        text = self._ocr_glyphs(
            rgb_roi,
            allowed=allowed,
            v_thresh=v_thresh,
            s_max=s_max,
            min_h=min_h,
            min_area=min_area,
            hsv_roi=hsv_roi,
        )
        if not text:
            return None
        try:
            val = int(text)
        except ValueError:
            return None
        return val if min_val <= val <= max_val else None

    def _detect_damage_panel(self, rgb: np.ndarray) -> bool:
        dx_hsv = cv2.cvtColor(np.ascontiguousarray(self._slice(rgb, self._r_damage_close)), cv2.COLOR_RGB2HSV)
        r1 = cv2.inRange(dx_hsv, (0, 145, 145), (8, 255, 255))
        r2 = cv2.inRange(dx_hsv, (172, 145, 145), (180, 255, 255))
        if (np.count_nonzero(r1) + np.count_nonzero(r2)) < 0.28 * dx_hsv.shape[0] * dx_hsv.shape[1]:
            return False
        dp_rgb = self._slice(rgb, self._r_damage_panel)[::4, ::4]
        dark = float(np.count_nonzero(dp_rgb.max(axis=2) <= 110)) / float(dp_rgb.shape[0] * dp_rgb.shape[1])
        if dark < 0.40:
            return False
        # The red opponent banner on the VS transition can occupy the close box.
        # Its large central gold/blue shield is absent from the damage report.
        shield = cv2.cvtColor(rgb[460:640:3, 240:370:3], cv2.COLOR_RGB2HSV)
        area = shield.shape[0] * shield.shape[1]
        if (cv2.countNonZero(cv2.inRange(shield, (14, 135, 125), (36, 255, 255))) > area * 0.19
                and cv2.countNonZero(cv2.inRange(shield, (95, 135, 125), (125, 255, 255))) > area * 0.055):
            return False
        return True

    def _detect_quest_claim_ready(self, rgb: np.ndarray) -> bool:
        """Detect glowing sunburst-gold right-side Quest/Equipment reward claim ring."""
        ring_roi = self._slice(rgb, self._r_quest_claim_ring)
        if ring_roi.size == 0:
            return False
        ring_hsv = cv2.cvtColor(np.ascontiguousarray(ring_roi), cv2.COLOR_RGB2HSV)
        height, width = ring_hsv.shape[:2]
        if height < 2 or width < 2:
            return False
        npx = float(height * width)
        gold = cv2.inRange(ring_hsv, (14, 95, 130), (35, 255, 255))
        gold_px = cv2.countNonZero(gold)
        gold_frac = float(gold_px) / npx
        # Reject dark/empty crops and solid orange reward/loading screens (>90% gold).
        if gold_frac < 0.16 or gold_frac > 0.90:
            return False
        ring = gold[height // 2:]
        if cv2.countNonZero(ring) < 0.30 * ring.size:
            return False
        # Sunburst claim rings include lemon-gold pixels (H >= 24) in the bottom half,
        # distinguishing them from amber-orange "+1" elixir popups (H <= 23) and orange overlays.
        sunburst = cv2.inRange(ring_hsv[height // 2:], (24, 95, 130), (35, 255, 255))
        if cv2.countNonZero(sunburst) < 0.025 * ring.size:
            return False
        cyan = cv2.inRange(ring_hsv, (85, 95, 105), (112, 255, 255))
        cyan_px = cv2.countNonZero(cyan)
        if cyan_px < 0.16 * npx and gold_px > cyan_px * 1.5:
            return True

        # A previous reward (e.g. Valkyrie's Axe) adds a blue tile above the
        # ring. In that case check the ring itself in the bottom half of the
        # crop. A closed cyan ring and a small gold glint must still fail.
        if cv2.countNonZero(cyan[height // 2:]) >= 0.10 * ring.size:
            return False
        return all(cv2.countNonZero(half) >= 0.30 * half.size
                   for half in (ring[:, :width // 2], ring[:, width // 2:]))

    def _detect_bench_full_banner(
        self,
        rgb: np.ndarray,
        *,
        arena_hsv_2x: np.ndarray | None = None,
        check_unit_hp: bool = True,
    ) -> bool:
        """Detect centered white-text 'Your Bench is full!' toast over the arena battlefield."""
        if rgb.shape[0] < 590 or rgb.shape[1] < 490:
            return False
        bx0, by0, bx1, by1 = self._r_bench_full_banner
        roi = self._slice(rgb, self._r_bench_full_banner)
        rh, rw = roi.shape[:2]
        if rh < 30 or rw < 240:
            return False
        # Fast strided neutral-bright glyph pre-check (~0.015ms on normal non-banner frames)
        roi_sub = roi[::3, ::4]
        sub_max = roi_sub.max(axis=2)
        nb = (sub_max >= 152) & ((sub_max - roi_sub.min(axis=2)) <= 65)
        if int(np.count_nonzero(nb)) < 28:
            return False
        sw3 = nb.shape[1] // 3
        if (
            int(np.count_nonzero(nb[:, :sw3])) < 5
            or int(np.count_nonzero(nb[:, sw3 : 2 * sw3])) < 8
            or int(np.count_nonzero(nb[:, 2 * sw3 :])) < 4
        ):
            return False

        # Suppress when unit popup HP bar (cyan friendly or red enemy/building) is open on the right half
        if check_unit_hp:
            uhp = self._slice(rgb, self._r_unit_hp)
            if uhp.size > 0:
                uhp_hsv = cv2.cvtColor(uhp, cv2.COLOR_RGB2HSV)
                uhp_m = (
                    cv2.inRange(uhp_hsv, (85, 115, 145), (114, 255, 255))
                    | cv2.inRange(uhp_hsv, (0, 115, 130), (12, 255, 255))
                    | cv2.inRange(uhp_hsv, (168, 115, 130), (180, 255, 255))
                )
                if np.count_nonzero(uhp_m) >= 0.35 * uhp_m.size:
                    return False

        # Reuse precomputed 2x arena HSV when aligned to avoid redundant HSV conversions in BATTLE
        ax0, ay0, ax1, ay1 = self._r_arena_orb
        use_arena_hsv = (
            arena_hsv_2x is not None
            and (ax0 & 1) == 0
            and (ay0 & 1) == 0
            and (bx0 & 1) == 0
            and (by0 & 1) == 0
            and bx0 >= ax0
            and by0 >= ay0
            and bx1 <= ax1
            and by1 <= ay1
            and 120 >= ax0
            and 488 <= ax1
            and 450 >= ay0
            and 590 <= ay1
        )

        # Require green arena grass flanks (excludes quest modals, VS splash banners, and blank screens)
        if use_arena_hsv:
            flank_l = arena_hsv_2x[(450 - ay0) // 2 : (590 - ay0) // 2, (120 - ax0) // 2 : (150 - ax0) // 2]
        else:
            flank_l = cv2.cvtColor(np.ascontiguousarray(rgb[450:590:2, 120:150:2]), cv2.COLOR_RGB2HSV)
        if np.count_nonzero(cv2.inRange(flank_l, (28, 65, 90), (62, 255, 255))) < 0.25 * flank_l[:, :, 0].size:
            return False
        if use_arena_hsv:
            flank_r = arena_hsv_2x[(450 - ay0) // 2 : (590 - ay0) // 2, (458 - ax0) // 2 : (488 - ax0) // 2]
        else:
            flank_r = cv2.cvtColor(np.ascontiguousarray(rgb[450:590:2, 458:488:2]), cv2.COLOR_RGB2HSV)
        if np.count_nonzero(cv2.inRange(flank_r, (28, 65, 90), (62, 255, 255))) < 0.25 * flank_r[:, :, 0].size:
            return False

        # Evaluate banner glyphs on 2x-downsampled ROI (~0.12ms even on active banner frames)
        roi2 = np.ascontiguousarray(roi[::2, ::2])
        rh2, rw2 = roi2.shape[:2]
        if rh2 < 15 or rw2 < 120:
            return False
        if use_arena_hsv:
            hsv = arena_hsv_2x[(by0 - ay0) // 2 : (by1 - ay0) // 2, (bx0 - ax0) // 2 : (bx1 - ax0) // 2]
            if hsv.shape[:2] != (rh2, rw2):
                hsv = cv2.cvtColor(roi2, cv2.COLOR_RGB2HSV)
        else:
            hsv = cv2.cvtColor(roi2, cv2.COLOR_RGB2HSV)
        # Reject purple Ruler Quest tooltip box overlapping the center arena
        if cv2.countNonZero(cv2.inRange(hsv, (118, 85, 65), (162, 255, 235))) >= 0.18 * (rh2 * rw2):
            return False
        gray = cv2.cvtColor(roi2, cv2.COLOR_RGB2GRAY).astype(np.float32)
        diff = gray - cv2.blur(gray, (9, 9))
        bright_m = ((diff > 7.5) & (hsv[:, :, 1] <= 130)) | ((hsv[:, :, 2] >= 205) & (hsv[:, :, 1] <= 55))
        if int(np.count_nonzero(bright_m)) < 160:
            return False
        dark_m = ((diff < -7.5) | (hsv[:, :, 2] <= 75)).astype(np.uint8)
        dark_dil = cv2.dilate(dark_m, _BANNER_DILATE_KERNEL) > 0
        outlined = (bright_m & dark_dil).astype(np.uint8)

        x_l = rw2 // 3
        x_r = (2 * rw2) // 3
        min_span = int(0.70 * rw2)
        best_y0 = -1
        best_cnt = 0
        for y0 in range(0, rh2 - 15 + 1, 5):
            band = outlined[y0 : y0 + 15]
            c_l = int(np.count_nonzero(band[:, :x_l]))
            if c_l < 45:
                continue
            c_m = int(np.count_nonzero(band[:, x_l:x_r]))
            if c_m < 60:
                continue
            c_r = int(np.count_nonzero(band[:, x_r:]))
            if c_r < 35:
                continue
            if int(np.count_nonzero(band.any(axis=0))) < 85:
                continue
            tot = c_l + c_m + c_r
            if tot > best_cnt:
                best_cnt = tot
                best_y0 = y0
        if best_y0 < 0 or best_cnt < 290:
            return False
        # Require a continuous horizontal text line (excludes scattered battle HP/star badges and "Start!")
        band_o = outlined[best_y0 : best_y0 + 15]
        row_cov = band_o.sum(axis=1)
        if float(np.partition(row_cov, -5)[-5:].mean()) < 42.0:
            return False
        nz_cols = np.flatnonzero(band_o.any(axis=0))
        if nz_cols.size < 85 or int(nz_cols[-1] - nz_cols[0] + 1) < min_span:
            return False
        if int(np.diff(nz_cols).max()) > 9:
            return False

        nc, _, st, _ = cv2.connectedComponentsWithStats(
            bright_m[best_y0 : best_y0 + 15].astype(np.uint8), connectivity=8, ltype=cv2.CV_16U
        )
        glyphs = 0
        gx_min = rw2
        gx_max = 0
        for i in range(1, nc):
            x, _, w, h, a = st[i]
            if 1 <= w <= 26 and 6 <= h <= 15 and a >= 6:
                glyphs += 1
                if int(x) < gx_min:
                    gx_min = int(x)
                if int(x + w) > gx_max:
                    gx_max = int(x + w)
        if glyphs < 11 or gx_max - gx_min < min_span:
            return False
        # The capital E of "Not Enough Elixir!" spans both inter-word gaps
        # of "Your Bench is full!". Count high-contrast ink there at full scale.
        band_rgb = roi[best_y0 * 2:best_y0 * 2 + 30]
        ink = cv2.inRange(cv2.cvtColor(band_rgb, cv2.COLOR_RGB2HSV), (0, 0, 165), (180, 70, 255))
        if best_y0 >= 15 and cv2.countNonZero(ink) > 500:
            gaps = min(cv2.countNonZero(ink[:, int(rw*a):int(rw*b)])
                       for a, b in ((.287, .305), (.728, .752)))
            if gaps > 33:
                return False
        return True

    def _detect_scouting_back(self, rgb: np.ndarray) -> bool:
        # Expanded live-window search band around scouting_back_rect (±32px Y shift, hover S>=68, "Back"/"Назад")
        rx0, ry0, rx1, ry1 = self._r_scouting_back
        fh, fw = rgb.shape[:2]
        sx0 = max(0, rx0 - 15)
        sx1 = min(fw, rx1 + 15)
        sy0 = max(0, ry0 - 32)
        sy1 = min(fh, ry1 + 34)
        if (sx1 - sx0) < 120 or (sy1 - sy0) < 40:
            return False

        # Ultra-fast 4x-strided RGB superset pre-filter: H in 88..116, S>=68, V>=150 => B>=130 and B-R>=32
        sub4 = rgb[sy0:sy1:4, sx0:sx1:4]
        b4 = sub4[:, :, 2]
        r4 = sub4[:, :, 0]
        if int(np.count_nonzero((b4 >= 130) & (b4 > r4) & ((b4 - r4) >= 32))) < 60:
            return False

        roi2 = np.ascontiguousarray(rgb[sy0:sy1:2, sx0:sx1:2])
        hsv2 = cv2.cvtColor(roi2, cv2.COLOR_RGB2HSV)
        # Sky-cyan button face (normal S~170 V~220..250; mouse-hover S~68..135 V~190..255), excluding indigo stone tray
        pill_m = cv2.inRange(hsv2, (88, 68, 150), (105, 255, 255)) | cv2.inRange(
            hsv2, (106, 75, 212), (115, 255, 255)
        )
        if cv2.countNonZero(pill_m) < 550:
            return False

        max_left = int(0.43 * fw)
        min_right = int(0.57 * fw)
        nc, _, st, _ = cv2.connectedComponentsWithStats(pill_m, connectivity=4, ltype=cv2.CV_16U)
        for idx in range(1, nc):
            x = int(st[idx, cv2.CC_STAT_LEFT])
            y = int(st[idx, cv2.CC_STAT_TOP])
            w = int(st[idx, cv2.CC_STAT_WIDTH])
            h = int(st[idx, cv2.CC_STAT_HEIGHT])
            area = int(st[idx, cv2.CC_STAT_AREA])
            # Coherent centered horizontal pill: 144..266px wide, 34..108px tall (excludes shop cards & split post-match buttons)
            if not (72 <= w <= 133 and 17 <= h <= 54 and area >= int(0.40 * w * h)):
                continue
            abs_x0 = sx0 + 2 * x
            abs_x1 = sx0 + 2 * (x + w)
            if abs_x0 > max_left or abs_x1 < min_right:
                continue

            # Exclude full-width royal-blue VS splash banners by checking outside left/right flanks
            fy0 = sy0 + 2 * y
            fy1 = min(fh, sy0 + 2 * (y + h))
            fl_x0 = max(0, sx0 - 48)
            fr_x1 = min(fw, sx1 + 48)
            flank_match = 0
            flank_total = 0
            if sx0 - fl_x0 >= 12 and fy1 - fy0 >= 12:
                fl_hsv = cv2.cvtColor(np.ascontiguousarray(rgb[fy0:fy1:4, fl_x0:sx0:4]), cv2.COLOR_RGB2HSV)
                fl_m = cv2.inRange(fl_hsv, (88, 68, 150), (105, 255, 255)) | cv2.inRange(
                    fl_hsv, (106, 75, 212), (115, 255, 255)
                )
                flank_match += cv2.countNonZero(fl_m)
                flank_total += fl_m.size
            if fr_x1 - sx1 >= 12 and fy1 - fy0 >= 12:
                fr_hsv = cv2.cvtColor(np.ascontiguousarray(rgb[fy0:fy1:4, sx1:fr_x1:4]), cv2.COLOR_RGB2HSV)
                fr_m = cv2.inRange(fr_hsv, (88, 68, 150), (105, 255, 255)) | cv2.inRange(
                    fr_hsv, (106, 75, 212), (115, 255, 255)
                )
                flank_match += cv2.countNonZero(fr_m)
                flank_total += fr_m.size
            if flank_total > 0 and flank_match >= 0.45 * flank_total:
                continue

            # White / bright label glyphs ("Back" / "Назад") anywhere inside the detected cyan pill interior
            iy0 = y + max(2, h // 7)
            iy1 = y + h - max(2, h // 7)
            ix0 = x + max(4, w // 9)
            ix1 = x + w - max(4, w // 9)
            if iy1 <= iy0 or ix1 <= ix0:
                continue
            interior = hsv2[iy0:iy1, ix0:ix1]
            wh_m = cv2.inRange(interior, (0, 0, 198), (180, 78, 255))
            wh_cnt = cv2.countNonZero(wh_m)
            if wh_cnt < max(14, int(0.028 * wh_m.size)):
                continue
            wh_cols = np.flatnonzero(wh_m.any(axis=0))
            if wh_cols.size >= 8 and int(wh_cols[-1] - wh_cols[0] + 1) >= 12:
                return True
        return False

    def _detect_unit_popup(self, rgb: np.ndarray) -> bool:
        uhp_rgb = self._slice(rgb, self._r_unit_hp)
        uhp_px = uhp_rgb.shape[0] * uhp_rgb.shape[1]
        if uhp_px == 0:
            return False
        # Mathematical superset pre-filter: cyan HP (H in 85..114, V>=145 => B>=120) or red HP (V>=130 => R>=130)
        if int(np.count_nonzero((uhp_rgb[:, :, 2] >= 118) | (uhp_rgb[:, :, 0] >= 130))) < int(0.35 * uhp_px):
            return False
        hp_hsv = cv2.cvtColor(uhp_rgb, cv2.COLOR_RGB2HSV)
        hp_m = cv2.inRange(hp_hsv, (85, 115, 145), (114, 255, 255))
        is_cyan_hp = cv2.countNonZero(hp_m) >= 0.35 * uhp_px
        is_red_hp = False
        if not is_cyan_hp:
            red_m = cv2.inRange(hp_hsv, (0, 115, 130), (12, 255, 255)) | cv2.inRange(
                hp_hsv, (168, 115, 130), (180, 255, 255)
            )
            is_red_hp = cv2.countNonZero(red_m) >= 0.45 * uhp_px
            if not is_red_hp:
                return False
        hdr_rgb = self._slice(rgb, self._r_unit_hdr)[::3, ::3]
        hdr_dark_cnt = float(np.count_nonzero(hdr_rgb.max(axis=2) <= 100))
        hdr_size = float(hdr_rgb.shape[0] * hdr_rgb.shape[1])
        if hdr_dark_cnt < 0.35 * hdr_size:
            return False

        # Uniform dark-grey stats panel excludes battlefield grass/troops (e.g. X-Bow)
        panel_hsv = cv2.cvtColor(
            np.ascontiguousarray(self._slice(rgb, self._r_unit_panel)[::2, ::2]), cv2.COLOR_RGB2HSV
        )
        panel_dg = cv2.inRange(panel_hsv, (0, 0, 30), (180, 65, 115))
        panel_dg_cnt = np.count_nonzero(panel_dg)
        if panel_dg_cnt < 0.30 * panel_dg.size:
            return False
        if is_red_hp and hdr_dark_cnt >= 0.55 * hdr_size and panel_dg_cnt >= 0.45 * panel_dg.size:
            return True

        # Tight sell button check: bright green H in [48, 76] inside 1-btn (1..5 description lines)
        # or 2-btn equipped rect, OR grey disabled sell button inside 1-btn rect (building popup).
        s1_hsv = cv2.cvtColor(
            np.ascontiguousarray(self._slice(rgb, self._r_unit_sell_1btn)[::2, ::2]), cv2.COLOR_RGB2HSV
        )
        s1_green = np.count_nonzero(cv2.inRange(s1_hsv, (48, 120, 120), (76, 255, 255)))
        if s1_green >= 0.30 * s1_hsv[:, :, 0].size:
            return True
        s1_grey = np.count_nonzero(cv2.inRange(s1_hsv, (0, 0, 80), (180, 35, 185)))
        if s1_grey >= 0.35 * s1_hsv[:, :, 0].size:
            return True
        s2_hsv = cv2.cvtColor(
            np.ascontiguousarray(self._slice(rgb, self._r_unit_sell_2btn)[::2, ::2]), cv2.COLOR_RGB2HSV
        )
        s2_green = np.count_nonzero(cv2.inRange(s2_hsv, (48, 120, 120), (76, 255, 255)))
        if s2_green >= 0.30 * s2_hsv[:, :, 0].size:
            return True

        # Variable-height 1-button popups (1..3-line Golden Knight/Firecracker y~392..491, 5-line y~510..585)
        sx0, sy0, sx1, sy1 = self._r_unit_sell_search
        sr_hsv = cv2.cvtColor(np.ascontiguousarray(rgb[sy0:sy1:2, sx0:sx1:2]), cv2.COLOR_RGB2HSV)
        bx0 = max(0, (368 - sx0) // 2)
        bx1 = min(sr_hsv.shape[1], (511 - sx0) // 2)
        fx0 = max(0, (522 - sx0) // 2)
        fx1 = min(sr_hsv.shape[1], (574 - sx0) // 2)
        if bx1 > bx0 and fx1 > fx0:
            for y_band in (392, 416, 440, 460, 510, 540):
                by0 = max(0, (y_band - sy0) // 2)
                by1 = min(sr_hsv.shape[0], (y_band + 50 - sy0) // 2)
                fy0 = max(0, (y_band + 8 - sy0) // 2)
                fy1 = min(sr_hsv.shape[0], (y_band + 42 - sy0) // 2)
                if by1 - by0 < 12 or fy1 - fy0 < 8:
                    continue
                flank = sr_hsv[fy0:fy1, fx0:fx1]
                flank_dg = np.count_nonzero(cv2.inRange(flank, (0, 0, 28), (180, 130, 125)))
                if flank_dg < 0.55 * flank[:, :, 0].size:
                    continue
                btn = sr_hsv[by0:by1, bx0:bx1]
                btn_green = np.count_nonzero(cv2.inRange(btn, (50, 130, 125), (76, 255, 255)))
                if btn_green >= 0.30 * btn[:, :, 0].size:
                    return True
        return False

    def _detect_quest_open(self, rgb: np.ndarray) -> bool:
        qx_hsv = cv2.cvtColor(self._slice(rgb, self._r_quest_close), cv2.COLOR_RGB2HSV)
        r1 = cv2.inRange(qx_hsv, (0, 135, 135), (8, 255, 255))
        r2 = cv2.inRange(qx_hsv, (172, 135, 135), (180, 255, 255))
        npx = qx_hsv.shape[0] * qx_hsv.shape[1]
        if (np.count_nonzero(r1) + np.count_nonzero(r2)) < 0.070 * npx:
            return False
        w_m = cv2.inRange(qx_hsv, (0, 0, 215), (180, 55, 255))
        if np.count_nonzero(w_m) < 0.025 * npx:
            return False
        # The home screen's red "New Event!" banner sits where the quest close box is.
        if is_main_menu_frame(rgb):
            return False
        # Loading artwork can mimic the red close box. Its solid blue progress
        # bar extends well above the thin line at the bottom of the match HUD.
        strip = rgb[1066:1087:2, 10:198:2]
        if (strip.size and np.mean(strip[:, :, 2].astype(np.int16) - strip[:, :, 0] > 110) > 0.9
                and strip.std(axis=1).mean() < 5):
            return False
        # Confirm both horizontal quest cards (Tier 1 blue / Tier 2 gold / Tier 3 purple / flash)
        cards_ready = True
        for rect in self._r_quest_cards:
            card_hsv = cv2.cvtColor(np.ascontiguousarray(self._slice(rgb, rect)[::4, ::4]), cv2.COLOR_RGB2HSV)
            sat_ratio = float(np.count_nonzero(card_hsv[:, :, 1] >= 80)) / float(card_hsv[:, :, 1].size)
            flash_ratio = float(np.count_nonzero(card_hsv[:, :, 2] >= 230)) / float(card_hsv[:, :, 2].size)
            if sat_ratio < 0.25 and flash_ratio < 0.25:
                cards_ready = False
                break
        if cards_ready:
            return True
        # Catch semi-transparent fade-in frames where modal backdrop + red X are already open
        mx0, my0, mx1, _ = self._r_quest_modal
        hdr_strip = rgb[my0 + 3 : min(CLIENT_HEIGHT, my0 + 21), mx0 + 20 : max(mx0 + 21, mx1 - 45)]
        if hdr_strip.size == 0 or _rgb_scalar_std(hdr_strip) > 18.0:
            return False
        hdr_hsv = cv2.cvtColor(np.ascontiguousarray(hdr_strip[::2, ::2]), cv2.COLOR_RGB2HSV)
        v_mean = float(hdr_hsv[:, :, 2].mean())
        s_mean = float(hdr_hsv[:, :, 1].mean())
        return bool(40.0 <= v_mean <= 122.0 and s_mean <= 65.0)

    def _detect_quest_fading_in(self, rgb: np.ndarray) -> bool:
        """Detect translucent quest modal fade-in (low local contrast) or white opening flash (V > 230)."""
        for idx in range(2):
            ic = self._slice(rgb, self._r_quest_icons[idx])[::2, ::2]
            if ic.size > 0:
                v_flash = float(np.count_nonzero(ic.max(axis=2) > 230)) / float(ic.shape[0] * ic.shape[1])
                if v_flash >= 0.43:
                    return True
            card_sub = self._slice(rgb, self._r_quest_cards[idx])[::4, ::4]
            if card_sub.size == 0 or _rgb_scalar_std(card_sub) < 50.0:
                return True
            desc = self._slice(rgb, self._r_quest_descs[idx])[::2, ::2]
            if desc.size == 0:
                return True
            dv = desc.max(axis=2)
            dv_sorted = np.sort(dv.ravel())
            if float(dv_sorted[int(0.98 * (dv_sorted.size - 1))]) < 228.0:
                return True
            ds = dv.astype(np.int16) - desc.min(axis=2).astype(np.int16)
            wh_ratio = float(np.count_nonzero((dv >= 220) & (ds <= 55))) / float(dv.size)
            if wh_ratio < 0.025:
                return True
        return False

    def _ocr_quest_title(self, title_rgb: np.ndarray) -> tuple[str, str | None, float]:
        """OCR quest title using calibrated Supercell-font glyphs + synthetic OpenCV font fallback."""
        boxes = _segment_quest_title_boxes(title_rgb)
        if len(boxes) < 3:
            return "", None, 0.0
        feats = _extract_glyph_features_batch([b[4] for b in boxes])
        sims = feats @ self._quest_char_vecs_T
        chars: list[str] = []
        for i, best_idx in enumerate(sims.argmax(axis=1).tolist()):
            if float(sims[i, best_idx]) >= 0.42:
                chars.append(self._quest_char_chars[best_idx])
        raw_str = "".join(chars)
        matched_id, score = _fuzzy_match_quest_title(raw_str)
        return raw_str, matched_id, score

    def _read_quest_line1_star(self, desc_rgb: np.ndarray, dhsv: np.ndarray | None = None) -> int | None:
        """Extract star tier (1/2/3) from line 1 of a quest description ROI."""
        if desc_rgb.size == 0:
            return None
        if dhsv is None:
            line1_rgb = desc_rgb[: min(26, desc_rgb.shape[0])]
            dhsv = cv2.cvtColor(line1_rgb, cv2.COLOR_RGB2HSV)
        else:
            dhsv = dhsv[: min(26, dhsv.shape[0])]
        line1_mask = ((dhsv[:, :, 2] > 185) & (dhsv[:, :, 1] < 95)).astype(np.uint8)
        n_comp, _, stats, _ = cv2.connectedComponentsWithStats(line1_mask, connectivity=8)
        line1_boxes: list[tuple[int, int, int, int, np.ndarray]] = []
        for idx in range(1, n_comp):
            x, y, w, h, area = stats[idx]
            if h >= 5 and w >= 2 and area >= 6:
                x0, y0, x1, y1 = int(x), int(y), int(x + w), int(y + h)
                line1_boxes.append((x0, y0, x1, y1, (line1_mask[y0:y1, x0:x1] > 0).astype(np.float32)))
        line1_boxes.sort(key=lambda b: b[0])
        if not line1_boxes:
            return None

        q_feats = _extract_glyph_features_batch([b[4] for b in line1_boxes])
        q_sims = q_feats @ self._quest_char_vecs_T
        l1_chars: list[str] = []
        l1_sims: list[float] = []
        for i, bi in enumerate(q_sims.argmax(axis=1).tolist()):
            sim_val = float(q_sims[i, bi])
            l1_sims.append(sim_val)
            l1_chars.append(self._quest_char_chars[bi] if sim_val >= 0.42 else "?")
        l1_text = "".join(l1_chars).lower()
        for tier_ch, tier_val in (("3", 3), ("2", 2), ("1", 1)):
            if f"{tier_ch}star" in l1_text or f"{tier_ch}str" in l1_text or f"{tier_ch}st" in l1_text:
                return tier_val

        # Secondary digit check around expected star-digit x-positions using quest_char_vecs & digit_vecs
        cand_indices = [
            i for i, b in enumerate(line1_boxes)
            if (15 <= b[0] <= 62)
            and (b[3] - b[1]) >= 8
            and not (l1_chars[i].lower() in ("s", "t") and l1_sims[i] >= 0.65)
            and (
                (42 <= b[0] <= 62) or (i + 1 < len(l1_chars) and l1_chars[i + 1].lower() in ("s", "t"))
            )
        ]
        if cand_indices:
            for i in cand_indices:
                b = line1_boxes[i]
                bw = b[2] - b[0]
                bh = b[3] - b[1]
                if (
                    bw <= 5
                    and bh >= 8
                    and float(b[4].mean()) >= 0.80
                    and i + 1 < len(l1_chars)
                    and l1_chars[i + 1].lower() in ("s", "t")
                ):
                    return 1
            c_feats = q_feats[cand_indices]
            best_d_score = -1.0
            best_d_ch: str | None = None
            if self._quest_star_mask.any():
                qs = np.where(self._quest_star_mask[None, :], c_feats @ self._quest_char_vecs_T, -2.0)
                for i, bi in enumerate(qs.argmax(axis=1).tolist()):
                    sc = float(qs[i, bi])
                    if sc > best_d_score:
                        best_d_score = sc
                        best_d_ch = self._quest_char_chars[bi]
            d_vecs_T = self._allowed_digit_vecs_T.get("123")
            if d_vecs_T is not None:
                d_chars = self._allowed_digit_chars["123"]
                ds = c_feats @ d_vecs_T
                for i, bi in enumerate(ds.argmax(axis=1).tolist()):
                    sc = float(ds[i, bi])
                    if sc > best_d_score:
                        best_d_score = sc
                        best_d_ch = d_chars[bi]
            if best_d_ch in ("1", "2", "3") and best_d_score >= 0.45:
                return int(best_d_ch)
        return None

    def _read_quest_desc_keywords(self, desc_rgb: np.ndarray, dhsv: np.ndarray | None = None) -> str | None:
        """Full-description keyword OCR fallback when title, icon, and portrait are all unknown."""
        if desc_rgb.size == 0:
            return None
        if dhsv is None:
            dhsv = cv2.cvtColor(desc_rgb, cv2.COLOR_RGB2HSV)
        desc_mask = (
            ((dhsv[:, :, 2] > 190) & (dhsv[:, :, 1] < 95))
            | ((dhsv[:, :, 0] >= 15) & (dhsv[:, :, 0] <= 38) & (dhsv[:, :, 1] > 110) & (dhsv[:, :, 2] > 190))
        ).astype(np.uint8)
        nc2, _, st2, _ = cv2.connectedComponentsWithStats(desc_mask, connectivity=8)
        d_boxes: list[tuple[int, int, int, int, np.ndarray]] = []
        for idx in range(1, nc2):
            x, y, w, h, area = st2[idx]
            if 7 <= h <= 16 and 2 <= w <= 22 and area >= 8:
                x0, y0, x1, y1 = int(x), int(y), int(x + w), int(y + h)
                d_boxes.append((x0, y0, x1, y1, (desc_mask[y0:y1, x0:x1] > 0).astype(np.float32)))
        d_boxes.sort(key=lambda b: (b[1] // 14, b[0]))

        if 4 <= len(d_boxes) <= 64:
            df = _extract_glyph_features_batch([b[4] for b in d_boxes])
            ds = df @ self._quest_char_vecs_T
            d_chars = []
            for i, bi in enumerate(ds.argmax(axis=1).tolist()):
                if float(ds[i, bi]) >= 0.42:
                    d_chars.append(self._quest_char_chars[bi])
            d_norm = _normalize_alnum("".join(d_chars))
            if "6elixir" in d_norm or "gain6" in d_norm:
                return "extra_elixir"
            if "2elixir" in d_norm or "eachround" in d_norm:
                return "steady_income"
            if "dummy" in d_norm:
                return "trait_dummy"
            if "lance" in d_norm:
                return "legendary_lance"
            # "Equipped troop gains <Trait> Trait": any trait emblem, whatever its title.
            if "trait" in d_norm or "gains" in d_norm:
                best_trait, best_score = None, 0.0
                for trait in _EMBLEM_TRAITS:
                    for probe in (f"gains{trait}trait", f"{trait}trait"):
                        if probe in d_norm:
                            return f"{trait}_emblem"
                    tail = d_norm[d_norm.find("gains") + 5:] if "gains" in d_norm else d_norm
                    score = difflib.SequenceMatcher(None, tail[: len(trait) + 5], trait + "trait").ratio()
                    if score > best_score:
                        best_trait, best_score = trait, score
                if best_trait is not None and best_score >= 0.75:
                    return f"{best_trait}_emblem"
        return None

    def _read_quest_desc_hints(self, desc_rgb: np.ndarray) -> tuple[int | None, str | None]:
        """Extract star tier (1/2/3) and keyword fallback hints from quest description ROI."""
        if desc_rgb.size == 0:
            return None, None
        dhsv = cv2.cvtColor(np.ascontiguousarray(desc_rgb), cv2.COLOR_RGB2HSV)
        star_tier = self._read_quest_line1_star(desc_rgb, dhsv=dhsv)
        kw_id = self._read_quest_desc_keywords(desc_rgb, dhsv=dhsv)
        return star_tier, kw_id

    @staticmethod
    def _split_recruit_quest_id(qid: str | None) -> tuple[str | None, int | None]:
        if not qid:
            return None, None
        if qid in TROOPS:
            return qid, None
        for s in (1, 2, 3):
            suffix = f"_{s}star"
            if qid.endswith(suffix):
                base = qid[: -len(suffix)]
                if base in TROOPS:
                    return base, s
        return None, None

    def _read_quests(self, rgb: np.ndarray) -> tuple[QuestOption, QuestOption]:
        q_state = (self._quest_vecs.shape[0], self._troop_vecs.shape[0], id(self._quest_vecs))
        if self._cached_quest_state != q_state:
            self._quest_combined_ids = self._quest_ids + self._troop_ids
            if self._quest_vecs.shape[0] > 0 and self._troop_vecs.shape[0] > 0:
                combined_vecs = np.vstack([self._quest_vecs, self._troop_vecs])
            elif self._quest_vecs.shape[0] > 0:
                combined_vecs = self._quest_vecs
            else:
                combined_vecs = self._troop_vecs
            self._quest_combined_vecs_T = combined_vecs.T
            self._cached_quest_state = q_state
        combined_ids = self._quest_combined_ids
        combined_vecs_T = self._quest_combined_vecs_T

        icon_patches = [self._slice(rgb, rect) for rect in self._r_quest_icons]
        flash_flags = [
            float(np.count_nonzero(p[::2, ::2].max(axis=2) > 235)) / float((p[::2, ::2].shape[0]) * (p[::2, ::2].shape[1])) >= 0.45
            if p.size
            else False
            for p in icon_patches
        ]

        icon_feats = _extract_patch_features_batch(icon_patches) if combined_vecs_T.shape[1] > 0 else None
        icon_sims = icon_feats @ combined_vecs_T if icon_feats is not None else None

        icon_res: list[tuple[str, float]] = [("unknown_quest", 0.0), ("unknown_quest", 0.0)]
        for idx in range(2):
            if not flash_flags[idx] and icon_sims is not None:
                icon_res[idx] = _best_per_id(
                    icon_sims[idx],
                    combined_ids,
                    threshold=0.58,
                    margin_threshold=0.07,
                    fallback_id="unknown_quest",
                )

        # Stage 1: run lightweight title OCR + line-1 star-tier check BEFORE heavy 5-pt cross portraits
        title_res: list[tuple[str, str | None, float]] = [("", None, 0.0), ("", None, 0.0)]
        star_tiers: list[int | None] = [None, None]
        need_portrait: list[int] = []
        for idx in range(2):
            is_flashed = flash_flags[idx]
            icon_qid, icon_conf = icon_res[idx]
            icon_base_troop, _ = self._split_recruit_quest_id(icon_qid)
            if (not is_flashed) and icon_qid != "unknown_quest" and icon_conf >= 0.85:
                if icon_base_troop is None:
                    continue
                star_tiers[idx] = self._read_quest_line1_star(self._slice(rgb, self._r_quest_descs[idx]))
                continue
            raw_title, title_id, title_score = self._ocr_quest_title(self._slice(rgb, self._r_quest_titles[idx]))
            title_res[idx] = (raw_title, title_id, title_score)
            title_base_troop, _ = self._split_recruit_quest_id(title_id)
            need_star = (
                (icon_base_troop is not None)
                or (title_base_troop is not None)
                or (title_id is None or title_score < 0.78)
            )
            if need_star:
                star_tiers[idx] = self._read_quest_line1_star(self._slice(rgb, self._r_quest_descs[idx]))
            if (
                (not is_flashed)
                and self._troop_vecs.shape[0] > 0
                and not (icon_qid != "unknown_quest" and icon_conf >= 0.82)
                and not (title_id is not None and title_score >= 0.78)
            ):
                need_portrait.append(idx)

        portrait_res: list[tuple[str, float]] = [("unknown", 0.0), ("unknown", 0.0)]
        if need_portrait:
            cross_offsets = ((0, 0), (-4, 0), (4, 0), (0, -4), (0, 4))
            p_patches: list[np.ndarray] = []
            for idx in need_portrait:
                px0, py0, px1, py1 = self._r_quest_recruit_portraits[idx]
                for dx, dy in cross_offsets:
                    sx0 = max(0, min(CLIENT_WIDTH - 1, px0 + dx))
                    sy0 = max(0, min(CLIENT_HEIGHT - 1, py0 + dy))
                    sx1 = max(sx0 + 1, min(CLIENT_WIDTH, px1 + dx))
                    sy1 = max(sy0 + 1, min(CLIENT_HEIGHT, py1 + dy))
                    p_patches.append(rgb[sy0:sy1, sx0:sx1])
            p_feats = _extract_patch_features_batch(p_patches)
            p_sims = p_feats @ self._troop_vecs_T
            for k, idx in enumerate(need_portrait):
                slot_sims = p_sims[k * 5 : (k + 1) * 5].max(axis=0)
                portrait_res[idx] = _best_per_id_grouped(
                    slot_sims,
                    self._troop_unique_ids,
                    self._troop_starts,
                    threshold=0.60,
                    margin_threshold=0.07,
                    fallback_id="unknown",
                )

        options: list[QuestOption] = []
        for idx in range(2):
            is_flashed = flash_flags[idx]
            icon_qid, icon_conf = icon_res[idx]
            icon_base_troop, _ = self._split_recruit_quest_id(icon_qid)

            if (not is_flashed) and icon_qid != "unknown_quest" and icon_conf >= 0.85 and icon_base_troop is None:
                rid = icon_qid if icon_qid in QUEST_REWARDS else "unknown_quest"
                options.append(QuestOption(index=idx, reward_id=rid, raw_label=QUEST_REWARDS[rid].name, confidence=float(icon_conf)))
                continue

            raw_title, title_id, title_score = title_res[idx]
            star_tier = star_tiers[idx]

            def _apply_star(qid: str) -> str:
                base_troop, template_star = self._split_recruit_quest_id(qid)
                if base_troop is None:
                    return qid
                if star_tier in (1, 2, 3):
                    return base_troop if star_tier == 1 else f"{base_troop}_{star_tier}star"
                if template_star in (2, 3):
                    return f"{base_troop}_{template_star}star"
                return base_troop

            if is_flashed:
                if title_id is not None and title_score >= 0.80 and title_id in QUEST_REWARDS:
                    rid = _apply_star(title_id)
                    conf = title_score
                else:
                    rid = "unknown_quest"
                    conf = 0.0
                if rid not in QUEST_REWARDS:
                    rid = "unknown_quest"
                options.append(QuestOption(index=idx, reward_id=rid, raw_label=QUEST_REWARDS[rid].name, confidence=conf))
                continue

            portrait_tid, portrait_conf = portrait_res[idx]

            rid = "unknown_quest"
            conf = max(icon_conf, title_score, portrait_conf)

            # High-confidence calibrated icon match takes priority (applying line-1 star tier for recruits)
            if icon_qid != "unknown_quest" and icon_conf >= 0.82:
                rid = _apply_star(icon_qid)
                conf = icon_conf
            elif title_id is not None and title_score >= 0.72:
                rid = _apply_star(title_id)
                conf = title_score
            elif portrait_tid != "unknown" and portrait_conf >= 0.62:
                rid = _apply_star(portrait_tid)
                conf = portrait_conf
            elif icon_qid != "unknown_quest" and icon_conf >= 0.58:
                rid = _apply_star(icon_qid)
                conf = icon_conf
            else:
                desc_kw_id = self._read_quest_desc_keywords(self._slice(rgb, self._r_quest_descs[idx]))
                if desc_kw_id is not None:
                    rid = desc_kw_id
                    conf = 0.65
                elif title_id is not None and title_score >= 0.62:
                    rid = _apply_star(title_id)
                    conf = title_score

            if rid not in QUEST_REWARDS:
                rid = "unknown_quest"

            # The locked card looks identical for all tiers. Gold stars and a purple
            # banner identify Hidden Recruit even when the title OCR reads "Random".
            if rid in ("random_recruit", "hidden_recruit"):
                title = cv2.cvtColor(self._slice(rgb, self._r_quest_titles[idx]), cv2.COLOR_RGB2HSV)
                stars = cv2.cvtColor(icon_patches[idx][-32:, 17:-17], cv2.COLOR_RGB2HSV)
                purple = cv2.inRange(title, (126, 48, 85), (169, 255, 255))
                gold = cv2.inRange(stars, (14, 85, 145), (35, 255, 255))
                if cv2.countNonZero(purple) > 0.18 * purple.size and cv2.countNonZero(gold) > 0.10 * gold.size:
                    rid = "hidden_recruit"
                    conf = max(conf, 0.85)
            label = QUEST_REWARDS[rid].name
            if raw_title and rid == "unknown_quest":
                label = raw_title
            options.append(QuestOption(index=idx, reward_id=rid, raw_label=label, confidence=float(conf)))

        return (options[0], options[1])

    def _read_opponents(
        self, top_bar_rgb: np.ndarray, top_bar_hsv: np.ndarray
    ) -> tuple[tuple[OpponentSlotReading, ...], int | None]:
        """Fast (<1ms) reader for the 4-player top HUD bar (self, next opponent, HP/skulls, popups)."""
        if top_bar_rgb.shape[0] < 110 or top_bar_rgb.shape[1] < 160:
            return (), None
        slot_w = top_bar_rgb.shape[1] // OPPONENT_BAR_SIZE
        if slot_w < 40:
            return (), None

        # Guard against non-HUD full-screen splash banners where nameplate strip y=96..114 is very bright
        if float(top_bar_hsv[96:114:2, ::4, 2].mean()) > 155.0:
            return (), None

        glow_cyan = cv2.inRange(top_bar_hsv[12:76:2, :], (88, 100, 110), (112, 255, 255))
        bar_cyan = cv2.inRange(top_bar_hsv[86:96, :], (88, 120, 130), (112, 255, 255))
        plate_cyan = cv2.inRange(top_bar_hsv[97:115:2, :], (82, 85, 85), (112, 255, 255))
        pink_m = cv2.inRange(top_bar_hsv[10:76:2, :], (148, 105, 110), (180, 255, 255)) | cv2.inRange(
            top_bar_hsv[10:76:2, :], (0, 125, 115), (9, 255, 255)
        )
        hp_bar_m = cv2.inRange(top_bar_hsv[85:96, :], (0, 105, 110), (180, 255, 255))

        self_slot = -1
        best_self_score = 0.0
        for s in range(OPPONENT_BAR_SIZE):
            x0 = s * slot_w
            gm = glow_cyan[:, x0 + 8 : x0 + slot_w - 8 : 2]
            g_sc = float(np.count_nonzero(gm)) / float(gm.size) if gm.size else 0.0
            bm = bar_cyan[:, x0 + 4 : x0 + int(slot_w * 0.78)]
            b_sc = float(cv2.countNonZero(bm)) / float(bm.size) if bm.size else 0.0
            pm = plate_cyan[:, x0 + 16 : x0 + slot_w - 16 : 2]
            p_sc = float(np.count_nonzero(pm)) / float(pm.size) if pm.size else 0.0
            sc = g_sc + b_sc + 1.5 * p_sc
            if sc > best_self_score:
                best_self_score = sc
                self_slot = s
        if best_self_score < 0.18:
            self_slot = -1

        up_wh_full = cv2.inRange(top_bar_rgb[16:38, :], (220, 220, 220), (255, 255, 255))
        slot_data: list[tuple[bool, bool, float, float, float]] = []
        valid_hud_slots = 0
        for s in range(OPPONENT_BAR_SIZE):
            x0 = s * slot_w
            is_self = s == self_slot
            w_left = pink_m[:, x0 + 4 : x0 + 36]
            w_right = pink_m[:, x0 + slot_w - 36 : x0 + slot_w - 4]
            wing_px = w_left.size + w_right.size
            wing_pink = (
                float(cv2.countNonZero(w_left) + cv2.countNonZero(w_right)) / float(wing_px)
                if wing_px
                else 0.0
            )
            p_full = pink_m[:, x0 + 6 : x0 + slot_w - 6 : 2]
            full_pink = float(np.count_nonzero(p_full)) / float(p_full.size) if p_full.size else 0.0
            is_next = bool((not is_self) and (wing_pink >= 0.24 or full_pink >= 0.18))

            hb = hp_bar_m[:, x0 + 5 : x0 + min(slot_w - 10, 112)]
            hb_ratio = float(cv2.countNonZero(hb)) / float(hb.size) if hb.size else 0.0

            up_sub = up_wh_full[:, x0 + 50 : x0 + min(slot_w, 102)]
            up_wh = float(cv2.countNonZero(up_sub)) / float(up_sub.size) if up_sub.size else 0.0

            if hb_ratio < 0.09:
                sk_box = top_bar_rgb[51:76, x0 + 60 : x0 + min(slot_w, 92)]
                sk_min = sk_box.min(axis=2)
                sk_wh = float(
                    np.count_nonzero(
                        (sk_min >= 205) & ((sk_box.max(axis=2).astype(np.int16) - sk_min.astype(np.int16)) <= 45)
                    )
                ) / float(sk_box.shape[0] * sk_box.shape[1])
            else:
                sk_wh = 0.0

            if is_self or is_next or hb_ratio >= 0.09 or (sk_wh >= 0.155 and up_wh < 0.25):
                valid_hud_slots += 1
            slot_data.append((is_self, is_next, hb_ratio, up_wh, sk_wh))

        if self_slot < 0 and valid_hud_slots < 2:
            return (), None

        has_hp_bank = self._hp_digit_vecs.shape[0] > 0
        slot_hp_boxes: list[list[tuple[int, int, int, int, np.ndarray]]] = [[] for _ in range(OPPONENT_BAR_SIZE)]
        slot_thin_boxes: list[list[tuple[int, int, int, int, np.ndarray]]] = [[] for _ in range(OPPONENT_BAR_SIZE)]
        slot_hp_hsvs: list[np.ndarray | None] = [None] * OPPONENT_BAR_SIZE
        all_hp_masks: list[np.ndarray] = []
        slot_hp_ranges: list[tuple[int, int]] = [(0, 0)] * OPPONENT_BAR_SIZE
        hp_strip_hsv = top_bar_hsv[75:97, :]
        full_hp_mask = cv2.inRange(hp_strip_hsv, (0, 0, 190), (180, 75, 255))
        strip_mask = np.zeros_like(full_hp_mask)
        active_slot_hx: list[tuple[int, int, int]] = []
        for s in range(OPPONENT_BAR_SIZE):
            _, _, hb_ratio, up_wh, sk_wh = slot_data[s]
            if sk_wh >= 0.155 and up_wh < 0.25 and hb_ratio < 0.08:
                continue
            x0 = s * slot_w
            hx0 = x0 + int(slot_w * 0.70)
            hx1 = min(top_bar_rgb.shape[1], x0 + slot_w + 16)
            slot_hp_hsvs[s] = hp_strip_hsv[:, hx0:hx1]
            strip_mask[:, hx0:hx1] = full_hp_mask[:, hx0:hx1]
            active_slot_hx.append((s, hx0, hx1))

        if active_slot_hx and cv2.countNonZero(strip_mask) >= 9:
            n_comp_hp, _, stats_hp, _ = cv2.connectedComponentsWithStats(
                strip_mask, connectivity=8, ltype=cv2.CV_16U
            )
            for idx_hp in range(1, n_comp_hp):
                gx, gy, gw, gh, garea = stats_hp[idx_hp]
                if gh >= 7 and 5 <= gy <= 14 and (gy + gh) >= 14:
                    if gw >= 2 and garea >= 9:
                        target_lists = slot_hp_boxes
                    elif 1 <= gw <= 2 and garea >= 6:
                        target_lists = slot_thin_boxes
                    else:
                        continue
                    ix0 = int(gx)
                    iy0 = int(gy)
                    ix1 = int(gx + gw)
                    iy1 = int(gy + gh)
                    for s_idx, hx0, hx1 in active_slot_hx:
                        if hx0 <= ix0 < hx1:
                            target_lists[s_idx].append(
                                (ix0 - hx0, iy0, ix1 - hx0, iy1, strip_mask[iy0:iy1, ix0:ix1])
                            )
                            break
            for s_idx, _, _ in active_slot_hx:
                hp_boxes = slot_hp_boxes[s_idx]
                thin_boxes = slot_thin_boxes[s_idx]
                if thin_boxes and hp_boxes:
                    wide_boxes = [wb for wb in hp_boxes if (wb[2] - wb[0]) >= 4]
                    if wide_boxes:
                        for tb in thin_boxes:
                            if any(
                                -1 <= (wb[0] - tb[2]) <= 5 and abs(wb[1] - tb[1]) <= 3
                                for wb in wide_boxes
                            ):
                                hp_boxes.append(tb)
                if len(hp_boxes) > 1:
                    hp_boxes.sort(key=lambda b: b[0])
                if hp_boxes and has_hp_bank:
                    start = len(all_hp_masks)
                    for b in hp_boxes:
                        all_hp_masks.append(b[4])
                    slot_hp_ranges[s_idx] = (start, len(all_hp_masks))

        all_hp_sims = (
            _extract_glyph_features_batch(all_hp_masks) @ self._hp_digit_vecs_T
            if all_hp_masks and has_hp_bank
            else None
        )

        readings: list[OpponentSlotReading] = []
        self_hp: int | None = None
        for s in range(OPPONENT_BAR_SIZE):
            x0 = s * slot_w
            is_self, is_next, hb_ratio, up_wh, sk_wh = slot_data[s]
            hp: int | None = None
            hp_boxes = slot_hp_boxes[s]
            hp_hsv = slot_hp_hsvs[s]
            if hp_boxes and all_hp_sims is not None:
                r0, r1 = slot_hp_ranges[s]
                sims = all_hp_sims[r0:r1]
                matched: list[tuple[str | None, float]] = []
                for i, bi in enumerate(sims.argmax(axis=1).tolist()):
                    sim = float(sims[i, bi])
                    ch = self._hp_digit_chars[bi]
                    bw = hp_boxes[i][2] - hp_boxes[i][0]
                    if ch == "1" and bw >= 5 and sim < 0.70:
                        matched.append((None, sim))
                    elif sim >= 0.55:
                        matched.append((ch, sim))
                    else:
                        matched.append((None, sim))

                # Recover narrow solid/high-fill '1' strokes whose uniform masks Z-normalize poorly
                for i in range(len(hp_boxes) - 1):
                    if matched[i][0] is None and matched[i + 1][0] is not None:
                        b = hp_boxes[i]
                        bn = hp_boxes[i + 1]
                        bw = b[2] - b[0]
                        bh = b[3] - b[1]
                        dx = bn[0] - b[2]
                        dy = abs(bn[1] - b[1])
                        fill = float(cv2.countNonZero(b[4])) / float(bw * bh) if (bw > 0 and bh > 0) else 0.0
                        if (
                            1 <= bw <= 4
                            and bh >= 7
                            and -1 <= dx <= 6
                            and dy <= 3
                            and (
                                matched[i + 1][0] == "0"
                                or (bw <= 3 and (int(b[4].min()) > 0 or fill >= 0.70))
                            )
                        ):
                            matched[i] = ("1", 1.0)
                # Right-neighbor '1' recovery for '11' (guarded by width >= 2 and long bar)
                if hb_ratio >= 0.30:
                    for i in range(len(hp_boxes) - 1):
                        if matched[i][0] == "1" and matched[i + 1][0] is None:
                            bl = hp_boxes[i]
                            br = hp_boxes[i + 1]
                            bw_r = br[2] - br[0]
                            bh_r = br[3] - br[1]
                            dx_r = br[0] - bl[2]
                            dy_r = abs(br[1] - bl[1])
                            fill_r = (
                                float(cv2.countNonZero(br[4])) / float(bw_r * bh_r)
                                if (bw_r > 0 and bh_r > 0)
                                else 0.0
                            )
                            if (
                                2 <= bw_r <= 3
                                and bh_r >= 7
                                and -1 <= dx_r <= 5
                                and dy_r <= 3
                                and fill_r >= 0.70
                            ):
                                matched[i + 1] = ("1", 1.0)

                digits = [ch for ch, _ in matched if ch is not None]
                if digits:
                    try:
                        val = int("".join(digits))
                    except ValueError:
                        val = -1
                    if 0 <= val <= 20:
                        hp = val
            raw_hp1 = hp
            # A lone '1' beside a long bar is a clipped '10'/'11' (bar ratio >= 0.36 at 10 HP). The
            # self slot's cyan glow lifts a real 1 HP bar to 0.18-0.21 (recordings: 1 HP
            # rejected for a whole round, the bot kept playing as if it had 3).
            if hp == 1 and hb_ratio >= 0.30:
                hp = None
            if hp == 1 and len(hp_boxes) == 1 and hp_hsv is not None:
                rx_end = hp_boxes[0][2]
                rx_hi = min(hp_hsv.shape[1], rx_end + 9)
                if rx_hi > rx_end + 1:
                    sliver_m = cv2.inRange(hp_hsv[7:18, rx_end + 1 : rx_hi], (0, 0, 150), (180, 90, 255))
                    if cv2.countNonZero(sliver_m) >= 6:
                        hp = None
            if (
                (
                    not hp_boxes
                    or raw_hp1 == 0
                    or (raw_hp1 == 1 and hb_ratio >= 0.30)
                    or (hp is not None and hp <= 5 and hb_ratio >= (0.42 if is_self else 0.38))
                    or (
                        len(hp_boxes) <= 2
                        and raw_hp1 in (None, 1)
                        and all((b[2] - b[0]) <= 4 for b in hp_boxes)
                    )
                )
                and hp_hsv is not None
                and has_hp_bank
                and int(hp_hsv[6:17, :, 2].max()) >= 170
            ):
                hx0 = x0 + int(slot_w * 0.70)
                hx1 = min(top_bar_rgb.shape[1], x0 + slot_w + 16)
                hp_roi2 = top_bar_rgb[75:97, hx0:hx1]
                pass2_specs = ((174, 86), (162, 95)) if is_self else ((165, 95),)
                for vt2, sm2 in pass2_specs:
                    boxes2 = [
                        b
                        for b in _segment_glyph_boxes(
                            hp_roi2, v_thresh=vt2, s_max=sm2, min_h=6, min_area=7, hsv_roi=hp_hsv
                        )
                        if 5 <= b[1] <= 14 and b[3] >= 14
                    ]
                    if not boxes2:
                        continue
                    if len(boxes2) == 3:
                        b0_z, b1_z, b2_z = boxes2
                        if (
                            1 <= (b0_z[2] - b0_z[0]) <= 3
                            and (b2_z[0] - b1_z[2]) == 1
                            and 7 <= (b2_z[2] - b1_z[0]) <= 10
                            and abs(b1_z[1] - b2_z[1]) <= 2
                        ):
                            gx_mid = b1_z[2]
                            gy_t = min(b1_z[1], b2_z[1])
                            gy_b = max(b1_z[3], b2_z[3])
                            if 0 <= gx_mid < hp_hsv.shape[1] and (gy_b - gy_t) >= 6:
                                col_v = hp_hsv[gy_t:gy_b, gx_mid, 2]
                                mid_i = col_v.shape[0] // 2
                                if (
                                    int(col_v[:2].max()) >= 148
                                    and int(col_v[-2:].max()) >= 148
                                    and int(col_v[max(0, mid_i - 1) : min(col_v.shape[0], mid_i + 2)].min()) < 155
                                ):
                                    mz_w = b2_z[2] - b1_z[0]
                                    mz_h = gy_b - gy_t
                                    mz_m = np.zeros((mz_h, mz_w), dtype=b1_z[4].dtype)
                                    mz_m[b1_z[1] - gy_t : b1_z[3] - gy_t, : b1_z[2] - b1_z[0]] = b1_z[4]
                                    mz_m[b2_z[1] - gy_t : b2_z[3] - gy_t, b2_z[0] - b1_z[0] :] = b2_z[4]
                                    mz_m[:, gx_mid - b1_z[0]] = np.where(col_v >= 148, 255, 0).astype(b1_z[4].dtype)
                                    boxes2 = [b0_z, (b1_z[0], gy_t, b2_z[2], gy_b, mz_m)]
                    sims2 = _extract_glyph_features_batch([b[4] for b in boxes2]) @ self._hp_digit_vecs_T
                    matched2: list[tuple[str | None, float]] = []
                    min_sim2 = 0.50 if (s == OPPONENT_BAR_SIZE - 1 and len(boxes2) == 1) else 0.54
                    for i, bi in enumerate(sims2.argmax(axis=1).tolist()):
                        sim2 = float(sims2[i, bi])
                        ch2 = self._hp_digit_chars[bi]
                        bw2 = boxes2[i][2] - boxes2[i][0]
                        if ch2 == "1" and bw2 >= 5 and sim2 < 0.70:
                            matched2.append((None, sim2))
                        elif sim2 >= min_sim2:
                            matched2.append((ch2, sim2))
                        else:
                            matched2.append((None, sim2))
                    for i in range(len(boxes2) - 1):
                        if matched2[i][0] is None and matched2[i + 1][0] is not None:
                            b, bn = boxes2[i], boxes2[i + 1]
                            bw_i, bh_i = b[2] - b[0], b[3] - b[1]
                            dx_i, dy_i = bn[0] - b[2], abs(bn[1] - b[1])
                            fill_i = (
                                float(cv2.countNonZero(b[4])) / float(bw_i * bh_i)
                                if (bw_i > 0 and bh_i > 0)
                                else 0.0
                            )
                            if (
                                1 <= bw_i <= 4
                                and bh_i >= 6
                                and -1 <= dx_i <= 6
                                and dy_i <= 3
                                and (
                                    matched2[i + 1][0] == "0"
                                    or (bw_i <= 3 and (int(b[4].min()) > 0 or fill_i >= 0.70))
                                )
                            ):
                                matched2[i] = ("1", 1.0)
                    if hb_ratio >= 0.30:
                        for i in range(len(boxes2) - 1):
                            if matched2[i][0] == "1" and matched2[i + 1][0] is None:
                                bl, br = boxes2[i], boxes2[i + 1]
                                bw_r, bh_r = br[2] - br[0], br[3] - br[1]
                                dx_r, dy_r = br[0] - bl[2], abs(br[1] - bl[1])
                                fill_r = (
                                    float(cv2.countNonZero(br[4])) / float(bw_r * bh_r)
                                    if (bw_r > 0 and bh_r > 0)
                                    else 0.0
                                )
                                if (
                                    2 <= bw_r <= 3
                                    and bh_r >= 6
                                    and -1 <= dx_r <= 5
                                    and dy_r <= 3
                                    and fill_r >= 0.70
                                ):
                                    matched2[i + 1] = ("1", 1.0)
                    if (
                        len(boxes2) == 1
                        and matched2[0][0] in (None, "1")
                        and 2 <= (boxes2[0][2] - boxes2[0][0]) <= 3
                        and (boxes2[0][3] - boxes2[0][1]) >= 6
                        and boxes2[0][2] <= hp_roi2.shape[1] - 3
                        and (matched2[0][0] == "1" or int(boxes2[0][4].min()) > 0)
                    ):
                        rx_e = boxes2[0][2]
                        rx_h = min(hp_hsv.shape[1], rx_e + 9)
                        has_sliver = (
                            rx_h > rx_e + 1
                            and cv2.countNonZero(cv2.inRange(hp_hsv[7:18, rx_e + 1 : rx_h], (0, 0, 150), (180, 90, 255)))
                            >= 5
                        )
                        if not has_sliver:
                            matched2[0] = ("1", 1.0)
                    digits2 = [ch for ch, _ in matched2 if ch is not None]
                    if digits2:
                        try:
                            val2 = int("".join(digits2))
                        except ValueError:
                            val2 = -1
                        is_clean_one = (
                            val2 == 1
                            and hb_ratio < 0.20
                            and len(boxes2) == 1
                            and 2 <= (boxes2[0][2] - boxes2[0][0]) <= 3
                            and boxes2[0][2] <= hp_roi2.shape[1] - 3
                            and matched2[0][1] >= 0.99
                        )
                        if 1 <= val2 <= 20 and (
                            (val2 >= 10 and len(digits2) == 2)
                            or is_clean_one
                            or (
                                val2 != 1
                                and (
                                    hp is None
                                    or not hp_boxes
                                    or (len(boxes2) == 1 and (boxes2[0][2] - boxes2[0][0]) >= 4)
                                )
                            )
                        ):
                            hp = val2
                            hp_boxes = boxes2
                            break
            if (sk_wh >= 0.155 and up_wh < 0.25 and hb_ratio < 0.08) or (
                hp == 0 and len(hp_boxes) < 2 and not (sk_wh < 0.155 and hb_ratio >= 0.12)
            ):
                alive = False
                hp = 0
            else:
                alive = True
                if hp == 0:
                    hp = None
            if is_self and alive and slot_w == 152:
                # If the blue bar is visibly shifted right (>=10px inside the plate)
                # during post-combat HUD reordering, digits in this slot belong to a passing plate.
                m_strip = top_bar_hsv[91, x0 : x0 + 136]
                m_cyan = cv2.inRange(m_strip[None, :, :], (83, 100, 100), (115, 255, 255))[0]
                if not m_cyan[:10].any() and cv2.countNonZero(m_cyan) >= 8:
                    hp = None
            if is_self and alive and slot_w == 152 and hp in (None, 1, 3, 5):
                # The HUD slides horizontally after combat. A clipped slice of
                # another slot is not a short health bar. The blue segment must
                # start just inside our plate and end on a dark, empty track.
                strip = cv2.inRange(top_bar_hsv[90:93, x0:x0 + 136], (83, 100, 100), (115, 255, 255))
                if (
                    strip[1, 2] == 0
                    and top_bar_hsv[91, x0 + 1, 2] < 145
                    and strip[1, 5]
                    and top_bar_hsv[91, x0 + 135, 2] < 100
                ):
                    pixels = cv2.countNonZero(strip[1, 2:])
                    inferred = round((pixels + 2) / 13.3)
                    if (
                        1 <= inferred <= 10
                        and abs(pixels + 2 - 13.3 * inferred) <= 3
                        and abs(cv2.countNonZero(strip[0, 2:]) - pixels) <= 3
                        and abs(cv2.countNonZero(strip[2, 2:]) - pixels) <= 3
                        and cv2.countNonZero(strip[1, 6 : pixels + 2]) == pixels - 4
                    ):
                        # The self highlight also makes 6 look like 5.
                        # Correct only known ambiguities on a settled bar.
                        if (
                            hp is None
                            or inferred == 9
                            or (inferred == 10 and hp in (1, 3))
                            or (inferred == 6 and hp == 5)
                        ):
                            hp = inferred
            if is_self and alive and hp is not None and hp >= 1:
                self_hp = hp

            popup_trait_id: str | None = None
            popup_troop_id: str | None = None
            popup_stars: int | None = None
            if alive and up_wh >= 0.28 and slot_w >= 120:
                slot_rgb = top_bar_rgb[:92, x0 : x0 + slot_w]
                slot_hsv = top_bar_hsv[:92, x0 : x0 + slot_w]
                core = slot_rgb[14:78, 34:118].min(axis=2) >= 220
                if int(np.count_nonzero(core)) >= 480:
                    ys, xs = np.nonzero(core)
                    bx0, by0 = 34 + int(xs.min()), 14 + int(ys.min())
                    bx1, by1 = 34 + int(xs.max()), 14 + int(ys.max())
                    if (bx1 - bx0) >= 44 and (by1 - by0) >= 44:
                        cx = (bx0 + bx1) // 2
                        port = slot_rgb[by0 + 7 : min(92, by0 + 33), max(0, cx - 14) : min(slot_w, cx + 14)]
                        port_wh = (
                            float(np.count_nonzero(port.min(axis=2) >= 220)) / float(port.shape[0] * port.shape[1])
                            if port.size
                            else 1.0
                        )
                        top_frm = slot_rgb[by0 + 2 : min(92, by0 + 6), max(0, cx - 12) : min(slot_w, cx + 12)]
                        top_dark = int(np.count_nonzero(top_frm.max(axis=2) <= 75)) if top_frm.size else 0
                        bhsv = slot_hsv[max(0, by1 - 20) : max(1, by1 - 2), max(0, bx0 + 6) : min(slot_w, bx1 - 6)]
                        gold_px = purp_px = silv_px = 0
                        if bhsv.size > 0:
                            gold_px = cv2.countNonZero(cv2.inRange(bhsv, (16, 100, 150), (36, 255, 255)))
                            purp_px = cv2.countNonZero(cv2.inRange(bhsv, (125, 90, 130), (165, 255, 255)))
                            silv_px = cv2.countNonZero(cv2.inRange(bhsv, (0, 15, 120), (180, 95, 215)))

                        is_troop_popup = (
                            (top_dark >= 24 and port_wh < 0.16)
                            or gold_px >= 65
                            or purp_px >= 55
                            or (silv_px >= 75 and port_wh < 0.20)
                        )
                        if is_troop_popup:
                            popup_stars = 4 if purp_px >= 55 else (3 if gold_px >= 65 else 2)
                            if self._popup_troop_vecs.shape[0] > 0 and port.size > 0:
                                ptid, _ = _best_per_id_grouped(
                                    self._popup_troop_vecs @ extract_patch_feature(port),
                                    self._popup_troop_unique_ids,
                                    self._popup_troop_starts,
                                    threshold=0.68,
                                    margin_threshold=0.05,
                                    fallback_id="unknown",
                                )
                                if ptid in TROOPS:
                                    popup_troop_id = ptid
                        else:
                            ty0, ty1 = by0 + 4, min(92, by0 + 38)
                            tx0, tx1 = max(0, cx - 17), min(slot_w, cx + 17)
                            t_patch = slot_rgb[ty0:ty1, tx0:tx1]
                            if t_patch.size > 0:
                                thsv = slot_hsv[ty0:ty1, tx0:tx1]
                                if self._trait_vecs.shape[0] > 0:
                                    t_vec = extract_trait_feature(t_patch, hsv_patch=thsv)
                                    if float(np.linalg.norm(t_vec)) > 0.5:
                                        tr_id, _ = _best_per_id_grouped(
                                            self._trait_vecs @ t_vec,
                                            self._trait_unique_ids,
                                            self._trait_starts,
                                            threshold=0.68,
                                            margin_threshold=0.04,
                                            fallback_id="unknown",
                                        )
                                        if tr_id in TRAITS:
                                            popup_trait_id = tr_id
                                if popup_trait_id is None:
                                    red_m = cv2.inRange(thsv, (0, 105, 105), (10, 255, 255)) | cv2.inRange(
                                        thsv, (165, 105, 105), (180, 255, 255)
                                    )
                                    if int(np.count_nonzero(red_m)) >= 45:
                                        nc, _, st, _ = cv2.connectedComponentsWithStats(red_m, connectivity=8)
                                        areas = sorted((int(st[i, 4]) for i in range(1, nc)), reverse=True)
                                        if areas and areas[0] >= 40 and (len(areas) == 1 or areas[1] < 10):
                                            popup_trait_id = "assassin"

            name_sig = nameplate_signature(top_bar_hsv, x0, slot_w)
            ruler = None
            if not is_self:
                if popup_trait_id is None and popup_troop_id is None and popup_stars is None:
                    ruler = self._read_ruler_portrait(top_bar_rgb, x0, slot_w, name_sig)
                else:
                    ruler = self._voted_ruler(name_sig)
            readings.append(
                OpponentSlotReading(
                    slot=s,
                    is_self=bool(is_self),
                    is_next_opponent=bool(is_next),
                    alive=bool(alive),
                    hp=hp,
                    popup_trait_id=popup_trait_id,
                    popup_troop_id=popup_troop_id,
                    popup_stars=popup_stars,
                    ruler=ruler,
                    name_sig=name_sig,
                )
            )
        return tuple(readings), self_hp

    def _ruler_vote_key(self, name_sig: str | None) -> str | None:
        """The stored nameplate that ``name_sig`` belongs to (memoised: matching costs ~1 ms)."""
        if not name_sig:
            return None
        if name_sig in self._ruler_votes:
            return name_sig
        cache = self._ruler_sig_cache
        if name_sig not in cache:
            if len(cache) > 512:
                cache.clear()
            cache[name_sig] = match_nameplate(name_sig, {k: {"name": k} for k in self._ruler_votes})
        return cache[name_sig]

    def _read_item_badge(self, rgb: np.ndarray, bar_x0: int, bar_y: int) -> str | None:
        """Item id of a scouted unit's badge (templates from our own tracked items, recordings)."""
        if self._badge_vecs.shape[0] == 0:
            return None
        crop = rgb[bar_y + 4 : bar_y + 33, bar_x0 - 7 : bar_x0 + 23]
        if bar_x0 < 7 or crop.shape[:2] != (29, 30):
            return None
        f = item_badge_feature(np.ascontiguousarray(crop))
        if f is None:
            return None
        sims = self._badge_vecs @ f
        best: dict[str, float] = {}
        for tid, v in zip(self._badge_ids, sims.tolist()):
            if v > best.get(tid, -1.0):
                best[tid] = v
        ranked = sorted(best.items(), key=lambda kv: -kv[1])
        if ranked[0][1] < ITEM_BADGE_MIN_SIM or (len(ranked) > 1 and ranked[0][1] - ranked[1][1] < ITEM_BADGE_MARGIN):
            return None
        return ranked[0][0]

    def _voted(self, key: str | None) -> str | None:
        votes = self._ruler_votes.get(key or "")
        return max(votes, key=votes.get) if votes else None

    def _voted_ruler(self, name_sig: str | None) -> str | None:
        return self._voted(self._ruler_vote_key(name_sig))

    RULER_SETTLED_VOTES = 12

    def _read_ruler_portrait(self, top_bar_rgb: np.ndarray, x0: int, slot_w: int, name_sig: str | None) -> str | None:
        """Ruler of an opponent from its top-panel portrait, voted per nameplate.

        Only a plain (dark) slot is read: the red next-opponent glow and the blue self glow
        confuse the templates, and every opponent sits on a dark slot most of the match."""
        key = self._ruler_vote_key(name_sig)
        votes = self._ruler_votes.get(key or "")
        if self._ruler_vecs.shape[0] == 0 or not name_sig or (votes and max(votes.values()) >= self.RULER_SETTLED_VOTES):
            return self._voted(key)
        h = top_bar_rgb.shape[0]
        y0, y1 = int(round(4 * h / 118)), int(round(84 * h / 118))
        cx0, cx1 = x0 + int(round(10 * slot_w / 152)), x0 + int(round(140 * slot_w / 152))
        crop = top_bar_rgb[y0:y1, cx0:cx1]
        if crop.shape[0] < 20 or crop.shape[1] < 30 or float(crop[0:5].reshape(-1, 3).mean(axis=0).max()) >= 70.0:
            return self._voted(key)
        sims = self._ruler_vecs @ ruler_portrait_feature(np.ascontiguousarray(crop[..., ::-1]))
        j = int(sims.argmax())
        if float(sims[j]) >= RULER_MIN_SIM:
            if key is None:
                key = name_sig
                self._ruler_sig_cache.clear()
                if len(self._ruler_votes) >= 48:
                    self._ruler_votes.pop(next(iter(self._ruler_votes)))
            votes = self._ruler_votes.setdefault(key, {})
            votes[str(self._ruler_ids[j])] = votes.get(str(self._ruler_ids[j]), 0) + 1
        return self._voted(key)

    def _read_king_hp_fallback(self, rgb: np.ndarray) -> int | None:
        """Secondary fallback: bottom-right King HP badge when unobstructed (rejects HP=0 noise)."""
        king_roi = self._slice(rgb, self._r_king_hp)
        kx0, ky0, kx1, ky1 = self._r_king_hp
        badge_rgb = rgb[max(0, ky0 - 10) : min(CLIENT_HEIGHT, ky1 + 10), max(0, kx0 - 10) : min(CLIENT_WIDTH, kx1 + 10)]
        badge_hsv = cv2.cvtColor(badge_rgb, cv2.COLOR_RGB2HSV)
        gold_mask = cv2.inRange(badge_hsv, (10, 80, 80), (35, 255, 255))
        if float(np.count_nonzero(gold_mask)) >= 0.08 * float(gold_mask.size) and _rgb_scalar_std(king_roi) >= 35.0:
            k_boxes = _segment_glyph_boxes(king_roi, v_thresh=200, s_max=65, min_h=7, min_area=10)
            k_vecs_T = self._allowed_digit_vecs_T.get("0123456789")
            k_chars = self._allowed_digit_chars.get("0123456789")
            if k_boxes and k_vecs_T is not None and k_chars is not None:
                k_sims = _extract_glyph_features_batch([b[4] for b in k_boxes]) @ k_vecs_T
                k_matched: list[str | None] = []
                for i, bi in enumerate(k_sims.argmax(axis=1).tolist()):
                    sim = float(k_sims[i, bi])
                    ch = k_chars[bi]
                    bw = k_boxes[i][2] - k_boxes[i][0]
                    if (bw <= 3 and ch != "1") or (ch == "1" and bw >= 5 and sim < 0.70):
                        k_matched.append(None)
                    elif sim >= 0.55:
                        k_matched.append(ch)
                    else:
                        k_matched.append(None)
                has_unmatched_digit = any(
                    m is None and (b[2] - b[0]) >= 5 and (b[3] - b[1]) >= 6
                    for b, m in zip(k_boxes, k_matched)
                )
                k_digits = [ch for ch in k_matched if ch is not None]
                if k_digits and not (len(k_digits) == 1 and has_unmatched_digit):
                    try:
                        val = int("".join(k_digits))
                    except ValueError:
                        val = -1
                    if 1 <= val <= 20:
                        return val

        # Upscaled small-window fallback: verify blue trophy hex + gold HP bar frame in y=746..782
        if self._hp_digit_vecs.shape[0] == 0 or rgb.shape[0] < 782 or rgb.shape[1] < 558:
            return None
        # Fast RGB pre-filter before plaque cvtColor (rejects transition/splash screens in ~0.005ms)
        if int(rgb[752:778:3, 476:500:3, 2].max()) < 130 or int(rgb[752:780:3, 502:552:3, 0].max()) < 140:
            return None
        plaque_rgb = rgb[746:782, 474:558]
        plaque_hsv = cv2.cvtColor(plaque_rgb, cv2.COLOR_RGB2HSV)
        trophy_blue = cv2.inRange(plaque_hsv[:, :26], (92, 95, 95), (118, 255, 255))
        if np.count_nonzero(trophy_blue) < 0.12 * trophy_blue.size:
            return None
        bar_gold = cv2.inRange(plaque_hsv[:, 24:], (12, 80, 85), (35, 255, 255))
        if np.count_nonzero(bar_gold) < 0.10 * bar_gold.size:
            return None
        g_rows = np.flatnonzero((bar_gold > 0).sum(axis=1) >= 18)
        if g_rows.size == 0:
            return None
        gy0 = 746 + int(g_rows[0])
        gy1 = 746 + int(g_rows[-1]) + 1
        dy0 = max(0, gy0 + 2)
        dy1 = min(CLIENT_HEIGHT, max(dy0 + 8, min(gy1 + 3, gy0 + 19)))
        droi = rgb[dy0:dy1, 509:531]
        if droi.size == 0 or _rgb_scalar_std(droi) < 28.0:
            return None
        dhsv = cv2.cvtColor(droi, cv2.COLOR_RGB2HSV)
        for vt, sm in ((178, 80), (158, 88)):
            bxs = [
                b
                for b in _segment_glyph_boxes(droi, v_thresh=vt, s_max=sm, min_h=5, min_area=5, hsv_roi=dhsv)
                if b[1] <= 9 and (b[2] - b[0]) <= 10
            ]
            if not bxs:
                continue
            sims = _extract_glyph_features_batch([b[4] for b in bxs]) @ self._hp_digit_vecs_T
            matched: list[str | None] = []
            for i, bi in enumerate(sims.argmax(axis=1).tolist()):
                sim = float(sims[i, bi])
                ch = self._hp_digit_chars[bi]
                bw = bxs[i][2] - bxs[i][0]
                if (bw <= 3 and ch != "1") or (ch == "1" and bw >= 5 and sim < 0.70):
                    matched.append(None)
                elif sim >= 0.50:
                    matched.append(ch)
                else:
                    matched.append(None)
            for i in range(len(bxs) - 1):
                if matched[i] is None and matched[i + 1] == "0":
                    b, bn = bxs[i], bxs[i + 1]
                    if 1 <= (b[2] - b[0]) <= 4 and (b[3] - b[1]) >= 5 and -1 <= (bn[0] - b[2]) <= 5:
                        matched[i] = "1"
            if (
                len(bxs) == 1
                and matched[0] is None
                and 2 <= (bxs[0][2] - bxs[0][0]) <= 3
                and (bxs[0][3] - bxs[0][1]) >= 6
                and int(bxs[0][4].min()) > 0
                and 7 <= bxs[0][0] <= 14
            ):
                matched[0] = "1"
            has_unmatched_digit = any(
                m is None and (b[2] - b[0]) >= 5 and (b[3] - b[1]) >= 6
                for b, m in zip(bxs, matched)
            )
            digits = [ch for ch in matched if ch is not None]
            if digits and not (len(digits) == 1 and has_unmatched_digit):
                try:
                    kval = int("".join(digits))
                except ValueError:
                    kval = -1
                if 1 <= kval <= 20:
                    return kval
        return None

    def _read_player_hp(self, top_bar_rgb: np.ndarray, top_bar_hsv: np.ndarray, rgb: np.ndarray) -> int | None:
        _, self_hp = self._read_opponents(top_bar_rgb, top_bar_hsv)
        if self_hp is not None:
            return self_hp
        return self._read_king_hp_fallback(rgb)

    @staticmethod
    def _team_seven(mask: np.ndarray) -> bool:
        """Wide top bar and diagonal stem in the team badge font (unlike the timer font)."""
        h, w = mask.shape
        if h < 15 or not 0.75 * h <= w <= 1.05 * h:
            return False
        return (np.count_nonzero(mask[:h // 4]) >= 0.79 * w * (h // 4)
                and np.mean(mask[h // 3:2 * h // 3, :w // 3] != 0) < 0.15
                and np.mean(mask[h // 2:3 * h // 4, w // 2:3 * w // 4] != 0) > 0.60
                and np.mean(mask[3 * h // 4:, w // 8:w // 4] != 0) < 0.40
                and np.mean(mask[3 * h // 4:, 3 * w // 4:] != 0) < 0.32)

    def _board_grass_fraction(self, rgb: np.ndarray) -> float:
        """Share of bright grass on the board (deploy >= 0.80, VS splash ~0.03)."""
        gx0, gy0, gx1, gy1 = self._board_grass_rect
        patch = np.ascontiguousarray(rgb[gy0:gy1:2, gx0:gx1:2])
        if patch.size == 0:
            return 0.0
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        return float(np.count_nonzero(cv2.inRange(hsv, (30, 90, 80), (55, 255, 255)))) / float(
            hsv.shape[0] * hsv.shape[1]
        )

    def _read_team_cap(self, rgb: np.ndarray) -> tuple[int | None, int | None, bool]:
        """Read (team_deployed, team_cap, badge_visible) including translucent full-cap badges."""
        pawn_hsv = cv2.cvtColor(np.ascontiguousarray(self._slice(rgb, self._r_team_pawn)), cv2.COLOR_RGB2HSV)
        pawn_white = float(np.count_nonzero(cv2.inRange(pawn_hsv, (0, 0, 175), (180, 75, 255)))) / float(
            pawn_hsv.shape[0] * pawn_hsv.shape[1]
        )
        pawn_visible = bool(pawn_white >= 0.20)

        tc_roi = self._slice(rgb, self._r_team_text)
        if not pawn_visible:
            max_c = tc_roi.max(axis=2)
            if int(max_c.max()) < 115:
                return None, None, False
            min_c = tc_roi.min(axis=2)
            if int(np.count_nonzero((max_c >= 115) & ((max_c.astype(np.int32) - min_c) * 255 <= 150 * max_c.astype(np.int32)))) < 25:
                return None, None, False

        tc_hsv = cv2.cvtColor(tc_roi, cv2.COLOR_RGB2HSV)
        gray = (
            0.299 * tc_roi[:, :, 0].astype(np.float32)
            + 0.587 * tc_roi[:, :, 1].astype(np.float32)
            + 0.114 * tc_roi[:, :, 2].astype(np.float32)
        )
        bg = cv2.GaussianBlur(gray, (17, 17), 0)
        lc_mask = (gray - bg) > 12.0

        # Primary pass: relaxed s_max & v_thresh reads translucent 2/2..6/6 over grass
        passes = ((115, 150, 9, 14, 0.50), (148, 60, 10, 16, 0.55)) if pawn_visible else ((115, 150, 9, 14, 0.50),)
        first_boxes: list[tuple[int, int, int, int, np.ndarray]] | None = None
        first_sims: np.ndarray | None = None
        first_chars: list[str] | None = None
        vecs_T = self._allowed_digit_vecs_T.get("0123456789/")
        chars_tc = self._allowed_digit_chars.get("0123456789/")
        for p_idx, (v_th, s_mx, mh, ma, msim) in enumerate(passes):
            if p_idx == 0 and vecs_T is not None and chars_tc is not None and self._digit_vecs.shape[0] > 0:
                boxes = _segment_glyph_boxes(
                    tc_roi,
                    v_thresh=v_th,
                    s_max=s_mx,
                    local_contrast=True,
                    min_h=mh,
                    min_area=ma,
                    hsv_roi=tc_hsv,
                    precomputed_lc_mask=lc_mask,
                )
                first_boxes = boxes
                if boxes:
                    feats = _extract_glyph_features_batch([b[4] for b in boxes])
                    sims = feats @ vecs_T
                    first_sims = sims
                    first_chars = chars_tc
                    # Slash anchors the two digits. Ignore the clipped pawn on the left.
                    # At 7/7 both sevens can match '2' or '1' in the generic digit bank.
                    if len(boxes) >= 3 and 28 <= boxes[-2][0] <= 46 and 48 <= boxes[-1][0] <= 60:
                        slash = int(sims[-2].argmax())
                        if (chars_tc[slash] == "/" and sims[-2, slash] >= 0.70
                                and float(sims[-1].max()) < 0.80 and self._team_seven(boxes[-1][4])):
                            i = int(sims[-3].argmax())
                            d = "7" if sims[-3, i] < 0.80 and self._team_seven(boxes[-3][4]) else chars_tc[i]
                            if d in "01234567" and (d == "7" or sims[-3, i] >= msim):
                                return int(d), 7, True
                    out_chars: list[str] = []
                    for i, bi in enumerate(sims.argmax(axis=1).tolist()):
                        if float(sims[i, bi]) >= msim:
                            out_chars.append(chars_tc[bi])
                    text = "".join(out_chars)
                else:
                    text = ""
            else:
                text = self._ocr_glyphs(
                    tc_roi,
                    allowed="0123456789/",
                    v_thresh=v_th,
                    s_max=s_mx,
                    local_contrast=True,
                    min_h=mh,
                    min_area=ma,
                    min_sim=msim,
                    hsv_roi=tc_hsv,
                    precomputed_lc_mask=lc_mask,
                )
            if "/" in text:
                parts = text.split("/", 1)
                if parts[0].isdigit() and parts[1].isdigit():
                    d = int(parts[0])
                    c = int(parts[1])
                    if c == 1 and d > 1:
                        continue  # invalid badge, never turn a partial '7' into a forced bench
                    if 0 <= d <= 12 and 1 <= c <= 12:
                        if d > c + 2:
                            if d == 7 and 1 <= c <= 6:
                                d = 1
                            else:
                                continue
                        return d, c, True

        if (
            first_boxes is not None
            and len(first_boxes) >= 2
            and first_sims is not None
            and first_chars is not None
        ):
            b0, b1 = first_boxes[0], first_boxes[1]
            if b0[0] <= 20 and 28 <= b1[0] <= 46:
                d_sim = max(
                    (float(first_sims[0, k]) for k, ch in enumerate(first_chars) if ch != "/"),
                    default=0.0,
                )
                slash_sim = max(
                    (float(first_sims[1, k]) for k, ch in enumerate(first_chars) if ch == "/"),
                    default=0.0,
                )
                seven_sim = max(
                    (float(first_sims[1, k]) for k, ch in enumerate(first_chars) if ch == "7"),
                    default=0.0,
                )
                if d_sim >= 0.50 and (
                    slash_sim >= 0.42
                    or (seven_sim >= 0.55 and (len(first_boxes) >= 3 or pawn_white >= 0.05))
                ):
                    return None, None, True

        return None, None, pawn_visible

    def _read_inventory(
        self, rgb: np.ndarray, inv_hsv: np.ndarray | None = None, *, dy: int = 0
    ) -> tuple[bool, str | None]:
        r_inv = self._shift_rect_y(self._r_inv, dy)
        inv_rgb = self._slice(rgb, r_inv)
        if inv_hsv is None:
            inv_hsv = cv2.cvtColor(inv_rgb, cv2.COLOR_RGB2HSV)
        rgb_std = _rgb_scalar_std(inv_rgb)
        if rgb_std < 40.0:
            return False, None
        # Reject empty bench/stone background when a bouncing shop cost badge intrudes only at bottom-left
        if inv_rgb.shape[0] > 18 and inv_rgb.shape[1] > 18 and _rgb_scalar_std(inv_rgb[6:-10, 8:-6]) < 40.0:
            return False, None
        s_mean = float(cv2.mean(inv_hsv)[1])
        edge_ratio: float | None = None
        if rgb_std < 48.0:
            if s_mean < 82.0:
                return False, None
            edges = cv2.Canny(cv2.cvtColor(inv_rgb, cv2.COLOR_RGB2GRAY), 60, 150)
            edge_ratio = float(np.count_nonzero(edges)) / float(edges.size)
            if edge_ratio < 0.21:
                return False, None
        elif s_mean < 82.0:
            if rgb_std < 52.0:
                return False, None
            edges = cv2.Canny(cv2.cvtColor(inv_rgb, cv2.COLOR_RGB2GRAY), 60, 150)
            edge_ratio = float(np.count_nonzero(edges)) / float(edges.size)
            if edge_ratio < 0.21:
                return False, None

        if self._item_vecs.shape[0] == 0:
            if edge_ratio is None:
                edges = cv2.Canny(cv2.cvtColor(inv_rgb, cv2.COLOR_RGB2GRAY), 60, 150)
                edge_ratio = float(np.count_nonzero(edges)) / float(edges.size)
            if edge_ratio < 0.16:
                return False, None
            return True, "unknown_item"

        feat = extract_patch_feature(inv_rgb)
        sims = self._item_vecs @ feat
        item_id, _ = _best_per_id_grouped(
            sims,
            self._item_unique_ids,
            self._item_starts,
            threshold=0.62,
            margin_threshold=0.08,
            fallback_id="unknown_item",
        )
        if item_id == "unknown_item":
            if edge_ratio is None:
                edges = cv2.Canny(cv2.cvtColor(inv_rgb, cv2.COLOR_RGB2GRAY), 60, 150)
                edge_ratio = float(np.count_nonzero(edges)) / float(edges.size)
            if edge_ratio < 0.16:
                return False, None
            if self._trait_vecs.shape[0] > 0 and inv_rgb.shape[0] >= 24 and inv_rgb.shape[1] >= 24:
                ih, iw = inv_rgb.shape[:2]
                inner = inv_rgb[ih // 6 : ih - ih // 6, iw // 6 : iw - iw // 6]
                t_feat = extract_trait_feature(inner)
                if float(np.linalg.norm(t_feat)) > 0.5:
                    tr_id, _ = _best_per_id_grouped(
                        self._trait_vecs @ t_feat,
                        self._trait_unique_ids,
                        self._trait_starts,
                        threshold=0.86,
                        margin_threshold=0.10,
                        fallback_id="unknown",
                    )
                    emblem_id = _EMBLEM_TRAIT_TO_ITEM.get(tr_id)
                    if emblem_id is not None:
                        return True, emblem_id
        return True, item_id

    def _read_shop(
        self,
        rgb: np.ndarray,
        *,
        elixir: int | None,
        elixir_visible: bool,
        scouting: bool,
        bottom_hsv: np.ndarray | None = None,
        bx0: int = 0,
        by0: int = 0,
        dy: int = 0,
        allow_stage2: bool = True,
    ) -> tuple[ShopOffer, ShopOffer, ShopOffer]:
        self._last_shop_has_mini = False
        self._last_shop_any_badge = None
        if scouting or not elixir_visible:
            self._last_shop_any_badge = False
            return (ShopOffer(0), ShopOffer(1), ShopOffer(2))

        def _hsv(rect: tuple[int, int, int, int]) -> np.ndarray:
            if bottom_hsv is not None and rect[0] >= bx0 and rect[1] >= by0 and rect[2] <= bx0 + bottom_hsv.shape[1] and rect[3] <= by0 + bottom_hsv.shape[0]:
                return bottom_hsv[rect[1] - by0 : rect[3] - by0, rect[0] - bx0 : rect[2] - bx0]
            return cv2.cvtColor(self._slice(rgb, rect), cv2.COLOR_RGB2HSV)

        # Check purple "Drag troops here to sell" banner occluding shop
        mid_card_rect = self._shift_rect_y(self._r_shop_cards[1], dy)
        mid_card_hsv = _hsv(mid_card_rect)
        purple_mask = cv2.inRange(mid_card_hsv, (122, 85, 95), (158, 255, 255))
        if np.count_nonzero(purple_mask) >= 0.25 * purple_mask.size:
            # Witch can be 32% purple. Only allow the normal card reader to
            # continue if prices are visible and the purple is confined to art.
            prices = 0
            for rect in self._r_shop_cost_badges:
                badge = _hsv(self._shift_rect_y(rect, dy))
                orange = cv2.inRange(badge, (8, 80, 35), (30, 255, 255))
                prices += cv2.countNonZero(orange) >= 0.12 * orange.size
            x, y, x1, y1 = mid_card_rect
            gaps = ((self._r_shop_cards[0][2], y, x, y1),
                    (x1, y, self._r_shop_cards[2][0], y1))
            if prices < 2 or any(
                cv2.inRange(_hsv(r), (122, 85, 95), (158, 255, 255)).mean() >= 0.25 * 255
                for r in gaps
            ):
                return (ShopOffer(0), ShopOffer(1), ShopOffer(2))

        slot_modes: list[str] = []  # "full", "mini", or "empty"
        full_patches: list[np.ndarray] = []
        mini_patches: list[np.ndarray] = []
        full_indices: list[int] = []
        mini_indices: list[int] = []
        mini_cost_hsvs: dict[int, np.ndarray] = {}

        if dy == 0:
            r_cards = self._r_shop_cards
            r_ports = self._r_shop_portraits
            r_min_cards = self._r_shop_min_cards
            r_min_ports = self._r_shop_min_portraits
            r_cost_badges = self._r_shop_cost_badges
            r_cost_digits = self._r_shop_cost_digits
            r_min_cost_digits = self._r_shop_min_cost_digits
            r_arrows = self._r_shop_arrows
        else:
            r_cards = tuple(self._shift_rect_y(r, dy) for r in self._r_shop_cards)
            r_ports = tuple(self._shift_rect_y(r, dy) for r in self._r_shop_portraits)
            r_min_cards = tuple(self._shift_rect_y(r, dy) for r in self._r_shop_min_cards)
            r_min_ports = tuple(self._shift_rect_y(r, dy) for r in self._r_shop_min_portraits)
            r_cost_badges = tuple(self._shift_rect_y(r, dy) for r in self._r_shop_cost_badges)
            r_cost_digits = tuple(self._shift_rect_y(r, dy) for r in self._r_shop_cost_digits)
            r_min_cost_digits = tuple(self._shift_rect_y(r, dy) for r in self._r_shop_min_cost_digits)
            r_arrows = tuple(self._shift_rect_y(r, dy) for r in self._r_shop_arrows)

        any_badge = False
        for s in range(SHOP_SIZE):
            cb_hsv = _hsv(r_cost_badges[s])
            orange_full_m = cv2.inRange(cb_hsv, (8, 80, 35), (30, 255, 255))
            if np.count_nonzero(orange_full_m) >= 0.04 * orange_full_m.size:
                any_badge = True
                slot_modes.append("full")
                full_indices.append(s)
                full_patches.append(self._slice(rgb, r_ports[s]))
                continue

            # Check 0.60x minimized battle card (only when full-card badge is absent)
            mcb_hsv = _hsv(r_min_cost_digits[s])
            orange_mini_m = cv2.inRange(mcb_hsv, (8, 100, 55), (30, 255, 255))
            if np.count_nonzero(orange_mini_m) >= 0.06 * orange_mini_m.size:
                any_badge = True
                mc_rgb = self._slice(rgb, r_min_cards[s])
                if _rgb_scalar_std(mc_rgb[::2, ::2]) >= 10.0:
                    slot_modes.append("mini")
                    mini_indices.append(s)
                    mini_cost_hsvs[s] = mcb_hsv
                    mini_patches.append(self._slice(rgb, r_min_ports[s]))
                    continue
            slot_modes.append("empty")

        self._last_shop_any_badge = any_badge
        self._last_shop_has_mini = bool(mini_indices)
        has_bank = self._troop_vecs.shape[0] > 0
        full_sims = (
            _extract_patch_features_batch(full_patches) @ self._troop_vecs_T
            if full_patches and has_bank
            else None
        )
        mini_sims = (
            _extract_patch_features_batch(mini_patches) @ self._troop_vecs_T
            if mini_patches and has_bank
            else None
        )
        full_pos = {s: i for i, s in enumerate(full_indices)}
        mini_pos = {s: i for i, s in enumerate(mini_indices)}

        # Stage 1 matching + identify slots needing Stage 2 5-pt cross shift tolerance
        slot_id_conf: dict[int, tuple[str, float]] = {}
        stage2_slots: list[tuple[int, str, tuple[int, int, int, int], np.ndarray]] = []
        for s in range(SHOP_SIZE):
            mode = slot_modes[s]
            if mode == "empty" or not has_bank:
                slot_id_conf[s] = ("unknown", 0.0)
                continue
            if mode == "full" and full_sims is not None:
                base_sim = full_sims[full_pos[s]]
                tid, conf = _best_per_id_grouped(
                    base_sim,
                    self._troop_unique_ids,
                    self._troop_starts,
                    threshold=0.60,
                    margin_threshold=0.08,
                    fallback_id="unknown",
                )
                slot_id_conf[s] = (tid, conf)
                if allow_stage2 and (tid == "unknown" or conf < 0.68):
                    stage2_slots.append((s, "full", r_ports[s], base_sim))
            elif mode == "mini" and mini_sims is not None:
                base_sim = mini_sims[mini_pos[s]]
                tid, conf = _best_per_id_grouped(
                    base_sim,
                    self._troop_unique_ids,
                    self._troop_starts,
                    threshold=0.58,
                    margin_threshold=0.08,
                    fallback_id="unknown",
                )
                slot_id_conf[s] = (tid, conf)

        # Stage 2: single batched 4-neighbor cross (-4,0), (+4,0), (0,-4), (0,+4) for uncertain/shifted slots
        if stage2_slots:
            cross_offsets = ((-4, 0), (4, 0), (0, -4), (0, 4))
            cross_patches: list[np.ndarray] = []
            for _, _, rect, _ in stage2_slots:
                rx0, ry0, rx1, ry1 = rect
                for ox, oy in cross_offsets:
                    sx0 = max(0, min(CLIENT_WIDTH - 1, rx0 + ox))
                    sy0 = max(0, min(CLIENT_HEIGHT - 1, ry0 + oy))
                    sx1 = max(sx0 + 1, min(CLIENT_WIDTH, rx1 + ox))
                    sy1 = max(sy0 + 1, min(CLIENT_HEIGHT, ry1 + oy))
                    cross_patches.append(rgb[sy0:sy1, sx0:sx1])
            cross_sims = _extract_patch_features_batch(cross_patches) @ self._troop_vecs_T
            for k, (s, mode, _, base_sim) in enumerate(stage2_slots):
                combined = np.maximum(base_sim, cross_sims[k * 4 : (k + 1) * 4].max(axis=0))
                thresh = 0.60 if mode == "full" else 0.58
                tid, conf = _best_per_id_grouped(
                    combined,
                    self._troop_unique_ids,
                    self._troop_starts,
                    threshold=thresh,
                    margin_threshold=0.08,
                    fallback_id="unknown",
                )
                if tid != "unknown" or conf > slot_id_conf[s][1]:
                    slot_id_conf[s] = (tid, conf)
                if slot_id_conf[s][0] == "unknown":
                    # Cursor / sparkle occlusion pass: replace bright white cursor pixels with local median
                    port_rect = r_ports[s] if mode == "full" else r_min_ports[s]
                    p_rgb = self._slice(rgb, port_rect)
                    if p_rgb.size > 0:
                        p_hsv = _hsv(port_rect)
                        wh_m = (p_hsv[:, :, 1] <= 30) & (p_hsv[:, :, 2] >= 235)
                        wh_cnt = int(np.count_nonzero(wh_m))
                        if 10 <= wh_cnt <= int(0.18 * wh_m.size) and wh_cnt < wh_m.size:
                            med_rgb = np.median(p_rgb[~wh_m].reshape(-1, 3), axis=0).astype(np.uint8)
                            clean_patch = p_rgb.copy()
                            clean_patch[wh_m] = med_rgb
                            c_sim = self._troop_vecs @ extract_patch_feature(clean_patch)
                            c_tid, c_conf = _best_per_id_grouped(
                                c_sim,
                                self._troop_unique_ids,
                                self._troop_starts,
                                threshold=thresh,
                                margin_threshold=0.08,
                                fallback_id="unknown",
                            )
                            if c_tid == "unknown" and mode == "full":
                                c_tid, c_conf = _best_per_id_grouped(
                                    c_sim,
                                    self._troop_unique_ids,
                                    self._troop_starts,
                                    threshold=0.43,
                                    margin_threshold=0.22,
                                    fallback_id="unknown",
                                )
                            if c_tid != "unknown":
                                slot_id_conf[s] = (c_tid, c_conf)
                    if slot_id_conf[s][0] == "unknown" and mode == "full":
                        m_tid, m_conf = _best_per_id_grouped(
                            combined,
                            self._troop_unique_ids,
                            self._troop_starts,
                            threshold=0.48,
                            margin_threshold=0.22,
                            fallback_id="unknown",
                        )
                        if m_tid != "unknown":
                            slot_id_conf[s] = (m_tid, m_conf)

        # Batch full-slot cost-digit OCR across all active full shop slots
        full_cost_map: dict[int, tuple[int | None, bool, np.ndarray]] = {}
        if full_indices:
            cd_hsv_map: dict[int, np.ndarray] = {}
            cd_boxes_map: dict[int, list[tuple[int, int, int, int, np.ndarray]]] = {}
            all_cd_masks: list[np.ndarray] = []
            cd_ranges: dict[int, tuple[int, int]] = {}
            for s in full_indices:
                cd_rect = r_cost_digits[s]
                cd_hsv = _hsv(cd_rect)
                cd_hsv_map[s] = cd_hsv
                cd_boxes = _segment_glyph_boxes(
                    self._slice(rgb, cd_rect), v_thresh=105, s_max=85, min_h=11, min_area=10, hsv_roi=cd_hsv
                )
                cd_boxes_map[s] = cd_boxes
                if cd_boxes:
                    st_i = len(all_cd_masks)
                    for b in cd_boxes:
                        all_cd_masks.append(b[4])
                    cd_ranges[s] = (st_i, len(all_cd_masks))

            cd_vecs_T = self._allowed_digit_vecs_T.get("2345")
            cd_allowed_chars = self._allowed_digit_chars.get("2345")
            all_cd_sims = (
                _extract_glyph_features_batch(all_cd_masks) @ cd_vecs_T
                if all_cd_masks and cd_vecs_T is not None
                else None
            )
            all_cd_argmax = all_cd_sims.argmax(axis=1).tolist() if all_cd_sims is not None else None
            for s in full_indices:
                cd_boxes = cd_boxes_map[s]
                cost_val: int | None = None
                if cd_boxes and all_cd_sims is not None and all_cd_argmax is not None and cd_allowed_chars is not None:
                    r0, r1 = cd_ranges[s]
                    cd_chars: list[str] = []
                    for i in range(r0, r1):
                        bi = all_cd_argmax[i]
                        if float(all_cd_sims[i, bi]) >= 0.55:
                            cd_chars.append(cd_allowed_chars[bi])
                    if cd_chars:
                        try:
                            cval = int("".join(cd_chars))
                            if 2 <= cval <= 5:
                                cost_val = cval
                        except ValueError:
                            pass
                top_clipped = bool(cd_boxes and any(b[1] <= 1 or (b[3] - b[1]) < 13 for b in cd_boxes))
                full_cost_map[s] = (cost_val, top_clipped, cd_hsv_map[s])

        # Batch 1.22x pop-up & 0.15x slide fallback patches across remaining unknown full slots
        if allow_stage2 and has_bank:
            unknown_full = [s for s in full_indices if slot_id_conf[s][0] == "unknown"]
            if unknown_full:
                anim_patches: list[np.ndarray] = []
                anim_tags: list[tuple[int, str]] = []
                for s in unknown_full:
                    sx0, sy0, sx1, sy1 = r_ports[s]
                    pw, ph = sx1 - sx0, sy1 - sy0
                    px0 = max(0, sx0 - int(round(0.12 * pw)))
                    py0 = max(0, sy0 - int(round(0.17 * ph)))
                    px1 = min(CLIENT_WIDTH, px0 + int(round(1.22 * pw)))
                    py1 = min(CLIENT_HEIGHT, py0 + int(round(1.22 * ph)))
                    anim_patches.append(rgb[py0:py1, px0:px1])
                    anim_tags.append((s, "pop"))
                    s_dy = int(round(0.15 * ph))
                    if sy1 + s_dy <= CLIENT_HEIGHT:
                        anim_patches.append(rgb[sy0 + s_dy : sy1 + s_dy, sx0:sx1])
                        anim_tags.append((s, "slide"))
                anim_sims = _extract_patch_features_batch(anim_patches) @ self._troop_vecs_T
                for k, (s, kind_tag) in enumerate(anim_tags):
                    if slot_id_conf[s][0] != "unknown":
                        continue
                    thresh_a = 0.72 if kind_tag == "pop" else 0.78
                    a_tid, a_conf = _best_per_id_grouped(
                        anim_sims[k],
                        self._troop_unique_ids,
                        self._troop_starts,
                        threshold=thresh_a,
                        margin_threshold=0.08,
                        fallback_id="unknown",
                    )
                    if a_tid != "unknown":
                        slot_id_conf[s] = (a_tid, a_conf)

        # Fallback for full shop cards of quest-unlocked troops absent from the portrait bank:
        # every troop in TROOPS has a 100% unique (origin, role_trait) icon pair at the bottom of its card.
        if self._trait_vecs.shape[0] > 0:
            known_shop_portraits = set(self._troop_unique_ids)
            for s in full_indices:
                if slot_id_conf[s][0] != "unknown":
                    continue
                rl = self._shift_rect_y(self._r_shop_trait_left[s], dy)
                rr = self._shift_rect_y(self._r_shop_trait_right[s], dy)
                vl = extract_trait_feature(self._slice(rgb, rl))
                vr = extract_trait_feature(self._slice(rgb, rr))
                if float(np.linalg.norm(vl)) <= 0.5 or float(np.linalg.norm(vr)) <= 0.5:
                    continue
                t_sims = _bank_sims(np.stack([vl, vr]), self._trait_vecs)
                tl, cl = _best_per_id_grouped(
                    t_sims[0],
                    self._trait_unique_ids,
                    self._trait_starts,
                    threshold=0.68,
                    margin_threshold=0.05,
                    fallback_id="unknown",
                )
                tr, cr = _best_per_id_grouped(
                    t_sims[1],
                    self._trait_unique_ids,
                    self._trait_starts,
                    threshold=0.68,
                    margin_threshold=0.05,
                    fallback_id="unknown",
                )
                if tl == "unknown" or tr == "unknown" or tl == tr:
                    continue
                pair_key = (tl, tr) if tl < tr else (tr, tl)
                cand_tid = _TRAIT_PAIR_TO_TROOP.get(pair_key)
                if cand_tid is None or cand_tid in known_shop_portraits:
                    continue
                c_read = full_cost_map[s][0]
                if c_read is not None and TROOPS[cand_tid].cost != c_read:
                    continue
                slot_id_conf[s] = (cand_tid, round(0.5 * (cl + cr), 3))

        offers: list[ShopOffer] = []
        for s in range(SHOP_SIZE):
            mode = slot_modes[s]
            if mode == "empty":
                offers.append(ShopOffer(slot=s))
                continue

            troop_id, conf = slot_id_conf[s]
            if mode == "full":
                cd_rect = r_cost_digits[s]
                cost, top_clipped, cd_hsv = full_cost_map[s]
                if allow_stage2 and (cost is None or top_clipped):
                    cx0, cy0, cx1, cy1 = cd_rect
                    cw, ch = cx1 - cx0, cy1 - cy0
                    pop_cost_rect = (
                        max(0, cx0 - int(round(0.17 * cw))),
                        max(0, cy0 - int(round(0.64 * ch))),
                        cx1,
                        max(1, cy1 - int(round(0.45 * ch))),
                    )
                    pop_cost = self._read_int(
                        self._slice(rgb, pop_cost_rect),
                        allowed="2345",
                        v_thresh=120,
                        s_max=85,
                        min_h=8,
                        min_area=10,
                        min_val=2,
                        max_val=5,
                    )
                    if pop_cost is not None:
                        cost = pop_cost
                if allow_stage2 and cost is None:
                    cost = self._read_int(
                        self._slice(rgb, cd_rect),
                        allowed="2345",
                        v_thresh=75,
                        s_max=85,
                        min_h=10,
                        min_area=10,
                        min_val=2,
                        max_val=5,
                        hsv_roi=cd_hsv,
                    )
                card_hsv = _hsv(r_cards[s])
                card_v = card_hsv[:, :, 2]
                bright_ratio = float(np.count_nonzero(card_v >= 145)) / float(card_v.size)
                affordable = bright_ratio >= 0.10
                if cost is not None and elixir is not None:
                    if elixir < cost:
                        affordable = False
                    elif not affordable and elixir >= cost and float(np.count_nonzero(card_v >= 120)) >= 0.10 * card_v.size:
                        affordable = True
                elif elixir is not None and elixir < 2:
                    affordable = False
                arr_hsv = _hsv(r_arrows[s])
                arrow_m = cv2.inRange(arr_hsv, (38, 140, 145), (78, 255, 255))
                has_arrow = bool(np.count_nonzero(arrow_m) >= 0.08 * arrow_m.size)
            else:
                mc_hsv = _hsv(r_min_cards[s])
                mc_v = mc_hsv[:, :, 2]
                bright_ratio = float(np.count_nonzero(mc_v >= 145)) / float(mc_v.size)
                vt, sm = (215, 70) if bright_ratio >= 0.15 else (110, 90)
                cost = self._read_int(
                    self._slice(rgb, r_min_cost_digits[s]),
                    allowed="2345",
                    v_thresh=vt,
                    s_max=sm,
                    min_h=5,
                    min_area=6,
                    min_val=2,
                    max_val=5,
                    hsv_roi=mini_cost_hsvs[s],
                )
                affordable = bright_ratio >= 0.10
                if cost is not None and elixir is not None:
                    if elixir < cost:
                        affordable = False
                    elif not affordable and elixir >= cost and float(np.count_nonzero(mc_v >= 120)) >= 0.10 * mc_v.size:
                        affordable = True
                elif elixir is not None and elixir < 2:
                    affordable = False
                has_arrow = False

            offers.append(
                ShopOffer(
                    slot=s,
                    troop_id=troop_id,
                    cost=cost,
                    affordable=bool(affordable),
                    has_upgrade_arrow=bool(has_arrow),
                    confidence=conf,
                )
            )
        return (offers[0], offers[1], offers[2])

    def _read_bench_and_board(
        self,
        rgb: np.ndarray,
        *,
        grass_hsv_2x: np.ndarray | None = None,
        dy: int = 0,
    ) -> tuple[tuple[SlotReading, ...], dict[HexCoord, SlotReading]]:
        bhx0, base_hp_y0, bhx1, base_hp_y1 = self._bench_hp_rect
        hp_y0 = max(0, min(CLIENT_HEIGHT - 2, base_hp_y0 + dy))
        hp_y1 = max(hp_y0 + 1, min(CLIENT_HEIGHT, base_hp_y1 + dy))
        bench_hp_hsv = cv2.cvtColor(rgb[hp_y0:hp_y1, bhx0:bhx1], cv2.COLOR_RGB2HSV)
        cyan_bench = cv2.inRange(bench_hp_hsv, (88, 120, 140), (112, 255, 255))
        wood_bench: np.ndarray | None = None

        bench_raw: list[tuple[bool, int, bool]] = []
        bench_bars = {}
        occ_bench_slots: list[int] = []
        for s in range(BENCH_SIZE):
            sx0, sx1 = self._bench_hp_slices[s]
            cyan_win = cyan_bench[:, sx0:sx1]
            nz_b = cv2.countNonZero(cyan_win) if cyan_win.size else 0
            if nz_b < 20:
                bench_raw.append((False, 1, False))
                continue

            if wood_bench is None:
                bpx0, pl_y0, bpx1, pl_y1 = self._bench_plank_rect
                bench_pl_hsv = cv2.cvtColor(np.ascontiguousarray(rgb[pl_y0:pl_y1:2, bpx0:bpx1:2]), cv2.COLOR_RGB2HSV)
                wood_bench = cv2.inRange(bench_pl_hsv, (10, 40, 95), (24, 135, 255))
            px0, px1 = self._bench_plank_slices[s]
            wood_win = wood_bench[:, px0:px1]
            wood_ratio = float(cv2.countNonZero(wood_win)) / float(wood_win.size) if wood_win.size else 1.0

            # Fast 1D row-sum check avoids connectedComponentsWithStats on standard full bench HP bars
            row_cnts = np.count_nonzero(cyan_win, axis=1)
            ry_peak = int(np.argmax(row_cnts))
            peak_val = int(row_cnts[ry_peak])
            rows_ge4 = int(np.count_nonzero(row_cnts >= 4))
            if rows_ge4 > 18 and peak_val < 28 and not (wood_ratio < 0.45 and rows_ge4 <= 23 and peak_val >= 10):
                # Multi-band vertical spell / dash / orb explosion across >18 rows without a >=28px HP bar
                bench_raw.append((False, 1, False))
                continue
            best_cy0 = -1
            best_cy1 = -1
            rt_b = ry_peak
            while rt_b > 0 and int(row_cnts[rt_b - 1]) >= 4:
                rt_b -= 1
            rb_b = ry_peak
            while rb_b + 1 < cyan_win.shape[0] and int(row_cnts[rb_b + 1]) >= 4:
                rb_b += 1
            peak_band_h = rb_b - rt_b + 1
            if (
                17 <= peak_band_h <= 24
                and rows_ge4 <= 24
                and peak_val >= 10
                and (peak_val >= 18 or wood_ratio < 0.45)
                and int(np.count_nonzero(row_cnts >= 9)) <= 12
            ):
                # Separate 5..8px cyan helmet plume (e.g. tall mounted Dark Prince) touching bottom of HP bar
                plume_th = max(8, min(10, int(0.45 * peak_val)))
                rt_p = ry_peak
                while rt_p > 0 and int(row_cnts[rt_p - 1]) >= plume_th:
                    rt_p -= 1
                rb_p = ry_peak
                while rb_p + 1 < cyan_win.shape[0] and int(row_cnts[rb_p + 1]) >= plume_th:
                    rb_p += 1
                if 2 <= (rb_p - rt_p + 1) <= 13:
                    rt_b, rb_b = rt_p, rb_p
                    peak_band_h = rb_b - rt_b + 1
            if peak_val >= 18 and 2 <= peak_band_h <= 16 and int(row_cnts[rt_b : rb_b + 1].sum()) >= 42:
                best_cy0 = rt_b
                best_cy1 = rb_b + 1
            elif (
                wood_ratio < 0.45
                and peak_val >= 10
                and 3 <= peak_band_h <= 15
                and int(row_cnts[rt_b : rb_b + 1].sum()) >= 24
            ):
                best_cy0 = rt_b
                best_cy1 = rb_b + 1

            if best_cy0 < 0 and peak_band_h <= 16:
                u3_b = cyan_win[max(0, ry_peak - 1) : min(cyan_win.shape[0], ry_peak + 2)].any(axis=0)
                u3_b_cols = np.flatnonzero(u3_b)
                if int(u3_b_cols.size) >= 18 and int(u3_b_cols[-1] - u3_b_cols[0] + 1) >= 22:
                    best_cy0 = max(0, ry_peak - 2)
                    best_cy1 = min(cyan_win.shape[0], ry_peak + 3)

            if best_cy0 < 0 and peak_band_h <= 22 and (wood_ratio < 0.45 or nz_b >= 42):
                nc_b, _, st_b, _ = cv2.connectedComponentsWithStats(cyan_win, connectivity=8, ltype=cv2.CV_16U)
                best_area = 0
                for lbl_b in range(1, nc_b):
                    bw_c = int(st_b[lbl_b, cv2.CC_STAT_WIDTH])
                    bh_c = int(st_b[lbl_b, cv2.CC_STAT_HEIGHT])
                    area_c = int(st_b[lbl_b, cv2.CC_STAT_AREA])
                    is_full_bar = bw_c >= 18 and 2 <= bh_c <= 16 and area_c >= 42
                    is_shield_bar = wood_ratio < 0.45 and bw_c >= 10 and 3 <= bh_c <= 16 and area_c >= 20
                    if (is_full_bar or is_shield_bar) and area_c > best_area:
                        best_area = area_c
                        best_cy0 = int(st_b[lbl_b, cv2.CC_STAT_TOP])
                        best_cy1 = best_cy0 + bh_c

            if best_cy0 < 0:
                bench_raw.append((False, 1, False))
                continue

            stars = 1
            has_item = False
            sub_rows = row_cnts[best_cy0:best_cy1]
            ry = best_cy0 + int(np.argmax(sub_rows))
            cols = np.flatnonzero(cyan_win[ry])
            if cols.size > 0:
                if cols.size == 1 or int(cols[-1] - cols[0] + 1) == int(cols.size):
                    best_x0 = int(cols[0])
                else:
                    splits = np.flatnonzero(np.diff(cols) > 1) + 1
                    starts = np.concatenate(([0], splits))
                    ends = np.concatenate((splits, [cols.size]))
                    best_x0 = int(cols[int(starts[int(np.argmax(ends - starts))])])
                bar_x0 = bhx0 + sx0 + best_x0
                bar_y = hp_y0 + ry
                sr_y0 = max(0, bar_y - 5)
                sr_y1 = min(CLIENT_HEIGHT, bar_y + 10)
                sr_x0 = max(0, bar_x0 - 24)
                if sr_y0 >= hp_y0 and sr_y1 <= hp_y1 and sr_x0 >= bhx0:
                    stars = _classify_stars(bench_hp_hsv[sr_y0 - hp_y0 : sr_y1 - hp_y0, sr_x0 - bhx0 : bar_x0 - bhx0])
                else:
                    sr_rgb = rgb[sr_y0:sr_y1, sr_x0:bar_x0]
                    if sr_rgb.size:
                        stars = _classify_stars(cv2.cvtColor(sr_rgb, cv2.COLOR_RGB2HSV))
                has_item = bool(_detect_board_item(rgb, bar_x0, bar_y))
            if not cols.size:
                bench_raw.append((False, 1, False))
                continue
            if s == BENCH_SIZE - 1 and getattr(self, "_cached_arena_modifier", None) == "pandoras_bench":
                # The portal pulses cyan below the bench. A real reserve has a horizontal
                # health bar above the tile, not just a bright connected component.
                if peak_val < 25 or np.count_nonzero(sub_rows >= 20) < 2:
                    bench_raw.append((False, 1, False))
                    continue
            bench_bars[s] = (bar_x0, bar_y)
            bench_raw.append((True, stars, bool(has_item)))
            occ_bench_slots.append(s)

        # Board hexes (4x5): fast 2x-strided active-band pre-filter + 1x connected components
        board_out: dict[HexCoord, SlotReading] = {}
        board_occ_items: list[tuple[HexCoord, int, int, int, bool]] = []
        bbx0, bby0, bbx1, bby1 = self._board_hp_bbox
        board_rgb_sub = rgb[bby0:bby1:2, bbx0:bbx1:2]
        # Fast uint8-safe cyan-blue pre-check (B >= 130 and B - R >= 40) isolates active HP bar strips
        b_ch = board_rgb_sub[:, :, 2]
        r_ch = board_rgb_sub[:, :, 0]
        blue_sub = (b_ch >= 130) & (b_ch > r_ch) & ((b_ch - r_ch) >= 40)
        row_act = blue_sub.sum(axis=1) >= 2
        if bool(np.any(row_act)):
            if row_act.size > 1:
                row_act = row_act.copy()
                row_act[:-1] |= row_act[1:]
                row_act[1:] |= row_act[:-1]
                row_act[:-1] |= row_act[1:]
                row_act[1:] |= row_act[:-1]
            padded = np.empty(row_act.size + 2, dtype=np.bool_)
            padded[0] = False
            padded[1:-1] = row_act
            padded[-1] = False
            edges = np.flatnonzero(padded[1:] != padded[:-1])

            raw_segs: list[list[int]] = []
            strip_hsvs: list[tuple[int, int, int, int, np.ndarray, np.ndarray]] = []
            for bi in range(0, edges.size, 2):
                rs0 = int(edges[bi])
                rs1 = int(edges[bi + 1])
                col_idx = np.flatnonzero(blue_sub[rs0:rs1].any(axis=0))
                if col_idx.size < 2:
                    continue
                sy_abs0 = max(bby0, bby0 + 2 * rs0)
                sy_abs1 = min(bby1, bby0 + 2 * rs1 + 2)
                sx_abs0 = max(bbx0, bbx0 + 2 * int(col_idx[0]) - 4)
                sx_abs1 = min(bbx1, bbx0 + 2 * int(col_idx[-1]) + 6)
                if (sx_abs1 - sx_abs0) < 20 or (sy_abs1 - sy_abs0) < 1:
                    continue
                strip_hsv = cv2.cvtColor(rgb[sy_abs0:sy_abs1, sx_abs0:sx_abs1], cv2.COLOR_RGB2HSV)
                strip_cyan = cv2.inRange(strip_hsv, (88, 120, 140), (112, 255, 255))
                if cv2.countNonZero(strip_cyan) < 15:
                    continue
                s_idx = len(strip_hsvs)
                strip_hsvs.append((sx_abs0, sy_abs0, sx_abs1, sy_abs1, strip_hsv, strip_cyan))
                nc_bd, _, st_bd, _ = cv2.connectedComponentsWithStats(
                    strip_cyan, connectivity=8, ltype=cv2.CV_16U
                )
                if nc_bd <= 1:
                    continue
                st_fg = st_bd[1:]
                keep_cc = (
                    np.flatnonzero(
                        (st_fg[:, cv2.CC_STAT_AREA] >= 8)
                        & (st_fg[:, cv2.CC_STAT_WIDTH] >= 4)
                        & (st_fg[:, cv2.CC_STAT_WIDTH] <= 60)
                    )
                    + 1
                )
                for idx_c in keep_cc.tolist():
                    cx0 = int(st_bd[idx_c, cv2.CC_STAT_LEFT])
                    cy0 = int(st_bd[idx_c, cv2.CC_STAT_TOP])
                    cw = int(st_bd[idx_c, cv2.CC_STAT_WIDTH])
                    ch = int(st_bd[idx_c, cv2.CC_STAT_HEIGHT])
                    ca = int(st_bd[idx_c, cv2.CC_STAT_AREA])
                    if ch > 16:
                        # Reject tall orbs / invisibility circles unless a thin <=15px HP bar peak exists
                        sub_rs = strip_cyan[cy0 : cy0 + ch, cx0 : cx0 + cw].sum(axis=1)
                        pk = int(np.argmax(sub_rs))
                        if int(sub_rs[pk]) < 2800:
                            continue
                        rt = pk
                        while rt > 0 and int(sub_rs[rt - 1]) >= 1530:
                            rt -= 1
                        rb = pk
                        while rb + 1 < ch and int(sub_rs[rb + 1]) >= 1530:
                            rb += 1
                        if (rb - rt + 1) > 15:
                            continue
                        cy0 = cy0 + rt
                        ch = rb - rt + 1
                    raw_segs.append(
                        [sx_abs0 + cx0, sy_abs0 + cy0, sx_abs0 + cx0 + cw, sy_abs0 + cy0 + ch, ca, s_idx]
                    )

            # Reunite same-bar horizontal fragments split by an overlapping trait/ability icon (gap <= 12px)
            if len(raw_segs) > 1:
                raw_segs.sort(key=lambda seg: (seg[5], seg[1], seg[0]))
                merged_segs: list[list[int]] = []
                for seg in raw_segs:
                    did_merge = False
                    for prev in merged_segs:
                        if (
                            prev[5] == seg[5]
                            and abs((seg[1] + seg[3]) - (prev[1] + prev[3])) <= 8
                            and -2 <= (seg[0] - prev[2]) <= 12
                            and (max(prev[2], seg[2]) - min(prev[0], seg[0])) <= 56
                            and (max(prev[3], seg[3]) - min(prev[1], seg[1])) <= 16
                        ):
                            prev[0] = min(prev[0], seg[0])
                            prev[1] = min(prev[1], seg[1])
                            prev[2] = max(prev[2], seg[2])
                            prev[3] = max(prev[3], seg[3])
                            prev[4] += seg[4]
                            did_merge = True
                            break
                    if not did_merge:
                        merged_segs.append(seg)
                raw_segs = merged_segs

            board_cands: list[tuple[int, HexCoord, int, int, int, bool]] = []
            for sx0_abs, sy0_abs, sx1_abs, sy1_abs, _, s_idx in raw_segs:
                bw_seg = sx1_abs - sx0_abs
                bh_seg = sy1_abs - sy0_abs
                if not (20 <= bw_seg <= 58 and 1 <= bh_seg <= 16):
                    continue
                sx_abs0, sy_abs0, sx_abs1, sy_abs1, strip_hsv, strip_cyan = strip_hsvs[s_idx]
                ly0 = sy0_abs - sy_abs0
                ly1 = sy1_abs - sy_abs0
                lx0 = sx0_abs - sx_abs0
                lx1 = sx1_abs - sx_abs0
                sub_c = strip_cyan[ly0:ly1, lx0:lx1]
                rsums = sub_c.sum(axis=1)
                rcnts = np.count_nonzero(sub_c, axis=1)
                bry = int(np.argmax(rsums))
                if int(np.count_nonzero(rcnts >= 14)) < 2 and int(rcnts[bry]) < 24:
                    continue
                sh_strip = strip_cyan.shape[0]
                u3 = strip_cyan[max(0, ly0 + bry - 1) : min(sh_strip, ly0 + bry + 2), lx0:lx1].any(axis=0)
                u3_cols = np.flatnonzero(u3)
                if u3_cols.size == 0:
                    continue
                u3_cnt = int(u3_cols.size)
                u3_span = int(u3_cols[-1] - u3_cols[0] + 1)
                if not ((int(rsums[bry]) >= 2800 and u3_span >= 20) or (u3_cnt >= 15 and u3_span >= 22)):
                    continue
                if u3_cnt < int(0.62 * u3_span) or (u3_cols.size > 1 and int(np.count_nonzero(np.diff(u3_cols) > 4)) > 1):
                    continue
                if u3_span < 28:
                    rx0_e = sx0_abs + int(u3_cols[-1]) + 1
                    rx1_e = min(CLIENT_WIDTH, sx0_abs + int(u3_cols[0]) + 38)
                    ry0_e = max(0, sy0_abs + bry - 1)
                    ry1_e = min(CLIENT_HEIGHT, sy0_abs + bry + 2)
                    if (rx1_e - rx0_e) >= 6 and ry1_e > ry0_e:
                        r_ext = rgb[ry0_e:ry1_e, rx0_e:rx1_e]
                        ext_mx = r_ext.max(axis=2)
                        ext_mn = r_ext.min(axis=2)
                        track_or_shield = int(
                            np.count_nonzero((ext_mx <= 92) | ((ext_mn >= 148) & ((ext_mx - ext_mn) <= 55)))
                        )
                        if track_or_shield < int(0.28 * ext_mx.size):
                            continue

                bar_x0 = sx0_abs + int(u3_cols[0])
                bar_y = sy0_abs + bry
                sr_y0 = max(0, bar_y - 5)
                sr_y1 = min(CLIENT_HEIGHT, bar_y + 10)
                sr_x0 = max(0, bar_x0 - 24)
                sr_rgb = rgb[sr_y0:sr_y1, sr_x0:bar_x0]
                if sr_rgb.size == 0 or _rgb_scalar_std(sr_rgb) < 12.0:
                    continue
                if sr_y0 >= sy_abs0 and sr_y1 <= sy_abs1 and sr_x0 >= sx_abs0 and bar_x0 <= sx_abs1:
                    stars_b = _classify_stars(
                        strip_hsv[sr_y0 - sy_abs0 : sr_y1 - sy_abs0, sr_x0 - sx_abs0 : bar_x0 - sx_abs0]
                    )
                else:
                    stars_b = _classify_stars(cv2.cvtColor(sr_rgb, cv2.COLOR_RGB2HSV))
                if stars_b is None:
                    continue
                has_item = bool(_detect_board_item(rgb, bar_x0, bar_y))

                for r in range(GRID_ROWS):
                    row_px = self._hex_px[r]
                    for c in range(GRID_COLS):
                        cx, cy = row_px[c]
                        if abs((bar_x0 + 13) - cx) <= 38 and 38 <= (cy - bar_y) <= 114:
                            dist2 = ((bar_x0 + 13) - cx) ** 2 + ((bar_y + 66) - cy) ** 2
                            board_cands.append((dist2, HexCoord(r, c), bar_x0, bar_y, stars_b, has_item))

            if board_cands:
                board_cands.sort(key=lambda item: item[0])
                accepted_bars: list[tuple[int, int]] = []
                used_hexes: set[HexCoord] = set()
                for _, coord, bx0, by0, stars_b, hi in board_cands:
                    if any((ax - 14) <= bx0 <= (ax + 38) and abs(by0 - ay) <= 10 for ax, ay in accepted_bars):
                        continue
                    if coord in used_hexes:
                        continue
                    accepted_bars.append((bx0, by0))
                    used_hexes.add(coord)
                    board_occ_items.append((coord, bx0, by0, stars_b, hi))
                board_occ_items.sort(key=lambda item: item[0])

        # Single combined feature extraction batch for occupied bench + board 3D sprites
        bench_tids: dict[int, str | None] = {}
        board_tids: dict[HexCoord, str | None] = {}
        want_bench = bool(occ_bench_slots and self._bench_troop_vecs.shape[0] > 0)
        want_board = bool(board_occ_items and self._board_troop_vecs.shape[0] > 0)
        if want_bench or want_board:
            combined_patches: list[np.ndarray] = []
            n_bench_p = 0
            if want_bench:
                for s in occ_bench_slots:
                    combined_patches.append(self._slice(rgb, self._r_bench_sprites[s]))
                n_bench_p = len(combined_patches)
            if want_board:
                for _, bar_x0, bar_y, _, _ in board_occ_items:
                    bcx = bar_x0 + 18
                    py0 = max(0, bar_y + 8)
                    py1 = min(CLIENT_HEIGHT, bar_y + 72)
                    px0 = max(0, bcx - 24)
                    px1 = min(CLIENT_WIDTH, bcx + 24)
                    combined_patches.append(rgb[py0:py1, px0:px1])
            all_feats = _extract_patch_features_batch(combined_patches)
            if want_bench:
                b_sims = _bank_sims(all_feats[:n_bench_p], self._bench_troop_vecs)
                b_occ_sims = _bank_sims(all_feats[:n_bench_p], self._bench_occ_vecs)
                b_mod_sims: np.ndarray | None = None
                mod_active = self._cached_arena_modifier in ("building_training", "trait_dummy")
                has_b_mods = self._board_mod_vecs_T.shape[1] > 0
                for k, s in enumerate(occ_bench_slots):
                    tid, b_conf = _best_per_id_grouped(
                        b_sims[k],
                        self._bench_troop_unique_ids,
                        self._bench_troop_starts,
                        threshold=0.68,
                        margin_threshold=0.05,
                        fallback_id="unknown",
                    )
                    chosen_tid = tid if tid in TROOPS else None
                    if chosen_tid is not None and _occlusion_veto(b_conf, b_occ_sims[k]):
                        chosen_tid = None
                    if has_b_mods and (chosen_tid is None or mod_active):
                        if b_mod_sims is None:
                            b_mod_sims = all_feats[:n_bench_p] @ self._board_mod_vecs_T
                        m_tid, m_conf = _best_per_id_grouped(
                            b_mod_sims[k],
                            self._board_mod_unique_ids,
                            self._board_mod_starts,
                            threshold=0.75,
                            margin_threshold=0.05,
                            fallback_id="unknown",
                        )
                        if m_tid != "unknown" and is_board_modifier(m_tid) and (
                            chosen_tid is None or m_conf >= b_conf + 0.05
                        ):
                            chosen_tid = m_tid
                    bench_tids[s] = chosen_tid
            if want_board:
                bd_sims = _bank_sims(all_feats[n_bench_p:], self._board_troop_vecs)
                bd_occ_sims = _bank_sims(all_feats[n_bench_p:], self._board_occ_vecs)
                for k, (coord, _, _, _, _) in enumerate(board_occ_items):
                    tid, bd_conf = _best_per_id_grouped(
                        bd_sims[k],
                        self._board_troop_unique_ids,
                        self._board_troop_starts,
                        threshold=0.60,
                        margin_threshold=0.05,
                        fallback_id="unknown",
                    )
                    if tid != "unknown" and _occlusion_veto(bd_conf, bd_occ_sims[k]):
                        tid = "unknown"
                    if tid != "unknown" and (tid in TROOPS or is_board_modifier(tid)):
                        board_tids[coord] = tid
                    else:
                        board_tids[coord] = None
            if self.capture_unit_patches:
                if want_bench:
                    for k, s in enumerate(occ_bench_slots):
                        self.last_unit_patches.append(
                            ("bench", s, combined_patches[k].copy(), bench_raw[s][1], bench_tids.get(s))
                        )
                if want_board:
                    for k, (coord, _, _, stars_b, _) in enumerate(board_occ_items):
                        self.last_unit_patches.append(
                            ("board", coord, combined_patches[n_bench_p + k].copy(), stars_b, board_tids.get(coord))
                        )

        bench_out: list[SlotReading] = []
        for s in range(BENCH_SIZE):
            occ, st, hi = bench_raw[s]
            if not occ:
                bench_out.append(SlotReading(occupied=False))
            else:
                bx, by = bench_bars[s]
                tid = _check_troop_sprite(rgb, bx, by, bench_tids.get(s))
                bench_out.append(SlotReading(True, st, tid, bool(hi), card_level=_read_card_level(rgb, bx, by)))

        for coord, bx, by, stars_b, has_item in board_occ_items:
            board_out[coord] = SlotReading(
                occupied=True,
                stars=stars_b,
                troop_id=_check_troop_sprite(rgb, bx, by, board_tids.get(coord)),
                card_level=_read_card_level(rgb, bx, by),
                has_item=has_item,
            )

        return tuple(bench_out), board_out

    def _read_scouting_bench_count(self, rgb: np.ndarray, *, damage_panel_open: bool = False) -> int:
        """Count occupied '?' purple opponent bench slots during SCOUTING."""
        bx0, by0, bx1, by1 = self._r_scouted_bench_bbox
        roi = rgb[by0:by1:2, bx0:bx1:2]
        if roi.size == 0:
            return 0
        sb_hsv = cv2.cvtColor(np.ascontiguousarray(roi), cv2.COLOR_RGB2HSV)
        purp_m = cv2.inRange(sb_hsv, (118, 35, 50), (168, 255, 255))
        count = 0
        for s, rect in enumerate(self._r_scouted_bench):
            if s == 0 and damage_panel_open:
                continue
            rx0 = max(0, (rect[0] - bx0) // 2)
            ry0 = max(0, (rect[1] - by0) // 2)
            rx1 = min(purp_m.shape[1], max(rx0 + 1, (rect[2] - bx0) // 2))
            ry1 = min(purp_m.shape[0], max(ry0 + 1, (rect[3] - by0) // 2))
            win = purp_m[ry0:ry1, rx0:rx1]
            if win.size > 0 and (float(np.count_nonzero(win)) / float(win.size)) >= 0.14:
                count += 1
        return max(0, min(BENCH_SIZE, count))

    def _allowed_tiles_for_modifier(self, modifier: str | None = None) -> frozenset[str] | None:
        mod = self._cached_arena_modifier if modifier is None else modifier
        if mod is None:
            return None
        if mod == "tile_training":
            return frozenset({"jump"})
        if mod == "cursed_tile":
            return frozenset({"cursed"})
        if mod == "invisibility_tile":
            return frozenset({"invisibility"})
        return frozenset()

    def _detect_scouted_special_tiles(
        self, sb_hsv: np.ndarray, sx0: int, sy0: int
    ) -> dict[HexCoord, str]:
        """Detect Jump, Cursed, and Invisibility special tiles on the scouted opponent arena."""
        if sb_hsv.size == 0 or sb_hsv.shape[0] < 4 or sb_hsv.shape[1] < 4:
            return {}
        allowed = self._allowed_tiles_for_modifier()
        if allowed is not None and not allowed:
            return {}
        allow_j = allowed is None or "jump" in allowed
        allow_c = allowed is None or "cursed" in allowed
        allow_i = allowed is None or "invisibility" in allowed
        hsv_2x = sb_hsv[::2, ::2]
        jump_m = cv2.inRange(hsv_2x, (54, 70, 175), (85, 255, 255)) if allow_j else None
        cursed_m = cv2.inRange(hsv_2x, (128, 85, 130), (168, 255, 255)) if allow_c else None
        invis_m = cv2.inRange(hsv_2x, (88, 70, 175), (118, 255, 255)) if allow_i else None
        has_j = jump_m is not None and cv2.countNonZero(jump_m) >= 25
        has_c = cursed_m is not None and cv2.countNonZero(cursed_m) >= 25
        has_i = invis_m is not None and cv2.countNonZero(invis_m) >= 25
        if not (has_j or has_c or has_i):
            return {}
        h2, w2 = hsv_2x.shape[:2]
        out: dict[HexCoord, str] = {}
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                hx, hy = self._scout_hex_px[r][c]
                rx0 = max(0, (hx - 18 - sx0) // 2)
                rx1 = min(w2, (hx + 18 - sx0) // 2)
                ry0 = max(0, (hy - 20 - sy0) // 2)
                ry1 = min(h2, (hy + 12 - sy0) // 2)
                if rx1 <= rx0 or ry1 <= ry0:
                    continue
                slice_w = rx1 - rx0
                area = float(slice_w * (ry1 - ry0))
                best_type: str | None = None
                best_ratio = 0.0
                if has_j and jump_m is not None:
                    jr = float(cv2.countNonZero(jump_m[ry0:ry1, rx0:rx1])) / area
                    if jr >= 0.20 and jr > best_ratio:
                        best_type, best_ratio = "jump", jr
                if has_c and cursed_m is not None:
                    cw = cursed_m[ry0:ry1, rx0:rx1]
                    cr = float(cv2.countNonZero(cw)) / area
                    if cr >= 0.25 and cr > best_ratio:
                        xs_c = np.nonzero(cw)[1]
                        if xs_c.size > 0 and int(xs_c.max() - xs_c.min()) >= max(10, int(0.60 * slice_w)):
                            best_type, best_ratio = "cursed", cr
                if has_i and invis_m is not None:
                    iw = invis_m[ry0:ry1, rx0:rx1]
                    icnt = cv2.countNonZero(iw)
                    ir = float(icnt) / area
                    if ir >= 0.45 and ir > best_ratio:
                        ys_i, xs_i = np.nonzero(iw)
                        if (
                            ys_i.size > 0
                            and int(ys_i.max() - ys_i.min()) >= 6
                            and int(xs_i.max() - xs_i.min()) >= max(10, int(0.60 * slice_w))
                        ):
                            best_type, best_ratio = "invisibility", ir
                if best_type is not None:
                    out[HexCoord(r, c)] = best_type
        return out

    def _score_left_trait_row(
        self,
        t_sim_row: np.ndarray | None,
        p_sim_row: np.ndarray | None,
        s_sim_row: np.ndarray | None,
        *,
        is_lit: bool,
        allow_six: bool | None = None,
        excluded: set[str] | None = None,
    ) -> tuple[str | None, float]:
        """Pick best trait_id from precomputed batched similarity rows."""
        scores: dict[str, float] = {}
        if is_lit and t_sim_row is not None and len(self._trait_unique_ids) > 0:
            t_max = np.maximum.reduceat(t_sim_row, self._trait_starts)
            for i_u, tid in enumerate(self._trait_unique_ids):
                scores[tid] = float(t_max[i_u])

        if p_sim_row is not None and s_sim_row is not None and len(self._left_trait_unique_ids) > 0:
            p_max = np.maximum.reduceat(p_sim_row, self._left_trait_starts)
            sh_max = np.maximum.reduceat(s_sim_row, self._left_trait_starts)
            for i_u, tid in enumerate(self._left_trait_unique_ids):
                p_best = float(p_max[i_u])
                sh_best = float(sh_max[i_u])
                patch_score = p_best if is_lit else max(p_best, 0.45 * p_best + 0.55 * sh_best)
                prev = scores.get(tid)
                if prev is not None:
                    scores[tid] = max(patch_score, 0.45 * prev + 0.55 * patch_score)
                else:
                    scores[tid] = patch_score

        if not scores:
            return None, 0.0

        best_tid: str | None = None
        best_sc = -1e9
        second_sc = -1e9
        for tid, sc in scores.items():
            if tid not in TRAITS:
                continue
            if excluded and tid in excluded:
                continue
            if allow_six is True and 6 not in TRAITS[tid].thresholds:
                continue
            if sc > best_sc:
                second_sc = best_sc
                best_sc = sc
                best_tid = tid
            elif sc > second_sc:
                second_sc = sc

        min_th = 0.62 if is_lit else 0.58
        min_margin = 0.035 if is_lit else 0.04
        if best_tid is None or best_sc < min_th:
            return None, max(0.0, best_sc)
        if second_sc > -1e8 and best_sc < 0.86 and (best_sc - second_sc) < min_margin:
            return None, best_sc
        return best_tid, best_sc

    def _match_left_trait_icon(
        self,
        icon24: np.ndarray,
        icon26: np.ndarray,
        *,
        is_lit: bool,
        allow_six: bool | None = None,
        excluded: set[str] | None = None,
    ) -> tuple[str | None, float]:
        """Single-icon convenience wrapper around _score_left_trait_row."""
        t_row: np.ndarray | None = None
        if is_lit and self._trait_vecs.shape[0] > 0:
            tv = extract_trait_feature(icon24)
            if float(np.linalg.norm(tv)) > 0.5:
                t_row = _bank_sims(tv[None, :], self._trait_vecs)[0]
        p_row: np.ndarray | None = None
        s_row: np.ndarray | None = None
        if self._left_trait_vecs.shape[0] > 0:
            pv = extract_patch_feature(icon26)
            p_row = _bank_sims(pv[None, :], self._left_trait_vecs)[0]
            sv = pv[:512].copy()
            sn = float(np.linalg.norm(sv))
            if sn > 1e-8:
                sv *= 1.0 / sn
            s_row = _bank_sims(sv[None, :], self._left_trait_shape_vecs)[0]
        return self._score_left_trait_row(
            t_row,
            p_row,
            s_row,
            is_lit=is_lit,
            allow_six=allow_six,
            excluded=excluded,
        )

    def _ocr_left_trait_counters_batch(
        self, badges: list[np.ndarray]
    ) -> list[tuple[int | None, int | None]]:
        """Vectorized single-batch OCR of (N, M) across all lit left-panel trait badges."""
        if not badges or not self._digit_chars:
            return [(None, None)] * len(badges)
        vecs_n_T = self._allowed_digit_vecs_T.get("234567")
        chars_n = self._allowed_digit_chars.get("234567")
        vecs_m_T = self._allowed_digit_vecs_T.get("46")
        chars_m = self._allowed_digit_chars.get("46")
        if vecs_n_T is None or chars_n is None:
            return [(None, None)] * len(badges)

        n_masks: list[np.ndarray] = []
        n_meta: list[tuple[int, int]] = []
        m_masks: list[np.ndarray] = []
        m_meta: list[tuple[int, int]] = []

        for b_idx, badge in enumerate(badges):
            if badge.shape[0] < 8 or badge.shape[1] < 20:
                continue
            left_mx = badge[:, :10].max(axis=2)
            for v_th in (160, 142):
                m_left = (left_mx >= v_th).astype(np.uint8)
                if int(m_left.sum()) < 5:
                    continue
                nc, _, st, _ = cv2.connectedComponentsWithStats(m_left, connectivity=8, ltype=cv2.CV_16U)
                added = False
                for idx in range(1, nc):
                    x, y, w, h, area = st[idx]
                    if 5 <= h and 2 <= w <= 11 and area >= 5:
                        n_masks.append(m_left[int(y) : int(y + h), int(x) : int(x + w)])
                        n_meta.append((b_idx, int(area)))
                        added = True
                if added:
                    break

            if vecs_m_T is not None and chars_m is not None:
                right_sub = badge[:, 11:]
                for r_arr in (right_sub.min(axis=2), right_sub.max(axis=2)):
                    m_right = (r_arr >= 165).astype(np.uint8)
                    if int(m_right.sum()) < 5:
                        continue
                    nc, _, st, _ = cv2.connectedComponentsWithStats(m_right, connectivity=8, ltype=cv2.CV_16U)
                    added_r = False
                    for idx in range(1, nc):
                        x, y, w, h, area = st[idx]
                        if 5 <= h and 2 <= w <= 11 and area >= 5:
                            m_masks.append(m_right[int(y) : int(y + h), int(x) : int(x + w)])
                            m_meta.append((b_idx, int(area)))
                            added_r = True
                    if added_r:
                        break

        best_n: list[tuple[int | None, float]] = [(None, 0.0)] * len(badges)
        if n_masks:
            n_sims = _extract_glyph_features_batch(n_masks) @ vecs_n_T
            for idx_m, (b_idx, area) in enumerate(n_meta):
                bi = int(n_sims[idx_m].argmax())
                sc = float(n_sims[idx_m, bi])
                eff = sc + 0.004 * min(area, 25)
                if sc >= 0.46 and eff > best_n[b_idx][1]:
                    best_n[b_idx] = (int(chars_n[bi]), eff)

        best_m: list[tuple[int | None, float]] = [(None, 0.0)] * len(badges)
        if m_masks and vecs_m_T is not None and chars_m is not None:
            m_sims = _extract_glyph_features_batch(m_masks) @ vecs_m_T
            for idx_m, (b_idx, area) in enumerate(m_meta):
                bi = int(m_sims[idx_m].argmax())
                sc = float(m_sims[idx_m, bi])
                eff = sc + 0.004 * min(area, 25)
                if sc >= 0.46 and eff > best_m[b_idx][1]:
                    best_m[b_idx] = (int(chars_m[bi]), eff)

        out: list[tuple[int | None, int | None]] = []
        for b_idx in range(len(badges)):
            n_val = best_n[b_idx][0]
            m_val = best_m[b_idx][0]
            if n_val is not None and m_val == 4 and n_val > 5:
                n_val = 3 if n_val == 6 else 2
            elif n_val is not None and m_val == 6 and n_val < 4:
                m_val = 4
            out.append((n_val, m_val))
        return out

    def _read_active_trait_counts(self, rgb: np.ndarray) -> dict[str, int]:
        """Fast batched reader (<0.8ms) for left-panel active & 1/2 trait counters in DEPLOY."""
        if self._trait_vecs.shape[0] == 0 and self._left_trait_vecs.shape[0] == 0:
            return {}

        circ24 = _trait_circle_mask(24, 24)
        rows_data: list[tuple[bool, np.ndarray, np.ndarray, np.ndarray]] = []
        saw_any = False

        y_top = 350
        y_bot = min(CLIENT_HEIGHT, 840)
        if y_bot <= y_top or rgb.shape[1] < 63:
            return {}
        strip = rgb[y_top:y_bot, 22:63]
        s_r = strip[:, :, 0]
        s_g = strip[:, :, 1]
        s_b = strip[:, :, 2]
        strip_mx = np.maximum(np.maximum(s_r, s_g), s_b)
        strip_mn = np.minimum(np.minimum(s_r, s_g), s_b)

        for k in range(11):
            cy0 = int(round(826.5 - 43.33 * k))
            if cy0 - 22 < y_top or cy0 + 10 > y_bot:
                break
            ry = cy0 - y_top
            b_mx = strip_mx[ry - 2 : ry + 10, 19:41]
            if b_mx.shape != (12, 22):
                break
            d_bg = int(np.count_nonzero(b_mx <= 68))
            if d_bg < 36:
                if not saw_any and k == 0:
                    continue
                break
            icon26 = strip[ry - 22 : ry + 4, 0:26]
            if icon26.shape != (26, 26, 3):
                break
            if _rgb_scalar_std(icon26) < 18.0:
                if saw_any:
                    break
                continue

            b_mn = strip_mn[ry - 2 : ry + 10, 19:41]
            ic_mx = strip_mx[ry - 21 : ry + 3, 1:25]
            ic_mn = strip_mn[ry - 21 : ry + 3, 1:25]
            colored_px = int(np.count_nonzero(circ24 & ((ic_mx - ic_mn) >= 35) & (ic_mx >= 85)))
            w_right = int(np.count_nonzero(b_mn[:, 11:] >= 160))
            v_right = int(np.count_nonzero(b_mx[:, 11:] >= 160))
            v_left = int(np.count_nonzero(b_mx[:, :10] >= 145))
            g_mid = int(np.count_nonzero((b_mn >= 95) & (b_mx <= 215)))

            is_lit = colored_px >= 24 and v_left >= 5 and (w_right >= 8 or v_right >= 10)
            is_unlit = (
                (not is_lit)
                and w_right <= 8
                and v_left <= 12
                and d_bg >= 48
                and (g_mid >= 16 or w_right >= 4)
            )
            if not is_lit and not is_unlit:
                if saw_any:
                    break
                continue

            saw_any = True
            badge = strip[ry - 2 : ry + 10, 19:41]
            icon24 = strip[ry - 21 : ry + 3, 1:25]
            rows_data.append((is_lit, badge, icon24, icon26))

        if not rows_data:
            return {}

        n_rows = len(rows_data)
        p_sims: np.ndarray | None = None
        s_sims: np.ndarray | None = None
        if self._left_trait_vecs.shape[0] > 0:
            p_feats = _extract_patch_features_batch([r[3] for r in rows_data])
            p_sims = _bank_sims(p_feats, self._left_trait_vecs)
            s_feats = p_feats[:, :512].copy()
            s_norms = np.sqrt((s_feats * s_feats).sum(axis=1, keepdims=True))
            s_feats *= np.where(s_norms > 1e-8, 1.0 / np.maximum(s_norms, 1e-8), 0.0)
            s_sims = _bank_sims(s_feats, self._left_trait_shape_vecs)

        lit_indices = [idx for idx, r in enumerate(rows_data) if r[0]]
        t_sims_map: dict[int, np.ndarray] = {}
        nm_map: dict[int, tuple[int | None, int | None]] = {}
        if lit_indices:
            nm_list = self._ocr_left_trait_counters_batch([rows_data[i][1] for i in lit_indices])
            for pos_i, row_i in enumerate(lit_indices):
                nm_map[row_i] = nm_list[pos_i]
            if self._trait_vecs.shape[0] > 0:
                lit_icons_stack = np.vstack([rows_data[i][2] for i in lit_indices])
                lit_hsv_stack = cv2.cvtColor(lit_icons_stack, cv2.COLOR_RGB2HSV)
                t_vecs: list[np.ndarray] = []
                t_valid_rows: list[int] = []
                for pos_i, row_i in enumerate(lit_indices):
                    ic24 = rows_data[row_i][2]
                    hsv24 = lit_hsv_stack[pos_i * 24 : (pos_i + 1) * 24]
                    tv = extract_trait_feature(ic24, hsv_patch=hsv24)
                    if float(np.linalg.norm(tv)) > 0.5:
                        t_vecs.append(tv)
                        t_valid_rows.append(row_i)
                if t_vecs:
                    t_mat = _bank_sims(np.stack(t_vecs), self._trait_vecs)
                    for pos_i, row_i in enumerate(t_valid_rows):
                        t_sims_map[row_i] = t_mat[pos_i]

        counts: dict[str, int] = {}
        used_traits: set[str] = set()
        for row_i in range(n_rows):
            is_lit = rows_data[row_i][0]
            p_row = p_sims[row_i] if p_sims is not None else None
            s_row = s_sims[row_i] if s_sims is not None else None
            if is_lit:
                n_val, m_val = nm_map.get(row_i, (None, None))
                if n_val is None:
                    n_val = 4 if m_val == 6 else 2
                tid, _ = self._score_left_trait_row(
                    t_sims_map.get(row_i),
                    p_row,
                    s_row,
                    is_lit=True,
                    allow_six=(m_val == 6),
                    excluded=used_traits,
                )
                if tid is not None:
                    if 6 not in TRAITS[tid].thresholds and n_val > 5:
                        n_val = 4
                    counts[tid] = max(2, int(n_val))
                    used_traits.add(tid)
            else:
                tid, _ = self._score_left_trait_row(
                    None,
                    p_row,
                    s_row,
                    is_lit=False,
                    allow_six=False,
                    excluded=used_traits,
                )
                if tid is not None:
                    counts[tid] = 1
                    used_traits.add(tid)

        return counts

    def _read_scouting_board_and_traits(
        self, rgb: np.ndarray, *, out_special_tiles: dict[HexCoord, str] | None = None
    ) -> tuple[tuple[str, ...], dict[HexCoord, SlotReading]]:
        """Read opponent active left-column traits and upper-arena red-HP board units during SCOUTING."""
        active_traits: list[str] = []
        # First use the 43px grid shared by the badge and icon classifiers.
        # The older 47px grid can confidently match one wrong icon (e.g.
        # Noble for Assassin) and would suppress the rest of the real column.
        if self._trait_vecs.shape[0] > 0 or self._left_trait_vecs.shape[0] > 0:
            circ24 = _trait_circle_mask(24, 24)
            scout_rows: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for k in range(8):
                cy0 = int(round(371.5 + 43.33 * k))
                if cy0 - 22 < 0 or cy0 + 10 > CLIENT_HEIGHT:
                    break
                badge = rgb[cy0 - 3 : cy0 + 10, 41:63]
                icon24 = rgb[cy0 - 21 : cy0 + 3, 23:47]
                icon26 = rgb[cy0 - 22 : cy0 + 4, 22:48]
                if badge.size == 0 or icon26.shape != (26, 26, 3):
                    break
                b_mx = badge.max(axis=2)
                b_mn = badge.min(axis=2)
                d_bg = int(np.count_nonzero(b_mx <= 68))
                w_right = int(np.count_nonzero(b_mn[:, 11:] >= 160))
                v_left = int(np.count_nonzero(b_mx[:, :10] >= 145))
                ic_mx = icon24.max(axis=2)
                ic_mn = icon24.min(axis=2)
                colored_px = int(np.count_nonzero(circ24 & ((ic_mx - ic_mn) >= 35) & (ic_mx >= 85)))
                if d_bg < 34 or colored_px < 24 or w_right < 7 or v_left < 5:
                    if scout_rows or k >= 1:
                        break
                    continue
                scout_rows.append((badge, icon24, icon26))

            if scout_rows:
                nm_list = self._ocr_left_trait_counters_batch([r[0] for r in scout_rows])
                pf = (
                    _extract_patch_features_batch([r[2] for r in scout_rows])
                    if self._left_trait_vecs.shape[0] > 0
                    else None
                )
                p_sims = _bank_sims(pf, self._left_trait_vecs) if pf is not None else None
                s_sims: np.ndarray | None = None
                if pf is not None:
                    sf = pf[:, :512].copy()
                    sn = np.sqrt((sf * sf).sum(axis=1, keepdims=True))
                    sf *= np.where(sn > 1e-8, 1.0 / np.maximum(sn, 1e-8), 0.0)
                    s_sims = _bank_sims(sf, self._left_trait_shape_vecs)
                used_scout_tr: set[str] = set()
                for idx_r, (_, ic24, _) in enumerate(scout_rows):
                    t_row: np.ndarray | None = None
                    if self._trait_vecs.shape[0] > 0:
                        tv = extract_trait_feature(ic24)
                        if float(np.linalg.norm(tv)) > 0.5:
                            t_row = _bank_sims(tv[None, :], self._trait_vecs)[0]
                    _, m_val = nm_list[idx_r]
                    tr_id, _ = self._score_left_trait_row(
                        t_row,
                        p_sims[idx_r] if p_sims is not None else None,
                        s_sims[idx_r] if s_sims is not None else None,
                        is_lit=True,
                        allow_six=(m_val == 6),
                        excluded=used_scout_tr,
                    )
                    if tr_id is not None and tr_id not in active_traits:
                        active_traits.append(tr_id)
                        used_scout_tr.add(tr_id)

        if not active_traits and self._trait_vecs.shape[0] > 0:
            for irect, brect in zip(self._r_scouting_trait_icons, self._r_scouting_trait_badges):
                b_rgb = self._slice(rgb, brect)
                if b_rgb.size == 0:
                    continue
                if int(np.count_nonzero(b_rgb.min(axis=2) >= 200)) < 16:
                    continue
                if int(np.count_nonzero(b_rgb.max(axis=2) <= 55)) < 85:
                    continue
                t_vec = extract_trait_feature(self._slice(rgb, irect))
                if float(np.linalg.norm(t_vec)) > 0.5:
                    tr_id, _ = _best_per_id_grouped(
                        _bank_sims(t_vec[None, :], self._trait_vecs)[0],
                        self._trait_unique_ids,
                        self._trait_starts,
                        threshold=0.65,
                        margin_threshold=0.04,
                        fallback_id="unknown",
                    )
                    if tr_id in TRAITS and tr_id not in active_traits:
                        active_traits.append(tr_id)

        scouted_board: dict[HexCoord, SlotReading] = {}
        sx0, sy0, sx1, sy1 = self._r_scouting_board
        sb_rgb = rgb[sy0:sy1, sx0:sx1]
        if sb_rgb.size > 0:
            sb_hsv = cv2.cvtColor(sb_rgb, cv2.COLOR_RGB2HSV)
            if out_special_tiles is not None:
                out_special_tiles.update(self._detect_scouted_special_tiles(sb_hsv, sx0, sy0))
                if self._cached_arena_modifier == "cursed_tile":
                    tile = _glowing_tile(rgb, self._scout_tile_px)
                    if tile is not None:
                        out_special_tiles[tile] = "cursed"
            red_m = cv2.inRange(sb_hsv, (0, 120, 120), (12, 255, 255)) | cv2.inRange(
                sb_hsv, (162, 120, 120), (180, 255, 255)
            )
            nc, components, stats, _ = cv2.connectedComponentsWithStats(red_m, connectivity=8)
            bars: list[tuple[int, int, int, int]] = []
            recovered: list[tuple[int, int, int, int]] = []
            for idx in range(1, nc):
                bx, by, bw, bh, area = stats[idx]
                if bw >= 26 and 4 <= bh <= 14 and area >= 95 and bw >= 2.2 * bh:
                    bars.append((sx0 + int(bx), sy0 + int(by), int(bw), int(bh)))
                elif 30 <= bw <= 66 and 15 <= bh <= 36 and area >= 155:
                    # An item badge, star or sprite can touch the red health bar.
                    # Keep only a thin horizontal core in this same component.
                    part = components[by:by+bh, bx:bx+bw] == idx
                    dense = np.count_nonzero(part, axis=1) >= 29
                    if not 4 <= np.count_nonzero(dense) <= 9:
                        continue
                    starts = np.flatnonzero(dense[:-3] & dense[1:-2] & dense[2:-1] & dense[3:])
                    for start in starts:
                        counts = np.count_nonzero(part[start:start+4], axis=0)
                        core = counts >= 3
                        if np.count_nonzero(core) < 28:
                            continue
                        offset = _scout_bar_offset(core, bh)
                        if offset is None:
                            continue
                        recovered.append((sx0 + int(bx) + offset, sy0 + int(by + start), int(bw) - offset, 6))
                        break
            bars.sort(key=lambda b: (b[1], b[0]))
            # Never displace a standard reading when assigning the nearest cell.
            bars.extend(sorted(recovered, key=lambda b: (b[1], b[0])))
            strips = [(sx0 + x, sy0 + y) for x, y in _scout_strips(sb_hsv)]
            near = lambda x, y, b: -4 <= x - b[0] <= 22 and -6 <= y - b[1] <= 9
            bars.extend([(x, y - 2, 46, 6) for x, y in strips if not any(near(x, y, b) for b in bars)])

            scout_occ_items: list[tuple[HexCoord, int, int, int, bool]] = []
            scout_item_ids: dict[tuple[int, int], str | None] = {}
            used_coords: set[HexCoord] = set()
            for bar_x0, bar_y, bw, _ in bars:
                sr_y0 = max(0, bar_y - 4)
                sr_y1 = min(CLIENT_HEIGHT, bar_y + 11)
                sr_x0 = max(0, bar_x0 - 24)
                sr_rgb = rgb[sr_y0:sr_y1, sr_x0:bar_x0]
                if sr_y0 >= sy0 and sr_y1 <= sy1 and sr_x0 >= sx0:
                    sr_hsv = sb_hsv[sr_y0 - sy0 : sr_y1 - sy0, sr_x0 - sx0 : bar_x0 - sx0]
                else:
                    sr_hsv = cv2.cvtColor(sr_rgb, cv2.COLOR_RGB2HSV) if sr_rgb.size else sr_rgb
                stars_s = _classify_scout_stars(sr_rgb, sr_hsv)
                has_item = bool(_detect_board_item(rgb, bar_x0, bar_y))
                if has_item:
                    scout_item_ids[(bar_x0, bar_y)] = self._read_item_badge(rgb, bar_x0, bar_y)

                foot_x = float(bar_x0) + 0.35 * float(bw)
                foot_y = float(bar_y) + 76.0
                best_coord: HexCoord | None = None
                best_d2 = 54.0 * 54.0
                for r in range(GRID_ROWS):
                    for c in range(GRID_COLS):
                        cand = HexCoord(r, c)
                        if cand in used_coords:
                            continue
                        hx, hy = self._scout_hex_px[r][c]
                        d2 = (foot_x - float(hx)) ** 2 + (foot_y - float(hy)) ** 2
                        if d2 < best_d2:
                            best_d2 = d2
                            best_coord = cand
                if best_coord is not None:
                    used_coords.add(best_coord)
                    scout_occ_items.append((best_coord, bar_x0, bar_y, stars_s, bool(has_item)))

            if scout_occ_items and self._rival_reader is not None:
                badges = [
                    rgb[max(0, y - 4) : y - 4 + BADGE_H, max(0, x - BADGE_LEFT) : x + BADGE_RIGHT]
                    for _, x, y, _, _ in scout_occ_items
                ]
                if self.capture_unit_patches:
                    self.last_star_badges = {
                        item[0]: (b.copy(), item[3]) for item, b in zip(scout_occ_items, badges)
                    }
                stars_now = self._rival_reader.stars(badges, [item[3] for item in scout_occ_items])
                scout_occ_items = [(c, x, y, s, i) for (c, x, y, _, i), s in zip(scout_occ_items, stars_now)]

            if scout_occ_items:
                scout_tids: dict[HexCoord, str | None] = {}
                if self._board_troop_vecs.shape[0] > 0:
                    s_patches: list[np.ndarray] = []
                    for _, bar_x0, bar_y, _, _ in scout_occ_items:
                        bcx = bar_x0 + 18
                        py0 = max(0, bar_y + 8)
                        py1 = min(CLIENT_HEIGHT, bar_y + 72)
                        px0 = max(0, bcx - 24)
                        px1 = min(CLIENT_WIDTH, bcx + 24)
                        s_patches.append(rgb[py0:py1, px0:px1])
                    s_feats = _extract_patch_features_batch(s_patches)
                    s_sims = _bank_sims(s_feats, self._board_troop_vecs)
                    s_occ_sims = _bank_sims(s_feats, self._board_occ_vecs)
                    for k, (coord, _, _, _, _) in enumerate(scout_occ_items):
                        tid, s_conf = _best_per_id_grouped(
                            s_sims[k],
                            self._board_troop_unique_ids,
                            self._board_troop_starts,
                            threshold=0.58,
                            margin_threshold=0.05,
                            fallback_id="unknown",
                        )
                        if tid != "unknown" and _occlusion_veto(s_conf, s_occ_sims[k]):
                            tid = "unknown"
                        if tid != "unknown" and (tid in TROOPS or is_board_modifier(tid)):
                            scout_tids[coord] = tid
                        else:
                            scout_tids[coord] = None
                    if self._rival_reader is not None:
                        names = self._rival_reader.settle(
                            s_feats, s_patches, [scout_tids[item[0]] for item in scout_occ_items]
                        )
                        for (coord, *_rest), name in zip(scout_occ_items, names):
                            scout_tids[coord] = name
                    path = os.environ.get("MT_LATE_VISION")
                    if path:
                        from mt_late import retrieve_id
                        bank = _load_scout_prototypes(path)
                        for k, (coord, *_rest) in enumerate(scout_occ_items):
                            if scout_tids.get(coord) is None:
                                pred = retrieve_id(s_feats[k], *bank)
                                if pred in TROOPS or (pred and is_board_modifier(pred)):
                                    scout_tids[coord] = pred
                    if self.capture_unit_patches:
                        for k, (coord, _, _, stars_s, _) in enumerate(scout_occ_items):
                            self.last_unit_patches.append(
                                ("scout", coord, s_patches[k].copy(), stars_s, scout_tids.get(coord))
                            )
                for coord, bx_i, by_i, stars_s, has_item in scout_occ_items:
                    level = _read_card_level(rgb, bx_i, by_i)
                    if level is None:
                        # A bronze star joins the bar, so the plate is further right than the bar's start says.
                        strip = next((s for s in strips if near(*s, (bx_i, by_i))), None)
                        level = strip and _read_card_level(rgb, strip[0], strip[1] - 2)
                    scouted_board[coord] = SlotReading(
                        occupied=True,
                        stars=stars_s,
                        troop_id=scout_tids.get(coord),
                        card_level=level,
                        has_item=has_item,
                        item_id=scout_item_ids.get((bx_i, by_i)) if has_item else None,
                    )

        _resolve_single_scout_trait_gap(scouted_board, active_traits)
        return tuple(active_traits), scouted_board

    def _detect_arena_modifier(self, rgb: np.ndarray, *, dy: int = 0) -> str | None:
        """Detect match-static Arena Modifier from the bottom-right cyan hexagon HUD icon."""
        if self._cached_arena_modifier is not None:
            return self._cached_arena_modifier
        if self._modifier_vecs.shape[0] == 0:
            return None
        hx0, hy0, hx1, hy1 = self._shift_rect_y(self._r_arena_modifier_hex, dy)
        roi = rgb[hy0:hy1, hx0:hx1]
        if roi.size == 0:
            return None
        hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
        cyan = cv2.inRange(hsv, (85, 100, 130), (105, 255, 255))
        if cv2.countNonZero(cyan) < 160:
            return None
        nc, _, stats, _ = cv2.connectedComponentsWithStats(cyan, connectivity=8)
        best_area = 0
        best_cx = -1
        best_cy = -1
        for i in range(1, nc):
            x, y, w, h, area = stats[i]
            if area >= 160 and 24 <= w <= 46 and 26 <= h <= 50 and area > best_area:
                best_area = int(area)
                best_cx = hx0 + int(x) + int(w) // 2
                best_cy = hy0 + int(y) + int(h) // 2
        if best_cx < 0:
            return None
        patch = rgb[
            max(0, best_cy - 13) : min(CLIENT_HEIGHT, best_cy + 13),
            max(0, best_cx - 13) : min(CLIENT_WIDTH, best_cx + 13),
        ]
        if patch.size == 0:
            return None
        sim = self._modifier_vecs @ extract_patch_feature(patch)
        mod_id, conf = _best_per_id_grouped(
            sim,
            self._modifier_unique_ids,
            self._modifier_starts,
            threshold=0.62,
            margin_threshold=0.05,
            fallback_id="unknown",
        )
        if mod_id == "unknown" or conf < 0.78:
            offsets = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
            patches = [
                rgb[
                    max(0, best_cy + oy - 13) : min(CLIENT_HEIGHT, best_cy + oy + 13),
                    max(0, best_cx + ox - 13) : min(CLIENT_WIDTH, best_cx + ox + 13),
                ]
                for ox, oy in offsets
            ]
            sims = (_extract_patch_features_batch(patches) @ self._modifier_vecs.T).max(axis=0)
            mod_id2, conf2 = _best_per_id_grouped(
                sims,
                self._modifier_unique_ids,
                self._modifier_starts,
                threshold=0.62,
                margin_threshold=0.05,
                fallback_id="unknown",
            )
            if mod_id2 != "unknown" and conf2 >= conf:
                mod_id = mod_id2
        if mod_id in ARENA_MODIFIER_IDS:
            self._cached_arena_modifier = mod_id
            return mod_id
        return None

    def _detect_special_tiles(
        self,
        grass_hsv_2x: np.ndarray,
        *,
        arena_orbs: tuple[ArenaOrb, ...] = (),
        occupied_hexes: frozenset[HexCoord] = frozenset(),
        allowed_tiles: frozenset[str] | None = None,
    ) -> dict[HexCoord, str]:
        """Detect Jump, Cursed, and Invisibility special tiles on our 4x5 grass hexes."""
        if grass_hsv_2x.size == 0:
            return {}
        allowed = self._allowed_tiles_for_modifier() if allowed_tiles is None else allowed_tiles
        if allowed is not None and not allowed:
            return {}
        allow_j = allowed is None or "jump" in allowed
        allow_c = allowed is None or "cursed" in allowed
        allow_i = allowed is None or "invisibility" in allowed

        jump_m = cv2.inRange(grass_hsv_2x, (54, 70, 175), (85, 255, 255)) if allow_j else None
        cursed_m = cv2.inRange(grass_hsv_2x, (128, 85, 130), (168, 255, 255)) if allow_c else None
        invis_m = cv2.inRange(grass_hsv_2x, (88, 70, 175), (118, 255, 255)) if allow_i else None
        has_j = jump_m is not None and cv2.countNonZero(jump_m) >= 25
        has_c = cursed_m is not None and cv2.countNonZero(cursed_m) >= 25
        has_i = invis_m is not None and cv2.countNonZero(invis_m) >= 25
        if not (has_j or has_c or has_i):
            return {}

        orb_pts = [
            (
                orb.color,
                orb.center[0] * float(CLIENT_WIDTH),
                orb.center[1] * float(CLIENT_HEIGHT),
                max(34.0, float(orb.radius_px) + 12.0),
            )
            for orb in arena_orbs
            if orb.radius_px >= 12.0
        ]
        out: dict[HexCoord, str] = {}
        for r in range(GRID_ROWS):
            row_gs = self._hex_grass_slices[r]
            for c in range(GRID_COLS):
                coord = HexCoord(r, c)
                if coord in occupied_hexes:
                    continue
                rx0, ry0, rx1, ry1 = row_gs[c]
                if rx1 <= rx0 or ry1 <= ry0:
                    continue
                slice_w = rx1 - rx0
                area = float(slice_w * (ry1 - ry0))
                if area <= 0.0:
                    continue
                hx, hy = self._hex_px[r][c]
                blocked_colors = {
                    col for col, ox, oy, rad in orb_pts if ((ox - hx) ** 2 + (oy - hy) ** 2) <= rad * rad
                }
                best_type: str | None = None
                best_ratio = 0.0
                if has_j and jump_m is not None and "green" not in blocked_colors:
                    jr = float(cv2.countNonZero(jump_m[ry0:ry1, rx0:rx1])) / area
                    if jr >= 0.20 and jr > best_ratio:
                        best_type, best_ratio = "jump", jr
                if has_c and cursed_m is not None and not (blocked_colors & {"purple", "pink"}):
                    cw = cursed_m[ry0:ry1, rx0:rx1]
                    cr = float(cv2.countNonZero(cw)) / area
                    if cr >= 0.25 and cr > best_ratio:
                        xs_c = np.nonzero(cw)[1]
                        if xs_c.size > 0 and int(xs_c.max() - xs_c.min()) >= max(10, int(0.60 * slice_w)):
                            best_type, best_ratio = "cursed", cr
                if has_i and invis_m is not None and "blue" not in blocked_colors:
                    iw = invis_m[ry0:ry1, rx0:rx1]
                    icnt = cv2.countNonZero(iw)
                    ir = float(icnt) / area
                    if ir >= 0.45 and ir > best_ratio:
                        ys_i, xs_i = np.nonzero(iw)
                        if (
                            ys_i.size > 0
                            and int(ys_i.max() - ys_i.min()) >= 6
                            and int(xs_i.max() - xs_i.min()) >= max(10, int(0.60 * slice_w))
                        ):
                            best_type, best_ratio = "invisibility", ir
                if best_type is not None:
                    out[coord] = best_type
        return out

    def _detect_arena_orbs(self, rgb: np.ndarray, *, arena_hsv_2x: np.ndarray | None = None) -> tuple[ArenaOrb, ...]:
        """Detect glowing green, cyan-blue, and purple collectible orbs inside the arena ROI."""
        ax0, ay0, ax1, ay1 = self._r_arena_orb
        full_w = ax1 - ax0
        full_h = ay1 - ay0
        if full_w < 2 or full_h < 2:
            return ()

        if arena_hsv_2x is None:
            crop_full = rgb[ay0:ay1, ax0:ax1]
            if crop_full.size == 0 or crop_full.shape[0] < 2 or crop_full.shape[1] < 2:
                return ()
            w2 = crop_full.shape[1] // 2
            h2 = crop_full.shape[0] // 2
            scale_x = float(crop_full.shape[1]) / float(w2)
            scale_y = float(crop_full.shape[0]) / float(h2)
            crop_2x = cv2.resize(crop_full, (w2, h2), interpolation=cv2.INTER_NEAREST)
            hsv = cv2.cvtColor(crop_2x, cv2.COLOR_RGB2HSV)
        else:
            hsv = arena_hsv_2x
            h2, w2 = hsv.shape[:2]
            if w2 == 0 or h2 == 0:
                return ()
            scale_x = float(full_w) / float(w2)
            scale_y = float(full_h) / float(h2)
        h_ch = hsv[:, :, 0]
        s_ch = hsv[:, :, 1]
        v_ch = hsv[:, :, 2]

        specs = (
            ("green", (40, 85, 192), (56, 165, 255)),
            # Blue orbs are turquoise-cyan (H ~ 86..94; synthetic test H=98); ceiling 99 excludes
            # sky/royal-blue unit spawn glows (H ~ 100..107) and Spirit Empress trails (H ~ 106..112).
            ("blue", (82, 115, 180), (99, 255, 255)),
            # Purple orbs are magenta/pastel-pink-purple (H ~ 145..160); excludes violet Ghost/PEKKA
            # auras (H ~ 125..139) and red-pink combat hits (H >= 169).
            ("purple", (138, 38, 165), (168, 255, 255)),
            ("gold", (14, 100, 175), (30, 255, 255)),
        )

        candidates: list[tuple[float, float, ArenaOrb]] = []
        min_w = 28.0 / scale_x
        max_w = 86.0 / scale_x
        min_h = 28.0 / scale_y
        max_h = 98.0 / scale_y
        min_area = 500.0 / (scale_x * scale_y)
        for color, lo, hi in specs:
            raw_mask = cv2.inRange(hsv, lo, hi)
            if cv2.countNonZero(raw_mask) < 90:
                continue
            closed = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, _ORB_CLOSE_KERNEL)
            if cv2.countNonZero(cv2.erode(closed, _ORB_CLOSE_KERNEL)) < (90 if color == "green" else 110):
                continue
            nc, labels, st, cen = cv2.connectedComponentsWithStats(closed, connectivity=8, ltype=cv2.CV_16U)
            if nc <= 1:
                continue
            st_fg = st[1:]
            ws = st_fg[:, cv2.CC_STAT_WIDTH]
            bhs = st_fg[:, cv2.CC_STAT_HEIGHT]
            areas = st_fg[:, cv2.CC_STAT_AREA]
            valid = (
                (ws >= min_w)
                & (ws <= max_w)
                & (bhs >= min_h)
                & (bhs <= max_h)
                & (areas >= min_area)
                & (areas >= 0.45 * ws * bhs)
                & (np.maximum(ws, bhs) <= 1.70 * np.minimum(ws, bhs))
            )
            for idx in np.flatnonzero(valid) + 1:
                x = int(st[idx, cv2.CC_STAT_LEFT])
                y = int(st[idx, cv2.CC_STAT_TOP])
                w = int(st[idx, cv2.CC_STAT_WIDTH])
                bh = int(st[idx, cv2.CC_STAT_HEIGHT])
                area = int(st[idx, cv2.CC_STAT_AREA])
                area_full = area * scale_x * scale_y
                fill = float(area) / float(w * bh)

                comp_mask = labels[y : y + bh, x : x + w] == idx
                sub_s = s_ch[y : y + bh, x : x + w]
                sub_v = v_ch[y : y + bh, x : x + w]
                comp_s = np.sort(sub_s[comp_mask])
                comp_v = np.sort(sub_v[comp_mask])
                if comp_s.size == 0:
                    continue
                s_p10 = float(comp_s[int(0.10 * (comp_s.size - 1))])
                s_p50 = float(comp_s[comp_s.size // 2])
                v_p50 = float(comp_v[comp_v.size // 2])
                v_p90 = float(comp_v[int(0.90 * (comp_v.size - 1))])

                disk = _orb_core_disk_mask(bh, w)
                disk_s = np.sort(sub_s[disk])
                disk_s_p10 = float(disk_s[int(0.10 * (disk_s.size - 1))]) if disk_s.size > 0 else 0.0

                if color == "green":
                    if s_p10 < 90.0 or s_p50 < 115.0 or s_p50 > 152.0 or v_p50 < 198.0:
                        continue
                    if self._cached_arena_modifier == "cursed_tile":
                        # The tile is a pale green swirl of the same size; an orb has next to no pale green.
                        mx, my = x + w // 2, y + bh // 2
                        near = hsv[max(0, my - 17) : my + 17, max(0, mx - 17) : mx + 17]
                        if cv2.countNonZero(cv2.inRange(near, (54, 70, 175), (95, 255, 255))) >= 50:
                            continue
                    if disk_s.size > 0 and disk_s_p10 < 90.0:
                        continue
                elif color == "blue":
                    if s_p10 < 90.0 or s_p50 < 115.0 or v_p50 < 185.0:
                        continue
                    if disk_s.size > 0 and disk_s_p10 < 90.0:
                        continue
                    contours, _ = cv2.findContours(
                        comp_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    perim = sum(cv2.arcLength(cnt, True) for cnt in contours) if contours else 0.0
                    circ = (4.0 * math.pi * float(area) / (perim * perim)) if perim > 1e-5 else 0.0
                    if circ < 0.37:
                        continue
                elif color == "gold":
                    if area_full < 700.0 or fill < 0.52:
                        continue
                    comp_h = np.sort(h_ch[y : y + bh, x : x + w][comp_mask])
                    h_p50 = float(comp_h[comp_h.size // 2])
                    if h_p50 > 25.0 or s_p10 < 100.0 or s_p50 < 125.0 or v_p50 < 212.0 or v_p90 < 223.0:
                        continue
                    if disk_s.size > 0 and disk_s_p10 < 100.0:
                        continue
                else:
                    # Purple / pastel pink-purple orb
                    if fill < 0.58:
                        continue
                    comp_h = np.sort(h_ch[y : y + bh, x : x + w][comp_mask])
                    h_p10 = float(comp_h[int(0.10 * (comp_h.size - 1))])
                    h_p50 = float(comp_h[comp_h.size // 2])
                    if h_p10 < 140.0 or h_p50 < 144.0 or h_p50 > 160.0:
                        continue
                    if s_p50 >= 95.0:
                        if s_p10 < 90.0 or v_p50 < 165.0:
                            continue
                        if disk_s.size > 0 and disk_s_p10 < 90.0:
                            continue
                    else:
                        if s_p10 < 38.0 or v_p50 < 200.0:
                            continue
                        if disk_s.size > 0 and disk_s_p10 < 35.0:
                            continue
                    contours, _ = cv2.findContours(
                        comp_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    perim = sum(cv2.arcLength(cnt, True) for cnt in contours) if contours else 0.0
                    circ = (4.0 * math.pi * float(area) / (perim * perim)) if perim > 1e-5 else 0.0
                    if circ < 0.45:
                        continue

                radius_px = float(math.sqrt(float(area_full) / math.pi))
                min_radius = 18.0 if color == "green" else 20.5
                if radius_px < min_radius:
                    continue
                if radius_px < 22.5 and disk_s.size > 0 and (int(disk_s[-1]) - int(disk_s[0])) < 6:
                    disk_v = sub_v[disk]
                    if disk_v.size > 0 and (int(disk_v.max()) - int(disk_v.min())) < 6:
                        continue
                cx_full = float(ax0) + scale_x * float(cen[idx][0])
                cy_full = float(ay0) + scale_y * float(cen[idx][1])
                nx = max(0.0, min(1.0, cx_full / float(CLIENT_WIDTH)))
                ny = max(0.0, min(1.0, cy_full / float(CLIENT_HEIGHT)))
                candidates.append((cx_full, cy_full, ArenaOrb(color=color, center=(nx, ny), radius_px=radius_px)))

        if not candidates:
            return ()

        # Deduplicate overlapping detections by pixel proximity (keep largest radius)
        candidates.sort(key=lambda item: item[2].radius_px, reverse=True)
        deduped: list[tuple[float, float, ArenaOrb]] = []
        for cx_f, cy_f, orb in candidates:
            if any((cx_f - ex) ** 2 + (cy_f - ey) ** 2 < 20.0 * 20.0 for ex, ey, _ in deduped):
                continue
            deduped.append((cx_f, cy_f, orb))
        deduped.sort(key=lambda item: (item[2].center[1], item[2].center[0], item[2].color))
        return tuple(item[2] for item in deduped)

    def read(self, client_rgb_frame: np.ndarray) -> ScreenObservation:
        """Read UI state, HUD counters, shop offers, quests, bench, and board from an RGB client frame."""
        if (
            client_rgb_frame is None
            or not isinstance(client_rgb_frame, np.ndarray)
            or client_rgb_frame.ndim != 3
            or client_rgb_frame.shape[0] == 0
            or client_rgb_frame.shape[1] == 0
            or client_rgb_frame.shape[2] != 3
        ):
            raise ValueError("Expected a non-empty RGB image array of shape (H, W, 3).")

        if self.capture_unit_patches:
            self.last_unit_patches = []
        rgb = client_rgb_frame
        if rgb.shape[0] == 1080 and rgb.shape[1] == CLIENT_WIDTH:
            rgb = np.pad(rgb, ((0, CLIENT_HEIGHT - 1080), (0, 0), (0, 0)), mode="edge")
        elif rgb.shape[0] != CLIENT_HEIGHT or rgb.shape[1] != CLIENT_WIDTH:
            interp = (
                cv2.INTER_AREA
                if (rgb.shape[1] > CLIENT_WIDTH or rgb.shape[0] > CLIENT_HEIGHT)
                else cv2.INTER_LINEAR
            )
            rgb = cv2.resize(rgb, (CLIENT_WIDTH, CLIENT_HEIGHT), interpolation=interp)

        # Shared top-bar HSV slice
        top_bar_rgb = self._slice(rgb, self._r_top_bar)
        top_bar_hsv = cv2.cvtColor(top_bar_rgb, cv2.COLOR_RGB2HSV)

        # Dynamic bottom-HUD vertical alignment (±12 px) from orange elixir drop centroid
        ex0, ey0, ex1, ey1 = self._r_elixir_drop
        band_y0 = max(0, ey0 - 12)
        band_y1 = min(CLIENT_HEIGHT, ey1 + 12)
        drop_band_hsv = cv2.cvtColor(rgb[band_y0:band_y1, ex0:ex1], cv2.COLOR_RGB2HSV)
        drop_band_or = cv2.inRange(drop_band_hsv, (10, 120, 35), (28, 255, 255))
        dy = 0
        m_drop = cv2.moments(drop_band_or, binaryImage=True)
        if m_drop["m00"] >= 150.0:
            cy = band_y0 + m_drop["m01"] / m_drop["m00"]
            # Note: elixir drop centroid sits at y ~ 1036.0 in canonical 608x1094 coordinates
            nominal_cy = (
                1036.0
                if self._r_elixir_drop == DEFAULT_LAYOUT.to_pixel_rect(DEFAULT_LAYOUT.elixir_drop_rect, CLIENT_WIDTH, CLIENT_HEIGHT)
                else float(self._r_elixir_drop[1] + self._r_elixir_drop[3]) * 0.5 + 13.0
            )
            dy = max(-12, min(12, int(round(cy - nominal_cy))))
            if abs(dy) <= 1:
                dy = 0

        bx0, by0_base, bx1, by1_base = self._bottom_bbox
        by0 = max(0, by0_base + dy)
        by1 = min(CLIENT_HEIGHT, by1_base + dy)

        s_ex0, s_ey0, s_ex1, s_ey1 = self._shift_rect_y(self._r_elixir_drop, dy)
        elix_or_m = drop_band_or[max(0, s_ey0 - band_y0) : min(drop_band_or.shape[0], s_ey1 - band_y0), :]
        elixir_or_ratio = float(np.count_nonzero(elix_or_m)) / float(elix_or_m.size) if elix_or_m.size else 0.0
        elixir_visible = elixir_or_ratio >= 0.20

        # 1. Modal / Overlay flags (evaluated before full bottom_hsv so overlays skip 80k-px bottom HSV)
        damage_panel_open = bool(self._detect_damage_panel(rgb))
        quest_open = bool(self._detect_quest_open(rgb))
        scouting_back_visible = bool((not quest_open) and self._detect_scouting_back(rgb))
        unit_popup_open = bool((not quest_open) and (not scouting_back_visible)
                               and (self._detect_unit_popup(rgb) or _item_card_open(rgb)))
        in_modal_overlay = quest_open or scouting_back_visible or unit_popup_open
        bottom_hsv = None if in_modal_overlay else cv2.cvtColor(rgb[by0:by1, bx0:bx1], cv2.COLOR_RGB2HSV)

        # 2. HUD counters & Top 4-Player Opponent Bar
        if elixir_visible:
            ex_d = self._shift_rect_y(self._r_elixir_digit, dy)
            elx_hsv = (
                bottom_hsv[ex_d[1] - by0 : ex_d[3] - by0, ex_d[0] - bx0 : ex_d[2] - bx0]
                if bottom_hsv is not None
                else None
            )
            elixir = self._read_int(
                self._slice(rgb, ex_d),
                v_thresh=205,
                s_max=75,
                min_h=12,
                min_area=20,
                max_val=30,
                hsv_roi=elx_hsv,
            )
            time_left = self._read_int(self._slice(rgb, self._r_time_left), v_thresh=195, s_max=80, max_val=99)
        else:
            elixir = None
            time_left = None
        opponents, self_hp = self._read_opponents(top_bar_rgb, top_bar_hsv)
        player_hp = self_hp
        if player_hp is None:
            # During reordering the fallback badge can be an unrelated digit
            # (often 7). Wait for a settled slot before trusting it again.
            moving = False
            if top_bar_hsv.shape[1] == 608:
                for s in opponents:
                    if not s.is_self:
                        continue
                    x = s.slot * 152
                    strip = top_bar_hsv[91, x:x+136]
                    # If the blue bar is visibly sliding, neither the
                    # adjacent red digit nor the bottom badge is reliable.
                    cyan = cv2.inRange(strip[None, :, :], (83, 100, 100), (115, 255, 255))[0]
                    moving = (strip[1, 2] > 145 or strip[135, 2] > 120
                              or (not cyan[5] and cv2.countNonZero(cyan) >= 8))
                    break
            if not moving:
                player_hp = self._read_king_hp_fallback(rgb)
        if elixir_visible and not quest_open and not scouting_back_visible and not unit_popup_open:
            team_deployed, team_cap, team_badge_visible = self._read_team_cap(rgb)
        else:
            team_deployed, team_cap, team_badge_visible = None, None, False

        round_number: int | None = None
        phase_battle_hint = False
        phase_deploy_hint = False
        if not damage_panel_open and elixir_visible and not quest_open and not scouting_back_visible:
            tl_x0 = self._r_round_label[0]
            tl_y0 = self._r_round_label[1]
            tl_x1 = max(self._r_round_digit[2], self._r_phase_text[2])
            tl_y1 = max(self._r_round_label[3], self._r_phase_text[3])
            tl_hsv = cv2.cvtColor(rgb[tl_y0:tl_y1, tl_x0:tl_x1], cv2.COLOR_RGB2HSV)
            rl_x0, rl_y0, rl_x1, rl_y1 = self._r_round_label
            rl_hsv = tl_hsv[rl_y0 - tl_y0 : rl_y1 - tl_y0, rl_x0 - tl_x0 : rl_x1 - tl_x0]
            if float(np.count_nonzero(cv2.inRange(rl_hsv, (0, 0, 200), (180, 60, 255)))) / float(rl_hsv.shape[0] * rl_hsv.shape[1]) >= 0.14:
                rd_x0, rd_y0, rd_x1, rd_y1 = self._r_round_digit
                rd_hsv = tl_hsv[rd_y0 - tl_y0 : rd_y1 - tl_y0, rd_x0 - tl_x0 : rd_x1 - tl_x0]
                rd_roi = self._slice(rgb, self._r_round_digit)
                rd_boxes = [
                    b
                    for b in _segment_glyph_boxes(
                        rd_roi, v_thresh=195, s_max=70, min_h=7, min_area=8, hsv_roi=rd_hsv
                    )
                    if not (b[0] <= 1 and (b[2] - b[0]) <= 3)
                ]
                # Round 10 used to read as 1 because the single-digit
                # classifier did not include zero. Require a narrow leading
                # one and a second aligned glyph before considering two digits.
                two_digits = (len(rd_boxes) == 2 and rd_boxes[0][2] - rd_boxes[0][0] <= 5
                              and 0 <= rd_boxes[1][0] - rd_boxes[0][2] <= 5
                              and abs(rd_boxes[0][1] - rd_boxes[1][1]) <= 2
                              and abs(rd_boxes[0][3] - rd_boxes[1][3]) <= 2)
                alphabet = "0123456789" if two_digits else "123456789"
                rd_vecs_T = self._allowed_digit_vecs_T.get(alphabet)
                rd_chars_bank = self._allowed_digit_chars.get(alphabet)
                if rd_boxes and rd_vecs_T is not None and rd_chars_bank is not None:
                    rd_sims = _extract_glyph_features_batch([b[4] for b in rd_boxes]) @ rd_vecs_T
                    rd_out = [
                        rd_chars_bank[bi]
                        for i, bi in enumerate(rd_sims.argmax(axis=1).tolist())
                        if float(rd_sims[i, bi]) >= 0.55
                    ]
                    if two_digits and len(rd_out) == 2 and rd_out[0] == "1":
                        if float(rd_sims.max(axis=1).min()) >= .65:
                            round_number = int("".join(rd_out))
                    elif len(rd_out) == 1 and not two_digits:
                        rval = int(rd_out[0])
                        if rval == 7 and len(rd_boxes) == 1:
                            m7 = rd_boxes[0][4]
                            if m7.shape[0] >= 8 and int(np.count_nonzero(m7[-3:])) > int(np.count_nonzero(m7[:3])) + 1:
                                rval = 2
                        if 1 <= rval <= 9:
                            round_number = rval
            ph_x0, ph_y0, ph_x1, ph_y1 = self._r_phase_text
            ph_hsv = tl_hsv[ph_y0 - tl_y0 : ph_y1 - tl_y0, ph_x0 - tl_x0 : ph_x1 - tl_x0]
            gold_m = cv2.inRange(ph_hsv, (14, 90, 150), (35, 255, 255))
            gold_ratio = float(np.count_nonzero(gold_m)) / float(gold_m.size)
            if team_badge_visible and team_cap is None and (ph_x0, ph_y0) == (12, 150):
                # Spell flashes and the closing quest modal can mimic the
                # white pawn. Check the three strokes in "ttle" and the gaps
                # between them on the normalized English Battle Phase HUD.
                word = cv2.inRange(ph_hsv[5:16], (8, 76, 145), (32, 255, 255))
                if (word.shape[1] > 50 and np.count_nonzero(word[:, (31, 41, 47)]) >= 25
                        and np.count_nonzero(word[:, (36, 45, 50)]) <= 4):
                    team_badge_visible = False
                    phase_battle_hint = True
            if gold_ratio >= 0.08:
                if team_cap is not None or team_badge_visible:
                    phase_deploy_hint = True
                else:
                    phase_battle_hint = True

        # 3. Quest options, Shop, Inventory
        quest_options: tuple[QuestOption, QuestOption] | None = None
        quest_fading_in = False
        if quest_open:
            quest_fading_in = bool(self._detect_quest_fading_in(rgb))
            quest_options = self._read_quests(rgb)

        if quest_open or scouting_back_visible or unit_popup_open:
            self._last_shop_has_mini = False
            self._last_shop_any_badge = False
            shop = (ShopOffer(0), ShopOffer(1), ShopOffer(2))
        else:
            shop = self._read_shop(
                rgb,
                elixir=elixir,
                elixir_visible=elixir_visible,
                scouting=scouting_back_visible,
                bottom_hsv=bottom_hsv,
                bx0=bx0,
                by0=by0,
                dy=dy,
                allow_stage2=bool(
                    team_cap is not None or team_badge_visible or phase_deploy_hint
                ),
            )

        if elixir_visible and not scouting_back_visible:
            ix0, iy0, ix1, iy1 = self._shift_rect_y(self._r_inv, dy)
            inv_hsv = (
                bottom_hsv[iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0]
                if bottom_hsv is not None
                else None
            )
            has_inventory_item, inventory_item_id = self._read_inventory(rgb, inv_hsv=inv_hsv, dy=dy)
        else:
            has_inventory_item, inventory_item_id = False, None

        has_real_hud = bool(
            any(o.hp is not None for o in opponents)
            or (round_number is not None and round_number >= 1)
        )
        # An emote / ruler portrait over the "Round N" label misreads the digit (recordings:
        # 9 -> 2, 4, 1, 7, 3 within 2 s, and a false "1" wiped the cached Pandora modifier).
        # Reject HUD-inconsistent jumps unless seen 3 frames in a row, while accepting genuine
        # new matches (Round 1 with cap=2 / high HP) and valid sparse/multi-video reads immediately.
        is_round_glitch = False
        if (
            round_number is not None
            and self._last_seen_round is not None
            and round_number not in (self._last_seen_round, self._last_seen_round + 1)
        ):
            cap_too_high_for_round = team_cap is not None and (
                team_cap > 2 if round_number == 1 else team_cap > round_number + 2
            )
            cap_too_low_for_round = (
                team_cap is not None and team_cap < min(6, round_number + 1)
            )
            fake_round1_low_hp = (
                round_number == 1 and player_hp is not None and player_hp <= 7
            )
            backward_same_late_match = (
                round_number < self._last_seen_round
                and round_number >= 2
                and player_hp is not None
                and self._last_seen_hp is not None
                and player_hp <= self._last_seen_hp
                and player_hp < 9
                and (team_cap is None or team_cap >= min(6, self._last_seen_round + 1))
            )
            is_round_glitch = (
                cap_too_high_for_round
                or cap_too_low_for_round
                or fake_round1_low_hp
                or backward_same_late_match
            )
        if is_round_glitch:
            if round_number == self._pending_round:
                self._pending_round_n += 1
            else:
                self._pending_round = round_number
                self._pending_round_n = 1
            if self._pending_round_n < 3:
                round_number = self._last_seen_round
        else:
            self._pending_round = None
            self._pending_round_n = 0
        # 4. Bench & Board / Scouting Board (skip heavy work during modals / non-gameplay overlays)
        if self._saw_match_hud and not has_real_hud:
            self.reset_match_cache()
        elif round_number is not None and round_number >= 1:
            if self._last_seen_round is not None:
                if round_number == 1 and self._last_seen_round >= 2:
                    self.reset_match_cache()
                elif round_number < self._last_seen_round:
                    self._cached_arena_modifier = None
            self._last_seen_round = round_number
        elif (
            team_cap == 2
            and self._last_seen_round is not None
            and self._last_seen_round >= 2
            and round_number is None
        ):
            self.reset_match_cache()
            self._last_seen_round = 1
        if player_hp is not None:
            self._last_seen_hp = player_hp
        if has_real_hud:
            self._saw_match_hud = True

        arena_modifier: str | None = None
        if self._cached_arena_modifier is not None:
            if elixir_visible or quest_open or scouting_back_visible or unit_popup_open:
                arena_modifier = self._cached_arena_modifier
        elif elixir_visible and not quest_open and not scouting_back_visible and not unit_popup_open:
            arena_modifier = self._detect_arena_modifier(rgb, dy=dy)

        scouted_active_traits: tuple[str, ...] = ()
        scouted_board_slots: dict[HexCoord, SlotReading] = {}
        scouted_bench_count: int | None = None
        scouted_special_tiles: dict[HexCoord, str] = {}
        arena_hsv_2x: np.ndarray | None = None
        grass_hsv_2x: np.ndarray | None = None
        if scouting_back_visible:
            bench_slots = tuple(SlotReading() for _ in range(BENCH_SIZE))
            board_slots = {}
            scouted_active_traits, scouted_board_slots = self._read_scouting_board_and_traits(
                rgb, out_special_tiles=scouted_special_tiles
            )
            scouted_bench_count = self._read_scouting_bench_count(
                rgb, damage_panel_open=damage_panel_open
            )
        elif elixir_visible and not quest_open and not unit_popup_open:
            if not damage_panel_open and self._arena_grass_subslice is not None:
                ax0, ay0, ax1, ay1 = self._r_arena_orb
                crop_full = rgb[ay0:ay1, ax0:ax1]
                if crop_full.shape[0] >= 2 and crop_full.shape[1] >= 2:
                    w2 = crop_full.shape[1] // 2
                    h2 = crop_full.shape[0] // 2
                    arena_hsv_2x = cv2.cvtColor(
                        cv2.resize(crop_full, (w2, h2), interpolation=cv2.INTER_NEAREST),
                        cv2.COLOR_RGB2HSV,
                    )
                    gsx0, gsy0, gsx1, gsy1 = self._arena_grass_subslice
                    grass_hsv_2x = arena_hsv_2x[gsy0:gsy1, gsx0:gsx1]
            elif not damage_panel_open:
                gx0, gy0, gx1, gy1 = self._board_grass_rect
                grass_hsv_2x = cv2.cvtColor(
                    np.ascontiguousarray(rgb[gy0:gy1:2, gx0:gx1:2]), cv2.COLOR_RGB2HSV
                )
            bench_slots, board_slots = self._read_bench_and_board(rgb, grass_hsv_2x=grass_hsv_2x, dy=dy)
        else:
            bench_slots = tuple(SlotReading() for _ in range(BENCH_SIZE))
            board_slots = {}

        # 5. Mode precedence (with VS splash banner guard & 0.60x minimized battle shop priority)
        if quest_open:
            mode = ScreenMode.QUEST_CHOICE
        elif scouting_back_visible:
            mode = ScreenMode.SCOUTING
        elif unit_popup_open:
            mode = ScreenMode.UNIT_POPUP
        elif (
            team_badge_visible
            and team_cap is None
            and elixir is None
            and time_left is None
            and not phase_deploy_hint
            and self._board_grass_fraction(rgb) < 0.25
        ):
            # Round-start VS splash: the dimmed HUD still trips the white team-badge test, but
            # neither the team counter, elixir nor timer is readable.  Calling it DEPLOY made
            # the bot drag/sell/collect on the splash (21/21 such frames in 4 sessions).
            mode = ScreenMode.UNKNOWN
        elif (team_cap is not None or team_badge_visible or phase_deploy_hint) and not (
            self._last_shop_has_mini and (not phase_deploy_hint) and (time_left is not None and time_left <= 3)
        ):
            mode = ScreenMode.DEPLOY
        elif elixir_visible and (time_left is not None or phase_battle_hint or any(o.troop_id is not None for o in shop)):
            tb_cyan = (
                float(np.count_nonzero(cv2.inRange(top_bar_hsv[85:105, :], (88, 110, 110), (115, 255, 255))))
                / float(20 * top_bar_hsv.shape[1])
                if top_bar_hsv.shape[0] >= 105
                else 0.0
            )
            any_shop_badge = self._last_shop_any_badge
            if any_shop_badge is None:
                any_shop_badge = False
                for s in range(SHOP_SIZE):
                    cb_r = self._shift_rect_y(self._r_shop_cost_badges[s], dy)
                    cb_h = bottom_hsv[cb_r[1] - by0 : cb_r[3] - by0, cb_r[0] - bx0 : cb_r[2] - bx0]
                    if cb_h.size and float(np.count_nonzero(cv2.inRange(cb_h, (8, 80, 35), (30, 255, 255)))) >= 0.04 * cb_h.shape[0] * cb_h.shape[1]:
                        any_shop_badge = True
                        break
                    mcb_r = self._shift_rect_y(self._r_shop_min_cost_digits[s], dy)
                    mcb_h = bottom_hsv[mcb_r[1] - by0 : mcb_r[3] - by0, mcb_r[0] - bx0 : mcb_r[2] - bx0]
                    if mcb_h.size and float(np.count_nonzero(cv2.inRange(mcb_h, (8, 100, 55), (30, 255, 255)))) >= 0.06 * mcb_h.shape[0] * mcb_h.shape[1]:
                        any_shop_badge = True
                        break
            if tb_cyan < 0.008 and not any_shop_badge:
                mode = ScreenMode.UNKNOWN
            else:
                mode = ScreenMode.BATTLE
        else:
            mode = ScreenMode.UNKNOWN

        if mode == ScreenMode.UNKNOWN and self_hp is None:
            opponents = ()
            player_hp = None
            arena_modifier = None

        quest_claim_ready = bool(
            mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE)
            and (round_number is not None or time_left is not None)
            and not quest_open
            and not scouting_back_visible
            and not unit_popup_open
            and self._detect_quest_claim_ready(rgb)
        )

        bench_full_banner = bool(
            (
                (mode == ScreenMode.DEPLOY and sum(slot.occupied for slot in bench_slots) == BENCH_SIZE)
                or mode == ScreenMode.BATTLE
            )
            and not damage_panel_open
            and not quest_open
            and not scouting_back_visible
            and not unit_popup_open
            and self._detect_bench_full_banner(rgb, arena_hsv_2x=arena_hsv_2x, check_unit_hp=False)
        )

        arena_orbs: tuple[ArenaOrb, ...] = (
            self._detect_arena_orbs(rgb, arena_hsv_2x=arena_hsv_2x)
            if (
                mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE)
                and not damage_panel_open
                and not quest_open
                and not scouting_back_visible
                and not unit_popup_open
            )
            else ()
        )
        if arena_orbs and mode == ScreenMode.DEPLOY and board_slots:
            # Reject purple trait-activation / buff auras (e.g. Ace 2/4 purple lightning flames)
            # centered directly on the 3D body of an occupied allied hex in DEPLOY.
            filtered_deploy_orbs: list[ArenaOrb] = []
            for orb in arena_orbs:
                if orb.color == "purple":
                    ox = orb.center[0] * float(CLIENT_WIDTH)
                    oy = orb.center[1] * float(CLIENT_HEIGHT)
                    on_troop_body = False
                    for occ_c in board_slots:
                        hx, hy = self._hex_px[occ_c.row][occ_c.col]
                        if abs(ox - float(hx)) <= 28.0 and (float(hy) - 48.0) <= oy <= (float(hy) + 14.0):
                            on_troop_body = True
                            break
                    if on_troop_body:
                        continue
                filtered_deploy_orbs.append(orb)
            if len(filtered_deploy_orbs) != len(arena_orbs):
                arena_orbs = tuple(filtered_deploy_orbs)

        special_tiles: dict[HexCoord, str] = (
            self._detect_special_tiles(
                grass_hsv_2x,
                arena_orbs=arena_orbs,
                occupied_hexes=frozenset(board_slots.keys()),
                allowed_tiles=self._allowed_tiles_for_modifier(arena_modifier),
            )
            if (
                (mode == ScreenMode.DEPLOY or (mode == ScreenMode.BATTLE and arena_modifier is not None))
                and not damage_panel_open
                and not quest_open
                and not scouting_back_visible
                and not unit_popup_open
                and grass_hsv_2x is not None
            )
            else {}
        )
        if arena_modifier == "cursed_tile":
            if mode != ScreenMode.DEPLOY:
                special_tiles = {}   # Spell effects of a fight look like tiles.
            elif not (damage_panel_open or quest_open or scouting_back_visible or unit_popup_open):
                tile = _glowing_tile(rgb, self._tile_px)
                if tile is not None:
                    special_tiles = {tile: "cursed"}

        active_trait_counts: dict[str, int] = (
            self._read_active_trait_counts(rgb)
            if (
                mode == ScreenMode.DEPLOY
                and not damage_panel_open
                and not quest_open
                and not scouting_back_visible
                and not unit_popup_open
            )
            else {}
        )

        battle_result, eliminated = (_battle_label(rgb, opponents) if mode == ScreenMode.BATTLE
                                     else (None, False))
        return ScreenObservation(
            mode=mode,
            round_number=round_number,
            time_left=time_left,
            elixir=elixir,
            player_hp=player_hp,
            team_deployed=team_deployed,
            team_cap=team_cap,
            damage_panel_open=bool(damage_panel_open),
            scouting_back_visible=bool(scouting_back_visible),
            unit_popup_open=bool(unit_popup_open),
            shop=shop,
            inventory_item_id=inventory_item_id,
            has_inventory_item=bool(has_inventory_item),
            bench_slots=bench_slots,
            board_slots=board_slots,
            quest_options=quest_options,
            quest_fading_in=bool(quest_fading_in),
            quest_claim_ready=quest_claim_ready,
            opponents=opponents,
            scouted_active_traits=scouted_active_traits,
            scouted_board_slots=scouted_board_slots,
            arena_orbs=arena_orbs,
            arena_modifier=arena_modifier,
            special_tiles=special_tiles,
            scouted_bench_count=scouted_bench_count,
            scouted_special_tiles=scouted_special_tiles,
            bench_full_banner=bench_full_banner,
            battle_result=battle_result, eliminated=eliminated,
            active_trait_counts=active_trait_counts,
        )
