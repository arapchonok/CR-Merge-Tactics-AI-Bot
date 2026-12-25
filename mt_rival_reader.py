"""Names and stars of the units on a scouted rival board, from shape and colour together.

The template bank compares a crop with single examples by shape. Against the stone wall behind the
rival's back row, or with a neighbour's health bar across the sprite, the shape of the background
outweighs the unit: it left 5% of rival units unread and misnamed another 3% (royale dummies as
Skeleton King, 3-star archers as Princess). This reader is one linear layer over the bank's shape
features and a coarse colour map of the crop, fitted on hand-checked crops by
``tools/train_rival_reader.py``.

A second linear layer reads the star badge. The older colour rules looked at the 24 px left of the
health bar, but a bronze star often joins the red bar, so the badge lay outside the crop, and one
pearly 4-star badge in four passed for 1 or 2 stars.

``MT_RIVAL_READER=0`` returns to the template bank and the colour rules alone.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

DEFAULT_PATH = Path(__file__).resolve().parent / "assets" / "rival_units.npz"
CROP_W, CROP_H = 48, 64
GRID_X, GRID_Y, BINS = 3, 5, 18
COLOUR_DIM = GRID_X * GRID_Y * BINS
MIN_GAP = 0.10  # lead over the second name needed to name a unit or to overrule the bank
_CELL = ((np.arange(CROP_H) * GRID_Y // CROP_H)[:, None] * GRID_X + np.arange(CROP_W) * GRID_X // CROP_W).ravel()


def colour_features(crops: list[np.ndarray]) -> np.ndarray:
    """Share of 15 hues and 3 greys in a 5x3 grid of each RGB crop, grass left out; unit length."""
    n = len(crops)
    if not n:
        return np.zeros((0, COLOUR_DIM), np.float32)
    tall = np.zeros((n * CROP_H, CROP_W, 3), np.uint8)
    for i, c in enumerate(crops):
        if c.size:
            tall[i * CROP_H : (i + 1) * CROP_H] = (
                c if c.shape[:2] == (CROP_H, CROP_W) else cv2.resize(c, (CROP_W, CROP_H))
            )
    hue, sat, val = (x.reshape(-1).astype(np.int32) for x in cv2.split(cv2.cvtColor(tall, cv2.COLOR_RGB2HSV)))
    vivid = sat >= 90
    shade = np.where(val >= 170, 15, np.where(val >= 90, 16, 17))
    bins = np.where(vivid & (val >= 60), hue // 12, np.where(vivid, 17, shade))
    grass = (hue >= 29) & (hue <= 46) & (sat >= 95) & (val >= 70)
    where = (np.repeat(np.arange(n), CROP_H * CROP_W) * (GRID_X * GRID_Y) + np.tile(_CELL, n)) * BINS + bins
    out = np.sqrt(np.bincount(where, weights=~grass, minlength=n * COLOUR_DIM)).reshape(n, COLOUR_DIM)
    return (out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-6)).astype(np.float32)


def design(shape_feats: np.ndarray, crops: list[np.ndarray]) -> np.ndarray:
    """Input rows of the linear layer: shape, colour, constant."""
    return np.hstack([shape_feats, colour_features(crops), np.ones((len(crops), 1), np.float32)]).astype(np.float32)


BADGE_H, BADGE_LEFT, BADGE_RIGHT = 15, 24, 16  # rows from 4 above the bar; columns around its left end
BADGE_W = BADGE_LEFT + BADGE_RIGHT
_BADGE_CELL = ((np.arange(BADGE_H) // 5)[:, None] * 10 + np.arange(BADGE_W) // 4).ravel()


def badge_features(badges: list[np.ndarray]) -> np.ndarray:
    """Amount of each badge colour in a 10x3 grid, a small copy of the badge, constant."""
    n = len(badges)
    tall = np.concatenate(badges).astype(np.uint8)
    h, s, v = (x.reshape(-1).astype(np.int32) for x in cv2.split(cv2.cvtColor(tall, cv2.COLOR_RGB2HSV)))
    pale = s < 75
    kind = np.zeros(len(h), np.int64)
    for i, mask in enumerate((
        pale & (v >= 190), pale & (v < 190) & (v >= 120), v < 70,
        (h >= 18) & (h <= 34) & (s >= 100) & (v >= 170),  # gold
        (h >= 4) & (h <= 14) & (s >= 75) & (s < 190) & (v >= 140),  # bronze
        ((h <= 4) | (h >= 168)) & (s >= 150) & (v >= 100),  # health bar
        (h >= 22) & (h <= 48) & (s >= 20) & (s < 100) & (v >= 185),  # pearl
        (h >= 70) & (h <= 105) & (s >= 12) & (s < 90) & (v >= 130),  # silver
    ), start=1):
        kind[mask] = i
    kind[(h >= 29) & (h <= 46) & (s >= 95) & (v >= 70) & (kind == 0)] = 9  # grass
    where = (np.repeat(np.arange(n), BADGE_H * BADGE_W) * 30 + np.tile(_BADGE_CELL, n)) * 10 + kind
    amount = np.sqrt(np.bincount(where, minlength=n * 300).reshape(n, 300) / 20.0)
    small = np.stack([cv2.resize(b, (20, 8), interpolation=cv2.INTER_AREA) for b in badges]).reshape(n, -1)
    return np.hstack([amount, small / 255.0 * 0.3, np.ones((n, 1))]).astype(np.float32)


class RivalReader:
    def __init__(self, weights: np.ndarray, ids: list[str], star_weights: np.ndarray | None = None) -> None:
        self.weights, self.ids, self.star_weights = weights, ids, star_weights

    @classmethod
    def load(cls, path: Path | str = DEFAULT_PATH) -> "RivalReader | None":
        if os.environ.get("MT_RIVAL_READER") == "0":
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                return cls(
                    np.asarray(data["weights"], np.float32), [str(x) for x in data["ids"]],
                    np.asarray(data["star_weights"], np.float32),
                )
        except (OSError, KeyError, ValueError):
            return None

    def guess(self, shape_feats: np.ndarray, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        """Best name ('' = no unit can be made out) and its lead over the next one, per crop."""
        if not crops:
            return []
        score = design(shape_feats, crops) @ self.weights
        two = np.argpartition(-score, 1, axis=1)[:, :2]
        rows = np.arange(len(crops))
        a, b = score[rows, two[:, 0]], score[rows, two[:, 1]]
        best = np.where(a >= b, two[:, 0], two[:, 1])
        return [(self.ids[k], float(abs(x - y))) for k, x, y in zip(best, a, b)]

    def stars(self, badges: list[np.ndarray], fallback: list[int]) -> list[int]:
        """Stars 1-4 of each badge crop; ``fallback`` where the crop is cut off by the frame."""
        out = list(fallback)
        whole = [i for i, b in enumerate(badges) if b.shape == (BADGE_H, BADGE_W, 3)]
        if whole and self.star_weights is not None:
            score = badge_features([badges[i] for i in whole]) @ self.star_weights
            for i, k in zip(whole, score.argmax(axis=1)):
                out[i] = int(k) + 1
        return out

    def settle(self, shape_feats: np.ndarray, crops: list[np.ndarray], bank: list[str | None]) -> list[str | None]:
        """The bank's names, completed and corrected wherever this reader is sure."""
        return [
            old if gap < MIN_GAP else (name or None)
            for old, (name, gap) in zip(bank, self.guess(shape_feats, crops))
        ]
