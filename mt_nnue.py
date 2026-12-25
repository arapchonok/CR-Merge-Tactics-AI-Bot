"""Merge-NNUE: Fast Neural Board Evaluator for Clash Royale: Merge Tactics.

Architecture:
- Siamese pairwise Bradley-Terry + HP-margin value network ``V(board) -> float``.
- Training backend:
  * Automatically uses **PyTorch CUDA GPU** (``cuda:0``) on RunPod when ``torch``
    is available, training tens of thousands of combat matchups in seconds.
  * Cleanly falls back to a vectorized **pure-NumPy Adam** trainer when ``torch``
    is not installed locally.
- Inference backend:
  * Pure-NumPy ``float32`` forward pass (``92 -> 96 -> 48 -> 1``) taking ~15 µs
    per board evaluation with zero runtime dependency on PyTorch.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from contracts import HexCoord, OwnedUnit
from mt_data import ITEMS, TRAITS, TROOPS, _normalize_id, get_item, get_troop, is_board_modifier

SORTED_TROOP_IDS: tuple[str, ...] = tuple(sorted(TROOPS.keys()))
SORTED_TRAIT_IDS: tuple[str, ...] = tuple(sorted(TRAITS.keys()))
SORTED_EQUIP_IDS: tuple[str, ...] = tuple(
    sorted(iid for iid, spec in ITEMS.items() if spec.kind == "equipment")
)

_TROOP_IDX: dict[str, int] = {tid: i for i, tid in enumerate(SORTED_TROOP_IDS)}
_TRAIT_IDX: dict[str, int] = {tr: i for i, tr in enumerate(SORTED_TRAIT_IDS)}
_EQUIP_IDX: dict[str, int] = {eq: i for i, eq in enumerate(SORTED_EQUIP_IDS)}

FEATURE_DIM: int = len(SORTED_TROOP_IDS) * 2 + len(SORTED_TRAIT_IDS) + len(SORTED_EQUIP_IDS) + 9
DEFAULT_NNUE_PATH: Path = Path(__file__).resolve().parent / "assets" / "learned_nnue.npz"


def encode_board_features(
    board: Mapping[Any, Any] | Sequence[tuple[str, int, tuple[int, int], str | None]],
    *,
    arena_modifier: str | None = None,
) -> np.ndarray:
    """Encode a half-board into a 92-dim float32 feature vector for Merge-NNUE."""
    feat = np.zeros(FEATURE_DIM, dtype=np.float32)
    entries: list[tuple[str, int, int, str | None]] = []

    if isinstance(board, Mapping):
        for coord, u in board.items():
            if isinstance(u, OwnedUnit):
                tid = _normalize_id(u.troop_id)
                stars = int(u.stars)
                item_id = _normalize_id(u.item_id) if u.item_id else None
            elif isinstance(u, Mapping):
                tid = _normalize_id(u.get("troop_id"))
                stars = int(u.get("stars", 1) or 1)
                item_id = _normalize_id(u.get("item_id")) or None
            else:
                continue
            if is_board_modifier(tid) or tid not in _TROOP_IDX:
                continue
            if isinstance(coord, HexCoord):
                row = coord.row
            elif isinstance(coord, tuple) and len(coord) >= 2:
                row = int(coord[0])
            elif isinstance(coord, str) and "," in coord:
                row = int(coord.split(",", 1)[0])
            else:
                row = 1
            entries.append((tid, max(1, min(4, stars)), row, item_id))
    else:
        for tid_raw, stars_raw, coord_rc, item_raw in board:
            tid = _normalize_id(tid_raw)
            if is_board_modifier(tid) or tid not in _TROOP_IDX:
                continue
            row = int(coord_rc[0]) if coord_rc else 1
            item_id = _normalize_id(item_raw) if item_raw else None
            entries.append((tid, max(1, min(4, int(stars_raw))), row, item_id))

    if not entries:
        return feat

    n_troops = len(SORTED_TROOP_IDS)
    n_traits = len(SORTED_TRAIT_IDS)
    n_equips = len(SORTED_EQUIP_IDS)
    off_traits = n_troops * 2
    off_equips = off_traits + n_traits
    off_global = off_equips + n_equips

    seen_troops: set[str] = set()
    trait_counts: dict[str, int] = {}
    unit_cnt = 0
    star_sum = 0
    c3_plus = 0
    c4 = 0
    front_cnt = 0
    back_cnt = 0
    elixir_value = 0.0
    item_cnt = 0

    for tid, stars, row, item_id in entries:
        unit_cnt += 1
        star_sum += stars
        if stars >= 3:
            c3_plus += 1
        if stars >= 4:
            c4 += 1
        spec = get_troop(tid)
        if spec.position_role in ("front_tank", "front_bruiser"):
            front_cnt += 1
        else:
            back_cnt += 1
        elixir_value += float(spec.cost * (1 << (stars - 1)))

        t_i = _TROOP_IDX[tid]
        st_norm = float(stars) * 0.25
        if st_norm > feat[2 * t_i]:
            feat[2 * t_i] = st_norm
        row_flag = 1.0 if row <= 1 else 0.35
        if row_flag > feat[2 * t_i + 1]:
            feat[2 * t_i + 1] = row_flag

        unit_tr_set = set(spec.traits)
        if tid not in seen_troops:
            seen_troops.add(tid)
            for tr in spec.traits:
                trait_counts[tr] = trait_counts.get(tr, 0) + 1

        if item_id:
            item_cnt += 1
            ispec = get_item(item_id)
            if ispec.kind == "emblem" and ispec.granted_trait in TRAITS:
                if ispec.granted_trait not in unit_tr_set:
                    trait_counts[ispec.granted_trait] = (
                        trait_counts.get(ispec.granted_trait, 0) + 1
                    )
            elif item_id in _EQUIP_IDX:
                eq_i = _EQUIP_IDX[item_id]
                feat[off_equips + eq_i] = max(feat[off_equips + eq_i], st_norm)

    for tr_id, cnt in trait_counts.items():
        if tr_id not in _TRAIT_IDX:
            continue
        tspec = TRAITS[tr_id]
        tier_val = 0.0
        n_th = len(tspec.thresholds)
        for idx_th, th in enumerate(tspec.thresholds):
            if cnt >= th:
                tier_val = float(idx_th + 1) / float(max(1, n_th))
        if tier_val > 0.0:
            feat[off_traits + _TRAIT_IDX[tr_id]] = tier_val

    mod = _normalize_id(arena_modifier)
    feat[off_global + 0] = min(1.2, unit_cnt / 6.0)
    feat[off_global + 1] = min(1.5, star_sum / 18.0)
    feat[off_global + 2] = min(1.5, c3_plus / 4.0)
    feat[off_global + 3] = min(1.5, c4 / 2.0)
    feat[off_global + 4] = min(1.5, front_cnt / 4.0)
    feat[off_global + 5] = min(1.5, back_cnt / 4.0)
    feat[off_global + 6] = min(2.0, elixir_value / 40.0)
    feat[off_global + 7] = min(1.5, item_cnt / 4.0)
    feat[off_global + 8] = (
        1.0
        if mod in ("last_stand", "monster_drink", "cursed_tile", "invisibility_tile")
        else 0.0
    )
    return feat


@dataclass
class MergeNNUE:
    """Compact 92 -> 96 -> 48 -> 1 board strength network with pure-NumPy inference."""

    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    w3: np.ndarray
    b3: np.ndarray

    @classmethod
    def create_random(
        cls,
        *,
        in_dim: int = FEATURE_DIM,
        h1: int = 96,
        h2: int = 48,
        seed: int = 42,
    ) -> MergeNNUE:
        rng = np.random.default_rng(seed)
        w1 = (rng.standard_normal((in_dim, h1)) * np.sqrt(2.0 / in_dim)).astype(np.float32)
        b1 = np.zeros(h1, dtype=np.float32)
        w2 = (rng.standard_normal((h1, h2)) * np.sqrt(2.0 / h1)).astype(np.float32)
        b2 = np.zeros(h2, dtype=np.float32)
        w3 = (rng.standard_normal((h2, 1)) * np.sqrt(1.0 / h2)).astype(np.float32)
        b3 = np.zeros(1, dtype=np.float32)
        return cls(w1=w1, b1=b1, w2=w2, b2=b2, w3=w3, b3=b3)

    def predict_batch(self, x: np.ndarray) -> np.ndarray:
        """Evaluate batch ``(N, FEATURE_DIM)`` -> ``(N,)`` raw board strength logits."""
        z1 = np.maximum(0.0, x @ self.w1 + self.b1)
        z2 = np.maximum(0.0, z1 @ self.w2 + self.b2)
        out = z2 @ self.w3 + self.b3
        return out.reshape(-1)

    def score_board(
        self,
        board: Mapping[Any, Any] | Sequence[tuple[str, int, tuple[int, int], str | None]],
        *,
        arena_modifier: str | None = None,
    ) -> float:
        """Microsecond single-board strength prediction in roughly [-15, +15] scale."""
        x = encode_board_features(board, arena_modifier=arena_modifier)
        z1 = np.maximum(0.0, x @ self.w1 + self.b1)
        z2 = np.maximum(0.0, z1 @ self.w2 + self.b2)
        val = float((z2 @ self.w3)[0] + self.b3[0])
        return val * 4.0

    def save(self, path: str | Path = DEFAULT_NNUE_PATH) -> Path:
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_p,
            w1=self.w1.astype(np.float32),
            b1=self.b1.astype(np.float32),
            w2=self.w2.astype(np.float32),
            b2=self.b2.astype(np.float32),
            w3=self.w3.astype(np.float32),
            b3=self.b3.astype(np.float32),
        )
        return out_p

    @classmethod
    def load(cls, path: str | Path = DEFAULT_NNUE_PATH) -> MergeNNUE | None:
        in_p = Path(path)
        if not in_p.is_file():
            return None
        try:
            with np.load(in_p, allow_pickle=False) as data:
                model = cls(**{name: data[name].astype(np.float32)
                               for name in ("w1", "b1", "w2", "b2", "w3", "b3")})
            h1, h2 = model.b1.size, model.b2.size
            if (not h1 or not h2 or model.w1.shape != (FEATURE_DIM, h1)
                    or model.b1.shape != (h1,) or model.w2.shape != (h1, h2)
                    or model.b2.shape != (h2,) or model.w3.shape != (h2, 1)
                    or model.b3.shape != (1,) or any(not np.isfinite(a).all() for a in vars(model).values())):
                return None
            return model
        except Exception:
            return None


def _pair_split(xa: np.ndarray, xb: np.ndarray, rng: np.random.Generator):
    """Keep A/B, B/A and repeated outcomes of the same matchup together."""
    both = np.ascontiguousarray(np.concatenate([xa, xb], axis=0))
    raw = both.view(np.dtype((np.void, both.dtype.itemsize * both.shape[1]))).ravel()
    ids = np.unique(raw, return_inverse=True)[1].reshape(2, -1)
    pairs = np.sort(ids, axis=0).T
    unique, groups = np.unique(pairs, axis=0, return_inverse=True)
    total = len(unique)
    n_val = max(1, total // 10) if total >= 2 else 0
    is_val = np.zeros(total, dtype=bool)
    is_val[rng.permutation(total)[:n_val]] = True
    mask = is_val[groups.ravel()]
    return np.flatnonzero(~mask), np.flatnonzero(mask)


def train_merge_nnue(
    xa: np.ndarray,
    xb: np.ndarray,
    win_a: np.ndarray,
    hp_delta_a: np.ndarray | None = None,
    *,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    prefer_cuda: bool = True,
    repeat: np.ndarray | None = None,
    dedupe: bool = True,
) -> tuple[MergeNNUE, dict[str, Any]]:
    """Train Siamese Merge-NNUE on pairwise combat outcomes (PyTorch CUDA or NumPy Adam).

    ``repeat`` gives per-sample training weights as integer repetition counts; repetition is
    applied *after* the train/validation split and identical samples are collapsed first, so
    an upweighted or duplicated sample can never sit in both train and validation."""
    n = int(xa.shape[0])
    if n == 0:
        return MergeNNUE.create_random(seed=seed), {"backend": "empty", "samples": 0, "val_samples": 0,
                                                      "val_decisive": 0, "val_acc": None, "val_majority": None,
                                                      "val_brier": None}

    xa_f = np.asarray(xa, dtype=np.float32)
    xb_f = np.asarray(xb, dtype=np.float32)
    y_win = np.asarray(win_a, dtype=np.float32).reshape(-1)
    y_margin = (
        np.clip(np.asarray(hp_delta_a, dtype=np.float32).reshape(-1) / 4.0, -1.5, 1.5)
        if hp_delta_a is not None
        else (y_win * 2.0 - 1.0)
    )

    if (xa_f.shape != (n, FEATURE_DIM) or xb_f.shape != xa_f.shape
            or y_win.shape != (n,) or y_margin.shape != (n,)
            or not np.isfinite(xa_f).all() or not np.isfinite(xb_f).all()
            or not np.all((0 <= y_win) & (y_win <= 1))):
        raise ValueError("Invalid paired training features or outcomes")

    rep = (
        np.ones(n, dtype=np.int64)
        if repeat is None
        else np.clip(np.asarray(repeat, dtype=np.int64).reshape(-1), 1, None)
    )
    if len(rep) != n:
        raise ValueError("Expected one repeat count for each training pair")
    n_raw = n
    if dedupe and n > 1:
        # A missing combat margin must not inherit a synthetic target during deduplication.
        key = np.column_stack([xa_f, xb_f, y_win, np.nan_to_num(y_margin, nan=-2.0)])
        _, first_idx, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
        rep_u = np.zeros(len(first_idx), dtype=np.int64)
        np.add.at(rep_u, np.asarray(inverse).reshape(-1), rep)
        xa_f, xb_f = xa_f[first_idx], xb_f[first_idx]
        y_win, y_margin = y_win[first_idx], y_margin[first_idx]
        rep = rep_u
        n = int(len(first_idx))

    # 90/10 train-validation split (with antisymmetric A<->B augmentation on train set)
    rng = np.random.default_rng(seed)
    tr_idx, va_idx = _pair_split(xa_f, xb_f, rng)
    tr_idx = np.repeat(tr_idx, rep[tr_idx])

    xa_tr = np.concatenate([xa_f[tr_idx], xb_f[tr_idx]], axis=0)
    xb_tr = np.concatenate([xb_f[tr_idx], xa_f[tr_idx]], axis=0)
    yw_tr = np.concatenate([y_win[tr_idx], 1.0 - y_win[tr_idx]], axis=0)
    ym_tr = np.concatenate([y_margin[tr_idx], -y_margin[tr_idx]], axis=0)

    # Try PyTorch (CUDA GPU on RunPod!) first
    try:
        import torch
        import torch.nn as nn

        device = torch.device(
            "cuda" if (prefer_cuda and torch.cuda.is_available()) else "cpu"
        )
        torch.manual_seed(seed)

        class _TorchNNUE(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(FEATURE_DIM, 96)
                self.fc2 = nn.Linear(96, 48)
                self.fc3 = nn.Linear(48, 1)

            def forward_one(self, x: Any) -> Any:
                h1 = torch.relu(self.fc1(x))
                h2 = torch.relu(self.fc2(h1))
                return self.fc3(h2).squeeze(-1)

        net = _TorchNNUE().to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
        bce = nn.BCEWithLogitsLoss()
        # Real HP changes include stage effects. NaN marks a missing margin, keeping only BCE.

        t_xa = torch.from_numpy(xa_tr).to(device)
        t_xb = torch.from_numpy(xb_tr).to(device)
        t_yw = torch.from_numpy(yw_tr).to(device)
        t_ym = torch.from_numpy(ym_tr).to(device)
        n_tr = t_xa.shape[0]
        last_loss = 0.0

        for _ in range(max(1, epochs)):
            idx_e = torch.randperm(n_tr, device=device)
            for s in range(0, n_tr, batch_size):
                b_i = idx_e[s : s + batch_size]
                va = net.forward_one(t_xa[b_i])
                vb = net.forward_one(t_xb[b_i])
                diff = va - vb
                margin = t_ym[b_i]
                err = torch.tanh(diff * 0.5) * 1.5 - torch.nan_to_num(margin)
                loss = bce(diff, t_yw[b_i]) + 0.25 * (err.square() * torch.isfinite(margin)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                last_loss = float(loss.detach().cpu().item())

        with torch.no_grad():
            w1 = net.fc1.weight.detach().cpu().numpy().T.astype(np.float32)
            b1 = net.fc1.bias.detach().cpu().numpy().astype(np.float32)
            w2 = net.fc2.weight.detach().cpu().numpy().T.astype(np.float32)
            b2 = net.fc2.bias.detach().cpu().numpy().astype(np.float32)
            w3 = net.fc3.weight.detach().cpu().numpy().T.astype(np.float32)
            b3 = net.fc3.bias.detach().cpu().numpy().astype(np.float32)
        model = MergeNNUE(w1=w1, b1=b1, w2=w2, b2=b2, w3=w3, b3=b3)
        backend_name = f"torch:{device.type}"
    except ImportError:
        # Pure-NumPy vectorized mini-batch Adam fallback
        model = MergeNNUE.create_random(seed=seed)
        params = [model.w1, model.b1, model.w2, model.b2, model.w3, model.b3]
        m_adam = [np.zeros_like(p) for p in params]
        v_adam = [np.zeros_like(p) for p in params]
        step_t = 0
        last_loss = 0.0
        n_tr = xa_tr.shape[0]

        for _ in range(max(1, epochs)):
            idx_e = rng.permutation(n_tr)
            for s in range(0, n_tr, batch_size):
                b_i = idx_e[s : s + batch_size]
                bs = float(len(b_i))
                xa_b, xb_b, y_b = xa_tr[b_i], xb_tr[b_i], yw_tr[b_i]

                z1a = xa_b @ model.w1 + model.b1
                h1a = np.maximum(0.0, z1a)
                z2a = h1a @ model.w2 + model.b2
                h2a = np.maximum(0.0, z2a)
                va = (h2a @ model.w3 + model.b3).reshape(-1)

                z1b = xb_b @ model.w1 + model.b1
                h1b = np.maximum(0.0, z1b)
                z2b = h1b @ model.w2 + model.b2
                h2b = np.maximum(0.0, z2b)
                vb = (h2b @ model.w3 + model.b3).reshape(-1)

                diff = np.clip(va - vb, -20.0, 20.0)
                prob = 1.0 / (1.0 + np.exp(-diff))
                last_loss = float(
                    -np.mean(y_b * np.log(prob + 1e-7) + (1.0 - y_b) * np.log(1.0 - prob + 1e-7))
                )
                # Match the masked auxiliary HP loss used by PyTorch.
                tanh = np.tanh(diff * 0.5)
                margin = ym_tr[b_i]
                err = np.where(np.isfinite(margin), 1.5 * tanh - margin, 0.0)
                last_loss += 0.25 * float(np.mean(err ** 2))
                grad = prob - y_b + 0.375 * err * (1.0 - tanh ** 2)
                d_diff = (grad / bs).astype(np.float32).reshape(-1, 1)

                # Gradients from A (+d_diff) and B (-d_diff)
                gw3 = h2a.T @ d_diff - h2b.T @ d_diff + weight_decay * model.w3
                gb3 = np.zeros_like(model.b3)  # b3 cancels out in pairwise diff

                dh2a = (d_diff @ model.w3.T) * (z2a > 0.0)
                dh2b = (-d_diff @ model.w3.T) * (z2b > 0.0)
                gw2 = h1a.T @ dh2a + h1b.T @ dh2b + weight_decay * model.w2
                gb2 = dh2a.sum(axis=0) + dh2b.sum(axis=0)

                dh1a = (dh2a @ model.w2.T) * (z1a > 0.0)
                dh1b = (dh2b @ model.w2.T) * (z1b > 0.0)
                gw1 = xa_b.T @ dh1a + xb_b.T @ dh1b + weight_decay * model.w1
                gb1 = dh1a.sum(axis=0) + dh1b.sum(axis=0)

                grads = [gw1, gb1, gw2, gb2, gw3, gb3]
                step_t += 1
                bc1 = 1.0 - 0.9**step_t
                bc2 = 1.0 - 0.999**step_t
                for idx_p, (p, g) in enumerate(zip(params, grads)):
                    m_adam[idx_p] = 0.9 * m_adam[idx_p] + 0.1 * g
                    v_adam[idx_p] = 0.999 * v_adam[idx_p] + 0.001 * (g * g)
                    m_hat = m_adam[idx_p] / bc1
                    v_hat = v_adam[idx_p] / bc2
                    p -= (lr * m_hat / (np.sqrt(v_hat) + 1e-8)).astype(np.float32)

        backend_name = "numpy:adam"

    # Evaluate validation pairwise accuracy on decisive (non-draw) matchups
    decisive = np.abs(y_win[va_idx] - 0.5) > 0.1
    if np.any(decisive):
        va_pred = model.predict_batch(xa_f[va_idx]) - model.predict_batch(xb_f[va_idx])
        actual = y_win[va_idx][decisive] > 0.5
        scores = va_pred[decisive]
        val_acc = float(np.mean(np.where(scores == 0, 0.5, (scores > 0) == actual)))
        val_baseline = float(max(actual.mean(), 1 - actual.mean()))
        prob = 1.0 / (1.0 + np.exp(-np.clip(scores, -40, 40)))
        val_brier = float(np.mean((prob - actual) ** 2))
    else:
        val_acc = val_baseline = val_brier = None

    return model, {
        "backend": backend_name,
        "samples": n,
        "samples_raw": n_raw,
        "val_samples": int(len(va_idx)),
        "val_decisive": int(decisive.sum()),
        "val_majority": round(val_baseline, 4) if val_baseline is not None else None,
        "val_brier": round(val_brier, 5) if val_brier is not None else None,
        "loss": round(last_loss, 5),
        "val_acc": round(val_acc, 4) if val_acc is not None else None,
    }
