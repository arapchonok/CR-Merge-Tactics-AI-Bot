"""Offline combat simulator parameter fitting & Leave-One-Session-Out (LOSO) CV.

Fits ``mt_combat.fight`` multipliers via regularized likelihood maximization
(binary cross-entropy on ``lost_hp`` + optional Poisson deviance on ``hp_loss``,
with L2 prior toward identity ``1.0``), strictly evaluated via LOSO CV across
sessions. Also fits and LOSO-evaluates a fast-sim calibrator (Platt scaling &
isotonic regression) for ``mt_sim.estimate_matchup``.

NEVER includes the sealed holdout session (``session_rec23``) in
training, fitting, or CV.

Usage:
    python -m tools.fit_combat --out %TEMP%\\fit_report.json
    python -m tools.fit_combat --data runs/combat_dataset_v3/verified.jsonl --out report.json
    python -m tools.fit_combat --out report.json --write-params assets/combat_params_s12.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from mt_combat import (
    DEFAULT_COMBAT_PARAMS,
    DEFAULT_PARAMS_PATH,
    FIXED,
    HIT,
    Side,
    fight,
    parse_combat_params,
)
from mt_data import TROOPS, _normalize_id, is_board_modifier
from mt_rules import VERSION as RULES_VERSION
from mt_sim import SimUnit, estimate_matchup
from tools.combat_data_v3 import (
    DEFAULT_LABEL_PATHS,
    ROOT,
    SEALED_HOLDOUT_SESSION,
    collect_dataset,
    is_sealed_holdout,
)

# ---------------------------------------------------------------------------
# Data structures & loaders
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FightExample:
    sample_id: str
    session: str
    match_generation: int
    prev_round: int
    ours: tuple[SimUnit, ...]
    enemy: tuple[SimUnit, ...]
    modifier: str | None
    ruler: str
    enemy_ruler: str
    lost_hp: int
    hp_loss: int
    hp_delta: int
    outcome: str
    real_win: float | None
    assisted: bool
    our_troops: frozenset[str]
    enemy_troops: frozenset[str]
    all_troops: frozenset[str]
    our_traits: tuple[tuple[str, int], ...] = ()
    our_tiles: tuple[tuple[tuple[int, int], str], ...] = ()
    hp_censored: bool = False


def _board_to_sim_units(raw: Mapping[str, Any] | None, *, with_items: bool = True) -> tuple[SimUnit, ...]:
    units: list[SimUnit] = []
    for rc_key, info in sorted((raw or {}).items()):
        if not isinstance(info, Mapping) or "," not in str(rc_key):
            continue
        tid = _normalize_id(info.get("troop_id"))
        if not tid:
            continue
        bldg = is_board_modifier(tid)
        if not bldg and tid not in TROOPS:
            continue
        r_s, c_s = str(rc_key).split(",", 1)
        rc = (max(0, min(3, int(r_s))), max(0, min(4, int(c_s))))
        stars = max(1, min(4, int(info.get("stars", 1) or 1)))
        item = _normalize_id(info.get("item_id")) if with_items else ""
        if with_items and info.get("has_item") and not item:
            item = "unknown_item"  # sampled in mt_combat using the common rollout seed
        units.append(SimUnit(tid, stars, rc, items=(item,) if item else (), is_building=bldg))
    return tuple(units)


def rows_to_examples(
    rows: Sequence[Mapping[str, Any]],
    *,
    allow_sealed_holdout: bool = False,
) -> list[FightExample]:
    """Convert v3 dataset rows into ``FightExample`` objects, guarding against holdout leakage."""
    examples: list[FightExample] = []
    for r in rows:
        sess = str(r.get("session") or str(r.get("sample_id", "")).split("/")[0])
        if not allow_sealed_holdout and is_sealed_holdout(sess):
            raise ValueError(
                f"Sealed holdout session {SEALED_HOLDOUT_SESSION} found in training/CV data "
                f"(sample_id={r.get('sample_id')}). Refusing to proceed."
            )
        ours = _board_to_sim_units(r.get("prev_round_board"), with_items=True)
        enemy = _board_to_sim_units(r.get("battle_enemy_board"), with_items=True)
        if not any(not u.is_building for u in ours) or not any(not u.is_building for u in enemy):
            continue
        hb, ha = r.get("hp_before"), r.get("hp_after")
        if r.get("hp_delta") is not None:
            hp_delta = int(r["hp_delta"])
        elif isinstance(hb, int) and isinstance(ha, int):
            hp_delta = ha - hb
        else:
            continue
        hp_loss = int(r["hp_loss"]) if r.get("hp_loss") is not None else max(0, -hp_delta)
        lost_hp = int(r["lost_hp"]) if r.get("lost_hp") is not None else (1 if hp_delta < 0 else 0)
        outcome = str(r.get("outcome") or ("loss" if lost_hp else "unknown")).lower()
        real_win = r.get("real_win")
        if real_win is None:
            real_win = {"win": 1.0, "draw": 0.5, "loss": 0.0}.get(outcome)
        our_t = frozenset(u.troop_id for u in ours if not u.is_building)
        en_t = frozenset(u.troop_id for u in enemy if not u.is_building)
        ruler_str = str(r.get("ruler") or "")
        our_traits_pairs: tuple[tuple[str, int], ...] = ()
        raw_dt = r.get("dummy_traits")
        if isinstance(raw_dt, (list, tuple)) and raw_dt:
            dt_clean = [_normalize_id(t) for t in raw_dt if isinstance(t, str) and _normalize_id(t)]
            if dt_clean:
                bonuses: Counter[str] = Counter(dt_clean)
                seen_u: set[str] = set()
                for u in ours:
                    if u.is_building or u.troop_id not in TROOPS:
                        continue
                    nat = TROOPS[u.troop_id].traits
                    if u.troop_id not in seen_u:
                        seen_u.add(u.troop_id)
                        for tr in nat:
                            if tr in bonuses:
                                bonuses[tr] += 1
                    for it in u.items:
                        if it.endswith("_emblem"):
                            etr = it[:-7]
                            if etr in bonuses and etr not in nat:
                                bonuses[etr] += 1
                if ruler_str == "goblin_queen" and "goblin" in bonuses:
                    bonuses["goblin"] += 1
                elif ruler_str == "barbarian_king" and "clan" in bonuses:
                    bonuses["clan"] += 1
                our_traits_pairs = tuple(sorted(bonuses.items()))
        our_tiles_pairs: tuple[tuple[tuple[int, int], str], ...] = ()
        raw_st = r.get("special_tiles")
        if isinstance(raw_st, Mapping) and raw_st:
            t_items: list[tuple[tuple[int, int], str]] = []
            for k_rc, tv in sorted(raw_st.items()):
                if "," in str(k_rc) and isinstance(tv, str) and tv:
                    rs, cs = str(k_rc).split(",", 1)
                    t_items.append(((max(0, min(3, int(rs))), max(0, min(4, int(cs)))), tv))
            our_tiles_pairs = tuple(t_items)
        examples.append(
            FightExample(
                sample_id=str(r.get("sample_id") or f"{sess}/{r.get('match_generation')}/{r.get('prev_round')}"),
                session=sess,
                match_generation=int(r.get("match_generation") or 0),
                prev_round=int(r.get("prev_round") or 0),
                ours=ours,
                enemy=enemy,
                modifier=r.get("arena_modifier"),
                ruler=ruler_str,
                enemy_ruler=str(r.get("enemy_ruler") or ""),
                lost_hp=lost_hp,
                hp_loss=hp_loss,
                hp_censored=ha == 0 and hp_loss > 0,
                hp_delta=hp_delta,
                outcome=outcome,
                real_win=float(real_win) if real_win is not None else None,
                assisted=bool(r.get("assisted") or r.get("mixed") or r.get("manual")),
                our_troops=our_t,
                enemy_troops=en_t,
                all_troops=our_t | en_t,
                our_traits=our_traits_pairs,
                our_tiles=our_tiles_pairs,
            )
        )
    return examples


def load_examples_from_jsonl(path: Path, *, allow_sealed_holdout: bool = False) -> list[FightExample]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows_to_examples(rows, allow_sealed_holdout=allow_sealed_holdout)


# ---------------------------------------------------------------------------
# Simulation & Metrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FightPred:
    p_loss: float
    p_loss_smooth: float
    p_win: float
    pred_hp_loss: float
    pred_hp_delta: float
    avg_elapsed: float


def simulate_example(
    ex: FightExample,
    params: Mapping[str, Any] | None = None,
    *,
    rollouts: int = 24,
    seed_base: int = 4242,
    smooth_alpha: float = 0.5,
) -> FightPred:
    """Run ``mt_combat.fight`` for *rollouts* fixed seeds (Common Random Numbers)."""
    parsed = parse_combat_params(params)
    ctx = (Side(ex.ruler), Side(ex.enemy_ruler))
    our_tr = dict(ex.our_traits) if ex.our_traits else None
    our_tl = dict(ex.our_tiles) if ex.our_tiles else None
    n = max(1, int(rollouts))
    loss_cnt = 0
    win_sum = 0.0
    hp_loss_sum = 0
    hp_delta_sum = 0
    dur_sum = 0.0
    for j in range(n):
        res = fight(
            ex.ours,
            ex.enemy,
            seed=seed_base + j,
            context=ctx,
            modifier=ex.modifier,
            traits=(our_tr, None),
            tiles=(our_tl, None),
            params=parsed,
        )
        if res.hp_delta < 0:
            loss_cnt += 1
            hp_loss_sum += -res.hp_delta
        win_sum += 0.5 if res.hp_delta == 0 else float(res.win)
        hp_delta_sum += res.hp_delta
        dur_sum += float(res.elapsed_seconds or 0.0)
    p_loss = loss_cnt / n
    p_loss_smooth = (loss_cnt + smooth_alpha) / (n + 2.0 * smooth_alpha)
    return FightPred(
        p_loss=p_loss,
        p_loss_smooth=p_loss_smooth,
        p_win=win_sum / n,
        pred_hp_loss=hp_loss_sum / n,
        pred_hp_delta=hp_delta_sum / n,
        avg_elapsed=dur_sum / n,
    )


def evaluate_predictions(
    examples: Sequence[FightExample],
    preds: Sequence[FightPred],
    *,
    eps: float = 1e-3,
) -> dict[str, Any]:
    """Compute Brier, accuracy, log-loss, AUC, and HP-loss MAE on ``lost_hp`` & ``hp_loss``."""
    n = len(examples)
    if n == 0:
        return {
            "n_fights": 0,
            "base_rate": None,
            "constant_brier": None,
            "brier": None,
            "acc": None,
            "logloss": None,
            "hp_mae": None,
            "auc": None,
            "mean_pred": None,
        }
    y = np.array([float(ex.lost_hp) for ex in examples], dtype=np.float64)
    p = np.array([float(pr.p_loss) for pr in preds], dtype=np.float64)
    hp_true = np.array([float(ex.hp_loss) for ex in examples], dtype=np.float64)
    hp_pred = np.array([float(pr.pred_hp_loss) for pr in preds], dtype=np.float64)

    base = float(np.mean(y))
    const_brier = float(np.mean((base - y) ** 2))
    brier = float(np.mean((p - y) ** 2))
    acc = float(np.mean((p >= 0.5) == (y >= 0.5)))
    p_clip = np.clip(p, eps, 1.0 - eps)
    logloss = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))
    # A knockout at 1 HP establishes only that the damage was >= 1.
    exact = np.asarray([not ex.hp_censored for ex in examples])
    hp_mae = float(np.mean(np.abs(hp_pred[exact] - hp_true[exact]))) if exact.any() else None

    pos = p[y >= 0.5]
    neg = p[y < 0.5]
    auc: float | None = None
    if len(pos) > 0 and len(neg) > 0:
        diff = pos[:, None] - neg[None, :]
        auc = float(np.mean((diff > 0) + 0.5 * (diff == 0)))

    return {
        "n_fights": n,
        "base_rate": round(base, 4),
        "constant_brier": round(const_brier, 4),
        "brier": round(brier, 4),
        "acc": round(acc, 4),
        "logloss": round(logloss, 4),
        "hp_mae": round(hp_mae, 4) if hp_mae is not None else None,
        "exact_hp_samples": int(exact.sum()),
        "auc": round(auc, 4) if auc is not None else None,
        "mean_pred": round(float(np.mean(p)), 4),
    }


def _prob_metrics(y_true: np.ndarray, p_pred: np.ndarray, *, eps: float = 1e-3) -> dict[str, Any]:
    n = len(y_true)
    if n == 0:
        return {"n": 0, "brier": None, "acc": None, "logloss": None, "auc": None}
    p_clip = np.clip(p_pred, eps, 1.0 - eps)
    brier = float(np.mean((p_pred - y_true) ** 2))
    acc = float(np.mean((p_pred >= 0.5) == (y_true >= 0.5)))
    logloss = float(-np.mean(y_true * np.log(p_clip) + (1.0 - y_true) * np.log(1.0 - p_clip)))
    pos = p_pred[y_true >= 0.5]
    neg = p_pred[y_true < 0.5]
    auc = None
    if len(pos) > 0 and len(neg) > 0:
        diff = pos[:, None] - neg[None, :]
        auc = round(float(np.mean((diff > 0) + 0.5 * (diff == 0))), 4)
    return {
        "n": int(n),
        "brier": round(brier, 4),
        "acc": round(acc, 4),
        "logloss": round(logloss, 4),
        "auc": auc,
        "mean_pred": round(float(np.mean(p_pred)), 4),
    }


# ---------------------------------------------------------------------------
# Detailed-Sim Parameter Fitting (Coordinate Pattern Search + L2 Prior)
# ---------------------------------------------------------------------------

# (name, default, lo, hi, scale_type)
# scale_type: "log" penalizes (log(v/default))^2; "linear" penalizes ((v-default)/default)^2
GLOBAL_PARAM_SPECS: tuple[tuple[str, float, float, float, str], ...] = (
    ("move_speed_mult", 1.0, 0.60, 1.65, "log"),
    ("hit_speed_mult", 1.0, 0.70, 1.45, "log"),
    ("fixed_timer_mult", 1.0, 0.65, 1.55, "log"),
    ("first_attack_delay", 0.2, 0.05, 0.60, "log"),
    ("ability_damage_mult", 1.0, 0.65, 1.55, "log"),
    ("shield_mult", 1.0, 0.50, 1.60, "log"),
    ("hp_mult", 1.0, 0.75, 1.35, "log"),
    ("damage_mult", 1.0, 0.75, 1.35, "log"),
    ("hit_threshold_scale", 1.0, 0.70, 1.45, "log"),
    ("crit_chance", 0.15, 0.0, 0.35, "linear"),
    ("crit_mult", 1.5, 1.15, 2.10, "log"),
)


def params_l2_penalty(
    params: Mapping[str, Any],
    *,
    l2_global: float = 80.0,
    l2_troop: float = 200.0,
) -> float:
    """Compute Bayesian MAP L2 prior penalty (in total NLL nats) toward identity ``1.0``."""
    pen = 0.0
    for name, default, _lo, _hi, kind in GLOBAL_PARAM_SPECS:
        val = float(params.get(name, default))
        if val == default:
            continue
        if kind == "log":
            d = math.log(max(1e-4, val) / default)
        else:
            d = (val - default) / max(1e-4, default)
        pen += l2_global * (d * d)

    for key in ("troop_hp_mult", "troop_damage_mult", "troop_hit_speed_mult", "troop_move_speed_mult"):
        tmap = params.get(key)
        if isinstance(tmap, Mapping):
            for val in tmap.values():
                d = math.log(max(1e-4, float(val)))
                pen += l2_troop * (d * d)
    return pen


def _poisson_deviance(obs: int, pred: float) -> float:
    lam = max(0.05, float(pred))
    if obs <= 0:
        return lam
    return lam - obs + obs * math.log(obs / lam)


def _fight_nll(
    ex: FightExample,
    pr: FightPred,
    *,
    hp_loss_weight: float = 0.15,
    use_outcome_when_known: bool = False,
    outlier_mix: float = 0.06,
) -> float:
    """Per-fight negative log-likelihood (outlier-robust BCE on lost_hp + Poisson deviance on hp_loss)."""
    eps = 1e-4
    if use_outcome_when_known and ex.real_win is not None:
        raw_p = pr.p_win
        p = min(1.0 - eps, max(eps, (1.0 - outlier_mix) * raw_p + 0.5 * outlier_mix))
        y = ex.real_win
        bce = -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))
    else:
        raw_p = pr.p_loss_smooth
        p = min(1.0 - eps, max(eps, (1.0 - outlier_mix) * raw_p + 0.5 * outlier_mix))
        y = float(ex.lost_hp)
        bce = -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))

    if hp_loss_weight > 0.0 and not ex.hp_censored:
        bce += hp_loss_weight * _poisson_deviance(ex.hp_loss, pr.pred_hp_loss)
    return bce


def _copy_params(params: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(DEFAULT_COMBAT_PARAMS)
    for k, v in params.items():
        if isinstance(v, Mapping):
            out[k] = dict(v)
        else:
            out[k] = v
    for tk in ("troop_hp_mult", "troop_damage_mult", "troop_hit_speed_mult", "troop_move_speed_mult"):
        out[tk] = dict(out.get(tk) or {})
    return out


def _strip_identity_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """Return a clean dict containing only non-identity parameter values."""
    clean: dict[str, Any] = {}
    for name, default, _lo, _hi, _kind in GLOBAL_PARAM_SPECS:
        val = float(params.get(name, default))
        if abs(val - default) > 1e-6:
            clean[name] = round(val, 5)
    for tk in ("troop_hp_mult", "troop_damage_mult", "troop_hit_speed_mult", "troop_move_speed_mult"):
        tmap = params.get(tk) or {}
        sub = {tid: round(float(v), 5) for tid, v in sorted(tmap.items()) if abs(float(v) - 1.0) > 1e-6}
        if sub:
            clean[tk] = sub
    return clean


def count_troops_in_examples(examples: Sequence[FightExample]) -> Counter[str]:
    """Count in how many distinct fights each troop appears (on either side)."""
    counts: Counter[str] = Counter()
    for ex in examples:
        for tid in ex.all_troops:
            counts[tid] += 1
    return counts


def _affected_indices_for_global(name: str, examples: Sequence[FightExample]) -> list[int]:
    """Return exact subset of fight indices whose outcome can depend on global param *name*."""
    if name == "fixed_timer_mult":
        return [
            i for i, ex in enumerate(examples)
            if any(u.troop_id in FIXED for u in ex.ours) or any(u.troop_id in FIXED for u in ex.enemy)
        ]
    if name == "hit_threshold_scale":
        return [
            i for i, ex in enumerate(examples)
            if any(u.troop_id in HIT for u in ex.ours) or any(u.troop_id in HIT for u in ex.enemy)
        ]
    if name == "shield_mult":
        shield_items = {"battle_healers_blessing", "maidens_shield"}
        out: list[int] = []
        for i, ex in enumerate(examples):
            if ex.ruler == "grand_warden" or ex.enemy_ruler == "grand_warden":
                out.append(i)
                continue
            has_sh = False
            for team in (ex.ours, ex.enemy):
                tanks = set()
                for u in team:
                    if any(it in shield_items for it in u.items):
                        has_sh = True
                        break
                    if u.troop_id in TROOPS and "tank" in TROOPS[u.troop_id].traits:
                        tanks.add(u.troop_id)
                    if "tank_emblem" in u.items:
                        tanks.add(f"emblem:{u.coord}")
                if has_sh or len(tanks) >= 2:
                    has_sh = True
                    break
            if has_sh:
                out.append(i)
        return out
    return list(range(len(examples)))


def fit_combat_params(
    train_examples: Sequence[FightExample],
    *,
    train_rollouts: int = 12,
    seed_base: int = 4242,
    l2_global: float = 80.0,
    l2_troop: float = 200.0,
    hp_loss_weight: float = 0.15,
    min_troop_count: int = 10,
    max_troops: int = 12,
    global_steps: Sequence[float] = (0.12, 0.06),
    troop_steps: Sequence[float] = (0.16, 0.08),
    fit_troops: bool = True,
    use_outcome_when_known: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit ``mt_combat`` parameters on *train_examples* via staged coordinate search.

    Stage 1 optimizes global & timing parameters with strong L2 prior toward identity.
    Stage 2 optimizes per-troop HP/damage multipliers ONLY for troops appearing
    ``>= min_troop_count`` times in *train_examples*, using exact incremental
    re-evaluation (only fights containing troop ``tid`` are re-simulated).
    """
    n = len(train_examples)
    if n == 0:
        return {}, {"n_train": 0, "eligible_troops": [], "evals": 0}

    cur = _copy_params({})
    cur_parsed = parse_combat_params(cur)
    cur_preds = [
        simulate_example(ex, cur_parsed, rollouts=train_rollouts, seed_base=seed_base)
        for ex in train_examples
    ]
    cur_losses = [
        _fight_nll(ex, pr, hp_loss_weight=hp_loss_weight, use_outcome_when_known=use_outcome_when_known)
        for ex, pr in zip(train_examples, cur_preds)
    ]
    base_data_loss = sum(cur_losses) / n
    cur_obj = base_data_loss + params_l2_penalty(cur, l2_global=l2_global, l2_troop=l2_troop) / n
    eval_fights = n
    accepted_moves = 0
    min_improve = 1e-4

    global_idxs = {name: _affected_indices_for_global(name, train_examples) for name, *_ in GLOBAL_PARAM_SPECS}

    # Stage 1: Global + timing parameters
    for step in global_steps:
        for name, default, lo, hi, kind in GLOBAL_PARAM_SPECS:
            idxs = global_idxs[name]
            if not idxs:
                continue
            base_val = float(cur[name])
            candidates: list[float] = []
            if kind == "log":
                for mult in (math.exp(step), math.exp(-step)):
                    cand = min(hi, max(lo, base_val * mult))
                    if abs(cand - base_val) > 1e-6:
                        candidates.append(cand)
            else:
                delta = step * max(0.1, default)
                for cand in (min(hi, base_val + delta), max(lo, base_val - delta)):
                    if abs(cand - base_val) > 1e-6:
                        candidates.append(cand)

            best_cand = None
            best_obj = cur_obj
            best_sub_preds: dict[int, FightPred] | None = None
            best_sub_losses: dict[int, float] | None = None

            for cand in candidates:
                trial = _copy_params(cur)
                trial[name] = cand
                parsed_trial = parse_combat_params(trial)
                sub_preds: dict[int, FightPred] = {}
                sub_losses: dict[int, float] = {}
                delta_loss_sum = 0.0
                for i in idxs:
                    pr = simulate_example(
                        train_examples[i], parsed_trial, rollouts=train_rollouts, seed_base=seed_base
                    )
                    loss_i = _fight_nll(
                        train_examples[i],
                        pr,
                        hp_loss_weight=hp_loss_weight,
                        use_outcome_when_known=use_outcome_when_known,
                    )
                    sub_preds[i] = pr
                    sub_losses[i] = loss_i
                    delta_loss_sum += loss_i - cur_losses[i]
                eval_fights += len(idxs)
                t_obj = ((sum(cur_losses) + delta_loss_sum) / n) + (
                    params_l2_penalty(trial, l2_global=l2_global, l2_troop=l2_troop) / n
                )
                if t_obj + min_improve < best_obj:
                    best_obj = t_obj
                    best_cand = cand
                    best_sub_preds = sub_preds
                    best_sub_losses = sub_losses

            if best_cand is not None and best_sub_preds is not None and best_sub_losses is not None:
                cur[name] = best_cand
                for i, pr in best_sub_preds.items():
                    cur_preds[i] = pr
                    cur_losses[i] = best_sub_losses[i]
                cur_obj = best_obj
                accepted_moves += 1

    # Stage 2: Per-troop multipliers (restricted strictly to troops appearing >= min_troop_count in train fold)
    troop_counts = count_troops_in_examples(train_examples)
    eligible = sorted(tid for tid, c in troop_counts.items() if c >= min_troop_count)

    # Rank eligible troops by residual magnitude (signed: positive = sim underestimates troop).
    if fit_troops and eligible:
        troop_indices: dict[str, list[int]] = defaultdict(list)
        for i, ex in enumerate(train_examples):
            for tid in ex.all_troops:
                if tid in troop_counts and troop_counts[tid] >= min_troop_count:
                    troop_indices[tid].append(i)

        troop_scores: list[tuple[float, str]] = []
        for tid in eligible:
            res_vals: list[float] = []
            for i in troop_indices[tid]:
                ex = train_examples[i]
                err = ex.lost_hp - cur_preds[i].p_loss  # >0 => enemy outperformed sim
                if tid in ex.enemy_troops and tid not in ex.our_troops:
                    res_vals.append(err)
                elif tid in ex.our_troops and tid not in ex.enemy_troops:
                    res_vals.append(-err)
            if res_vals:
                mean_r = sum(res_vals) / len(res_vals)
                troop_scores.append((abs(mean_r), tid))
            else:
                troop_scores.append((0.0, tid))
        troop_scores.sort(key=lambda pair: (-pair[0], pair[1]))
        selected_troops = [tid for _, tid in troop_scores[:max_troops]]

        troop_lo, troop_hi = 0.70, 1.45
        for step in troop_steps:
            for tid in selected_troops:
                idxs = troop_indices[tid]
                if not idxs:
                    continue
                for dict_key in ("troop_hp_mult", "troop_damage_mult"):
                    base_val = float(cur[dict_key].get(tid, 1.0))
                    best_cand = None
                    best_obj = cur_obj
                    best_sub_preds: dict[int, FightPred] | None = None
                    best_sub_losses: dict[int, float] | None = None

                    for mult in (math.exp(step), math.exp(-step)):
                        cand = min(troop_hi, max(troop_lo, base_val * mult))
                        if abs(cand - base_val) <= 1e-6:
                            continue
                        trial = _copy_params(cur)
                        if abs(cand - 1.0) <= 1e-6:
                            trial[dict_key].pop(tid, None)
                        else:
                            trial[dict_key][tid] = cand

                        # Incremental evaluation: only fights containing `tid` can change!
                        parsed_trial = parse_combat_params(trial)
                        sub_preds: dict[int, FightPred] = {}
                        sub_losses: dict[int, float] = {}
                        delta_loss_sum = 0.0
                        for i in idxs:
                            pr = simulate_example(
                                train_examples[i], parsed_trial, rollouts=train_rollouts, seed_base=seed_base
                            )
                            loss_i = _fight_nll(
                                train_examples[i],
                                pr,
                                hp_loss_weight=hp_loss_weight,
                                use_outcome_when_known=use_outcome_when_known,
                            )
                            sub_preds[i] = pr
                            sub_losses[i] = loss_i
                            delta_loss_sum += loss_i - cur_losses[i]
                        eval_fights += len(idxs)
                        t_data_loss = (sum(cur_losses) + delta_loss_sum) / n
                        t_obj = t_data_loss + params_l2_penalty(trial, l2_global=l2_global, l2_troop=l2_troop) / n
                        if t_obj + min_improve < best_obj:
                            best_obj = t_obj
                            best_cand = cand
                            best_sub_preds = sub_preds
                            best_sub_losses = sub_losses

                    if best_cand is not None and best_sub_preds is not None and best_sub_losses is not None:
                        if abs(best_cand - 1.0) <= 1e-6:
                            cur[dict_key].pop(tid, None)
                        else:
                            cur[dict_key][tid] = best_cand
                        for i, pr in best_sub_preds.items():
                            cur_preds[i] = pr
                            cur_losses[i] = best_sub_losses[i]
                        cur_obj = best_obj
                        accepted_moves += 1

    clean = _strip_identity_params(cur)
    final_data_loss = sum(cur_losses) / n
    info = {
        "n_train": n,
        "eligible_troops": eligible,
        "base_train_loss": round(base_data_loss, 5),
        "final_train_loss": round(final_data_loss, 5),
        "final_train_obj": round(cur_obj, 5),
        "accepted_moves": accepted_moves,
        "sim_evals": eval_fights,
    }
    return clean, info


# ---------------------------------------------------------------------------
# Fast-Sim Calibration Stage (Platt Scaling + Isotonic PAVA)
# ---------------------------------------------------------------------------


def _logit(p: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-zc))


def fit_platt_scaler(
    raw_probs: Sequence[float] | np.ndarray,
    targets: Sequence[float] | np.ndarray,
    *,
    eps: float = 1e-3,
    l2: float = 0.05,
    max_iter: int = 40,
) -> dict[str, float]:
    """Fit monotone Platt scaler ``p_cal = sigmoid(a * logit(p_raw) + b)`` via damped Newton."""
    p = np.asarray(raw_probs, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if len(p) == 0:
        return {"a": 1.0, "b": 0.0, "eps": eps}
    z = _logit(p, eps=eps)
    n = float(len(p))
    a, b = 1.0, 0.0

    def _obj(a_v: float, b_v: float) -> float:
        q = np.clip(_sigmoid(a_v * z + b_v), 1e-9, 1.0 - 1e-9)
        nll = -float(np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))
        return nll + 0.5 * l2 * ((a_v - 1.0) ** 2 + b_v ** 2)

    cur = _obj(a, b)
    for _ in range(max_iter):
        q = _sigmoid(a * z + b)
        diff = q - y
        w = np.maximum(1e-6, q * (1.0 - q))
        ga = float(np.dot(diff, z)) / n + l2 * (a - 1.0)
        gb = float(np.sum(diff)) / n + l2 * b
        haa = float(np.dot(w, z * z)) / n + l2
        hab = float(np.dot(w, z)) / n
        hbb = float(np.sum(w)) / n + l2
        det = haa * hbb - hab * hab
        if det <= 1e-12:
            break
        da = -(hbb * ga - hab * gb) / det
        db = -(-hab * ga + haa * gb) / det
        step = 1.0
        moved = False
        while step >= 1e-4:
            na = max(0.0, a + step * da)
            nb = b + step * db
            val = _obj(na, nb)
            if val <= cur - 1e-9:
                a, b, cur = na, nb, val
                moved = True
                break
            step *= 0.5
        if not moved or (abs(step * da) < 1e-6 and abs(step * db) < 1e-6):
            break
    return {"a": round(float(a), 6), "b": round(float(b), 6), "eps": float(eps)}


def apply_platt_scaler(raw_probs: Sequence[float] | np.ndarray, scaler: Mapping[str, float]) -> np.ndarray:
    p = np.asarray(raw_probs, dtype=np.float64)
    z = _logit(p, eps=float(scaler.get("eps", 1e-3)))
    return _sigmoid(float(scaler["a"]) * z + float(scaler["b"]))


def fit_isotonic_pava(
    raw_probs: Sequence[float] | np.ndarray,
    targets: Sequence[float] | np.ndarray,
) -> list[dict[str, float]]:
    """Fit monotone non-decreasing isotonic calibrator via Pool Adjacent Violators (PAVA)."""
    p = np.asarray(raw_probs, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if len(p) == 0:
        return [{"x_min": 0.0, "x_max": 1.0, "y": 0.5}]

    # Aggregate ties at identical x first.
    grouped: dict[float, list[float]] = defaultdict(list)
    for xv, yv in zip(p.tolist(), y.tolist()):
        grouped[float(xv)].append(float(yv))

    # Each block: [x_min, x_max, sum_y, weight]
    blocks: list[list[float]] = []
    for xv in sorted(grouped):
        ys = grouped[xv]
        blocks.append([xv, xv, sum(ys), float(len(ys))])
        while len(blocks) >= 2:
            b1, b2 = blocks[-2], blocks[-1]
            if b1[2] / b1[3] > b2[2] / b2[3]:
                blocks.pop()
                b1[1] = b2[1]
                b1[2] += b2[2]
                b1[3] += b2[3]
            else:
                break

    return [
        {
            "x_min": round(b[0], 6),
            "x_max": round(b[1], 6),
            "y": round(min(1.0, max(0.0, b[2] / b[3])), 6),
        }
        for b in blocks
    ]


def apply_isotonic_pava(
    raw_probs: Sequence[float] | np.ndarray,
    blocks: Sequence[Mapping[str, float]],
) -> np.ndarray:
    """Evaluate PAVA step-linear isotonic calibrator on *raw_probs*."""
    p = np.asarray(raw_probs, dtype=np.float64)
    if not blocks:
        return np.clip(p, 0.0, 1.0)
    xs_lo = [float(b["x_min"]) for b in blocks]
    xs_hi = [float(b["x_max"]) for b in blocks]
    ys = [float(b["y"]) for b in blocks]
    out = np.empty_like(p)
    m = len(blocks)
    for i, xv in enumerate(p.tolist()):
        if xv <= xs_hi[0]:
            out[i] = ys[0]
        elif xv >= xs_lo[-1]:
            out[i] = ys[-1]
        else:
            # Find containing or bracketing blocks.
            val = ys[-1]
            for j in range(m):
                if xs_lo[j] <= xv <= xs_hi[j]:
                    val = ys[j]
                    break
                if j + 1 < m and xs_hi[j] < xv < xs_lo[j + 1]:
                    span = xs_lo[j + 1] - xs_hi[j]
                    w = (xv - xs_hi[j]) / span if span > 1e-12 else 0.5
                    val = ys[j] * (1.0 - w) + ys[j + 1] * w
                    break
            out[i] = val
    return out


def estimate_fast_sim_example(
    ex: FightExample,
    *,
    rollouts: int = 48,
    seed: int = 4242,
) -> dict[str, float]:
    """Run ``mt_sim.estimate_matchup`` on one fight and return raw win/loss/HP estimates."""
    est = estimate_matchup(
        ex.ours,
        ex.enemy,
        n_rollouts=max(1, int(rollouts)),
        modifier=ex.modifier,
        our_traits=dict(ex.our_traits) if ex.our_traits else None,
        our_tiles=dict(ex.our_tiles) if ex.our_tiles else None,
        seed=seed,
    )
    return {
        "win_prob": float(est.win_prob),
        "loss_prob": float(1.0 - est.win_prob),
        "expected_hp_delta": float(est.expected_hp_delta),
        "pred_hp_loss": max(0.0, float(-est.expected_hp_delta)),
    }


def fit_fast_sim_calibrator(
    examples: Sequence[FightExample],
    *,
    detailed_loss_probs: Sequence[float] | None = None,
    rollouts: int = 48,
    seed: int = 4242,
    platt_l2: float = 0.05,
) -> dict[str, Any]:
    """Fit & LOSO-evaluate Platt and isotonic calibrators for ``mt_sim.estimate_matchup``.

    Evaluates:
      - ``raw``: uncalibrated ``1 - estimate_matchup(...).win_prob``
      - ``platt_loso``: Platt scaling fit on training sessions' real ``lost_hp``
      - ``isotonic_loso``: PAVA isotonic fit on training sessions' real ``lost_hp``
      - ``distilled_platt_loso`` (when *detailed_loss_probs* given): Platt scaling fit on
        training sessions' detailed-sim ``p_loss`` (distilling ``mt_combat`` into ``mt_sim``)
    Also returns full-data fitted Platt & isotonic calibrators for export.
    """
    n = len(examples)
    if n == 0:
        return {"n_fights": 0}

    fast_raw = [estimate_fast_sim_example(ex, rollouts=rollouts, seed=seed) for ex in examples]
    p_raw = np.array([r["loss_prob"] for r in fast_raw], dtype=np.float64)
    hp_pred = np.array([r["pred_hp_loss"] for r in fast_raw], dtype=np.float64)
    exact = np.asarray([not ex.hp_censored for ex in examples])
    y_real = np.array([float(ex.lost_hp) for ex in examples], dtype=np.float64)
    hp_true = np.array([float(ex.hp_loss) for ex in examples], dtype=np.float64)
    p_det = (
        np.asarray(detailed_loss_probs, dtype=np.float64)
        if detailed_loss_probs is not None and len(detailed_loss_probs) == n
        else None
    )

    sessions = sorted({ex.session for ex in examples})
    oof_platt = np.zeros(n, dtype=np.float64)
    oof_iso = np.zeros(n, dtype=np.float64)
    oof_dist = np.zeros(n, dtype=np.float64) if p_det is not None else None

    if len(sessions) >= 2:
        for s in sessions:
            val_mask = np.array([ex.session == s for ex in examples], dtype=bool)
            tr_mask = ~val_mask
            pl = fit_platt_scaler(p_raw[tr_mask], y_real[tr_mask], l2=platt_l2)
            oof_platt[val_mask] = apply_platt_scaler(p_raw[val_mask], pl)

            iso = fit_isotonic_pava(p_raw[tr_mask], y_real[tr_mask])
            oof_iso[val_mask] = apply_isotonic_pava(p_raw[val_mask], iso)

            if p_det is not None and oof_dist is not None:
                pl_d = fit_platt_scaler(p_raw[tr_mask], p_det[tr_mask], l2=platt_l2)
                oof_dist[val_mask] = apply_platt_scaler(p_raw[val_mask], pl_d)
    else:
        pl = fit_platt_scaler(p_raw, y_real, l2=platt_l2)
        oof_platt[:] = apply_platt_scaler(p_raw, pl)
        iso = fit_isotonic_pava(p_raw, y_real)
        oof_iso[:] = apply_isotonic_pava(p_raw, iso)
        if p_det is not None and oof_dist is not None:
            pl_d = fit_platt_scaler(p_raw, p_det, l2=platt_l2)
            oof_dist[:] = apply_platt_scaler(p_raw, pl_d)

    full_platt = fit_platt_scaler(p_raw, y_real, l2=platt_l2)
    full_iso = fit_isotonic_pava(p_raw, y_real)
    full_dist = fit_platt_scaler(p_raw, p_det, l2=platt_l2) if p_det is not None else None

    out: dict[str, Any] = {
        "n_fights": n,
        "rollouts": rollouts,
        "raw": {**_prob_metrics(y_real, p_raw), "hp_mae": (round(float(np.mean(np.abs(hp_pred[exact] - hp_true[exact]))), 4)
                                                             if exact.any() else None)},
        "platt_loso": _prob_metrics(y_real, oof_platt),
        "isotonic_loso": _prob_metrics(y_real, oof_iso),
        "full_calibrator": {
            "target": "lost_hp",
            "platt": full_platt,
            "isotonic": full_iso,
        },
    }
    if oof_dist is not None and full_dist is not None:
        out["distilled_platt_loso"] = _prob_metrics(y_real, oof_dist)
        out["full_calibrator"]["distilled_platt"] = full_dist
    return out


# ---------------------------------------------------------------------------
# Full LOSO Cross-Validation Orchestrator
# ---------------------------------------------------------------------------


def _fit_and_eval_worker(task: tuple[Any, ...]) -> tuple[str | None, dict[str, Any], dict[str, Any], list[FightPred]]:
    """Top-level picklable worker for parallel LOSO folds + full-dev fit."""
    fold_session, train_ex, eval_ex, fit_kwargs, eval_rollouts, seed_base = task
    fitted_params, fit_info = fit_combat_params(train_ex, **fit_kwargs)
    parsed = parse_combat_params(fitted_params)
    eval_preds = [
        simulate_example(ex, parsed, rollouts=eval_rollouts, seed_base=seed_base)
        for ex in eval_ex
    ]
    return fold_session, fitted_params, fit_info, eval_preds


def run_loso_cv(
    examples: Sequence[FightExample],
    *,
    train_rollouts: int = 12,
    eval_rollouts: int = 48,
    seed_base: int = 4242,
    l2_global: float = 80.0,
    l2_troop: float = 200.0,
    hp_loss_weight: float = 0.15,
    min_troop_count: int = 10,
    max_troops: int = 12,
    global_steps: Sequence[float] = (0.12, 0.06),
    troop_steps: Sequence[float] = (0.16, 0.08),
    fit_troops: bool = True,
    use_outcome_when_known: bool = False,
    run_fast_sim: bool = True,
    workers: int | None = None,
) -> dict[str, Any]:
    """Run Leave-One-Session-Out CV + full-dev fit and evaluate the DD2 combat gate."""
    t0 = time.perf_counter()
    for ex in examples:
        if is_sealed_holdout(ex.session):
            raise ValueError(f"Sealed holdout {SEALED_HOLDOUT_SESSION} is forbidden in LOSO CV.")

    n = len(examples)
    sessions = sorted({ex.session for ex in examples})
    if n == 0:
        raise ValueError("No fight examples available for LOSO CV.")
    if len(sessions) < 2:
        raise ValueError(f"LOSO CV requires at least 2 sessions, found {len(sessions)}: {sessions}")

    # 1. Baseline (default identity params) evaluated at eval_rollouts.
    default_preds = [
        simulate_example(ex, None, rollouts=eval_rollouts, seed_base=seed_base)
        for ex in examples
    ]
    default_metrics = evaluate_predictions(examples, default_preds)

    # 2. LOSO folds + full-dev fit (parallelized across CPU cores when workers > 1).
    fit_kwargs = {
        "train_rollouts": train_rollouts,
        "seed_base": seed_base,
        "l2_global": l2_global,
        "l2_troop": l2_troop,
        "hp_loss_weight": hp_loss_weight,
        "min_troop_count": min_troop_count,
        "max_troops": max_troops,
        "global_steps": tuple(global_steps),
        "troop_steps": tuple(troop_steps),
        "fit_troops": fit_troops,
        "use_outcome_when_known": use_outcome_when_known,
    }

    val_indices_by_session: dict[str, list[int]] = {}
    const_oof_sq_err: list[float] = []
    tasks: list[tuple[Any, ...]] = []
    for s in sessions:
        train_ex = [ex for ex in examples if ex.session != s]
        val_idxs = [i for i, ex in enumerate(examples) if ex.session == s]
        val_ex = [examples[i] for i in val_idxs]
        val_indices_by_session[s] = val_idxs
        tr_base = sum(ex.lost_hp for ex in train_ex) / len(train_ex)
        for ex in val_ex:
            const_oof_sq_err.append((tr_base - ex.lost_hp) ** 2)
        tasks.append((s, train_ex, val_ex, fit_kwargs, eval_rollouts, seed_base))
    # Append full-dev fit task (session=None) so it runs in the same worker pool.
    tasks.append((None, list(examples), list(examples), fit_kwargs, eval_rollouts, seed_base))

    n_workers = workers if workers is not None else min(8, os.cpu_count() or 1, len(tasks))
    n_workers = max(1, min(int(n_workers), len(tasks)))
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_fit_and_eval_worker, tasks))
    else:
        results = [_fit_and_eval_worker(t) for t in tasks]

    loso_preds: list[FightPred | None] = [None] * n
    fold_reports: list[dict[str, Any]] = []
    full_params: dict[str, Any] = {}
    full_fit_info: dict[str, Any] = {}
    full_preds: list[FightPred] = []

    for fold_session, fitted_params, fit_info, eval_preds in results:
        if fold_session is None:
            full_params = fitted_params
            full_fit_info = fit_info
            full_preds = eval_preds
            continue
        val_idxs = val_indices_by_session[fold_session]
        val_ex = [examples[i] for i in val_idxs]
        for i, pr in zip(val_idxs, eval_preds):
            loso_preds[i] = pr
        val_def_metrics = evaluate_predictions(val_ex, [default_preds[i] for i in val_idxs])
        val_fit_metrics = evaluate_predictions(val_ex, eval_preds)
        fold_reports.append(
            {
                "session": fold_session,
                "n_train": n - len(val_ex),
                "n_val": len(val_ex),
                "default_brier": val_def_metrics["brier"],
                "loso_brier": val_fit_metrics["brier"],
                "default_acc": val_def_metrics["acc"],
                "loso_acc": val_fit_metrics["acc"],
                "default_hp_mae": val_def_metrics["hp_mae"],
                "loso_hp_mae": val_fit_metrics["hp_mae"],
                "eligible_troops": fit_info["eligible_troops"],
                "accepted_moves": fit_info["accepted_moves"],
                "fitted_params": fitted_params,
            }
        )

    final_loso_preds = [pr for pr in loso_preds if pr is not None]
    loso_metrics = evaluate_predictions(examples, final_loso_preds)
    constant_brier = float(default_metrics["constant_brier"])
    constant_brier_oof = round(sum(const_oof_sq_err) / len(const_oof_sq_err), 4)
    full_train_metrics = evaluate_predictions(examples, full_preds)

    # 4. Fast-sim calibration stage (comparing fast-sim LOSO Brier vs detailed-sim LOSO Brier).
    fast_report: dict[str, Any] | None = None
    if run_fast_sim:
        fast_report = fit_fast_sim_calibrator(
            examples,
            detailed_loss_probs=[pr.p_loss for pr in final_loso_preds],
            rollouts=eval_rollouts,
            seed=seed_base,
        )

    # 5. DD2 combat calibration gate check.
    gate_n_ok = n >= 100
    gate_acc_ok = float(loso_metrics["acc"]) >= 0.80
    gate_brier_ok = float(loso_metrics["brier"]) < constant_brier
    gate_passed = gate_n_ok and gate_acc_ok and gate_brier_ok

    elapsed_s = round(time.perf_counter() - t0, 2)
    report: dict[str, Any] = {
        "schema_version": 1,
        "rules_version": RULES_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "holdout_excluded": SEALED_HOLDOUT_SESSION,
        "elapsed_seconds": elapsed_s,
        "config": {
            "train_rollouts": train_rollouts,
            "eval_rollouts": eval_rollouts,
            "seed_base": seed_base,
            "l2_global": l2_global,
            "l2_troop": l2_troop,
            "hp_loss_weight": hp_loss_weight,
            "min_troop_count": min_troop_count,
            "max_troops": max_troops,
            "fit_troops": fit_troops,
            "use_outcome_when_known": use_outcome_when_known,
        },
        "n_fights": n,
        "n_sessions": len(sessions),
        "sessions": sessions,
        "assisted_fights": sum(1 for ex in examples if ex.assisted),
        "lost_hp_rate": default_metrics["base_rate"],
        "constant_brier": constant_brier,
        "constant_brier_oof": constant_brier_oof,
        "default_brier": default_metrics["brier"],
        "default_acc": default_metrics["acc"],
        "default_logloss": default_metrics["logloss"],
        "default_hp_mae": default_metrics["hp_mae"],
        "default_auc": default_metrics["auc"],
        "loso_brier": loso_metrics["brier"],
        "loso_acc": loso_metrics["acc"],
        "loso_logloss": loso_metrics["logloss"],
        "loso_hp_mae": loso_metrics["hp_mae"],
        "loso_auc": loso_metrics["auc"],
        "gate": {
            "passed": gate_passed,
            "n_ge_100": gate_n_ok,
            "loso_acc_ge_0_80": gate_acc_ok,
            "loso_brier_lt_constant": gate_brier_ok,
        },
        "full_fit": {
            "params": full_params,
            "info": full_fit_info,
            "in_sample_metrics": full_train_metrics,
        },
        "fast_sim": fast_report,
        "folds": fold_reports,
    }
    return report


def build_params_artifact(report: Mapping[str, Any], *, enable_if_gate_passed: bool = False) -> dict[str, Any]:
    """Construct versioned ``combat_params_s12.json`` payload from a LOSO report."""
    gate_passed = bool((report.get("gate") or {}).get("passed", False))
    fast = report.get("fast_sim") or {}
    return {
        "schema_version": 1,
        "rules_version": report.get("rules_version", RULES_VERSION),
        "created_utc": report.get("created_utc") or datetime.now(timezone.utc).isoformat(),
        "enabled": bool(gate_passed and enable_if_gate_passed),
        "gate_passed": gate_passed,
        "holdout_excluded": SEALED_HOLDOUT_SESSION,
        "n_fights": report["n_fights"],
        "sessions": report["sessions"],
        "params": dict((report.get("full_fit") or {}).get("params") or {}),
        "fast_sim_calibrator": fast.get("full_calibrator"),
        "cv_summary": {
            "n_fights": report["n_fights"],
            "constant_brier": report["constant_brier"],
            "default_brier": report["default_brier"],
            "default_acc": report["default_acc"],
            "default_hp_mae": report["default_hp_mae"],
            "loso_brier": report["loso_brier"],
            "loso_acc": report["loso_acc"],
            "loso_hp_mae": report["loso_hp_mae"],
            "fast_raw_brier": (fast.get("raw") or {}).get("brier"),
            "fast_platt_loso_brier": (fast.get("platt_loso") or {}).get("brier"),
            "fast_isotonic_loso_brier": (fast.get("isotonic_loso") or {}).get("brier"),
            "fast_distilled_platt_loso_brier": (fast.get("distilled_platt_loso") or {}).get("brier"),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=None, help="Prebuilt combat_data_v3 verified.jsonl (optional).")
    ap.add_argument("--root", type=Path, default=ROOT / "runs/flight_recorder", help="Flight recorder root if --data omitted.")
    ap.add_argument("--labels", type=Path, action="append", default=None, help="Label JSON/JSONL file(s) if --data omitted.")
    ap.add_argument("--out", type=Path, default=None, help="Write full LOSO report JSON to this path.")
    ap.add_argument(
        "--write-params",
        nargs="?",
        const=DEFAULT_PARAMS_PATH,
        default=None,
        type=Path,
        help="Explicitly write versioned combat_params_s12.json (default path if flag passed without value).",
    )
    ap.add_argument("--train-rollouts", type=int, default=12)
    ap.add_argument("--eval-rollouts", type=int, default=48)
    ap.add_argument("--workers", type=int, default=None, help="Parallel worker processes for LOSO folds (default: auto up to 8).")
    ap.add_argument("--seed-base", type=int, default=4242)
    ap.add_argument("--l2-global", type=float, default=80.0, help="Bayesian MAP L2 precision on global params (total NLL units).")
    ap.add_argument("--l2-troop", type=float, default=200.0, help="Bayesian MAP L2 precision on per-troop params (total NLL units).")
    ap.add_argument("--hp-loss-weight", type=float, default=0.15)
    ap.add_argument("--min-troop-count", type=int, default=10)
    ap.add_argument("--max-troops", type=int, default=12)
    ap.add_argument("--no-troop-fit", action="store_true")
    ap.add_argument("--no-fast-sim", action="store_true")
    ap.add_argument("--use-outcome", action="store_true")
    args = ap.parse_args(argv)

    if args.data is not None:
        examples = load_examples_from_jsonl(args.data, allow_sealed_holdout=False)
    else:
        rows, _review, _data_rep = collect_dataset(
            root=args.root,
            label_paths=args.labels if args.labels is not None else list(DEFAULT_LABEL_PATHS),
            include_sealed_holdout_only=False,
        )
        examples = rows_to_examples(rows, allow_sealed_holdout=False)

    report = run_loso_cv(
        examples,
        train_rollouts=args.train_rollouts,
        eval_rollouts=args.eval_rollouts,
        seed_base=args.seed_base,
        l2_global=args.l2_global,
        l2_troop=args.l2_troop,
        hp_loss_weight=args.hp_loss_weight,
        min_troop_count=args.min_troop_count,
        max_troops=args.max_troops,
        fit_troops=not args.no_troop_fit,
        use_outcome_when_known=args.use_outcome,
        run_fast_sim=not args.no_fast_sim,
        workers=args.workers,
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.write_params is not None:
        artifact = build_params_artifact(report, enable_if_gate_passed=False)
        args.write_params.parent.mkdir(parents=True, exist_ok=True)
        args.write_params.write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "n_fights": report["n_fights"],
        "n_sessions": report["n_sessions"],
        "constant_brier": report["constant_brier"],
        "default_brier": report["default_brier"],
        "default_acc": report["default_acc"],
        "default_hp_mae": report["default_hp_mae"],
        "loso_brier": report["loso_brier"],
        "loso_acc": report["loso_acc"],
        "loso_hp_mae": report["loso_hp_mae"],
        "gate": report["gate"],
        "fast_sim_brier": {
            "raw": (report["fast_sim"] or {}).get("raw", {}).get("brier"),
            "platt_loso": (report["fast_sim"] or {}).get("platt_loso", {}).get("brier"),
            "isotonic_loso": (report["fast_sim"] or {}).get("isotonic_loso", {}).get("brier"),
            "distilled_platt_loso": (report["fast_sim"] or {}).get("distilled_platt_loso", {}).get("brier"),
        } if report.get("fast_sim") else None,
        "full_fit_params": report["full_fit"]["params"],
        "elapsed_seconds": report["elapsed_seconds"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
