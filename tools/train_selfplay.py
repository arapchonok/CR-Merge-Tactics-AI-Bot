"""RunPod Multi-Core Self-Play League + Sep-CMA-ES + PyTorch CUDA Merge-NNUE Trainer.

Usage on RunPod (e.g. RTX 4000 Ada 16 vCPU or RTX 3090 32 vCPU):
    python3 tools/train_selfplay.py --workers 16 --hours 2.0 \
        --combat-dataset runs/combat_dataset_v3/verified.jsonl \
        --out assets/learned_weights.json --nnue-out assets/learned_nnue.npz

What this script does:
1. FlightRecorder Telemetry Audit & Sim Calibration Check:
   - Reads match summaries and accepts only frame-labelled combat samples.
     The default data source is tools.combat_data_v3 output when available.
2. Multi-Process Sep-CMA-ES + Hall-of-Fame Self-Play League:
   - Optimizes the tunable parameters of ``BrainTuningConfig`` across
     full 4-player Merge Tactics lobbies (shared 8-copy card pool, Spirit
     Empress 3/20/45 quests, 20 Season 12 modifiers, and ``mt_sim`` hex combat).
   - Uses Common Random Numbers (CRN) across candidates and a paired
     championship gatekeeper against both ``v13 Baseline`` and the Hall of Fame
     so ``learned_weights.json`` only updates on statistically real upgrades.
3. GPU Merge-NNUE Value Distillation & Joint Blend Fine-Tune:
   - Periodically trains ``MergeNNUE`` on **PyTorch CUDA GPU** (or NumPy Adam
     fallback) over accumulated self-play + FlightRecorder combat pairs, saves
     a candidate network, and updates the deployed pair only after promotion.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mt_brain import (
    DEFAULT_LEARNED_WEIGHTS_PATH,
    TUNING_PARAMETER_SPECS,
    BrainTuningConfig,
    RoyaleKingBrain,
)
from mt_league_env import CombatSample, FourPlayerLobbyEnv, TRAINING_ARENA_MODIFIERS
from mt_nnue import DEFAULT_NNUE_PATH, MergeNNUE, encode_board_features, train_merge_nnue
from mt_rules import VERSION, QUESTS
from mt_combat import default_combat_params
from tools.combat_data_v3 import is_sealed_holdout
from tools.fit_combat import rows_to_examples, simulate_example
from tools.combat_data import assisted_matches, result_label, training_rejection

PLACEMENT_REWARDS: dict[int, float] = {1: 1.00, 2: 0.45, 3: -0.35, 4: -1.00}


def _as_v3_outcome(row: dict[str, Any]) -> dict[str, Any] | None:
    """Adapt a self-contained combat_data_v3 row only when its identity and targets agree."""
    session = row.get("session")
    gen, rnd = row.get("match_generation"), row.get("prev_round")
    frame = row.get("battle_frame")
    digest = row.get("frame_sha256")
    before, after = row.get("hp_before"), row.get("hp_after")
    if (not isinstance(session, str) or not session or type(gen) is not int or type(rnd) is not int
            or row.get("sample_id") != f"{session}/{gen}/{rnd}"
            or not isinstance(frame, str)
            or not re.fullmatch(rf"frames/f[0-9]+_m{gen}_r{rnd}_battle_start\.jpg", frame)
            or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
            or type(before) is not int or type(after) is not int
            or row.get("hp_delta") != after - before
            or row.get("outcome") not in ("win", "loss", "draw")
            or row.get("real_win") is None or row["real_win"] != result_label(row)):
        return None
    # Assisted games are useful for the physics target, never for a placement estimate.
    return dict(row, event="round_outcome", battle_frames=[frame])


def extract_flight_recorder_combats(
    pattern: str = "runs/flight_recorder/*/telemetry.jsonl",
) -> tuple[list[CombatSample], dict[str, Any]]:
    """Read verified v3 exports or legacy event logs and audit agreement with the active simulator."""
    samples: list[CombatSample] = []
    sim_checked = sim_agreed = wins_checked = 0
    matches_ended = top2_finishes = assisted_pairs = 0
    skipped: Counter[str] = Counter()
    seen_matches = set()
    seen_rounds = set()
    seen_frames = set()
    # Retain exactly the troop fields available from the self-play recorder in both domains.
    # Buildings remain in FightExample for the simulator audit.
    def troops(units):
        return [(u.troop_id, u.stars, u.coord, u.items[0] if u.items else None)
                for u in units if not u.is_building]

    paths = sorted(glob.glob(str(_REPO_ROOT / pattern)))
    if Path(pattern).name == "verified.jsonl":
        if not paths:
            raise FileNotFoundError(pattern)
        paths += [str(m) for p in paths if (m := Path(p).with_name("matches.jsonl")).is_file()]
    for path_str in paths:
        path = Path(path_str)
        if any(is_sealed_holdout(part) for part in path.parts[:-1]):
            skipped["sealed_holdout_file"] += 1
            continue
        events = []
        verified_v3 = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                skipped["malformed_row"] += 1
                continue
            if not isinstance(ev, dict):
                skipped["malformed_row"] += 1
                continue
            if (is_sealed_holdout(ev.get("session"))
                    or is_sealed_holdout(str(ev.get("sample_id", "")).split("/")[0])):
                skipped["sealed_holdout"] += 1
                continue
            if path.name == "verified.jsonl" and ev.get("event") not in (None, "round_outcome"):
                skipped["unexpected_event"] += 1
                continue
            if ev.get("event") is None and (path.name == "verified.jsonl" or "battle_enemy_board" in ev):
                ev = _as_v3_outcome(ev)
                if ev is None:
                    skipped["invalid_v3_row"] += 1
                    continue
                verified_v3.add(id(ev))
            events.append(ev)
        assisted = assisted_matches(events, path.parent.name)
        for ev in events:
            ev_type = ev.get("event")
            match_key = (ev.get("session", path.parent.name), ev.get("match_generation"))
            if match_key in assisted:
                if id(ev) in verified_v3:
                    ev["assisted"] = True
                else:
                    ev["mixed"] = True
            if ev_type == "match_end":
                if ev.get("mixed") or ev.get("manual") or ev.get("assisted"):
                    continue
                place = ev.get("place")
                if match_key not in seen_matches and place in (1, 2, 3, 4):
                    seen_matches.add(match_key)
                    matches_ended += 1
                    top2_finishes += int(place <= 2)
                continue
            if ev_type != "round_outcome":
                continue
            round_key = (*match_key, ev.get("prev_round"))
            digest = ev.get("frame_sha256")
            reason = "duplicate" if round_key in seen_rounds else training_rejection(ev)
            if reason:
                skipped[reason] += 1
                continue
            if digest and digest in seen_frames:
                skipped["duplicate_frame"] += 1
                continue
            examples = rows_to_examples([ev])
            if not examples:
                skipped["empty_board"] += 1
                continue
            ex = examples[0]
            seen_rounds.add(round_key)
            if digest:
                seen_frames.add(digest)

            win_a = result_label(ev)
            pred = simulate_example(ex, params=default_combat_params(), rollouts=5, seed_base=101).p_win
            if win_a != 0.5:
                sim_checked += 1
                wins_checked += int(win_a > 0.5)
                sim_agreed += 0.5 if pred == 0.5 else int((pred > 0.5) == (win_a > 0.5))

            samples.append(CombatSample(
                round_number=ex.prev_round,
                arena_modifier=ex.modifier,
                board_a=troops(ex.ours),
                board_b=troops(ex.enemy),
                win_a=win_a,
                # Own HP does not reveal damage dealt. Losses also include stage bonuses.
                hp_delta_a=None,
            ))
            assisted_pairs += int(ex.assisted)

    summary = {
        "combat_pairs": len(samples),
        "assisted_pairs": assisted_pairs,
        "sim_checked": sim_checked,
        "sim_agreement": round(sim_agreed / sim_checked, 4) if sim_checked else None,
        "sim_agreement_baseline": round(max(wins_checked, sim_checked - wins_checked) / sim_checked, 4)
        if sim_checked else None,
        "skipped_unknown_units": skipped["unknown_unit"],
        "skipped_by_reason": dict(skipped),
        "recorded_matches": matches_ended,
        "recorded_top2_rate": round(top2_finishes / matches_ended, 4) if matches_ended else None,
    }
    return samples, summary


def _score_seat_fitness(st: Any) -> float:
    """Placement-dominant fitness: ladder placement decides, auxiliary terms only break ties.

    The old composite let merges/stars add up to ~1.5, i.e. more than the whole 1st->3rd
    placement gap, so CMA-ES learned to farm merges instead of winning lobbies."""
    place_r = PLACEMENT_REWARDS.get(int(st.placement), -1.0)
    aux = (
        0.010 * max(-4, min(10, int(st.final_hp)))
        + 0.0015 * min(45, int(st.total_merges))
        + 0.004 * min(20, int(st.max_board_stars_sum))
        + 0.010 * int(st.three_star_count)
        + 0.020 * int(st.four_star_count)
    )
    return place_r + max(-0.05, min(0.20, aux))


OTHER_RULERS = ("royale_king", "spirit_empress", "dagger_duchess", "barbarian_king", "goblin_queen", "elixir_loong")


def scenario_for_game(index: int) -> tuple[str, str]:
    """Rotate all 20 arenas and all 6 opponents in each block of 120 games.

    The index belongs to the whole paired experiment, independent of RNG and worker splits.
    """
    cycle, arena = divmod(index, len(TRAINING_ARENA_MODIFIERS))
    return TRAINING_ARENA_MODIFIERS[arena], OTHER_RULERS[(arena + cycle) % len(OTHER_RULERS)]


def placement_gate(candidate, champion):
    """One-sided paired 95% bounds. Reject incomplete, unpaired and tiny experiments."""
    a, b = candidate.get("places", {}), champion.get("places", {})
    if (len(a) < 1200 or a.keys() != b.keys()
            or any(type(p) is not int or p not in PLACEMENT_REWARDS
                   for side in (a, b) for p in side.values())):
        return False
    for target, floor in ((1, 0.), (2, -.02)):
        d = np.array([int(a[k] <= target)-int(b[k] <= target) for k in a])
        if d.mean()-1.645*d.std(ddof=1)/math.sqrt(len(d)) <= floor:
            return False
    return True


def lobby_rulers(index, ruler="dagger_duchess"):
    # The first opponent cycles across every ruler for each of the 20 arenas.
    pool = tuple(QUESTS)
    a = (index//20 + index%20) % len(pool)
    return (ruler, pool[a], pool[(a+4)%len(pool)], pool[(a+8)%len(pool)])


def seat_for_game(index: int) -> int:
    """Visit each of the four seats for each arena every 80 games."""
    cycle, arena = divmod(index, len(TRAINING_ARENA_MODIFIERS))
    return (cycle + arena) % 4


def _gate_seeds(seed: int, n: int, generation: int) -> list[int]:
    """Block 0 is the fixed anchor. Later blocks are fresh, outside the training RNG range."""
    start = 500_000_000 + seed + generation * n
    return list(range(start, start + n))


def _eval_candidate_worker(task: tuple[Any, ...]) -> dict[str, Any]:
    """Worker entrypoint executing ``n_games`` 4-player matches for one candidate vector."""
    (
        cand_idx,
        cand_dict,
        opp1_dict,
        opp2_dict,
        opp3_dict,
        seeds,
        nnue_path_str,
        record_combats,
        start_index,
        opponent_net_path,
    ) = task

    nnue = MergeNNUE.load(nnue_path_str) if nnue_path_str else None
    opp_net = nnue if opponent_net_path == nnue_path_str else (
        MergeNNUE.load(opponent_net_path) if opponent_net_path else None)
    if (nnue_path_str and nnue is None) or (opponent_net_path and opp_net is None):
        raise ValueError("Invalid or missing NNUE checkpoint during paired evaluation")
    cand_cfg = BrainTuningConfig.from_dict(cand_dict)
    opp1_cfg = BrainTuningConfig.from_dict(opp1_dict)
    opp2_cfg = BrainTuningConfig.from_dict(opp2_dict)
    opp3_cfg = BrainTuningConfig.from_dict(opp3_dict)

    fitness_sum = 0.0
    first_cnt = 0
    top2_cnt = 0
    merges_sum = 0
    merges_r3_sum = 0
    merges_r5_sum = 0
    stars_sum = 0
    q20_cnt = 0
    q45_cnt = 0
    combats_out: list[CombatSample] = []
    fitness_by_seed: dict[int, float] = {}
    places = {}
    for g_i, seed in enumerate(seeds):
        index = start_index + g_i
        mod, _ = scenario_for_game(index)
        seat = seat_for_game(index)
        brains = [
            RoyaleKingBrain(tuning=cand_cfg, nnue_model=nnue, load_default_nnue=False, duchess_search=True, search_budget_ms=0),
            RoyaleKingBrain(tuning=opp1_cfg, nnue_model=opp_net, load_default_nnue=False, search_budget_ms=0),
            RoyaleKingBrain(tuning=opp2_cfg, nnue_model=opp_net, load_default_nnue=False, search_budget_ms=0),
            RoyaleKingBrain(tuning=opp3_cfg, nnue_model=opp_net, load_default_nnue=False, search_budget_ms=0),
        ]
        rulers = list(lobby_rulers(index, os.environ.get("MT_TRAIN_RULER", "dagger_duchess")))
        brains[0], brains[seat] = brains[seat], brains[0]
        rulers[0], rulers[seat] = rulers[seat], rulers[0]
        env = FourPlayerLobbyEnv(
            brains,
            rulers=tuple(rulers),
            arena_modifier=mod,
            seed=int(seed),
            record_combats=bool(record_combats and g_i < 3),
        )
        res = env.run_match()
        s0 = res.seat_stats[seat]
        seat_fit = _score_seat_fitness(s0)
        fitness_sum += seat_fit
        fitness_by_seed[int(seed)] = seat_fit
        places[int(seed)] = int(s0.placement)
        if s0.placement == 1:
            first_cnt += 1
        if s0.placement <= 2:
            top2_cnt += 1
        merges_sum += s0.total_merges
        merges_r3_sum += s0.merges_by_r3
        merges_r5_sum += s0.merges_by_r5
        stars_sum += s0.max_board_stars_sum
        if s0.total_merges >= 20:
            q20_cnt += 1
        if s0.total_merges >= 45:
            q45_cnt += 1
        if res.combat_samples:
            combats_out.extend(res.combat_samples)

    n = max(1, len(seeds))
    return {
        "cand_idx": cand_idx,
        "fitness": fitness_sum / n,
        "win1_rate": first_cnt / n,
        "top2_rate": top2_cnt / n,
        "avg_merges": merges_sum / n,
        "avg_merges_r3": merges_r3_sum / n,
        "avg_merges_r5": merges_r5_sum / n,
        "avg_stars": stars_sum / n,
        "q20_rate": q20_cnt / n,
        "q45_rate": q45_cnt / n,
        "combats": combats_out,
        "fitness_by_seed": fitness_by_seed, "places": places,
    }


def _paired_fitness_diff(cand_res: dict[str, Any], champ_res: dict[str, Any]) -> tuple[float, float, int]:
    """Mean and standard error of the per-seed fitness difference candidate - champion.

    Both gate runs use the same seeds (same modifier / 4th ruler / RNG seed), so the SE is taken
    from the empirical paired differences instead of an assumed constant."""
    a = cand_res.get("fitness_by_seed") or {}
    b = champ_res.get("fitness_by_seed") or {}
    common = sorted(set(a) & set(b))
    if len(common) < 2:
        diff = float(cand_res["fitness"]) - float(champ_res["fitness"])
        return diff, float("inf"), len(common)
    d = np.array([a[k] - b[k] for k in common], dtype=np.float64)
    return float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d))), len(d)


class SepCMAES:
    """Separable Covariance Matrix Adaptation Evolution Strategy (Sep-CMA-ES) on [0, 1]^D."""

    def __init__(
        self,
        init_mean: Sequence[float],
        *,
        sigma: float = 0.16,
        pop_size: int | None = None,
        seed: int = 42,
    ) -> None:
        self.dim = len(init_mean)
        self.rng = np.random.default_rng(seed)
        self.mean = np.clip(np.asarray(init_mean, dtype=np.float64), 0.0, 1.0)
        self.sigma = float(sigma)
        self.pop_size = int(pop_size) if pop_size is not None else (4 + int(3 * math.log(self.dim)))
        self.mu = max(2, self.pop_size // 2)

        raw_w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1, dtype=np.float64))
        self.weights = raw_w / np.sum(raw_w)
        self.mueff = float(1.0 / np.sum(self.weights**2))

        self.cc = 4.0 / (self.dim + 4.0)
        self.cs = (self.mueff + 2.0) / (self.dim + self.mueff + 3.0)
        self.c1 = 2.0 / ((self.dim + 1.3) ** 2 + self.mueff)
        self.cmu = min(
            1.0 - self.c1,
            2.0 * (self.mueff - 2.0 + 1.0 / self.mueff) / ((self.dim + 2.0) ** 2 + self.mueff),
        )
        # Diagonal covariance acceleration factor (Ros & Hansen 2008)
        ccov_mult = (self.dim + 2.0) / 3.0
        self.c1_sep = min(1.0, self.c1 * ccov_mult)
        self.cmu_sep = min(1.0 - self.c1_sep, self.cmu * ccov_mult)
        self.damps = 1.0 + 2.0 * max(0.0, math.sqrt((self.mueff - 1.0) / (self.dim + 1.0)) - 1.0) + self.cs
        self.chi_n = math.sqrt(self.dim) * (1.0 - 1.0 / (4.0 * self.dim) + 1.0 / (21.0 * self.dim * self.dim))

        self.pc = np.zeros(self.dim, dtype=np.float64)
        self.ps = np.zeros(self.dim, dtype=np.float64)
        self.diag_d = np.ones(self.dim, dtype=np.float64)  # std multipliers (C = diag(diag_d^2))
        self.gen = 0

    def ask(self) -> list[np.ndarray]:
        self._last_z: list[np.ndarray] = []
        self._last_x: list[np.ndarray] = []
        for _ in range(self.pop_size):
            z = self.rng.standard_normal(self.dim)
            x = np.clip(self.mean + self.sigma * (self.diag_d * z), 0.0, 1.0)
            eff_z = (x - self.mean) / np.maximum(1e-9, self.sigma * self.diag_d)
            self._last_z.append(eff_z)
            self._last_x.append(x)
        return list(self._last_x)

    def tell(self, fitnesses: Sequence[float]) -> None:
        self.gen += 1
        order = np.argsort(np.asarray(fitnesses, dtype=np.float64))[::-1]
        top_idx = order[: self.mu]

        old_mean = self.mean.copy()
        self.mean = np.sum(
            [w * self._last_x[i] for w, i in zip(self.weights, top_idx)],
            axis=0,
        )
        self.mean = np.clip(self.mean, 0.0, 1.0)

        z_w = np.sum([w * self._last_z[i] for w, i in zip(self.weights, top_idx)], axis=0)
        y_w = (self.mean - old_mean) / max(1e-9, self.sigma)

        self.ps = (1.0 - self.cs) * self.ps + math.sqrt(self.cs * (2.0 - self.cs) * self.mueff) * z_w
        hsig = (
            1.0
            if (np.linalg.norm(self.ps) / math.sqrt(1.0 - (1.0 - self.cs) ** (2 * self.gen)))
            < (1.4 + 2.0 / (self.dim + 1.0)) * self.chi_n
            else 0.0
        )
        self.pc = (1.0 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2.0 - self.cc) * self.mueff) * y_w

        var_c = self.diag_d**2
        rank_mu = np.sum(
            [w * ((self._last_z[i] * self.diag_d) ** 2) for w, i in zip(self.weights, top_idx)],
            axis=0,
        )
        var_c = (
            (1.0 - self.c1_sep - self.cmu_sep) * var_c
            + self.c1_sep * (self.pc**2 + (1.0 - hsig) * self.cc * (2.0 - self.cc) * var_c)
            + self.cmu_sep * rank_mu
        )
        self.diag_d = np.clip(np.sqrt(np.maximum(1e-6, var_c)), 0.15, 3.0)
        self.sigma *= math.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chi_n - 1.0))
        self.sigma = float(max(0.03, min(0.35, self.sigma)))


def _distill_nnue_from_buffer(
    combat_buffer: Sequence[CombatSample],
    live_combats: Sequence[CombatSample],
    nnue_out_path: Path,
    *,
    epochs: int = 55,
    seed: int = 42,
) -> dict[str, Any]:
    # Upweight real FlightRecorder ladder battles 6x so real game physics anchor the network.
    # combat_buffer is seeded with live_combats, so drop those first (they were counted 7x and,
    # duplicated across the random split, inflated val_acc); weighting happens after the split.
    live_ids = {id(c) for c in live_combats}
    sim_part = [c for c in combat_buffer[-56000:] if id(c) not in live_ids]
    combined: list[CombatSample] = sim_part + list(live_combats)
    repeat = np.array([1] * len(sim_part) + [6] * len(live_combats), dtype=np.int64)
    if len(combined) < 16:
        return {"skipped": True, "reason": "insufficient_samples", "count": len(combined)}

    xa = np.stack(
        [encode_board_features(c.board_a, arena_modifier=c.arena_modifier) for c in combined],
        axis=0,
    )
    xb = np.stack(
        [encode_board_features(c.board_b, arena_modifier=c.arena_modifier) for c in combined],
        axis=0,
    )
    yw = np.array([c.win_a for c in combined], dtype=np.float32)
    ym = np.array([c.hp_delta_a for c in combined], dtype=np.float32)

    model, metrics = train_merge_nnue(
        xa, xb, yw, ym, epochs=epochs, batch_size=512, seed=seed, repeat=repeat
    )
    nnue_out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=nnue_out_path.parent) as tmp:
        staged = model.save(Path(tmp) / "weights.npz")
        if MergeNNUE.load(staged) is None:
            raise ValueError("Distillation produced an invalid network")
        staged.replace(nnue_out_path)
    return metrics


def _aggregate_shards(shard_results: Sequence[dict[str, Any]], n_cands: int) -> list[dict[str, Any]]:
    """Combine fine-grained game shards back into per-candidate metrics with zero tail idle time."""
    buckets: list[list[tuple[int, dict[str, Any]]]] = [[] for _ in range(n_cands)]
    for sr in shard_results:
        c_idx = int(sr["cand_idx"])
        w = int(sr.get("_shard_n", 1))
        buckets[c_idx].append((w, sr))

    merged_out: list[dict[str, Any]] = []
    for c_idx in range(n_cands):
        items = buckets[c_idx]
        tot_w = max(1, sum(w for w, _ in items))
        combats_all: list[CombatSample] = []
        fit_by_seed: dict[int, float] = {}
        for _, sr in items:
            if sr["combats"]:
                combats_all.extend(sr["combats"])
            fit_by_seed.update(sr.get("fitness_by_seed") or {})
        merged_out.append(
            {
                "cand_idx": c_idx,
                "fitness": sum(w * float(sr["fitness"]) for w, sr in items) / tot_w,
                "win1_rate": sum(w * float(sr["win1_rate"]) for w, sr in items) / tot_w,
                "top2_rate": sum(w * float(sr["top2_rate"]) for w, sr in items) / tot_w,
                "avg_merges": sum(w * float(sr["avg_merges"]) for w, sr in items) / tot_w,
                "avg_merges_r3": sum(w * float(sr["avg_merges_r3"]) for w, sr in items) / tot_w,
                "avg_merges_r5": sum(w * float(sr["avg_merges_r5"]) for w, sr in items) / tot_w,
                "avg_stars": sum(w * float(sr["avg_stars"]) for w, sr in items) / tot_w,
                "q20_rate": sum(w * float(sr["q20_rate"]) for w, sr in items) / tot_w,
                "q45_rate": sum(w * float(sr["q45_rate"]) for w, sr in items) / tot_w,
                "combats": combats_all,
                "fitness_by_seed": fit_by_seed,
                "places": {k:v for _, sr in items for k,v in sr.get("places", {}).items()},
            }
        )
    return merged_out


def _incumbent(out_path: Path, nnue_path: Path) -> BrainTuningConfig:
    """Always compare to the installed policy, even for a cold optimizer restart."""
    if nnue_path.exists() and MergeNNUE.load(nnue_path) is None:
        raise ValueError(f"Invalid incumbent NNUE: {nnue_path}")
    if not out_path.exists():
        return BrainTuningConfig()
    raw = json.loads(out_path.read_text(encoding="utf-8"))
    cfg = BrainTuningConfig.load_json(out_path)
    weights = raw.get("weights", raw) if isinstance(raw, dict) else None
    if (cfg is None or not isinstance(weights, dict)
            or not any(name in weights for name in cfg.to_dict())
            or any(not math.isfinite(float(weights[name])) for name in cfg.to_dict() if name in weights)):
        raise ValueError(f"Invalid incumbent weights: {out_path}")
    if cfg.nnue_blend_weight > 0 and not nnue_path.is_file():
        raise ValueError(f"Incumbent requires a missing NNUE: {nnue_path}")
    return cfg


def _write_champion(cfg: BrainTuningConfig, out_path: Path, nnue_path: Path, tested_net: Path,
                    *, metadata: dict[str, Any]) -> None:
    """Stage both outputs and restore the old net if publishing the JSON fails."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_path.parent) as tmp:
        staged = cfg.save_json(Path(tmp) / "weights.json", metadata=metadata)
        if cfg.nnue_blend_weight <= 0 or tested_net == nnue_path:
            staged.replace(out_path)
            return
        with tempfile.TemporaryDirectory(dir=nnue_path.parent) as net_tmp:
            new_net = Path(net_tmp) / "approved.npz"
            previous = Path(net_tmp) / "previous.npz"
            shutil.copyfile(tested_net, new_net)
            if MergeNNUE.load(new_net) is None:
                raise ValueError("Invalid candidate NNUE at promotion")
            if nnue_path.exists():
                shutil.copyfile(nnue_path, previous)
            new_net.replace(nnue_path)
            try:
                staged.replace(out_path)
            except OSError:
                if previous.exists():
                    previous.replace(nnue_path)
                else:
                    nnue_path.unlink()
                raise


def run_training_cluster(
    *,
    workers: int = 8,
    generations: int = 1000,
    hours: float | None = None,
    pop_size: int = 18,
    games_per_cand: int = 12,
    gate_games: int = 1200,
    sigma: float = 0.17,
    out_path: Path = DEFAULT_LEARNED_WEIGHTS_PATH,
    nnue_out_path: Path = DEFAULT_NNUE_PATH,
    nnue_every: int = 3,
    seed: int = 20261209,
    resume_existing: bool = False,
    combat_dataset: str | None = None,
) -> dict[str, Any]:
    t_start = time.monotonic()
    deadline = (t_start + hours * 3600.0) if (hours is not None and hours > 0.0) else None

    default_dataset = _REPO_ROOT / "runs/combat_dataset_v3/verified.jsonl"
    if combat_dataset is None and (default_dataset.exists() or default_dataset.with_name("report.json").exists()):
        combat_dataset = str(default_dataset)
    live_combats, fr_summary = (extract_flight_recorder_combats(combat_dataset) if combat_dataset
                                else extract_flight_recorder_combats())
    if combat_dataset and not live_combats:
        raise ValueError(f"No valid combat examples in {combat_dataset}: {fr_summary['skipped_by_reason']}")
    if combat_dataset and Path(combat_dataset).name == "verified.jsonl":
        if fr_summary["skipped_by_reason"]:
            raise ValueError(f"Unusable verified rows: {fr_summary['skipped_by_reason']}")
        source = _REPO_ROOT / combat_dataset
        report = source.with_name("report.json")
        if source == default_dataset or report.is_file():
            info = json.loads(report.read_text(encoding="utf-8"))
            if ((source == default_dataset or "holdout_excluded" in info)
                    and (info.get("holdout_excluded") is not True
                         or info.get("mode") != "dev_excluding_holdout"
                         or info.get("accepted") != len(live_combats))):
                raise ValueError("Invalid v3 training split or row count")
    # Distillation must not silently replace the network paired with the approved policy.
    candidate_net = nnue_out_path.with_suffix(".candidate.npz")
    working_net = nnue_out_path
    print(
        f"[Cluster] FlightRecorder telemetry: {fr_summary['combat_pairs']} combat pairs, "
        f"sim_agreement={fr_summary['sim_agreement']}, "
        f"recorded_matches={fr_summary['recorded_matches']} (top2={fr_summary['recorded_top2_rate']})",
        flush=True,
    )

    baseline_cfg = BrainTuningConfig()
    champion_cfg = _incumbent(out_path, nnue_out_path)
    hall_of_fame: list[BrainTuningConfig] = [baseline_cfg, champion_cfg]
    combat_buffer: list[CombatSample] = list(live_combats)

    cur_pop_size = pop_size
    cma = SepCMAES(
        (champion_cfg if resume_existing else baseline_cfg).to_unit_vector(),
        sigma=sigma,
        pop_size=cur_pop_size,
        seed=seed,
    )

    best_gate_score = -1e9
    baseline_anchor_fit = 0.0
    champions_promoted = 0
    ipop_restarts = 0
    gens_since_promotion = 0
    total_gens_executed = 0
    last_nnue_metrics: dict[str, Any] = {}
    last_distilled_generation = -1
    rng = np.random.default_rng(seed)

    use_pool = workers > 1
    pool = mp.Pool(processes=workers) if use_pool else None

    def _map_sharded_eval(
        cand_dicts: Sequence[dict[str, Any]],
        opp1_d: dict[str, Any],
        opp2_d: dict[str, Any],
        opp3_d: dict[str, Any],
        seeds_list: Sequence[int],
        nnue_s: str,
        rec_combats: bool,
    ) -> list[dict[str, Any]]:
        shard_size = max(1, min(4, len(seeds_list))) if workers > 1 else max(1, len(seeds_list))
        # All three opponents keep the deployed network during both sides of the gate.
        deployed_net = str(nnue_out_path) if nnue_out_path.is_file() else ""
        tasks: list[tuple[Any, ...]] = []
        shard_weights: list[int] = []
        for c_i, c_d in enumerate(cand_dicts):
            for s_off in range(0, len(seeds_list), shard_size):
                sub_seeds = list(seeds_list[s_off : s_off + shard_size])
                tasks.append(
                    (
                        c_i,
                        c_d,
                        opp1_d,
                        opp2_d,
                        opp3_d,
                        sub_seeds,
                        nnue_s,
                        bool(rec_combats and s_off == 0),
                        int(seeds_list[0]) + s_off,
                        deployed_net,
                    )
                )
                shard_weights.append(len(sub_seeds))
        if pool is not None:
            raw_res = list(pool.imap(_eval_candidate_worker, tasks, chunksize=1))
        else:
            raw_res = [_eval_candidate_worker(t) for t in tasks]
        for rr, sw in zip(raw_res, shard_weights):
            rr["_shard_n"] = sw
        return _aggregate_shards(raw_res, len(cand_dicts))

    try:
        # Fixed anchor scenarios, independent of worker count.
        anchor_gate_seeds = _gate_seeds(seed, gate_games, 0)
        nnue_str = str(nnue_out_path) if nnue_out_path.is_file() else ""
        base_res = _map_sharded_eval(
            [champion_cfg.to_dict()],
            baseline_cfg.to_dict(),
            baseline_cfg.to_dict(),
            baseline_cfg.to_dict(),
            anchor_gate_seeds,
            nnue_str,
            False,
        )[0]
        baseline_anchor_fit = float(base_res["fitness"])
        # Current champion's per-seed results vs 3x baseline: second, independent yardstick.
        champ_anchor_res = base_res
        best_gate_score = baseline_anchor_fit
        # Fixed gate examples must never enter the training buffer.
        print(
            f"[Baseline] fit={best_gate_score:+.3f} | 1st={base_res['win1_rate']*100:.1f}% "
            f"| top2={base_res['top2_rate']*100:.1f}% | merges={base_res['avg_merges']:.1f} "
            f"(R3={base_res['avg_merges_r3']:.1f}, R5={base_res['avg_merges_r5']:.1f}) "
            f"| stars={base_res['avg_stars']:.1f} (q20={base_res['q20_rate']*100:.0f}% q45={base_res['q45_rate']*100:.0f}%)",
            flush=True,
        )

        for gen in range(1, generations + 1):
            if deadline is not None and time.monotonic() >= deadline:
                print(f"[Cluster] Time budget ({hours:.2f}h) reached at gen {gen - 1}.", flush=True)
                break

            total_gens_executed = gen
            gen_t0 = time.monotonic()
            candidates_u = cma.ask()
            gen_seeds = [int(rng.integers(1, 500_000_000)) for _ in range(games_per_cand)]
            hof_opp_a = hall_of_fame[-1]
            hof_opp_b = hall_of_fame[int(rng.integers(0, len(hall_of_fame)))]
            nnue_str = str(working_net) if working_net.is_file() else ""

            cand_dicts = [
                BrainTuningConfig.from_unit_vector(u_vec).to_dict()
                for u_vec in candidates_u
            ]
            if not nnue_str:
                # A non-zero blend with an absent net was never evaluated. It must not
                # activate some other network that may appear at this path in the future.
                for candidate in cand_dicts:
                    candidate["nnue_blend_weight"] = 0.0
            results = _map_sharded_eval(
                cand_dicts,
                baseline_cfg.to_dict(),
                hof_opp_a.to_dict(),
                hof_opp_b.to_dict(),
                gen_seeds,
                nnue_str,
                True,
            )
            fitnesses = [float(r["fitness"]) for r in results]
            cma.tell(fitnesses)

            for r in results:
                if r["combats"]:
                    combat_buffer.extend(r["combats"])
            if len(combat_buffer) > 64000:
                combat_buffer = combat_buffer[-56000:]

            best_idx = int(np.argmax(fitnesses))
            best_r = results[best_idx]
            best_cand_cfg = BrainTuningConfig.from_dict(cand_dicts[best_idx])

            # Paired gate against the incumbent, then confirmation against three baselines.
            # Only spend gate compute when candidate posted a strong generation, and NEVER promote
            # a candidate that loses to Baseline or has low 1st/Top-2 rates!
            promoted_tag = ""
            run_gate = (
                gate_games <= 8
                or (
                    # Pre-filter (12-game estimate of the population best): skip the expensive
                    # gate for candidates with no realistic chance of clearing it.
                    float(best_r["top2_rate"]) >= 0.45
                    and float(best_r["win1_rate"]) >= 0.20
                )
            )
            if run_gate:
                gate_seeds_all = _gate_seeds(seed, gate_games, gen)
                cand_g_res = _map_sharded_eval(
                    [best_cand_cfg.to_dict()],
                    champion_cfg.to_dict(),
                    baseline_cfg.to_dict(),
                    hof_opp_b.to_dict(),
                    gate_seeds_all,
                    nnue_str,
                    False,
                )[0]
                deployed_net = str(nnue_out_path) if nnue_out_path.is_file() else ""
                champ_g_res = _map_sharded_eval(
                    [champion_cfg.to_dict()],
                    champion_cfg.to_dict(),
                    baseline_cfg.to_dict(),
                    hof_opp_b.to_dict(),
                    gate_seeds_all,
                    deployed_net,
                    False,
                )[0]

                cand_fit_g = float(cand_g_res["fitness"])
                champ_fit_g = float(champ_g_res["fitness"])
                cand_top2_g = float(cand_g_res["top2_rate"])
                cand_win1_g = float(cand_g_res["win1_rate"])
                cand_merges_g = float(cand_g_res["avg_merges"])
                cand_q20_g = float(cand_g_res["q20_rate"])
                cand_q45_g = float(cand_g_res["q45_rate"])

                # Promotion needs (a) a paired fitness edge over the champion larger than its
                # empirical standard error (same seeds for both runs) and (b) no clearly
                # below-chance placement rates.  Chance in a 4-player lobby is 25% / 50%; the
                # floor sits one binomial SE below it because two of the three opponents are
                # past champions, so demanding the full 25% on top of (a) would stall evolution.
                # (The old 15% / 42% floors and +0.025 edge promoted below-chance agents.)
                diff_mean, diff_se, n_paired = _paired_fitness_diff(cand_g_res, champ_g_res)
                n_gate = max(1, len(gate_seeds_all))
                win1_floor = 0.25 - math.sqrt(0.25 * 0.75 / n_gate)
                top2_floor = 0.50 - math.sqrt(0.25 / n_gate)
                passes_strict_gate = (
                    # (No absolute comparison with baseline_anchor_fit: that number comes from
                    # a lobby of 3 baselines and is not comparable to this harder gate lobby.)
                    # 2 SE (one-sided ~2.3% false-positive rate): the gate runs almost every
                    # generation on the best of a population, so a 1-SE bar promoted lucky noise.
                    n_paired == n_gate
                    and len(cand_g_res["places"]) == n_gate
                    and diff_mean >= max(0.03, 2.0 * diff_se)
                    and cand_top2_g >= top2_floor
                    and cand_win1_g >= win1_floor
                    and placement_gate(cand_g_res, champ_g_res)
                )
                anchor_res = None
                if passes_strict_gate:
                    # Confirmation in a different lobby (vs 3x default config, fixed seeds):
                    # the candidate must not be worse than the current champion there.
                    anchor_res = _map_sharded_eval(
                        [best_cand_cfg.to_dict()],
                        baseline_cfg.to_dict(),
                        baseline_cfg.to_dict(),
                        baseline_cfg.to_dict(),
                        anchor_gate_seeds,
                        nnue_str,
                        False,
                    )[0]
                    # Compare against the actual deployed policy and its own NNUE.
                    champ_anchor_res = _map_sharded_eval(
                        [champion_cfg.to_dict()],
                        baseline_cfg.to_dict(),
                        baseline_cfg.to_dict(),
                        baseline_cfg.to_dict(),
                        anchor_gate_seeds,
                        deployed_net,
                        False,
                    )[0]
                    a_diff, a_se, a_n = _paired_fitness_diff(anchor_res, champ_anchor_res)
                    print(
                        f"  [Anchor] candidate vs 3x baseline: fit={anchor_res['fitness']:+.3f} "
                        f"(champion {champ_anchor_res['fitness']:+.3f}, paired d={a_diff:+.3f} +/- {a_se:.3f}) | "
                        f"1st={anchor_res['win1_rate']*100:.1f}% top2={anchor_res['top2_rate']*100:.1f}%",
                        flush=True,
                    )
                    if (a_n != n_gate or not math.isfinite(a_diff) or a_diff < 0.0
                            or anchor_res["top2_rate"] < champ_anchor_res["top2_rate"] - .02):
                        passes_strict_gate = False
                if passes_strict_gate:
                    champ_anchor_res = anchor_res
                    champion_cfg = best_cand_cfg
                    hall_of_fame.append(champion_cfg)
                    if len(hall_of_fame) > 14:
                        hall_of_fame = [hall_of_fame[0]] + hall_of_fame[-13:]
                    best_gate_score = max(best_gate_score, cand_fit_g)
                    champions_promoted += 1
                    gens_since_promotion = 0
                    _write_champion(
                        champion_cfg, out_path, nnue_out_path, working_net,
                        metadata={
                            "generation": gen,
                            "ruler": os.environ.get("MT_TRAIN_RULER", "dagger_duchess"),
                            "seed": seed,
                            "ipop_restarts": ipop_restarts,
                            "rules_version": VERSION,
                            "gate_fitness": round(cand_fit_g, 4),
                            "gate_paired_diff": round(diff_mean, 4),
                            "gate_paired_se": round(diff_se, 4),
                            "gate_games": n_gate,
                            "prev_champion_fitness": round(champ_fit_g, 4),
                            "baseline_anchor_fitness": round(baseline_anchor_fit, 4),
                            "anchor_vs_baseline_fitness": round(float(anchor_res["fitness"]), 4),
                            "anchor_vs_baseline_win1": round(float(anchor_res["win1_rate"]), 4),
                            "anchor_vs_baseline_top2": round(float(anchor_res["top2_rate"]), 4),
                            "win1_rate": round(cand_win1_g, 4),
                            "top2_rate": round(cand_top2_g, 4),
                            "avg_merges": round(cand_merges_g, 2),
                            "q20_rate": round(cand_q20_g, 4),
                            "q45_rate": round(cand_q45_g, 4),
                            "sigma": round(cma.sigma, 4),
                            "flight_recorder_summary": fr_summary,
                            "nnue": last_nnue_metrics if champion_cfg.nnue_blend_weight > 0 else {},
                        },
                    )
                    promoted_tag = (
                        f" ★ NEW CHAMPION #{champions_promoted} -> {out_path.name} "
                        f"(+{cand_fit_g - champ_fit_g:.3f})"
                    )
                else:
                    gens_since_promotion += 1
                gate_str = (
                    f"gate={cand_fit_g:+.3f} vs {champ_fit_g:+.3f} "
                    f"(paired d={diff_mean:+.3f} +/- {diff_se:.3f}, n={n_paired}) | "
                    f"1st={cand_win1_g*100:4.1f}% top2={cand_top2_g*100:4.1f}% | "
                    f"merges={cand_merges_g:4.1f} (q20={cand_q20_g*100:3.0f}% q45={cand_q45_g*100:3.0f}%)"
                )
            else:
                gens_since_promotion += 1
                gate_str = (
                    f"gate=SKIP(fast) | "
                    f"1st={best_r['win1_rate']*100:4.1f}% top2={best_r['top2_rate']*100:4.1f}% | "
                    f"merges={best_r['avg_merges']:4.1f} (q20={best_r['q20_rate']*100:3.0f}% q45={best_r['q45_rate']*100:3.0f}%)"
                )

            # Periodic Merge-NNUE distillation on A40 CUDA GPU (or NumPy fallback)
            if nnue_every > 0 and gen % nnue_every == 0 and len(combat_buffer) >= 32:
                last_nnue_metrics = _distill_nnue_from_buffer(
                    combat_buffer,
                    live_combats,
                    candidate_net,
                    epochs=55,
                    seed=seed + gen,
                )
                if not last_nnue_metrics.get("skipped") and candidate_net.is_file():
                    working_net = candidate_net
                    last_distilled_generation = gen
                print(
                    f"  [Merge-NNUE] {last_nnue_metrics.get('backend')} trained on "
                    f"{last_nnue_metrics.get('samples')} battles -> val_acc={last_nnue_metrics.get('val_acc')} "
                    f"({candidate_net.name})",
                    flush=True,
                )

            dt = time.monotonic() - gen_t0
            elapsed_m = (time.monotonic() - t_start) / 60.0
            print(
                f"[Gen {gen:03d} | {elapsed_m:5.1f}m | {dt:4.1f}s] "
                f"pop_best={best_r['fitness']:+.3f} | {gate_str} | "
                f"sig={cma.sigma:.3f}{promoted_tag}",
                flush=True,
            )

            # IPOP-CMA-ES Auto-Restart: re-energize exploration when sigma decays or search stagnates!
            if cma.sigma < 0.038 or gens_since_promotion >= 18:
                ipop_restarts += 1
                gens_since_promotion = 0
                cur_pop_size = min(28, cur_pop_size + max(2, workers // 2))
                center_u = np.asarray(champion_cfg.to_unit_vector(), dtype=np.float64)
                if ipop_restarts >= 2:
                    center_u = np.clip(
                        center_u + rng.normal(0.0, 0.045, size=center_u.shape),
                        0.0,
                        1.0,
                    )
                new_sig = 0.18 if (ipop_restarts % 2 == 1) else 0.14
                cma = SepCMAES(
                    center_u.tolist(),
                    sigma=new_sig,
                    pop_size=cur_pop_size,
                    seed=int(seed + ipop_restarts * 10_007 + gen),
                )
                print(
                    f"  ⚡ [IPOP-RESTART #{ipop_restarts}] Re-energized CMA-ES around Champion "
                    f"(new_pop={cur_pop_size}, sigma={new_sig:.2f})",
                    flush=True,
                )

        # A final untested network is candidate-only. A rejected run publishes no weights.
        # Do not silently overwrite the just-reported candidate with a second
        # fit on the same buffer and a different validation partition.
        if (nnue_every > 0 and len(combat_buffer) >= 16
                and total_gens_executed > 0 and last_distilled_generation != total_gens_executed):
            last_nnue_metrics = _distill_nnue_from_buffer(
                combat_buffer, live_combats, candidate_net, epochs=65, seed=seed + 9999
            )
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    return {
        "generations_run": total_gens_executed,
        "champions_promoted": champions_promoted,
        "ipop_restarts": ipop_restarts,
        "best_gate_score": round(best_gate_score, 4),
        "weights_path": str(out_path) if out_path.is_file() else None,
        "nnue_path": str(nnue_out_path) if nnue_out_path.is_file() else None,
        "candidate_nnue_path": str(candidate_net) if (
            last_nnue_metrics and not last_nnue_metrics.get("skipped") and candidate_net.is_file()
        ) else None,
        "nnue_metrics": last_nnue_metrics,
        "flight_recorder": fr_summary,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="RunPod Multi-Core Self-Play League + IPOP-Sep-CMA-ES + Merge-NNUE Trainer"
    )
    default_workers = max(1, (os.cpu_count() or 4))
    p.add_argument(
        "--workers",
        type=int,
        default=default_workers,
        help="Parallel CPU worker processes (0 = auto-detect all vCPUs).",
    )
    p.add_argument("--generations", type=int, default=2500, help="Max CMA-ES generations.")
    p.add_argument("--hours", type=float, default=None, help="Optional wall-clock time budget in hours.")
    p.add_argument("--pop-size", type=int, default=18, help="Initial CMA-ES population size per generation.")
    p.add_argument("--games-per-cand", type=int, default=12, help="4-player games evaluated per candidate.")
    p.add_argument("--gate-games", type=int, default=1200, help="Paired gatekeeper games before promoting champion.")
    p.add_argument("--sigma", type=float, default=0.17, help="Initial normalized CMA-ES step size.")
    p.add_argument("--nnue-every", type=int, default=3, help="Distill Merge-NNUE every N generations. 0 skips distillation but may use existing weights. For NNUE-free Duchess search use tools.tune_strategy.")
    p.add_argument("--combat-dataset", help="Defaults to runs/combat_dataset_v3/verified.jsonl if present, "
                                            "otherwise the raw FlightRecorder logs.")
    p.add_argument("--resume", action="store_true",
                   help="Start optimization from --out. Existing weights always defend the gate.")
    p.add_argument("--seed", type=int, default=20261209, help="Master random seed.")
    p.add_argument(
        "--ruler",
        default="dagger_duchess",
        choices=tuple(QUESTS),
        help="Ruler of the candidate, rotated across all four seats.",
    )
    p.add_argument(
        "--out",
        default=str(DEFAULT_LEARNED_WEIGHTS_PATH),
        help="Output JSON path for learned BrainTuningConfig weights.",
    )
    p.add_argument(
        "--nnue-out",
        default=str(DEFAULT_NNUE_PATH),
        help="Output NPZ path for learned Merge-NNUE weights.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ["MT_TRAIN_RULER"] = str(args.ruler)
    print(f"[Cluster] Trained seat ruler: {args.ruler}", flush=True)
    eff_workers = max(1, (os.cpu_count() or 4) if args.workers <= 0 else args.workers)
    print(
        f"[Cluster] Starting Merge-Stockfish S12 Self-Play IPOP-CMA-ES + NNUE "
        f"(workers={eff_workers}, pop={args.pop_size}, games/cand={args.games_per_cand}, "
        f"gate={args.gate_games}, params={len(TUNING_PARAMETER_SPECS)})",
        flush=True,
    )
    summary = run_training_cluster(
        workers=eff_workers,
        generations=max(1, args.generations),
        hours=args.hours,
        pop_size=max(4, args.pop_size),
        games_per_cand=max(1, args.games_per_cand),
        gate_games=max(2, args.gate_games),
        sigma=args.sigma,
        out_path=Path(args.out),
        nnue_out_path=Path(args.nnue_out),
        nnue_every=max(0, args.nnue_every),
        seed=args.seed,
        resume_existing=bool(args.resume),
        combat_dataset=args.combat_dataset,
    )
    print(f"[Cluster] Done -> {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
