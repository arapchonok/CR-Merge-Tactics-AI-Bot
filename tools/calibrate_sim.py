"""Offline calibration, sanity validation, video matchup checks, and benchmarks for ``mt_sim``."""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import sys
import time
from typing import Any

# Ensure repo root is importable when invoked as a script or module.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from mt_sim import MatchupEstimate, SimResult, SimUnit, estimate_matchup, simulate_round
from mt_sim_data import (
    ALL_BUILDING_AND_DUMMY_IDS,
    BOARD_MODIFIER_IDS,
    ITEM_SIM_SPECS,
    MODIFIER_SIM_SPECS,
    TRAIT_SIM_SPECS,
    TROOP_SIM_SPECS,
    sanity_check_catalog,
)


def _extract_video_audit_rounds(pattern: str = "runs/video-audit*.json") -> list[dict[str, Any]]:
    """Summarize battle durations and HP changes from video-audit JSONs if present."""
    search_pattern = os.path.join(_REPO_ROOT, pattern)
    paths = sorted(glob.glob(search_pattern))
    summaries: list[dict[str, Any]] = []
    for path in paths:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        timeline = payload.get("timeline", [])
        if not isinstance(timeline, list) or not timeline:
            continue
        by_round: dict[int, list[tuple[float, dict[str, Any]]]] = {}
        for entry in timeline:
            obs = entry.get("observation")
            if not isinstance(obs, dict):
                continue
            rn = obs.get("round_number")
            ts = entry.get("timestamp_s")
            if isinstance(rn, int) and isinstance(ts, (int, float)):
                by_round.setdefault(rn, []).append((float(ts), obs))
        for rn, frames in sorted(by_round.items()):
            battle_ts = [ts for ts, o in frames if o.get("mode") == "battle"]
            hps = [o["player_hp"] for _, o in frames if isinstance(o.get("player_hp"), int)]
            caps = [o["team_cap"] for _, o in frames if isinstance(o.get("team_cap"), int)]
            dur = (max(battle_ts) - min(battle_ts)) if len(battle_ts) >= 2 else 0.0
            hp_chg = (hps[-1] - hps[0]) if len(hps) >= 2 else 0
            summaries.append({
                "file": os.path.basename(path),
                "round": rn,
                "battle_duration_s": round(dur, 2),
                "hp_change": hp_chg,
                "max_team_cap": max(caps) if caps else None,
            })
    return summaries


def run_calibration() -> dict[str, Any]:
    """Run catalog integrity checks, combat sanity invariants, and video-observed matchup checks."""
    sanity_check_catalog()

    checks: list[tuple[str, bool, str]] = []

    # 1. Star scaling: 2* > 1* and 3* > 2*
    team_1s = [SimUnit("knight", 1, (0, 2)), SimUnit("archer", 1, (3, 1))]
    team_2s = [SimUnit("knight", 2, (0, 2)), SimUnit("archer", 2, (3, 1))]
    team_3s = [SimUnit("knight", 3, (0, 2)), SimUnit("archer", 3, (3, 1))]
    res_2v1 = estimate_matchup(team_2s, team_1s, n_rollouts=20, seed=10)
    res_3v2 = estimate_matchup(team_3s, team_2s, n_rollouts=20, seed=20)
    checks.append(("star_scaling_2v1", res_2v1.win_prob == 1.0, f"p={res_2v1.win_prob:.2f}, hp={res_2v1.expected_hp_delta:.1f}"))
    checks.append(("star_scaling_3v2", res_3v2.win_prob == 1.0, f"p={res_3v2.win_prob:.2f}, hp={res_3v2.expected_hp_delta:.1f}"))

    # 2. Cost scaling: 5-cost 1* beats 2-cost 1*
    five_cost = [SimUnit("golden_knight", 1, (0, 2))]
    two_cost = [SimUnit("knight", 1, (0, 2))]
    res_5v2 = estimate_matchup(five_cost, two_cost, n_rollouts=15, seed=30)
    checks.append(("cost_scaling_5v2", res_5v2.win_prob == 1.0, f"p={res_5v2.win_prob:.2f}, hp={res_5v2.expected_hp_delta:.1f}"))

    # 3. Positioning invariant: tank front + ranged back beats inverted squishy front + tank back
    good_pos = [
        SimUnit("giant", 1, (0, 2)),
        SimUnit("valkyrie", 1, (0, 1)),
        SimUnit("archer", 1, (3, 1)),
        SimUnit("musketeer", 1, (3, 3)),
    ]
    bad_pos = [
        SimUnit("archer", 1, (0, 1)),
        SimUnit("musketeer", 1, (0, 3)),
        SimUnit("giant", 1, (3, 2)),
        SimUnit("valkyrie", 1, (3, 1)),
    ]
    res_pos = estimate_matchup(good_pos, bad_pos, n_rollouts=30, seed=40)
    checks.append(("positioning_tank_front_gt_inverted", res_pos.win_prob > 0.75, f"p={res_pos.win_prob:.2f}, hp={res_pos.expected_hp_delta:.1f}"))

    # 4. Trait synergy vs unsynergized mirror of equal unit count/cost
    synergy_team = [
        SimUnit("knight", 1, (0, 1)),
        SimUnit("musketeer", 1, (3, 1)),
        SimUnit("archer", 1, (3, 3)),
        SimUnit("valkyrie", 1, (0, 2)),
    ]  # 2 Noble + 2 Clan + 2 Ranger? Wait: Archer+Valkyrie = 2 Clan, Knight+Musketeer = 2 Noble
    flat_team = [
        SimUnit("knight", 1, (0, 1)),
        SimUnit("goblin_demolisher", 1, (0, 2)),
        SimUnit("bomber", 1, (3, 1)),
        SimUnit("magic_archer", 1, (3, 3)),
    ]
    res_syn = estimate_matchup(synergy_team, flat_team, n_rollouts=30, seed=50)
    checks.append(("active_traits_outperform_flat", res_syn.win_prob >= 0.5, f"p={res_syn.win_prob:.2f}, hp={res_syn.expected_hp_delta:.1f}"))

    # 5. Video 4 Round 2 reconstructed matchup: Ranger/Noble (2* Spear Gob + 1* Archer + 1* Knight) vs 1* 3-unit mixed
    v4_r2_ours = [
        SimUnit("knight", 1, (0, 2)),
        SimUnit("spear_goblin", 2, (3, 1)),
        SimUnit("archer", 1, (3, 3)),
    ]
    v4_r2_opp = [
        SimUnit("barbarian", 1, (0, 2)),
        SimUnit("stab_goblin", 1, (0, 3)),
        SimUnit("bomber", 1, (3, 2)),
    ]
    r_v4_r2 = simulate_round(v4_r2_ours, v4_r2_opp, seed=7)
    checks.append(("video4_r2_reconstructed_win", r_v4_r2.win and 20 <= r_v4_r2.ticks <= 180, f"res={r_v4_r2}"))

    # 6. Video 4 Round 3 reconstructed Ace-heavy loss (1*/2* mixed vs 2* Mega Knight + 2* Bandit + 1* Mini PEKKA)
    v4_r3_ours = [
        SimUnit("knight", 1, (0, 2)),
        SimUnit("archer", 1, (3, 1)),
        SimUnit("spear_goblin", 2, (3, 3)),
    ]
    v4_r3_opp = [
        SimUnit("mega_knight", 2, (0, 2)),
        SimUnit("bandit", 2, (0, 3)),
        SimUnit("mini_pekka", 1, (1, 1)),
    ]
    r_v4_r3 = simulate_round(v4_r3_ours, v4_r3_opp, seed=11)
    checks.append(("video4_r3_ace_2star_loss", (not r_v4_r3.win) and r_v4_r3.hp_delta <= -2 and r_v4_r3.ticks >= 10, f"res={r_v4_r3}"))

    # 7. Video 2 Building Training sanity: elixir_collector does not inflate hp_delta
    r_bld = simulate_round(
        [SimUnit("knight", 2, (0, 2)), SimUnit("elixir_collector", 1, (3, 0), is_building=True)],
        [SimUnit("stab_goblin", 1, (0, 2))],
        modifier="building_training",
        seed=1,
    )
    checks.append(("building_elixir_excluded_hp_delta", r_bld.win and r_bld.remaining_allies == 1 and r_bld.hp_delta == 2, f"res={r_bld}"))

    # 8. All 20 modifiers smoke cleanly
    mod_ok = True
    for mod_id in sorted(MODIFIER_SIM_SPECS):
        res_m = simulate_round(
            [SimUnit("knight", 1, (0, 2)), SimUnit("archer", 1, (3, 1))],
            [SimUnit("barbarian", 1, (0, 2)), SimUnit("bomber", 1, (3, 3))],
            modifier=mod_id,
            seed=3,
        )
        if not isinstance(res_m, SimResult) or res_m.ticks < 0:
            mod_ok = False
            break
    checks.append(("all_20_modifiers_smoke", mod_ok, f"tested={len(MODIFIER_SIM_SPECS)} (BOARD_MODIFIER_IDS={len(BOARD_MODIFIER_IDS)})"))

    video_rounds = _extract_video_audit_rounds()
    all_passed = all(ok for _, ok, _ in checks)
    return {
        "passed": all_passed,
        "catalog_counts": {
            "troops": len(TROOP_SIM_SPECS) - 1,
            "buildings_and_dummy": len(ALL_BUILDING_AND_DUMMY_IDS),
            "traits": len(TRAIT_SIM_SPECS),
            "items": len(ITEM_SIM_SPECS) - 1,
            "modifiers": len(MODIFIER_SIM_SPECS),
        },
        "checks": [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks],
        "video_audit_rounds_found": len(video_rounds),
        "video_audit_rounds": video_rounds[:12],
    }


def _bench_case(
    name: str,
    our_units: list[SimUnit],
    opp_units: list[SimUnit],
    *,
    n_single: int = 400,
    n_rollouts: int = 150,
    trials: int = 3,
) -> dict[str, Any]:
    # Warmup
    sample_res = simulate_round(our_units, opp_units, seed=0)
    sample_est = estimate_matchup(our_units, opp_units, n_rollouts=5, seed=0)

    single_us_trials: list[float] = []
    est_ms_trials: list[float] = []
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for t_idx in range(trials):
            t0 = time.perf_counter()
            for k in range(n_single):
                simulate_round(our_units, opp_units, seed=t_idx * 10000 + k)
            dt_single = (time.perf_counter() - t0) / n_single * 1e6
            single_us_trials.append(dt_single)

            t1 = time.perf_counter()
            estimate_matchup(our_units, opp_units, n_rollouts=n_rollouts, seed=t_idx * 10000 + 42)
            dt_est = (time.perf_counter() - t1) * 1e3
            est_ms_trials.append(dt_est)
    finally:
        if gc_was_enabled:
            gc.enable()

    best_single_us = min(single_us_trials)
    med_single_us = sorted(single_us_trials)[len(single_us_trials) // 2]
    best_est_ms = min(est_ms_trials)
    med_est_ms = sorted(est_ms_trials)[len(est_ms_trials) // 2]
    return {
        "name": name,
        "simulate_round_best_us": round(best_single_us, 2),
        "simulate_round_median_us": round(med_single_us, 2),
        "estimate_matchup_n": n_rollouts,
        "estimate_matchup_best_ms": round(best_est_ms, 2),
        "estimate_matchup_median_ms": round(med_est_ms, 2),
        "per_rollout_best_us": round(best_est_ms * 1000.0 / n_rollouts, 2),
        "sample_result": sample_res,
        "sample_estimate": sample_est,
    }


def run_benchmark() -> dict[str, Any]:
    """Run high-precision throughput benchmarks across 3v3, 4v4, and 6v6 boards."""
    cases = [
        (
            "1star_3v3",
            [SimUnit("knight", 1, (0, 2)), SimUnit("archer", 1, (3, 1)), SimUnit("musketeer", 1, (3, 3))],
            [SimUnit("barbarian", 1, (0, 2)), SimUnit("spear_goblin", 1, (3, 1)), SimUnit("bomber", 1, (3, 3))],
            150,
        ),
        (
            "1star_4v4",
            [SimUnit("knight", 1, (0, 1)), SimUnit("valkyrie", 1, (0, 3)), SimUnit("archer", 1, (3, 0)), SimUnit("musketeer", 1, (3, 4))],
            [SimUnit("barbarian", 1, (0, 1)), SimUnit("giant", 1, (0, 3)), SimUnit("spear_goblin", 1, (3, 0)), SimUnit("firecracker", 1, (3, 4))],
            150,
        ),
        (
            "1star_6v6",
            [
                SimUnit("knight", 1, (0, 1)), SimUnit("valkyrie", 1, (0, 2)), SimUnit("giant", 1, (0, 3)),
                SimUnit("archer", 1, (3, 0)), SimUnit("musketeer", 1, (3, 2)), SimUnit("magic_archer", 1, (3, 4)),
            ],
            [
                SimUnit("barbarian", 1, (0, 1)), SimUnit("pekka", 1, (0, 2)), SimUnit("mega_knight", 1, (0, 3)),
                SimUnit("spear_goblin", 1, (3, 0)), SimUnit("firecracker", 1, (3, 2)), SimUnit("dart_goblin", 1, (3, 4)),
            ],
            150,
        ),
        (
            "2star_u4v4_100",
            [SimUnit("knight", 2, (0, 1)), SimUnit("valkyrie", 2, (0, 3)), SimUnit("archer", 2, (3, 0)), SimUnit("musketeer", 2, (3, 4))],
            [SimUnit("barbarian", 2, (0, 1)), SimUnit("giant", 2, (0, 3)), SimUnit("spear_goblin", 2, (3, 0)), SimUnit("firecracker", 2, (3, 4))],
            100,
        ),
        (
            "2star_u6v6_150",
            [
                SimUnit("knight", 2, (0, 1)), SimUnit("valkyrie", 2, (0, 2)), SimUnit("giant", 2, (0, 3)),
                SimUnit("archer", 2, (3, 0)), SimUnit("musketeer", 2, (3, 2)), SimUnit("magic_archer", 2, (3, 4)),
            ],
            [
                SimUnit("barbarian", 2, (0, 1)), SimUnit("pekka", 2, (0, 2)), SimUnit("mega_knight", 2, (0, 3)),
                SimUnit("spear_goblin", 2, (3, 0)), SimUnit("firecracker", 2, (3, 2)), SimUnit("dart_goblin", 2, (3, 4)),
            ],
            150,
        ),
    ]
    rows = [_bench_case(nm, o, e, n_rollouts=nr) for nm, o, e, nr in cases]
    return {"benchmarks": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate and benchmark mt_sim combat engine.")
    parser.add_argument("--calibrate", action="store_true", help="Run calibration and sanity checks.")
    parser.add_argument("--benchmark", action="store_true", help="Run throughput benchmarks.")
    args = parser.parse_args(argv)

    run_both = (not args.calibrate) and (not args.benchmark)
    exit_code = 0

    if args.calibrate or run_both:
        cal = run_calibration()
        print("=== Calibration & Sanity Checks ===")
        print(f"Catalog: {cal['catalog_counts']} | Video audit rounds parsed: {cal['video_audit_rounds_found']}")
        for chk in cal["checks"]:
            status = "PASS" if chk["ok"] else "FAIL"
            print(f"  [{status}] {chk['name']}: {chk['detail']}")
        if not cal["passed"]:
            exit_code = 1

    if args.benchmark or run_both:
        bench = run_benchmark()
        print("\n=== Throughput Benchmarks ===")
        for row in bench["benchmarks"]:
            print(
                f"  {row['name']:15s} | simulate_round best={row['simulate_round_best_us']:6.2f} us/sim "
                f"(med={row['simulate_round_median_us']:6.2f} us) | "
                f"estimate_matchup({row['estimate_matchup_n']}) best={row['estimate_matchup_best_ms']:5.2f} ms "
                f"({row['per_rollout_best_us']:5.2f} us/rollout, med={row['estimate_matchup_median_ms']:5.2f} ms)"
            )

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
