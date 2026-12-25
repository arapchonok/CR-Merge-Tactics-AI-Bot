"""Paired A/B for the economy: seat 0 plays Dagger Duchess with each economy arm on the same seeds.

Arms: ``legacy`` (econ_v2 off) and ``v2`` (forecast-driven rolling); ``v2@0.15`` sets the
urgency threshold; a ``+nohyst`` suffix turns off the stage-2 hysteresis (MT_HYSTERESIS_V2), ``+nostall``
the stall cycling (MT_STALL_CYCLE), ``+rd5`` rolls down from round 5 (MT_ROLL_DOWN_ROUND), ``+es6`` early-strength weight (MT_EARLY_STRENGTH). Opponents: ``default`` (Empress, Empress, rotating 4th ruler as in
tools.ab_duchess) or ``duchess`` (three Duchess brains, a harder lobby).

Trophy EV uses the user's ladder: +30 / +15 / -6 / -13 for places 1..4.

Usage:
    python -m tools.ab_econ --games 800 --workers 14 --arms legacy,v2,v2@0.15,v2@0.3
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TROPHIES = {1: 30, 2: 15, 3: -6, 4: -13}


def _brain(arm: str):
    from mt_brain import BrainTuningConfig, RoyaleKingBrain

    hyst = "nohyst" not in arm
    stall = "nostall" not in arm
    roll_down = 0
    if "+rd" in arm:
        roll_down = int(arm.split("+rd", 1)[1].split("+", 1)[0])
        arm = arm.replace(f"+rd{roll_down}", "")
    early_strength = 0.0
    if "+es" in arm:
        tok = arm.split("+es", 1)[1].split("+", 1)[0]
        early_strength = float(tok)
        arm = arm.replace(f"+es{tok}", "")
    # "+old16": the 2026-12-15 behaviour (per-unit early strength, ungated roll-down, any fodder).
    old16 = "+old16" in arm
    arm = arm.replace("+nohyst", "").replace("+nostall", "").replace("+old16", "").replace("+oldcal", "").replace("+no2s", "").replace("+nokeep", "").replace("+copyodds", "")
    v2 = arm != "legacy"
    b = RoyaleKingBrain(tuning=BrainTuningConfig(), econ_v2=v2)
    b.hysteresis_v2 = hyst
    b.stall_cycle = stall
    b.roll_down_round = roll_down
    b.early_strength = early_strength
    if old16:
        b.early_strength_per_elixir = False
        b.roll_down_max_hp = 99
    if "@" in arm:
        b.ECON_URGENCY = float(arm.split("@", 1)[1])
    return b


def _strip_overrides(arm: str) -> str:
    return "+".join(p for p in arm.split("+") if not (p.startswith("t.") or p.startswith("a.")))


def _apply_overrides(brain, arm: str) -> None:
    """Seat-0 overrides: "+t.<tuning field>=<v>" (BrainTuningConfig), "+a.<brain attribute>=<v>"."""
    for part in arm.split("+"):
        if not (part.startswith("t.") or part.startswith("a.")) or "=" not in part:
            continue
        key, val = part[2:].split("=", 1)
        target = brain.tuning if part.startswith("t.") else brain
        cur = getattr(target, key)
        setattr(target, key, type(cur)(float(val)) if not isinstance(cur, bool) else val in ("1", "true"))


def _play(task: tuple[int, int, str, str]):
    from mt_brain import BrainTuningConfig, RoyaleKingBrain
    from mt_league_env import FourPlayerLobbyEnv
    from tools.train_selfplay import scenario_for_game

    g_i, seed, arm, opp = task
    import json as _json
    import mt_search
    # "+oldcal": forecast calibration from runs/backups/stage10_20261216 (before the round feature).
    if "+oldcal" in arm:
        old = Path(__file__).resolve().parents[1] / "runs" / "backups" / "stage10_20261216" / "forecast_calibration.json"
        mt_search._FORECAST_CAL = _json.loads(old.read_text(encoding="utf-8"))
    else:
        mt_search._FORECAST_CAL = None
    import mt_brain
    # "+no2s": roll-down never sells a 2* (before 2026-12-16).
    mt_brain.ROLL_DOWN_SELL_2STAR = "+no2s" not in arm
    # "+nokeep": no 3* step tier and no shop hold (before 2026-12-16 evening).
    mod, r4 = scenario_for_game(g_i)
    me = _brain(_strip_overrides(arm))
    _apply_overrides(me, arm)
    # Seat 0 only: "+nokeep" = no 3* step tier / shop hold, "+copyodds" = copy-weighted shop odds
    # (both before 2026-12-16 evening). The opponents keep the defaults.
    me.shop_keep = "+nokeep" not in arm
    me.uniform_shop = me._belief_tracker.uniform_shop = "+copyodds" not in arm
    others = [RoyaleKingBrain(tuning=BrainTuningConfig(), econ_v2=False) for _ in range(3)]
    for o in others:
        o.hysteresis_v2 = False
        o.stall_cycle = False
        o.roll_down_round = 0
        o.early_strength = 0.0
        o.early_strength_per_elixir = False
    rulers = (("dagger_duchess", "dagger_duchess", "dagger_duchess", "dagger_duchess") if opp == "duchess"
              else ("dagger_duchess", "spirit_empress", "spirit_empress", r4))
    env = FourPlayerLobbyEnv([me] + others, rulers=rulers, arena_modifier=mod, seed=int(seed))
    t0 = time.perf_counter()
    s0 = env.run_match().seat_stats[0]
    return seed, arm, int(s0.placement), time.perf_counter() - t0


def _mean_se(xs: list[float]) -> tuple[float, float]:
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1))
    return m, sd / math.sqrt(len(xs))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=9_100_000)
    ap.add_argument("--arms", default="legacy,v2")
    ap.add_argument("--opp", choices=("default", "duchess"), default="default")
    args = ap.parse_args(argv)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [args.seed0 + 7919 * i for i in range(args.games)]
    tasks = [(i, s, a, args.opp) for a in arms for i, s in enumerate(seeds)]
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(_play, tasks, chunksize=4)
    by: dict[str, dict[int, int]] = {a: {} for a in arms}
    secs: dict[str, list[float]] = {a: [] for a in arms}
    for seed, arm, place, dt in rows:
        by[arm][seed] = place
        secs[arm].append(dt)
    print(f"opponents={args.opp} games={args.games} wall={time.perf_counter() - t0:.0f}s")
    for a in arms:
        places = list(by[a].values())
        c = Counter(places)
        n = len(places)
        ev = sum(TROPHIES[p] for p in places) / n
        print(f"{a:10s} avg_place={sum(places) / n:.3f} 1st={c[1] / n:.1%} top2={(c[1] + c[2]) / n:.1%} "
              f"4th={c[4] / n:.1%} trophies/match={ev:+.2f} sec/match={sum(secs[a]) / n:.2f}")
    base = arms[0]
    for a in arms[1:]:
        d_ev = [TROPHIES[by[a][s]] - TROPHIES[by[base][s]] for s in seeds]
        d_pl = [by[base][s] - by[a][s] for s in seeds]
        m_ev, se_ev = _mean_se(d_ev)
        m_pl, se_pl = _mean_se(d_pl)
        print(f"paired {a} - {base}: trophies {m_ev:+.2f} +/- {se_ev:.2f} (z={m_ev / se_ev if se_ev else 0:.2f}); "
              f"place gain {m_pl:+.3f} +/- {se_pl:.3f}; changed outcomes {sum(x != 0 for x in d_pl)}/{len(d_pl)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
