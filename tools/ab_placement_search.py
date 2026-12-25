"""Paired A/B: seat 0 with vs without sim placement search, vs 3x default brain.

    python -m tools.ab_placement_search --games 200 --workers 8
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mt_brain import BrainTuningConfig, RoyaleKingBrain  # noqa: E402
from mt_league_env import FourPlayerLobbyEnv  # noqa: E402
from tools.train_selfplay import scenario_for_game, _score_seat_fitness  # noqa: E402


def _play(task: tuple[int, int, bool]) -> tuple[int, bool, float, int, float]:
    g_i, seed, search = task
    mod, r4 = scenario_for_game(g_i)
    cfg = BrainTuningConfig()
    brains = [RoyaleKingBrain(tuning=cfg, placement_search=search)] + [
        RoyaleKingBrain(tuning=cfg, placement_search=False) for _ in range(3)
    ]
    env = FourPlayerLobbyEnv(
        brains,
        rulers=("spirit_empress", "spirit_empress", "spirit_empress", r4),
        arena_modifier=mod,
        seed=int(seed),
    )
    t0 = time.perf_counter()
    s0 = env.run_match().seat_stats[0]
    return seed, search, _score_seat_fitness(s0), s0.placement, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=5_000_000)
    a = ap.parse_args()
    if a.games < 2:
        ap.error("At least two games are needed for paired standard error")
    seeds = [a.seed0 + 131 * k for k in range(a.games)]
    tasks = [(k, s, flag) for k, s in enumerate(seeds) for flag in (False, True)]
    with mp.Pool(a.workers) as pool:
        res = pool.map(_play, tasks, chunksize=1)
    by = {(sd, fl): (f, p, t) for sd, fl, f, p, t in res}
    d = [by[(s, True)][0] - by[(s, False)][0] for s in seeds]
    n = len(d)
    mean = sum(d) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1) / n)
    for fl, name in ((False, "default"), (True, "search ")):
        pl = [by[(s, fl)][1] for s in seeds]
        tm = sum(by[(s, fl)][2] for s in seeds) / n
        print(
            f"{name}: fit={sum(by[(s, fl)][0] for s in seeds)/n:+.3f} 1st={sum(p == 1 for p in pl)/n*100:.1f}% "
            f"top2={sum(p <= 2 for p in pl)/n*100:.1f}% avg_place={sum(pl)/n:.2f} sec/match={tm:.1f}"
        )
    print(f"paired diff (search - default) = {mean:+.3f} +/- {se:.3f}  (n={n}, z={mean/se if se else 0:.2f})")


if __name__ == "__main__":
    main()
