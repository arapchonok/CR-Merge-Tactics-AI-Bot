"""Paired late-game diagnostics. Compare under fixed rollouts or equal time budgets."""
from __future__ import annotations

import argparse
import json
from math import comb
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

from mt_brain import BrainTuningConfig, RoyaleKingBrain
from mt_nnue import MergeNNUE
from mt_rules import VERSION
from mt_league_env import FourPlayerLobbyEnv
from tools.train_selfplay import scenario_for_game, seat_for_game, lobby_rulers


class AuditBrain(RoyaleKingBrain):
    def __init__(self, **options):
        super().__init__(**options)
        self.times = []
        self.choices = []

    def choose_action(self, obs, state):
        t = perf_counter()
        act = super().choose_action(obs, state)
        if state.round_number >= 5:
            self.times.append(1000*(perf_counter()-t))
        if obs.quest_options and any(q.reward_id == "team_size" for q in obs.quest_options):
            self.choices.append([q.reward_id for q in obs.quest_options if q.index == act.quest_index])
        return act


def run_arm(i, seed, budget, hero):
    """Use one frozen opponent mix for all policy and action diagnostics."""
    arena, _ = scenario_for_game(i)
    seat = seat_for_game(i)
    rulers = list(lobby_rulers(i))
    rulers[0], rulers[seat] = rulers[seat], rulers[0]
    options = dict(search_budget_ms=budget, load_default_nnue=False, tuning=BrainTuningConfig())
    legacy = RoyaleKingBrain(econ_v2=False, late_game=False, **options)
    legacy.hysteresis_v2 = legacy.stall_cycle = False
    legacy.roll_down_round = 0
    legacy.early_strength = 0.
    tempo = RoyaleKingBrain(late_game=False, **options)
    tempo.ECON_URGENCY = .12
    tempo.roll_down_round = 4
    stable = RoyaleKingBrain(late_game=False, **options)
    others = [legacy, tempo, stable]
    offset = (i+i//20) % len(others)
    brains = others[offset:] + others[:offset]
    brains.insert(seat, hero)
    env = FourPlayerLobbyEnv(brains, rulers=tuple(rulers), arena_modifier=arena, seed=seed)
    return env.run_match().seat_stats[seat]


def load_strategy(path):
    policy = json.loads(path.read_text(encoding="utf-8"))
    meta = policy["metadata"]
    weights = policy["weights"]
    if (meta["rules"] != VERSION or meta["ruler"] != "dagger_duchess" or meta["nnue"] is not False
            or weights != BrainTuningConfig.from_dict(weights).to_dict()
            or weights["nnue_blend_weight"] != 0.):
        raise ValueError(f"Invalid offline strategy file {path}")
    return weights


def play(task):
    i, seed, budget, nnue, blend, *extra = task
    strategy = extra[0] if extra else None
    if strategy and nnue:
        raise ValueError("Compare only one change at a time")
    model = MergeNNUE.load(nnue) if nnue else None
    if nnue and model is None:
        raise ValueError(f"Unable to load candidate {nnue}")
    arena, _ = scenario_for_game(i)
    seat = seat_for_game(i)
    rulers = list(lobby_rulers(i))
    rulers[0], rulers[seat] = rulers[seat], rulers[0]
    results = []
    for enabled in ([False, True] if i % 2 == 0 else [True, False]):
        options = dict(search_budget_ms=budget, load_default_nnue=False)
        # Weight experiments keep the same late policy on both sides.
        tuning = (BrainTuningConfig.from_dict(strategy) if strategy and enabled else
                  BrainTuningConfig(nnue_blend_weight=blend if enabled and nnue else 0.))
        hero = AuditBrain(late_game=enabled or bool(nnue or strategy), nnue_model=model if enabled else None,
                          tuning=tuning, **options)
        stats = run_arm(i, seed, budget, hero)
        results.append(dict(candidate=enabled, late=hero.late_game, place=stats.placement, choices=hero.choices,
                            times=[round(t, 3) for t in hero.times]))
    old, new = sorted(results, key=lambda a: a["candidate"])
    return dict(seed=seed, seat=seat, arena=arena, rulers=rulers, budget_ms=budget,
                old=old, new=new, nnue=nnue, blend=blend if nnue else None)


def paired_placements(rows, base, candidate):
    """Two-sided exact sign tests for discordant results on matched seeds."""
    if not rows or len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("Empty or repeated A/B seed")
    results = {}
    for cutoff in (1, 2):
        changes = [int(r[candidate]["place"] <= cutoff) - int(r[base]["place"] <= cutoff)
                   for r in rows]
        up, down = changes.count(1), changes.count(-1)
        n = up + down
        tail = sum(comb(n, k) for k in range(min(up, down)+1))
        results[f"top{cutoff}"] = dict(gained=up, lost=down, unchanged=len(rows)-n,
                                      p_exact=min(1., (2 * tail) / (1 << n)))
    return results


def report(rows):
    results = dict(pairs=len(rows), paired=paired_placements(rows, "old", "new"), changed=sum(r["old"]["place"] != r["new"]["place"] for r in rows),
                   arenas=len({r["arena"] for r in rows}), seats=len({r["seat"] for r in rows}))
    for key in ("old", "new"):
        times = sorted(x for r in rows for x in r[key]["times"])
        results[key] = dict(top1=mean(r[key]["place"] == 1 for r in rows),
                            top2=mean(r[key]["place"] <= 2 for r in rows),
                            place=mean(r[key]["place"] for r in rows),
                            late_p95_ms=times[int(.95*len(times))] if times else None,
                            offers=sum(len(r[key]["choices"]) for r in rows))
    for k in (1,2):
        delta = [int(r["new"]["place"] <= k) - int(r["old"]["place"] <= k) for r in rows]
        # With no discordant outcomes the normal interval degenerates. Report the exact
        # 95% upper limit on the probability of observing a discordant pair instead.
        results[f"delta_top{k}"] = dict(mean=mean(delta), discordant=sum(abs(x) for x in delta),
            se=stdev(delta)/len(delta)**.5 if any(delta) and len(rows)>1 else None,
            zero_change_upper=1-.05**(1/len(delta)) if not any(delta) else None)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=80)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--budget-ms", type=int, default=0, help="0 fixes the number of rollouts")
    parser.add_argument("--seed", type=int, default=16120000)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--strategy", type=Path, help="Test a tools.tune_strategy candidate against mixed opponents")
    comparison.add_argument("--nnue", help="Compare the same late policy with and without a candidate NNUE")
    parser.add_argument("--blend", type=float, default=1.)
    parser.add_argument("--out", type=Path, default=Path("runs/late_lab"))
    args = parser.parse_args()
    if args.games < 1 or args.workers < 1 or args.budget_ms < 0:
        parser.error("invalid size or budget")
    if args.nnue and not 0 < args.blend <= 3:
        parser.error("NNUE blend must be in (0,3]")
    args.out.mkdir(exist_ok=True, parents=True)
    name = f"league_{args.budget_ms}ms_{args.seed}"
    strategy = load_strategy(args.strategy) if args.strategy else None
    if strategy:
        name += "_strategy"
    if args.nnue:
        name += f"_nnue{args.blend:g}"
    with get_context("spawn").Pool(args.workers) as pool, (args.out/(name+".jsonl")).open("w", encoding="utf-8") as f:
        rows = []
        for r in pool.imap(play, [(i,args.seed+i,args.budget_ms,args.nnue,args.blend,strategy) for i in range(args.games)]):
            rows.append(r)
            f.write(json.dumps(r)+"\n")
            f.flush()
    summary = report(rows)
    if strategy:
        summary["strategy"] = strategy
        summary["seed"] = args.seed
    result = json.dumps(summary, indent=2)
    print(result)
    (args.out/(name+".json")).write_text(result+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
