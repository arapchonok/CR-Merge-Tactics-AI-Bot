"""Paired policy comparison against recorded opponents.

    python -B -m tools.ab_field --games 320 --arm base --arm "late:duchess_cycle_late=2"
    python -B -m tools.ab_field --games 320 --arm base --arm "lvl14:card_level=14" --split check

An arm is NAME[:key=value,...]. A key is a league option (card_level, execution, rival_shift), `live=1` to
play through the whole live bot of tools.live_league (`misread=.04`: chance of a wrong sprite), a constructor
option or an attribute of RoyaleKingBrain, or `w.NAME` for a BrainTuningConfig weight. Every arm
plays the same seeds, arenas and rivals. `--split dev` and `--split check` use disjoint
sessions of rivals: choose on dev, confirm once on check with new seeds.
"""
from __future__ import annotations

import argparse
import ast
import collections
import concurrent.futures as cf
import dataclasses
import inspect
import json
import math
import os
from pathlib import Path

LEAGUE = {"card_level", "execution", "ruler", "arena_modifier", "rival_shift"}
LIVE = {"live", "misread"}      # live=1 plays through the whole MergeTacticsBot (tools.live_league)
PROCESS = {"values", "net"}  # values=SCALE turns the learned board values on, 0 off; net=FILE.npz
TROPHIES = {1: 28, 2: 15, 3: -10, 4: -20}     # paid on Dec 22


def parse_arm(text):
    name, _, body = text.partition(":")
    options = {}
    for part in filter(None, body.split(",")):
        key, _, value = part.partition("=")
        try:
            options[key.strip()] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            options[key.strip()] = value
    return name, options


def make_brain(options):
    from mt_brain import BrainTuningConfig, RoyaleKingBrain
    init = set(inspect.signature(RoyaleKingBrain.__init__).parameters)
    weights = {k[2:]: v for k, v in options.items() if k.startswith("w.")}
    own = {k: v for k, v in options.items() if k not in LEAGUE | PROCESS | LIVE and not k.startswith("w.")}
    brain = RoyaleKingBrain(**{"search_budget_ms": 0, "load_default_nnue": False,
                               "tuning": dataclasses.replace(BrainTuningConfig(), **weights),
                               **{k: v for k, v in own.items() if k in init}})
    for k, v in own.items():
        if k not in init:
            if not hasattr(brain, k):
                raise ValueError(f"RoyaleKingBrain has no {k}")
            setattr(brain, k, v)
    return brain


def calm_lookahead():
    """Many matches at once: one thread each, and no answer cut short by the load."""
    os.environ.setdefault("MT_LOOKAHEAD_THREADS", "1")
    os.environ.setdefault("MT_LOOKAHEAD_SECONDS", "20")


def play(task):
    from mt_field_env import FieldLobbyEnv, split_sessions      # live=1 replaces the first
    from mt_league_env import TRAINING_ARENA_MODIFIERS
    seed, name, options, split = task
    calm_lookahead()
    from mt_brain import use_board_values
    dev, check = split_sessions()
    if "values" in options:
        use_board_values(bool(options["values"]), options["values"] or None)
    else:
        use_board_values(os.environ.get("MT_BOARD_VALUES", "0") == "1")
    if "net" in options:
        import mt_planner
        mt_planner._CACHE[mt_planner.ASSET] = mt_planner.Planner(Path(options["net"]))
    league = {k: v for k, v in options.items() if k in LEAGUE}
    league.setdefault("arena_modifier", TRAINING_ARENA_MODIFIERS[seed % len(TRAINING_ARENA_MODIFIERS)])
    if options.get("live"):
        from tools.live_league import LiveLobbyEnv as FieldLobbyEnv
        league["misread"] = options.get("misread", 0.)
    env = FieldLobbyEnv(make_brain(options), seat=seed // 20 % 4, seed=seed,
                        sessions={"dev": dev, "check": check}.get(split), **league)
    me = env.run_match().seat_stats[env.hero]
    if options.get("lookahead"):
        import mt_lookahead, mt_planner
        if mt_lookahead.engine(mt_planner.load()) is None or mt_lookahead._FAILED:
            raise RuntimeError("the lookahead was off for a part of the match")
    return seed, name, me.placement, me.rounds_survived


def paired(base, arm):
    """Mean difference with its standard error, for shared seeds."""
    seeds = sorted(base.keys() & arm.keys())
    out = {}
    for label, f in (("top1", lambda p: 100. * (p == 1)), ("top2", lambda p: 100. * (p <= 2)),
                     ("place", float), ("trophies", lambda p: float(TROPHIES[p]))):
        d = [f(arm[s]) - f(base[s]) for s in seeds]
        m = sum(d) / len(d)
        se = math.sqrt(sum((x - m) ** 2 for x in d) / max(1, len(d) - 1) / len(d))
        out[label] = (round(m, 2), round(se, 2))
    return out


def run(arms, seeds, split="all", workers=8):
    tasks = [(s, n, o, split) for s in seeds for n, o in arms]
    places = collections.defaultdict(dict)
    with cf.ProcessPoolExecutor(workers) as pool:
        for seed, name, place, _ in pool.map(play, tasks, chunksize=2):
            places[name][seed] = place
    return dict(places)


def report(places, base):
    out = {}
    for name, p in places.items():
        c, n = collections.Counter(p.values()), len(p)
        out[name] = dict(n=n, places=[round(100 * c[k] / n, 1) for k in (1, 2, 3, 4)],
                         mean=round(sum(p.values()) / n, 3))
        if name != base:
            out[name]["vs_base"] = paired(places[base], p)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, help="the first arm is the base")
    ap.add_argument("--games", type=int, default=320)
    ap.add_argument("--seed", type=int, default=31_000_000)
    ap.add_argument("--split", choices=("all", "dev", "check"), default="dev")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    arms = [parse_arm(x) for x in a.arm]
    places = run(arms, range(a.seed, a.seed + a.games), a.split, a.workers)
    result = report(places, arms[0][0])
    for name, row in result.items():
        print(name, json.dumps(row))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(dict(arms=dict(arms), split=a.split, seed=a.seed, games=a.games,
                                         result=result, places=places), indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
