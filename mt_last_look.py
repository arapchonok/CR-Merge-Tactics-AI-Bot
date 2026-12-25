"""Last look before the fight: who carries the dagger and who stands where, tried in the full combat engine.

The per-step choices use the quick engine (AUC 0.80 on 257 hand-checked boards) or a few fixed swaps.
The full engine is far more accurate (0.92) but slow in Python, so it is asked once, when buying is over.

With its Go twin (mt_fast_fight.py) the formation is searched in depth: every single drag, then the best
next drag after each of the best three, and so on. Without it a few random formations are tried.
"""
from __future__ import annotations

import os
import random
from dataclasses import replace

from contracts import HexCoord
from mt_combat import Side, fight
from mt_data import TROOPS
from mt_sim_data import get_troop_sim_spec

QUICK, SURE = 10, 40            # Fights per candidate, then for the best few and the present board.
CANDIDATES, FINALISTS = 24, 3
MIN_GAIN = .05
CELLS = tuple((r, c) for r in range(4) for c in range(5))

# Human rivals (3281 units, Dec 14-23) keep 93% of the shooters in rows 2-3 and 92% of the others in rows 0-1.
# The engine was checked on such boards only; outside them the search finds its mistakes, not better formations
# (Dec 23: a 3-star Bomber with the dagger was put in the first row and died in three seconds).
ROAMERS = frozenset(("mini_pekka", "boss_bandit", "goblin_demolisher"))

# The deep search: (fights, candidates kept) for each step, then the check on fights nobody was picked on.
STEPS, BEAM = ((8, 40), (24, 12), (64, 3)), 3
DEEP_SURE, DEEP_GAIN, DRAG_COST = 600, .03, .01
SWING = .03                     # A health point of the result against a whole win, for ranking only.
_CLOSED = object()
_ENGINE = _CLOSED


def engine():
    """The fast engine, started at the first call, or None."""
    global _ENGINE
    if _ENGINE is _CLOSED:
        from mt_fast_fight import FastFight, THREADS
        _ENGINE = FastFight.open(threads=int(os.environ.get("MT_FAST_FIGHT_THREADS", THREADS)))
    return _ENGINE


def usual_row(troop_id, row) -> bool:
    """Whether this troop may be put into this row (0 is the front)."""
    return troop_id in ROAMERS or (row >= 2) == (get_troop_sim_spec(troop_id).range > 1)


def _quit() -> None:
    global _ENGINE
    _ENGINE = None


def _halving(fast, options, enemy, modifier, sides, seed, steps):
    """The strongest of ``options``: a few fights for all, more for those that do well."""
    total, done, live = [0.] * len(options), 0, list(range(len(options)))
    for n, keep in steps:
        win, swing = fast.results([options[i][0] for i in live], enemy, modifier, sides, seed + done, n)
        for i, w, d in zip(live, win, swing):
            total[i] += n * (w + SWING * d)
        done += n
        live = sorted(live, key=lambda i: -total[i])[:keep]
    return [options[i] for i in live]


def _surest(fast, team, options, enemy, modifier, sides, seed, min_gain):
    """The option that beats ``team`` by ``min_gain``, and by a little more for every further drag."""
    if not options:
        return None
    win, _ = fast.results([team, *(o[0] for o in options)], enemy, modifier, sides, seed, DEEP_SURE)
    gain, i = max((w - win[0] - DRAG_COST * (o[2] - 1), -i) for i, (w, o) in enumerate(zip(win[1:], options)))
    return (options[-i], win[1 - i] - win[0]) if gain >= min_gain else None


def _deep_formation(fast, team, movable, fixed, enemy, modifier, sides, tiles, moves, seed, min_gain):
    beam, pool, seen = [(team, [], 0)], [], {tuple(u.coord for u in team)}
    for depth in range(moves):
        options = []
        for board, drags, _ in beam:
            at = {board[i].coord: i for i in movable}
            for i in movable:
                a = board[i].coord
                for b in CELLS:
                    j = at.get(b)
                    if b == a or b in fixed or j is not None and b < a:
                        continue        # Swapping two units is one drag, whoever is taken.
                    if not usual_row(board[i].troop_id, b[0]) or j is not None and not usual_row(board[j].troop_id, a[0]):
                        continue
                    new = list(board)
                    if j is not None:
                        new[j] = replace(board[j], coord=a, tile=tiles.get(a))
                    new[i] = replace(board[i], coord=b, tile=tiles.get(b))
                    key = tuple(u.coord for u in new)
                    if key not in seen:
                        seen.add(key)
                        options.append((new, drags + [(HexCoord(*a), HexCoord(*b))], depth + 1))
        if not options:
            break
        beam = _halving(fast, options, enemy, modifier, sides, seed + 7919 * depth, STEPS)[:BEAM]
        pool += beam
    return _surest(fast, team, pool, enemy, modifier, sides, seed + 100_000, min_gain)


def chance(team, enemy, modifier, sides, seed, n):
    total = 0.
    for k in range(n):
        d = fight(team, enemy, seed=seed + k, modifier=modifier or None, context=sides).hp_delta
        total += 1. if d > 0 else .5 if d == 0 else 0.
    return total / n


def _best(team, options, enemy, modifier, sides, seed, min_gain):
    """The option that beats ``team`` by ``min_gain`` on fights it was not picked on."""
    if not options:
        return None
    ranked = sorted(((chance(t, enemy, modifier, sides, seed, QUICK), -i) for i, (t, _) in enumerate(options)),
                    reverse=True)[:FINALISTS]
    now = chance(team, enemy, modifier, sides, seed + 1000, SURE)
    if now > 1. - min_gain:
        return None
    value, i = max((chance(options[-i][0], enemy, modifier, sides, seed + 1000, SURE), i) for _, i in ranked)
    return (options[-i], value - now) if value >= now + min_gain else None


def better_carrier(team, enemy, modifier=None, sides=(Side(), Side()), *, seed=7717, min_gain=None, fast=None):
    """(from cell, to cell, gain) when another unit should hold the dagger."""
    holder = next((u for u in team if "dagger" in u.items), None)
    if holder is None:
        return None
    bare = [replace(u, items=()) if u is holder else u for u in team]
    options = [([replace(v, items=("dagger",)) if v.coord == u.coord else v for v in bare], u.coord)
               for u in team if u is not holder and not u.items and not u.is_building and u.troop_id in TROOPS]
    if fast is not None and options:
        try:
            best = _halving(fast, [(*o, 1) for o in options], enemy, modifier, sides, seed, ((40, 3),))
            found = _surest(fast, list(team), best, enemy, modifier, sides, seed + 50_000,
                            DEEP_GAIN if min_gain is None else min_gain)
            return found and (holder.coord, found[0][1], found[1])
        except RuntimeError:
            _quit()
    found = _best(list(team), options, enemy, modifier, sides, seed, MIN_GAIN if min_gain is None else min_gain)
    return found and (holder.coord, found[0][1], found[1])


def better_formation(team, enemy, modifier=None, sides=(Side(), Side()), *, tiles=None, moves=2, seed=7717,
                     min_gain=None, fast=None):
    """(list of drags, gain) for a stronger formation. A drag onto a unit swaps the two."""
    tiles, rng = tiles or {}, random.Random(seed)
    movable = [i for i, u in enumerate(team) if not u.is_building and u.troop_id in TROOPS]
    fixed = {u.coord for i, u in enumerate(team) if i not in movable}
    if not movable:
        return None
    if fast is not None:
        try:
            found = _deep_formation(fast, list(team), movable, fixed, enemy, modifier, sides, tiles, moves, seed,
                                    DEEP_GAIN if min_gain is None else min_gain)
            return found and (found[0][1], found[1])
        except RuntimeError:
            _quit()
            moves = min(moves, 2)
    options, seen = [], {tuple(u.coord for u in team)}
    for _ in range(CANDIDATES * 3):
        if len(options) == CANDIDATES:
            break
        board, drags = list(team), []
        for _ in range(rng.randint(1, moves)):
            i = rng.choice(movable)
            a, b = board[i].coord, rng.choice(CELLS)
            if b in fixed or a == b:
                continue
            j = next((j for j in movable if board[j].coord == b), None)
            if not usual_row(board[i].troop_id, b[0]) or j is not None and not usual_row(board[j].troop_id, a[0]):
                continue
            if j is not None:
                board[j] = replace(board[j], coord=a, tile=tiles.get(a))
            board[i] = replace(board[i], coord=b, tile=tiles.get(b))
            drags.append((HexCoord(*a), HexCoord(*b)))
        key = tuple(u.coord for u in board)
        if key not in seen:
            seen.add(key)
            options.append((board, drags))
    found = _best(list(team), options, enemy, modifier, sides, seed, MIN_GAIN if min_gain is None else min_gain)
    return found and (found[0][1], found[1])
