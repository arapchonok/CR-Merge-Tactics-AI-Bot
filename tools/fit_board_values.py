"""Learn what each troop, star level and trait tier is worth in a fight.

    python -B -m tools.fit_board_values fights  [--n 150000] [--workers 8]   # simulate fights
    python -B -m tools.fit_board_values fit                                  # -> assets/board_values_s12.json
    python -B -m tools.fit_board_values game                                 # -> runs/planner/game.json (for tools/planner)
    python -B -m tools.fit_board_values check                                # recorded rounds: old against learned

Half of the fights use boards recorded in development sessions, half random boards of the same
round, so rare troops are covered as well. The fit is a logistic regression on the difference of
two boards, so a value is a win logit. Check sessions are used only by `check`.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from mt_combat import Side
from mt_data import ITEMS, TRAITS, TROOPS, get_item, is_board_modifier
from mt_field_env import load_field, split_sessions
from mt_sim import SimUnit, simulate_round

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "runs" / "planner"
VALUES = ROOT / "assets" / "board_values_s12.json"
BOARDS = ROOT / "runs" / "field" / "boards.jsonl"
NAMES = tuple(TROOPS)
FEATURES = ([f"{t}*{s}" for t in NAMES for s in (1, 2, 3, 4)]
            + [f"{r}>={n}" for r in TRAITS for n in TRAITS[r].thresholds]
            + ["front", "damage", "no_front", "dagger", "item", "count"])
INDEX = {f: i for i, f in enumerate(FEATURES)}
STARS = {1: (8, 2, 0, 0), 2: (6, 4, .2, 0), 3: (5, 5, 1, 0), 4: (4, 6, 2, .05), 5: (3, 6, 3, .2),
         6: (2, 6, 4, .5), 7: (1, 5, 6, 1), 8: (1, 4, 7, 2)}
MARGINS = (-3, -1.5, -.5, .5)
# Win-logit shift of a live round beyond the two boards (development sessions, 513 rounds):
# card levels, rulers and placement. Rounds 1-2, 3-4 and 5+.
LIVE_SHIFT = [0, -.3, -.3, -.4, -.4, -1.0, -1.28, -1.28, -1.28]


def is_front(t):
    return TROOPS[t].position_role in ("front_tank", "front_bruiser")


def features(board) -> np.ndarray:
    """board: rows of (row, col, troop, stars, item)."""
    v, traits, seen = Counter(), Counter(), set()
    for _, _, t, s, item in board:
        v[f"{t}*{s}"] += 1
        own = set(TROOPS[t].traits)
        if t not in seen:
            seen.add(t)
            traits.update(own)
        if item:
            spec = get_item(item)
            if spec.kind == "emblem":
                if spec.granted_trait in TRAITS and spec.granted_trait not in own:
                    traits[spec.granted_trait] += 1
            else:
                v["dagger" if item == "dagger" else "item"] += 1
    for r in TRAITS:
        for n in TRAITS[r].thresholds:
            v[f"{r}>={n}"] += traits[r] >= n
    front = sum(is_front(t) for _, _, t, _, _ in board)
    v["front"] = front > 0
    v["damage"] = any(TROOPS[t].position_role in ("back_carry", "flank_assassin") for _, _, t, _, _ in board)
    v["no_front"] = len(board) >= 3 and not front
    v["count"] = len(board)
    x = np.zeros(len(FEATURES), np.float32)
    for k, n in v.items():
        x[INDEX[k]] = n
    return x


def random_board(rng, rnd):
    n = min(6, rnd + 1) + (rnd >= 5 and rng.random() < .15)
    free = {True: [(r, c) for r in (0, 1) for c in range(5)], False: [(r, c) for r in (2, 3) for c in range(5)]}
    out = []
    for t in rng.sample(NAMES, n):
        cell = rng.choice(free[is_front(t)])
        free[is_front(t)].remove(cell)
        out.append((*cell, t, rng.choices((1, 2, 3, 4), STARS[rnd])[0], None))
    if rng.random() < .5:
        i = rng.randrange(n)
        gear = [x for x in ITEMS if x != "unknown_item" and ITEMS[x].kind != "emblem"]
        out[i] = (*out[i][:4], "dagger" if rng.random() < .6 else rng.choice(gear))
    return out


def recorded(raw):
    """A board of `tools.field_boards`, or None when a unit is unread."""
    out = []
    for k, u in raw.items():
        t = u.get("troop_id")
        if t in TROOPS:
            item = u.get("item_id")
            out.append((*map(int, k.split(",")), t, u.get("stars") or 1,
                        item if item in ITEMS else "unknown_item" if u.get("has_item") else None))
        elif t in (None, "unknown"):
            return None
    return out or None


def rounds():
    return [json.loads(x) for x in BOARDS.open(encoding="utf8")]


def fight(job):
    a, b, seed = job
    side = lambda board: [SimUnit(t, s, (r, c), items=(i,) if i else (), is_building=False) for r, c, t, s, i in board]
    return simulate_round(side(a), side(b), seed=seed, context=(Side(), Side())).hp_delta


def make_fights(n, workers, seed=7):
    dev, _ = split_sessions()
    rng = random.Random(seed)
    pool = {r: [] for r in range(1, 9)}
    for x in load_field()["rows"]:
        if x["session"] in dev:
            pool[min(8, x["round"])].append([tuple(u) for u in x["board"] if not is_board_modifier(u[2])])
    for x in rounds():
        board = recorded(x["our_board"]) if x["session"] in dev else None
        if board:
            pool[min(8, x["round"])].append(board)
    jobs = []
    for _ in range(n):
        r = rng.randint(1, 8)
        a, b = (rng.choice(pool[r]) if rng.random() < .5 else random_board(rng, r) for _ in range(2))
        jobs.append((a, b, rng.randrange(1 << 30)))
    WORK.mkdir(parents=True, exist_ok=True)
    with cf.ProcessPoolExecutor(workers) as ex, (WORK / "fights.jsonl").open("w") as f:
        for (a, b, _), d in zip(jobs, ex.map(fight, jobs, chunksize=500)):
            f.write(json.dumps([a, b, d]) + "\n")
    print(n, "fights")


def load_fights():
    return [json.loads(x) for x in (WORK / "fights.jsonl").open()]


def auc(score, won):
    order = np.argsort(score)
    rank = np.empty(len(score))
    rank[order] = np.arange(1, len(score) + 1)
    p = won == 1
    return (rank[p].sum() - p.sum() * (p.sum() + 1) / 2) / max(1, p.sum() * (~p).sum())


def fit(steps=6000, batch=2048, rate=.02, ridge=1e-4):
    from mt_brain import STAR_MULTIPLIERS
    rows = [x for x in load_fights() if x[2]]
    cache: dict[str, np.ndarray] = {}

    def get(board):
        key = json.dumps(board)
        if key not in cache:
            cache[key] = features(board)
        return cache[key]

    x = np.stack([get(a) - get(b) for a, b, _ in rows])
    y = np.array([d > 0 for *_, d in rows], np.float32)
    cut = int(len(y) * .9)
    w = np.zeros(len(FEATURES), np.float32)
    for t in NAMES:
        for s in (1, 2, 3, 4):
            w[INDEX[f"{t}*{s}"]] = .02 * TROOPS[t].base_power * STAR_MULTIPLIERS[s]
    m, v = np.zeros_like(w), np.zeros_like(w)
    rng = np.random.default_rng(0)
    for k in range(steps):
        i = rng.integers(0, cut, batch)
        g = x[i].T @ (1 / (1 + np.exp(-(x[i] @ w))) - y[i]) / batch + ridge * w
        m, v = .9 * m + .1 * g, .999 * v + .001 * g * g
        w -= rate * (1 - k / steps) * (m / (1 - .9 ** (k + 1))) / (np.sqrt(v / (1 - .999 ** (k + 1))) + 1e-8)
    print(len(y), "fights, held-out AUC", round(auc(x[cut:] @ w, y[cut:]), 3))
    units, traits = {}, {}
    for t in NAMES:
        row = [float(w[INDEX[f"{t}*{s}"]] + w[INDEX["count"]]) for s in (1, 2, 3, 4)]
        for i in (1, 2, 3):
            row[i] = max(row[i], row[i - 1] + .05)
        units[t] = [round(max(.02, z), 3) for z in row]
    for r, spec in TRAITS.items():
        step = [max(0., float(w[INDEX[f"{r}>={n}"]])) for n in spec.thresholds]
        step[2] = max(step[2], step[1])            # six-unit traits hardly occur in the sample
        traits[r] = [round(sum(step[:i + 1]), 3) for i in range(3)]
    VALUES.write_text(json.dumps(dict(
        note="Win logit per unit and per active trait tier (tools/fit_board_values.py).",
        units=units, traits=traits,
        extra={k: round(float(w[INDEX[k]]), 3) for k in ("front", "dagger", "item")},
        weights={f: round(float(z), 4) for f, z in zip(FEATURES, w)}), indent=1) + "\n", encoding="utf8", newline="\n")


def weights():
    raw = json.loads(VALUES.read_text(encoding="utf8"))["weights"]
    return np.array([raw[f] for f in FEATURES], np.float32)


def export_game():
    from mt_brain import TRAIT_ORDER
    raw, w = json.loads(VALUES.read_text(encoding="utf8")), weights()
    dev, _ = split_sessions()
    order = list(TRAIT_ORDER)
    rivals = [[] for _ in range(9)]
    for x in load_field()["rows"]:
        if x["session"] in dev:
            board = [tuple(u) for u in x["board"] if not is_board_modifier(u[2])]
            held = Counter()
            for _, _, t, s, _ in board:
                held[NAMES.index(t)] += 2 ** (s - 1)
            rivals[min(8, x["round"])].append(dict(p=x["power"], l=float(features(board) @ w),
                                                   held=[list(k) for k in held.items()]))
    for rows in rivals:
        rows.sort(key=lambda x: x["p"])
    damage = np.full((8, 5, 9), 1e-6)
    for a, b, d in load_fights():
        if d > 0:
            a, b, d = b, a, -d
        if d:
            k = int(np.searchsorted(MARGINS, float((features(a) - features(b)) @ w)))
            damage[min(7, len(a), len(b)), k, min(8, -d)] += 1
    for n in range(8):
        for k in range(5):
            if damage[n, k].sum() < 25:
                damage[n, k] = damage[n - 1 if n == 7 else n + 1, k]
    damage /= damage.sum(-1, keepdims=True)
    tier = lambda r, n: max([0.] + [v for th, v in zip(TRAITS[r].thresholds, raw["traits"][r]) if n >= th])
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "game.json").write_text(json.dumps(dict(
        names=NAMES, cost=[TROOPS[t].cost for t in NAMES], locked=[bool(TROOPS[t].quest_unlock) for t in NAMES],
        traits=[[order.index(r) for r in TROOPS[t].traits if r in order] for t in NAMES],
        unit=[raw["units"][t] for t in NAMES], front=[is_front(t) for t in NAMES],
        trait=[[tier(r, n) for n in range(13)] for r in order], trait_names=order,
        front_bonus=raw["extra"]["front"], dagger=raw["extra"]["dagger"], item=raw["extra"]["item"],
        shift=LIVE_SHIFT, opp=rivals, damage=damage.tolist())), encoding="utf8")
    print({r: len(x) for r, x in enumerate(rivals) if x})


def result_of(x):
    if x["source"] == "verified" and x["result"] in ("win", "loss"):
        return x["result"] == "win"
    if x["round"] == x["last_round"] and (x["place"] or 1) > 1:
        return False
    if x["hp_before"] is not None and x["hp_after"] is not None:
        return x["hp_after"] >= x["hp_before"]
    return None


def check():
    from contracts import HexCoord, OwnedUnit
    from mt_brain import RoyaleKingBrain, use_board_values
    use_board_values(False)
    brain, w = RoyaleKingBrain(load_default_nnue=False), weights()
    old = lambda b: brain.evaluate_board({HexCoord(r, c): OwnedUnit(t, s, i) for r, c, t, s, i in b},
                                         ruler="dagger_duchess")
    _, held_out = split_sessions()
    rows = []
    for x in rounds():
        a, b, won = recorded(x["our_board"]), recorded(x["enemy_board"]), result_of(x)
        if a and b and won is not None:
            rows.append((x["session"] in held_out, old(a) - old(b), float((features(a) - features(b)) @ w), won))
    z = np.array(rows, float)
    for name, part in (("development", z[z[:, 0] == 0]), ("check", z[z[:, 0] == 1])):
        print(f"{name}: {len(part)} live rounds, AUC hand-written {auc(part[:, 1], part[:, 3]):.3f}, "
              f"learned {auc(part[:, 2], part[:, 3]):.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("fights", "fit", "game", "check"))
    ap.add_argument("--n", type=int, default=150_000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if a.step == "fights":
        make_fights(a.n, a.workers)
    else:
        {"fit": fit, "game": export_game, "check": check}[a.step]()


if __name__ == "__main__":
    main()
