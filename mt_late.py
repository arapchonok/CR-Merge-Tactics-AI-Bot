"""Lightweight late-game features shared by formation search and offline experiments."""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import json
import math
import os
from pathlib import Path

from mt_data import TROOPS

FEATURES = ("carry_center", "cover", "nearby", "same_lane", "threat", "dive",
            "aligned_front", "spread", "edge_cover", "weak_neighbor", "power_center", "tile")


def carry_of(units):
    return max((u for u in units if u.troop_id in TROOPS and not u.is_building),
               key=lambda u: ("dagger" in u.items, u.stars, TROOPS[u.troop_id].base_power),
               default=None)


def move(team, src, dst, tiles):
    swap = {src: dst, dst: src}
    return tuple(replace(u, coord=swap[u.coord], tile=tiles.get(swap[u.coord]))
                 if u.coord in swap else u for u in team)


def features(team, enemy):
    """Fixed-size relative features. Both teams use their own front row as row zero."""
    carry = carry_of(team)
    if carry is None:
        return (0.,) * len(FEATURES)
    r, c = carry.coord
    allies = [u for u in team if u is not carry]
    nearby = [u for u in allies if max(abs(u.coord[1]-c), abs(u.coord[0]-r)) == 1]
    cover = sum(u.stars for u in allies if u.coord[0] < r and abs(u.coord[1]-c) <= 1)
    threat = dive = same = front = 0.
    for u in enemy:
        if u.troop_id not in TROOPS:
            continue
        row, col = u.coord
        power = u.stars + bool(u.items)
        dx = abs(c-col)
        same += power * (dx == 0)
        threat += power / (1 + dx + row + r)
        dive += power * (TROOPS[u.troop_id].position_role == "flank_assassin") / (1 + dx)
        front += power * (row <= 1 and dx <= 1)
    return (2-abs(c-2), cover, len(nearby), same, threat, dive, front,
            sum(abs(u.coord[1]-c) for u in allies), int(c in (0, 4))*cover,
            sum(u.stars < carry.stars for u in nearby),
            sum(u.stars * (2-abs(u.coord[1]-2)) for u in team), int(bool(carry.tile)))


@lru_cache(maxsize=1)
def _load(path):
    if not path:
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    w = tuple(float(v) for v in data["weights"])
    if (tuple(data["features"]) != FEATURES or len(w) != len(FEATURES)
            or not all(math.isfinite(x) for x in w)):
        raise ValueError("Invalid formation ranker")
    return w


def experimental_weights():
    # Deliberately opt-in. The learned score may only shortlist extra legal moves.
    return _load(os.environ.get("MT_LATE_RANKER"))


def change_features(age, rnd, weak, unknown):
    return (1., min(30., max(0., age))/15., min(4, max(0, rnd-5))/2., weak/4., unknown/2.)


def change_odds(weights, age, rnd, weak, unknown):
    x = change_features(age, rnd, weak, unknown)
    return tuple(min(.85, max(.0, sum(a*b for a,b in zip(w,x)))) for w in weights)


@lru_cache(maxsize=1)
def _load_changes(path):
    if not path:
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    w = data["weights"]
    if len(w) != 2 or any(len(row) != 5 or not all(math.isfinite(x) for x in row) for row in w):
        raise ValueError("Invalid scout model")
    return w


def experimental_changes():
    return _load_changes(os.environ.get("MT_LATE_SCOUT"))


def retrieve_id(x, vectors, ids, sessions):
    """Only backfill an unread crop supported by two different recording sessions."""
    if len(ids) < 2:
        return None
    sim = vectors @ x
    best = int(sim.argmax())
    tid = ids[best]
    if sim[best] < .68 or sim[ids != tid].max(initial=-1.) > sim[best] - .07:
        return None
    if sim[(ids == tid) & (sessions != sessions[best])].max(initial=-1.) < .60:
        return None
    return str(tid)
