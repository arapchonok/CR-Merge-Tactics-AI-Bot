"""Whole-match purchase planner for the Dagger Duchess.

`tools/planner` (Go) plays an abstract match against recorded rivals and learns the expected
trophies of the state left after each purchase. This module rebuilds that state from the screen
and compares every legal purchase, its funding sales and stopping. The network ignores hexes:
placement, items and scouting stay in `mt_brain`.
"""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Collection

import numpy as np

from contracts import BENCH_SIZE, HexCoord, MatchShadowState, ScreenObservation
from mt_actions import EMERGENCY_HIGH_STAR_SALE, board_sale_evidence, emergency_sale_evidence, sell_evidence
from mt_data import TROOPS, _normalize_id, get_item, is_board_modifier

ASSET = Path(__file__).with_name("assets") / "planner_s12.npz"
ROUNDS = 11
BUY_SECONDS, SELL_SECONDS, RESERVE_SECONDS = .7, .85, 5.0
ITEM_SECONDS = 1.6           # An item comes off before the sale and goes to another unit later.
HIDDEN = "hidden card"       # Mystery Shop: the right-most troop costs 3 and lies face down.
HIDDEN_SLOT, HIDDEN_COST = 2, 3


@dataclass(frozen=True)
class Sale:
    troop: int
    level: int                 # stars - 1
    bench_slot: int | None     # None: sold straight from the board
    hex: HexCoord | None = None
    item: str | None = None    # comes off first
    seconds: float = SELL_SECONDS


@dataclass(frozen=True)
class Decision:
    slot: int | None           # shop slot, None stops
    sales: tuple[Sale, ...]
    value: float
    stop_value: float
    names: tuple[str, ...] = ()
    look: dict | None = None   # the lookahead: value, rounds played, ms, and the network's own choice when it differs


@dataclass(frozen=True)
class After:
    """What a purchase of `troop` with level + 1 stars leaves."""
    troop: int
    level: int
    roster: tuple[int, ...]
    elixir: int
    charges: int
    merged: int                # merges of this round
    time: float


@lru_cache(maxsize=64)
def _choices(n: int, k: int):
    rows = np.zeros((len(list(itertools.combinations(range(n), k))), n), np.float32)
    for i, c in enumerate(itertools.combinations(range(n), k)):
        rows[i, list(c)] = 1
    return rows


class Planner:
    def __init__(self, path: Path = ASSET):
        with np.load(path, allow_pickle=False) as z:
            self.A, self.B, self.C, self.D = z["A"], z["B"], z["C"], float(z["D"])
            meta = json.loads(str(z["meta"]))
        self.names = tuple(meta["names"])
        self.index = {t: i for i, t in enumerate(self.names)}
        self.nt = len(self.names)
        self.cost = tuple(meta["cost"])
        if any(TROOPS[t].cost != c for t, c in zip(self.names, self.cost)):
            raise ValueError("planner was trained for other troop costs")
        self.unit = np.array(meta["unit"], np.float32)
        self.trait = np.array(meta["trait"], np.float32)
        self.front_bonus = float(meta["front_bonus"])
        self.item = float(meta["item"])
        self.member = np.zeros((self.nt, len(self.trait)), np.float32)
        for t, rows in enumerate(meta["traits"]):
            for x in rows:
                self.member[t, x] = 1
        self.front = np.array(meta["front"], np.float32)
        self.spear = self.index["spear_goblin"]
        # Input layout, the same as in tools/planner/main.go.
        self.f_round = 1
        self.f_units = self.f_round + ROUNDS
        self.f_elixir = self.f_units + self.nt * 4
        self.f_time = self.f_elixir + 24
        self.f_hp = self.f_time + 10
        self.f_rival = self.f_hp + 11
        self.f_shop = self.f_rival + 33
        self.f_fast = self.f_shop + self.nt
        self.f_misc = self.f_fast + 5
        self.f_l = self.f_misc + 8
        self.f_space = self.f_l + 48
        if self.A.shape[0] != self.f_space + 13:
            raise ValueError("planner input layout changed")
        self.team = lru_cache(maxsize=50000)(self._team)

    # -- rules ----------------------------------------------------------------------------
    def refund(self, t: int, level: int) -> int:
        return max(1, (self.cost[t] << level) - 1) + ((1 << level) if t == self.spear else 0)

    @staticmethod
    def add(roster: tuple[int, ...], t: int, level: int = 0) -> tuple[tuple[int, ...], int]:
        """Add a unit. Bit s of a roster entry is one unit with s+1 stars; equal units merge."""
        m, merges = roster[t], 0
        while level < 3 and m >> level & 1:
            m &= ~(1 << level)
            level += 1
            merges += 1
        return roster[:t] + (m | 1 << level,) + roster[t + 1:], merges

    @staticmethod
    def remove(roster, t, level):
        return roster[:t] + (roster[t] & ~(1 << level),) + roster[t + 1:]

    def _team(self, roster: tuple[int, ...], cap: int) -> tuple[float, tuple[int, ...]]:
        """Strongest legal team: win logit and its troops (each at its highest star)."""
        own = [t for t in range(self.nt) if roster[t]]
        if not own:
            return 0., ()
        values = np.array([self.unit[t, roster[t].bit_length() - 1] for t in own], np.float32)
        pick = _choices(len(own), min(cap, len(own)))
        counts = (pick @ self.member[own]).astype(np.intp)
        score = (pick @ values + self.trait[np.arange(len(self.trait)), counts].sum(1)
                 + self.front_bonus * (pick @ self.front[own] > 0))
        i = int(score.argmax())
        return float(score[i]), tuple(t for t, x in zip(own, pick[i]) if x)

    def strength(self, units) -> float:
        """Win logit of a given team of (troop, level) pairs."""
        units = list(units)
        best: dict[int, int] = {}
        for t, level in units:
            best[t] = max(level, best.get(t, 0))
        own = list(best)
        if not own:
            return 0.
        counts = self.member[own].sum(0).astype(np.intp)
        return float(sum(self.unit[t, k] for t, k in best.items())
                     + self.trait[np.arange(len(self.trait)), counts].sum()
                     + self.front_bonus * bool(self.front[own].any()))

    # -- network --------------------------------------------------------------------------
    def _row(self, x, roster, s, *, elixir, time=None, shop=()):
        def ramp(base, n, v):
            v = min(max(v, 0.), n - 1.)
            i = min(int(v), n - 2)
            x[base + i] += 1 - (v - i)
            x[base + i + 1] += v - i
        if time is None:
            x[0] = 1
            for t in shop:
                x[self.f_shop + t] = 1
        else:
            ramp(self.f_time, 10, time / 5)
        x[self.f_round + min(max(s["round"], 1), ROUNDS) - 1] = 1
        for t, m in enumerate(roster):
            for k in range(4):
                if m >> k & 1:
                    x[self.f_units + t * 4 + k] = 1
        x[self.f_elixir + min(max(elixir, 0), 23)] = 1
        x[self.f_hp + min(max(s["hp"], 0), 10)] = 1
        for i, h in enumerate(s["rivals"]):
            x[self.f_rival + i * 11 + min(max(h, 0), 10)] = 1
        x[self.f_fast + min(s["fast"], 4)] = 1
        x[self.f_misc] = max(0, s["extra"])
        x[self.f_misc + 1] = s["steady"] / 5
        x[self.f_misc + 2] = s["charges"] / 10
        x[self.f_misc + 3] = s["bonus"]
        now = later = self.team(roster, s["cap"])[0]
        x[self.f_misc + 4] = now / 10
        ramp(self.f_l, 24, now)
        if s["cap"] < 6:
            later = self.team(roster, s["cap"] + 1)[0]
            x[self.f_misc + 5] = later / 10
        ramp(self.f_l + 24, 24, later)
        x[self.f_space + min(sum(m.bit_count() for m in roster) + s.get("opaque", 0), 12)] = 1

    def values(self, rows: np.ndarray) -> np.ndarray:
        return np.maximum(rows @ self.A + self.B, 0) @ self.C + self.D

    # -- the screen -----------------------------------------------------------------------
    @staticmethod
    def _helps(item: str | None) -> bool:
        """Equipment from a quest. The network takes the dagger for granted."""
        return bool(item) and get_item(item).kind != "emblem" and item != "dagger"

    def read(self, obs: ScreenObservation, state: MatchShadowState, cap: int):
        """Roster, unit locations and context.

        A unit without a known name, or a second copy that should have merged, is opaque: it
        takes a place on the board or bench and is never sold, replaced or counted in the team."""
        roster = (0,) * self.nt
        where: dict[tuple[int, int], tuple] = {}
        items, opaque_board, opaque_bench = 0, 0, 0
        units = [(u, None, h) for h, u in state.board.items() if not is_board_modifier(u.troop_id)]
        units += [(u, i, None) for i, u in enumerate(state.bench) if u and not is_board_modifier(u.troop_id)]
        dummy = any(u.troop_id == "trait_dummy" for u in state.board.values())
        for u, slot, hexagon in units:
            t = self.index.get(_normalize_id(u.troop_id))
            level = min(max(int(u.stars or 1), 1), 4) - 1
            if t is None or roster[t] >> level & 1:
                opaque_board += slot is None
                opaque_bench += slot is not None
                continue
            roster = roster[:t] + (roster[t] | 1 << level,) + roster[t + 1:]
            where[t, level] = (u, slot, hexagon)
            items += self._helps(u.item_id)
        items += self._helps(state.inventory_item_id)       # goes to a unit after the shopping
        rnd = int(obs.round_number or state.round_number or 1)
        hp = obs.player_hp if obs.player_hp is not None else state.player_hp
        rivals = [10 if o.hp is None else o.hp if o.alive else 0 for o in obs.opponents if not o.is_self]
        rivals = sorted((rivals + [10] * 3)[:3], reverse=True)
        return roster, where, dict(
            round=rnd, hp=int(hp or 0), rivals=rivals, fast=int(state.fast_wins or 0),
            cap=max(1, cap - opaque_board), opaque_board=opaque_board, opaque=opaque_board + opaque_bench,
            extra=cap - min(6, rnd + 1), steady=int(state.steady_income_rounds or 0),
            charges=int(state.merge_elixir_charges or 0), bonus=self.item * items + (.4 if dummy else 0))

    @staticmethod
    def sale_seconds(unit, level: int, fielded: bool, wide: bool) -> float | None:
        """Time that the bot needs to sell a unit, None for one that it always keeps."""
        if unit.item_id:
            loose = wide and fielded and get_item(unit.item_id).kind == "equipment"
            return SELL_SECONDS + ITEM_SECONDS if loose else None
        return None if fielded and level > (2 if wide else 1) else SELL_SECONDS

    def decide(self, obs: ScreenObservation, state: MatchShadowState, cap: int, modifier: str = "",
               blocked: Collection = (), look=None, wide: bool = False) -> Decision:
        """Best purchase now, or a decision with slot None to keep the elixir.

        `blocked` holds the bench slots and hexes whose sale the game has just refused.
        `look` (mt_lookahead) plays the purchases on that the network likes best and chooses among them.
        `wide`: fielded units with three stars or with equipment may be sold as well."""
        if obs.elixir is None:
            return Decision(None, (), 0., 0.)     # unread for a moment: buy nothing blindly
        roster, where, s = self.read(obs, state, cap)
        elixir = int(obs.elixir)
        time = 99. if obs.time_left is None else obs.time_left - RESERVE_SECONDS
        offers, cards, hidden = [], [], ()
        for o in obs.shop:
            t = self.index.get(_normalize_id(o.troop_id))
            if t is not None:
                offers.append(t)
                cards.append((o.slot, t, self.cost[t] if o.cost is None else int(o.cost), o.affordable))
            elif modifier == "mystery_shop" and o.slot == HIDDEN_SLOT and o.cost == HIDDEN_COST and offers:
                cards.append((o.slot, None, HIDDEN_COST, o.affordable))
                hidden = self._hidden_troops(state, offers)
        free_bench = sum(u is None for u in state.bench)
        n_units = sum(m.bit_count() for m in roster) + s["opaque"]

        held = {(t, level): (u, self.sale_seconds(u, level, slot is None, wide))
                for (t, level), (u, slot, _) in where.items()}

        def sale(key):
            (t, level), (u, slot, hexagon), seconds = key, where[key], held[key][1]
            if seconds is None or (hexagon if slot is None else slot) in blocked:
                return None
            if slot is None:
                ok = board_sale_evidence(state, obs, hexagon, EMERGENCY_HIGH_STAR_SALE, bool(u.item_id))
            else:
                ok = (sell_evidence(state, obs, slot) if level < 2 else
                      emergency_sale_evidence(state, obs, slot, EMERGENCY_HIGH_STAR_SALE))
            return Sale(t, level, slot, hexagon, u.item_id, seconds) if ok else None

        def refund(x: Sale) -> int:
            gain = self.refund(x.troop, x.level)
            if modifier == "trade_training" and x.level == 1:
                gain += 2
            return gain

        sales = [x for x in map(sale, where) if x]
        free = modifier == "first_free" and state.first_free_available
        level = 1 if modifier == "first_choice" and state.first_choice_available else 0
        options: list[tuple[int, int | None, int, tuple[Sale, ...]]] = []
        for slot, t, cost, affordable in cards if time >= BUY_SECONDS else ():
            if t is not None and roster[t] == 15:
                continue
            cost = 0 if free else cost
            short = cost - elixir
            merges_now = t is not None and roster[t] >> level & 1
            full = not merges_now and (n_units >= cap + BENCH_SIZE or not free_bench)
            if short <= 0 and not full:
                if affordable or free:
                    options.append((slot, t, cost, ()))
                continue
            if time < BUY_SECONDS + SELL_SECONDS:
                continue
            pool = [x for x in sales if x.troop != t and not (full and x.bench_slot is None)
                    and time >= BUY_SECONDS + x.seconds]
            for i, x in enumerate(pool):
                if short <= refund(x):
                    options.append((slot, t, cost, (x,)))
                    continue
                options.extend((slot, t, cost, (x, y)) for y in pool[i + 1:]
                               if refund(y) < short <= refund(x) + refund(y) and not (x.item and y.item)
                               and time > BUY_SECONDS + x.seconds + y.seconds)
        # A hidden card is every troop it can be: its options take one row per troop and count as the mean.
        unseen = hidden or (None,)
        size = [len(unseen)] + [len(unseen) if t is None else 1 for _, t, _, _ in options]
        rows = np.zeros((sum(size), self.A.shape[0]), np.float32)
        todo = iter(rows)
        for u in unseen:
            self._row(next(todo), roster, s, elixir=elixir, shop=offers if u is None else [*offers, u])
        done = int(getattr(state, "merges_this_round", 0) or 0)
        after: list[list[After]] = []
        for slot, t, cost, sold in options:
            r, e, left = roster, elixir - cost, time - BUY_SECONDS
            for x in sold:
                r = self.remove(r, x.troop, x.level)
                e += refund(x)
                left -= x.seconds
            after.append([])
            for u in unseen if t is None else (t,):
                team, merges = self.add(r, u, level)
                extra = min(merges, s["charges"])
                gain = merges + extra
                if modifier == "merge_training":
                    gain += sum(range(done + 1, min(3, done + merges) + 1))
                x = After(u, level, team, e + gain, s["charges"] - extra, done + merges, left)
                after[-1].append(x)
                self._row(next(todo), team, dict(s, charges=x.charges), elixir=x.elixir, time=left)
        v = self.values(rows)
        if hidden:
            v = np.add.reduceat(v, np.cumsum([0, *size[:-1]])) / size
        i = int(v.argmax())
        seen = None
        if look is not None:
            near = [int(k) for k in np.argsort(-v[1:], kind="stable")[:look.keep] + 1 if v[i] - v[k] <= look.margin]
            seen = near and look.choose(self, state, s, cap, modifier, held, float(v[0]),
                                        [(options[k - 1][3], after[k - 1]) for k in near])
            if seen:
                best, glance = seen["best"], i
                i = near[best] if best >= 0 else 0
                seen = dict(value=seen["values"][best] if best >= 0 else float(v[0]), samples=max(seen["samples"]),
                            ms=round(1000 * seen["seconds"], 1), instead=None if i == glance else "stop" if glance == 0
                            else HIDDEN if options[glance - 1][1] is None else self.names[options[glance - 1][1]])
        # The network's errors are as large as the gaps between good purchases. Played on to the end of
        # the match, a third star was worth more than its favourite at every gap (docs/MATCH_PLANNER.md).
        stars = [k for k, (_, t, _, sold) in enumerate(options, 1) if t is not None and not sold
                 and self.add(roster, t, level)[0][t] >> 2 > roster[t] >> 2]
        if stars:
            i = max(stars, key=lambda k: v[k])
        if i == 0:
            return Decision(None, (), float(v[0]), float(v[0]), look=seen or None)
        slot, t, _, sold = options[i - 1]
        return Decision(slot, sold, float(v[i]), float(v[0]),
                        (HIDDEN if t is None else self.names[t], *(self.names[x.troop] for x in sold)), seen or None)

    def _hidden_troops(self, state: MatchShadowState, visible: Collection[int]) -> tuple[int, ...]:
        """What a hidden card can be: the shop shows three different troops of the pool."""
        return tuple(t for t, name in enumerate(self.names) if t not in visible
                     and (not TROOPS[name].quest_unlock or name in state.unlocked_quest_troops))

    def reward_values(self, obs: ScreenObservation, state: MatchShadowState, cap: int, rewards):
        """Value of the match after each quest reward. None when a reward is not recognised."""
        roster, _, s = self.read(obs, state, cap)
        elixir = int(obs.elixir or 0)
        rows, owner = [], []

        def push(i, r=roster, e=elixir, **change):
            row = np.zeros(self.A.shape[0], np.float32)
            self._row(row, r, dict(s, **change), elixir=e)
            rows.append(row)
            owner.append(i)

        def unit(i, t, level):
            r, merges = self.add(roster, t, level)
            if sum(m.bit_count() for m in r) + s["opaque"] > cap + BENCH_SIZE:
                push(i, e=elixir + self.refund(t, level))
            else:
                push(i, r, elixir + merges)

        for i, q in enumerate(rewards):
            tid = _normalize_id(q.granted_troop_id)
            if q.reward_id in ("merge_more", "merge_elixir"):
                push(i, charges=s["charges"] + 10)
            elif q.reward_id == "steady_income":
                push(i, steady=s["steady"] + 5)
            elif q.reward_id == "extra_elixir":
                push(i, e=elixir + q.granted_elixir)
            elif q.category == "team_size":
                push(i, cap=s["cap"] + 1, extra=s["extra"] + 1)
            elif q.reward_id == "trait_dummy" or q.category == "emblem":
                push(i, bonus=s["bonus"] + .4)
            elif tid in self.index:
                unit(i, self.index[tid], min(max(int(q.granted_stars or 1), 1), 4) - 1)
            elif q.reward_id in ("new_recruit", "random_recruit", "hidden_recruit"):
                level = ("new_recruit", "random_recruit", "hidden_recruit").index(q.reward_id)
                for t, name in enumerate(self.names):
                    if TROOPS[name].quest_unlock and name not in state.unlocked_quest_troops:
                        unit(i, t, level)
            elif q.category == "equipment":
                legendary = q.granted_item_id in ("legendary_shield", "legendary_lance", "legendary_axe", "dagger")
                push(i, bonus=s["bonus"] + (.8 if legendary else self.item))
        if set(owner) != set(range(len(rewards))):
            return None
        v = self.values(np.stack(rows))
        return [float(np.mean([x for x, k in zip(v, owner) if k == i])) for i in range(len(rewards))]


_CACHE: dict[Path, Planner | None] = {}


def load(path: Path = ASSET) -> Planner | None:
    """The trained planner, or None when its asset is missing or does not fit this version."""
    if path not in _CACHE:
        try:
            _CACHE[path] = Planner(path)
        except (OSError, ValueError, KeyError):
            _CACHE[path] = None
    return _CACHE[path]
