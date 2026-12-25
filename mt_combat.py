"""Event driven S12 reference model for rollouts, league and offline calibration.

Time is continuous. All random choices are local to the fight. Independent from
the cheap compiled approximation used for first-pass candidate generation.
"""
from __future__ import annotations

from mt_rules import card_level_scale

import heapq
import itertools
import json
import math
import os
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from mt_data import TROOPS
from mt_rules import REFERENCE, BUILDING_POOL_IDS, SIM_TO_REAL_TIME
from mt_sim import (DIST, NEIGHBORS, HEX_X, HEX_Y, player_to_global, opp_to_global,
                    player_jump_order, opponent_jump_order,
                    SimResult, TICKS_PER_SECOND)
from mt_sim_data import normalize_tile_id, normalize_modifier_id, get_troop_sim_spec


DEFAULT_PARAMS_PATH = Path(__file__).resolve().parent / "assets/combat_params_s12.json"
USE_CALIBRATED_PARAMS = True

DEFAULT_COMBAT_PARAMS: dict[str, Any] = {
    "hp_mult": 1.0,
    "damage_mult": 1.0,
    "hit_speed_mult": 1.0,
    "move_speed_mult": 1.0,
    "first_attack_delay": 0.2,
    "fixed_timer_mult": 1.0,
    "hit_threshold_scale": 1.0,
    "shield_mult": 1.0,
    "crit_chance": 0.15,
    "crit_mult": 1.5,
    "ability_damage_mult": 1.0,
    "start_jitter": 0.0,
    "tempo_jitter": 0.0,
    "retarget_delay": 0.0,
    "troop_hp_mult": {},
    "troop_damage_mult": {},
    "troop_hit_speed_mult": {},
    "troop_move_speed_mult": {},
}


@dataclass(frozen=True, slots=True)
class CombatParams:
    hp_mult: float = 1.0
    damage_mult: float = 1.0
    hit_speed_mult: float = 1.0
    move_speed_mult: float = 1.0
    first_attack_delay: float = 0.2
    fixed_timer_mult: float = 1.0
    hit_threshold_scale: float = 1.0
    shield_mult: float = 1.0
    crit_chance: float = 0.15
    crit_mult: float = 1.5
    ability_damage_mult: float = 1.0
    # Timing noise the deterministic engine lacks (fit to real outcomes, Dec 15): each unit's first
    # action is delayed by U(0, start_jitter) s and its hit interval scaled by exp(N(0, tempo_jitter)).
    start_jitter: float = 0.0
    tempo_jitter: float = 0.0
    # Wind-up when a unit swings at a new target: the first hit on it lands retarget_delay x its
    # hit interval later (0 = instant, the old engine).
    retarget_delay: float = 0.0
    # Ranged shots fly: the attack lands projectile_base + projectile_per_hex x distance s later and
    # is wasted if the target died meanwhile (overkill). 0/0 = instant hits, the old engine.
    projectile_base: float = 0.0
    projectile_per_hex: float = 0.0
    # A hit lands at the END of a hit interval: at the start of the fight, after a move and after an
    # ability a unit first winds up for windup x its interval (0 = hits at once, the old engine).
    windup: float = 0.0
    # Abilities are actions of their own and take ability_time x ABILITY_TIME seconds in which the unit
    # neither hits nor charges (0 = free, and the N-th hit itself is the special one, the old engine).
    ability_time: float = 0.0
    troop_hp_mult: Mapping[str, float] = field(default_factory=dict)
    troop_damage_mult: Mapping[str, float] = field(default_factory=dict)
    troop_hit_speed_mult: Mapping[str, float] = field(default_factory=dict)
    troop_move_speed_mult: Mapping[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hp_mult": self.hp_mult,
            "damage_mult": self.damage_mult,
            "hit_speed_mult": self.hit_speed_mult,
            "move_speed_mult": self.move_speed_mult,
            "first_attack_delay": self.first_attack_delay,
            "fixed_timer_mult": self.fixed_timer_mult,
            "hit_threshold_scale": self.hit_threshold_scale,
            "shield_mult": self.shield_mult,
            "crit_chance": self.crit_chance,
            "crit_mult": self.crit_mult,
            "ability_damage_mult": self.ability_damage_mult,
            "start_jitter": self.start_jitter,
            "tempo_jitter": self.tempo_jitter,
            "retarget_delay": self.retarget_delay,
            "projectile_base": self.projectile_base,
            "projectile_per_hex": self.projectile_per_hex,
            "windup": self.windup,
            "ability_time": self.ability_time,
            "troop_hp_mult": dict(self.troop_hp_mult),
            "troop_damage_mult": dict(self.troop_damage_mult),
            "troop_hit_speed_mult": dict(self.troop_hit_speed_mult),
            "troop_move_speed_mult": dict(self.troop_move_speed_mult),
        }


_IDENTITY_PARAMS = CombatParams()


def _clean_troop_mults(raw: Any) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, float] = {}
    for tid, val in raw.items():
        if not isinstance(tid, str) or not tid:
            continue
        fval = max(1e-4, float(val))
        if fval != 1.0:
            out[tid] = fval
    return out


def parse_combat_params(params: Mapping[str, Any] | CombatParams | None) -> CombatParams:
    if params is None:
        return _IDENTITY_PARAMS
    if isinstance(params, CombatParams):
        return params
    if not params:
        return _IDENTITY_PARAMS
    raw: Mapping[str, Any] = params["params"] if isinstance(params.get("params"), Mapping) else params
    if not raw:
        return _IDENTITY_PARAMS
    parsed = CombatParams(
        hp_mult=max(1e-4, float(raw.get("hp_mult", 1.0))),
        damage_mult=max(1e-4, float(raw.get("damage_mult", 1.0))),
        hit_speed_mult=max(1e-4, float(raw.get("hit_speed_mult", 1.0))),
        move_speed_mult=max(1e-4, float(raw.get("move_speed_mult", 1.0))),
        first_attack_delay=max(0.0, float(raw.get("first_attack_delay", 0.2))),
        fixed_timer_mult=max(1e-4, float(raw.get("fixed_timer_mult", 1.0))),
        hit_threshold_scale=max(1e-4, float(raw.get("hit_threshold_scale", 1.0))),
        shield_mult=max(0.0, float(raw.get("shield_mult", 1.0))),
        crit_chance=min(1.0, max(0.0, float(raw.get("crit_chance", 0.15)))),
        crit_mult=max(1e-4, float(raw.get("crit_mult", 1.5))),
        ability_damage_mult=max(0.0, float(raw.get("ability_damage_mult", 1.0))),
        start_jitter=max(0.0, float(raw.get("start_jitter", 0.0))),
        tempo_jitter=max(0.0, float(raw.get("tempo_jitter", 0.0))),
        retarget_delay=max(0.0, float(raw.get("retarget_delay", 0.0))),
        projectile_base=max(0.0, float(raw.get("projectile_base", 0.0))),
        projectile_per_hex=max(0.0, float(raw.get("projectile_per_hex", 0.0))),
        windup=max(0.0, float(raw.get("windup", 0.0))),
        ability_time=max(0.0, float(raw.get("ability_time", 0.0))),
        troop_hp_mult=_clean_troop_mults(raw.get("troop_hp_mult")),
        troop_damage_mult=_clean_troop_mults(raw.get("troop_damage_mult")),
        troop_hit_speed_mult=_clean_troop_mults(raw.get("troop_hit_speed_mult")),
        troop_move_speed_mult=_clean_troop_mults(raw.get("troop_move_speed_mult")),
    )
    if parsed == _IDENTITY_PARAMS:
        return _IDENTITY_PARAMS
    return parsed


def load_combat_params(
    path: str | Path | None = None,
    *,
    require_enabled: bool = False,
) -> dict[str, Any] | None:
    """Load calibrated combat parameters from JSON."""
    target = Path(path) if path is not None else DEFAULT_PARAMS_PATH
    if not target.is_file():
        return None
    payload = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return None
    if require_enabled and not bool(payload.get("enabled", False)):
        return None
    return parse_combat_params(payload).to_dict()


_DEFAULT_CALIBRATED_CACHE: CombatParams | None = None
_DEFAULT_CALIBRATED_LOADED: bool = False


def default_combat_params(*, refresh: bool = False) -> CombatParams:
    """Return active default combat params for ``fight(..., params=None)``.

    Uses ``assets/combat_params_s12.json`` when ``USE_CALIBRATED_PARAMS`` is True,
    ``MT_CALIBRATED_COMBAT`` env var is not ``"0"``, and the file has ``enabled: true``.
    Passing ``params={}`` to ``fight()`` or ``Combat()`` always selects nominal identity.
    """
    global _DEFAULT_CALIBRATED_CACHE, _DEFAULT_CALIBRATED_LOADED
    if not USE_CALIBRATED_PARAMS or os.environ.get("MT_CALIBRATED_COMBAT", "1") == "0":
        return _IDENTITY_PARAMS
    if refresh or not _DEFAULT_CALIBRATED_LOADED:
        loaded = load_combat_params(DEFAULT_PARAMS_PATH, require_enabled=True)
        if loaded is not None and os.environ.get("MT_FIGHT_TEMPO", "1") == "0":
            loaded.update(windup=0.0, ability_time=0.0)     # The tempo used until Dec 24.
        _DEFAULT_CALIBRATED_CACHE = parse_combat_params(loaded) if loaded is not None else _IDENTITY_PARAMS
        _DEFAULT_CALIBRATED_LOADED = True
    return _DEFAULT_CALIBRATED_CACHE if _DEFAULT_CALIBRATED_CACHE is not None else _IDENTITY_PARAMS


@dataclass(frozen=True)
class Side:
    ruler: str = ""
    losses: int = 0
    undead: float = 0.
    shield: str | None = "rage"
    ronin_tile: tuple[int, int] = (1, 2)


_H = (600, 900, 1350, 2025)
_B = (800, 1200, 1800, 2700)
_ZERO = (0,) * 4
_SLOW = (99,) * 4
_FAST = (.5, .42, .35, .29)
# HP, damage, seconds between hits, hex range.
SPECIAL = {
    "trait_dummy": ((800, 1920, 4608, 11059), _ZERO, _SLOW, 0),
    "elixir_collector": (_B, _ZERO, _SLOW, 0),
    "tesla": (_H, (60, 96, 153, 244), (.71, .60, .50, .41), 2),
    "x_bow": (_H, (200, 320, 512, 819), _FAST, 8),
    "mortar": (_H, (240, 384, 614, 982), (2.5, 2.08, 1.75, 1.47), 6),
    "inferno_tower": (_B, (20, 32, 51, 81), _FAST, 3),
    "the_echo": (_H, _ZERO, _SLOW, 0),
    "tombstone": ((200, 800, 2000, 4000), _ZERO, _SLOW, 0),
    "queen": ((300, 1200, 3000, 6000), (160, 288, 518, 932), (1.66,)*4, 1),
    "skeleton": ((120, 180, 270, 405), (40, 60, 90, 135), (1.,)*4, 1),
}
FIXED = {"knight": (4,)*4, "witch": (5,)*4, "royal_ghost": (5, 4, 3, 1),
         "mini_pekka": (12, 10, 8, 6),
         "tombstone": (3,)*4, "the_echo": (9, 8, 6, 3), "elixir_collector": (10, 8, 5, 3),
         **dict.fromkeys(("giant", "mega_knight", "royal_giant", "pekka"), (5, 4, 3, 2))}
HIT = {**dict.fromkeys(("barbarian", "archer", "stab_goblin", "valkyrie", "dart_goblin"), (6, 5, 4, 3)),
       **dict.fromkeys(("bomber", "princess", "bandit", "goblin_machine"), (4, 3, 2, 1)),
       "magic_archer": (5, 4, 3, 1),
       "archer_queen": (5, 4, 3, 2), "boss_bandit": (4, 3, 2, 2)}
# Seconds an ability takes, from the full bar to the next normal attack minus one hit interval. Read off
# the yellow bars of 817 recorded fights (Dec 14-24); units without enough pictures get the mean.
ABILITY_TIME = {"magic_archer": 1.2, "goblin_machine": 1.5, "boss_bandit": 2.1, "bomber": 2.7, "princess": 2.7,
                "archer_queen": 3.0, "knight": 1.4, "pekka": 2.0, "giant": 2.2, "mega_knight": 2.4,
                "royal_ghost": 3.2, "witch": 2.1}
OTHER_ABILITY_TIME = 2.1
# The bar of these hitters fills once and the effect stays: no time is lost on it.
LASTING = ("barbarian", "archer", "stab_goblin", "valkyrie", "dart_goblin")
# The timer of these abilities waits until they are over, and so does the unit, except the ghost: it is only
# invisible. (Mini P.E.K.K.A's upgrade happens on the side.)
TIMED = ("giant", "knight", "mega_knight", "pekka", "royal_ghost", "royal_giant", "witch")


def aligned(src, target, p, cone=False):
    x, y = HEX_X[target] - HEX_X[src], HEX_Y[target] - HEX_Y[src]
    dx, dy = HEX_X[p] - HEX_X[src], HEX_Y[p] - HEX_Y[src]
    dot = x*dx + y*dy
    return dot > 0 and abs(dx*y-dy*x) <= (dot*.68 if cone else .49*math.hypot(x, y))


class Unit:
    def __init__(self, team, tid, level, p, items=(), tile=None, params=None, card_level=None):
        self.card_scale = card_level_scale(card_level) if tid in TROOPS else 1.0
        self.team, self.tid, self.i, self.p = team, tid, level, p
        self.items, self.tile = items, tile
        self._params = parse_combat_params(params)
        self._dmg_mult = 1.0
        self.tempo = 1.0
        self.aim = None  # target the wind-up was spent on (retarget_delay)
        self.mobile = tid in TROOPS or tid in ("queen", "skeleton")
        self.traits = set(TROOPS[tid].traits if tid in TROOPS else
                          ("undead",) if tid in ("tombstone", "queen", "skeleton") else ())
        self.traits.update(k[:-7] for k in items if k.endswith("_emblem"))
        self.level_stats()
        self.hp = self.maximum
        self.bonus = self.haste = self.move_bonus = self.drain = self.shield = 0.
        self.blocks = 5 if "maidens_shield" in items or "legendary_shield" in items else 0
        self.hits = self.attacks = self.uses = self.streak = self.poison = 0
        self.goblin_paid = False
        self.target = self.taunter = self.king = None
        self.taunt = self.hidden = self.stun = self.slow = self.rage = self.clan = self.mark = 0.
        self.slow_factor = self.rage_factor = self.lava = 0.
        self.rush = self.spinning = self.triggered = self.warden = False
        self.tiers = Counter()
        self.kills = []
        self.ready = 0.
        self.wound = False      # The wind-up before the next hit is done.
        self.hold = 0.          # Seconds a timed ability adds before the unit's next action.

    def level_stats(self):
        tid, i = self.tid, self.i
        if tid in REFERENCE:
            r = REFERENCE[tid]
            self.maximum, self.power = r["hp"][i], r["damage"][i]
            self.interval, self.reach = r["hit_speed"], r["range"]
            self.move = get_troop_sim_spec(tid).move_speed
        else:
            hp, dmg, interval, self.reach = SPECIAL[tid]
            self.maximum, self.power, self.interval = hp[i], dmg[i], interval[i]
            self.move = .5
        if "dagger" in self.items:
            self.reach += 1
        p = self._params
        if p is not _IDENTITY_PARAMS:
            hp_m = p.hp_mult * p.troop_hp_mult.get(tid, 1.0)
            dmg_m = p.damage_mult * p.troop_damage_mult.get(tid, 1.0)
            hs_m = p.hit_speed_mult * p.troop_hit_speed_mult.get(tid, 1.0)
            ms_m = p.move_speed_mult * p.troop_move_speed_mult.get(tid, 1.0)
            self._dmg_mult = dmg_m
            if hp_m != 1.0:
                self.maximum *= hp_m
            if dmg_m != 1.0:
                self.power *= dmg_m
            if hs_m != 1.0:
                self.interval /= hs_m
            if ms_m != 1.0:
                self.move /= ms_m
        else:
            self._dmg_mult = 1.0

        if self.card_scale != 1.0:
            self.maximum *= self.card_scale
            self.power *= self.card_scale
            self._dmg_mult *= self.card_scale

    def upgrade(self):
        if self.i < 3:
            before = self.maximum
            self.i += 1
            self.level_stats()
            self.hp += self.maximum - before

    def effect(self, trait, *values):
        n = self.tiers[trait]
        return values[n-1] if n else 0

    def speed(self, t, moving=False):
        speed = 1 + (self.move_bonus if moving else self.haste)
        if t >= 5:
            speed += self.effect("warrior", .3, .6, 1.2)
        if t < self.rage:
            speed += self.rage_factor
        if not moving:
            if "dagger" in self.items and self.uses < 8:
                speed += 1.8
            if t < self.clan:
                speed += self.effect("clan", .15, .30, .60)
            speed += self.effect("ranger", .05, .08, .12)*min(10, self.attacks)
            speed += self.effect("assassin", .5, 1, 2)*sum(end > t for end in self.kills)
        return max(.15, speed - (self.slow_factor if t < self.slow else 0))


# A unit that starts on a cursed tile. Read off the screen on Dec 23-24: the red numbers are 3% of its full health
# (22, 15, 89, 30 and 70 on five units) and its bar empties by 12% a second.
CURSE_SHARE, CURSE_TICK = .03, .25

# An enemy item seen on the scout but not identified ("unknown_item"): each fight draws one modelled
# equipment item that suits the holder's role, so repeated fights average over what it could be.
_PROXY_ITEMS = ("lumberjacks_jar", "maidens_shield", "princes_lance", "valkyries_axe", "pekkas_sword",
                "archer_queens_cape", "battle_healers_blessing", "fishermans_hook",
                "legendary_lance", "legendary_shield", "legendary_axe")


def _proxy_item(tid, rng):
    from mt_data import ITEMS
    role = getattr(TROOPS.get(tid), "position_role", "flex")
    pool = [k for k in _PROXY_ITEMS if role in ITEMS[k].preferred_roles] or list(_PROXY_ITEMS)
    weights = [0.4 if k.startswith("legendary_") else 1.0 for k in pool]
    return rng.choices(pool, weights)[0]


class Combat:
    def __init__(self, teams, context, seed, modifier, traits, tiles, trace, params=None):
        self.ctx = context or (Side(), Side())
        self.rng = random.Random(seed)
        self.mod = normalize_modifier_id(modifier)
        self.trace, self.t = trace, 0.
        self._params = default_combat_params() if params is None else parse_combat_params(params)
        p = self._params
        self.sides = ([], [])
        self.elixir, self.progress, self.gain, self.defeated = [0, 0], [0, 0], [0., 0.], [0, 0]
        self.first = [None, None]
        self.queue, self.serial = [], itertools.count()
        self.pending_bombs = 0
        for side, roster in enumerate(teams):
            transform = (player_to_global, opp_to_global)[side]
            ctx = self.ctx[side]
            counts = Counter()
            seen = set()
            item_rng = None
            for s in roster:
                if s.troop_id not in TROOPS and s.troop_id not in SPECIAL:
                    continue
                tile = (tiles[side] or {}).get(s.coord, s.tile)
                items = s.items
                if "unknown_item" in items:
                    item_rng = item_rng or random.Random((seed or 0) * 7919 + 31 * side + 5)
                    items = tuple(_proxy_item(s.troop_id, item_rng) if k == "unknown_item" else k
                                  for k in items)
                u = Unit(side, s.troop_id, min(3, max(0, s.stars-1)), transform(*s.coord),
                         items, normalize_tile_id(tile), params=p, card_level=getattr(s, "card_level", None))
                self.sides[side].append(u)
                if u.tid not in seen:
                    counts.update(u.traits)
                    seen.add(u.tid)
            if ctx.ruler == "goblin_queen":
                counts["goblin"] += 1
            if ctx.ruler == "barbarian_king":
                counts["clan"] += 1
            if traits[side]:
                for tr_k, tr_v in traits[side].items():
                    counts[tr_k] = max(0, int(tr_v))
            troops = [u for u in self.sides[side] if u.tid in TROOPS]
            captain = max(troops, key=lambda u: (u.i, TROOPS[u.tid].cost, u.hp), default=None)
            for u in self.sides[side]:
                for tr in u.traits:
                    u.tiers[tr] = min(3, counts[tr]//2)
                if u is captain and counts["ace"] >= 2:
                    u.tiers["ace"] = min(3, counts["ace"]//2)
                ace = u.effect("ace", .08, .15, .30)*(3 if u is captain else 1)
                u.drain = ace
                u.bonus = ace + u.effect("noble", .15, .30, .60)
                u.haste = u.effect("forest", .15, .30, .60)
                if ctx.ruler == "barbarian_king":
                    u.haste += .15 * ctx.losses
                    u.move_bonus += .15 * ctx.losses
                if "undead" in u.traits:
                    u.maximum *= 1 + ctx.undead
                    u.hp, u.bonus = u.maximum, u.bonus + ctx.undead
                u.shield = u.maximum*u.effect("tank", .5, 1, 2)
                if p.shield_mult != 1.0:
                    u.shield *= p.shield_mult
                if u.tile == "invisibility":
                    u.hidden = 5.
                if u.tile == "cursed":
                    self.schedule(CURSE_TICK, "curse", u)
                for gear in u.items:
                    if gear == "pekkas_sword":
                        u.bonus += .5
                        u.drain += .3
                    elif gear in ("princes_lance", "valkyries_axe"):
                        u.bonus += .1
                    elif gear == "dagger":
                        u.bonus += .2
                    elif gear == "lumberjacks_jar":
                        u.haste += .1
                    elif gear in ("battle_healers_blessing", "maidens_shield"):
                        sh = .1*u.maximum
                        if p.shield_mult != 1.0:
                            sh *= p.shield_mult
                        u.shield += sh
                if u.tid in FIXED:
                    delay = FIXED[u.tid][u.i]
                    if p.fixed_timer_mult != 1.0:
                        delay *= p.fixed_timer_mult
                    if u.tiers["superstar"]:
                        delay *= 1 - u.tiers["superstar"]/3
                    self.schedule(delay, "cast", u)
                if u.tid in HIT:
                    u.hits = int(self._hit_threshold(u.tid, u.i)*u.tiers["superstar"]/3)
            if troops and self.mod == "monster_drink":
                low = min(troops, key=lambda u: u.hp)
                low.maximum *= 2
                low.hp *= 2
                low.bonus += .5
            if counts["forest"] >= 2:
                interval = (4.5, 3.5, 2.5)[min(3, counts["forest"]//2)-1]
                self.schedule(interval, "forest", side, interval)
            if ctx.ruler == "grand_warden":
                for t in (5, 15):
                    self.schedule(t, "warden", side)
            if ctx.ruler == "ronin":
                self.schedule(6, "ronin", side, transform(*ctx.ronin_tile))

    def _hit_threshold(self, tid: str, i: int) -> int:
        base = HIT[tid][i]
        scale = self._params.hit_threshold_scale
        if scale == 1.0:
            return base
        return max(1, int(round(base * scale)))

    def _ability_dmg(self, u: Unit, amount, *, flat: bool = False):
        if flat and u._dmg_mult != 1.0:
            amount *= u._dmg_mult
        ab_m = self._params.ability_damage_mult
        if ab_m != 1.0:
            amount *= ab_m
        return amount

    def _ability_time(self, tid):
        return self._params.ability_time*ABILITY_TIME.get(tid, OTHER_ABILITY_TIME)

    def schedule(self, dt, kind, u, data=None):
        heapq.heappush(self.queue, (round(self.t + dt, 6), next(self.serial), kind, u, data))

    def log(self, u, event, value=0):
        if self.trace is not None:
            self.trace.append((self.t, u.team, u.tid, event, value))

    def free(self, center, far=False):
        busy = {v.p for team in self.sides for v in team}
        return min((p for p in (range(40) if far else NEIGHBORS[center]) if p not in busy),
                   key=DIST[center].__getitem__, default=None)

    def enemies(self, u):
        return [v for v in self.sides[1-u.team] if self.t >= v.hidden
                and (v.tid != "tesla" or DIST[u.p][v.p] <= 2 or v.attacks)]

    def area(self, side, p, radius):
        return [v for v in self.sides[side] if DIST[p][v.p] <= radius]

    def displace(self, u, v, steps):
        if not v.mobile or v.blocks or v.shield > 0 and v.tiers["tank"]:
            return
        self.shift(u, v, steps)

    def shift(self, u, v, steps):
        """Move ``v`` away from ``u`` (towards it with negative ``steps``). A shield does not stop a unit's own jump."""
        for _ in range(abs(steps)):
            busy = {w.p for team in self.sides for w in team}
            sign = 1 if steps > 0 else -1
            v.p = max([v.p]+[p for p in NEIGHBORS[v.p] if p not in busy],
                      key=lambda p: sign*DIST[u.p][p])

    def summon(self, u, n, tid="skeleton"):
        for _ in range(n):
            pos = self.free(u.p, True)
            if pos is None:
                break
            v = Unit(u.team, tid, u.i, pos, params=self._params)
            v.tiers["undead"] = u.tiers["undead"]
            v.drain = u.effect("ace", .08, .15, .3)
            v.bonus = v.drain
            self.sides[u.team].append(v)
            self.schedule(.3, "act", v)
            self.log(u, "summon", tid)
            if u.tid == "tombstone" and tid == "skeleton":
                self.progress[u.team] += 1

    def kill(self, u, v):
        s = v.team
        self.sides[s].remove(v)
        self.log(v, "ko", u.tid)
        if s != u.team:
            u.kills.append(self.t+3)
            if v.tid in TROOPS:
                self.defeated[u.team] += 1
                self.first[u.team] = self.first[u.team] or v.tid
            if u.tid == "the_echo" or (u.tid in BUILDING_POOL_IDS and self.ctx[u.team].ruler == "battle_machine"):
                self.progress[u.team] += 1
        if s != u.team:
            team = u.team
            roster = self.sides[team]
            gain = 0.
            for ally in roster:
                buff = ally.effect("undead", .01, .02, .04)
                if buff:
                    hp = ally.maximum*buff
                    ally.hp += hp
                    ally.maximum += hp
                    ally.bonus += buff
                    gain = buff
            self.gain[team] += gain
        if v.tid == "giant_skeleton":
            self.pending_bombs += 1
            self.schedule(1.5, "bomb", v)
        if v.tid == "tombstone":
            self.summon(v, 1, "queen")
            for target in self.area(1-s, v.p, 1+(v.i==3)):
                target.stun = max(target.stun, self.t+1)
        if v.king and v.king.hp > 0 and v.mark >= self.t:
            self.summon(v.king, 1)
        if v.tile == "cursed":
            for w in self.area(1-s, v.p, 2):
                self.hit(v, w, v.maximum*.35, true=True)
        for w in self.area(s, v.p, 2):
            if "lumberjacks_jar" in v.items:
                w.rage, w.rage_factor = self.t+5, .30
            if "battle_healers_blessing" in v.items:
                w.hp = min(w.maximum, w.hp+500)
        if s != u.team and u.hp > 0 and u.tid == "golden_knight" and (targets := self.enemies(u)):
            w = min(targets, key=lambda a: a.hp)
            p = self.free(w.p)
            if p is not None:
                u.p = p
            self.hit(u, w, self._ability_dmg(u, u.power*(2, 2.5, 3, 5)[u.i]))

    def break_shield(self, v):
        v.warden = False
        effect = (self.ctx[v.team].shield or "rage").lower()
        for w in self.area(v.team if effect in ("rage", "star") else 1-v.team, v.p, 2):
            self.progress[v.team] += 1
            if effect == "star":
                w.upgrade()
            elif effect == "rage":
                w.rage, w.rage_factor = 99, .5
            elif effect == "slow":
                w.slow, w.slow_factor = 99, .35
            elif effect == "lava" and not w.lava:
                w.lava = 1
                self.schedule(1, "lava", w, v)

    def hit(self, u, v, amount, stun=0., *, true=False, push=0, slow=0.):
        if v.hp <= 0:
            return False
        if v.blocks:
            v.blocks -= 1
            if "legendary_shield" in v.items:
                self.displace(v, u, 3)
            self.log(v, "block", v.blocks)
            return False
        if not true:
            boost = 1+u.bonus+DIST[u.p][v.p]*u.effect("blaster", .1, .15, .30)
            if self.mod == "last_stand" and sum(w.tid in TROOPS for w in self.sides[u.team]) == 1:
                boost += 1
            if self.rng.random() < (.5 if u.tiers["goblin"] == 3 else self._params.crit_chance):
                boost *= 2 if u.tiers["goblin"] == 3 else self._params.crit_mult
            amount *= boost*(1-v.effect("noble", .15, .30, .60))
        absorbed = min(v.shield, amount)
        v.shield -= absorbed
        amount -= absorbed
        if absorbed and not v.shield and v.warden:
            self.break_shield(v)
        if not v.shield or not v.tiers["tank"]:
            v.stun = max(v.stun, self.t+stun)
            if push:
                self.displace(u, v, push)
            if slow:
                v.slow, v.slow_factor = self.t+3, slow
        if u.hp > 0 and u is not v and not true:
            u.hp = min(u.maximum, u.hp+min(v.hp, amount)*u.drain)
        v.hp -= amount
        self.log(u, "damage", round(amount, 2))
        if v.hp <= 0:
            self.kill(u, v)
        elif v.hp < .5*v.maximum and not v.triggered:
            v.triggered = True
            if v.tiers["clan"]:
                v.hp = min(v.maximum, v.hp+v.maximum*v.effect("clan", .30, .50, 1))
                v.clan = self.t+3
            if "archer_queens_cape" in v.items:
                v.hidden, v.rage, v.rage_factor = self.t+5, self.t+5, .5
            if v.tid == "goblin_demolisher":
                v.rush = True
                v.move_bonus += .33
        return True

    def cast(self, u, targets):
        i, tid, side = u.i, u.tid, 1-u.team
        self.log(u, "cast")
        if tid == "elixir_collector":
            self.elixir[u.team] += 1
        elif tid == "witch":
            self.summon(u, (2, 3, 4, 8)[i])
        elif tid == "tombstone":
            self.summon(u, 1)
        elif tid == "mini_pekka":
            allies = [a for a in self.sides[u.team] if a is not u and a.hp > 0 and a.tid in TROOPS and a.i < 3]
            if allies:
                ally = self.rng.choice(allies)
                ally.upgrade()
                self.log(u, "upgrade", (ally.tid, ally.p, ally.i + 1))
        elif tid == "royal_ghost":
            u.hidden = max(u.hidden, self.t+3)
            self.log(u, "vanish", u.hidden)
        elif tid == "knight":
            for w in self.area(side, u.p, i+1):
                if not w.blocks and not (w.tiers["tank"] and w.shield):
                    w.taunt, w.taunter = self.t+2, u
        elif targets:
            v = min(targets, key=lambda a: DIST[u.p][a.p])
            if tid == "the_echo":
                vp = v.p
                victims = self.area(side, vp, 1) if i == 3 else [v]
                for w in victims:
                    self.hit(u, w, w.hp+w.shield, true=True)
                p = self.free(vp) if any(w.p == vp for team in self.sides for w in team) else vp
                if p is not None:
                    u.p = p
            elif tid == "mega_knight":
                r = (2, 2, 3, 4)[i]
                v = max(targets, key=lambda a: len(self.area(side, a.p, r)))
                p = self.free(v.p)
                if p is not None:
                    u.p = p
                for w in self.area(side, v.p, r):
                    self.hit(u, w, self._ability_dmg(u, u.power), 2)
            elif tid == "giant":
                self.hit(u, v, self._ability_dmg(u, v.maximum*(.2, .3, .5, .8)[i]), 2, push=5)
            elif tid == "royal_giant":
                self.hit(u, v, self._ability_dmg(u, u.power*2), 1+(i==3), push=2)
            elif tid == "pekka":
                for w in self.area(side, u.p, 3+(i==3)):
                    if aligned(u.p, v.p, w.p):
                        self.hit(u, w, self._ability_dmg(u, u.power*1.5))

    def attack(self, u, v, targets, special=None):
        """One attack. ``special``: whether it is the ability, None = every N-th hit is."""
        tid, i, side = u.tid, u.i, 1-u.team
        u.attacks += 1
        u.uses += 1
        n = u.attacks
        hit_req = self._hit_threshold(tid, i) if tid in HIT else 0
        if special is None:
            u.hits += 1
            trigger = tid in HIT and u.hits >= hit_req
            if tid == "stab_goblin" and u.goblin_paid:
                trigger = False
            if trigger:
                u.hits = 0
        else:
            trigger = special
        if trigger:
            self.log(u, "ability")
        if "legendary_lance" in u.items and n == 1:
            self.hit(u, v, v.hp+v.shield, true=True)
            return
        if "fishermans_hook" in u.items and n == 1:
            self.hit(u, v, 0, push=-5, slow=.5)
            return
        dmg = u.power
        slow = push = 0
        if "princes_lance" in u.items and n <= 3:
            push = 2
        if "legendary_axe" in u.items and n <= 5:
            for w in self.area(side, v.p, 3):
                self.displace(u, w, -3)
                if w is not v:
                    self.hit(u, w, dmg)
        if "valkyries_axe" in u.items and n <= 3:
            for w in self.area(side, v.p, 2):
                if w is not v:
                    self.hit(u, w, dmg)
        if tid == "inferno_tower":
            u.streak = u.streak+1 if u.target is v else 0
            u.target = v
            cap = (785, 1241, 2030, 3245)[i]
            if u._dmg_mult != 1.0:
                cap *= u._dmg_mult
            dmg = min(cap, dmg*1.4**u.streak)
        elif tid == "tesla":
            for w in [a for a in targets if a is not v and DIST[u.p][a.p] <= 2][:i+1]:
                self.hit(u, w, dmg)
        elif tid == "goblin_demolisher" and u.rush:
            for w in self.area(side, u.p, 1+(i==3)):
                self.hit(u, w, self._ability_dmg(u, (400, 600, 1200, 4000)[i], flat=True))
            if u.hp > 0:
                u.hp = 0
                self.kill(u, u)
            return
        elif tid in ("bomber", "princess"):
            if tid == "princess" and trigger:
                dmg *= 1.5
                if self._params.ability_damage_mult != 1.0:
                    dmg *= self._params.ability_damage_mult
                slow = .60 if i==3 else .30
            for w in self.area(side, v.p, 2):
                if w is not v:
                    self.hit(u, w, dmg*.5, slow=slow)
        elif tid in ("executioner", "skeleton_king", "firecracker"):
            reach = {"executioner": 4+i, "skeleton_king": 2+(i==3), "firecracker": 4 if i==3 else 2}[tid]
            for w in self.area(side, v.p if tid == "firecracker" else u.p, reach):
                if tid == "firecracker" and DIST[u.p][w.p] <= DIST[u.p][v.p]:
                    continue
                if not aligned(u.p, v.p, w.p, tid != "executioner"):
                    continue
                if tid == "skeleton_king":
                    w.king, w.mark = u, self.t+2
                if w is not v:
                    self.hit(u, w, dmg*(.2 if tid == "firecracker" else 1))
                if tid == "executioner":
                    self.schedule(.3, "return", u, w)
        elif tid == "magic_archer" and trigger:
            dmg *= 2
            if self._params.ability_damage_mult != 1.0:
                dmg *= self._params.ability_damage_mult
        elif tid == "boss_bandit" and 3 <= DIST[u.p][v.p] <= 4:
            dmg *= (1.5, 2, 3, 6)[i]
            if self._params.ability_damage_mult != 1.0:
                dmg *= self._params.ability_damage_mult
            p = self.free(v.p)
            if p is not None:
                u.p = p
        landed = self.hit(u, v, dmg, push=push, slow=slow)
        if u.hp <= 0:
            return
        if tid == "dart_goblin" and n >= hit_req and landed and v.hp > 0 and v.poison < 5:
            v.poison += 1
            for j in (1, 2, 3):
                self.schedule(j, "poison", u, (v, j))
        if not trigger:
            return
        if tid in ("bomber", "magic_archer"):
            count = (2, 2, 2, 4)[i] if tid == "bomber" else (2, 3, 4, 6)[i]
            seen = {v}
            for _ in range(count):
                bounce = [w for w in self.area(side, v.p, 2) if w not in seen]
                if not bounce:
                    break
                v = self.rng.choice(bounce)
                seen.add(v)
                bounce_dmg = self._ability_dmg(u, dmg*.90) if tid == "bomber" else dmg
                self.hit(u, v, bounce_dmg)
        elif tid == "archer" and n == hit_req:
            u.bonus += 2 if i==3 else 1
        elif tid == "barbarian" and n == hit_req:
            u.haste += 1 if i==3 else .5
            u.move_bonus += .6 if i==3 else .3
        elif tid == "stab_goblin":
            # Use the actual meter trigger, not a second lifetime-attack
            # equality: Superstar pre-charge and upgrades can shift it.
            u.goblin_paid = True
            self.elixir[u.team] += 1 << i
        elif tid == "valkyrie" and not u.spinning:
            u.spinning = True
            self.schedule(.5, "spin", u)
        elif tid == "boss_bandit":
            self.shift(v, u, 3)
        elif tid == "archer_queen":
            u.hidden = self.t+2
            for j in range(4):
                self.schedule(.15*j, "volley", u)
        elif tid == "goblin_machine":
            for j in range((2, 3, 4, 6)[i]):
                self.schedule(.15*j, "rocket", u)
        elif tid == "bandit" and (targets := self.enemies(u)):
            far = max(targets, key=lambda w: DIST[u.p][w.p])
            for w in targets:
                if aligned(u.p, far.p, w.p):
                    self.hit(u, w, self._ability_dmg(u, dmg), 1)
            p = self.free(far.p)
            if p is not None:
                u.p = p

    def act(self, u):
        targets = self.enemies(u)
        tid, i = u.tid, u.i
        if tid == "mortar":
            targets = [w for w in targets if 2 <= DIST[u.p][w.p] <= 6]
        if not targets:
            u.wound = False
            self.schedule(.25, "act", u)
            return
        hook = not u.attacks and "fishermans_hook" in u.items
        if hook and (in_range := [w for w in targets if DIST[u.p][w.p] <= 5]):
            v = max(in_range, key=lambda w: DIST[u.p][w.p])
        elif u.taunt > self.t and u.taunter in targets:
            v = u.taunter
        elif tid in ("mortar", "princess"):
            v = max(targets, key=lambda w: DIST[u.p][w.p])
        elif tid == "x_bow" or u.rush:
            v = min(targets, key=lambda w: w.hp)
        else:
            v = min(targets, key=lambda w: DIST[u.p][w.p])
        d = DIST[u.p][v.p]
        if self.trace is not None:
            self.log(u, "target", (u.p, v.p, v.tid, d))
        reach = u.reach + bool(u.tiers["blaster"])
        if hook:
            reach = 5
        if u.rush:
            reach = 1
        dash = tid == "boss_bandit" and 3 <= d <= 4
        if d > reach and not dash:
            if u.mobile:
                busy = {w.p for team in self.sides for w in team}
                steps = [p for p in NEIGHBORS[u.p] if p not in busy and DIST[p][v.p] <= d]
                if steps:
                    u.p = min(steps, key=lambda p: DIST[p][v.p])
                    if self.trace is not None:
                        self.log(u, "move", u.p)
            u.wound = False
            self.schedule(max(.08, u.move/u.speed(self.t, True)), "act", u)
        elif not u.spinning:
            delay = u.interval*u.tempo/u.speed(self.t)
            if self._params.windup > 0 and not u.wound:
                u.wound = True
                self.schedule(self._params.windup*delay, "act", u)
                return
            if self._params.retarget_delay > 0 and u.aim is not v:
                had = u.aim is not None
                u.aim = v
                if had:
                    self.schedule(self._params.retarget_delay*delay, "act", u)
                    return
            prm = self._params
            special = None
            if prm.ability_time > 0 and tid in HIT and tid not in LASTING:
                # N hits fill the bar, the attack after them is the ability.
                special = u.hits >= self._hit_threshold(tid, i)
                u.hits = 0 if special else u.hits+1
            if (prm.projectile_base > 0 or prm.projectile_per_hex > 0) and d >= 2 and not hook:
                self.schedule(prm.projectile_base+prm.projectile_per_hex*d, "shot", u, (v, special))
            else:
                self.attack(u, v, targets, special)
            if special:
                u.wound = False
                delay = max(0., self._ability_time(tid)-delay)
            self.schedule(delay, "act", u)
        else:
            self.schedule(.25, "act", u)

    def event(self, kind, u, data):
        if kind in ("warden", "forest", "ronin"):
            side = u
            allies = [w for w in self.sides[side] if w.mobile]
            if kind == "forest":
                forest = [w for w in allies if "forest" in w.traits]
                if forest:
                    low = min(forest, key=lambda w: w.hp/w.maximum)
                    low.hidden = max(low.hidden, self.t+2)
                    self.schedule(data, "forest", side, data)
            elif kind == "warden" and allies:
                low = min(allies, key=lambda w: w.hp/w.maximum)
                low.warden = True
                sh = low.maximum*.5
                if self._params.shield_mult != 1.0:
                    sh *= self._params.shield_mult
                low.shield += sh
                self.log(low, "warden", self.ctx[side].shield or "rage")
            elif kind == "ronin" and allies:
                for v in list(self.sides[1-side]):
                    if abs(HEX_X[v.p]-HEX_X[data]) <= .5 and DIST[data][v.p] <= 8:
                        if self.hit(allies[0], v, v.maximum*min(1.3, .25+.175*self.t), true=True) and v.hp <= 0:
                            self.progress[side] += 1
            return
        i = u.i
        if kind == "bomb":
            self.pending_bombs -= 1
            for w in self.area(1-u.team, u.p, i+1):
                self.hit(u, w, self._ability_dmg(u, 200*(1 << i), flat=True), 4 if i==3 else 2)
            return
        if kind == "poison":
            v, j = data
            self.hit(u, v, self._ability_dmg(u, v.maximum*(.01, .02, .03, .05)[i]), true=True)
            if j == 3:
                v.poison -= 1
            return
        if kind == "return":
            self.hit(u, data, u.power)
            return
        if kind == "shot":
            # a projectile in flight lands even if its shooter died; a dead target wastes it
            v, special = data if type(data) is tuple else (data, None)
            if v.hp > 0 and v in self.sides[v.team]:
                self.attack(u, v, self.enemies(u) or [v], special)
            return
        if u.hp <= 0:
            return
        if kind in ("act", "cast", "snipe", "spin") and self.t + 1e-6 < u.stun:
            self.schedule(u.stun-self.t, kind, u)
            return
        if kind == "act":
            if u.hold > 0:
                wait, u.hold = u.hold, 0.
                self.schedule(wait, kind, u)
            else:
                self.act(u)
        elif kind == "cast":
            if u.tid == "mini_pekka":
                self.cast(u, self.enemies(u))
                return
            for _ in range(4):
                self.cast(u, self.enemies(u))
                if not u.tiers["superstar"] or self.rng.random() >= .5 or u.hp <= 0:
                    break
            if u.tid != "the_echo":
                delay = FIXED[u.tid][i]
                if self._params.fixed_timer_mult != 1.0:
                    delay *= self._params.fixed_timer_mult
                if self._params.ability_time > 0 and u.tid in TIMED:
                    busy = self._ability_time(u.tid)
                    delay += busy
                    if u.tid != "royal_ghost":
                        u.hold += busy
                self.schedule(delay, "cast", u)
        elif kind == "spin":
            for v in self.area(1-u.team, u.p, 3 if i==3 else 1):
                self.hit(u, v, self._ability_dmg(u, u.power))
            self.schedule(.5, kind, u)
        elif kind == "curse":
            self.hit(u, u, u.maximum*CURSE_SHARE, true=True)
            self.schedule(CURSE_TICK, kind, u)
        elif kind == "lava":
            self.hit(data or u, u, u.maximum*.1, true=True)
            self.schedule(1, kind, u, data)
        elif kind == "volley":
            for w in sorted(self.enemies(u), key=lambda v: DIST[u.p][v.p])[:(2, 3, 4, 6)[i]]:
                self.hit(u, w, self._ability_dmg(u, .6*u.power))
        elif kind in ("snipe", "rocket"):
            targets = [v for v in self.enemies(u) if kind != "snipe" or DIST[u.p][v.p] <= 6]
            if targets:
                v = max(targets, key=lambda w: DIST[u.p][w.p])
                self.hit(u, v, self._ability_dmg(u, u.power*(3 if kind=="snipe" and i==3 else 2)), .5 if kind=="snipe" else 0)
                if kind == "snipe":
                    u.uses += 1
        elif kind == "charge" and (targets := self.enemies(u)):
            v = min(targets, key=lambda w: DIST[u.p][w.p])
            p = self.free(v.p)
            if p is not None:
                u.p = p
            for w in self.area(1-u.team, v.p, 2 if i==3 else 1):
                self.hit(u, w, self._ability_dmg(u, (182, 273, 409, 613)[i], flat=True), 1.5)

    def run(self):
        order = self.sides[0]+self.sides[1]
        self.rng.shuffle(order)
        prm = self._params
        if prm.tempo_jitter > 0:
            for u in order:
                u.tempo = math.exp(self.rng.gauss(0., prm.tempo_jitter))
        for u in order:
            if u.tile == "jump" or u.tiers["assassin"]:
                # Share the landing hypothesis with positioning and the fast engine.
                order_fn = player_jump_order if u.team == 0 else opponent_jump_order
                busy = {w.p for team in self.sides for w in team}
                p = next((h for h in order_fn(u.p % 5) if h not in busy), None)
                if p is not None:
                    if self.trace is not None:
                        self.log(u, "jump", (u.p,p))
                    u.p = p
            if u.tid == "musketeer":
                for t in (0., .3, .6):
                    self.schedule(t, "snipe", u)
            if u.tid == "dark_prince":
                self.schedule(0, "charge", u)
            if u.power:
                if prm.windup > 0 and u.tid != "x_bow":
                    u.wound = True
                    delay = prm.windup*u.interval*u.tempo/u.speed(0) + (.6 if u.tid == "musketeer" else 0.)
                else:
                    delay = 12 if u.tid == "x_bow" else .85 if u.tid == "musketeer" else prm.first_attack_delay/u.speed(0)
                if prm.start_jitter > 0:
                    delay += self.rng.uniform(0., prm.start_jitter)
                self.schedule(delay, "act", u)

        def alive(team):
            return any(v.mobile or v.power or v.tid in ("the_echo", "tombstone") for v in team)

        while self.queue and (self.pending_bombs or (alive(self.sides[0]) and alive(self.sides[1]))):
            t, _, kind, u, data = heapq.heappop(self.queue)
            self.t = min(t, 30.)
            if t > 30:
                break
            self.event(kind, u, data)
        a, b = [sum(v.tid in TROOPS for v in team) for team in self.sides]
        won, lost = map(alive, self.sides)
        delta = 0 if won == lost else (1+a if won else -1-b)
        return SimResult(delta > 0, delta, math.ceil(self.t*TICKS_PER_SECOND), self.first[0],
                         a, b, self.t, tuple(self.first), tuple(self.elixir), tuple(self.progress),
                         tuple(self.gain), tuple(self.defeated))


def quest_seconds(elapsed, params: CombatParams | None = None):
    """Fight length on the clock of ``mt_rules.fast_win``, which stretches it by ``SIM_TO_REAL_TIME``.

    That factor belongs to the tempo used until Dec 24, whose fights were too short. With the measured
    tempo the engine's seconds are real ones: 543 recorded fights last 10.0 s, ours 10.8 s (7.4 s before)."""
    if elapsed is None or (default_combat_params() if params is None else params).windup <= 0:
        return elapsed
    return elapsed / SIM_TO_REAL_TIME


def fight(ours, theirs, *, seed=0, context=None, modifier=None,
          traits=(None, None), tiles=(None, None), trace=None, params=None):
    return Combat((ours, theirs), context, seed, modifier, traits, tiles, trace, params=params).run()
