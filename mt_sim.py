"""Fast pure-Python 8x5 odd-r hex combat simulator for Clash Royale: Merge Tactics.

Coordinate convention (matching ``contracts.HexCoord`` and ``mt_layout.py``):
- Both ``our_units`` and ``opp_units`` take half-board ``(row, col)`` in
  ``0..3 x 0..4`` where ``row=0`` is the frontline closest to the river and
  ``row=3`` is the backline, with ``col=0..4`` left-to-right on screen.
- Player ``(r, c)`` maps to global ``(R = 3 - r, C = c)`` (``R=0..3``).
- Opponent ``(r, c)`` maps to global ``(R = 4 + r, C = c)`` (``R=4..7``).
- This yields a continuous ``8x5`` uniform **odd-r** hex lattice where odd
  rows ``R in {1, 3, 5, 7}`` are shifted right by ``+0.5*dx`` and midline rows
  ``R=3`` (our frontline) and ``R=4`` (enemy frontline) meet seamlessly.
"""

from __future__ import annotations

import heapq
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from mt_data import TROOPS, _normalize_id
from mt_rules import card_level_scale
from mt_sim_data import (
    BUILDING_SIM_SPECS,
    ITEM_SIM_SPECS,
    TRAIT_SIM_SPECS,
    TROOP_SIM_SPECS,
    ItemSimSpec,
    TroopSimSpec,
    normalize_modifier_id,
    normalize_tile_id,
)

# ---------------------------------------------------------------------------
# Public Interface Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SimUnit:
    troop_id: str
    stars: int
    coord: tuple[int, int]
    items: tuple[str, ...] = ()
    tile: str | None = None
    is_building: bool = False
    card_level: int | None = None


@dataclass(frozen=True, slots=True)
class SimResult:
    win: bool
    hp_delta: int
    ticks: int
    first_kill_troop_id: str | None
    remaining_allies: int
    remaining_enemies: int
    # Keep sub-tick precision for strict time limits such as Duchess quests.
    elapsed_seconds: float | None = None
    first_kills: tuple[str | None, str | None] = (None, None)
    combat_elixir: tuple[int, int] = (0, 0)
    ruler_progress: tuple[int, int] = (0, 0)
    undead_gain: tuple[float, float] = (0., 0.)
    defeated: tuple[int, int] = (0, 0)

@dataclass(frozen=True, slots=True)
class MatchupEstimate:
    win_prob: float
    expected_hp_delta: float
    score: float


# ---------------------------------------------------------------------------
# Precomputed 8x5 Odd-R Hex Geometry & Bitmasks
# ---------------------------------------------------------------------------

ARENA_ROWS = 8
ARENA_COLS = 5
ARENA_CELLS = 40
from mt_rules import REFERENCE as _reference
from mt_sim_data import REFERENCE_STATS_APPLIED
if not REFERENCE_STATS_APPLIED:
    _reference = {}

TICKS_PER_SECOND = 10
MAX_SIM_TIME = 30.0
FRENZY_TIME = 20.0
_SQRT3_2 = 0.8660254037844386

HEX_BIT: tuple[int, ...] = tuple(1 << h for h in range(ARENA_CELLS))


def player_to_global(row: int, col: int) -> int:
    """Convert player half-board (row 0..3 frontline..backline, col 0..4) to global index 0..39."""
    if not (0 <= row < 4 and 0 <= col < 5):
        raise ValueError(f"Player coord out of bounds: ({row}, {col})")
    return (3 - row) * 5 + col


def opp_to_global(row: int, col: int) -> int:
    """Convert opponent half-board (row 0..3 frontline..backline, col 0..4) to global index 0..39."""
    if not (0 <= row < 4 and 0 <= col < 5):
        raise ValueError(f"Opponent coord out of bounds: ({row}, {col})")
    return (4 + row) * 5 + col


def _build_hex_tables() -> tuple[
    tuple[tuple[int, ...], ...],
    tuple[tuple[int, ...], ...],
    tuple[tuple[tuple[int, ...], ...], ...],
    tuple[float, ...],
    tuple[float, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[tuple[int, ...], ...],
    tuple[tuple[int, ...], ...],
]:
    cubes: list[tuple[int, int, int]] = []
    hx: list[float] = []
    hy: list[float] = []
    for idx in range(ARENA_CELLS):
        R, C = divmod(idx, ARENA_COLS)
        q = C - ((R - (R & 1)) // 2)
        r = R
        s = -q - r
        cubes.append((q, r, s))
        hx.append(C + (0.5 if (R & 1) else 0.0))
        hy.append(R * _SQRT3_2)

    dist_rows: list[tuple[int, ...]] = []
    nbr_rows: list[tuple[int, ...]] = []
    rad1_masks: list[int] = []
    for i in range(ARENA_CELLS):
        qi, ri, si = cubes[i]
        row_d: list[int] = []
        nbrs: list[int] = []
        m1 = 1 << i
        for j in range(ARENA_CELLS):
            qj, rj, sj = cubes[j]
            d = (abs(qi - qj) + abs(ri - rj) + abs(si - sj)) // 2
            row_d.append(d)
            if d == 1:
                nbrs.append(j)
                m1 |= 1 << j
        dist_rows.append(tuple(row_d))
        nbr_rows.append(tuple(nbrs))
        rad1_masks.append(m1)

    toward_rows: list[tuple[tuple[int, ...], ...]] = []
    for pi in range(ARENA_CELLS):
        nbrs = nbr_rows[pi]
        t_row: list[tuple[int, ...]] = []
        for pt in range(ARENA_CELLS):
            d_cur = dist_rows[pi][pt]
            t_row.append(tuple(nb for nb in nbrs if dist_rows[nb][pt] < d_cur))
        toward_rows.append(tuple(t_row))

    line2_masks: list[tuple[int, ...]] = []
    cone_masks: list[tuple[int, ...]] = []
    for a in range(ARENA_CELLS):
        ax, ay = hx[a], hy[a]
        lm_row: list[int] = []
        cm_row: list[int] = []
        for t in range(ARENA_CELLS):
            if a == t:
                lm_row.append(0)
                cm_row.append(0)
                continue
            tx, ty = hx[t], hy[t]
            vx, vy = tx - ax, ty - ay
            vlen = (vx * vx + vy * vy) ** 0.5
            inv_v = 1.0 / vlen
            lm = 0
            cm = 0
            for e in range(ARENA_CELLS):
                if e == t or e == a:
                    continue
                wx, wy = hx[e] - tx, hy[e] - ty
                proj = (wx * vx + wy * vy) * inv_v
                if 0.05 < proj <= 2.55:
                    perp = abs(wx * vy - wy * vx) * inv_v
                    if perp <= 0.72:
                        lm |= 1 << e
                    if perp <= 1.20:
                        cm |= 1 << e
            lm_row.append(lm)
            cm_row.append(cm)
        line2_masks.append(tuple(lm_row))
        cone_masks.append(tuple(cm_row))

    p2g = tuple((3 - r) * 5 + c for r in range(4) for c in range(5))
    o2g = tuple((4 + r) * 5 + c for r in range(4) for c in range(5))
    return (
        tuple(dist_rows),
        tuple(nbr_rows),
        tuple(toward_rows),
        tuple(hx),
        tuple(hy),
        p2g,
        o2g,
        tuple(rad1_masks),
        tuple(line2_masks),
        tuple(cone_masks),
    )


(
    DIST,
    NEIGHBORS,
    TOWARD_NBRS,
    HEX_X,
    HEX_Y,
    PLAYER_TO_GLOBAL,
    OPP_TO_GLOBAL,
    RAD1_MASK,
    LINE2_MASK,
    CONE_MASK,
) = _build_hex_tables()


def hex_distance(idx_a: int, idx_b: int) -> int:
    """Return exact odd-r hex distance between two global hex indices (0..39)."""
    return DIST[idx_a][idx_b]


def _build_jump_orders() -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    p_orders: list[tuple[int, ...]] = []
    o_orders: list[tuple[int, ...]] = []
    for c in range(5):
        cols = sorted(range(5), key=lambda x, c0=c: (abs(x - c0), x))
        p_seq: list[int] = [7 * 5 + c, 6 * 5 + c]
        for col in cols:
            if col != c:
                p_seq.append(7 * 5 + col)
        for col in cols:
            if col != c:
                p_seq.append(6 * 5 + col)
        p_orders.append(tuple(p_seq))

        o_seq: list[int] = [0 * 5 + c, 1 * 5 + c]
        for col in cols:
            if col != c:
                o_seq.append(0 * 5 + col)
        for col in cols:
            if col != c:
                o_seq.append(1 * 5 + col)
        o_orders.append(tuple(o_seq))
    return tuple(p_orders), tuple(o_orders)


_PLAYER_JUMP_ORDER, _OPP_JUMP_ORDER = _build_jump_orders()


def player_jump_order(col: int) -> tuple[int, ...]:
    """Preferred landing cells on the enemy half, in global coordinates."""
    return _PLAYER_JUMP_ORDER[col]


def opponent_jump_order(col: int) -> tuple[int, ...]:
    """Preferred landing cells on our half, in global coordinates."""
    return _OPP_JUMP_ORDER[col]


# ---------------------------------------------------------------------------
# Integer Ability, Item, Trait & Feature Constants
# ---------------------------------------------------------------------------

AB_NONE = 0
AB_OPENER_CRIT = 1
AB_RAPID_OPENER = 2
AB_FRENZY_AS = 3
AB_RAPID_RAMP = 4
AB_HEAVY_STRIKE = 5
AB_PANCAKE_CRIT = 6
AB_SHIELD_SLAM = 7
AB_START_SHIELD = 8
AB_CLEAVE_AOE = 9
AB_ARROW_SPLASH = 10
AB_BOMB_SPLASH = 11
AB_MORTAR_AOE = 12
AB_DEATH_BOMB = 13
AB_KO_BOMB = 14
AB_KNOCKBACK_SHOT = 15
AB_SIEGE_SPLASH = 16
AB_SPLIT_SHOT = 17
AB_CLOAK_MULTI = 18
AB_GHOST_INVIS = 19
AB_BOSS_DASH_CLOAK = 20
AB_DASH_STRIKE = 21
AB_CHAIN_DASH = 22
AB_ROCKET_FARTHEST = 23
AB_JUMP_SLAM = 24
AB_SUMMON_SKELETON = 25
AB_SOUL_CLEAVE = 26
AB_SHIELD_CLEAVE = 27
AB_CONE_SHRAPNEL = 28
AB_PIERCE_LINE = 29
AB_BOOMERANG_LINE = 30
AB_TESLA_SHOCK = 31
AB_ARCHER_FOCUS = 32
AB_ECHO_STRIKE = 33

_ABILITY_CODE_MAP: dict[str, int] = {
    "none": AB_NONE,
    "opener_crit": AB_OPENER_CRIT,
    "rapid_opener": AB_RAPID_OPENER,
    "frenzy_as": AB_FRENZY_AS,
    "rapid_ramp": AB_RAPID_RAMP,
    "heavy_strike": AB_HEAVY_STRIKE,
    "pancake_crit": AB_PANCAKE_CRIT,
    "shield_slam": AB_SHIELD_SLAM,
    "start_shield": AB_START_SHIELD,
    "cleave_aoe": AB_CLEAVE_AOE,
    "arrow_splash": AB_ARROW_SPLASH,
    "bomb_splash": AB_BOMB_SPLASH,
    "mortar_aoe": AB_MORTAR_AOE,
    "death_bomb": AB_DEATH_BOMB,
    "ko_bomb": AB_KO_BOMB,
    "knockback_shot": AB_KNOCKBACK_SHOT,
    "siege_splash": AB_SIEGE_SPLASH,
    "split_shot": AB_SPLIT_SHOT,
    "cloak_multi": AB_CLOAK_MULTI,
    "ghost_invis": AB_GHOST_INVIS,
    "boss_dash_cloak": AB_BOSS_DASH_CLOAK,
    "dash_strike": AB_DASH_STRIKE,
    "chain_dash": AB_CHAIN_DASH,
    "rocket_farthest": AB_ROCKET_FARTHEST,
    "jump_slam": AB_JUMP_SLAM,
    "summon_skeleton": AB_SUMMON_SKELETON,
    "soul_cleave": AB_SOUL_CLEAVE,
    "shield_cleave": AB_SHIELD_CLEAVE,
    "cone_shrapnel": AB_CONE_SHRAPNEL,
    "pierce_line": AB_PIERCE_LINE,
    "boomerang_line": AB_BOOMERANG_LINE,
    "tesla_shock": AB_TESLA_SHOCK,
    "archer_focus": AB_ARCHER_FOCUS,
    "echo_strike": AB_ECHO_STRIKE,
}

_CYCLIC_P0_CODES = frozenset({
    AB_SHIELD_SLAM,
    AB_KNOCKBACK_SHOT,
    AB_SIEGE_SPLASH,
    AB_SPLIT_SHOT,
    AB_CLOAK_MULTI,
    AB_GHOST_INVIS,
    AB_BOSS_DASH_CLOAK,
    AB_CHAIN_DASH,
    AB_ROCKET_FARTHEST,
    AB_SUMMON_SKELETON,
    AB_HEAVY_STRIKE,
    AB_PANCAKE_CRIT,
})

IT_MAIDENS_SHIELD = 1 << 0
IT_PRINCES_LANCE = 1 << 1
IT_LEGENDARY_LANCE = 1 << 2
IT_VALKYRIES_AXE = 1 << 3
IT_CAPE = 1 << 4
IT_DRAGON_SCALE = 1 << 5
IT_BATTLE_HEALER = 1 << 6
IT_CONTROLLER = 1 << 7
IT_LUMBERJACK = 1 << 8
IT_HOOK = 1 << 9
IT_DAGGER = 1 << 10
IT_LEGENDARY_SHIELD = 1 << 11
IT_LEGENDARY_AXE = 1 << 12
# S12 Duchess' Dagger: +20% damage, +1 range, +180% hit speed for the first 8 attacks each round.
DAGGER_BOOSTED_ATTACKS = 8
DAGGER_HIT_SPEED_MULT = 2.80

_ITEM_FLAG_MAP: dict[str, int] = {
    "maidens_shield": IT_MAIDENS_SHIELD,
    "princes_lance": IT_PRINCES_LANCE,
    "legendary_lance": IT_LEGENDARY_LANCE,
    "valkyries_axe": IT_VALKYRIES_AXE,
    "archer_queens_cape": IT_CAPE,
    "dragon_scale": IT_DRAGON_SCALE,
    "battle_healers_blessing": IT_BATTLE_HEALER,
    "controllers_enchantment": IT_CONTROLLER,
    "lumberjacks_jar": IT_LUMBERJACK,
    "fishermans_hook": IT_HOOK,
    "dagger": IT_DAGGER,
    "legendary_shield": IT_LEGENDARY_SHIELD,
    "legendary_axe": IT_LEGENDARY_AXE,
}

_TRAIT_ORDER = (
    "clan",
    "noble",
    "goblin",
    "undead",
    "forest",
    "ace",
    "warrior",
    "tank",
    "ranger",
    "superstar",
    "assassin",
    "blaster",
)
_TRAIT_IDX_MAP: dict[str, int] = {tid: idx for idx, tid in enumerate(_TRAIT_ORDER)}
_TRAIT_TIER_TABLE: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        sum(1 for th in TRAIT_SIM_SPECS[tid].thresholds if c >= th)
        for c in range(16)
    )
    for tid in _TRAIT_ORDER
)
_TRAIT_EFFECTS_TABLE: tuple[tuple[tuple[float, ...], ...], ...] = tuple(
    TRAIT_SIM_SPECS[tid].tier_effects for tid in _TRAIT_ORDER
)

TR_ASSASSIN = 1 << 10

UF_REGEN = 1 << 0
UF_TESLA = 1 << 1
UF_MORTAR = 1 << 2
UF_DASH_STRIKE = 1 << 3
UF_WARRIOR = 1 << 4
UF_BLASTER = 1 << 5
UF_CRIT = 1 << 6
UF_ITEMS = 1 << 7
UF_RANGER = 1 << 8
UF_LIFESTEAL = 1 << 9
_UF_ATK_MODS = UF_WARRIOR | UF_BLASTER | UF_CRIT | UF_RANGER

FT_INVIS = 1 << 0
FT_TESLA = 1 << 1
FT_CLAN = 1 << 2
FT_ITEMS = 1 << 3
FT_SHIELD = 1 << 4
FT_REGEN = 1 << 5
FT_STUN = 1 << 6
FT_DYN_AS = 1 << 7
FT_ON_KO = 1 << 8
FT_DTM = 1 << 9
FT_CAPE = 1 << 10
FT_ECHO = 1 << 11
FT_CLAN_CAPE = FT_CLAN | FT_CAPE
FT_COMPLEX_SIM = FT_INVIS | FT_TESLA | FT_ITEMS | FT_REGEN | FT_ECHO

_AB_TUPLE = tuple[int, int, float, float, float, float, float]
_FAST_TROOP_ENTRY = tuple[
    str, int, int, int, int, int, _AB_TUPLE, int, int,
    bool, bool, bool, float, int, float, tuple[float, ...], tuple[float, ...]
]
_FAST_TROOPS: dict[str, _FAST_TROOP_ENTRY] = {}
_FAST_BUILDINGS: dict[str, _FAST_TROOP_ENTRY] = {}

_troop_counter = 0


def _make_fast_entry(spec: TroopSimSpec, is_bld_spec: bool) -> _FAST_TROOP_ENTRY:
    global _troop_counter
    tid_int = _troop_counter
    _troop_counter += 1
    t_data = TROOPS.get(spec.troop_id)
    cost = t_data.cost if t_data is not None else 2
    o_idx = _TRAIT_IDX_MAP.get(t_data.origin, -1) if (t_data is not None and not is_bld_spec) else -1
    r_idx = _TRAIT_IDX_MAP.get(t_data.role_trait, -1) if (t_data is not None and not is_bld_spec) else -1
    t_mask = 0
    if o_idx >= 0:
        t_mask |= 1 << o_idx
    if r_idx >= 0:
        t_mask |= 1 << r_idx
    code = _ABILITY_CODE_MAP.get(spec.ability_type, AB_NONE)
    ps = spec.ability_params
    p0 = ps[0] if len(ps) > 0 else 0.0
    p1 = ps[1] if len(ps) > 1 else 0.0
    p2 = ps[2] if len(ps) > 2 else 0.0
    p3 = ps[3] if len(ps) > 3 else 0.0
    is_sum = spec.troop_id in ("witch", "skeleton_king", "tombstone")
    if code in _CYCLIC_P0_CODES:
        period = int(p0)
    elif code in (AB_START_SHIELD, AB_SHIELD_CLEAVE):
        period = int(p1)
    else:
        period = 0
    if code == AB_BOOMERANG_LINE:
        base_scale = p1 * 2.0
    elif code in (AB_CONE_SHRAPNEL, AB_OPENER_CRIT):
        base_scale = p0
    elif code in (AB_SHIELD_SLAM, AB_SHIELD_CLEAVE):
        base_scale = p2
    else:
        base_scale = p1
    ab_tuple: _AB_TUPLE = (code, period, p0, p1, p2, p3, base_scale)
    can_inv = code in (AB_CLOAK_MULTI, AB_GHOST_INVIS, AB_BOSS_DASH_CLOAK, AB_TESLA_SHOCK)
    uf_base = 0
    ft_base = FT_INVIS if can_inv else 0
    if code in (AB_START_SHIELD, AB_SHIELD_CLEAVE, AB_SHIELD_SLAM, AB_BOSS_DASH_CLOAK):
        ft_base |= FT_SHIELD
    elif code == AB_TESLA_SHOCK:
        uf_base |= UF_TESLA
        ft_base |= FT_TESLA
    elif code == AB_DASH_STRIKE:
        uf_base |= UF_DASH_STRIKE
        ft_base |= FT_STUN
    elif code == AB_MORTAR_AOE:
        uf_base |= UF_MORTAR
    elif code == AB_ECHO_STRIKE:
        ft_base |= FT_ECHO | FT_ON_KO
    if code in (AB_KNOCKBACK_SHOT, AB_ROCKET_FARTHEST, AB_JUMP_SLAM, AB_DEATH_BOMB):
        ft_base |= FT_STUN
    if code in (AB_DEATH_BOMB, AB_KO_BOMB):
        ft_base |= FT_ON_KO
    s_hps = tuple(spec.hp * (spec.star_hp_mult ** s) for s in range(5))
    s_dmgs = tuple(spec.damage * (spec.star_dmg_mult ** s) for s in range(5))
    if reference := _reference.get(spec.troop_id):
        s_hps = tuple(reference["hp"]) + s_hps[4:]
        s_dmgs = tuple(reference["damage"]) + s_dmgs[4:]
    atk_hs = spec.hit_speed if spec.hit_speed < 90.0 else 99.0
    return (
        spec.troop_id, tid_int, cost, o_idx, r_idx, t_mask, ab_tuple, uf_base, ft_base,
        is_sum, spec.is_building, spec.non_combatant, atk_hs, spec.range, spec.move_speed,
        s_hps, s_dmgs,
    )


for _tid, _tspec in TROOP_SIM_SPECS.items():
    _FAST_TROOPS[_tid] = _make_fast_entry(_tspec, False)
for _bid, _bspec in BUILDING_SIM_SPECS.items():
    _FAST_BUILDINGS[_bid] = _make_fast_entry(_bspec, True)

_UNKNOWN_TROOP_ENTRY = _FAST_TROOPS["unknown"]

_FAST_ITEM_ENTRY = tuple[ItemSimSpec, int, int]
_FAST_ITEMS: dict[str, _FAST_ITEM_ENTRY] = {}
for _iid, _ispec in ITEM_SIM_SPECS.items():
    _gt = _ispec.granted_trait
    _FAST_ITEMS[_iid] = (_ispec, _ITEM_FLAG_MAP.get(_iid, 0), _TRAIT_IDX_MAP.get(_gt, -1) if _gt else -1)
_UNKNOWN_ITEM_ENTRY = _FAST_ITEMS["unknown_item"]

_ZERO_F = (0.0,) * 28
_ZERO_I = (0,) * 28
_ONE_F = (1.0,) * 28
_SKEL_AB: _AB_TUPLE = (AB_NONE, 0, 0.0, 0.0, 0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# Compilation Helpers
# ---------------------------------------------------------------------------


def _unpack_rc(coord: Any) -> tuple[int, int]:
    if type(coord) is tuple:
        return int(coord[0]), int(coord[1])
    return int(coord.row), int(coord.col)


def _normalize_tile_dict(tiles: Mapping[Any, str] | None) -> dict[tuple[int, int], str]:
    if not tiles:
        return {}
    out: dict[tuple[int, int], str] = {}
    for k, v in tiles.items():
        nt = normalize_tile_id(v)
        if nt is not None:
            out[_unpack_rc(k)] = nt
    return out


class _CompiledArena:
    __slots__ = (
        "n_total", "n_real", "alive_combat_a", "alive_combat_b", "last_stand_active",
        "has_cursed", "feat_mask", "use_fast_core", "init_occ0", "init_occ1", "nc_mask", "bld_or_sum_mask",
        "troop_ids", "team", "is_noncombat", "is_building", "is_summon",
        "rng", "mv_int", "mv_us", "ab_specs",
        "ab_mult", "u_flags", "item_flags", "lifesteal", "crit_p", "crit_mult",
        "blaster_bonus", "warrior_stack_bonus", "ranger_stack_bonus", "clan_heal_ratio",
        "regen_rate", "cursed_mask", "init_hp", "init_max_hp", "init_shield",
        "init_dmg", "init_atk_int", "init_atk_us", "init_pos", "init_next_t", "init_next_us", "init_invis_until",
        "init_dmg_taken_mult", "init_dmg_out_mult", "init_alive0", "init_alive1", "init_summon_slots",
        "init_clan_trig", "init_next_spec", "u_move", "u_atk", "fast_ctx",
    )

    def __init__(self, *args: Any) -> None:
        (
            self.n_total, self.n_real, self.alive_combat_a, self.alive_combat_b, self.last_stand_active,
            self.has_cursed, self.feat_mask, self.use_fast_core, self.init_occ0, self.init_occ1, self.nc_mask, self.bld_or_sum_mask,
            self.troop_ids, self.team, self.is_noncombat, self.is_building, self.is_summon,
            self.rng, self.mv_int, self.mv_us, self.ab_specs,
            self.ab_mult, self.u_flags, self.item_flags, self.lifesteal, self.crit_p, self.crit_mult,
            self.blaster_bonus, self.warrior_stack_bonus, self.ranger_stack_bonus, self.clan_heal_ratio,
            self.regen_rate, self.cursed_mask, self.init_hp, self.init_max_hp, self.init_shield,
            self.init_dmg, self.init_atk_int, self.init_atk_us, self.init_pos, self.init_next_t, self.init_next_us, self.init_invis_until,
            self.init_dmg_taken_mult, self.init_dmg_out_mult, self.init_alive0, self.init_alive1, self.init_summon_slots,
            self.init_clan_trig, self.init_next_spec, self.u_move, self.u_atk, self.fast_ctx,
        ) = args


class _SimBox:
    __slots__ = (
        "aa", "ab", "fk", "la", "lb", "occ0", "occ1",
        "ar", "a0", "a1", "hp", "sh", "pos", "tgt", "hits",
        "nt", "ai", "inv", "dom", "ch", "cu",
    )

    def __init__(
        self,
        aa: int, ab: int, fk: str | None, la: bool, lb: bool, occ0: int, occ1: int,
        ar: _CompiledArena, a0: list[int], a1: list[int], hp: list[float], sh: Any,
        pos: list[int], tgt: list[int], hits: list[int], nt: list[float], ai: list[float],
        inv: Any, dom: Any, ch: list[int], cu: list[int],
    ) -> None:
        self.aa = aa; self.ab = ab; self.fk = fk; self.la = la; self.lb = lb
        self.occ0 = occ0; self.occ1 = occ1
        self.ar = ar; self.a0 = a0; self.a1 = a1; self.hp = hp; self.sh = sh
        self.pos = pos; self.tgt = tgt; self.hits = hits; self.nt = nt; self.ai = ai
        self.inv = inv; self.dom = dom; self.ch = ch; self.cu = cu


def _find_open_hex_near(center: int, occ_all: int) -> int:
    for nb in NEIGHBORS[center]:
        if (occ_all & HEX_BIT[nb]) == 0:
            return nb
    best_h = -1
    best_d = 99
    d_row = DIST[center]
    for h in range(ARENA_CELLS):
        if (occ_all & HEX_BIT[h]) == 0 and d_row[h] < best_d:
            best_d = d_row[h]
            best_h = h
    return best_h


def _compile_setup(
    our_units: Iterable[SimUnit],
    opp_units: Iterable[SimUnit],
    modifier: str | None,
    our_tiles: Mapping[Any, str] | None,
    opp_tiles: Mapping[Any, str] | None,
    our_traits: Mapping[str, int] | None,
    opp_traits: Mapping[str, int] | None,
) -> _CompiledArena:
    our_list = our_units if (type(our_units) is list or type(our_units) is tuple) else tuple(our_units)
    opp_list = opp_units if (type(opp_units) is list or type(opp_units) is tuple) else tuple(opp_units)
    n_our = len(our_list)
    n_opp = len(opp_list)
    n_real = n_our + n_opp

    norm_mod = normalize_modifier_id(modifier) if modifier else None
    our_tile_map = _normalize_tile_dict(our_tiles) if our_tiles else None
    opp_tile_map = _normalize_tile_dict(opp_tiles) if opp_tiles else None

    entries: list[_FAST_TROOP_ENTRY] = [None] * n_real  # type: ignore[list-item]
    summoner_indices: list[int] = []
    ft_troops = _FAST_TROOPS
    ft_blds = _FAST_BUILDINGS

    troop_ids = [""] * n_real
    team = [0] * n_our + [1] * n_opp
    is_noncombat: Any = None
    is_building: Any = None
    is_summon: Any = None
    nc_mask = 0
    bld_or_sum_mask = 0
    hp = [0.0] * n_real
    max_hp = [0.0] * n_real
    shield: Any = None
    dmg = [0.0] * n_real
    atk_int = [99.0] * n_real
    rng = [1] * n_real
    mv_int = [0.0] * n_real
    pos = [-1] * n_real
    next_t: Any = None
    invis_until: Any = None
    dmg_taken_mult: Any = None
    dmg_out_mult: Any = None
    u_flags: Any = None
    item_flags: Any = None
    lifesteal: Any = None
    crit_p: Any = None
    crit_mult: Any = None
    ab_specs: list[_AB_TUPLE] = [_SKEL_AB] * n_real
    ab_mult: Any = None
    blaster_bonus: Any = None
    warrior_stack_bonus: Any = None
    ranger_stack_bonus: Any = None
    clan_heal_ratio: Any = None
    regen_rate: Any = None
    cursed_mask: Any = None

    unit_tiles: list[str | None] | None = None
    unit_trait_mask = [0] * n_real
    occ0 = 0
    occ1 = 0
    alive0 = list(range(n_our))
    alive1 = list(range(n_our, n_real))

    alive_combat_a = n_our
    alive_combat_b = n_opp
    has_cursed = False
    has_hook = False
    feat_mask = 0

    our_counts = [0] * 12
    opp_counts = [0] * 12
    our_cand_mask = 0
    opp_cand_mask = 0
    p2g = PLAYER_TO_GLOBAL
    o2g = OPP_TO_GLOBAL
    hbit = HEX_BIT
    has_any_tiles = our_tile_map is not None or opp_tile_map is not None

    i = 0
    for tm, u_seq, to_glob, c_arr, tmap in (
        (0, our_list, p2g, our_counts, our_tile_map),
        (1, opp_list, o2g, opp_counts, opp_tile_map),
    ):
        seen_tm = 0
        cand_m = 0
        occ_tm = 0
        for u in u_seq:
            tid_raw = u.troop_id
            if u.is_building:
                ent = ft_blds.get(tid_raw)
            else:
                ent = ft_troops.get(tid_raw) or ft_blds.get(tid_raw)
            if ent is None:
                norm = _normalize_id(tid_raw)
                ent = ft_blds.get(norm) or ft_troops.get(norm) or _UNKNOWN_TROOP_ENTRY
            entries[i] = ent
            (
                sp_tid, tid_int, _u_cost, o_idx, r_idx, tr_mask, ab_t, uf, ft_b,
                is_sum_u, sp_is_bld, sp_is_nc, sp_hs, sp_rng, sp_mv, s_hps, s_dmgs,
            ) = ent
            if is_sum_u:
                summoner_indices.append(i)

            troop_ids[i] = sp_tid if sp_tid != "unknown" else (tid_raw or "unknown")
            stars = u.stars
            if not (1 <= stars <= 4):
                stars = 1 if stars < 1 else 4

            is_bld = u.is_building or sp_is_bld
            if is_bld:
                if is_building is None:
                    is_building = [0] * n_real
                is_building[i] = 1
                bld_or_sum_mask |= 1 << i
            if sp_is_nc:
                if is_noncombat is None:
                    is_noncombat = [0] * n_real
                is_noncombat[i] = 1
                nc_mask |= 1 << i
                if tm == 0:
                    alive_combat_a -= 1
                else:
                    alive_combat_b -= 1

            rc = u.coord
            r0, c0 = rc if type(rc) is tuple else (rc.row, rc.col)
            if not (0 <= r0 < 4):
                r0 = 0 if r0 < 0 else 3
            if not (0 <= c0 < 5):
                c0 = 0 if c0 < 0 else 4
            g_idx = to_glob[r0 * 5 + c0]
            occ_all_now = occ_tm if tm == 0 else (occ0 | occ_tm)
            if (occ_all_now & hbit[g_idx]) != 0:
                g_idx = _find_open_hex_near(g_idx, occ_all_now)
            pos[i] = g_idx
            if g_idx >= 0:
                occ_tm |= hbit[g_idx]

            if u.tile is not None or has_any_tiles:
                tv = normalize_tile_id(u.tile) if u.tile else None
                if tv is None and tmap:
                    tv = tmap.get((r0, c0))
                if tv is not None:
                    if unit_tiles is None:
                        unit_tiles = [None] * n_real
                    unit_tiles[i] = tv

            if not is_bld and (o_idx >= 0 or r_idx >= 0):
                t_bit = 1 << tid_int
                if (seen_tm & t_bit) == 0:
                    seen_tm |= t_bit
                    if o_idx >= 0:
                        c_arr[o_idx] += 1
                        if c_arr[o_idx] == 2:
                            cand_m |= 1 << o_idx
                    if r_idx >= 0 and r_idx != o_idx:
                        c_arr[r_idx] += 1
                        if c_arr[r_idx] == 2:
                            cand_m |= 1 << r_idx

            s_hp = s_hps[stars - 1]
            s_dmg = s_dmgs[stars - 1]
            if u.card_level and not is_bld:
                scale = card_level_scale(u.card_level)
                s_hp *= scale
                s_dmg *= scale
            s_as = 1.0
            s_sh = 0.0
            s_dr = 0.0
            it_f = 0

            if u.items:
                for raw_it in u.items:
                    ient = _FAST_ITEMS.get(raw_it)
                    if ient is None:
                        ient = _FAST_ITEMS.get(_normalize_id(raw_it), _UNKNOWN_ITEM_ENTRY)
                    ispec, iflag, gt_idx = ient
                    s_hp *= ispec.hp_mult
                    s_dmg *= ispec.dmg_mult
                    s_as *= ispec.as_mult
                    s_sh += ispec.shield_ratio
                    if ispec.lifesteal > 0.0:
                        if lifesteal is None:
                            lifesteal = [0.0] * n_real
                        lifesteal[i] += ispec.lifesteal
                        uf |= UF_LIFESTEAL
                    if ispec.crit_chance > 0.0:
                        if crit_p is None:
                            crit_p = [0.0] * n_real
                            crit_mult = [1.60] * n_real
                        crit_p[i] += ispec.crit_chance
                        if ispec.crit_mult > crit_mult[i]:
                            crit_mult[i] = ispec.crit_mult
                        uf |= UF_CRIT
                    if ispec.dmg_reduction > 0.0:
                        s_dr = 1.0 - (1.0 - s_dr) * (1.0 - ispec.dmg_reduction)
                    if ispec.ability_mult != 1.0:
                        if ab_mult is None:
                            ab_mult = [1.0] * n_real
                        ab_mult[i] *= ispec.ability_mult
                    if gt_idx >= 0:
                        gt_bit = 1 << gt_idx
                        if (tr_mask & gt_bit) == 0:
                            tr_mask |= gt_bit
                            c_arr[gt_idx] += 1
                            if c_arr[gt_idx] >= 2:
                                cand_m |= gt_bit
                    it_f |= iflag
                if it_f:
                    if item_flags is None:
                        item_flags = [0] * n_real
                    item_flags[i] = it_f
                    uf |= UF_ITEMS
                    feat_mask |= FT_ITEMS
                    if (it_f & IT_CAPE) != 0:
                        feat_mask |= FT_CAPE | FT_INVIS | FT_DYN_AS
                    if (it_f & IT_BATTLE_HEALER) != 0:
                        feat_mask |= FT_ON_KO
                    if (it_f & IT_HOOK) != 0:
                        has_hook = True
                        feat_mask |= FT_STUN
                    if (it_f & (IT_PRINCES_LANCE | IT_LEGENDARY_LANCE | IT_CONTROLLER)) != 0:
                        feat_mask |= FT_STUN
                    if (it_f & IT_LUMBERJACK) != 0:
                        feat_mask |= FT_DYN_AS | FT_ON_KO

            unit_trait_mask[i] = tr_mask
            hp[i] = s_hp
            max_hp[i] = s_hp
            dmg[i] = s_dmg
            atk_int[i] = sp_hs / s_as if sp_hs < 90.0 else 99.0
            rng[i] = sp_rng + 1 if (it_f & IT_DAGGER) != 0 else sp_rng
            mv_int[i] = sp_mv
            if s_sh > 0.0:
                if shield is None:
                    shield = [0.0] * n_real
                shield[i] = s_hp * s_sh
                feat_mask |= FT_SHIELD
            if s_dr > 0.0 and (it_f & IT_MAIDENS_SHIELD) == 0:
                if dmg_taken_mult is None:
                    dmg_taken_mult = [1.0] * n_real
                dmg_taken_mult[i] = 1.0 - s_dr

            ab_specs[i] = ab_t
            feat_mask |= ft_b
            code = ab_t[0]
            if code == AB_ARCHER_FOCUS:
                af_req = float(max(3, 7 - stars))
                af_mult = ab_t[4] if stars == 4 else ab_t[3]
                ab_specs[i] = (AB_ARCHER_FOCUS, 0, af_req, af_mult, 0.0, 0.0, af_mult)
            elif code == AB_ECHO_STRIKE:
                echo_delay = ab_t[2 + min(3, stars - 1)]
                if next_t is None:
                    next_t = [0.06 if (is_noncombat is None or is_noncombat[k] == 0) else 1e9 for k in range(n_real)]
                next_t[i] = echo_delay
                atk_int[i] = 99.0
                ab_specs[i] = (AB_ECHO_STRIKE, 1 if stars == 4 else 0, echo_delay, 0.0, 0.0, 0.0, 0.0)
            elif code in (AB_START_SHIELD, AB_SHIELD_CLEAVE):
                if shield is None:
                    shield = [0.0] * n_real
                shield[i] += s_hp * ab_t[2]
            if uf:
                if u_flags is None:
                    u_flags = [0] * n_real
                u_flags[i] = uf
            i += 1
        if tm == 0:
            occ0 = occ_tm
            our_cand_mask = cand_m
        else:
            occ1 = occ_tm
            opp_cand_mask = cand_m

    n_summons = 2 * len(summoner_indices)
    n_total = n_real + n_summons
    if n_summons:
        ext_f = [0.0] * n_summons
        ext_i = [0] * n_summons
        ext_one = [1.0] * n_summons
        troop_ids.extend([""] * n_summons)
        team.extend(ext_i)
        hp.extend(ext_f)
        max_hp.extend(ext_f)
        dmg.extend(ext_f)
        atk_int.extend(ext_f)
        rng.extend([1] * n_summons)
        mv_int.extend([0.45] * n_summons)
        pos.extend([-1] * n_summons)
        ab_specs.extend([_SKEL_AB] * n_summons)
        if is_noncombat is not None: is_noncombat.extend(ext_i)
        if is_building is not None: is_building.extend(ext_i)
        if next_t is not None: next_t.extend([1e9] * n_summons)
        if shield is not None: shield.extend(ext_f)
        if dmg_taken_mult is not None: dmg_taken_mult.extend(ext_one)
        if dmg_out_mult is not None: dmg_out_mult.extend(ext_one)
        if u_flags is not None: u_flags.extend(ext_i)
        if item_flags is not None: item_flags.extend(ext_i)
        if lifesteal is not None: lifesteal.extend(ext_f)
        if crit_p is not None: crit_p.extend(ext_f); crit_mult.extend(ext_one)
        if ab_mult is not None: ab_mult.extend(ext_one)

    if our_traits:
        for k, v in our_traits.items():
            idx_t = _TRAIT_IDX_MAP.get(k)
            if idx_t is None:
                idx_t = _TRAIT_IDX_MAP.get(_normalize_id(k))
            if idx_t is not None:
                iv = int(v)
                our_counts[idx_t] = iv
                if iv >= 2: our_cand_mask |= 1 << idx_t
                else: our_cand_mask &= ~(1 << idx_t)
    if opp_traits:
        for k, v in opp_traits.items():
            idx_t = _TRAIT_IDX_MAP.get(k)
            if idx_t is None:
                idx_t = _TRAIT_IDX_MAP.get(_normalize_id(k))
            if idx_t is not None:
                iv = int(v)
                opp_counts[idx_t] = iv
                if iv >= 2: opp_cand_mask |= 1 << idx_t
                else: opp_cand_mask &= ~(1 << idx_t)

    assn_tiers = [0, 0]
    for tm, c_arr, cand_m, explicit in ((0, our_counts, our_cand_mask, our_traits), (1, opp_counts, opp_cand_mask, opp_traits)):
        if cand_m == 0:
            continue
        start = 0 if tm == 0 else n_our
        end = n_our if tm == 0 else n_real
        u_seq = our_list if tm == 0 else opp_list
        u_off = 0 if tm == 0 else n_our
        m_rem = cand_m
        while m_rem:
            lsb = m_rem & -m_rem
            tr_idx = lsb.bit_length() - 1
            m_rem ^= lsb
            cnt = c_arr[tr_idx]
            tier = _TRAIT_TIER_TABLE[tr_idx][cnt if cnt < 16 else 15]
            if tier <= 0:
                continue
            if tr_idx == 10:
                assn_tiers[tm] = tier
                continue
            if tr_idx == 3 and _TRAIT_EFFECTS_TABLE[3][tier - 1][0] <= 0.0:
                # Season 12 Undead: permanent per-death HP/damage stacks on own Undead troops.
                und_b = _TRAIT_EFFECTS_TABLE[3][tier - 1][1]
                for j in range(start, end):
                    if (is_building is None or not is_building[j]) and (unit_trait_mask[j] & lsb):
                        max_hp[j] *= (1.0 + und_b); hp[j] *= (1.0 + und_b); dmg[j] *= (1.0 + und_b)
                continue
            if tr_idx == 3:
                n_curses, curse_amp = _TRAIT_EFFECTS_TABLE[3][tier - 1]
                e_start = n_our if tm == 0 else 0
                e_end = n_real if tm == 0 else n_our
                enemies_c = [e for e in range(e_start, e_end) if is_noncombat is None or is_noncombat[e] == 0]
                enemies_c.sort(key=lambda e: (-max_hp[e], e))
                if dmg_taken_mult is None:
                    dmg_taken_mult = [1.0] * n_total
                for e in enemies_c[: int(n_curses)]:
                    dmg_taken_mult[e] *= (1.0 + curse_amp)
                continue

            matched = [j for j in range(start, end) if (is_building is None or not is_building[j]) and (unit_trait_mask[j] & lsb)]
            if not matched and explicit and _TRAIT_ORDER[tr_idx] in explicit:
                matched = [j for j in range(start, end) if (is_noncombat is None or not is_noncombat[j]) and (is_building is None or not is_building[j])]
            if not matched:
                continue

            eff = _TRAIT_EFFECTS_TABLE[tr_idx][tier - 1]
            if tr_idx == 0:
                as_b, h_r = eff
                feat_mask |= FT_CLAN
                if clan_heal_ratio is None:
                    clan_heal_ratio = [0.0] * n_total
                for j in matched:
                    atk_int[j] /= (1.0 + as_b)
                    clan_heal_ratio[j] = h_r
            elif tr_idx == 1:
                dr_v, dmg_v, adj_v = eff
                for j in matched:
                    rcj = u_seq[j - u_off].coord
                    orig_r = rcj[0] if type(rcj) is tuple else rcj.row
                    if adj_v <= 0.0:
                        # Season 12 Noble: every Noble gets both bonuses, no adjacency term.
                        if dmg_taken_mult is None: dmg_taken_mult = [1.0] * n_total
                        if dmg_out_mult is None: dmg_out_mult = [1.0] * n_total
                        dmg_taken_mult[j] *= (1.0 - dr_v)
                        dmg_out_mult[j] *= (1.0 + dmg_v)
                        continue
                    if orig_r <= 1:
                        if dmg_taken_mult is None: dmg_taken_mult = [1.0] * n_total
                        dmg_taken_mult[j] *= (1.0 - dr_v)
                    else:
                        if dmg_out_mult is None: dmg_out_mult = [1.0] * n_total
                        dmg_out_mult[j] *= (1.0 + dmg_v)
                    adj_cnt = 0
                    pj = pos[j]
                    if pj >= 0:
                        for k in matched:
                            if k != j and pos[k] >= 0 and DIST[pj][pos[k]] == 1:
                                adj_cnt += 1
                    if adj_cnt > 0:
                        mult_adj = 1.0 + adj_v * adj_cnt
                        max_hp[j] *= mult_adj; hp[j] *= mult_adj; dmg[j] *= mult_adj
            elif tr_idx == 2:
                as_b, mv_b = eff
                for j in matched:
                    atk_int[j] /= (1.0 + as_b)
                    if mv_int[j] > 0.0: mv_int[j] /= (1.0 + mv_b)
            elif tr_idx == 4:
                hp_b, reg_b = eff
                if reg_b <= 0.0:
                    # Season 12 Forest: hit-speed bonus (stored in the first slot).
                    for j in matched:
                        atk_int[j] /= (1.0 + hp_b)
                    continue
                feat_mask |= FT_REGEN
                if regen_rate is None: regen_rate = [0.0] * n_total
                if u_flags is None: u_flags = [0] * n_total
                for j in matched:
                    max_hp[j] *= (1.0 + hp_b); hp[j] = max_hp[j]
                    regen_rate[j] = reg_b * 0.5; u_flags[j] |= UF_REGEN
            elif tr_idx == 5:
                all_b, cap_b, cap_ls = eff
                if dmg_out_mult is None: dmg_out_mult = [1.0] * n_total
                if lifesteal is None: lifesteal = [0.0] * n_total
                if u_flags is None: u_flags = [0] * n_total
                cap_idx = matched[0]
                best_key = (u_seq[cap_idx - u_off].stars, entries[cap_idx][2], -cap_idx)
                for idx_m in matched[1:]:
                    k_m = (u_seq[idx_m - u_off].stars, entries[idx_m][2], -idx_m)
                    if k_m > best_key: best_key = k_m; cap_idx = idx_m
                for j in matched:
                    if j == cap_idx:
                        dmg_out_mult[j] *= (1.0 + cap_b); lifesteal[j] += cap_ls; u_flags[j] |= UF_LIFESTEAL
                    else:
                        dmg_out_mult[j] *= (1.0 + all_b)
                        if cap_ls >= cap_b > 0.0:
                            # Season 12 Ace: every Ace heals the same share as its damage bonus.
                            lifesteal[j] += all_b; u_flags[j] |= UF_LIFESTEAL
            elif tr_idx == 6:
                base_b, stack_b, _ = eff
                if stack_b <= 0.0:
                    # Season 12 Warrior: delayed hit/move speed, folded to a fight-average hit speed.
                    for j in matched:
                        atk_int[j] /= (1.0 + base_b)
                        if mv_int[j] > 0.0: mv_int[j] /= (1.0 + base_b)
                    continue
                if dmg_out_mult is None: dmg_out_mult = [1.0] * n_total
                if warrior_stack_bonus is None: warrior_stack_bonus = [0.0] * n_total
                if u_flags is None: u_flags = [0] * n_total
                for j in matched:
                    dmg_out_mult[j] *= (1.0 + base_b); warrior_stack_bonus[j] = stack_b; u_flags[j] |= UF_WARRIOR
            elif tr_idx == 7:
                sh_b, dr_b = eff
                feat_mask |= FT_SHIELD
                if shield is None: shield = [0.0] * n_total
                if dmg_taken_mult is None: dmg_taken_mult = [1.0] * n_total
                for j in matched:
                    shield[j] += max_hp[j] * sh_b; dmg_taken_mult[j] *= (1.0 - dr_b)
            elif tr_idx == 8:
                as_step, _ = eff
                if ranger_stack_bonus is None: ranger_stack_bonus = [0.0] * n_total
                if u_flags is None: u_flags = [0] * n_total
                for j in matched:
                    ranger_stack_bonus[j] = as_step; u_flags[j] |= UF_RANGER
            elif tr_idx == 9:
                _, ab_b = eff
                if ab_mult is None: ab_mult = [1.0] * n_total
                for j in matched:
                    ab_mult[j] *= (1.0 + ab_b)
                    cj, per, p0j, p1j, p2j, p3j, bsj = ab_specs[j]
                    if per > 2: per -= 1
                    if cj in _CYCLIC_P0_CODES or cj in (AB_DASH_STRIKE, AB_JUMP_SLAM):
                        if p0j > 2.0: p0j = max(2.0, p0j - 1.0)
                    elif cj in (AB_START_SHIELD, AB_SHIELD_CLEAVE):
                        if p1j > 2.0: p1j = max(2.0, p1j - 1.0)
                    elif cj == AB_SOUL_CLEAVE:
                        if p2j > 2.0: p2j = max(2.0, p2j - 1.0)
                    ab_specs[j] = (cj, per, p0j, p1j, p2j, p3j, bsj)
            elif tr_idx == 11:
                rng_b, dist_b = eff
                if blaster_bonus is None: blaster_bonus = [0.0] * n_total
                if u_flags is None: u_flags = [0] * n_total
                for j in matched:
                    rng[j] += int(rng_b); blaster_bonus[j] = dist_b; u_flags[j] |= UF_BLASTER

    if norm_mod == "monster_drink":
        for tm in (0, 1):
            start = 0 if tm == 0 else n_our
            end = n_our if tm == 0 else n_real
            low_i = -1; low_hp = 1e18
            for j in range(start, end):
                if (is_noncombat is None or is_noncombat[j] == 0) and (is_building is None or is_building[j] == 0) and max_hp[j] < low_hp:
                    low_hp = max_hp[j]; low_i = j
            if low_i != -1:
                max_hp[low_i] *= 2.0; hp[low_i] = max_hp[low_i]; dmg[low_i] *= 1.50

    if unit_tiles is not None:
        for i in range(n_real):
            tv = unit_tiles[i]
            if tv == "invisibility":
                if invis_until is None: invis_until = [0.0] * n_total
                invis_until[i] = 5.0; feat_mask |= FT_INVIS
            elif tv == "cursed":
                if cursed_mask is None: cursed_mask = [0] * n_total
                cursed_mask[i] = 1; has_cursed = True; feat_mask |= FT_ON_KO

    if assn_tiers[0] > 0 or assn_tiers[1] > 0 or unit_tiles is not None:
        for tm in (0, 1):
            start = 0 if tm == 0 else n_our
            end = n_our if tm == 0 else n_real
            assn_t = assn_tiers[tm]
            if assn_t > 0:
                assn_cp, assn_cm = _TRAIT_EFFECTS_TABLE[10][assn_t - 1]
                if crit_p is None: crit_p = [0.0] * n_total; crit_mult = [1.60] * n_total
                if u_flags is None: u_flags = [0] * n_total
            else:
                assn_cp, assn_cm = 0.0, 1.75
            for j in range(start, end):
                if (is_building is not None and is_building[j]) or (is_noncombat is not None and is_noncombat[j]):
                    continue
                is_assn = (unit_trait_mask[j] & TR_ASSASSIN) != 0
                if assn_t > 0 and is_assn:
                    crit_p[j] += assn_cp
                    if assn_cm > crit_mult[j]: crit_mult[j] = assn_cm
                    u_flags[j] |= UF_CRIT
                has_jump = unit_tiles is not None and unit_tiles[j] == "jump"
                if (has_jump or (assn_t > 0 and is_assn)) and pos[j] >= 0:
                    c_col = pos[j] % 5
                    order = _PLAYER_JUMP_ORDER[c_col] if tm == 0 else _OPP_JUMP_ORDER[c_col]
                    occ_all = occ0 | occ1
                    for target_h in order:
                        if (occ_all & hbit[target_h]) == 0:
                            old_b = hbit[pos[j]]; new_b = hbit[target_h]
                            if tm == 0: occ0 = (occ0 ^ old_b) | new_b
                            else: occ1 = (occ1 ^ old_b) | new_b
                            pos[j] = target_h; break

    if has_hook:
        for i in range(n_real):
            if (item_flags[i] & IT_HOOK) != 0 and pos[i] >= 0 and (is_noncombat is None or not is_noncombat[i]):
                tm = team[i]; e_start = n_our if tm == 0 else 0; e_end = n_real if tm == 0 else n_our
                pi = pos[i]; best_e = -1; best_d = -1
                for e in range(e_start, e_end):
                    if (is_building is not None and is_building[e]) or (is_noncombat is not None and is_noncombat[e]) or pos[e] < 0:
                        continue
                    de = DIST[pi][pos[e]]
                    if de > best_d: best_d = de; best_e = e
                if best_e != -1 and best_d > 1:
                    occ_all = occ0 | occ1
                    for nb in NEIGHBORS[pi]:
                        if (occ_all & hbit[nb]) == 0:
                            old_b = hbit[pos[best_e]]; new_b = hbit[nb]
                            if team[best_e] == 0: occ0 = (occ0 ^ old_b) | new_b
                            else: occ1 = (occ1 ^ old_b) | new_b
                            pos[best_e] = nb
                            if next_t is None:
                                next_t = [0.06 if (is_noncombat is None or is_noncombat[k] == 0) else 1e9 for k in range(n_total)]
                            if next_t[best_e] < 1.0: next_t[best_e] = 1.0
                            break

    summon_slots: list[tuple[int, ...]] | None = None
    if summoner_indices:
        summon_slots = [() for _ in range(n_total)]
        is_summon = [0] * n_total
        s_cursor = n_real
        for s_idx in summoner_indices:
            s_a = s_cursor; s_b = s_cursor + 1; s_cursor += 2
            summon_slots[s_idx] = (s_a, s_b)
            tm = team[s_idx]
            sk_hp = max(120.0, max_hp[s_idx] * 0.32)
            sk_dmg = max(35.0, dmg[s_idx] * 0.35)
            for sk in (s_a, s_b):
                troop_ids[sk] = "skeleton"; team[sk] = tm; is_summon[sk] = 1
                bld_or_sum_mask |= 1 << sk
                hp[sk] = 0.0; max_hp[sk] = sk_hp; dmg[sk] = sk_dmg
                atk_int[sk] = 1.00; rng[sk] = 1; mv_int[sk] = 0.45

    if ab_mult is not None:
        for k in range(n_real):
            amk = ab_mult[k]
            if amk != 1.0:
                ck, per, p0k, p1k, p2k, p3k, bsk = ab_specs[k]
                ab_specs[k] = (ck, per, p0k, p1k, p2k, p3k, bsk * amk)

    if (feat_mask & FT_INVIS) != 0 and invis_until is None:
        invis_until = [0.0] * n_total
    if (feat_mask & FT_SHIELD) != 0 and shield is None:
        shield = [0.0] * n_total
    if dmg_taken_mult is not None:
        feat_mask |= FT_DTM
    if next_t is None:
        if nc_mask == 0 and n_summons == 0:
            next_t = [0.06] * n_real
        else:
            next_t = [0.06 if (k < n_real and (is_noncombat is None or is_noncombat[k] == 0)) else 1e9 for k in range(n_total)]
    else:
        for k in range(n_real, n_total):
            next_t[k] = 1e9
    if norm_mod == "last_stand" and dmg_out_mult is None:
        dmg_out_mult = [1.0] * n_total

    pad_f = _ZERO_F if n_total <= 28 else [0.0] * n_total
    pad_i = _ZERO_I if n_total <= 28 else [0] * n_total
    pad_one = _ONE_F if n_total <= 28 else [1.0] * n_total
    uf_arr = u_flags if u_flags is not None else pad_i
    clan_trig: Any = [0.50 * max_hp[k] if clan_heal_ratio[k] > 0.0 else -1.0 for k in range(n_total)] if clan_heal_ratio is not None else pad_f
    next_spec = [dmg[k] * dmg_out_mult[k] for k in range(n_total)] if dmg_out_mult is not None else dmg
    use_fast_core = (
        (feat_mask & FT_COMPLEX_SIM) == 0
        and not has_cursed
        and norm_mod != "last_stand"
        and alive_combat_a > 0
        and alive_combat_b > 0
        and n_total <= 64
    )
    if use_fast_core:
        mv_us: Any = [int(x * 1_000_000.0 + 0.5) for x in mv_int]
        init_atk_us: Any = [int(x * 1_000_000.0 + 0.5) if x < 90.0 else 99_000_000 for x in atk_int]
        init_next_us: Any = [60_000 if x == 0.06 else (int(x * 1_000_000.0 + 0.5) if x < 100.0 else 1_000_000_000) for x in next_t]
        u_move: Any = [(team[k], rng[k], mv_us[k], uf_arr[k]) for k in range(n_total)]
        u_atk: Any = [(next_spec[k], ab_specs[k][0], ab_specs[k][1], ab_specs[k][6], ab_specs[k]) for k in range(n_total)]
    else:
        mv_us = pad_i
        init_atk_us = pad_i
        init_next_us = pad_i
        u_move = ()
        u_atk = ()

    sh_fin = shield if shield is not None else pad_f
    dtm_fin = dmg_taken_mult if dmg_taken_mult is not None else pad_one
    ch_fin = clan_heal_ratio if clan_heal_ratio is not None else pad_f
    cp_fin = crit_p if crit_p is not None else pad_f
    cm_fin = crit_mult if crit_mult is not None else pad_f
    bb_fin = blaster_bonus if blaster_bonus is not None else pad_f
    wsb_fin = warrior_stack_bonus if warrior_stack_bonus is not None else pad_f
    rsb_fin = ranger_stack_bonus if ranger_stack_bonus is not None else pad_f
    ls_fin = lifesteal if lifesteal is not None else pad_f
    abm_fin = ab_mult if ab_mult is not None else pad_one
    is_b_fin = is_building if is_building is not None else pad_i
    fast_ctx: Any = (
        (
            alive_combat_a, alive_combat_b, n_total, n_real,
            team, u_move, u_atk, ab_specs, abm_fin, is_b_fin,
            max_hp, dtm_fin, ch_fin, troop_ids, bld_or_sum_mask, nc_mask,
            wsb_fin, bb_fin, cp_fin, cm_fin, rsb_fin, ls_fin,
            dmg, summon_slots, hp, pos, alive0, alive1,
            sh_fin, init_atk_us, init_next_us, clan_trig, occ0, occ1,
            (feat_mask & FT_SHIELD) != 0,
            (feat_mask & FT_CLAN) != 0,
            (feat_mask & FT_STUN) != 0,
            (feat_mask & FT_ON_KO) != 0,
            (feat_mask & FT_DTM) != 0,
        )
        if use_fast_core
        else ()
    )

    return _CompiledArena(
        n_total, n_real, alive_combat_a, alive_combat_b,
        norm_mod == "last_stand", has_cursed, feat_mask, use_fast_core,
        occ0, occ1, nc_mask, bld_or_sum_mask,
        troop_ids, team,
        is_noncombat if is_noncombat is not None else pad_i,
        is_b_fin,
        is_summon if is_summon is not None else pad_i,
        rng, mv_int, mv_us, ab_specs,
        abm_fin,
        uf_arr,
        item_flags if item_flags is not None else pad_i,
        ls_fin,
        cp_fin,
        cm_fin,
        bb_fin,
        wsb_fin,
        rsb_fin,
        ch_fin,
        regen_rate if regen_rate is not None else pad_f,
        cursed_mask if cursed_mask is not None else pad_i,
        hp, max_hp,
        sh_fin,
        dmg, atk_int, init_atk_us, pos,
        next_t, init_next_us,
        invis_until if invis_until is not None else pad_f,
        dtm_fin,
        dmg_out_mult if dmg_out_mult is not None else pad_one,
        alive0, alive1, summon_slots,
        clan_trig, next_spec, u_move, u_atk, fast_ctx,
    )


# ---------------------------------------------------------------------------
# Fast Core Loop (for standard battles without invis/cursed/items/stun/regen)
# ---------------------------------------------------------------------------


_MAX_US = 30_000_000
_FRENZY_US = 20_000_000


def _fast_ko_bomb(
    t_code: int, p0: float, p1: float, p2: float, mhp_t: float, dmg_t: float, cur_us: int,
    opp_alive: list[int], hp: list[float], sh: Any, pos: list[int], stun_us: list[int],
    dtm: Any, max_hp: list[float], ch_arr: Any, ch_trig: Any, ab_specs: list[_AB_TUPLE],
    init_dmg: list[float], dist_tbl: tuple[tuple[int, ...], ...],
    has_shield: bool, has_clan: bool, has_stun: bool, has_dtm: bool, has_on_ko: bool,
    clan_done_box: list[int], d_row: tuple[int, ...],
    a0: list[int], a1: list[int], team: list[int],
    nc_mask: int, bs_mask: int, tids: list[str], hbit: tuple[int, ...],
) -> tuple[int, int, int, int, str | None]:
    rad = int(p0)
    bomb_dmg = (mhp_t * p1) if t_code == AB_DEATH_BOMB else (dmg_t * p1)
    stun_t_us = (cur_us + int(p2 * 1_000_000.0 + 0.5)) if (t_code == AB_DEATH_BOMB and has_stun) else 0
    aa_d = 0
    ab_d = 0
    occ0_clr = 0
    occ1_clr = 0
    fk_new: str | None = None
    for ej in opp_alive[:]:
        pej = pos[ej]
        if hp[ej] > 0.0 and pej >= 0 and d_row[pej] <= rad:
            if stun_t_us > 0 and stun_us[ej] < stun_t_us:
                stun_us[ej] = stun_t_us
            ae = bomb_dmg * dtm[ej] if has_dtm else bomb_dmg
            if has_shield and sh[ej] > 0.0:
                if sh[ej] >= ae:
                    sh[ej] -= ae; ae = 0.0
                else:
                    ae -= sh[ej]; sh[ej] = 0.0
            if ae > 0.0:
                rem = hp[ej] - ae
                if rem > 0.0:
                    hp[ej] = rem
                    if has_clan and rem < ch_trig[ej]:
                        ch_trig[ej] = -1.0
                        if (clan_done_box[0] & (1 << ej)) == 0:
                            clan_done_box[0] |= 1 << ej
                            mhp = max_hp[ej]; nh = rem + mhp * ch_arr[ej]
                            hp[ej] = mhp if nh > mhp else nh
                else:
                    hp[ej] = 0.0
                    if team[ej] == 0:
                        occ0_clr |= hbit[pej]; a0.remove(ej)
                        if (nc_mask & (1 << ej)) == 0: aa_d += 1
                    else:
                        occ1_clr |= hbit[pej]; a1.remove(ej)
                        if (nc_mask & (1 << ej)) == 0:
                            ab_d += 1
                            if fk_new is None and (bs_mask & (1 << ej)) == 0:
                                fk_new = tids[ej]
                    if has_on_ko and ab_specs[ej][0] in (AB_DEATH_BOMB, AB_KO_BOMB):
                        ab_e = ab_specs[ej]
                        da_r, db_r, oc0_r, oc1_r, fkn_r = _fast_ko_bomb(
                            ab_e[0], ab_e[2], ab_e[3], ab_e[4], max_hp[ej], init_dmg[ej], cur_us,
                            a1 if team[ej] == 0 else a0, hp, sh, pos, stun_us, dtm, max_hp, ch_arr, ch_trig,
                            ab_specs, init_dmg, dist_tbl, has_shield, has_clan, has_stun, has_dtm, has_on_ko,
                            clan_done_box, dist_tbl[pej], a0, a1, team, nc_mask, bs_mask, tids, hbit,
                        )
                        aa_d += da_r; ab_d += db_r; occ0_clr |= oc0_r; occ1_clr |= oc1_r
                        if fk_new is None and fkn_r is not None:
                            fk_new = fkn_r
    return aa_d, ab_d, occ0_clr, occ1_clr, fk_new


def _fast_spawn_skeleton(
    owner: int, pi: int, cur_us: int, occ0: int, occ1: int, aa: int, ab: int,
    summon_slots: Any, hp: list[float], max_hp: list[float], pos: list[int],
    tgt: list[int], hits: list[int], sh: Any, sk_nt: dict[int, int],
    h: list[int], heappush_fn: Any,
    team: list[int], a0: list[int], a1: list[int], has_shield: bool,
) -> tuple[int, int, int, int]:
    slots = summon_slots[owner] if summon_slots else ()
    if not slots:
        return occ0, occ1, aa, ab
    oa = occ0 | occ1
    hbit = HEX_BIT
    for sk in slots:
        if hp[sk] <= 0.0:
            for nb in NEIGHBORS[pi]:
                if (oa & hbit[nb]) == 0:
                    hp[sk] = max_hp[sk]; pos[sk] = nb; tgt[sk] = -1; hits[sk] = 0
                    if has_shield:
                        sh[sk] = 0.0
                    nt_sk = cur_us + 150_000
                    sk_nt[sk] = nt_sk
                    heappush_fn(h, (nt_sk << 6) | sk)
                    if team[sk] == 0:
                        occ0 |= hbit[nb]; a0.append(sk); aa += 1
                    else:
                        occ1 |= hbit[nb]; a1.append(sk); ab += 1
                    break
            break
    return occ0, occ1, aa, ab


def _surviving_troops(alive: list[int], excluded: int) -> int:
    """Match mt_combat.Combat.run. Buildings and summons can win but add no HP damage."""
    return sum(1 for i in alive if not (excluded & (1 << i))) if excluded else len(alive)


def _finish_round(aa: int, ab: int, a0: list[int], a1: list[int], excluded: int,
                  elapsed: float, first_kill: str | None) -> SimResult:
    # Keep combat viability (aa/ab) separate from the count of surviving troops.
    ours = _surviving_troops(a0, excluded)
    theirs = _surviving_troops(a1, excluded)
    delta = (1 + ours) if aa and not ab else (-1 - theirs) if ab and not aa else 0
    return SimResult(delta > 0, delta, round(elapsed * TICKS_PER_SECOND), first_kill,
                     ours, theirs, elapsed)


def _run_fast_sim(
    arena: _CompiledArena,
    seed: int,
    in_place: bool,
    n_rollouts: int,
    dist_tbl: Any = DIST,
    nbrs_tbl: Any = NEIGHBORS,
    toward_tbl: Any = TOWARD_NBRS,
    hbit: Any = HEX_BIT,
    rad1: Any = RAD1_MASK,
    line2: Any = LINE2_MASK,
    cone: Any = CONE_MASK,
    heapify: Any = heapq.heapify,
    heappop: Any = heapq.heappop,
    heappush: Any = heapq.heappush,
    heapreplace: Any = heapq.heapreplace,
) -> Any:
    (
        aa_init, ab_init, n, n_real,
        team, u_move, u_atk, ab_specs, ab_mult, is_bld,
        max_hp, dtm, ch_arr, tids, bs_mask, nc_mask,
        wsb, bb, cp, cm, rsb, ls,
        init_dmg, summon_slots, init_hp, init_pos, init_a0, init_a1,
        init_sh, init_ai_us, init_nt_us, init_ch_trig, init_occ0, init_occ1,
        has_shield, has_clan, has_stun, has_on_ko, has_dtm,
    ) = arena.fast_ctx
    single_mode = n_rollouts == 1
    wins = 0
    sum_hp = 0

    for rollout_idx in range(n_rollouts):
        aa = aa_init; ab = ab_init
        if in_place:
            hp = init_hp; pos = init_pos; a0 = init_a0; a1 = init_a1
            sh = init_sh; ai_us = init_ai_us; ch_trig = init_ch_trig
        else:
            hp = init_hp[:]; pos = init_pos[:]; a0 = init_a0[:]; a1 = init_a1[:]
            sh = init_sh[:] if has_shield else init_sh
            ai_us = init_ai_us
            ch_trig = init_ch_trig[:] if has_clan else init_ch_trig

        tgt = [-1] * n
        hits = [0] * n
        stun_us = [0] * n if has_stun else _ZERO_I  # type: ignore[assignment]
        sk_nt: dict[int, int] = {} if n > n_real else None  # type: ignore[assignment]
        clan_done = 0
        occ0 = init_occ0; occ1 = init_occ1; fk: str | None = None

        r_seed = seed if single_mode else (seed + rollout_idx * 1009)
        prng = ((r_seed & 0xFFFFFFFF) ^ 0x9E3779B9) or 0x13579BDF
        h: list[int] = []
        h_append = h.append
        if nc_mask == 0:
            for j in range(n_real):
                prng = (prng * 1664525 + 1013904223) & 0xFFFFFFFF
                jit = (prng & 1023) * 18
                s0 = init_nt_us[j]
                if s0 < 100_000:
                    s0 += jit
                h_append((s0 << 6) | j)
        else:
            for j in range(n_real):
                if (nc_mask & (1 << j)) == 0:
                    prng = (prng * 1664525 + 1013904223) & 0xFFFFFFFF
                    jit = (prng & 1023) * 18
                    s0 = init_nt_us[j]
                    if s0 < 100_000:
                        s0 += jit
                    h_append((s0 << 6) | j)
        heapify(h)

        frenzy_us = _FRENZY_US; t_us = 0

        while aa > 0 and ab > 0 and h:
            ev = h[0]
            mt = ev >> 6
            i = ev & 63
            if hp[i] <= 0.0:
                heappop(h)
                continue
            if i >= n_real and mt != sk_nt.get(i, -1):
                heappop(h)
                continue
            if has_stun and mt < stun_us[i]:
                cur = stun_us[i]
                if cur < _MAX_US:
                    if i >= n_real:
                        sk_nt[i] = cur
                    heapreplace(h, (cur << 6) | i)
                else:
                    heappop(h)
                continue
            if mt >= frenzy_us:
                if mt >= _MAX_US:
                    t_us = _MAX_US
                    break
                frenzy_us = _MAX_US
                if not in_place:
                    ai_us = ai_us[:]
                for j in range(n):
                    if ai_us[j] < 50_000_000:
                        ai_us[j] >>= 1
            t_us = mt

            my_team, my_rng, mv, uf = u_move[i]
            pi = pos[i]; ti = tgt[i]
            if ti < 0 or hp[ti] <= 0.0 or ((uf & UF_MORTAR) != 0 and dist_tbl[pi][pos[ti]] < 2):
                opp = a1 if my_team == 0 else a0
                bd = 99; bh = 1e18; ti = -1; dr = dist_tbl[pi]
                if (uf & UF_MORTAR) != 0:
                    for j in opp:
                        dj = dr[pos[j]]
                        if dj >= 2 and (dj < bd or (dj == bd and hp[j] < bh)):
                            bd = dj; bh = hp[j]; ti = j
                else:
                    for j in opp:
                        dj = dr[pos[j]]
                        if dj < bd or (dj == bd and hp[j] < bh):
                            bd = dj; bh = hp[j]; ti = j
                if ti == -1:
                    nt_new = t_us + 400_000
                    if i >= n_real: sk_nt[i] = nt_new
                    heapreplace(h, (nt_new << 6) | i)
                    continue
                tgt[i] = ti

            pt = pos[ti]; d = dist_tbl[pi][pt]
            if d > my_rng:
                if (uf & UF_DASH_STRIKE) != 0 and d <= 3:
                    dh = -1; oa = occ0 | occ1
                    for nb in toward_tbl[pt][pi]:
                        if (oa & hbit[nb]) == 0:
                            dh = nb; break
                    if dh == -1:
                        bhd = 99; drp = dist_tbl[pi]
                        for nb in nbrs_tbl[pt]:
                            if (oa & hbit[nb]) == 0 and drp[nb] < bhd:
                                bhd = drp[nb]; dh = nb
                    if dh != -1:
                        xm = hbit[pi] | hbit[dh]
                        if my_team == 0: occ0 ^= xm
                        else: occ1 ^= xm
                        pos[i] = dh; pi = dh; d = 1
                if d > my_rng:
                    if mv > 0:
                        oa = occ0 | occ1
                        for nb in toward_tbl[pi][pt]:
                            if (oa & hbit[nb]) == 0:
                                xm = hbit[pi] | hbit[nb]
                                if my_team == 0: occ0 ^= xm
                                else: occ1 ^= xm
                                pos[i] = nb; nt_new = t_us + mv
                                if i >= n_real: sk_nt[i] = nt_new
                                heapreplace(h, (nt_new << 6) | i)
                                break
                        else:
                            opp = a1 if my_team == 0 else a0
                            dr = dist_tbl[pi]
                            for j in opp:
                                if dr[pos[j]] <= my_rng:
                                    tgt[i] = j; nt_new = t_us + 50_000
                                    if i >= n_real: sk_nt[i] = nt_new
                                    heapreplace(h, (nt_new << 6) | i)
                                    break
                            else:
                                drt = dist_tbl[pt]
                                for nb in nbrs_tbl[pi]:
                                    if (oa & hbit[nb]) == 0 and drt[nb] <= d:
                                        xm = hbit[pi] | hbit[nb]
                                        if my_team == 0: occ0 ^= xm
                                        else: occ1 ^= xm
                                        pos[i] = nb; nt_new = t_us + mv
                                        if i >= n_real: sk_nt[i] = nt_new
                                        heapreplace(h, (nt_new << 6) | i)
                                        break
                                else:
                                    nt_new = t_us + 200_000
                                    if i >= n_real: sk_nt[i] = nt_new
                                    heapreplace(h, (nt_new << 6) | i)
                        continue
                    else:
                        opp = a1 if my_team == 0 else a0
                        alt = -1; bad = my_rng + 1; dr = dist_tbl[pi]; mr = 2 if (uf & UF_MORTAR) != 0 else 1
                        for j in opp:
                            dj = dr[pos[j]]
                            if mr <= dj <= my_rng and dj < bad:
                                bad = dj; alt = j
                        if alt != -1:
                            tgt[i] = alt; nt_new = t_us + 50_000
                        else:
                            nt_new = t_us + 400_000
                        if i >= n_real: sk_nt[i] = nt_new
                        heapreplace(h, (nt_new << 6) | i)
                        continue

            hc = hits[i] + 1; hits[i] = hc
            base_hit, code, per, scale, ab_s = u_atk[i]
            next_delay = ai_us[i]
            if uf & _UF_ATK_MODS:
                if (uf & UF_WARRIOR) != 0:
                    base_hit *= (1.0 + wsb[i] * (hc - 1 if hc <= 5 else 4))
                if (uf & UF_BLASTER) != 0 and d > 1:
                    base_hit *= (1.0 + bb[i] * (d - 1 if d <= 4 else 3))
                if (uf & UF_CRIT) != 0:
                    prng = (prng * 1664525 + 1013904223) & 0xFFFFFFFF
                    if (prng & 1023) < int(cp[i] * 1024.0):
                        base_hit *= cm[i]
                if (uf & UF_RANGER) != 0:
                    next_delay = int(next_delay / (1.0 + rsb[i] * (hc if hc <= 10 else 10)) + 0.5)

            if code == 0 or (per != 0 and hc % per != 0):
                amt = base_hit * dtm[ti] if has_dtm else base_hit
                if has_shield and sh[ti] > 0.0:
                    sh_t = sh[ti]
                    if sh_t >= amt:
                        sh[ti] = sh_t - amt; amt = 0.0
                    else:
                        amt -= sh_t; sh[ti] = 0.0
                if amt > 0.0:
                    nhp = hp[ti] - amt
                    if nhp > 0.0:
                        hp[ti] = nhp
                        if has_clan and nhp < ch_trig[ti]:
                            ch_trig[ti] = -1.0
                            if (clan_done & (1 << ti)) == 0:
                                clan_done |= 1 << ti; mhp = max_hp[ti]; nh2 = nhp + mhp * ch_arr[ti]
                                hp[ti] = mhp if nh2 > mhp else nh2
                    else:
                        hp[ti] = 0.0
                        if team[ti] == 0:
                            occ0 &= ~hbit[pt]; a0.remove(ti)
                            if (nc_mask & (1 << ti)) == 0: aa -= 1
                        else:
                            occ1 &= ~hbit[pt]; a1.remove(ti)
                            if (nc_mask & (1 << ti)) == 0:
                                ab -= 1
                                if fk is None and (bs_mask & (1 << ti)) == 0:
                                    fk = tids[ti]
                        if has_on_ko and ab_specs[ti][0] in (AB_DEATH_BOMB, AB_KO_BOMB):
                            ab_t = ab_specs[ti]
                            cdb = [clan_done]
                            da, db, oc0, oc1, fkn = _fast_ko_bomb(
                                ab_t[0], ab_t[2], ab_t[3], ab_t[4], max_hp[ti], init_dmg[ti], t_us,
                                a1 if team[ti] == 0 else a0, hp, sh, pos, stun_us, dtm, max_hp, ch_arr, ch_trig,
                                ab_specs, init_dmg, dist_tbl, has_shield, has_clan, has_stun, has_dtm, has_on_ko,
                                cdb, dist_tbl[pt], a0, a1, team, nc_mask, bs_mask, tids, hbit,
                            )
                            clan_done = cdb[0]; aa -= da; ab -= db; occ0 &= ~oc0; occ1 &= ~oc1
                            if fk is None and fkn is not None: fk = fkn
                        if code == AB_CHAIN_DASH and hp[i] > 0.0:
                            drng = int(ab_s[4]); dr = dist_tbl[pi]; oa = occ0 | occ1
                            opp = a1 if my_team == 0 else a0
                            for ej in opp:
                                if dr[pos[ej]] <= drng:
                                    for nb in nbrs_tbl[pos[ej]]:
                                        if (oa & hbit[nb]) == 0:
                                            xm = hbit[pi] | hbit[nb]
                                            if my_team == 0: occ0 ^= xm
                                            else: occ1 ^= xm
                                            pos[i] = nb; tgt[i] = ej; break
                                    break
                if hp[i] > 0.0:
                    if (uf & UF_LIFESTEAL) != 0:
                        nh_l = hp[i] + base_hit * ls[i]
                        hp[i] = max_hp[i] if nh_l > max_hp[i] else nh_l
                    nt_new = t_us + next_delay
                    if i >= n_real: sk_nt[i] = nt_new
                    heapreplace(h, (nt_new << 6) | i)
                else:
                    heappop(h)
                continue

            pm = 1.0; sp_mask = 0; sp_dmg = 0.0; max_sp = 99; total_dealt = 0.0
            if code == AB_ARCHER_FOCUS:
                if hc >= int(ab_s[2]): pm = scale
            elif code <= 8:
                if code == AB_OPENER_CRIT:
                    if hc == 1: pm = scale
                elif code == AB_RAPID_OPENER:
                    if hc <= int(ab_s[2]): next_delay = int(next_delay * ab_s[3] + 0.5)
                elif code <= AB_RAPID_RAMP:
                    mst = int(ab_s[3]); next_delay = int(next_delay / (1.0 + ab_s[2] * (hc if hc <= mst else mst)) + 0.5)
                elif code <= AB_PANCAKE_CRIT:
                    pm = scale
                elif code == AB_SHIELD_SLAM:
                    sh[i] += max_hp[i] * ab_s[3]; pm = scale
                else:
                    sh[i] += max_hp[i] * ab_s[4]
            else:
                opp_occ = occ1 if my_team == 0 else occ0
                if code == AB_CLEAVE_AOE:
                    m_c = rad1[pi] & ~hbit[pt]
                    if opp_occ & m_c:
                        sp_mask = m_c; sp_dmg = base_hit * scale
                elif code <= AB_MORTAR_AOE:
                    m_c = rad1[pt] & ~hbit[pt]
                    if opp_occ & m_c:
                        sp_mask = m_c; sp_dmg = base_hit * scale
                elif code == AB_PIERCE_LINE:
                    m_c = line2[pi][pt]
                    if opp_occ & m_c:
                        sp_mask = m_c; sp_dmg = base_hit * scale
                elif code == AB_BOOMERANG_LINE:
                    pm = scale
                    m_c = line2[pi][pt]
                    if opp_occ & m_c:
                        sp_mask = m_c; sp_dmg = base_hit * pm
                elif code == AB_CONE_SHRAPNEL:
                    m_c = cone[pi][pt]
                    if opp_occ & m_c:
                        sp_mask = m_c; sp_dmg = base_hit * scale; max_sp = 2
                elif code == AB_SIEGE_SPLASH:
                    pm = scale
                    m_c = rad1[pt] & ~hbit[pt]
                    if opp_occ & m_c:
                        sp_mask = m_c; sp_dmg = base_hit * pm
                elif code == AB_SHIELD_CLEAVE:
                    pm = scale
                    m_c = rad1[pi] & ~hbit[pt]
                    if opp_occ & m_c:
                        sp_mask = m_c; sp_dmg = base_hit * pm
                elif code == AB_SOUL_CLEAVE:
                    is_big = (hc % int(ab_s[4])) == 0
                    cm_s = (ab_s[5] * ab_mult[i]) if is_big else scale
                    if is_big: pm = cm_s
                    m_c = rad1[pi] & ~hbit[pt]
                    if opp_occ & m_c:
                        sp_mask = m_c; sp_dmg = base_hit * cm_s
                elif code == AB_SPLIT_SHOT:
                    opp = a1 if my_team == 0 else a0
                    dr_p = dist_tbl[pi]; lim = my_rng + 1
                    for ej in opp:
                        if ej != ti and dr_p[pos[ej]] <= lim:
                            sp_mask = hbit[pos[ej]]; sp_dmg = base_hit * scale; max_sp = 1; break
                elif code == AB_KNOCKBACK_SHOT:
                    pm = scale
                    nt_val = t_us + int(ab_s[4] * 1_000_000.0 + 0.5)
                    if stun_us[ti] < nt_val: stun_us[ti] = nt_val
                    if is_bld[ti] == 0:
                        kb_h = -1; best_kbd = d; drp = dist_tbl[pi]; oa = occ0 | occ1
                        for nb in nbrs_tbl[pt]:
                            if (oa & hbit[nb]) == 0 and drp[nb] > best_kbd:
                                best_kbd = drp[nb]; kb_h = nb
                        if kb_h != -1:
                            xm = hbit[pt] | hbit[kb_h]
                            if team[ti] == 0: occ0 ^= xm
                            else: occ1 ^= xm
                            pos[ti] = kb_h; pt = kb_h
                elif code == AB_JUMP_SLAM:
                    if hc == 1 or (hc % int(ab_s[2]) == 0):
                        pm = scale
                        st_end = t_us + int(ab_s[4] * 1_000_000.0 + 0.5)
                        if stun_us[ti] < st_end: stun_us[ti] = st_end
                        m_c = rad1[pt] & ~hbit[pt]
                        if opp_occ & m_c:
                            sp_mask = m_c; sp_dmg = base_hit * pm
                            dr_t = dist_tbl[pt]
                            opp = a1 if my_team == 0 else a0
                            for ej in opp:
                                if ej != ti and dr_t[pos[ej]] <= 1 and stun_us[ej] < st_end:
                                    stun_us[ej] = st_end
                elif code == AB_DASH_STRIKE:
                    if hc % int(ab_s[2]) == 0 or d > 1:
                        pm = scale
                        nt_val = t_us + int(ab_s[4] * 1_000_000.0 + 0.5)
                        if stun_us[ti] < nt_val: stun_us[ti] = nt_val
                elif code == AB_CHAIN_DASH:
                    pm = scale
                elif code == AB_ROCKET_FARTHEST:
                    opp = a1 if my_team == 0 else a0
                    far_e = -1; far_d = -1; dr_p = dist_tbl[pi]
                    for ej in opp:
                        if dr_p[pos[ej]] > far_d:
                            far_d = dr_p[pos[ej]]; far_e = ej
                    if far_e != -1:
                        nt_val = t_us + int(ab_s[4] * 1_000_000.0 + 0.5)
                        if stun_us[far_e] < nt_val: stun_us[far_e] = nt_val
                        sp_mask = hbit[pos[far_e]]; sp_dmg = base_hit * scale; max_sp = 1
                elif code == AB_SUMMON_SKELETON:
                    occ0, occ1, aa, ab = _fast_spawn_skeleton(
                        i, pi, t_us, occ0, occ1, aa, ab, summon_slots, hp, max_hp, pos,
                        tgt, hits, sh, sk_nt, h, heappush, team, a0, a1, has_shield,
                    )

            if sp_mask:
                opp = a1 if my_team == 0 else a0
                for ej in opp[:]:
                    if max_sp <= 0:
                        break
                    if hp[ej] > 0.0:
                        pej = pos[ej]
                        if (sp_mask & hbit[pej]) != 0 and (ej != ti or code == AB_ROCKET_FARTHEST):
                            max_sp -= 1
                            total_dealt += sp_dmg
                            ae = sp_dmg * dtm[ej] if has_dtm else sp_dmg
                            if has_shield and sh[ej] > 0.0:
                                if sh[ej] >= ae:
                                    sh[ej] -= ae; ae = 0.0
                                else:
                                    ae -= sh[ej]; sh[ej] = 0.0
                            if ae > 0.0:
                                rem_e = hp[ej] - ae
                                if rem_e > 0.0:
                                    hp[ej] = rem_e
                                    if has_clan and rem_e < ch_trig[ej]:
                                        ch_trig[ej] = -1.0
                                        if (clan_done & (1 << ej)) == 0:
                                            clan_done |= 1 << ej
                                            mhp = max_hp[ej]; nh = rem_e + mhp * ch_arr[ej]
                                            hp[ej] = mhp if nh > mhp else nh
                                else:
                                    hp[ej] = 0.0
                                    if team[ej] == 0:
                                        occ0 &= ~hbit[pej]; a0.remove(ej)
                                        if (nc_mask & (1 << ej)) == 0: aa -= 1
                                    else:
                                        occ1 &= ~hbit[pej]; a1.remove(ej)
                                        if (nc_mask & (1 << ej)) == 0:
                                            ab -= 1
                                            if fk is None and (bs_mask & (1 << ej)) == 0:
                                                fk = tids[ej]
                                    if has_on_ko and ab_specs[ej][0] in (AB_DEATH_BOMB, AB_KO_BOMB):
                                        ab_t = ab_specs[ej]
                                        cdb = [clan_done]
                                        da, db, oc0, oc1, fkn = _fast_ko_bomb(
                                            ab_t[0], ab_t[2], ab_t[3], ab_t[4], max_hp[ej], init_dmg[ej], t_us,
                                            a1 if team[ej] == 0 else a0, hp, sh, pos, stun_us, dtm, max_hp, ch_arr, ch_trig,
                                            ab_specs, init_dmg, dist_tbl, has_shield, has_clan, has_stun, has_dtm, has_on_ko,
                                            cdb, dist_tbl[pej], a0, a1, team, nc_mask, bs_mask, tids, hbit,
                                        )
                                        clan_done = cdb[0]; aa -= da; ab -= db; occ0 &= ~oc0; occ1 &= ~oc1
                                        if fk is None and fkn is not None: fk = fkn

            p_dmg = base_hit * pm
            if hp[ti] > 0.0:
                amt = p_dmg * dtm[ti] if has_dtm else p_dmg
                if has_shield and sh[ti] > 0.0:
                    sh_t = sh[ti]
                    if sh_t >= amt: sh[ti] = sh_t - amt; amt = 0.0
                    else: amt -= sh_t; sh[ti] = 0.0
                if amt > 0.0:
                    nhp = hp[ti] - amt
                    if nhp > 0.0:
                        hp[ti] = nhp
                        if has_clan and nhp < ch_trig[ti]:
                            ch_trig[ti] = -1.0
                            if (clan_done & (1 << ti)) == 0:
                                clan_done |= 1 << ti; mhp = max_hp[ti]; nh2 = nhp + mhp * ch_arr[ti]
                                hp[ti] = mhp if nh2 > mhp else nh2
                    else:
                        hp[ti] = 0.0
                        if team[ti] == 0:
                            occ0 &= ~hbit[pt]; a0.remove(ti)
                            if (nc_mask & (1 << ti)) == 0: aa -= 1
                        else:
                            occ1 &= ~hbit[pt]; a1.remove(ti)
                            if (nc_mask & (1 << ti)) == 0:
                                ab -= 1
                                if fk is None and (bs_mask & (1 << ti)) == 0:
                                    fk = tids[ti]
                        if has_on_ko and ab_specs[ti][0] in (AB_DEATH_BOMB, AB_KO_BOMB):
                            ab_t = ab_specs[ti]
                            cdb = [clan_done]
                            da, db, oc0, oc1, fkn = _fast_ko_bomb(
                                ab_t[0], ab_t[2], ab_t[3], ab_t[4], max_hp[ti], init_dmg[ti], t_us,
                                a1 if team[ti] == 0 else a0, hp, sh, pos, stun_us, dtm, max_hp, ch_arr, ch_trig,
                                ab_specs, init_dmg, dist_tbl, has_shield, has_clan, has_stun, has_dtm, has_on_ko,
                                cdb, dist_tbl[pt], a0, a1, team, nc_mask, bs_mask, tids, hbit,
                            )
                            clan_done = cdb[0]; aa -= da; ab -= db; occ0 &= ~oc0; occ1 &= ~oc1
                            if fk is None and fkn is not None: fk = fkn
                        if code == AB_SOUL_CLEAVE and hp[i] > 0.0:
                            occ0, occ1, aa, ab = _fast_spawn_skeleton(
                                i, pi, t_us, occ0, occ1, aa, ab, summon_slots, hp, max_hp, pos,
                                tgt, hits, sh, sk_nt, h, heappush, team, a0, a1, has_shield,
                            )
                        elif code == AB_CHAIN_DASH and hp[i] > 0.0:
                            drng = int(ab_s[4]); dr = dist_tbl[pi]; oa = occ0 | occ1
                            opp = a1 if my_team == 0 else a0
                            for ej in opp:
                                if dr[pos[ej]] <= drng:
                                    for nb in nbrs_tbl[pos[ej]]:
                                        if (oa & hbit[nb]) == 0:
                                            xm = hbit[pi] | hbit[nb]
                                            if my_team == 0: occ0 ^= xm
                                            else: occ1 ^= xm
                                            pos[i] = nb; tgt[i] = ej; break
                                    break

            if (uf & UF_LIFESTEAL) != 0 and hp[i] > 0.0:
                nh_l = hp[i] + (total_dealt + p_dmg) * ls[i]
                hp[i] = max_hp[i] if nh_l > max_hp[i] else nh_l

            if hp[i] > 0.0:
                nt_new = t_us + next_delay
                if i >= n_real: sk_nt[i] = nt_new
                heapreplace(h, (nt_new << 6) | i)
            else:
                heappop(h)

        if single_mode:
            return _finish_round(aa, ab, a0, a1, bs_mask | nc_mask, t_us / 1_000_000, fk)
        if aa > 0 and ab == 0:
            wins += 1
            sum_hp += 1 + _surviving_troops(a0, bs_mask | nc_mask)
        elif ab > 0 and aa == 0:
            sum_hp -= 1 + _surviving_troops(a1, bs_mask | nc_mask)
    return wins, sum_hp


def _run_fast_core(arena: _CompiledArena, seed: int, in_place: bool) -> SimResult:
    return _run_fast_sim(arena, seed, in_place, 1)


# ---------------------------------------------------------------------------
# Cold-Path Damage / KO / Special Ability Helpers (Full Feature Support)
# ---------------------------------------------------------------------------


def _apply_damage_slow(b: _SimBox, att_i: int, ti: int, raw_amt: float, is_aoe: bool, cur_t: float) -> bool:
    hp = b.hp
    if hp[ti] <= 0.0:
        return False
    ar = b.ar
    amt = raw_amt * ar.init_dmg_taken_mult[ti]
    it_t = ar.item_flags[ti]
    sh = b.sh
    if it_t:
        if is_aoe and (it_t & IT_DRAGON_SCALE) != 0:
            amt *= 0.80

    if sh[ti] > 0.0:
        sh_v = sh[ti]
        if sh_v >= amt:
            sh[ti] = sh_v - amt
            return False
        amt -= sh_v
        sh[ti] = 0.0

    new_hp = hp[ti] - amt
    hp[ti] = new_hp

    if new_hp > 0.0:
        if b.ch:
            c_hr = ar.clan_heal_ratio[ti]
            if c_hr > 0.0 and b.ch[ti] == 0 and new_hp < 0.50 * ar.init_max_hp[ti]:
                b.ch[ti] = 1
                mhp = ar.init_max_hp[ti]
                nh = new_hp + mhp * c_hr
                hp[ti] = mhp if nh > mhp else nh
            if (it_t & IT_CAPE) != 0 and b.cu[ti] == 0 and hp[ti] < 0.50 * ar.init_max_hp[ti]:
                b.cu[ti] = 1
                if b.inv[ti] < cur_t + 5.0:
                    b.inv[ti] = cur_t + 5.0
                b.ai[ti] /= 1.5
        if not is_aoe and att_i >= 0 and (it_t & IT_DRAGON_SCALE) != 0 and b.pos[att_i] >= 0 and b.pos[ti] >= 0:
            if DIST[b.pos[att_i]][b.pos[ti]] <= 1 and hp[att_i] > 0.0:
                thorn = ar.init_max_hp[ti] * 0.03
                if hp[att_i] > thorn:
                    hp[att_i] -= thorn
                else:
                    hp[att_i] = 1e-6
                    if (ar.feat_mask & FT_SHIELD) != 0:
                        sh[att_i] = 0.0
                    _apply_damage_slow(b, ti, att_i, 1.0 / max(1e-9, ar.init_dmg_taken_mult[att_i]), True, cur_t)
        return False

    hp[ti] = 0.0
    b.nt[ti] = 1e9
    pti = b.pos[ti]
    t_team = ar.team[ti]
    if pti >= 0:
        if t_team == 0:
            b.occ0 &= ~HEX_BIT[pti]
        else:
            b.occ1 &= ~HEX_BIT[pti]
    if t_team == 0:
        if ti in b.a0:
            b.a0.remove(ti)
    else:
        if ti in b.a1:
            b.a1.remove(ti)

    if ar.is_noncombat[ti] == 0:
        if t_team == 0:
            b.aa -= 1
        else:
            b.ab -= 1
            if b.fk is None and ar.is_building[ti] == 0 and ar.is_summon[ti] == 0:
                b.fk = ar.troop_ids[ti]

    if (ar.feat_mask & FT_ON_KO) != 0 or ar.last_stand_active or (it_t & IT_LUMBERJACK) != 0:
        opp_alive = b.a1[:] if t_team == 0 else b.a0[:]
        ab_t = ar.ab_specs[ti]
        t_code = ab_t[0]
        if t_code == AB_DEATH_BOMB and pti >= 0:
            p0t = ab_t[2]; p1t = ab_t[3]; p2t = ab_t[4]
            rad = int(p0t)
            bomb_dmg = ar.init_max_hp[ti] * p1t
            d_row_b = DIST[pti]
            for ej in opp_alive:
                if hp[ej] > 0.0 and b.pos[ej] >= 0 and d_row_b[b.pos[ej]] <= rad:
                    if b.nt[ej] < cur_t + p2t:
                        b.nt[ej] = cur_t + p2t
                    _apply_damage_slow(b, ti, ej, bomb_dmg, True, cur_t)
        elif t_code == AB_KO_BOMB and pti >= 0:
            p0t = ab_t[2]; p1t = ab_t[3]
            rad = int(p0t)
            bomb_dmg = ar.init_dmg[ti] * p1t
            d_row_b = DIST[pti]
            for ej in opp_alive:
                if hp[ej] > 0.0 and b.pos[ej] >= 0 and d_row_b[b.pos[ej]] <= rad:
                    _apply_damage_slow(b, ti, ej, bomb_dmg, True, cur_t)

        if ar.cursed_mask[ti] and pti >= 0:
            c_dmg = ar.init_max_hp[ti] * 0.35
            d_row_c = DIST[pti]
            for ej in opp_alive:
                if hp[ej] > 0.0 and b.pos[ej] >= 0 and d_row_c[b.pos[ej]] <= 2:
                    _apply_damage_slow(b, ti, ej, c_dmg, True, cur_t)

        if (it_t & IT_BATTLE_HEALER) != 0 and pti >= 0:
            d_row_h = DIST[pti]
            same_alive_h = b.a0 if t_team == 0 else b.a1
            mhp_h = ar.init_max_hp
            for aj in same_alive_h:
                if aj != ti and hp[aj] > 0.0 and b.pos[aj] >= 0 and d_row_h[b.pos[aj]] <= 2:
                    nh_h = hp[aj] + 500.0
                    hp[aj] = mhp_h[aj] if nh_h > mhp_h[aj] else nh_h

        if (it_t & IT_LUMBERJACK) != 0 and pti >= 0:
            d_row_l = DIST[pti]
            same_alive = b.a0 if t_team == 0 else b.a1
            for aj in same_alive:
                if hp[aj] > 0.0 and ar.is_noncombat[aj] == 0 and b.pos[aj] >= 0 and d_row_l[b.pos[aj]] <= 2:
                    b.ai[aj] /= 1.30

        if ar.last_stand_active:
            if b.aa == 1 and not b.la:
                for aj in b.a0:
                    if ar.is_noncombat[aj] == 0:
                        b.dom[aj] *= 2.0
                        b.la = True
                        break
            if b.ab == 1 and not b.lb:
                for aj in b.a1:
                    if ar.is_noncombat[aj] == 0:
                        b.dom[aj] *= 2.0
                        b.lb = True
                        break
    return True


def _spawn_skeleton(b: _SimBox, owner_i: int, cur_t: float) -> None:
    ar = b.ar
    if ar.init_summon_slots is None:
        return
    slots = ar.init_summon_slots[owner_i]
    po = b.pos[owner_i]
    if not slots or po < 0:
        return
    occ_all = b.occ0 | b.occ1
    hp = b.hp
    for sk in slots:
        if hp[sk] <= 0.0:
            spawn_h = -1
            for nb in NEIGHBORS[po]:
                if (occ_all & HEX_BIT[nb]) == 0:
                    spawn_h = nb
                    break
            if spawn_h == -1:
                return
            hp[sk] = ar.init_max_hp[sk]
            if (ar.feat_mask & FT_SHIELD) != 0:
                b.sh[sk] = 0.0
            b.pos[sk] = spawn_h
            b.tgt[sk] = -1
            b.hits[sk] = 0
            if (ar.feat_mask & FT_INVIS) != 0:
                b.inv[sk] = 0.0
            nt_sk = cur_t + 0.15
            b.nt[sk] = nt_sk
            if ar.team[sk] == 0:
                b.occ0 |= HEX_BIT[spawn_h]
                b.a0.append(sk)
                b.aa += 1
            else:
                b.occ1 |= HEX_BIT[spawn_h]
                b.a1.append(sk)
                b.ab += 1
            return


def _exec_ability_box(
    b: _SimBox,
    i: int,
    ti: int,
    pi: int,
    pt: int,
    d: int,
    h_cnt: int,
    code: int,
    it_f: int,
    lance_line: bool,
    base_hit: float,
    ab_m: float,
    next_delay: float,
    t: float,
    opp_alive: list[int],
    same_alive: list[int],
    opp_occ: int,
) -> tuple[float, bool, float, float]:
    ar = b.ar
    hp = b.hp
    pos = b.pos
    inv = b.inv
    nt = b.nt
    _, _, p0, p1, p2, p3, _ = ar.ab_specs[i]
    primary_mult = 1.0
    primary_is_aoe = False
    extra_dealt = 0.0

    def _hit(ej_id: int, raw: float) -> None:
        amt_e = raw * ar.init_dmg_taken_mult[ej_id]
        if hp[ej_id] > amt_e and b.sh[ej_id] <= 0.0 and ar.item_flags[ej_id] == 0:
            rem = hp[ej_id] - amt_e
            if not b.ch or ar.clan_heal_ratio[ej_id] == 0.0 or b.ch[ej_id] or rem >= 0.50 * ar.init_max_hp[ej_id]:
                hp[ej_id] = rem
                return
        _apply_damage_slow(b, i, ej_id, raw, True, t)

    if code in (AB_CLEAVE_AOE, AB_ARROW_SPLASH, AB_BOMB_SPLASH, AB_MORTAR_AOE):
        primary_is_aoe = True
        ch = pi if code == AB_CLEAVE_AOE else pt
        if (opp_occ & ~HEX_BIT[pt] & RAD1_MASK[ch]) != 0:
            sp_dmg = base_hit * p1 * ab_m
            d_row = DIST[ch]
            for ej in opp_alive[:]:
                if ej != ti and hp[ej] > 0.0 and d_row[pos[ej]] <= 1:
                    extra_dealt += sp_dmg
                    _hit(ej, sp_dmg)
    elif code == AB_PIERCE_LINE:
        primary_is_aoe = True
        lm = LINE2_MASK[pi][pt]
        if (opp_occ & lm) != 0:
            sec_dmg = base_hit * p1 * ab_m
            for ej in opp_alive[:]:
                if ej != ti and hp[ej] > 0.0 and (lm & HEX_BIT[pos[ej]]) != 0:
                    extra_dealt += sec_dmg
                    _hit(ej, sec_dmg)
    elif code == AB_BOOMERANG_LINE:
        primary_is_aoe = True
        primary_mult = p1 * 2.0 * ab_m
        lm = LINE2_MASK[pi][pt]
        if (opp_occ & lm) != 0:
            sec_dmg = base_hit * primary_mult
            for ej in opp_alive[:]:
                if ej != ti and hp[ej] > 0.0 and (lm & HEX_BIT[pos[ej]]) != 0:
                    extra_dealt += sec_dmg
                    _hit(ej, sec_dmg)
    elif code == AB_KNOCKBACK_SHOT:
        primary_mult = p1 * ab_m
        if nt[ti] < t + p2:
            nt[ti] = t + p2
        if not ar.is_building[ti]:
            kb_h = -1; best_kbd = d; d_row_pi = DIST[pi]; occ_all = b.occ0 | b.occ1
            for nb in NEIGHBORS[pt]:
                if (occ_all & HEX_BIT[nb]) == 0 and d_row_pi[nb] > best_kbd:
                    best_kbd = d_row_pi[nb]; kb_h = nb
            if kb_h != -1:
                xor_m = HEX_BIT[pt] | HEX_BIT[kb_h]
                if ar.team[ti] == 0: b.occ0 ^= xor_m
                else: b.occ1 ^= xor_m
                pos[ti] = kb_h
    elif code == AB_SIEGE_SPLASH:
        primary_mult = p1 * ab_m
        primary_is_aoe = True
        if (opp_occ & ~HEX_BIT[pt] & RAD1_MASK[pt]) != 0:
            sp_dmg = base_hit * primary_mult
            d_row_t = DIST[pt]
            for ej in opp_alive[:]:
                if ej != ti and hp[ej] > 0.0 and d_row_t[pos[ej]] <= 1:
                    extra_dealt += sp_dmg
                    _hit(ej, sp_dmg)
    elif code == AB_SPLIT_SHOT:
        sp_dmg = base_hit * p1 * ab_m; d_row = DIST[pi]; lim = ar.rng[i] + 1
        has_inv = (ar.feat_mask & FT_INVIS) != 0
        for ej in opp_alive:
            if ej != ti and hp[ej] > 0.0 and (not has_inv or inv[ej] <= t) and d_row[pos[ej]] <= lim:
                extra_dealt += sp_dmg; _hit(ej, sp_dmg); break
    elif code == AB_CLOAK_MULTI:
        if inv[i] < t + p1: inv[i] = t + p1
        next_delay /= (1.0 + p3)
        extra_cnt = int(p2); d_row = DIST[pi]; sp_dmg = base_hit * ab_m; my_rng = ar.rng[i]
        for ej in opp_alive[:]:
            if extra_cnt <= 0:
                break
            if ej != ti and hp[ej] > 0.0 and inv[ej] <= t and d_row[pos[ej]] <= my_rng:
                extra_cnt -= 1; extra_dealt += sp_dmg; _hit(ej, sp_dmg)
    elif code == AB_GHOST_INVIS:
        if inv[i] < t + p1: inv[i] = t + p1
        primary_mult = p2 * ab_m
    elif code == AB_BOSS_DASH_CLOAK:
        primary_mult = p1 * ab_m
        b.sh[i] += ar.init_max_hp[i] * p2
        if inv[i] < t + p3: inv[i] = t + p3
    elif code == AB_DASH_STRIKE:
        if h_cnt % int(p0) == 0 or d > 1:
            primary_mult = p1 * ab_m
            if nt[ti] < t + p2: nt[ti] = t + p2
    elif code == AB_CHAIN_DASH:
        primary_mult = p1 * ab_m
    elif code == AB_ROCKET_FARTHEST:
        far_e = -1; far_d = -1; d_row = DIST[pi]; has_inv = (ar.feat_mask & FT_INVIS) != 0
        for ej in opp_alive:
            if hp[ej] > 0.0 and (not has_inv or inv[ej] <= t) and d_row[pos[ej]] > far_d:
                far_d = d_row[pos[ej]]; far_e = ej
        if far_e != -1:
            rk_dmg = base_hit * p1 * ab_m
            if nt[far_e] < t + p2: nt[far_e] = t + p2
            extra_dealt += rk_dmg; _hit(far_e, rk_dmg)
    elif code == AB_JUMP_SLAM:
        if h_cnt == 1 or (h_cnt % int(p0) == 0):
            primary_mult = p1 * ab_m; primary_is_aoe = True; sp_dmg = base_hit * primary_mult
            d_row_t = DIST[pt]
            for ej in opp_alive[:]:
                if hp[ej] > 0.0 and d_row_t[pos[ej]] <= 1:
                    if nt[ej] < t + p2: nt[ej] = t + p2
                    if ej != ti: extra_dealt += sp_dmg; _hit(ej, sp_dmg)
    elif code == AB_SUMMON_SKELETON:
        _spawn_skeleton(b, i, t)
    elif code == AB_SOUL_CLEAVE:
        primary_is_aoe = True
        is_big = (h_cnt % int(p2)) == 0
        c_mult = (p3 if is_big else p1) * ab_m
        if is_big: primary_mult = c_mult
        if (opp_occ & ~HEX_BIT[pt] & RAD1_MASK[pi]) != 0:
            sp_dmg = base_hit * c_mult; d_row = DIST[pi]
            for ej in opp_alive[:]:
                if ej != ti and hp[ej] > 0.0 and d_row[pos[ej]] <= 1:
                    extra_dealt += sp_dmg; _hit(ej, sp_dmg)
    elif code == AB_SHIELD_CLEAVE:
        primary_mult = p2 * ab_m; primary_is_aoe = True
        if (opp_occ & ~HEX_BIT[pt] & RAD1_MASK[pi]) != 0:
            sp_dmg = base_hit * primary_mult; d_row = DIST[pi]
            for ej in opp_alive[:]:
                if ej != ti and hp[ej] > 0.0 and d_row[pos[ej]] <= 1:
                    extra_dealt += sp_dmg; _hit(ej, sp_dmg)
    elif code == AB_TESLA_SHOCK:
        ch_dmg = base_hit * p0 * ab_m; d_row_t = DIST[pt]
        for ej in opp_alive:
            if ej != ti and hp[ej] > 0.0 and d_row_t[pos[ej]] <= 2:
                extra_dealt += ch_dmg; _hit(ej, ch_dmg); break
    elif code == AB_CONE_SHRAPNEL:
        primary_is_aoe = True; cm = CONE_MASK[pi][pt]
        if (opp_occ & cm) != 0:
            sec_dmg = base_hit * p0 * ab_m; hit_c = 0
            for ej in opp_alive[:]:
                if ej != ti and hp[ej] > 0.0 and (cm & HEX_BIT[pos[ej]]) != 0:
                    extra_dealt += sec_dmg; _hit(ej, sec_dmg); hit_c += 1
                    if hit_c >= 2: break
    elif code == AB_ECHO_STRIKE:
        is_aoe_4 = ar.ab_specs[i][1] == 1
        orig_pt = pt
        has_sh = (ar.feat_mask & FT_SHIELD) != 0
        if is_aoe_4 and orig_pt >= 0:
            d_row_e = DIST[orig_pt]
            for ej in opp_alive[:]:
                if ej != ti and hp[ej] > 0.0 and pos[ej] >= 0 and d_row_e[pos[ej]] <= 1:
                    lethal_e = (hp[ej] + (b.sh[ej] if has_sh else 0.0) + 1.0) / max(1e-9, ar.init_dmg_taken_mult[ej])
                    _apply_damage_slow(b, i, ej, lethal_e, True, t)
        if hp[ti] > 0.0:
            lethal_ti = (hp[ti] + (b.sh[ti] if has_sh else 0.0) + 1.0) / max(1e-9, ar.init_dmg_taken_mult[ti])
            _apply_damage_slow(b, i, ti, lethal_ti, False, t)
        if hp[i] > 0.0 and orig_pt >= 0:
            occ_all = b.occ0 | b.occ1
            dst_h = orig_pt if (occ_all & HEX_BIT[orig_pt]) == 0 else _find_open_hex_near(orig_pt, occ_all)
            if dst_h >= 0 and dst_h != pi:
                xm = HEX_BIT[pi] | HEX_BIT[dst_h]
                if ar.team[i] == 0: b.occ0 ^= xm
                else: b.occ1 ^= xm
                pos[i] = dst_h
        primary_mult = 0.0

    if it_f:
        if lance_line:
            lm = LINE2_MASK[pi][pt]
            if (opp_occ & lm) != 0:
                for ej in opp_alive[:]:
                    if ej != ti and hp[ej] > 0.0 and (lm & HEX_BIT[pos[ej]]) != 0:
                        _hit(ej, base_hit * 2.5)
        axe_n = 5 if (it_f & IT_LEGENDARY_AXE) != 0 else (3 if (it_f & IT_VALKYRIES_AXE) != 0 else 0)
        if axe_n and h_cnt <= axe_n:
            axe_dmg = base_hit; d_row = DIST[pt]
            axe_r = 3 if (it_f & IT_LEGENDARY_AXE) != 0 else 2
            for ej in opp_alive[:]:
                if ej != ti and hp[ej] > 0.0 and d_row[pos[ej]] <= axe_r:
                    extra_dealt += axe_dmg; _hit(ej, axe_dmg)
        if False and (it_f & IT_BATTLE_HEALER) != 0:
            max_hp = ar.init_max_hp; nh = hp[i] + max_hp[i] * 0.08
            hp[i] = max_hp[i] if nh > max_hp[i] else nh
            best_ally = -1; low_ratio = 2.0; d_row = DIST[pi]
            for aj in same_alive:
                if aj != i and hp[aj] > 0.0 and d_row[pos[aj]] <= 1:
                    r_hp = hp[aj] / max_hp[aj]
                    if r_hp < low_ratio: low_ratio = r_hp; best_ally = aj
            if best_ally != -1:
                na = hp[best_ally] + max_hp[best_ally] * 0.08
                hp[best_ally] = max_hp[best_ally] if na > max_hp[best_ally] else na
        if (it_f & IT_CONTROLLER) != 0 and h_cnt % 3 == 0 and hp[ti] > 0.0:
            if nt[ti] < t + 0.9: nt[ti] = t + 0.9

    return primary_mult, primary_is_aoe, extra_dealt, next_delay


# ---------------------------------------------------------------------------
# Full Simulation Loop (handles cursed/invis/items/stun/regen/last_stand)
# ---------------------------------------------------------------------------


def _run_compiled(arena: _CompiledArena, seed: int, *, in_place: bool = False) -> SimResult:
    aa = arena.alive_combat_a
    ab = arena.alive_combat_b
    if aa == 0 or ab == 0:
        return _finish_round(aa, ab, arena.init_alive0, arena.init_alive1,
                             arena.bld_or_sum_mask | arena.nc_mask, 0.0, None)

    if arena.use_fast_core:
        return _run_fast_core(arena, seed, in_place)

    fm = arena.feat_mask
    n = arena.n_total
    n_real = arena.n_real
    team = arena.team
    is_nc = arena.is_noncombat
    rng = arena.rng
    mv_int = arena.mv_int
    ab_specs = arena.ab_specs
    ab_mult = arena.ab_mult
    u_flags = arena.u_flags
    item_flags = arena.item_flags
    max_hp = arena.init_max_hp
    dtm = arena.init_dmg_taken_mult

    has_clan_cape = (fm & FT_CLAN_CAPE) != 0
    has_invis = (fm & FT_INVIS) != 0
    has_items = (fm & FT_ITEMS) != 0
    has_shield = (fm & FT_SHIELD) != 0
    has_dyn_as = (fm & FT_DYN_AS) != 0

    if in_place:
        hp = arena.init_hp; pos = arena.init_pos; a0 = arena.init_alive0; a1 = arena.init_alive1
        sh = arena.init_shield; ai = arena.init_atk_int; nt = arena.init_next_t
        inv = arena.init_invis_until; dom = arena.init_dmg_out_mult
    else:
        hp = arena.init_hp[:]; pos = arena.init_pos[:]; a0 = arena.init_alive0[:]; a1 = arena.init_alive1[:]
        sh = arena.init_shield[:] if has_shield else arena.init_shield
        ai = arena.init_atk_int[:] if has_dyn_as else arena.init_atk_int
        nt = arena.init_next_t[:]
        inv = arena.init_invis_until[:] if has_invis else arena.init_invis_until
        dom = arena.init_dmg_out_mult[:] if arena.last_stand_active else arena.init_dmg_out_mult

    tgt = [-1] * n
    hits = [0] * n
    ch = [0] * n if has_clan_cape else []
    cu = [0] * n if has_clan_cape else []
    lrt = [0.0] * n if (fm & FT_REGEN) else []

    occ0 = arena.init_occ0
    occ1 = arena.init_occ1
    prng = ((seed & 0xFFFFFFFF) ^ 0x9E3779B9) or 0x13579BDF
    for i in range(n_real):
        if is_nc[i] == 0:
            prng = (prng * 1664525 + 1013904223) & 0xFFFFFFFF
            jit = (prng & 1023) * 0.000018
            if nt[i] < 0.1:
                nt[i] += jit

    box = _SimBox(aa, ab, None, False, False, occ0, occ1, arena, a0, a1, hp, sh, pos, tgt, hits, nt, ai, inv, dom, ch, cu)
    if arena.last_stand_active:
        if aa == 1:
            for j in a0:
                if is_nc[j] == 0: dom[j] *= 2.0; box.la = True; break
        if ab == 1:
            for j in a1:
                if is_nc[j] == 0: dom[j] *= 2.0; box.lb = True; break

    if (fm & FT_TESLA) != 0:
        for i in range(n_real):
            if ab_specs[i][0] == AB_TESLA_SHOCK and pos[i] >= 0:
                d_row_t = DIST[pos[i]]
                if not any(d_row_t[pos[j]] <= 3 for j in (a1 if team[i] == 0 else a0)):
                    inv[i] = 0.30

    frenzy_t = FRENZY_TIME
    next_cursed_t = 1.0 if arena.has_cursed else 99.0
    t = 0.0
    dist_tbl = DIST
    nbrs_tbl = NEIGHBORS
    toward_tbl = TOWARD_NBRS
    hbit = HEX_BIT
    fmin = min
    nt_idx = nt.index
    dmg_base = arena.init_next_spec if not arena.last_stand_active else arena.init_dmg

    while aa > 0 and ab > 0:
        mt = fmin(nt)
        if mt >= MAX_SIM_TIME:
            t = MAX_SIM_TIME
            break
        if mt >= next_cursed_t:
            t = next_cursed_t; next_cursed_t += 1.0
            any_c = False; cmask = arena.cursed_mask
            box.aa = aa; box.ab = ab; box.occ0 = occ0; box.occ1 = occ1
            for cj in range(n_real):
                if cmask[cj] and hp[cj] > 0.0:
                    any_c = True
                    _apply_damage_slow(box, -1, cj, max_hp[cj] * 0.12, True, t)  # 3% four times a second
            aa = box.aa; ab = box.ab; occ0 = box.occ0; occ1 = box.occ1
            if not any_c: next_cursed_t = 99.0
            continue
        if t < frenzy_t <= mt:
            frenzy_t = 99.0
            if not has_dyn_as and not in_place:
                ai = ai[:]; box.ai = ai; has_dyn_as = True
            for j in range(n):
                if ai[j] < 50.0: ai[j] *= 0.5
        i = nt_idx(mt)
        t = mt

        uf = u_flags[i]; pi = pos[i]; my_team = team[i]
        opp = a1 if my_team == 0 else a0
        my_rng = rng[i]

        if uf & (UF_REGEN | UF_TESLA):
            if (uf & UF_REGEN) != 0 and t - lrt[i] >= 1.0:
                nh_r = hp[i] + max_hp[i] * arena.regen_rate[i] * (t - lrt[i]); lrt[i] = t
                hp[i] = max_hp[i] if nh_r > max_hp[i] else nh_r
            if (uf & UF_TESLA) != 0:
                d_row_t = dist_tbl[pi]
                if not any(d_row_t[pos[j]] <= 3 for j in opp):
                    for j in (a0 if my_team == 0 else a1):
                        if j != i and inv[j] <= t: inv[i] = t + 0.30; break
                    nt[i] = t + 0.25; continue
                inv[i] = 0.0

        is_mortar = (uf & UF_MORTAR) != 0
        ti = tgt[i]
        if ti < 0 or hp[ti] <= 0.0 or (has_invis and inv[ti] > t) or (is_mortar and dist_tbl[pi][pos[ti]] < 2):
            bd = 99; bh = 1e18; min_inv = 1e9; ti = -1; dr = dist_tbl[pi]
            for j in opp:
                if has_invis and inv[j] > t:
                    if inv[j] < min_inv: min_inv = inv[j]
                    continue
                dj = dr[pos[j]]
                if is_mortar and dj < 2: continue
                if dj < bd or (dj == bd and hp[j] < bh):
                    bd = dj; bh = hp[j]; ti = j
            if ti == -1:
                tgt[i] = -1
                nt[i] = (t + 0.05 if min_inv < t + 0.05 else min_inv) if min_inv < 1e9 else (t + 0.40)
                continue
            tgt[i] = ti

        pt = pos[ti]; d = dist_tbl[pi][pt]

        if (uf & UF_DASH_STRIKE) != 0 and d > my_rng and d <= 3:
            dh = -1; oa = occ0 | occ1
            for nb in toward_tbl[pt][pi]:
                if (oa & hbit[nb]) == 0:
                    dh = nb; break
            if dh == -1:
                bhd = 99; drp = dist_tbl[pi]
                for nb in nbrs_tbl[pt]:
                    if (oa & hbit[nb]) == 0 and drp[nb] < bhd: bhd = drp[nb]; dh = nb
            if dh != -1:
                xm = hbit[pi] | hbit[dh]
                if my_team == 0: occ0 ^= xm
                else: occ1 ^= xm
                pos[i] = dh; pi = dh; d = 1

        if d > my_rng:
            mv = mv_int[i]
            if mv <= 0.0:
                alt = -1; bad = my_rng + 1; dr = dist_tbl[pi]; mr = 2 if is_mortar else 1
                for j in opp:
                    if not has_invis or inv[j] <= t:
                        dj = dr[pos[j]]
                        if mr <= dj <= my_rng and dj < bad: bad = dj; alt = j
                if alt != -1: tgt[i] = alt; nt[i] = t + 0.05
                else: nt[i] = t + 0.40
                continue
            oa = occ0 | occ1
            for nb in toward_tbl[pi][pt]:
                if (oa & hbit[nb]) == 0:
                    xm = hbit[pi] | hbit[nb]
                    if my_team == 0: occ0 ^= xm
                    else: occ1 ^= xm
                    pos[i] = nb; nt[i] = t + mv
                    break
            else:
                dr = dist_tbl[pi]
                for j in opp:
                    if (not has_invis or inv[j] <= t) and dr[pos[j]] <= my_rng:
                        tgt[i] = j; nt[i] = t + 0.05
                        break
                else:
                    drt = dist_tbl[pt]
                    for nb in nbrs_tbl[pi]:
                        if (oa & hbit[nb]) == 0 and drt[nb] <= d:
                            xm = hbit[pi] | hbit[nb]
                            if my_team == 0: occ0 ^= xm
                            else: occ1 ^= xm
                            pos[i] = nb; nt[i] = t + mv
                            break
                    else:
                        nt[i] = t + 0.20
            continue

        # Attack
        hc = hits[i] + 1; hits[i] = hc
        base_hit = (dmg_base[i] * dom[i]) if arena.last_stand_active else dmg_base[i]
        next_delay = ai[i]
        it_f = 0; lance_line = False

        if uf:
            if (uf & UF_WARRIOR) != 0: base_hit *= (1.0 + arena.warrior_stack_bonus[i] * (hc - 1 if hc <= 5 else 4))
            if (uf & UF_BLASTER) != 0 and d > 1: base_hit *= (1.0 + arena.blaster_bonus[i] * (d - 1 if d <= 4 else 3))
            if (uf & UF_CRIT) != 0:
                prng = (prng * 1664525 + 1013904223) & 0xFFFFFFFF
                if (prng & 1023) < int(arena.crit_p[i] * 1024.0): base_hit *= arena.crit_mult[i]
            if (uf & UF_RANGER) != 0: next_delay /= (1.0 + arena.ranger_stack_bonus[i] * (hc if hc <= 10 else 10))
            if (uf & UF_ITEMS) != 0:
                it_f = item_flags[i]
                if (it_f & IT_DAGGER) != 0 and hc <= DAGGER_BOOSTED_ATTACKS:
                    next_delay /= DAGGER_HIT_SPEED_MULT
                if hc == 1 and (it_f & IT_LEGENDARY_LANCE) != 0:
                    # Knocked out of the arena: the first hit removes the target.
                    base_hit = (hp[ti] + (sh[ti] if has_shield else 0.0) + 1.0) / max(1e-9, dtm[ti])
                elif hc <= 3 and (it_f & IT_PRINCES_LANCE) != 0:
                    # Pushed back 2 tiles: the target loses ~0.6 s walking back.
                    if nt[ti] < t + 0.6: nt[ti] = t + 0.6

        code, per, p0i, p1i, p2i, _, scale_i = ab_specs[i]
        pm = 1.0; p_aoe = False; total_dealt = 0.0

        if code == AB_ARCHER_FOCUS:
            if hc >= int(p0i): pm = scale_i
        elif code != 0 and code <= 8 and (per == 0 or hc % per == 0):
            if code == AB_OPENER_CRIT:
                if hc == 1: pm = scale_i
            elif code == AB_RAPID_OPENER:
                if hc <= int(p0i): next_delay *= p1i
            elif code <= AB_RAPID_RAMP:
                mst = int(p1i)
                next_delay /= (1.0 + p0i * (hc if hc <= mst else mst))
            elif code <= AB_PANCAKE_CRIT:
                pm = scale_i
            elif code == AB_SHIELD_SLAM:
                sh[i] += max_hp[i] * p1i; pm = scale_i
            else:
                sh[i] += max_hp[i] * p2i

        if (code > 8 and code != AB_ARCHER_FOCUS and (per == 0 or hc % per == 0)) or it_f != 0:
            opp_occ = occ1 if my_team == 0 else occ0
            skip = False
            if it_f == 0:
                if code in (AB_CLEAVE_AOE, AB_ARROW_SPLASH, AB_BOMB_SPLASH, AB_MORTAR_AOE):
                    ch_h = pi if code == AB_CLEAVE_AOE else pt
                    if (opp_occ & ~hbit[pt] & RAD1_MASK[ch_h]) == 0: p_aoe = True; skip = True
                elif code == AB_PIERCE_LINE:
                    if (opp_occ & LINE2_MASK[pi][pt]) == 0: p_aoe = True; skip = True
                elif code == AB_BOOMERANG_LINE:
                    if (opp_occ & LINE2_MASK[pi][pt]) == 0:
                        p_aoe = True; pm = scale_i; skip = True
                elif code == AB_JUMP_SLAM and hc != 1 and (hc % int(p0i)) != 0:
                    skip = True
            if not skip:
                box.aa = aa; box.ab = ab; box.occ0 = occ0; box.occ1 = occ1
                pm_ex, p_aoe, ex_d, next_delay = _exec_ability_box(
                    box, i, ti, pi, pt, d, hc, code, it_f, lance_line, base_hit, ab_mult[i], next_delay, t,
                    opp, a0 if my_team == 0 else a1, opp_occ,
                )
                if code > 8:
                    pm = pm_ex
                aa = box.aa; ab = box.ab; occ0 = box.occ0; occ1 = box.occ1
                total_dealt += ex_d
                pt = pos[ti]

        p_dmg = base_hit * pm; total_dealt += p_dmg
        killed_tgt = False
        if hp[ti] > 0.0:
            amt = p_dmg * dtm[ti]
            it_t = item_flags[ti] if has_items else 0
            if has_shield or it_t:
                sh_t = sh[ti] if has_shield else 0.0
                if p_aoe and (it_t & IT_DRAGON_SCALE) != 0: amt *= 0.80
                if sh_t > 0.0:
                    if sh_t >= amt: sh[ti] = sh_t - amt; amt = 0.0
                    else: amt -= sh_t; sh[ti] = 0.0
            if amt > 0.0:
                nhp = hp[ti] - amt
                if nhp > 0.0:
                    hp[ti] = nhp
                    if has_clan_cape:
                        c_hr = arena.clan_heal_ratio[ti]
                        if c_hr > 0.0 and ch[ti] == 0 and nhp < 0.50 * max_hp[ti]:
                            ch[ti] = 1; mhp = max_hp[ti]; nh2 = nhp + mhp * c_hr
                            hp[ti] = mhp if nh2 > mhp else nh2
                        if (it_t & IT_CAPE) != 0 and cu[ti] == 0 and hp[ti] < 0.50 * max_hp[ti]:
                            cu[ti] = 1
                            if inv[ti] < t + 5.0: inv[ti] = t + 5.0
                            ai[ti] /= 1.5
                    if not p_aoe and (it_t & IT_DRAGON_SCALE) != 0 and pos[ti] >= 0 and d <= 1:
                        thorn = max_hp[ti] * 0.03
                        if hp[i] > thorn:
                            hp[i] -= thorn
                        else:
                            hp[i] = 1e-6
                            if has_shield:
                                sh[i] = 0.0
                            box.aa = aa; box.ab = ab; box.occ0 = occ0; box.occ1 = occ1
                            _apply_damage_slow(box, ti, i, 1.0 / max(1e-9, dtm[i]), True, t)
                            aa = box.aa; ab = box.ab; occ0 = box.occ0; occ1 = box.occ1
                elif (fm & FT_ON_KO) == 0 and not arena.last_stand_active and (it_t & IT_LUMBERJACK) == 0:
                    pt_k = pos[ti]
                    hp[ti] = 0.0; nt[ti] = 1e9
                    if team[ti] == 0:
                        if pt_k >= 0: occ0 &= ~hbit[pt_k]
                        a0.remove(ti)
                        if is_nc[ti] == 0: aa -= 1
                    else:
                        if pt_k >= 0: occ1 &= ~hbit[pt_k]
                        a1.remove(ti)
                        if is_nc[ti] == 0:
                            ab -= 1
                            if box.fk is None and arena.is_building[ti] == 0 and arena.is_summon[ti] == 0:
                                box.fk = arena.troop_ids[ti]
                    killed_tgt = True
                else:
                    hp[ti] = 0.0001
                    if has_shield: sh[ti] = 0.0
                    box.aa = aa; box.ab = ab; box.occ0 = occ0; box.occ1 = occ1
                    killed_tgt = _apply_damage_slow(box, i, ti, (amt + 1.0) / max(1e-9, dtm[ti]), p_aoe, t)
                    aa = box.aa; ab = box.ab; occ0 = box.occ0; occ1 = box.occ1

        if (uf & UF_LIFESTEAL) != 0 and hp[i] > 0.0:
            nh_l = hp[i] + total_dealt * arena.lifesteal[i]
            hp[i] = max_hp[i] if nh_l > max_hp[i] else nh_l

        if killed_tgt and (code == AB_SOUL_CLEAVE or code == AB_CHAIN_DASH):
            if code == AB_SOUL_CLEAVE and hp[i] > 0.0:
                box.aa = aa; box.ab = ab; box.occ0 = occ0; box.occ1 = occ1
                _spawn_skeleton(box, i, t)
                aa = box.aa; ab = box.ab; occ0 = box.occ0; occ1 = box.occ1
            elif hp[i] > 0.0:
                drng = int(p2i); dr = dist_tbl[pi]; oa = occ0 | occ1
                for ej in opp:
                    if (not has_invis or inv[ej] <= t) and dr[pos[ej]] <= drng:
                        for nb in nbrs_tbl[pos[ej]]:
                            if (oa & hbit[nb]) == 0:
                                xm = hbit[pi] | hbit[nb]
                                if my_team == 0: occ0 ^= xm
                                else: occ1 ^= xm
                                pos[i] = nb; tgt[i] = ej; break
                        break

        if hp[i] > 0.0: nt[i] = t + next_delay

    return _finish_round(aa, ab, a0, a1, arena.bld_or_sum_mask | arena.nc_mask, t, box.fk)


# ---------------------------------------------------------------------------
# Public Entrypoints
# ---------------------------------------------------------------------------


_COMPILE_CACHE: dict[Any, _CompiledArena] = {}
_COMPILE_CACHE_MAX = 256
_LAST_CALL: tuple[Any, Any, str | None, _CompiledArena] | None = None


def simulate_round(
    our_units: Iterable[SimUnit],
    opp_units: Iterable[SimUnit],
    *,
    modifier: str | None = None,
    our_tiles: Mapping[Any, str] | None = None,
    opp_tiles: Mapping[Any, str] | None = None,
    our_traits: Mapping[str, int] | None = None,
    opp_traits: Mapping[str, int] | None = None,
    seed: int = 0,
    context: Any = None,
    trace: list | None = None,
) -> SimResult:
    """Simulate a single round of Merge Tactics combat on the 8x5 hex grid."""
    global _LAST_CALL
    if context is not None or trace is not None:
        from mt_combat import fight
        return fight(our_units, opp_units, modifier=modifier, seed=seed, context=context,
                     traits=(our_traits, opp_traits), tiles=(our_tiles, opp_tiles), trace=trace)
    our_t = type(our_units)
    opp_t = type(opp_units)
    our_seq = our_units if (our_t is tuple or our_t is list) else tuple(our_units)
    opp_seq = opp_units if (opp_t is tuple or opp_t is list) else tuple(opp_units)

    if our_tiles is None and opp_tiles is None and our_traits is None and opp_traits is None:
        lc = _LAST_CALL
        if lc is not None and (modifier is lc[2] or modifier == lc[2]) and our_seq == lc[0] and opp_seq == lc[1]:
            arena = lc[3]
            if arena.use_fast_core:
                return _run_fast_sim(arena, seed, False, 1)
            return _run_compiled(arena, seed, in_place=False)
        key: Any = None
        try:
            key = (
                our_seq if type(our_seq) is tuple else tuple(our_seq),
                opp_seq if type(opp_seq) is tuple else tuple(opp_seq),
                modifier,
            )
            arena = _COMPILE_CACHE.get(key)
            if arena is not None:
                _LAST_CALL = (
                    key[0] if type(our_seq) is tuple else our_seq[:],
                    key[1] if type(opp_seq) is tuple else opp_seq[:],
                    modifier,
                    arena,
                )
                if arena.use_fast_core:
                    return _run_fast_sim(arena, seed, False, 1)
                return _run_compiled(arena, seed, in_place=False)
        except TypeError:
            key = None
        arena = _compile_setup(our_seq, opp_seq, modifier, our_tiles, opp_tiles, our_traits, opp_traits)
        if key is not None:
            if len(_COMPILE_CACHE) >= _COMPILE_CACHE_MAX:
                _COMPILE_CACHE.clear()
            _COMPILE_CACHE[key] = arena
            _LAST_CALL = (
                key[0] if type(our_seq) is tuple else our_seq[:],
                key[1] if type(opp_seq) is tuple else opp_seq[:],
                modifier,
                arena,
            )
            if arena.use_fast_core:
                return _run_fast_sim(arena, seed, False, 1)
            return _run_compiled(arena, seed, in_place=False)
        return _run_compiled(arena, seed, in_place=True)

    arena = _compile_setup(our_seq, opp_seq, modifier, our_tiles, opp_tiles, our_traits, opp_traits)
    return _run_compiled(arena, seed, in_place=True)


_FAST_SIM_PARAMS_PATH = Path(__file__).resolve().parent / "assets/combat_params_s12.json"
_FAST_SIM_PLATT_CACHE: dict[str, Any] | None = None
_FAST_SIM_PLATT_LOADED: bool = False


def load_fast_sim_calibrator(
    path: str | Path | None = None,
    *,
    require_enabled: bool = True,
) -> dict[str, Any] | None:
    """Load the fast-sim Platt calibrator from ``assets/combat_params_s12.json``."""
    target = Path(path) if path is not None else _FAST_SIM_PARAMS_PATH
    if not target.is_file():
        return None
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if require_enabled and not bool(payload.get("enabled", False)):
        return None
    cal = payload.get("fast_sim_calibrator")
    if not isinstance(cal, Mapping):
        return None
    platt = cal.get("platt")
    if not isinstance(platt, Mapping) or "a" not in platt or "b" not in platt:
        return None
    return {
        "target": str(cal.get("target", "lost_hp")),
        "a": float(platt["a"]),
        "b": float(platt["b"]),
        "eps": float(platt.get("eps", 1e-3)),
    }


def _default_fast_sim_calibrator(*, refresh: bool = False) -> dict[str, Any] | None:
    global _FAST_SIM_PLATT_CACHE, _FAST_SIM_PLATT_LOADED
    if os.environ.get("MT_CALIBRATED_COMBAT", "1") == "0":
        return None
    if refresh or not _FAST_SIM_PLATT_LOADED:
        _FAST_SIM_PLATT_CACHE = load_fast_sim_calibrator(_FAST_SIM_PARAMS_PATH, require_enabled=True)
        _FAST_SIM_PLATT_LOADED = True
    return _FAST_SIM_PLATT_CACHE


def calibrate_win_prob(
    raw_win_prob: float,
    calibrator: Mapping[str, Any] | None = None,
) -> float:
    """Apply monotone Platt scaling to a raw ``estimate_matchup`` win probability.

    Lazily loads ``fast_sim_calibrator.platt`` from ``assets/combat_params_s12.json``
    when *calibrator* is ``None`` and calibration is enabled.
    """
    p_win = min(1.0, max(0.0, float(raw_win_prob)))
    cal = _default_fast_sim_calibrator() if calibrator is None else calibrator
    if not cal:
        return p_win
    if isinstance(cal.get("platt"), Mapping):
        platt = cal["platt"]
        target = str(cal.get("target", "lost_hp"))
    else:
        platt = cal
        target = str(cal.get("target", "lost_hp"))
    if "a" not in platt or "b" not in platt:
        return p_win
    a = max(0.0, float(platt["a"]))
    b = float(platt["b"])
    eps = min(0.25, max(1e-9, float(platt.get("eps", 1e-3))))

    def _platt_apply(p: float) -> float:
        pc = min(1.0 - eps, max(eps, p))
        z = a * math.log(pc / (1.0 - pc)) + b
        zc = min(30.0, max(-30.0, z))
        return 1.0 / (1.0 + math.exp(-zc))

    if target == "lost_hp":
        return 1.0 - _platt_apply(1.0 - p_win)
    return _platt_apply(p_win)


def estimate_matchup(
    our_units: Iterable[SimUnit],
    opp_units: Iterable[SimUnit],
    *,
    n_rollouts: int = 5,
    modifier: str | None = None,
    our_tiles: Mapping[Any, str] | None = None,
    opp_tiles: Mapping[Any, str] | None = None,
    our_traits: Mapping[str, int] | None = None,
    opp_traits: Mapping[str, int] | None = None,
    seed: int = 0,
    win_weight: float = 1.0,
    hp_weight: float = 0.1,
    calibrate: bool = False,
) -> MatchupEstimate:
    """Estimate win probability, expected HP delta, and composite score over N rollouts."""
    global _LAST_CALL
    n = int(n_rollouts)
    if n <= 0:
        return MatchupEstimate(0.0, 0.0, 0.0)

    our_t = type(our_units)
    opp_t = type(opp_units)
    our_seq = our_units if (our_t is tuple or our_t is list) else tuple(our_units)
    opp_seq = opp_units if (opp_t is tuple or opp_t is list) else tuple(opp_units)

    arena: _CompiledArena | None = None
    if our_tiles is None and opp_tiles is None and our_traits is None and opp_traits is None:
        lc = _LAST_CALL
        if lc is not None and (modifier is lc[2] or modifier == lc[2]) and our_seq == lc[0] and opp_seq == lc[1]:
            arena = lc[3]
        else:
            key: Any = None
            try:
                key = (
                    our_seq if type(our_seq) is tuple else tuple(our_seq),
                    opp_seq if type(opp_seq) is tuple else tuple(opp_seq),
                    modifier,
                )
                arena = _COMPILE_CACHE.get(key)
            except TypeError:
                key = None
            if arena is None:
                arena = _compile_setup(our_seq, opp_seq, modifier, our_tiles, opp_tiles, our_traits, opp_traits)
                if key is not None:
                    if len(_COMPILE_CACHE) >= _COMPILE_CACHE_MAX:
                        _COMPILE_CACHE.clear()
                    _COMPILE_CACHE[key] = arena
            if key is not None:
                _LAST_CALL = (
                    key[0] if type(our_seq) is tuple else our_seq[:],
                    key[1] if type(opp_seq) is tuple else opp_seq[:],
                    modifier,
                    arena,
                )
    if arena is None:
        arena = _compile_setup(our_seq, opp_seq, modifier, our_tiles, opp_tiles, our_traits, opp_traits)

    if arena.use_fast_core and n > 1:
        wins, sum_hp = _run_fast_sim(arena, seed, False, n)
    else:
        wins = 0
        sum_hp = 0
        for r in range(n):
            res = _run_compiled(arena, seed + r * 1009, in_place=False)
            if res.win:
                wins += 1
            sum_hp += res.hp_delta

    win_prob = wins / n
    if calibrate:
        win_prob = calibrate_win_prob(win_prob)
    expected_hp_delta = sum_hp / n
    score = win_weight * win_prob + hp_weight * expected_hp_delta
    return MatchupEstimate(win_prob, expected_hp_delta, score)
