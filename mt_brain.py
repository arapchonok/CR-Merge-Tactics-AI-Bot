"""Tactical decision engine for Merge Tactics Season 12 (Royale King)."""

from __future__ import annotations

import json
import time
import os
import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from contracts import (
    ActionKind,
    BENCH_SIZE,
    BotAction,
    GRID_COLS,
    GRID_ROWS,
    HexCoord,
    MatchShadowState,
    OPPONENT_BAR_SIZE,
    OwnedUnit,
    QuestOption,
    SPECIAL_TILE_TYPES,
    ScreenMode,
    ScreenObservation,
    ShopOffer,
    TILE_ARENAS,
)
from mt_belief import BeliefPoolTracker
from mt_data import (
    BOARD_MODIFIER_IDS,
    BUILDING_MODIFIER_IDS,
    ITEMS,
    TRAITS,
    TROOPS,
    _normalize_id,
    get_item,
    get_quest_reward,
    get_trait,
    get_troop,
)
from mt_rules import fast_win, pool_capacity_for_troop, effective_sell_refund as sell_refund
from mt_position import DiveRisk, complete_scout, matchup_slot, usable_scout
from mt_sim import SimUnit, estimate_matchup

STAR_MULTIPLIERS: dict[int, float] = {
    1: 1.0,
    2: 2.8,
    3: 8.5,
    4: 18.0,
}

# Learned board values (assets/board_values_s12.json): what each troop and trait tier adds to the
# win logit, in place of cost-shaped base_power * star multipliers and one bonus for every trait.
BOARD_VALUES_PATH = Path(__file__).resolve().parent / "assets" / "board_values_s12.json"
BOARD_VALUES_SCALE = float(os.environ.get("MT_BOARD_VALUES_SCALE", "170") or 170)  # points per logit
_BOARD_VALUES: dict[str, Any] | None = None


def unit_power(troop_id: str | None, stars: int) -> float:
    """Evaluator points of one unit at a star level."""
    if _BOARD_VALUES is None:
        return get_troop(troop_id).base_power * STAR_MULTIPLIERS[stars]
    row = _BOARD_VALUES["units"].get(get_troop(troop_id).troop_id) or _BOARD_VALUES["mean"]
    return row[stars - 1]


def card_quality(troop_id: str | None) -> float:
    """Worth of owning a card, on the base_power scale (10 for a 2-cost, 26 for a 5-cost)."""
    base = get_troop(troop_id).base_power
    if _BOARD_VALUES is None:
        return base
    return _BOARD_VALUES["quality"].get(get_troop(troop_id).troop_id, base)


SWAP_HYSTERESIS = 3.5
MOVE_HYSTERESIS = 2.5
DUP_TROOP_PENALTY = 40.0
CORNER_CARRY_CLUMP_PENALTY = 5.0
SAME_GROUP_CARRY_ADJ_PENALTY = 5.5

ALL_HEXES: tuple[HexCoord, ...] = tuple(
    HexCoord(r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)
)
HEX_TO_IDX: dict[HexCoord, int] = {h: idx for idx, h in enumerate(ALL_HEXES)}
CORNER_LEFT_IDX = 15   # HexCoord(3, 0)
CORNER_RIGHT_IDX = 19  # HexCoord(3, 4)
CORNER_CARRY_HEX_IDXS: frozenset[int] = frozenset({10, 14, 15, 19})


@dataclass(frozen=True, slots=True)
class MetaArchetype:
    """Empirical & pro Season 12 Royale King meta composition ranked by mt_sim & pro winrate."""

    archetype_id: str
    name: str
    tier: str
    sim_win_rate: float
    core_troops: tuple[str, ...]
    flex_troops: tuple[str, ...]
    primary_traits: tuple[tuple[str, int], ...]
    required_quest_troops: frozenset[str] = frozenset()
    preferred_emblems: frozenset[str] = frozenset()
    favored_modifiers: frozenset[str] = frozenset()
    min_frontline: int = 2
    min_backline: int = 1
    anti_duchess: bool = False
    duchess_affinity: float = 0.0


# Official mergetactics.gg/troops Season 12 Tier List (all 29 troops)
MTGG_S12_TROOP_TIERS: dict[str, str] = {
    # S-Tier (2)
    "mega_knight": "S",
    "musketeer": "S",
    # A-Tier (11)
    "executioner": "A",
    "giant_skeleton": "A",
    "dark_prince": "A",
    "princess": "A",
    "pekka": "A",
    "bandit": "A",
    "valkyrie": "A",
    "magic_archer": "A",
    "skeleton_king": "A",
    "boss_bandit": "A",
    "golden_knight": "A",
    # B-Tier (11)
    "dart_goblin": "B",
    "archer_queen": "B",
    "witch": "B",
    "giant": "B",
    "goblin_demolisher": "B",
    "firecracker": "B",
    "royal_giant": "B",
    "bomber": "B",
    "knight": "B",
    "spear_goblin": "B",
    "mini_pekka": "B",
    # C-Tier (4)
    "goblin_machine": "C",
    "archer": "C",
    "stab_goblin": "C",
    "barbarian": "C",
    # D-Tier (1)
    "royal_ghost": "D",
}
MTGG_TIER_ORDER: dict[str, int] = {"D": 0, "C": 1, "B": 2, "A": 3, "S": 4}
MTGG_TIER_SHOP_ADJ: dict[str, float] = {
    "S": 0.75,
    "A": 0.35,
    "B": 0.0,
    "C": -0.35,
    "D": -0.75,
}


# Ranked across 37,800 mt_sim 2-star round-robin combats + Season 12 Dec 8 Arbaz & TheBuilderMain pro builds
META_ARCHETYPES: tuple[MetaArchetype, ...] = (
    MetaArchetype(
        archetype_id="tank_superstar_fortress_q",
        name="4-Tank Undead Clan Superstar Fortress (Quest Giant Skeleton)",
        tier="S+",
        sim_win_rate=0.922,
        core_troops=("giant", "archer_queen", "giant_skeleton", "witch", "boss_bandit", "mega_knight"),
        flex_troops=("knight", "musketeer", "pekka", "valkyrie", "skeleton_king"),
        primary_traits=(("tank", 4), ("clan", 2), ("undead", 2), ("superstar", 2)),
        required_quest_troops=frozenset({"giant_skeleton"}),
        preferred_emblems=frozenset({"tank_emblem", "superstar_emblem", "clan_emblem", "undead_emblem"}),
        favored_modifiers=frozenset({"cursed_tile", "trait_training", "trait_gift", "equipment_training"}),
        anti_duchess=True,
    ),
    MetaArchetype(
        archetype_id="arbaz_4tank_ace_superstar",
        name="Arbaz 4-Tank Ace Clan Superstar Anti-Duchess Wall",
        tier="S+",
        sim_win_rate=0.875,
        core_troops=("giant", "knight", "boss_bandit", "mega_knight", "archer_queen", "pekka"),
        flex_troops=("musketeer", "witch", "dark_prince", "valkyrie"),
        primary_traits=(("tank", 4), ("ace", 2), ("clan", 2), ("superstar", 2)),
        preferred_emblems=frozenset({"tank_emblem", "superstar_emblem", "clan_emblem", "ace_emblem"}),
        favored_modifiers=frozenset({"cursed_tile", "monster_drink", "equipment_training", "last_stand"}),
        anti_duchess=True,
    ),
    MetaArchetype(
        archetype_id="empress_4tank_noble_musketeer",
        name="Spirit Empress 4-Tank Double-S Mega Knight & Musketeer Fortress",
        tier="S+",
        sim_win_rate=0.868,
        core_troops=("mega_knight", "musketeer", "boss_bandit", "giant", "knight", "archer_queen"),
        flex_troops=("princess", "golden_knight", "royal_giant", "giant_skeleton"),
        primary_traits=(("tank", 4), ("noble", 2), ("clan", 2), ("superstar", 2)),
        preferred_emblems=frozenset({"tank_emblem", "noble_emblem", "superstar_emblem", "clan_emblem"}),
        favored_modifiers=frozenset({"cursed_tile", "equipment_training", "trait_training", "monster_drink"}),
        anti_duchess=True,
    ),
    MetaArchetype(
        archetype_id="tank_superstar_fortress",
        name="4-Tank Clan Superstar Bastion",
        tier="S+",
        sim_win_rate=0.849,
        core_troops=("giant", "knight", "goblin_machine", "boss_bandit", "mega_knight", "archer_queen"),
        flex_troops=("pekka", "witch", "valkyrie", "musketeer"),
        primary_traits=(("tank", 4), ("clan", 2), ("superstar", 2)),
        preferred_emblems=frozenset({"tank_emblem", "superstar_emblem", "clan_emblem"}),
        favored_modifiers=frozenset({"cursed_tile", "monster_drink", "equipment_training"}),
        anti_duchess=True,
    ),
    MetaArchetype(
        archetype_id="arbaz_4tank_holy_gk",
        name="Arbaz Full-Tank Holy Golden Knight & Dark Prince Brawlers",
        tier="S",
        sim_win_rate=0.812,
        core_troops=("giant", "knight", "boss_bandit", "mega_knight", "golden_knight", "dark_prince"),
        flex_troops=("valkyrie", "pekka", "skeleton_king", "archer_queen"),
        primary_traits=(("tank", 4), ("ace", 2), ("noble", 2), ("warrior", 2)),
        preferred_emblems=frozenset({"tank_emblem", "warrior_emblem", "noble_emblem", "clan_emblem"}),
        favored_modifiers=frozenset({"equipment_training", "last_stand", "cursed_tile", "tile_training"}),
        min_frontline=3,
        min_backline=0,
        anti_duchess=True,
    ),
    MetaArchetype(
        archetype_id="forest_ace_vanguard",
        name="TheBuilderMain 4-Forest 2-Ace Vanguard",
        tier="S",
        sim_win_rate=0.797,
        core_troops=("firecracker", "magic_archer", "bandit", "boss_bandit", "mini_pekka", "mega_knight"),
        flex_troops=("executioner", "pekka", "dark_prince"),
        primary_traits=(("forest", 4), ("ace", 2), ("tank", 2), ("assassin", 2)),
        preferred_emblems=frozenset({"forest_emblem", "ace_emblem", "tank_emblem", "assassin_emblem"}),
        favored_modifiers=frozenset({"tile_training", "invisibility_tile", "last_stand", "trait_training"}),
    ),
    MetaArchetype(
        archetype_id="ace_clan_juggernaut_q",
        name="4-Ace 2-Clan Superstar Juggernaut (Quest Executioner)",
        tier="S",
        sim_win_rate=0.747,
        core_troops=("pekka", "executioner", "dark_prince", "mega_knight", "giant", "archer_queen"),
        flex_troops=("mini_pekka", "valkyrie", "boss_bandit", "bandit"),
        primary_traits=(("ace", 4), ("clan", 2), ("tank", 2), ("superstar", 2)),
        required_quest_troops=frozenset({"executioner"}),
        preferred_emblems=frozenset({"ace_emblem", "clan_emblem", "superstar_emblem", "tank_emblem"}),
        favored_modifiers=frozenset({"last_stand", "monster_drink", "equipment_training", "merge_training"}),
    ),
    MetaArchetype(
        archetype_id="clan_undead_ace_triad",
        name="Arbaz/TheBuilderMain 6-Synergy Clan Undead Ace Triad",
        tier="S",
        sim_win_rate=0.722,
        core_troops=("giant", "archer_queen", "witch", "skeleton_king", "dark_prince", "mega_knight"),
        flex_troops=("knight", "golden_knight", "valkyrie", "pekka"),
        primary_traits=(("clan", 2), ("undead", 2), ("ace", 2), ("tank", 2), ("warrior", 2), ("superstar", 2)),
        preferred_emblems=frozenset({"ace_emblem", "clan_emblem", "undead_emblem", "superstar_emblem"}),
        favored_modifiers=frozenset({"trait_training", "trait_gift", "trait_dummy"}),
        anti_duchess=True,
    ),
    MetaArchetype(
        archetype_id="noble_forest_citadel",
        name="4-Noble Boss Bandit Firecracker Citadel",
        tier="S",
        sim_win_rate=0.717,
        core_troops=("knight", "musketeer", "princess", "golden_knight", "firecracker", "boss_bandit"),
        flex_troops=("royal_giant", "witch", "skeleton_king"),
        primary_traits=(("noble", 4), ("forest", 2), ("tank", 2), ("blaster", 2)),
        preferred_emblems=frozenset({"noble_emblem", "forest_emblem", "tank_emblem", "blaster_emblem"}),
        favored_modifiers=frozenset({"invisibility_tile", "building_training", "trait_training"}),
    ),
    MetaArchetype(
        archetype_id="assassin_dive_pack",
        name="4-Assassin 2-Ace 2-Forest Dive Pack",
        tier="S",
        sim_win_rate=0.709,
        core_troops=("stab_goblin", "royal_ghost", "bandit", "boss_bandit", "mini_pekka", "mega_knight"),
        flex_troops=("barbarian", "dark_prince", "pekka"),
        primary_traits=(("assassin", 4), ("forest", 2), ("ace", 2), ("tank", 2)),
        preferred_emblems=frozenset({"assassin_emblem", "ace_emblem", "forest_emblem"}),
        favored_modifiers=frozenset({"tile_training", "invisibility_tile", "youre_mine", "last_stand"}),
        min_frontline=2,
        min_backline=0,
    ),
    MetaArchetype(
        archetype_id="thebuildermain_6trait_tempo",
        name="TheBuilderMain 6-Trait Ranger Tank Warrior Staple",
        tier="S-",
        sim_win_rate=0.685,
        core_troops=("archer", "giant", "musketeer", "golden_knight", "dark_prince", "mega_knight"),
        flex_troops=("valkyrie", "knight", "archer_queen", "pekka"),
        primary_traits=(("ace", 2), ("clan", 2), ("noble", 2), ("ranger", 2), ("tank", 2), ("warrior", 2)),
        preferred_emblems=frozenset({"tank_emblem", "warrior_emblem", "noble_emblem", "clan_emblem"}),
        favored_modifiers=frozenset({"trait_training", "trait_gift", "trait_dummy", "smart_trade"}),
        anti_duchess=True,
    ),
    MetaArchetype(
        archetype_id="superstar_titan_core",
        name="4-Superstar 2-Tank Clan Ace Titans",
        tier="S-",
        sim_win_rate=0.664,
        core_troops=("archer_queen", "goblin_machine", "witch", "pekka", "giant", "mega_knight"),
        flex_troops=("royal_giant", "knight", "valkyrie"),
        primary_traits=(("superstar", 4), ("clan", 2), ("ace", 2), ("tank", 2)),
        preferred_emblems=frozenset({"superstar_emblem", "tank_emblem", "clan_emblem", "ace_emblem"}),
        favored_modifiers=frozenset({"monster_drink", "first_choice", "first_free"}),
    ),
    MetaArchetype(
        archetype_id="budget_4tank_ranger_stabilizer",
        name="20-Elixir 4-Tank Ranger Royale King Stabilizer",
        tier="A+",
        sim_win_rate=0.640,
        core_troops=("giant", "knight", "boss_bandit", "mega_knight", "archer", "musketeer"),
        flex_troops=("valkyrie", "archer_queen", "goblin_machine"),
        primary_traits=(("tank", 4), ("clan", 2), ("noble", 2), ("ranger", 2)),
        preferred_emblems=frozenset({"tank_emblem", "clan_emblem", "noble_emblem", "ranger_emblem"}),
        favored_modifiers=frozenset({"cursed_tile", "smart_trade", "trade_training"}),
        anti_duchess=True,
    ),
    MetaArchetype(
        archetype_id="clan_ace_bastion",
        name="4-Clan 2-Ace Sustain Bastion",
        tier="A+",
        sim_win_rate=0.591,
        core_troops=("archer", "valkyrie", "giant", "archer_queen", "pekka", "mega_knight"),
        flex_troops=("dark_prince", "mini_pekka", "barbarian"),
        primary_traits=(("clan", 4), ("ace", 2), ("tank", 2), ("superstar", 2)),
        preferred_emblems=frozenset({"clan_emblem", "ace_emblem", "tank_emblem", "warrior_emblem"}),
        favored_modifiers=frozenset({"merge_training", "smart_trade", "trade_training"}),
    ),
    # Season 12 Dagger Duchess comps (TheBuilderMain "Scissors" builds on mergetactics.gg, Dec 2026):
    # 4 Ace with the Duchess' Dagger on a merged melee carry.
    MetaArchetype(
        archetype_id="duchess_ace_valkyrie",
        name="Duchess 4-Ace Dagger Valkyrie (Scissors-1)",
        tier="S",
        sim_win_rate=0.590,
        core_troops=("mega_knight", "mini_pekka", "pekka", "valkyrie", "archer_queen", "dark_prince"),
        flex_troops=("golden_knight", "executioner", "giant"),
        primary_traits=(("ace", 4), ("clan", 2), ("superstar", 2), ("warrior", 2)),
        preferred_emblems=frozenset({"ace_emblem", "clan_emblem", "warrior_emblem"}),
        favored_modifiers=frozenset({"last_stand", "monster_drink", "merge_training"}),
        duchess_affinity=14.0,
    ),
    MetaArchetype(
        archetype_id="duchess_ace_golden_knight",
        name="Duchess 4-Ace Dagger Golden Knight (Scissors-2)",
        tier="S",
        sim_win_rate=0.585,
        core_troops=("mega_knight", "mini_pekka", "pekka", "dark_prince", "golden_knight", "knight"),
        flex_troops=("valkyrie", "executioner", "boss_bandit"),
        primary_traits=(("ace", 4), ("noble", 2), ("warrior", 2), ("tank", 2)),
        preferred_emblems=frozenset({"ace_emblem", "noble_emblem", "warrior_emblem"}),
        favored_modifiers=frozenset({"last_stand", "equipment_training", "merge_training"}),
        duchess_affinity=12.0,
    ),
)

# MT_DUCHESS_LOGIC=0 restores the pre-Duchess behaviour (for A/B tests).
DUCHESS_LOGIC = os.environ.get("MT_DUCHESS_LOGIC", "1") != "0"
# MT_REEQUIP=0 disables moving equipped items to a better carrier (Unequip -> Equip).
# MT_DESPERATE_CYCLE=0 disables low-HP shop cycling for non-Empress rulers.
DESPERATE_CYCLE_LOGIC = os.environ.get("MT_DESPERATE_CYCLE", "1") != "0"
# Economy v2 (2026-12-14): "must improve" from the round win forecast and its stakes in any round,
# cycling allowed as soon as the cheapest card is affordable (a buy+sell reroll costs 1 elixir and
# refreshes all 3 cards), and off-board 2* sold to keep rolling when the run is on the line.
ECON_V2 = os.environ.get("MT_ECON_V2", "1") != "0"
REEQUIP_LOGIC = os.environ.get("MT_REEQUIP", "1") != "0"
# Stage 2 (2026-12-14): the follow-up equip after a re-equip goes to the chosen carrier, larger margins for
# same/lower-star and reversing moves, re-equip only onto vision-confirmed stars, per-round move budget.
HYSTERESIS_V2 = os.environ.get("MT_HYSTERESIS_V2", "1") != "0"
# Stall cycling (2026-12-15): a buy+sell reroll costs 1 elixir whatever the card costs, so the
# card's cost only has to be affordable. Before, Duchess needed >=7 elixir to roll through a
# 4-cost card and never rolled in round 2: shops of 4/5-cost cards froze 3-6 elixir for a whole
# round (recordings: 4 to 6 elixir left unspent).
STALL_CYCLE = os.environ.get("MT_STALL_CYCLE", "1") != "0"
# Roll-down (recordings): the player stepped in 8 times while the bot idled at 0-2
# elixir with 1* junk on the bench, sold it and rolled board merges (Golden Knight 1->2, Witch 1->2,
# PEKKA 2->3). From this round on a full upgradeable Duchess board sells bench fodder and rolls any
# card even when the forecast is calm (0 = off).
ROLL_DOWN_ROUND = int(os.environ.get("MT_ROLL_DOWN_ROUND", "5") or 0)
# Roll-down on a bench with 4+ units may also sell its weakest lone 2* (user, 2026-12-16).
ROLL_DOWN_SELL_2STAR = os.environ.get("MT_ROLL_DOWN_SELL_2STAR", "1") != "0"
# Shop keeping (2026-12-16): 3* steps rank above plain buys, and an unaffordable merge / 3* step is
# not rerolled away by another buy or a cycle when next round's income pays for it.
SHOP_KEEP = os.environ.get("MT_SHOP_KEEP", "1") != "0"
from mt_belief import UNIFORM_TROOP_SHOP  # noqa: E402
SHOP_HOLD_INCOME = 4
SHOP_HOLD_MIN_VALUE = 15.0
SHOP_HOLD_MARGIN = 15.0
# Early strength (recordings, 117 Duchess R1 rounds): the shop heuristic rated Royal Ghost and
# Stab Goblin like Magic Archer in round 1, yet real R1 loss rates were Knight 57%, Stab Goblin 45%,
# Royal Ghost 44% vs Firecracker 15%, Archer 20%. assets/early_strength.json (tools.early_strength)
# holds each troop's sim win rate (1*, typical partner) against 230 real round 1-3 enemy boards. In
# rounds 1-3 a Duchess shop offer gains this many value points per 10 points of win rate above the
# median troop (0 = off).
# Default off since 2026-12-16: live play with MT_EARLY_STRENGTH=0 did better.
EARLY_STRENGTH = float(os.environ.get("MT_EARLY_STRENGTH", "0") or 0)
# Per elixir from round 2 (recordings): the per-unit table
# made R1-3 buys pricier (new-card cost 2.5 -> 2.75) and early merges fewer (2.5 -> 1.85 a match),
# so the army was worth 25-28 at R5 vs 35-41 before. Round 1 keeps per-unit strength (the 2-unit
# cap binds there, not elixir); rounds 2-3 compare win rate per elixir scaled to a 2.5-cost card.
EARLY_STRENGTH_PER_ELIXIR = os.environ.get("MT_EARLY_STRENGTH_PER_ELIXIR", "1") != "0"
_EARLY_STRENGTH_REF_COST = 2.5
PLANNER_SWAP_GAIN = .1  # win logit a bench unit must add to be worth the drags
PURCHASE_PLANNER = os.environ.get("MT_PLANNER", "0") == "1"
# Roll-down gate (same sessions): at full HP and a calm forecast the roll-down sold 2* units and
# merge pairs to fund rolls. Now it runs only at HP <= this or a forecast win chance below 50%, and
# frees bench slots only from true 1* singletons.
ROLL_DOWN_MAX_HP = int(os.environ.get("MT_ROLL_DOWN_MAX_HP", "7") or 10)
ROLL_DOWN_MAX_P = float(os.environ.get("MT_ROLL_DOWN_MAX_P", "0.5") or 1.0)
_EARLY_STRENGTH_TABLE: dict[str, float] | None = None
_EARLY_STRENGTH_PE_TABLE: dict[str, float] | None = None


def _early_strength_table() -> dict[str, float]:
    global _EARLY_STRENGTH_TABLE
    if _EARLY_STRENGTH_TABLE is None:
        table: dict[str, float] = {}
        try:
            raw = json.loads((Path(__file__).resolve().parent / "assets" / "early_strength.json")
                             .read_text(encoding="utf-8"))
            for tid, by_star in (raw.get("strength") or {}).items():
                table[str(tid)] = float(by_star["1"])
        except (OSError, ValueError, KeyError, TypeError):
            table = {}
        if table:
            vals = sorted(table.values())
            table["__median__"] = vals[len(vals) // 2]
        _EARLY_STRENGTH_TABLE = table
    return _EARLY_STRENGTH_TABLE


def _early_strength_pe_table() -> dict[str, float]:
    """Early win rate per elixir, scaled to a 2.5-cost card, with its own median."""
    global _EARLY_STRENGTH_PE_TABLE
    if _EARLY_STRENGTH_PE_TABLE is None:
        table: dict[str, float] = {}
        for tid, val in _early_strength_table().items():
            if tid.startswith("__") or tid not in TROOPS:
                continue
            table[tid] = val * _EARLY_STRENGTH_REF_COST / max(1, get_troop(tid).cost)
        if table:
            vals = sorted(table.values())
            table["__median__"] = vals[len(vals) // 2]
        _EARLY_STRENGTH_PE_TABLE = table
    return _EARLY_STRENGTH_PE_TABLE

# Troops worth carrying the Duchess' Dagger long-term (the item follows the unit through merges).
DUCHESS_DAGGER_CARRY_BONUS: dict[str, float] = {
    "valkyrie": 0.10,
    "golden_knight": 0.10,
    "pekka": 0.08,
    "dark_prince": 0.07,
    "executioner": 0.07,
    "archer_queen": 0.06,
    "musketeer": 0.05,
    "skeleton_king": 0.04,
    "mini_pekka": 0.03,
    "magic_archer": 0.03,
}

TRAIT_ORDER: tuple[str, ...] = tuple(TRAITS.keys())
TRAIT_INDEX: dict[str, int] = {tid: idx for idx, tid in enumerate(TRAIT_ORDER)}
NUM_TRAITS = len(TRAIT_ORDER)
ACE_TRAIT_IDX = TRAIT_INDEX["ace"]
NOBLE_TRAIT_IDX = TRAIT_INDEX["noble"]
ASSASSIN_TRAIT_IDX = TRAIT_INDEX["assassin"]
TROOP_BITS: dict[str, int] = {tid: (1 << idx) for idx, tid in enumerate(TROOPS.keys())}

# Positional archetypes (0..5)
PG_MAIN_TANK = 0
PG_FRONT_BRUISER = 1
PG_FLANK_ASSASSIN = 2
PG_LINE_CARRY = 3
PG_MAIN_CARRY = 4
PG_FLEX = 5
NUM_POS_GROUPS = 6

LINE_CARRY_TROOP_IDS: frozenset[str] = frozenset(
    {"magic_archer", "executioner", "firecracker", "princess"}
)
TANK_ITEM_IDS: frozenset[str] = frozenset(
    {
        "maidens_shield",
        "legendary_shield",
        "dragon_scale",
        "lumberjacks_jar",
        "battle_healers_blessing",
        "fishermans_hook",
    }
)
LANCE_ITEM_IDS: frozenset[str] = frozenset({"princes_lance", "legendary_lance"})
MELEE_CARRY_ITEM_IDS: frozenset[str] = frozenset(
    {"pekkas_sword", "valkyries_axe", "legendary_axe", "dagger"}
)
RANGED_CARRY_ITEM_IDS: frozenset[str] = frozenset(
    {"archer_queens_cape", "mage_wand", "controllers_enchantment"}
)
MELEE_CARRY_TROOP_IDS: frozenset[str] = frozenset(
    {
        "pekka",
        "valkyrie",
        "mini_pekka",
        "royal_ghost",
        "skeleton_king",
        "golden_knight",
        "bandit",
    }
)
RANGED_CARRY_TROOP_IDS: frozenset[str] = frozenset(
    {
        "archer_queen",
        "witch",
        "musketeer",
        "magic_archer",
        "princess",
        "dart_goblin",
        "executioner",
        "royal_giant",
    }
)

# Max corner-bait bonus for a real melee bodyguard on (3, 0) or (3, 4):
# base 24.5 (front_bruiser) + 1.6 (adjacent back_carry) = 26.1; net Term1+Term3 = -9.0 + 26.1 = 17.1.
CORNER_BAIT_BRUISER_BONUS = 24.5
CORNER_BAIT_TANK_BONUS = 23.0
CORNER_BAIT_DUMMY_BONUS = 24.5
MAX_CORNER_BAIT_NET = -9.0 + CORNER_BAIT_BRUISER_BONUS + 1.6


def _build_trait_score_table() -> tuple[tuple[float, ...], ...]:
    table: list[tuple[float, ...]] = []
    for tid in TRAIT_ORDER:
        tspec = TRAITS[tid]
        bonuses = tspec.tier_bonuses if _BOARD_VALUES is None else _BOARD_VALUES["traits"][tid]
        row = [0.0]
        for count in range(1, 21):
            active_threshold = 0
            active_bonus = 0.0
            for th, bonus in zip(tspec.thresholds, bonuses):
                if count >= th:
                    active_threshold = th
                    active_bonus = bonus
            score = active_bonus + 2.0 * max(0, count - active_threshold)
            if tid == "goblin" and count >= 2:
                score += 3.5
            row.append(score)
        table.append(tuple(row))
    return tuple(table)


def _trait_delta_table(table: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(row[c + 1] - row[c] for c in range(20)) for row in table)


TRAIT_SCORE_TABLE: tuple[tuple[float, ...], ...] = _build_trait_score_table()
TRAIT_DELTA_TABLE: tuple[tuple[float, ...], ...] = _trait_delta_table(TRAIT_SCORE_TABLE)


def use_board_values(enabled: bool, scale: float | None = None) -> bool:
    """Switch the evaluator between learned and hand-written unit and trait values.

    Process-wide: the trait tables and the subset search share it. Returns what is active."""
    global _BOARD_VALUES, TRAIT_SCORE_TABLE, TRAIT_DELTA_TABLE
    values = None
    if enabled:
        try:
            raw = json.loads(BOARD_VALUES_PATH.read_text(encoding="utf-8"))
            k = BOARD_VALUES_SCALE if scale is None else float(scale)
            units = {t: tuple(k * x for x in raw["units"][t]) for t in TROOPS}
            top = sorted(v[2] for v in units.values())
            bases = sorted(t.base_power for t in TROOPS.values())
            values = {
                "units": units,
                "mean": tuple(sum(v[i] for v in units.values()) / len(units) for i in range(4)),
                "traits": {t: tuple(k * x for x in raw["traits"][t]) for t in TRAIT_ORDER},
                # Same spread as base_power, ordered by what the card is worth at 3 stars.
                "quality": {t: bases[top.index(v[2])] for t, v in units.items()},
            }
        except (OSError, ValueError, KeyError):
            values = None
    _BOARD_VALUES = values
    TRAIT_SCORE_TABLE = _build_trait_score_table()
    TRAIT_DELTA_TABLE = _trait_delta_table(TRAIT_SCORE_TABLE)
    _TRAIT_HULL_CACHE.clear()
    return values is not None


def _unit_pos_group(
    troop_id: str | None,
    item_id: str | None = None,
    *,
    assassins_active: bool = False,
) -> int:
    if item_id and _normalize_id(item_id) == "assassin_emblem" and assassins_active:
        return PG_FLANK_ASSASSIN
    spec = get_troop(troop_id)
    role = spec.position_role
    if role == "front_tank":
        return PG_MAIN_TANK
    if role == "front_bruiser":
        return PG_FRONT_BRUISER
    if role == "flank_assassin":
        return PG_FLANK_ASSASSIN if assassins_active else PG_FRONT_BRUISER
    if role == "back_carry":
        if spec.troop_id in LINE_CARRY_TROOP_IDS:
            return PG_LINE_CARRY
        return PG_MAIN_CARRY
    return PG_FLEX


def _hex_group_score_static(pg: int, coord: HexCoord, assassin_threat: bool = False) -> float:
    r, c = coord.row, coord.col
    if pg == PG_MAIN_TANK:
        if r == 0:
            if c == 2:
                return 10.8
            if c in (1, 3):
                return 10.0
            return 8.0
        if r == 1:
            return 2.5 if c in (1, 2, 3) else 1.8
        if r == 2:
            return -5.0
        return -9.0

    if pg == PG_FRONT_BRUISER:
        if r == 0:
            if c in (1, 3):
                return 10.4
            if c == 2:
                return 9.8
            return 8.2
        if r == 1:
            return 2.5 if c in (1, 2, 3) else 2.0
        if r == 2:
            return -5.0
        return -9.0

    if pg == PG_FLANK_ASSASSIN:
        if r == 0 and c in (0, 4):
            return 9.5
        if r == 1 and c in (0, 4):
            return 7.5
        if r == 0:
            return 4.0
        if r == 1:
            return 3.0
        return -4.0

    if pg == PG_LINE_CARRY:
        if not assassin_threat:
            if r == 3:
                if c in (1, 3):
                    return 9.5
                if c == 2:
                    return 8.5
                return 7.8
            if r == 2:
                return 2.5 if c in (1, 3) else 2.0
            if r == 1:
                return -5.0
            return -9.0
        # Anti-Assassin pocket mode
        if r == 3:
            if c in (0, 4):
                return -6.0
            if c in (1, 3):
                return 9.7
            return 9.4
        if r == 2:
            if c == 2:
                return 9.0
            if c in (1, 3):
                return 5.8
            return -2.0
        if r == 1:
            return -5.0
        return -9.0

    if pg == PG_MAIN_CARRY:
        if not assassin_threat:
            if r == 3:
                if c == 2:
                    return 9.5
                if c in (0, 4):
                    return 9.2
                return 8.5
            if r == 2:
                return 2.5 if c == 2 else 2.0
            if r == 1:
                return -5.0
            return -9.0
        # Anti-Assassin pocket mode
        if r == 3:
            if c in (0, 4):
                return -6.0
            if c == 2:
                return 9.8
            return 9.3
        if r == 2:
            if c == 2:
                return 9.2
            if c in (1, 3):
                return 5.6
            return -2.0
        if r == 1:
            return -5.0
        return -9.0

    return 0.0


def _hex_role_score_static(role: str, coord: HexCoord, assassin_threat: bool = False) -> float:
    if role == "front_tank":
        return _hex_group_score_static(PG_MAIN_TANK, coord, assassin_threat)
    if role == "front_bruiser":
        return _hex_group_score_static(PG_FRONT_BRUISER, coord, assassin_threat)
    if role == "flank_assassin":
        return _hex_group_score_static(PG_FLANK_ASSASSIN, coord, assassin_threat)
    if role == "back_carry":
        return _hex_group_score_static(PG_MAIN_CARRY, coord, assassin_threat)
    return 0.0


# HEX_GROUP_SCORES_BY_THREAT[threat_int][pg][hex_idx]
HEX_GROUP_SCORES_BY_THREAT: tuple[tuple[tuple[float, ...], ...], ...] = tuple(
    tuple(
        tuple(_hex_group_score_static(pg, h, threat) for h in ALL_HEXES)
        for pg in range(NUM_POS_GROUPS)
    )
    for threat in (False, True)
)

# Precomputed corner-to-carry proximity table: CORNER_PROX[0 for h=15, 1 for h=19][carry_hex_idx]
def _build_corner_prox_table() -> tuple[tuple[float, ...], tuple[float, ...]]:
    out: list[tuple[float, ...]] = []
    for corner_idx, corner_col in ((CORNER_LEFT_IDX, 0), (CORNER_RIGHT_IDX, 4)):
        row_vals: list[float] = []
        for ch in range(20):
            cr, cc = ch // 5, ch % 5
            dc = abs(corner_col - cc)
            dr = 3 - cr
            if dr <= 1 and dc == 1:
                row_vals.append(1.6)
            elif dr <= 1 and dc == 2:
                row_vals.append(1.2 if corner_idx == CORNER_LEFT_IDX else 1.0)
            else:
                row_vals.append(0.4)
        out.append(tuple(row_vals))
    return (out[0], out[1])


CORNER_CARRY_PROX: tuple[tuple[float, ...], tuple[float, ...]] = _build_corner_prox_table()


def _compute_corner_bait_bonus(
    assigned: Sequence[int],
    rgs: Sequence[int],
    dummy_hex_idxs: Sequence[int] = (),
) -> float:
    has_carry = False
    melee_count = len(dummy_hex_idxs)
    has_front_anchor = any(dh < 10 for dh in dummy_hex_idxs)
    left_pg = -1
    right_pg = -1

    for h, pg in zip(assigned, rgs):
        if pg == PG_LINE_CARRY or pg == PG_MAIN_CARRY:
            has_carry = True
        elif pg == PG_MAIN_TANK or pg == PG_FRONT_BRUISER:
            melee_count += 1
            if h < 10:
                has_front_anchor = True
            elif h == CORNER_LEFT_IDX:
                left_pg = pg
            elif h == CORNER_RIGHT_IDX:
                right_pg = pg

    if not has_carry or melee_count < 2 or not has_front_anchor:
        return 0.0

    dummy_left = CORNER_LEFT_IDX in dummy_hex_idxs
    dummy_right = CORNER_RIGHT_IDX in dummy_hex_idxs
    if left_pg < 0 and right_pg < 0 and not dummy_left and not dummy_right:
        return 0.0

    best_bait = 0.0
    if left_pg >= 0 or dummy_left:
        base_l = (
            CORNER_BAIT_DUMMY_BONUS
            if dummy_left
            else (CORNER_BAIT_BRUISER_BONUS if left_pg == PG_FRONT_BRUISER else CORNER_BAIT_TANK_BONUS)
        )
        prox_l_tbl = CORNER_CARRY_PROX[0]
        max_pl = 0.0
        for h, pg in zip(assigned, rgs):
            if pg == PG_LINE_CARRY or pg == PG_MAIN_CARRY:
                p = prox_l_tbl[h]
                if p > max_pl:
                    max_pl = p
        best_bait = base_l + max_pl

    if right_pg >= 0 or dummy_right:
        base_r = (
            CORNER_BAIT_DUMMY_BONUS
            if dummy_right
            else (CORNER_BAIT_BRUISER_BONUS if right_pg == PG_FRONT_BRUISER else CORNER_BAIT_TANK_BONUS)
        )
        prox_r_tbl = CORNER_CARRY_PROX[1]
        max_pr = 0.0
        for h, pg in zip(assigned, rgs):
            if pg == PG_LINE_CARRY or pg == PG_MAIN_CARRY:
                p = prox_r_tbl[h]
                if p > max_pr:
                    max_pr = p
        cand_r = base_r + max_pr
        if cand_r > best_bait:
            best_bait = cand_r

    return best_bait


def _build_macro_ub_for_threat(
    threat: bool,
    max_units: int = 16,
) -> tuple[
    dict[tuple[int, int, int], float],
    dict[tuple[int, int, int, int], float],
    tuple[float, ...],
    tuple[float, ...],
    tuple[float, ...],
    tuple[tuple[float, ...], ...],
    tuple[tuple[float, ...], ...],
    tuple[tuple[float, ...], ...],
]:
    t_idx = 1 if threat else 0
    g_scores = HEX_GROUP_SCORES_BY_THREAT[t_idx]
    mf = tuple(max(g_scores[PG_MAIN_TANK][h], g_scores[PG_FRONT_BRUISER][h]) for h in range(20))
    ma = g_scores[PG_FLANK_ASSASSIN]
    mb = tuple(max(g_scores[PG_LINE_CARRY][h], g_scores[PG_MAIN_CARRY][h]) for h in range(20))

    def build_prefix(vals: Sequence[float]) -> tuple[float, ...]:
        s_vals = sorted(vals, reverse=True)
        pref = [0.0]
        acc = 0.0
        for v in s_vals:
            acc += v
            pref.append(acc)
        return tuple(pref)

    f_pref = build_prefix(mf)
    a_pref = build_prefix(ma)
    b_pref = build_prefix(mb)

    row_f = tuple(build_prefix(mf[r * 5 : (r + 1) * 5]) for r in range(4))
    row_a = tuple(build_prefix(ma[r * 5 : (r + 1) * 5]) for r in range(4))
    row_b = tuple(build_prefix(mb[r * 5 : (r + 1) * 5]) for r in range(4))

    buckets: dict[tuple[float, float, float], int] = {}
    for h in range(20):
        key = (mf[h], ma[h], mb[h])
        buckets[key] = buckets.get(key, 0) + 1

    dp_raw: dict[tuple[int, int, int], float] = {(0, 0, 0): 0.0}
    for (sf, sa, sb), cnt in buckets.items():
        for _ in range(cnt):
            ndp = dict(dp_raw)
            for (nf, na, nb), val in dp_raw.items():
                if nf + na + nb >= max_units:
                    continue
                k1 = (nf + 1, na, nb)
                v1 = val + sf
                if v1 > ndp.get(k1, -1e9):
                    ndp[k1] = v1
                k2 = (nf, na + 1, nb)
                v2 = val + sa
                if v2 > ndp.get(k2, -1e9):
                    ndp[k2] = v2
                k3 = (nf, na, nb + 1)
                v3 = val + sb
                if v3 > ndp.get(k3, -1e9):
                    ndp[k3] = v3
            dp_raw = ndp

    if threat:
        dp: dict[tuple[int, int, int], float] = {}
        for (nf, na, nb), val in dp_raw.items():
            best_v = val
            if nf >= 2 and nb >= 1:
                v_bait = dp_raw[(nf - 1, na, nb)] + MAX_CORNER_BAIT_NET
                if v_bait > best_v:
                    best_v = v_bait
            dp[(nf, na, nb)] = best_v
    else:
        dp = dp_raw

    ext: dict[tuple[int, int, int, int], float] = {}
    for (nf, na, nb), v in dp.items():
        ext[(nf, na, nb, 0)] = v
    for rem in range(1, max_units + 1):
        lim_f = max_units + 1 - rem
        for nf in range(lim_f):
            lim_a = lim_f - nf
            for na in range(lim_a):
                lim_b = lim_a - na
                for nb in range(lim_b):
                    best = ext[(nf, na, nb, rem - 1)]
                    v1 = ext[(nf + 1, na, nb, rem - 1)]
                    if v1 > best:
                        best = v1
                    v2 = ext[(nf, na + 1, nb, rem - 1)]
                    if v2 > best:
                        best = v2
                    v3 = ext[(nf, na, nb + 1, rem - 1)]
                    if v3 > best:
                        best = v3
                    ext[(nf, na, nb, rem)] = best

    return dp, ext, f_pref, a_pref, b_pref, row_f, row_a, row_b


(
    ROLE_POS_UB_NORMAL,
    ROLE_EXT_UB_NORMAL,
    FRONT_PREFIX_NORMAL,
    ASSASSIN_PREFIX_NORMAL,
    BACK_PREFIX_NORMAL,
    ROW_F_PREFIX_NORMAL,
    ROW_A_PREFIX_NORMAL,
    ROW_B_PREFIX_NORMAL,
) = _build_macro_ub_for_threat(False)

(
    ROLE_POS_UB_THREAT,
    ROLE_EXT_UB_THREAT,
    FRONT_PREFIX_THREAT,
    ASSASSIN_PREFIX_THREAT,
    BACK_PREFIX_THREAT,
    _,
    _,
    _,
) = _build_macro_ub_for_threat(True)

ROLE_POS_UB_BY_THREAT = (ROLE_POS_UB_NORMAL, ROLE_POS_UB_THREAT)
ROLE_EXT_UB_BY_THREAT = (ROLE_EXT_UB_NORMAL, ROLE_EXT_UB_THREAT)

MAX_NOBLE_CLUSTER_SCORE: tuple[float, ...] = (
    0.0, 0.0, 3.2, 9.6, 15.5, 20.65, 25.3, 32.9, 35.8, 38.2, 43.05,
    43.2, 46.05, 44.7, 44.8, 41.45, 39.55, 33.45, 28.3, 19.45, 8.85,
)


def _build_prefix_max(vals: tuple[float, ...]) -> tuple[float, ...]:
    out: list[float] = []
    cur = 0.0
    for v in vals:
        if v > cur:
            cur = v
        out.append(cur)
    return tuple(out)


MAX_NOBLE_CLUSTER_SCORE_ENV: tuple[float, ...] = _build_prefix_max(MAX_NOBLE_CLUSTER_SCORE)


_QUEST_LABEL_STAR_RE = re.compile(
    r"(?:^|[^0-9])([123])(?:\s*[-_]?\s*star\b|\s*★)",
    re.IGNORECASE,
)


_ALL_MODIFIER_IDS: frozenset[str] = (
    BOARD_MODIFIER_IDS
    | BUILDING_MODIFIER_IDS
    | frozenset({"xbow", "bomb_tower", "elixir_collector"})
)


def _is_board_modifier(troop_id: str | None) -> bool:
    if not troop_id or troop_id in TROOPS:
        return False
    if troop_id in _ALL_MODIFIER_IDS:
        return True
    return _normalize_id(troop_id) in _ALL_MODIFIER_IDS


def _effective_arena_modifier(
    obs: ScreenObservation | None, state: MatchShadowState | None
) -> str:
    raw = getattr(state, "arena_modifier", None) if state is not None else None
    if not raw and obs is not None:
        raw = getattr(obs, "arena_modifier", None)
    norm = _normalize_id(raw)
    return "" if norm in ("", "none", "unknown", "unknown_modifier", "unknown_quest") else norm


def _effective_special_tiles(
    obs: ScreenObservation | None, state: MatchShadowState | None
) -> dict[HexCoord, str]:
    merged: dict[HexCoord, str] = {}
    arena = getattr(state, "arena_modifier", None) or getattr(obs, "arena_modifier", None)
    if arena and arena not in TILE_ARENAS:
        return merged       # This arena has no tiles: a glow on the grass is a spell or an orb.
    if state is not None:
        raw_state_tiles = getattr(state, "special_tiles", None)
        if isinstance(raw_state_tiles, Mapping):
            for coord, ttype in raw_state_tiles.items():
                nt = _normalize_id(ttype)
                if nt:
                    merged[coord] = nt
    if obs is not None:
        raw_obs_tiles = getattr(obs, "special_tiles", None)
        if isinstance(raw_obs_tiles, Mapping):
            for coord, ttype in raw_obs_tiles.items():
                nt = _normalize_id(ttype)
                if nt:
                    merged[coord] = nt
    return merged


def _special_tile_hex_bonus(pg: int, coord: HexCoord, tile_type: str | None) -> float:
    if not tile_type or tile_type not in SPECIAL_TILE_TYPES:
        return 0.0
    if tile_type == "jump":
        if pg == PG_FLANK_ASSASSIN:
            return 16.0
        if pg == PG_FRONT_BRUISER:
            return 24.0 if coord.row >= 2 else 10.0
        if pg == PG_MAIN_TANK:
            return 16.0 if coord.row >= 2 else 4.0
        if pg in (PG_LINE_CARRY, PG_MAIN_CARRY):
            return -40.0
        return -10.0
    if tile_type == "cursed":
        # It kills in about eight seconds. Only a tank in front can break even, by its blast.
        if pg == PG_MAIN_TANK:
            return 0.0 if coord.row <= 1 else -12.0
        if pg == PG_FRONT_BRUISER:
            return -8.0 if coord.row <= 1 else -16.0
        if pg == PG_FLANK_ASSASSIN:
            return -25.0
        if pg in (PG_LINE_CARRY, PG_MAIN_CARRY):
            return -45.0
        return -10.0
    if tile_type == "invisibility":
        if pg in (PG_LINE_CARRY, PG_MAIN_CARRY):
            return 20.0 if coord.row >= 2 else -10.0
        if pg == PG_FLANK_ASSASSIN:
            return 12.0
        if pg == PG_MAIN_TANK:
            return -30.0
        if pg == PG_FRONT_BRUISER:
            return -12.0
        return 2.0
    return 0.0


def _plausible_scout(obs: ScreenObservation, round_number: int | None) -> ScreenObservation:
    """Drop scout star readings no enemy reaches this early (phantom 4* at R2-R3)."""
    from mt_data import plausible_stars

    slots = obs.scouted_board_slots
    fixed = {h: s for h, s in slots.items()}
    changed = False
    for h, s in slots.items():
        if s.occupied and s.stars is not None and plausible_stars(s.stars, round_number) != s.stars:
            fixed[h] = replace(s, stars=plausible_stars(s.stars, round_number))
            changed = True
    return replace(obs, scouted_board_slots=fixed) if changed else obs


def _scout_items(sr) -> tuple:
    """Sim items of a scouted enemy slot (an unread item becomes a sampled proxy)."""
    from mt_search import enemy_items
    return enemy_items(getattr(sr, "item_id", None), getattr(sr, "has_item", False))


def _clamp_stars(stars: int | None) -> int:
    if stars is None:
        return 1
    return max(1, min(4, int(stars)))


def are_hexes_adjacent(a: HexCoord, b: HexCoord) -> bool:
    """Return True if two hexes on the 4x5 odd-r hex grid are adjacent."""
    if a == b:
        return False
    dr = abs(a.row - b.row)
    if dr == 0:
        return abs(a.col - b.col) == 1
    if dr == 1:
        if a.col == b.col:
            return True
        expected_dc = 1 if (a.row % 2 == 1) else -1
        return (b.col - a.col) == expected_dc
    return False


HEX_ADJ_TABLE: tuple[tuple[bool, ...], ...] = tuple(
    tuple(i != j and are_hexes_adjacent(ALL_HEXES[i], ALL_HEXES[j]) for j in range(20))
    for i in range(20)
)

# Season 12 Noble has no adjacency term (every Noble gets +dmg/-dmg taken), so clustering
# Nobles only feeds enemy splash.  Set to True to restore the pre-S12 adjacency pull.
NOBLE_ADJACENCY_BONUS = False
HEX_PAIR_NOBLE: tuple[tuple[float, ...], ...] = tuple(
    tuple(
        0.0
        if (i == j or not NOBLE_ADJACENCY_BONUS)
        else (
            3.2
            if HEX_ADJ_TABLE[i][j]
            else -0.25 * (abs(ALL_HEXES[i].row - ALL_HEXES[j].row) + abs(ALL_HEXES[i].col - ALL_HEXES[j].col))
        )
        for j in range(20)
    )
    for i in range(20)
)


def _compute_carry_clump_penalty(
    assigned: Sequence[int],
    rgs: Sequence[int],
    noble_indices: Sequence[int],
    assassin_threat: bool,
) -> float:
    """Penalize stacking 2-3 backline carries into the same corner or adjacent AoE cluster."""
    if assassin_threat:
        return 0.0
    carry_slots = [
        i for i, pg in enumerate(rgs) if pg == PG_LINE_CARRY or pg == PG_MAIN_CARRY
    ]
    nc = len(carry_slots)
    if nc < 2 or nc > 3:
        return 0.0
    nob_set = set(noble_indices) if len(noble_indices) >= 2 else ()
    adj_tbl = HEX_ADJ_TABLE
    pen = 0.0
    for a in range(nc):
        ia = carry_slots[a]
        ha = assigned[ia]
        if ha < 0:
            continue
        adj_row = adj_tbl[ha]
        pga = rgs[ia]
        in_corner_a = ha in CORNER_CARRY_HEX_IDXS
        nob_a = ia in nob_set
        for b in range(a + 1, nc):
            ib = carry_slots[b]
            hb = assigned[ib]
            if hb < 0 or not adj_row[hb]:
                continue
            both_distinct_noble = nob_a and (ib in nob_set) and (pga != rgs[ib])
            if (in_corner_a or (hb in CORNER_CARRY_HEX_IDXS)) and not both_distinct_noble:
                pen -= CORNER_CARRY_CLUMP_PENALTY
            if pga == rgs[ib]:
                pen -= SAME_GROUP_CARRY_ADJ_PENALTY
    return pen


def _eval_indexed_placement(
    assigned: Sequence[int],
    rgs: Sequence[int],
    noble_indices: Sequence[int],
    assassin_threat: bool,
    dummy_hex_idxs: Sequence[int] = (),
    special_tiles_by_idx: Sequence[str | None] | None = None,
) -> float:
    role_scores = HEX_GROUP_SCORES_BY_THREAT[1 if assassin_threat else 0]
    pos_score = 0.0
    if special_tiles_by_idx is None:
        for i, h in enumerate(assigned):
            pos_score += role_scores[rgs[i]][h]
    else:
        for i, h in enumerate(assigned):
            pg = rgs[i]
            pos_score += role_scores[pg][h]
            ttype = special_tiles_by_idx[h]
            if ttype:
                pos_score += _special_tile_hex_bonus(pg, ALL_HEXES[h], ttype)
    m = len(noble_indices)
    if m >= 2:
        pair_noble = HEX_PAIR_NOBLE
        for a in range(m):
            ha = assigned[noble_indices[a]]
            pn_row = pair_noble[ha]
            for b in range(a + 1, m):
                pos_score += pn_row[assigned[noble_indices[b]]]
    if assassin_threat:
        pos_score += _compute_corner_bait_bonus(assigned, rgs, dummy_hex_idxs)
    else:
        pos_score += _compute_carry_clump_penalty(assigned, rgs, noble_indices, False)
    return pos_score


def _solve_canonical_placement(
    rgs: tuple[int, ...],
    nobs: tuple[bool, ...],
    cluster_noble: bool,
    assassin_threat: bool = False,
) -> tuple[tuple[int, ...], float]:
    n = len(rgs)
    if n == 0:
        return (), 0.0
    assigned = [-1] * n
    occ = [-1] * 20
    placed_nobles: list[int] = []
    placed_carries: list[tuple[int, int, bool]] = []
    carry_total = sum(1 for pg in rgs if pg == PG_LINE_CARRY or pg == PG_MAIN_CARRY)
    use_carry_spread = (not assassin_threat) and (2 <= carry_total <= 3)
    role_scores = HEX_GROUP_SCORES_BY_THREAT[1 if assassin_threat else 0]
    pair_noble = HEX_PAIR_NOBLE
    adj_tbl = HEX_ADJ_TABLE

    for i in range(n):
        pg_i = rgs[i]
        rg_scores = role_scores[pg_i]
        is_nob = cluster_noble and nobs[i]
        is_carry = pg_i == PG_LINE_CARRY or pg_i == PG_MAIN_CARRY
        best_h = -1
        best_s = -1e9
        for h in range(20):
            if occ[h] != -1:
                continue
            s = rg_scores[h]
            if is_nob and placed_nobles:
                pn_row = pair_noble[h]
                for nh in placed_nobles:
                    s += pn_row[nh]
            if use_carry_spread and is_carry and placed_carries:
                adj_row = adj_tbl[h]
                in_c_h = h in CORNER_CARRY_HEX_IDXS
                for ch, cpg, cnob in placed_carries:
                    if adj_row[ch]:
                        both_dist_nob = is_nob and cnob and (pg_i != cpg)
                        if (in_c_h or (ch in CORNER_CARRY_HEX_IDXS)) and not both_dist_nob:
                            s -= CORNER_CARRY_CLUMP_PENALTY
                        if pg_i == cpg:
                            s -= SAME_GROUP_CARRY_ADJ_PENALTY
            if s > best_s:
                best_s = s
                best_h = h
        assigned[i] = best_h
        occ[best_h] = i
        if is_nob:
            placed_nobles.append(best_h)
        if use_carry_spread and is_carry:
            placed_carries.append((best_h, pg_i, is_nob))

    noble_indices = [i for i in range(n) if nobs[i]] if cluster_noble else []
    has_noble_pairs = len(noble_indices) >= 2

    if has_noble_pairs or assassin_threat or use_carry_spread:
        cur_total = _eval_indexed_placement(assigned, rgs, noble_indices, assassin_threat)
        for _ in range(4):
            improved = False
            # Best single-unit relocation per pass (reverse order prefers keeping strongest anchor in place)
            best_reloc: tuple[int, int] | None = None
            best_reloc_total = cur_total
            for i in range(n - 1, -1, -1):
                old_h = assigned[i]
                for h in range(20):
                    if occ[h] != -1:
                        continue
                    assigned[i] = h
                    cand = _eval_indexed_placement(assigned, rgs, noble_indices, assassin_threat)
                    if cand > best_reloc_total + 1e-12:
                        best_reloc_total = cand
                        best_reloc = (i, h)
                assigned[i] = old_h

            if best_reloc is not None:
                ri, rh = best_reloc
                occ[assigned[ri]] = -1
                occ[rh] = ri
                assigned[ri] = rh
                cur_total = best_reloc_total
                improved = True

            # Pairwise swaps
            for i in range(n):
                rgi = rgs[i]
                ni = nobs[i] if has_noble_pairs else False
                for j in range(i + 1, n):
                    rgj = rgs[j]
                    nj = nobs[j] if has_noble_pairs else False
                    if rgi == rgj and ni == nj:
                        continue
                    hi = assigned[i]
                    hj = assigned[j]
                    assigned[i] = hj
                    assigned[j] = hi
                    cand = _eval_indexed_placement(assigned, rgs, noble_indices, assassin_threat)
                    if cand > cur_total + 1e-12:
                        cur_total = cand
                        occ[hj] = i
                        occ[hi] = j
                        improved = True
                    else:
                        assigned[i] = hi
                        assigned[j] = hj

            if not improved:
                break
        return tuple(assigned), cur_total

    pos_score = 0.0
    for i in range(n):
        pos_score += role_scores[rgs[i]][assigned[i]]
    return tuple(assigned), pos_score


CANONICAL_POS_SCORE_CACHE: dict[tuple[int, ...], float] = {}


def _canonical_pos_score_from_counts(
    pg_cnt: Sequence[int],
    nob_pg_cnt: Sequence[int] | None,
    cluster_noble: bool,
    assassin_threat: bool,
) -> float:
    t_int = 1 if assassin_threat else 0
    if not cluster_noble or nob_pg_cnt is None:
        key = (
            pg_cnt[0],
            pg_cnt[1],
            pg_cnt[2],
            pg_cnt[3],
            pg_cnt[4],
            pg_cnt[5],
            0,
            t_int,
        )
        cached = CANONICAL_POS_SCORE_CACHE.get(key)
        if cached is not None:
            return cached
        rgs = (
            (0,) * pg_cnt[0]
            + (1,) * pg_cnt[1]
            + (2,) * pg_cnt[2]
            + (3,) * pg_cnt[3]
            + (4,) * pg_cnt[4]
            + (5,) * pg_cnt[5]
        )
        nobs = (False,) * len(rgs)
        _, score = _solve_canonical_placement(rgs, nobs, False, assassin_threat)
        CANONICAL_POS_SCORE_CACHE[key] = score
        return score

    oth_0 = pg_cnt[0] - nob_pg_cnt[0]
    oth_1 = pg_cnt[1] - nob_pg_cnt[1]
    oth_2 = pg_cnt[2] - nob_pg_cnt[2]
    oth_3 = pg_cnt[3] - nob_pg_cnt[3]
    oth_4 = pg_cnt[4] - nob_pg_cnt[4]
    oth_5 = pg_cnt[5] - nob_pg_cnt[5]
    key = (
        nob_pg_cnt[0],
        nob_pg_cnt[1],
        nob_pg_cnt[2],
        nob_pg_cnt[3],
        nob_pg_cnt[4],
        nob_pg_cnt[5],
        oth_0,
        oth_1,
        oth_2,
        oth_3,
        oth_4,
        oth_5,
        1,
        t_int,
    )
    cached = CANONICAL_POS_SCORE_CACHE.get(key)
    if cached is not None:
        return cached
    rgs_list: list[int] = []
    nobs_list: list[bool] = []
    for pg, n_nob, n_oth in (
        (0, nob_pg_cnt[0], oth_0),
        (1, nob_pg_cnt[1], oth_1),
        (2, nob_pg_cnt[2], oth_2),
        (3, nob_pg_cnt[3], oth_3),
        (4, nob_pg_cnt[4], oth_4),
        (5, nob_pg_cnt[5], oth_5),
    ):
        if n_nob:
            rgs_list.extend((pg,) * n_nob)
            nobs_list.extend((True,) * n_nob)
        if n_oth:
            rgs_list.extend((pg,) * n_oth)
            nobs_list.extend((False,) * n_oth)
    _, score = _solve_canonical_placement(tuple(rgs_list), tuple(nobs_list), True, assassin_threat)
    CANONICAL_POS_SCORE_CACHE[key] = score
    return score


def _build_row_partitions_for_k(k: int) -> tuple[tuple[int, int, int, int, float], ...]:
    parts: list[tuple[int, int, int, int, float]] = []
    for x0 in range(min(5, k) + 1):
        for x1 in range(min(5, k - x0) + 1):
            for x2 in range(min(5, k - x0 - x1) + 1):
                x3 = k - x0 - x1 - x2
                if 0 <= x3 <= 5:
                    sc = 0.0
                    for xr in (x0, x1, x2, x3):
                        if xr >= 2:
                            adj_w = xr - 1
                            non_adj_w = xr * (xr - 1) // 2 - adj_w
                            sc += 3.2 * adj_w - 0.5 * non_adj_w
                    for a, b in ((x0, x1), (x1, x2), (x2, x3)):
                        if a > 0 and b > 0:
                            adj_c = min(2 * a, 2 * b, a + b - 1)
                            non_adj_c = a * b - adj_c
                            sc += 3.2 * adj_c - 0.5 * non_adj_c
                    sc -= 0.5 * (x0 * x2 + x1 * x3) + 0.75 * (x0 * x3)
                    parts.append((x0, x1, x2, x3, sc))
    return tuple(parts)


_NOBLE_ROW_PARTITIONS_CACHE: dict[int, tuple[tuple[int, int, int, int, float], ...]] = {
    k: _build_row_partitions_for_k(k) for k in range(2, 11)
}


def _get_noble_row_partitions(k: int) -> tuple[tuple[int, int, int, int, float], ...]:
    parts = _NOBLE_ROW_PARTITIONS_CACHE.get(k)
    if parts is None:
        parts = _build_row_partitions_for_k(k)
        _NOBLE_ROW_PARTITIONS_CACHE[k] = parts
    return parts


_MAX_ROLES_ROW_CAPS_CACHE: dict[tuple[int, int, int, int, int, int, int], float] = {}


def _max_roles_in_row_caps_normal(
    nf: int,
    na: int,
    nb: int,
    c0: int,
    c1: int,
    c2: int,
    c3: int,
) -> float:
    key = (nf, na, nb, c0, c1, c2, c3)
    cached = _MAX_ROLES_ROW_CAPS_CACHE.get(key)
    if cached is not None:
        return cached

    rf0, rf1, rf2, rf3 = ROW_F_PREFIX_NORMAL
    ra0, ra1, ra2, ra3 = ROW_A_PREFIX_NORMAL
    rb0, rb1, rb2, rb3 = ROW_B_PREFIX_NORMAL

    if na == 0:
        f0 = nf if nf <= c0 else c0
        remf = nf - f0
        f1 = remf if remf <= c1 else c1
        remf -= f1
        f2 = remf if remf <= c2 else c2
        f3 = remf - f2

        b3 = nb if nb <= (c3 - f3) else (c3 - f3)
        remb = nb - b3
        b2 = remb if remb <= (c2 - f2) else (c2 - f2)
        remb -= b2
        b1 = remb if remb <= (c1 - f1) else (c1 - f1)
        b0 = remb - b1

        res = rf0[f0] + rf1[f1] + rf2[f2] + rf3[f3] + rb0[b0] + rb1[b1] + rb2[b2] + rb3[b3]
        _MAX_ROLES_ROW_CAPS_CACHE[key] = res
        return res

    best = -1e9
    for a0 in range(min(na, c0) + 1):
        r0 = c0 - a0
        sa0 = ra0[a0]
        rem1 = na - a0
        for a1 in range(min(rem1, c1) + 1):
            r1 = c1 - a1
            sa01 = sa0 + ra1[a1]
            a23 = rem1 - a1
            if a23 > c2 + c3:
                continue
            for a2 in range(max(0, a23 - c3), min(a23, c2) + 1):
                a3 = a23 - a2
                r2 = c2 - a2
                r3 = c3 - a3

                f0 = nf if nf <= r0 else r0
                remf = nf - f0
                f1 = remf if remf <= r1 else r1
                remf -= f1
                f2 = remf if remf <= r2 else r2
                f3 = remf - f2

                b3 = nb if nb <= (r3 - f3) else (r3 - f3)
                remb = nb - b3
                b2 = remb if remb <= (r2 - f2) else (r2 - f2)
                remb -= b2
                b1 = remb if remb <= (r1 - f1) else (r1 - f1)
                b0 = remb - b1

                s = (
                    sa01 + ra2[a2] + ra3[a3]
                    + rf0[f0] + rf1[f1] + rf2[f2] + rf3[f3]
                    + rb0[b0] + rb1[b1] + rb2[b2] + rb3[b3]
                )
                if s > best:
                    best = s
    _MAX_ROLES_ROW_CAPS_CACHE[key] = best
    return best


_TIGHT_POS_UB_CACHE: dict[tuple[int, int, int, int, int, int, int, int], float] = {}


def _tight_pos_ub_normal(
    nf: int,
    na: int,
    nb: int,
    nx: int,
    nob_f: int,
    nob_a: int,
    nob_b: int,
    nob_nx: int,
) -> float:
    nob = nob_f + nob_a + nob_b + nob_nx
    if nob < 2:
        ub = ROLE_POS_UB_NORMAL.get((nf, na, nb))
        if ub is not None:
            return ub
        return (
            FRONT_PREFIX_NORMAL[min(20, nf)]
            + ASSASSIN_PREFIX_NORMAL[min(20, na)]
            + BACK_PREFIX_NORMAL[min(20, nb)]
        )

    key = (nf, na, nb, nx, nob_f, nob_a, nob_b, nob_nx)
    cached = _TIGHT_POS_UB_CACHE.get(key)
    if cached is not None:
        return cached

    oth_f = nf - nob_f
    oth_a = na - nob_a
    oth_b = nb - nob_b
    has_oth = (oth_f + oth_a + oth_b) > 0
    best = -1e9
    for x0, x1, x2, x3, clust in _get_noble_row_partitions(nob):
        nob_r = _max_roles_in_row_caps_normal(nob_f, nob_a, nob_b, x0, x1, x2, x3)
        oth_r = (
            _max_roles_in_row_caps_normal(oth_f, oth_a, oth_b, 5 - x0, 5 - x1, 5 - x2, 5 - x3)
            if has_oth
            else 0.0
        )
        tot = clust + nob_r + oth_r
        if tot > best:
            best = tot
    _TIGHT_POS_UB_CACHE[key] = best
    return best


_TIGHT_EXT_NOBLE_UB_CACHE: dict[tuple[int, ...], float] = {}


def _tight_ext_noble_ub_normal(
    oth_f: int,
    oth_a: int,
    oth_b: int,
    oth_x: int,
    nob_f: int,
    nob_a: int,
    nob_b: int,
    nob_nx: int,
    rem: int,
    max_df: int,
    max_da: int,
    max_db: int,
    max_dx: int,
) -> float:
    key = (oth_f, oth_a, oth_b, nob_f, nob_a, nob_b, nob_nx, rem, max_df, max_da, max_db, max_dx)
    cached = _TIGHT_EXT_NOBLE_UB_CACHE.get(key)
    if cached is not None:
        return cached
    best = -1e9
    lim_f = min(rem, max_df)
    for df in range(lim_f + 1):
        rem_a = rem - df
        lim_a = min(rem_a, max_da)
        for da in range(lim_a + 1):
            rem_b = rem_a - da
            min_db = max(0, rem_b - max_dx)
            lim_b = min(rem_b, max_db)
            for db in range(min_db, lim_b + 1):
                dx = rem_b - db
                v = _tight_pos_ub_normal(
                    oth_f + nob_f + df,
                    oth_a + nob_a + da,
                    oth_b + nob_b + db,
                    oth_x + nob_nx + dx,
                    nob_f + df,
                    nob_a + da,
                    nob_b + db,
                    nob_nx + dx,
                )
                if v > best:
                    best = v
    _TIGHT_EXT_NOBLE_UB_CACHE[key] = best
    return best


_TRAIT_HULL_CACHE: dict[tuple[int, int, int], tuple[tuple[float, int], ...]] = {}


def _get_trait_hull_segments(t: int, c_cur: int, cap_t: int) -> tuple[tuple[float, int], ...]:
    key = (t, c_cur, cap_t)
    res = _TRAIT_HULL_CACHE.get(key)
    if res is not None:
        return res
    t_row = TRAIT_SCORE_TABLE[t]
    base = t_row[c_cur]
    pts = [(0, 0.0)]
    for k in range(1, cap_t + 1):
        pts.append((k, t_row[c_cur + k] - base))
    hull: list[tuple[int, float]] = []
    for p in pts:
        while len(hull) >= 2:
            x1, y1 = hull[-2]
            x2, y2 = hull[-1]
            x3, y3 = p
            if (y2 - y1) * (x3 - x2) <= (y3 - y2) * (x2 - x1):
                hull.pop()
            else:
                break
        hull.append(p)
    segs = tuple(
        ((hull[i + 1][1] - hull[i][1]) / (hull[i + 1][0] - hull[i][0]), hull[i + 1][0] - hull[i][0])
        for i in range(len(hull) - 1)
    )
    _TRAIT_HULL_CACHE[key] = segs
    return segs


if os.environ.get("MT_BOARD_VALUES", "0") == "1":
    use_board_values(True)


@dataclass(frozen=True, slots=True)
class _SubsetGroup:
    entries: tuple[tuple[str, HexCoord | int, OwnedUnit], ...]
    count: int
    prefix_bc: tuple[int, ...]
    base: float
    pg: int
    pg_act: int
    pos_f: int
    pos_a: int
    pos_b: int
    pos_x: int
    pos_f_act: int
    pos_a_act: int
    pos_b_act: int
    pos_x_act: int
    rb_front: int
    rb_dam: int
    is_ace_cap: int
    troop_bit: int
    t0: int
    t1: int
    emblem_idx: int
    has_noble: int
    native_arity: int
    emblem_arity: int
    sig: tuple[str, int, str]
    is_forced: int


@dataclass(frozen=True, slots=True)
class _SubsetSearchContext:
    groups: tuple[_SubsetGroup, ...]
    assassin_threat: bool
    has_ass_morph: bool
    suf_units: tuple[int, ...]
    suf_pos_f: tuple[int, ...]
    suf_pos_a: tuple[int, ...]
    suf_pos_b: tuple[int, ...]
    suf_pos_x: tuple[int, ...]
    suf_pos_f_act: tuple[int, ...]
    suf_pos_a_act: tuple[int, ...]
    suf_pos_b_act: tuple[int, ...]
    suf_pos_x_act: tuple[int, ...]
    suf_rb_front: tuple[int, ...]
    suf_rb_dam: tuple[int, ...]
    suf_noble: tuple[int, ...]
    suf_ace_cap: tuple[int, ...]
    suf_noble_mask: tuple[int, ...]
    suf_noble_emblems: tuple[int, ...]
    suf_troop_mask: tuple[int, ...]
    suf_unknown_units: tuple[int, ...]
    suf_native_masks: tuple[tuple[int, ...], ...]
    suf_emblem_counts: tuple[tuple[int, ...], ...]
    suf_base: tuple[tuple[float, ...], ...]
    suf_bc: tuple[tuple[int, ...], ...]
    suf_arity: tuple[tuple[int, ...], ...]
    base_trait_counts: tuple[int, ...] = (0,) * NUM_TRAITS


DEFAULT_LEARNED_WEIGHTS_PATH: Path = (
    Path(__file__).resolve().parent / "assets" / "learned_weights.json"
)

# (field_name, min_bound, max_bound, is_int) for CMA-ES / Self-Play optimization
TUNING_PARAMETER_SPECS: tuple[tuple[str, float, float, bool], ...] = (
    ("empress_denial_min_merges", 12.0, 55.0, True),
    ("empress_denial_min_round_override", 5.0, 10.0, True),
    ("empress_merge_bonus_active", 5.0, 30.0, False),
    ("empress_cheap_merge_extra_bonus", 0.0, 16.0, False),
    ("empress_cheap_pair_starter_bonus", 0.0, 16.0, False),
    ("empress_2star_board_lone_1star_keep", 5.0, 26.0, False),
    ("empress_3star_board_lone_1star_keep", 1.0, 16.0, False),
    ("empress_cyclable_2star_keep", 1.5, 13.0, False),
    ("empress_offplan_buy_relax", 0.0, 1.0, False),
    ("merge_bonus_on_board", 14.0, 42.0, False),
    ("merge_bonus_off_board", 5.0, 26.0, False),
    ("pair_keep_bonus_base", 12.0, 38.0, False),
    ("meta_archetype_weight", 0.25, 2.25, False),
    ("tier_list_weight", 0.0, 2.25, False),
    ("trait_synergy_weight", 0.50, 1.85, False),
    ("star_power_weight", 0.65, 1.75, False),
    ("frontline_balance_weight", 0.40, 1.85, False),
    ("denial_bonus_scale", 0.0, 1.80, False),
    ("sell_margin_scale", 0.25, 1.75, False),
    ("board_swap_liq_min_val", 20.0, 52.0, False),
    ("expectimax_2ply_weight", 0.0, 2.50, False),
    ("nnue_blend_weight", 0.0, 3.00, False),
    # Spirit Empress buy-and-sell shop cycling: minimum spare elixir before a cycle buy.
    # Was hard-coded to 2 (cycle on almost any elixir); now learnable by CMA-ES.
    ("empress_cycle_min_elixir", 2.0, 8.0, True),
)


@dataclass
class BrainTuningConfig:
    """Learnable / CMA-ES tunable continuous policy parameters for RoyaleKingBrain."""

    empress_quest3_merge_target: int = 45
    empress_denial_min_merges: int = 45
    empress_denial_min_round_override: int = 8
    empress_merge_bonus_active: float = 14.0
    empress_cheap_merge_extra_bonus: float = 5.0
    empress_cheap_pair_starter_bonus: float = 5.0
    empress_2star_board_lone_1star_keep: float = 14.0
    empress_3star_board_lone_1star_keep: float = 5.0
    empress_cyclable_2star_keep: float = 4.5
    empress_offplan_buy_relax: float = 0.0
    merge_bonus_on_board: float = 26.0
    merge_bonus_off_board: float = 13.0
    pair_keep_bonus_base: float = 26.0
    meta_archetype_weight: float = 1.0
    tier_list_weight: float = 1.0
    trait_synergy_weight: float = 1.0
    star_power_weight: float = 1.0
    frontline_balance_weight: float = 1.0
    denial_bonus_scale: float = 1.0
    sell_margin_scale: float = 1.0
    board_swap_liq_min_val: float = 32.0
    expectimax_2ply_weight: float = 0.0
    nnue_blend_weight: float = 0.0
    empress_cycle_min_elixir: int = 2

    def to_dict(self) -> dict[str, float | int]:
        return {
            "empress_quest3_merge_target": int(self.empress_quest3_merge_target),
            **{
                name: (int(round(getattr(self, name))) if is_int else round(float(getattr(self, name)), 6))
                for name, _, _, is_int in TUNING_PARAMETER_SPECS
            },
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> BrainTuningConfig:
        cfg = cls()
        src = payload.get("weights", payload) if isinstance(payload, Mapping) else {}
        if not isinstance(src, Mapping):
            return cfg
        if "empress_quest3_merge_target" in src:
            cfg.empress_quest3_merge_target = max(3, min(80, int(round(float(src["empress_quest3_merge_target"])))))
        for name, lo, hi, is_int in TUNING_PARAMETER_SPECS:
            if name in src and src[name] is not None:
                val = max(lo, min(hi, float(src[name])))
                setattr(cfg, name, int(round(val)) if is_int else val)
        return cfg

    def to_unit_vector(self) -> list[float]:
        """Map tuning parameters onto normalized [0, 1]^D hypercube for CMA-ES."""
        vec: list[float] = []
        for name, lo, hi, _ in TUNING_PARAMETER_SPECS:
            raw = float(getattr(self, name))
            u = (raw - lo) / max(1e-9, hi - lo)
            vec.append(max(0.0, min(1.0, u)))
        return vec

    @classmethod
    def from_unit_vector(cls, u_vec: Sequence[float]) -> BrainTuningConfig:
        """Reconstruct a clamped BrainTuningConfig from a [0, 1]^D CMA-ES candidate vector."""
        cfg = cls()
        for idx, (name, lo, hi, is_int) in enumerate(TUNING_PARAMETER_SPECS):
            if idx >= len(u_vec):
                break
            u = max(0.0, min(1.0, float(u_vec[idx])))
            val = lo + u * (hi - lo)
            setattr(cfg, name, int(round(val)) if is_int else val)
        return cfg

    def save_json(
        self,
        path: str | Path = DEFAULT_LEARNED_WEIGHTS_PATH,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        doc: dict[str, Any] = {"weights": self.to_dict()}
        if metadata:
            doc["metadata"] = dict(metadata)
        out_p.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return out_p

    @classmethod
    def load_json(cls, path: str | Path = DEFAULT_LEARNED_WEIGHTS_PATH) -> BrainTuningConfig | None:
        in_p = Path(path)
        if not in_p.is_file():
            return None
        try:
            raw = json.loads(in_p.read_text(encoding="utf-8"))
            return cls.from_dict(raw)
        except Exception:
            return None


class RoyaleKingBrain:
    """Combinatorial board evaluator and Priority 0-3 policy for Royale King."""

    def __init__(
        self,
        *,
        telemetry_path: str | Path | None = None,
        telemetry_enabled: bool = False,
        tuning: BrainTuningConfig | None = None,
        nnue_model: Any | None = None,
        load_default_nnue: bool = True,
        placement_search: bool | None = None,
        duchess_logic: bool | None = None,
        duchess_search: bool | None = None,
        merge_v2: bool | None = None,
        search_budget_ms: int = 75,
        econ_v2: bool | None = None,
        late_game: bool | None = None,
    ) -> None:
        import os as _os
        import sys as _sys

        # Simulator-backed placement search (hill-climb over moves/swaps scored by mt_sim
        # rollouts vs remembered scouted opponent boards).  None -> env MT_PLACEMENT_SEARCH.
        if placement_search is None:
            placement_search = _os.environ.get("MT_PLACEMENT_SEARCH", "0") == "1"
        self.placement_search: bool = bool(placement_search)
        self.late_game = (_os.environ.get("MT_LATE_GAME", "1") != "0" if late_game is None else late_game)
        self.econ_v2: bool = ECON_V2 if econ_v2 is None else bool(econ_v2)
        self.hysteresis_v2: bool = HYSTERESIS_V2
        self.stall_cycle: bool = STALL_CYCLE
        self.roll_down_round: int = ROLL_DOWN_ROUND
        # Spare elixir that triggers a Duchess cycle buy from round 3 (was a literal 4).
        self.duchess_cycle_late: int = 4
        self.early_strength: float = EARLY_STRENGTH
        self.early_strength_per_elixir: bool = EARLY_STRENGTH_PER_ELIXIR
        self.roll_down_max_hp: int = ROLL_DOWN_MAX_HP
        self.roll_down_max_p: float = ROLL_DOWN_MAX_P
        # Whole-match purchase planner (mt_planner). Off: the tiered shop rules below decide.
        self.purchase_planner: bool = PURCHASE_PLANNER
        # Set by the live loop: sales the game has just refused, and a spent reshuffle budget.
        self.blocked_sales: frozenset = frozenset()
        self.reshuffles_frozen = False
        self.planner_quests: bool = False
        self.lookahead = False          # Play the best purchases on to the end of the round (mt_lookahead).
        self.wide_sales = False         # The planner may sell fielded 3* units and units with equipment.
        self.last_plan: dict[str, Any] | None = None
        self._econ_fc_cache: dict[Any, dict[str, Any] | None] = {}
        self.last_econ: dict[str, Any] | None = None
        self.duchess_logic = DUCHESS_LOGIC if duchess_logic is None else duchess_logic
        self.duchess_search = (os.environ.get("MT_DUCHESS_SEARCH", "1") != "0"
                               if duchess_search is None else duchess_search)
        self.merge_v2: bool = (
            _os.environ.get("MT_MERGE_V2", "1") != "0"
            if merge_v2 is None
            else bool(merge_v2)
        )
        self.search_budget_ms = search_budget_ms
        self.last_search = None
        self.dd2 = None
        self.dd2_mode = "off"
        self.dd2_report = None
        self.dd2_errors = 0
        self.dd2_decisions = 0
        self._scout_times = {}
        self._late_scouts = set()
        self._scout_misses: dict[tuple[int, int], int] = {}
        self._formation_searched = set()
        self.last_look = False          # Ask the full combat engine about dagger and formation (mt_last_look).
        self._layout_done: set[tuple] = set()
        self._layout_drags: list[tuple[HexCoord, HexCoord, str | None]] = []
        self._layout_best_stars: tuple[int, int] | None = None
        self._layout_team: dict[tuple, tuple] = {}
        self._layout_plan: dict[tuple, dict] = {}
        self.layout_hold = True     # The older formation rules may not undo the last look.
        self.formation_by_hand: int | None = None   # The round in which the player moved the units: hands off.
        self.layout_looks = 1       # Looks per round and opponent when the team keeps changing.
        self.deep_look = True       # Search with the Go engine when it is there (mt_fast_fight).
        self.layout_depth = 4       # Its longest chain of drags.
        self._formation_locked: dict[tuple[int, int | None], tuple[tuple[str, int, bool, str], ...]] = {}
        self._scouts_by_slot: dict[int, tuple[int, ScreenObservation]] = {}
        self._dead_ghost_scouts: dict[int, ScreenObservation] = {}
        self._carrier_position = None
        self._carrier_scores = {}
        self._scout_memory: list[tuple[int, tuple[SimUnit, ...]]] = []
        self._search_scout_memory: list[tuple[int, tuple[SimUnit, ...]]] = []
        self._reequip_avoid_hex: tuple[int, HexCoord] | None = None
        # (round, carrier hex, troop id) chosen by the last re-equip, and (from hex, troop id, stars) it left.
        self._reequip_target: tuple[int, HexCoord, str] | None = None
        self._reequip_prev_holder: tuple[HexCoord, str, int] | None = None
        # Units (troop id, stars) moved by placement heuristics this round, and how many moves.
        self._moved_units: tuple[int, set[tuple[str, int]], list[int]] = (-1, set(), [0])
        # (round, troop ids) kept-buys of this round: never resold for another single (buy A, sell A for B).
        self._bought_round: tuple[int, Counter[str]] = (-1, Counter())
        # Round win forecast (telemetry): the next opponent's last scout this round,
        # rounds that already logged a post-scout forecast, and forecasts for the bot to log.
        self._fc_enemy: dict[str, Any] | None = None
        self._fc_scout_rounds: set[int] = set()
        self._fc_pending: list[dict[str, Any]] = []
        self._placement_cache: dict[Any, tuple[HexCoord, HexCoord, float] | None] = {}

        if tuning is not None:
            self.tuning = tuning
        elif (
            "unittest" not in _sys.modules
            and _os.environ.get("MT_DISABLE_LEARNED_WEIGHTS", "0") != "1"
            and DEFAULT_LEARNED_WEIGHTS_PATH.is_file()
        ):
            loaded_cfg = BrainTuningConfig.load_json(DEFAULT_LEARNED_WEIGHTS_PATH)
            self.tuning = loaded_cfg if loaded_cfg is not None else BrainTuningConfig()
        else:
            self.tuning = BrainTuningConfig()

        self._nnue_model: Any | None = nnue_model
        if (
            load_default_nnue
            and self._nnue_model is None
            and self.tuning.nnue_blend_weight > 0.0
            and "unittest" not in _sys.modules
        ):
            try:
                from mt_nnue import MergeNNUE

                self._nnue_model = MergeNNUE.load()
            except Exception:
                self._nnue_model = None
        self._unknown_quest_waits: int = 0
        self._belief_tracker: BeliefPoolTracker = BeliefPoolTracker()
        self._last_sim_board_delta: float = 0.0
        self._last_sim_denial_val: float = 0.0
        self._last_sim_trait_matches: int = 0
        self._last_case3_swap: tuple[str, str, int, int] | None = None
        self._last_secondary_scout_round: int = -99
        self._pending_board_liq: tuple[int, str, str, int] | None = None
        self._issued_board_moves: set[tuple[HexCoord, HexCoord]] = set()
        self._issued_move_scope: tuple[int, int, int, bool, bool] | None = None
        self._telemetry_enabled: bool = bool(telemetry_enabled or telemetry_path is not None)
        self._telemetry_path: Path | None = (
            Path(telemetry_path) if telemetry_path is not None else None
        )
        self._telemetry_stats: dict[str, Any] = {}
        self.reset_telemetry()

    def enable_match_planner(self) -> str:
        """Live default: learned board values and the whole-match purchase planner.

        MT_BOARD_VALUES=0, MT_PLANNER=0, MT_LOOKAHEAD=0, MT_WIDE_SALES=0 and MT_LAST_LOOK=0 bring back
        the earlier rules.
        Returns what is active."""
        import mt_lookahead
        import mt_planner
        from mt_last_look import engine

        values = os.environ.get("MT_BOARD_VALUES", "1") != "0" and use_board_values(True)
        self.purchase_planner = os.environ.get("MT_PLANNER", "1") != "0" and mt_planner.load() is not None
        self.planner_quests = self.purchase_planner
        self.lookahead = self.purchase_planner and mt_lookahead.engine(mt_planner.load()) is not None
        self.wide_sales = self.purchase_planner and os.environ.get("MT_WIDE_SALES", "1") != "0"
        self.last_look = os.environ.get("MT_LAST_LOOK", "1") != "0"
        return (f"board values {'learned' if values else 'hand-written'}, "
                f"purchases by {'match planner' if self.purchase_planner else 'shop rules'}"
                f"{' with lookahead' if self.lookahead else ''}, "
                f"last look {('deep' if self.deep_look and engine() else 'on') if self.last_look else 'off'}")

    def cancel_planned_actions(self) -> None:
        """Invalidate multi-step moves after the player changes the board."""
        self._pending_board_liq = None
        self._issued_board_moves.clear()
        self._scout_misses.clear()
        self._formation_searched.clear()
        self._layout_done.clear()
        self._layout_drags = []
        self._layout_best_stars = None
        self._layout_team.clear()
        self._layout_plan.clear()
        self._formation_locked.clear()
        self._reequip_avoid_hex = None
        self._reequip_target = None
        if self.dd2 is not None:
            self.dd2.reset()

    def reset_match_state(self) -> None:
        """Clear per-match stateful caches between consecutive unattended matches."""
        self._unknown_quest_waits = 0
        self.formation_by_hand = None
        self._belief_tracker.reset()
        self._last_case3_swap = None
        self._last_secondary_scout_round = -99
        self._pending_board_liq = None
        self._issued_board_moves.clear()
        self._issued_move_scope = None
        if self.dd2 is not None:
            self.dd2.reset()
        self._scouts_by_slot.clear()
        self._dead_ghost_scouts.clear()
        self._scout_times.clear()
        self._late_scouts.clear()
        self._scout_misses.clear()
        self._formation_searched.clear()
        self._layout_done.clear()
        self._layout_drags = []
        self._layout_best_stars = None
        self._layout_team.clear()
        self._layout_plan.clear()
        self._formation_locked.clear()
        self.last_search = None
        self._scout_memory = []
        self._search_scout_memory = []
        self._placement_cache = {}
        self._fc_enemy = None
        self._fc_scout_rounds = set()
        self._carrier_position = None
        self._carrier_scores.clear()
        self._reequip_round = -1
        self._reequip_avoid_hex = None
        self._reequip_target = None
        self._reequip_prev_holder = None
        self._moved_units = (-1, set(), [0])
        self._bought_round = (-1, Counter())
        self._hp_by_round = {}
        self._behind_cache = {}

    def reset_telemetry(self) -> None:
        self._telemetry_stats = {
            "decisions": 0,
            "modifiers_seen": {},
            "actions_by_kind": {},
            "last_modifier": None,
            "last_action": None,
        }

    def get_telemetry_summary(self) -> dict[str, Any]:
        return {
            "decisions": int(self._telemetry_stats["decisions"]),
            "modifiers_seen": dict(self._telemetry_stats["modifiers_seen"]),
            "actions_by_kind": dict(self._telemetry_stats["actions_by_kind"]),
            "last_modifier": self._telemetry_stats["last_modifier"],
            "last_action": self._telemetry_stats["last_action"],
        }

    def _record_telemetry(
        self,
        obs: ScreenObservation,
        state: MatchShadowState,
        action: BotAction,
    ) -> BotAction:
        stats = self._telemetry_stats
        stats["decisions"] = int(stats["decisions"]) + 1
        mod = _effective_arena_modifier(obs, state) or None
        ak = str(action.kind.value if hasattr(action.kind, "value") else action.kind)
        if mod:
            m_counts = stats["modifiers_seen"]
            m_counts[mod] = int(m_counts.get(mod, 0)) + 1
        a_counts = stats["actions_by_kind"]
        a_counts[ak] = int(a_counts.get(ak, 0)) + 1
        stats["last_modifier"] = mod
        stats["last_action"] = ak
        if self._telemetry_path is not None:
            try:
                self._telemetry_path.parent.mkdir(parents=True, exist_ok=True)
                rec = {
                    "round": getattr(obs, "round_number", None) or getattr(state, "round_number", None),
                    "mode": str(obs.mode.value if hasattr(obs.mode, "value") else obs.mode),
                    "modifier": mod,
                    "action": ak,
                    "reason": action.reason,
                }
                with self._telemetry_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except OSError:
                pass
        return action

    @staticmethod
    def _has_assassin_threat(state: MatchShadowState | None) -> bool:
        if state is None:
            return False
        if state.ruler == "dagger_duchess":
            # Never use the generic, corner-based bait template for Duchess.
            # Score actual jump destinations in the formation search instead.
            return False
        if getattr(state, "next_opponent_known", False):
            # The bait (melee in the back corner) only pays against the opponent we actually
            # fight; lobby-wide it pulled Mega Knight back vs assassin-free boards
            # (live 12-12: R3 -4 HP, R6 -3 HP).
            return bool(state.next_opponent_has_assassins)
        return bool(
            state.next_opponent_has_assassins
            or state.lobby_has_assassins
            or any("assassin" in traits for traits in state.opponent_traits_seen.values())
        )

    @staticmethod
    def _effective_confirmed_stars(
        unit: OwnedUnit,
        obs_slot: SlotReading | None = None,
        *,
        obs_is_deploy: bool = True,
    ) -> int:
        """Resolve vision-confirmed stars so phantom >=3* units never distort pool or dagger decisions."""
        st = _clamp_stars(unit.stars)
        if st < 3:
            return st
        confirmed = getattr(unit, "vision_confirmed_stars", None)
        if isinstance(confirmed, int) and confirmed >= st:
            return st
        contradicted = getattr(unit, "vision_contradicted_stars", None)
        if isinstance(contradicted, int) and 1 <= contradicted < st:
            if isinstance(confirmed, int) and 1 <= confirmed < st:
                return _clamp_stars(max(confirmed, contradicted))
            return _clamp_stars(contradicted)
        if (
            obs_is_deploy
            and obs_slot is not None
            and obs_slot.occupied
            and obs_slot.stars is not None
            and 1 <= int(obs_slot.stars) < st
        ):
            u_tid = _normalize_id(unit.troop_id)
            obs_tid = _normalize_id(obs_slot.troop_id)
            if not obs_tid or obs_tid == u_tid:
                obs_st = int(obs_slot.stars)
                if isinstance(confirmed, int) and 1 <= confirmed < st:
                    return _clamp_stars(max(confirmed, obs_st))
                return _clamp_stars(obs_st)
        return st

    @staticmethod
    def _compute_pool_maps(
        state: MatchShadowState,
        obs: ScreenObservation | None = None,
    ) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
        """Return (owned_copies_by_tid, max_star_by_tid, opp_taken_by_tid)."""
        owned_copies: dict[str, int] = {}
        max_stars: dict[str, int] = {}
        obs_is_deploy = obs is not None and obs.mode == ScreenMode.DEPLOY
        obs_board = obs.board_slots if (obs_is_deploy and obs.board_slots) else {}
        obs_bench = obs.bench_slots if (obs_is_deploy and obs.bench_slots) else ()

        for coord, u in state.board.items():
            if _is_board_modifier(u.troop_id):
                continue
            tid = _normalize_id(u.troop_id)
            if tid not in TROOPS:
                continue
            st = RoyaleKingBrain._effective_confirmed_stars(
                u, obs_board.get(coord), obs_is_deploy=obs_is_deploy
            )
            owned_copies[tid] = owned_copies.get(tid, 0) + (1 << (st - 1))
            if st > max_stars.get(tid, 0):
                max_stars[tid] = st

        for idx, u in enumerate(state.bench):
            if u is None or _is_board_modifier(u.troop_id):
                continue
            tid = _normalize_id(u.troop_id)
            if tid not in TROOPS:
                continue
            b_slot = obs_bench[idx] if idx < len(obs_bench) else None
            st = RoyaleKingBrain._effective_confirmed_stars(
                u, b_slot, obs_is_deploy=obs_is_deploy
            )
            owned_copies[tid] = owned_copies.get(tid, 0) + (1 << (st - 1))
            if st > max_stars.get(tid, 0):
                max_stars[tid] = st

        opp_taken: dict[str, int] = {}
        for raw_k, cnt in state.opponent_pool_taken.items():
            tid = _normalize_id(raw_k)
            if tid in TROOPS and cnt:
                val = max(0, int(cnt))
                if val > 0:
                    opp_taken[tid] = opp_taken.get(tid, 0) + val

        return owned_copies, max_stars, opp_taken

    @staticmethod
    def _remaining_pool_and_needed(
        tid: str,
        owned_copies_map: dict[str, int],
        max_stars_map: dict[str, int],
        opp_taken_map: dict[str, int],
    ) -> tuple[int, int, int]:
        """Return (remaining_pool, copies_needed_for_next_star, opp_taken)."""
        owned = owned_copies_map.get(tid, 0)
        max_st = max_stars_map.get(tid, 0)
        opp_taken = opp_taken_map.get(tid, 0)
        remaining = max(0, pool_capacity_for_troop(tid) - owned - opp_taken)
        if max_st >= 4:
            needed = 99
        elif max_st >= 1:
            needed = max(1, (1 << max_st) - owned)
        else:
            needed = 2
        return remaining, needed, opp_taken

    def evaluate_board(
        self,
        board: dict[HexCoord, OwnedUnit],
        *,
        ruler: str = "royale_king",
        assassin_threat: bool = False,
        special_tiles: Mapping[HexCoord, str] | None = None,
    ) -> float:
        """Score a hex board placement combining stars, traits, emblems, roles, items, and positions."""
        real_items = [
            (coord, unit)
            for coord, unit in board.items()
            if not _is_board_modifier(unit.troop_id)
        ]
        if not real_items:
            return 0.0

        unit_power_sum = 0.0
        duplicate_penalty_sum = 0.0
        item_bonus_sum = 0.0
        trait_counts: Counter[str] = Counter()
        seen_known_troops: set[str] = set()
        unit_traits: dict[HexCoord, set[str]] = {}
        frontline_count = 0
        damager_count = 0
        has_ace_captain_candidate = False

        for coord, unit in real_items:
            stars = _clamp_stars(unit.stars)
            spec = get_troop(unit.troop_id)
            unit_power_sum += unit_power(unit.troop_id, stars)

            if spec.position_role in ("front_tank", "front_bruiser"):
                frontline_count += 1
            elif spec.position_role in ("back_carry", "flank_assassin"):
                damager_count += 1

            if stars >= 2 or spec.cost >= 4:
                has_ace_captain_candidate = True

            native = set(spec.traits)
            unit_traits[coord] = set(native)
            if spec.troop_id != "unknown":
                if spec.troop_id not in seen_known_troops:
                    seen_known_troops.add(spec.troop_id)
                    for trait_id in native:
                        trait_counts[trait_id] += 1
                else:
                    duplicate_penalty_sum -= DUP_TROOP_PENALTY

            if unit.item_id:
                item = get_item(unit.item_id)
                item_bonus_sum += item.power_bonus
                if spec.position_role in item.preferred_roles:
                    item_bonus_sum += 4.0
                if item.kind == "emblem" and item.granted_trait in TRAITS:
                    if item.granted_trait in unit_traits[coord]:
                        item_bonus_sum -= 2.0
                    else:
                        unit_traits[coord].add(item.granted_trait)
                        trait_counts[item.granted_trait] += 1

        for d_tr in getattr(self, "_active_dummy_traits", ()):
            if d_tr in TRAITS:
                trait_counts[d_tr] += 1

        trait_synergy_score = 0.0
        for trait_id, count in trait_counts.items():
            tspec = get_trait(trait_id)
            if tspec is None:
                continue
            trait_synergy_score += TRAIT_SCORE_TABLE[TRAIT_INDEX[trait_id]][min(20, count)]
            if trait_id == "ace" and count >= 2 and has_ace_captain_candidate:
                trait_synergy_score += 3.0

        role_balance_score = 0.0
        real_board_count = len(real_items)
        if real_board_count >= 2:
            role_balance_score += 8.0 if frontline_count >= 1 else -12.0
            role_balance_score += 8.0 if damager_count >= 1 else -10.0
            if real_board_count >= 3 and frontline_count == 0:
                role_balance_score -= 8.0

        dummy_hex_idxs = tuple(
            HEX_TO_IDX[coord]
            for coord, unit in board.items()
            if _normalize_id(unit.troop_id) == "trait_dummy" and coord in HEX_TO_IDX
        )
        real_board = dict(real_items)
        positional_score = self._score_positions_with_traits(
            real_board,
            unit_traits,
            trait_counts,
            assassin_threat=assassin_threat,
            dummy_hex_idxs=dummy_hex_idxs,
            special_tiles=special_tiles,
        )
        nnue_bonus = 0.0
        if self._nnue_model is not None and self.tuning.nnue_blend_weight > 0.0:
            try:
                nnue_bonus = self.tuning.nnue_blend_weight * float(
                    self._nnue_model.score_board(
                        board, arena_modifier=getattr(self, "_nnue_arena_modifier", None)
                    )
                )
            except Exception:
                nnue_bonus = 0.0
        return (
            unit_power_sum * self.tuning.star_power_weight
            + duplicate_penalty_sum
            + trait_synergy_score * self.tuning.trait_synergy_weight
            + role_balance_score * self.tuning.frontline_balance_weight
            + item_bonus_sum
            + positional_score
            + nnue_bonus
        )

    def _score_board_positions(
        self,
        board: dict[HexCoord, OwnedUnit],
        *,
        assassin_threat: bool = False,
        special_tiles: Mapping[HexCoord, str] | None = None,
    ) -> float:
        """Compute purely positional + Noble-adjacency + Corner-Bait score for a board."""
        real_items = [
            (coord, unit)
            for coord, unit in board.items()
            if not _is_board_modifier(unit.troop_id)
        ]
        if not real_items:
            return 0.0
        trait_counts: Counter[str] = Counter()
        seen_known: set[str] = set()
        unit_traits: dict[HexCoord, set[str]] = {}
        for coord, unit in real_items:
            spec = get_troop(unit.troop_id)
            native = set(spec.traits)
            unit_traits[coord] = set(native)
            if spec.troop_id != "unknown" and spec.troop_id not in seen_known:
                seen_known.add(spec.troop_id)
                for t in native:
                    trait_counts[t] += 1
            if unit.item_id:
                item = get_item(unit.item_id)
                if item.kind == "emblem" and item.granted_trait in TRAITS:
                    if item.granted_trait not in unit_traits[coord]:
                        unit_traits[coord].add(item.granted_trait)
                        trait_counts[item.granted_trait] += 1
        for d_tr in getattr(self, "_active_dummy_traits", ()):
            if d_tr in TRAITS:
                trait_counts[d_tr] += 1
        dummy_hex_idxs = tuple(
            HEX_TO_IDX[coord]
            for coord, unit in board.items()
            if _normalize_id(unit.troop_id) == "trait_dummy" and coord in HEX_TO_IDX
        )
        return self._score_positions_with_traits(
            dict(real_items),
            unit_traits,
            trait_counts,
            assassin_threat=assassin_threat,
            dummy_hex_idxs=dummy_hex_idxs,
            special_tiles=special_tiles,
        )

    def _score_positions_with_traits(
        self,
        board: dict[HexCoord, OwnedUnit],
        unit_traits: dict[HexCoord, set[str]],
        trait_counts: Counter[str],
        *,
        assassin_threat: bool = False,
        dummy_hex_idxs: Sequence[int] = (),
        special_tiles: Mapping[HexCoord, str] | None = None,
    ) -> float:
        role_scores = HEX_GROUP_SCORES_BY_THREAT[1 if assassin_threat else 0]
        assigned: list[int] = []
        rgs: list[int] = []
        noble_indices: list[int] = []
        cluster_noble = trait_counts.get("noble", 0) >= 2
        assassins_active = trait_counts.get("assassin", 0) >= 2

        score = 0.0
        for coord, unit in board.items():
            if _is_board_modifier(unit.troop_id):
                continue
            h = HEX_TO_IDX[coord]
            pg = _unit_pos_group(unit.troop_id, unit.item_id, assassins_active=assassins_active)
            score += role_scores[pg][h]
            if special_tiles:
                ttype = special_tiles.get(coord)
                if ttype:
                    score += _special_tile_hex_bonus(pg, coord, _normalize_id(ttype))
            idx = len(assigned)
            assigned.append(h)
            rgs.append(pg)
            if cluster_noble and "noble" in unit_traits.get(coord, ()):
                noble_indices.append(idx)

        if cluster_noble and len(noble_indices) >= 2:
            pair_noble = HEX_PAIR_NOBLE
            for a in range(len(noble_indices)):
                ha = assigned[noble_indices[a]]
                pn_row = pair_noble[ha]
                for b in range(a + 1, len(noble_indices)):
                    score += pn_row[assigned[noble_indices[b]]]

        if assassin_threat:
            score += _compute_corner_bait_bonus(assigned, rgs, dummy_hex_idxs)
        else:
            score += _compute_carry_clump_penalty(assigned, rgs, noble_indices, False)

        return score

    @staticmethod
    def _hex_role_score(role: str, coord: HexCoord, assassin_threat: bool = False) -> float:
        return _hex_role_score_static(role, coord, assassin_threat)

    def _unit_has_noble(self, unit: OwnedUnit) -> bool:
        spec = get_troop(unit.troop_id)
        if "noble" in spec.traits:
            return True
        if unit.item_id:
            item = get_item(unit.item_id)
            if item.kind == "emblem" and item.granted_trait == "noble":
                return True
        return False

    def _optimal_board_assignment(
        self,
        units: Sequence[OwnedUnit],
        *,
        assassin_threat: bool = False,
    ) -> dict[HexCoord, OwnedUnit]:
        """Place a unit subset onto optimal hex coordinates so subset scores are placement-fair."""
        real_units = [u for u in units if not _is_board_modifier(u.troop_id)]
        if not real_units:
            return {}
        noble_count = 0
        assassin_count = 0
        seen_known: set[str] = set()
        for u in real_units:
            spec = get_troop(u.troop_id)
            if spec.troop_id != "unknown" and spec.troop_id not in seen_known:
                seen_known.add(spec.troop_id)
                if "noble" in spec.traits:
                    noble_count += 1
                if "assassin" in spec.traits:
                    assassin_count += 1
            if u.item_id:
                item = get_item(u.item_id)
                if item.kind == "emblem":
                    if item.granted_trait == "noble" and "noble" not in spec.traits:
                        noble_count += 1
                    elif item.granted_trait == "assassin" and "assassin" not in spec.traits:
                        assassin_count += 1
        for d_tr in getattr(self, "_active_dummy_traits", ()):
            if d_tr == "noble":
                noble_count += 1
            elif d_tr == "assassin":
                assassin_count += 1
        cluster_noble = noble_count >= 2
        assassins_active = assassin_count >= 2

        ordered = sorted(
            real_units,
            key=lambda u: (
                _unit_pos_group(u.troop_id, u.item_id, assassins_active=assassins_active),
                0 if (cluster_noble and self._unit_has_noble(u)) else 1,
                -_clamp_stars(u.stars),
                -get_troop(u.troop_id).base_power,
                _normalize_id(u.troop_id),
                _normalize_id(u.item_id),
            ),
        )[: len(ALL_HEXES)]

        rgs = tuple(
            _unit_pos_group(u.troop_id, u.item_id, assassins_active=assassins_active)
            for u in ordered
        )
        nobs = tuple(self._unit_has_noble(u) if cluster_noble else False for u in ordered)
        assigned, pos_score = _solve_canonical_placement(rgs, nobs, cluster_noble, assassin_threat)

        t_int = 1 if assassin_threat else 0
        if cluster_noble:
            nob_counts = [0] * NUM_POS_GROUPS
            oth_counts = [0] * NUM_POS_GROUPS
            for pg, is_nob in zip(rgs, nobs):
                if is_nob:
                    nob_counts[pg] += 1
                else:
                    oth_counts[pg] += 1
            CANONICAL_POS_SCORE_CACHE[
                (
                    nob_counts[0],
                    nob_counts[1],
                    nob_counts[2],
                    nob_counts[3],
                    nob_counts[4],
                    nob_counts[5],
                    oth_counts[0],
                    oth_counts[1],
                    oth_counts[2],
                    oth_counts[3],
                    oth_counts[4],
                    oth_counts[5],
                    1,
                    t_int,
                )
            ] = pos_score
        else:
            pg_counts = [0] * NUM_POS_GROUPS
            for pg in rgs:
                pg_counts[pg] += 1
            CANONICAL_POS_SCORE_CACHE[
                (
                    pg_counts[0],
                    pg_counts[1],
                    pg_counts[2],
                    pg_counts[3],
                    pg_counts[4],
                    pg_counts[5],
                    0,
                    t_int,
                )
            ] = pos_score

        return {ALL_HEXES[h]: u for h, u in zip(assigned, ordered)}

    @staticmethod
    def _effective_dummy_traits(
        state: MatchShadowState | None, obs: ScreenObservation | None = None
    ) -> tuple[str, ...]:
        """Return Trait Dummy bonus traits from state.dummy_traits or single-frame obs.active_trait_counts."""
        if state is None:
            return ()
        st_dummy = tuple(t for t in getattr(state, "dummy_traits", ()) if t in TRAITS)
        if st_dummy:
            return st_dummy
        obs_tc = getattr(obs, "active_trait_counts", None) if obs is not None else None
        if not obs_tc:
            return ()
        real_units = [u for u in state.board.values() if not _is_board_modifier(u.troop_id)]
        if any(_normalize_id(u.troop_id) not in TROOPS for u in real_units):
            return ()
        if obs is not None and obs.team_deployed is not None and len(real_units) != int(obs.team_deployed):
            return ()
        if any(_normalize_id(u.item_id) in ("unknown", "unknown_item") for u in real_units):
            return ()
        board_tc: Counter[str] = Counter()
        seen_tids: set[str] = set()
        for u in real_units:
            tid = _normalize_id(u.troop_id)
            sp = get_troop(tid)
            nat = set(sp.traits)
            if tid not in seen_tids:
                seen_tids.add(tid)
                for tr in nat:
                    if tr in TRAITS:
                        board_tc[tr] += 1
            if u.item_id:
                it = get_item(u.item_id)
                if it.kind == "emblem" and it.granted_trait in TRAITS and it.granted_trait not in nat:
                    board_tc[it.granted_trait] += 1
        excess: list[str] = []
        for tr, seen_c in sorted(obs_tc.items()):
            if tr not in TRAITS:
                continue
            diff = int(seen_c) - int(board_tc.get(tr, 0))
            if diff < 0:
                return ()
            for _ in range(diff):
                excess.append(tr)
        for tr, exp_c in board_tc.items():
            if exp_c >= 2 and int(obs_tc.get(tr, 0)) < exp_c:
                return ()
        return tuple(excess) if 1 <= len(excess) <= 4 else ()

    def note_scout_result(self, rnd: int, slot: int, *, confirmed: bool) -> None:
        """Bound retries independently of verified scouting and changing shop pixels."""
        key = (rnd, slot)
        if confirmed:
            self._scout_misses.pop(key, None)
        else:
            self._scout_misses[key] = self._scout_misses.get(key, 0) + 1

    @staticmethod
    def _board_comp_signature(
        state: MatchShadowState,
    ) -> tuple[tuple[str, int, bool, str], ...]:
        """Board composition signature ignoring hex coords (invalidates on deploy/merge/sell/item)."""
        return tuple(
            sorted(
                (
                    _normalize_id(u.troop_id),
                    _clamp_stars(u.stars),
                    bool(u.item_id),
                    _normalize_id(u.item_id) if u.item_id else "",
                )
                for u in state.board.values()
                if not _is_board_modifier(u.troop_id)
            )
        )

    def remember_scout(self, obs: ScreenObservation, state: MatchShadowState, slot: int) -> None:
        """Partial peeks still give positions. Complete/usable ones enter tactical search."""
        if obs.round_number and obs.round_number != state.round_number:
            return
        self._scout_misses.pop((state.round_number, slot), None)
        if not any(s.occupied for s in obs.scouted_board_slots.values()):
            self._scouts_by_slot.pop(slot, None)
            self._scout_times.pop(slot, None)
            return
        if state.ruler != "dagger_duchess" and not complete_scout(obs):
            return
        obs = _plausible_scout(obs, state.round_number)
        self._scouts_by_slot[slot] = (state.round_number, obs)
        self._scout_times[slot] = time.monotonic()
        opp = next((o for o in obs.opponents if not o.is_self and o.slot == slot), None)
        if opp is not None and (not opp.alive or opp.hp == 0):
            prev_ghost = self._dead_ghost_scouts.get(slot)
            if prev_ghost is None or complete_scout(obs) or not complete_scout(prev_ghost):
                self._dead_ghost_scouts[slot] = obs

    def _with_current_scout(self, obs: ScreenObservation, state: MatchShadowState) -> ScreenObservation:
        if obs.mode != ScreenMode.DEPLOY:
            return obs
        target = matchup_slot(obs, state)
        if obs.scouted_opponent_slot is not None:
            self.remember_scout(obs, state, obs.scouted_opponent_slot)
        elif obs.scouted_board_slots and state.ruler != "dagger_duchess":
            return obs
        target_opp = next((o for o in obs.opponents if not o.is_self and o.slot == target), None)
        target_is_dead_ghost = bool(target_opp is not None and (not target_opp.alive or target_opp.hp == 0))
        cached = self._scouts_by_slot.get(target)
        if cached and cached[0] == (obs.round_number or state.round_number):
            peek = cached[1]
            if target_is_dead_ghost:
                return replace(obs, scouted_board_slots=peek.scouted_board_slots,
                               scouted_special_tiles=peek.scouted_special_tiles,
                               scouted_active_traits=peek.scouted_active_traits,
                               scout_age=0.0, scouted_opponent_slot=target)
            age = (peek.scout_age or 0.) + max(0., time.monotonic() - self._scout_times[target])
            if state.ruler != "dagger_duchess" or age <= 15.:
                return replace(obs, scouted_board_slots=peek.scouted_board_slots,
                               scouted_special_tiles=peek.scouted_special_tiles,
                               scouted_active_traits=peek.scouted_active_traits,
                               scout_age=age, scouted_opponent_slot=target)
        if target_is_dead_ghost and target in self._dead_ghost_scouts:
            peek = self._dead_ghost_scouts[target]
            return replace(obs, scouted_board_slots=peek.scouted_board_slots,
                           scouted_special_tiles=peek.scouted_special_tiles,
                           scouted_active_traits=peek.scouted_active_traits,
                           scout_age=0.0, scouted_opponent_slot=target)
        if obs.scouted_opponent_slot is not None or obs.scouted_board_slots:
            return replace(obs, scouted_board_slots={}, scouted_special_tiles={}, scouted_active_traits=(),
                           scouted_opponent_slot=None, scout_age=None)
        return obs

    def _last_layout(self, obs, state, action, enemy) -> BotAction | None:
        """Once buying is over: move the dagger and the units to where the full combat engine wins more often."""
        left = obs.time_left or 0
        slot = matchup_slot(obs, state)
        scope = (int(obs.round_number or state.round_number or 0), slot)
        if (state.ruler != "dagger_duchess" or obs.mode != ScreenMode.DEPLOY or not enemy or slot is None
                or action.kind not in (ActionKind.WAIT, ActionKind.MOVE_ON_BOARD) or not 3 <= left <= 12
                or obs.quest_options or obs.unit_popup_open or obs.scouted_opponent_slot != slot
                or obs.has_inventory_item or state.inventory_item_id):
            return None
        from mt_combat import Side
        from mt_last_look import better_carrier, better_formation, engine
        from mt_search import _resolve_enemy_proxies, units, with_ruler_units
        team = units(state)
        if not team or any(u.troop_id not in TROOPS and not u.is_building for u in team):
            return None
        rival = next((o for o in obs.opponents if not o.is_self and o.slot == slot), None)
        ruler = getattr(rival, "ruler", None) or ""
        sides = (Side(state.ruler), Side(ruler))
        modifier = _effective_arena_modifier(obs, state) or None

        def foe():
            return _resolve_enemy_proxies(with_ruler_units(enemy, ruler, scope[0]), state)
        fast = engine() if self.deep_look else None
        crew = self._crew(state)
        seen, looks = self._layout_team.get(scope, (crew, 0))
        if seen != crew:
            # A purchase changed the team after the look: its drags are void.
            self._layout_drags = []
            if looks < self.layout_looks and left >= 4:
                self._layout_done -= {("dagger", *scope), ("cells", *scope)}
        if ("dagger", *scope) not in self._layout_done and left >= 6:
            self._layout_done.add(("dagger", *scope))
            found = better_carrier(team, foe(), modifier, sides, fast=fast)
            if found:
                a, b = HexCoord(*found[0]), HexCoord(*found[1])
                old, new = state.board[a], state.board[b]
                self._reequip_round = scope[0]
                self._reequip_avoid_hex = (scope[0], a)
                self._reequip_target = (scope[0], b, _normalize_id(new.troop_id))
                self._reequip_prev_holder = (a, _normalize_id(old.troop_id), int(old.stars))
                self._layout_best_stars = (scope[0], max(int(u.stars) for u in state.board.values()
                                                         if not _is_board_modifier(u.troop_id)))
                return BotAction(ActionKind.UNEQUIP_ITEM, f"Last look: dagger {old.troop_id} -> {new.troop_id} "
                                 f"({found[2]:+.2f})", source_hex=a)
        if ("cells", *scope) not in self._layout_done:
            self._layout_done.add(("cells", *scope))
            # A drag takes about 1.5 s to be shown and confirmed.
            moves = min(self.layout_depth, max(1, int(left - 2) // 2)) if fast else 2 if left >= 6 else 1
            found = better_formation(team, foe(), modifier, sides, moves=moves, fast=fast,
                                     tiles={(c.row, c.col): t for c, t in state.special_tiles.items()})
            self._layout_drags = []
            cells = {c: _normalize_id(u.troop_id) for c, u in state.board.items()}
            for a, b in found[0] if found else ():
                self._layout_drags.append((a, b, cells.get(a)))
                cells[a], cells[b] = cells.get(b), cells.get(a)
            self._layout_plan[scope] = {c: t for c, t in cells.items() if t}
            self._layout_team[scope] = (crew, looks + 1)
            self._formation_searched.add(scope)
            self._formation_locked[scope] = self._board_comp_signature(state)
        while self._layout_drags:
            a, b, name = self._layout_drags.pop(0)
            if a in state.board and _normalize_id(state.board[a].troop_id) == name:
                return BotAction(ActionKind.MOVE_ON_BOARD, "Last look: formation", source_hex=a, target_hex=b)
            self._layout_drags = []     # The drag before it did not land: the rest makes no sense.
        if (fast and left >= 4 and self._layout_team.get(scope, (None, 9))[1] < 3
                and self._layout_team[scope][0] == crew
                and self._layout_plan.get(scope) != {c: t for c, u in state.board.items()
                                                         if (t := _normalize_id(u.troop_id))}):
            self._layout_done.discard(("cells", *scope))    # Look again at what really stands there.
        return None

    def _layout_held(self, obs, state, action) -> bool:
        """The older formation rules may not undo the last look while the team is the same."""
        scope = (int(obs.round_number or state.round_number or 0), matchup_slot(obs, state))
        return (self.layout_hold and action.kind == ActionKind.MOVE_ON_BOARD
                and self._layout_team.get(scope, (None,))[0] == self._crew(state))

    @staticmethod
    def _crew(state) -> tuple:
        """Who is on the board, whatever the cells and the items."""
        return tuple(sorted((_normalize_id(u.troop_id), int(u.stars)) for u in state.board.values()
                            if not _is_board_modifier(u.troop_id)))

    def choose_action(self, obs: ScreenObservation, state: MatchShadowState) -> BotAction:
        """Select the highest-priority valid action for the current screen observation."""
        # NNUE was trained with the arena-modifier feature; scoring without it skewed every
        # board evaluation in modifier lobbies.
        self.last_search = None
        self.dd2_report = None
        self._nnue_arena_modifier = getattr(state, "arena_modifier", None)
        self._active_dummy_traits = self._effective_dummy_traits(state, obs)
        if obs.mode == ScreenMode.DEPLOY and obs.player_hp is not None:
            if not hasattr(self, "_hp_by_round"):
                self._hp_by_round = {}
            self._hp_by_round.setdefault(obs.round_number or state.round_number, min(obs.player_hp, state.player_hp))
        try:
            if obs.mode == ScreenMode.DEPLOY:
                obs = self._with_current_scout(state.validated_team(obs), state)
                # A secondary peek must never replace the actual opponent in the tactical search.
                self._scout_memory.clear()
                self._search_scout_memory.clear()
                self._remember_scouted_board(obs, state)
                try:
                    self._note_forecast_scout(obs, state)
                except Exception as exc:  # the forecast is telemetry only
                    self._fc_pending.append({"error": f"{type(exc).__name__}: {exc}"[:160]})
            action = self._choose_action_impl(obs, state)
            search_enemy = (
                self._scout_memory[-1][1]
                if self._scout_memory
                else (self._search_scout_memory[-1][1] if self._search_scout_memory else None)
            )
            by_hand = self.formation_by_hand == int(obs.round_number or state.round_number or 0)
            layout = self._last_layout(obs, state, action, search_enemy) if self.last_look and not by_hand else None
            if layout is None and self.last_look and self._layout_held(obs, state, action):
                layout = BotAction(ActionKind.WAIT, "Keep the last look")
            if layout is not None:
                action = layout
            elif (self.duchess_logic and self.duchess_search and state.ruler == "dagger_duchess"
                    and obs.mode == ScreenMode.DEPLOY and (obs.time_left or 0) >= 3
                    and search_enemy and not obs.quest_options and not obs.unit_popup_open):
                from mt_search import refine
                eff_rnd_search = int(obs.round_number if obs.round_number is not None else (state.round_number or 0))
                scope = (eff_rnd_search, obs.scouted_opponent_slot)
                cur_board_sig = self._board_comp_signature(state)
                if scope in self._formation_locked and self._formation_locked[scope] != cur_board_sig:
                    self._formation_locked.pop(scope, None)
                    self._formation_searched.discard(scope)
                avoid_equip_hex: HexCoord | None = None
                if self._reequip_avoid_hex is not None:
                    if self._reequip_avoid_hex[0] == eff_rnd_search:
                        avoid_equip_hex = self._reequip_avoid_hex[1]
                    else:
                        self._reequip_avoid_hex = None
                formation = action.kind in (ActionKind.MOVE_ON_BOARD, ActionKind.WAIT)
                reequip_follow_up = (
                    self.hysteresis_v2
                    and action.kind == ActionKind.EQUIP_ITEM
                    and self._reequip_target is not None
                    and self._reequip_target[0] == eff_rnd_search
                    and action.target_hex == self._reequip_target[1]
                )
                if reequip_follow_up:
                    pass  # the re-equip already chose this carrier; a second opinion caused ping-pong
                elif self.last_plan and action.kind in (ActionKind.BUY_SHOP, ActionKind.SELL_BENCH):
                    pass  # the planner looks past this fight, the search does not
                elif (not formation or (scope not in self._formation_searched and obs.time_left <= 12
                                      and obs.team_deployed == state.team_cap)):
                    action, self.last_search = refine(obs, state, action, search_enemy,
                                                      self._belief_tracker, budget_ms=self.search_budget_ms,
                                                      avoid_equip_hex=avoid_equip_hex, late_game=self.late_game)
                    if formation and self.last_search:
                        self._formation_searched.add(scope)
                        self._formation_locked[scope] = cur_board_sig
            if self.dd2 is not None and self.dd2_mode != "off" and state.ruler == "dagger_duchess":
                try:
                    candidate, info = self.dd2.decide(obs, state, action, self._belief_tracker,
                                                       limit=0 if self.search_budget_ms == 0 else None)
                    if info:
                        self.dd2_decisions += 1
                        candidate = self._enforce_action_safety_invariants(candidate, obs, state)
                        self.dd2_report = info
                        if self.dd2_mode == "candidate":
                            self.last_search = info
                            action = candidate
                except Exception as exc:
                    self.dd2_errors += 1
                    self.dd2_report = {"error": type(exc).__name__, "detail": str(exc)[:200]}
            if by_hand and action.kind == ActionKind.MOVE_ON_BOARD:
                action = BotAction(ActionKind.WAIT, "Keep the player's formation")
            action = self._enforce_action_safety_invariants(action, obs, state)
            if action.kind in (ActionKind.BENCH_TO_BOARD, ActionKind.SELL_BENCH):
                i = action.bench_slot
                unit = state.bench[i] if i is not None and 0 <= i < len(state.bench) else None
                if unit and not action.expected_troop:
                    action = replace(action, expected_troop=unit.troop_id, expected_stars=unit.stars)
            self._note_kept_buy(obs, state, action)
            return self._record_telemetry(obs, state, action)
        finally:
            self._active_dummy_traits = ()

    def _note_kept_buy(self, obs: ScreenObservation, state: MatchShadowState, action: BotAction) -> None:
        if action.kind != ActionKind.BUY_SHOP or (action.reason or "").startswith("Cycling shop"):
            return
        slot = action.shop_slot
        tid = _normalize_id(obs.shop[slot].troop_id) if slot is not None and slot < len(obs.shop) else ""
        if tid not in TROOPS:
            return
        rnd = int(obs.round_number if obs.round_number is not None else (state.round_number or 0))
        if self._bought_round[0] != rnd:
            self._bought_round = (rnd, Counter())
        self._bought_round[1][tid] += 1

    def _bought_this_round(self, unit: OwnedUnit, rnd: int) -> bool:
        return bool(
            self.hysteresis_v2
            and self._bought_round[0] == rnd
            and _clamp_stars(unit.stars) == 1
            and self._bought_round[1].get(_normalize_id(unit.troop_id), 0) > 0
        )

    def _enforce_action_safety_invariants(
        self,
        action: BotAction,
        obs: ScreenObservation | None,
        state: MatchShadowState,
    ) -> BotAction:
        """Final hard safety gate: absolute >=3-star sell ban and full-bench non-merge buy ban."""
        from mt_actions import board_sale_evidence, is_board_sale
        if is_board_sale(action):
            if not board_sale_evidence(state, obs, action.source_hex, action.reason):
                return BotAction(ActionKind.WAIT, "Unconfirmed identity, stars or item of a fielded unit")
        elif action.kind == ActionKind.SELL_BENCH:
            slot = action.bench_slot
            from mt_actions import emergency_sale_evidence
            if slot is not None and emergency_sale_evidence(state, obs, slot, action.reason):
                return action
            if slot is None or self._is_unsellable_high_star_bench_slot(slot, state, obs):
                return BotAction(
                    kind=ActionKind.WAIT,
                    reason="Hard invariant: blocked SELL_BENCH on >=3-star unit",
                )
            from mt_actions import sell_evidence
            if state.ruler == "dagger_duchess" and not sell_evidence(state, obs, slot):
                return BotAction(ActionKind.WAIT, "Unconfirmed bench identity or stars")
        elif action.kind == ActionKind.BUY_SHOP and self._is_bench_full(obs, state):
            slot = action.shop_slot
            offer = (
                obs.shop[slot]
                if (obs is not None and slot is not None and 0 <= slot < len(obs.shop))
                else None
            )
            arena_mod = _effective_arena_modifier(obs, state)
            is_first_choice = arena_mod == "first_choice" and bool(
                getattr(state, "first_choice_available", False)
            )
            buy_stars = 2 if is_first_choice else 1
            if offer is None or not self._can_buy_into_full_bench(
                offer, state, obs, buy_stars=buy_stars
            ):
                return BotAction(
                    kind=ActionKind.WAIT,
                    reason="Hard invariant: blocked non-merging BUY_SHOP on full bench",
                )
        return action

    @staticmethod
    def _is_unsellable_high_star_bench_slot(
        idx: int,
        state: MatchShadowState | None,
        obs: ScreenObservation | None = None,
        unit: OwnedUnit | None = None,
    ) -> bool:
        """Return True if bench slot `idx` holds or observes a >= 3-star (3* or 4*) unit."""
        if idx < 0 or idx >= BENCH_SIZE:
            return True
        if unit is not None and unit.stars is not None:
            try:
                if int(unit.stars) >= 3:
                    return True
            except (TypeError, ValueError):
                pass
        if state is not None and idx < len(state.bench):
            su = state.bench[idx]
            if su is not None and su.stars is not None:
                try:
                    if int(su.stars) >= 3:
                        return True
                except (TypeError, ValueError):
                    pass
        if obs is not None and idx < len(obs.bench_slots):
            sr = obs.bench_slots[idx]
            if sr is not None and sr.stars is not None:
                try:
                    if int(sr.stars) >= 3:
                        return True
                except (TypeError, ValueError):
                    pass
        return False

    def _blocked_sale(self, idx, state, obs, unit=None) -> bool:
        # Filter before ranking. Otherwise an unidentified reserve can beat
        # every legal action and the final veto turns every frame into WAIT.
        if self._is_unsellable_high_star_bench_slot(idx, state, obs, unit):
            return True
        if state is not None and state.ruler == "dagger_duchess" and obs is not None:
            from mt_actions import sell_evidence
            return not sell_evidence(state, obs, idx)
        return False
    @staticmethod
    def _is_unconfirmed_banner_placeholder(
        idx: int,
        raw_state: MatchShadowState | None,
        obs: ScreenObservation | None,
        unit: OwnedUnit | None = None,
    ) -> bool:
        """Return True if slot `idx` is a synthesized unknown placeholder without confirmed obs stars < 3."""
        mem_u = (
            raw_state.bench[idx]
            if (raw_state is not None and 0 <= idx < len(raw_state.bench))
            else unit
        )
        eff_u = unit if unit is not None else mem_u
        eff_tid = _normalize_id(eff_u.troop_id) if eff_u is not None else ""
        if mem_u is not None and _normalize_id(mem_u.troop_id) in TROOPS:
            return False
        if eff_tid in TROOPS:
            return False
        # Slot is unknown in memory (or was None before _state_with_live_full_bench):
        # if synthesized from full bench / banner, require concrete live reading with confirmed stars < 3!
        if mem_u is None or bool(getattr(obs, "bench_full_banner", False)):
            if obs is None or idx >= len(obs.bench_slots):
                return True
            sr = obs.bench_slots[idx]
            if sr is None or not sr.occupied or sr.stars is None:
                return True
            try:
                st_val = int(sr.stars)
            except (TypeError, ValueError):
                return True
            if not (1 <= st_val < 3):
                return True
        return False

    @staticmethod
    def _opponent_copies_map(
        state: MatchShadowState,
        obs: ScreenObservation | None = None,
    ) -> dict[str, int]:
        """Return known opponent shared-pool copy counts merged across state & live scouting."""
        opp_taken: dict[str, int] = {}
        for src in (
            getattr(state, "opponent_pool_taken", None),
            getattr(state, "opponent_holdings", None),
        ):
            if isinstance(src, Mapping):
                for rk, cnt in src.items():
                    nt = _normalize_id(rk)
                    if nt in TROOPS and cnt:
                        opp_taken[nt] = max(opp_taken.get(nt, 0), min(8, max(0, int(cnt))))
        if obs is not None:
            if getattr(obs, "scouted_board_slots", None):
                live_scout: Counter[str] = Counter()
                for sr in obs.scouted_board_slots.values():
                    if sr.occupied and _normalize_id(sr.troop_id) in TROOPS:
                        st = _clamp_stars(sr.stars)
                        live_scout[_normalize_id(sr.troop_id)] += 1 << (st - 1)
                for nt, copies in live_scout.items():
                    if copies > opp_taken.get(nt, 0):
                        opp_taken[nt] = min(8, copies)
            for op in getattr(obs, "opponents", ()) or ():
                if getattr(op, "is_self", False) or not getattr(op, "alive", True):
                    continue
                ptid = _normalize_id(getattr(op, "popup_troop_id", None))
                if ptid in TROOPS:
                    pst = _clamp_stars(getattr(op, "popup_stars", None))
                    pcopies = 1 << (pst - 1)
                    if pcopies > opp_taken.get(ptid, 0):
                        opp_taken[ptid] = min(8, pcopies)
        return opp_taken

    @staticmethod
    def _is_1v1_endgame_state(
        state: MatchShadowState,
        obs: ScreenObservation | None = None,
        belief: BeliefPoolTracker | None = None,
    ) -> tuple[bool, bool]:
        """Return `(is_1v1_endgame, is_top2_lategame)` from live opponent bar or belief state."""
        eff_round = (
            obs.round_number
            if (obs is not None and obs.round_number is not None)
            else state.round_number
        )
        if bool(getattr(state, "is_1v1", False)):
            return True, True
        belief_1v1 = getattr(belief, "is_1v1", None) if belief is not None else None
        non_self_opps = [
            op
            for op in (getattr(obs, "opponents", ()) or ())
            if not getattr(op, "is_self", False)
        ]
        if belief_1v1 is not None:
            is_1v1 = bool(belief_1v1)
            alive_cnt = 1 if is_1v1 else 3
        elif non_self_opps:
            alive_cnt = sum(
                1
                for op in non_self_opps
                if getattr(op, "alive", True)
                and (getattr(op, "hp", None) is None or int(op.hp) > 0)
            )
            is_1v1 = alive_cnt <= 1
        elif belief is not None and (
            getattr(belief, "_alive_opponent_slots", None)
            or getattr(belief, "_eliminated_slots", None)
        ):
            alive_cnt = len(belief._alive_opponent_slots)
            is_1v1 = alive_cnt <= 1
        else:
            return False, False
        is_top2_late = is_1v1 or (eff_round >= 5 and alive_cnt <= 2)
        return is_1v1, is_top2_late

    @staticmethod
    def _is_1v1_denial_target(
        norm_id: str,
        opp_copies: int,
        *,
        is_1v1: bool,
        is_top2_late: bool = False,
    ) -> int:
        """Return 2 for 1v1 3*->4* star-block, 1 for 1v1 2*->3* carry star-block, else 0.

        Rule A: Strictly active ONLY in 1v1 finals (`is_1v1 == True`, `alive_non_self <= 1`).
        """
        # Four stars require eight owned copies. A visible offer is available
        # even if some opponent copies were awarded outside the shared pool.
        if not is_1v1 or norm_id not in TROOPS or opp_copies >= 8:
            return 0
        if opp_copies >= 4:
            return 2
        if 2 <= opp_copies < 4:
            spec = TROOPS[norm_id]
            if (
                spec.cost >= 3
                or norm_id in RANGED_CARRY_TROOP_IDS
                or norm_id in MELEE_CARRY_TROOP_IDS
            ):
                return 1
        return 0

    def _is_empress_quest_rush(
        self, state: MatchShadowState, obs: ScreenObservation | None = None
    ) -> bool:
        """True while Spirit Empress is still farming merges toward Quest 3 (<45 merges, round < 8)."""
        if _normalize_id(state.ruler) != "spirit_empress":
            return False
        eff_round = (
            obs.round_number
            if (obs is not None and obs.round_number is not None)
            else state.round_number
        )
        total_merges = int(getattr(state, "total_merges_this_match", 0) or 0)
        return (
            total_merges < self.tuning.empress_denial_min_merges
            and eff_round < self.tuning.empress_denial_min_round_override
        )

    def _active_1v1_denial_bench_slots(
        self,
        state: MatchShadowState,
        obs: ScreenObservation | None,
        *,
        is_1v1: bool,
        opp_map: Mapping[str, int],
        best_subset_unit_ids: set[int] | None = None,
    ) -> tuple[int | None, list[int]]:
        """Identify off-plan 1v1 denial bench slots and pick the single highest-threat slot (Rule B)."""
        if not is_1v1 or self._is_empress_quest_rush(state, obs):
            return None, []
        board_troops = {
            _normalize_id(u.troop_id)
            for u in state.board.values()
            if not _is_board_modifier(u.troop_id) and _normalize_id(u.troop_id) in TROOPS
        }
        ranked_slots: list[tuple[tuple[int, int, int, float, int], int]] = []
        for idx, u in enumerate(state.bench):
            if u is None or _is_board_modifier(u.troop_id):
                continue
            if best_subset_unit_ids is not None and id(u) in best_subset_unit_ids:
                continue
            tid = _normalize_id(u.troop_id)
            if tid not in TROOPS or tid in board_troops:
                continue
            opp_c = opp_map.get(tid, 0)
            tier = self._is_1v1_denial_target(tid, opp_c, is_1v1=True)
            if tier > 0:
                sp = TROOPS[tid]
                ranked_slots.append(((tier, opp_c, sp.cost, sp.base_power, -idx), idx))
        if not ranked_slots:
            return None, []
        ranked_slots.sort(reverse=True)
        all_slots = [idx for _, idx in ranked_slots]
        return all_slots[0], all_slots

    @classmethod
    def _has_duchess_or_hypercarry_threat(
        cls,
        state: MatchShadowState,
        obs: ScreenObservation | None = None,
    ) -> bool:
        """Detect enemy Dagger Duchess burst hyper-carries (3*+ units or geared Duchess carries)."""
        duchess_carries = {
            "mini_pekka",
            "golden_knight",
            "archer_queen",
            "valkyrie",
            "bandit",
            "boss_bandit",
            "dark_prince",
        }
        opp_ruler = _normalize_id(getattr(state, "next_opponent_ruler", None) or getattr(obs, "scouted_ruler", None))
        if opp_ruler == "dagger_duchess":
            return True
        if obs is not None:
            if getattr(obs, "scouted_board_slots", None):
                for sr in obs.scouted_board_slots.values():
                    if not sr.occupied:
                        continue
                    tid = _normalize_id(sr.troop_id)
                    st = _clamp_stars(sr.stars)
                    if st >= 3:
                        return True
                    if tid in duchess_carries and st >= 2 and getattr(sr, "has_item", False):
                        return True
            for op in getattr(obs, "opponents", ()) or ():
                if getattr(op, "is_self", False) or not getattr(op, "alive", True):
                    continue
                if getattr(op, "popup_stars", None) is not None and int(op.popup_stars) >= 3:
                    return True
                ptid = _normalize_id(getattr(op, "popup_troop_id", None))
                if ptid in duchess_carries and _clamp_stars(getattr(op, "popup_stars", None)) >= 2:
                    return True
        opp_map = cls._opponent_copies_map(state, obs)
        return any(cnt >= 4 for cnt in opp_map.values())

    def score_meta_archetypes(
        self,
        state: MatchShadowState,
        obs: ScreenObservation | None = None,
        belief: BeliefPoolTracker | None = None,
    ) -> list[tuple[MetaArchetype, float]]:
        """Rank Season 12 S-Tier META_ARCHETYPES by core >=2* units, emblems, quests, modifier, and pool."""
        arena_mod = _effective_arena_modifier(obs, state)
        effective_hp = (
            obs.player_hp
            if (obs is not None and obs.player_hp is not None)
            else state.player_hp
        )
        duchess_threat = self._has_duchess_or_hypercarry_threat(state, obs)
        unlocked: set[str] = {
            _normalize_id(t) for t in getattr(state, "unlocked_quest_troops", ()) if _normalize_id(t) in TROOPS
        }

        anchor_stars: dict[str, int] = {}
        owned_any: set[str] = set()
        owned_emblems: Counter[str] = Counter()
        has_geared_or_3star_warrior = False

        for coord, u in state.board.items():
            if _is_board_modifier(u.troop_id):
                continue
            tid = _normalize_id(u.troop_id)
            st = _clamp_stars(u.stars)
            if obs is not None and obs.board_slots:
                sr = obs.board_slots.get(coord)
                if sr is not None and sr.occupied:
                    if tid not in TROOPS and _normalize_id(sr.troop_id) in TROOPS:
                        tid = _normalize_id(sr.troop_id)
                    if sr.stars is not None and 1 <= sr.stars <= 4:
                        st = max(st, int(sr.stars))
            if tid in TROOPS:
                owned_any.add(tid)
                if TROOPS[tid].quest_unlock:
                    unlocked.add(tid)
                if st > anchor_stars.get(tid, 0):
                    anchor_stars[tid] = st
                if tid in ("golden_knight", "valkyrie", "dark_prince") and (
                    st >= 3
                    or (
                        u.item_id
                        and _normalize_id(u.item_id)
                        in (MELEE_CARRY_ITEM_IDS | LANCE_ITEM_IDS)
                    )
                ):
                    has_geared_or_3star_warrior = True
            if u.item_id:
                it = get_item(u.item_id)
                if it.kind == "emblem":
                    owned_emblems[it.item_id] += 1

        for idx, u in enumerate(state.bench):
            if u is None or _is_board_modifier(u.troop_id):
                continue
            tid = _normalize_id(u.troop_id)
            st = _clamp_stars(u.stars)
            if obs is not None and idx < len(obs.bench_slots):
                sr = obs.bench_slots[idx]
                if sr is not None and sr.occupied and sr.stars is not None and 1 <= sr.stars <= 4:
                    if _normalize_id(sr.troop_id) in ("", "unknown", tid):
                        st = max(st, int(sr.stars))
            if tid in TROOPS and st >= 2:
                owned_any.add(tid)
                if TROOPS[tid].quest_unlock:
                    unlocked.add(tid)
                # Only >= 2* bench units act as committed archetype anchors (preserves 1* bench parity)
                if st > anchor_stars.get(tid, 0):
                    anchor_stars[tid] = st
                if tid in ("golden_knight", "valkyrie", "dark_prince") and st >= 3:
                    has_geared_or_3star_warrior = True
            if u.item_id:
                it = get_item(u.item_id)
                if it.kind == "emblem":
                    owned_emblems[it.item_id] += 1

        inv_raw = (
            obs.inventory_item_id
            if (obs is not None and obs.inventory_item_id not in (None, "", "unknown", "unknown_item"))
            else state.inventory_item_id
        )
        if inv_raw:
            inv_it = get_item(inv_raw)
            if inv_it.kind == "emblem":
                owned_emblems[inv_it.item_id] += 1

        for d_tr in self._effective_dummy_traits(state, obs):
            emb_key = f"{d_tr}_emblem"
            if emb_key in ITEMS:
                owned_emblems[emb_key] += 1

        opp_taken = self._opponent_copies_map(state, obs)

        scored: list[tuple[MetaArchetype, float]] = []
        is_duchess = self.duchess_logic and _normalize_id(state.ruler) == "dagger_duchess"
        for arch in META_ARCHETYPES:
            if arch.duchess_affinity and not is_duchess:
                continue
            fit = arch.sim_win_rate * 16.0

            # Quest-unlock feasibility & pivot bonus
            missing_quest = False
            for qt in arch.required_quest_troops:
                if qt in unlocked or qt in owned_any:
                    fit += 6.0
                else:
                    qt_traits = TROOPS[qt].traits if qt in TROOPS else ()
                    has_sub_emblem = any(
                        owned_emblems.get(f"{tr}_emblem", 0) > 0 for tr in qt_traits
                    )
                    if not has_sub_emblem:
                        missing_quest = True
            if missing_quest:
                fit -= 22.0

            # Core & flex >=2* / board anchor units
            for ctid in arch.core_troops:
                st = anchor_stars.get(ctid, 0)
                if st >= 3:
                    fit += 18.0
                elif st == 2:
                    fit += 9.5
                elif st == 1:
                    fit += 3.5

                # Shared-pool contestation awareness
                if st < 2:
                    ot = opp_taken.get(ctid, 0)
                    if belief is not None:
                        eff_rem = belief.remaining_copies(ctid, include_hidden=True)
                        if eff_rem < 1.5 and ctid not in TROOPS:
                            pass
                        elif eff_rem < 1.5 and (not TROOPS[ctid].quest_unlock or ctid in unlocked):
                            fit -= 4.0
                        elif eff_rem >= 5.5 and ot <= 1:
                            fit += 0.6
                    elif ot >= 5:
                        fit -= 4.0
                    elif ot <= 1:
                        fit += 0.4

            for ftid in arch.flex_troops:
                st = anchor_stars.get(ftid, 0)
                if st >= 3:
                    fit += 9.5
                elif st == 2:
                    fit += 4.5
                elif st == 1:
                    fit += 1.5

            for emb_id, cnt in owned_emblems.items():
                if emb_id in arch.preferred_emblems:
                    fit += 11.0 * cnt

            if arena_mod and arena_mod in arch.favored_modifiers:
                fit += 4.0

            # Season 12 Dec 8 Balance & Top-1 Arbaz Tank vs Dagger Duchess Counter-Play:
            if duchess_threat and arch.anti_duchess:
                fit += 8.5 if ("tank", 4) in arch.primary_traits else 5.5
            if arch.duchess_affinity:
                fit += arch.duchess_affinity
                dagger_tid = next(
                    (
                        _normalize_id(u.troop_id)
                        for u in state.board.values()
                        if _normalize_id(getattr(u, "item_id", None)) == "dagger"
                    ),
                    "",
                )
                if dagger_tid and (dagger_tid in arch.core_troops or dagger_tid in arch.flex_troops):
                    fit += 6.0
            if (
                arch.archetype_id == "empress_4tank_noble_musketeer"
                and _normalize_id(state.ruler) == "spirit_empress"
            ):
                fit += 4.5
            if arch.archetype_id == "arbaz_4tank_holy_gk" and has_geared_or_3star_warrior:
                fit += 8.0
            if arch.archetype_id == "budget_4tank_ranger_stabilizer" and effective_hp <= 4:
                fit += 5.0
            if ("ace", 4) in arch.primary_traits and (
                anchor_stars.get("mega_knight", 0) < 2
                and anchor_stars.get("pekka", 0) < 2
                and anchor_stars.get("dark_prince", 0) < 2
            ):
                fit -= 2.0

            scored.append((arch, round(fit, 6)))

        scored.sort(key=lambda item: (item[1], item[0].sim_win_rate), reverse=True)
        return scored

    def meta_archetype_subset_bonus(
        self,
        units: Sequence[OwnedUnit],
        state: MatchShadowState,
        obs: ScreenObservation | None = None,
        belief: BeliefPoolTracker | None = None,
    ) -> float:
        """Score how well a candidate board subset aligns with the best active Season 12 meta archetype."""
        real_u = [u for u in units if not _is_board_modifier(u.troop_id)]
        if not real_u:
            return 0.0
        ranked = self.score_meta_archetypes(state, obs=obs, belief=belief)
        if not ranked:
            return 0.0
        top_arch, top_fit = ranked[0]
        second_arch, second_fit = ranked[1] if len(ranked) > 1 else (top_arch, -1e9)
        tids = {_normalize_id(u.troop_id) for u in real_u if _normalize_id(u.troop_id) in TROOPS}
        front_c = sum(
            1
            for u in real_u
            if get_troop(u.troop_id).position_role in ("front_tank", "front_bruiser")
        )
        back_c = sum(
            1
            for u in real_u
            if get_troop(u.troop_id).position_role in ("back_carry", "flank_assassin")
        )

        def _align(arch: MetaArchetype) -> float:
            core_hits = sum(1 for t in tids if t in arch.core_troops)
            flex_hits = sum(1 for t in tids if t in arch.flex_troops)
            bal = 0.0
            if len(real_u) >= 4:
                if front_c >= arch.min_frontline:
                    bal += 2.0
                if back_c >= arch.min_backline:
                    bal += 2.0
            return core_hits * 2.4 + flex_hits * 0.9 + bal

        best_align = _align(top_arch)
        if second_fit >= top_fit - 4.5:
            best_align = max(best_align, _align(second_arch) * 0.92)
        return best_align

    def _score_shop_offer(
        self,
        troop_id: str,
        state: MatchShadowState,
        *,
        will_merge: bool = False,
        board_delta: float = 0.0,
        arena_mod: str = "",
        belief: BeliefPoolTracker | None = None,
    ) -> float:
        """Compute Season 12 Meta Archetype & Pivot adjustment for a shop troop offer."""
        norm_id = _normalize_id(troop_id)
        if norm_id not in TROOPS:
            return 0.0
        obs_stub = ScreenObservation(arena_modifier=arena_mod) if arena_mod else None
        ranked = self.score_meta_archetypes(state, obs=obs_stub, belief=belief)
        if not ranked:
            return 0.0
        arch1, fit1 = ranked[0]
        arch2, fit2 = ranked[1] if len(ranked) > 1 else (arch1, -1e9)
        commit = min(1.0, max(0.0, (fit1 - 16.0) / 24.0))

        # Check role gap on current board
        board_real = [u for u in state.board.values() if not _is_board_modifier(u.troop_id)]
        front_cnt = sum(
            1
            for u in board_real
            if get_troop(u.troop_id).position_role in ("front_tank", "front_bruiser")
        )
        back_cnt = sum(
            1 for u in board_real if get_troop(u.troop_id).position_role == "back_carry"
        )
        role = TROOPS[norm_id].position_role
        role_gap_bonus = 0.0
        if len(board_real) >= 2:
            if front_cnt < arch1.min_frontline and role in ("front_tank", "front_bruiser"):
                role_gap_bonus = 1.2
            elif arch1.min_backline >= 1 and back_cnt == 0 and role == "back_carry":
                role_gap_bonus = 1.2

        tier_adj = (
            MTGG_TIER_SHOP_ADJ.get(MTGG_S12_TROOP_TIERS.get(norm_id, "B"), 0.0)
            * self.tuning.tier_list_weight
        )
        w_meta = self.tuning.meta_archetype_weight
        if norm_id in arch1.core_troops:
            return (1.2 + 3.0 * commit + role_gap_bonus) * w_meta + tier_adj
        if fit2 >= fit1 - 5.0 and norm_id in arch2.core_troops:
            return (0.8 + 1.8 * commit + 0.5 * role_gap_bonus) * w_meta + tier_adj
        if norm_id in arch1.flex_troops:
            return (0.5 + 1.0 * commit + 0.5 * role_gap_bonus) * w_meta + tier_adj
        if (
            commit >= 0.75
            and not will_merge
            and board_delta <= 0.5
            and norm_id not in arch2.core_troops
        ):
            return -1.2 * commit * w_meta + min(0.0, tier_adj)
        return tier_adj if not will_merge else 0.0

    def _unit_keep_value(
        self,
        troop_id: str,
        state: MatchShadowState,
        *,
        all_in: bool = False,
        pool_blocked: bool = False,
        ranked_meta: Sequence[tuple[MetaArchetype, float]] | None = None,
    ) -> float:
        """Return Season 12 Meta Archetype bench retention bonus for an uncontested bench unit."""
        if all_in or pool_blocked:
            return 0.0
        norm_id = _normalize_id(troop_id)
        if norm_id not in TROOPS:
            return 0.0
        ranked = list(ranked_meta) if ranked_meta is not None else self.score_meta_archetypes(state)
        if not ranked:
            return 0.0
        arch1, fit1 = ranked[0]
        arch2, fit2 = ranked[1] if len(ranked) > 1 else (arch1, -1e9)
        commit = min(1.0, max(0.0, (fit1 - 16.0) / 24.0))
        if norm_id in arch1.core_troops:
            return round((1.2 + 2.3 * commit) * 64.0) / 64.0
        if fit2 >= fit1 - 5.0 and norm_id in arch2.core_troops:
            return round((0.8 + 1.4 * commit) * 64.0) / 64.0
        if norm_id in arch1.flex_troops:
            return round((0.4 + 0.8 * commit) * 64.0) / 64.0
        return 0.0

    @staticmethod
    def _pick_safe_1star_sell_for_orb(
        obs: ScreenObservation,
        state: MatchShadowState,
    ) -> tuple[int, OwnedUnit] | None:
        """Pick the least valuable safe 1* bench unit to sell for a blocked-full arena orb."""
        if obs.mode != ScreenMode.DEPLOY or (
            obs.time_left is not None and obs.time_left < 3.0
        ):
            return None
        from mt_actions import sell_evidence

        board_tids: set[str] = set()
        two_star_tids: set[str] = set()
        board_traits: Counter[str] = Counter()
        seen_board_tids: set[str] = set()
        for unit in state.board.values():
            if _is_board_modifier(unit.troop_id):
                continue
            tid = _normalize_id(unit.troop_id)
            if tid in ("", "unknown"):
                continue
            board_tids.add(tid)
            if _clamp_stars(unit.stars) >= 2:
                two_star_tids.add(tid)
            if tid in TROOPS and tid not in seen_board_tids:
                seen_board_tids.add(tid)
                for tr in get_troop(tid).traits:
                    board_traits[tr] += 1
        for sr in obs.board_slots.values():
            if sr.occupied and sr.stars is not None and sr.stars >= 2:
                tid = _normalize_id(sr.troop_id)
                if tid not in ("", "unknown"):
                    two_star_tids.add(tid)
        for unit in state.bench:
            if unit is None or _is_board_modifier(unit.troop_id):
                continue
            tid = _normalize_id(unit.troop_id)
            if tid not in ("", "unknown") and _clamp_stars(unit.stars) >= 2:
                two_star_tids.add(tid)
        for sr in obs.bench_slots:
            if sr.occupied and sr.stars is not None and sr.stars >= 2:
                tid = _normalize_id(sr.troop_id)
                if tid not in ("", "unknown"):
                    two_star_tids.add(tid)
        shop_upgrade_tids = {
            _normalize_id(o.troop_id)
            for o in obs.shop
            if o.has_upgrade_arrow
            and o.troop_id
            and _normalize_id(o.troop_id) not in ("", "unknown")
        }

        candidates: list[tuple[tuple[int, int, int, int, int], int, OwnedUnit]] = []
        for slot, unit in enumerate(state.bench):
            if unit is None or _is_board_modifier(unit.troop_id):
                continue
            if _clamp_stars(unit.stars) != 1:
                continue
            if slot >= len(obs.bench_slots) or obs.bench_slots[slot].stars != 1:
                continue
            if not sell_evidence(state, obs, slot):
                continue
            tid = _normalize_id(unit.troop_id)
            if tid not in TROOPS:
                continue
            if tid in board_tids or tid in two_star_tids or tid in shop_upgrade_tids:
                continue
            has_item = int(bool(unit.item_id or obs.bench_slots[slot].has_item))
            spec = get_troop(tid)
            trait_overlap = sum(1 for tr in spec.traits if board_traits.get(tr, 0) > 0)
            # The unit that a 4+ trait still waits for goes last (Goblin 3/4 and a Goblin Demolisher).
            completes = int(any(board_traits.get(tr, 0) + 1 == th for tr in spec.traits if tr in TRAITS
                                for th in TRAITS[tr].thresholds if th >= 4))
            candidates.append(((has_item, completes, int(spec.cost), trait_overlap, slot), slot, unit))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        _, best_slot, best_unit = candidates[0]
        return best_slot, best_unit

    def _choose_action_impl(self, obs: ScreenObservation, state: MatchShadowState) -> BotAction:
        if obs.mode != ScreenMode.QUEST_CHOICE and obs.quest_options is None:
            self._unknown_quest_waits = 0

        if obs.mode == ScreenMode.BATTLE and obs.eliminated:
            return BotAction(ActionKind.WAIT, "Player eliminated")

        # Priority 0: Screen Hygiene & Quests 2.0
        if obs.scouting_back_visible or obs.mode == ScreenMode.SCOUTING:
            return BotAction(
                kind=ActionKind.RETURN_FROM_SCOUT,
                reason="Close opponent scouting view via Back button",
            )

        if obs.mode == ScreenMode.QUEST_CHOICE or obs.quest_options is not None:
            return self._choose_quest(obs, state)

        if obs.unit_popup_open or obs.mode == ScreenMode.UNIT_POPUP:
            return BotAction(
                kind=ActionKind.CLOSE_UNIT_POPUP,
                reason="Dismiss open unit popup",
            )

        if obs.damage_panel_open:
            return BotAction(
                kind=ActionKind.CLOSE_DAMAGE_PANEL,
                reason="Close Damage Dealt overlay panel",
            )

        if obs.mode == ScreenMode.UNKNOWN:
            return BotAction(kind=ActionKind.WAIT, reason="Screen mode unknown")

        effective_cap = (
            obs.team_cap if (obs.team_cap is not None and obs.team_cap > 0) else max(1, state.team_cap)
        )

        # Priority 0.5: Claim ready Quest / Equipment Forge reward button on right side
        if obs.quest_claim_ready:
            if obs.mode == ScreenMode.BATTLE:
                return BotAction(
                    kind=ActionKind.CLAIM_QUEST_REWARD,
                    reason="Claim ready quest/equipment reward",
                )
            if obs.mode == ScreenMode.DEPLOY:
                real_board_count = sum(
                    1 for u in state.board.values() if not _is_board_modifier(u.troop_id)
                )
                obs_at_cap = (
                    obs.team_deployed is not None
                    and obs.team_deployed >= effective_cap
                    and real_board_count >= 1
                )
                has_bench_troop = any(
                    u is not None and not _is_board_modifier(u.troop_id) for u in state.bench
                )
                emergency_under_cap = (
                    real_board_count < effective_cap
                    and not obs_at_cap
                    and has_bench_troop
                    and obs.time_left is not None
                    and obs.time_left <= 2
                )
                if not emergency_under_cap:
                    return BotAction(
                        kind=ActionKind.CLAIM_QUEST_REWARD,
                        reason="Claim ready quest/equipment reward",
                    )

        # Priority 0.6: Collect glowing arena orbs (Goblin/King elixir, item, or team cap rewards)
        if obs.arena_orbs and obs.mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE):
            orb_emergency_under_cap = False
            if obs.mode == ScreenMode.DEPLOY and obs.time_left is not None and obs.time_left <= 1:
                real_board_count = sum(
                    1 for u in state.board.values() if not _is_board_modifier(u.troop_id)
                )
                obs_at_cap = (
                    obs.team_deployed is not None
                    and obs.team_deployed >= effective_cap
                    and real_board_count >= 1
                )
                has_bench_troop = any(
                    u is not None and not _is_board_modifier(u.troop_id) for u in state.bench
                )
                orb_emergency_under_cap = (
                    real_board_count < effective_cap and not obs_at_cap and has_bench_troop
                )
            if not orb_emergency_under_cap:
                orb = obs.arena_orbs[0]
                return BotAction(
                    kind=ActionKind.COLLECT_ORB,
                    target_point=orb.center,
                    reason=f"Collecting {orb.color} arena orb",
                )

        blocked_full_orbs = tuple(getattr(state, "_blocked_full_orbs", ()) or ())
        if (
            blocked_full_orbs
            and obs.mode == ScreenMode.DEPLOY
            and (obs.time_left is None or obs.time_left >= 3.0)
        ):
            sell_pick = self._pick_safe_1star_sell_for_orb(obs, state)
            if sell_pick is not None:
                sell_slot, sell_unit = sell_pick
                orb = blocked_full_orbs[0]
                return BotAction(
                    kind=ActionKind.SELL_BENCH,
                    bench_slot=sell_slot,
                    reason=(
                        f"Free bench space for blocked {orb.color} arena orb "
                        f"(selling safe 1* {sell_unit.troop_id} at B{sell_slot})"
                    ),
                )

        effective_hp = obs.player_hp if obs.player_hp is not None else state.player_hp
        effective_round = obs.round_number if obs.round_number is not None else state.round_number
        effective_elixir = obs.elixir
        assassin_threat = self._has_assassin_threat(state)
        belief: BeliefPoolTracker | None = None
        if obs.mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE):
            self._belief_tracker.update_from_state(state, opponents=obs.opponents, obs=obs)
            belief = self._belief_tracker

        has_active_shop = any(
            o.troop_id is not None or o.cost is not None or o.affordable
            for o in obs.shop
        )
        need_subset = (obs.mode == ScreenMode.DEPLOY) or (
            obs.mode == ScreenMode.BATTLE and has_active_shop
        )

        # Priority 1: Combinatorial Board Deployment (DEPLOY only)
        best_subset_unit_ids: set[int] = set()
        subset_ctx: _SubsetSearchContext | None = None
        has_real_units = any(
            not _is_board_modifier(u.troop_id) for u in state.board.values()
        ) or any(
            u is not None and not _is_board_modifier(u.troop_id) for u in state.bench
        )
        if need_subset and has_real_units:
            subset_ctx = self._prepare_subset_ctx(
                state, obs=obs, assassin_threat=assassin_threat
            )
            best_subset_entries, best_subset_opt_score = self._find_best_subset(
                state, effective_cap, subset_ctx=subset_ctx
            )
            best_subset_unit_ids = {id(entry[2]) for entry in best_subset_entries}
            best_bc = sum(1 for entry in best_subset_entries if entry[0] == "board")
            best_subset_rank: tuple[float, int] | None = (
                round(best_subset_opt_score + 0.01 * best_bc, 9),
                best_bc,
            )
        else:
            best_subset_entries = []
            best_subset_opt_score = 0.0
            best_subset_rank = (0.0, 0) if need_subset else None

        planned = False
        self.last_plan = None
        if self.purchase_planner and state.ruler == "dagger_duchess":
            if obs.mode == ScreenMode.BATTLE:
                planned = True  # purchases wait for the planner's next deploy phase
            elif obs.mode == ScreenMode.DEPLOY:
                planned, plan_action = self._planned_turn(obs, state, effective_cap)
                if plan_action is not None:
                    return plan_action

        if obs.mode == ScreenMode.DEPLOY and not planned:
            pending_bliq = getattr(self, "_pending_board_liq", None)
            if pending_bliq is not None:
                if len(pending_bliq) == 4:
                    p_rnd, p_btid, p_mtid, p_ttl = pending_bliq
                else:
                    p_rnd, p_btid, p_mtid = pending_bliq
                    p_ttl = 3
                if p_rnd != effective_round or p_ttl <= 0:
                    self._pending_board_liq = None
                else:
                    known_shop_tids = [
                        _normalize_id(o_m.troop_id)
                        for o_m in (obs.shop or ())
                        if _normalize_id(o_m.troop_id) in TROOPS
                    ]
                    shop_transient_blank = len(known_shop_tids) == 0
                    merge_still_unaffordable = shop_transient_blank or any(
                        _normalize_id(o_m.troop_id) == p_mtid
                        and (
                            effective_elixir is None
                            or (o_m.cost if o_m.cost is not None else get_troop(p_mtid).cost)
                            > effective_elixir
                        )
                        for o_m in (obs.shop or ())
                    )
                    if not merge_still_unaffordable:
                        self._pending_board_liq = None
                    else:
                        for bs_i, bu_i in enumerate(state.bench):
                            if (
                                bu_i is not None
                                and _normalize_id(bu_i.troop_id) == p_btid
                                and _clamp_stars(bu_i.stars) == 1
                                and not self._blocked_sale(
                                    bs_i, state, obs, bu_i
                                )
                            ):
                                self._pending_board_liq = None
                                b_ref_now = sell_refund(p_btid, 1)
                                return BotAction(
                                    kind=ActionKind.SELL_BENCH,
                                    bench_slot=bs_i,
                                    reason=(
                                        f"Completing board-swap liquidation: selling 1-star {p_btid} "
                                        f"(+{b_ref_now} elixir) to afford {p_mtid} merge"
                                    ),
                                )
                        self._pending_board_liq = (p_rnd, p_btid, p_mtid, p_ttl - 1)

            # Snap up directly affordable green-arrow / instant merges BEFORE minor at-cap 1* swaps
            # so upgrades never get delayed or wiped by intermediate swaps/scouting!
            real_board_pre_p1 = sum(
                1 for u in state.board.values() if not _is_board_modifier(u.troop_id)
            )
            if (
                has_active_shop
                and real_board_pre_p1 >= effective_cap
                and not obs.quest_claim_ready
                and (obs.time_left is None or obs.time_left >= 4)
                and self._has_direct_no_sell_affordable_merge(
                    obs, state, effective_elixir=effective_elixir
                )
                and self._equip_inventory_item(
                    obs, state, assassin_threat=assassin_threat
                )
                is None
            ):
                fast_merge_act = self._priority_2_shop(
                    obs,
                    state,
                    effective_cap=effective_cap,
                    effective_hp=effective_hp,
                    effective_round=effective_round,
                    effective_elixir=effective_elixir,
                    best_subset_unit_ids=best_subset_unit_ids,
                    current_best_score=best_subset_opt_score,
                    current_best_rank=best_subset_rank,
                    subset_ctx=subset_ctx,
                    belief=belief,
                )
                if fast_merge_act is not None and fast_merge_act.kind == ActionKind.BUY_SHOP:
                    return fast_merge_act

            p1_action = self._priority_1_deploy(
                state,
                effective_cap,
                best_subset_entries,
                best_subset_opt_score,
                obs=obs,
                assassin_threat=assassin_threat,
                effective_hp=effective_hp,
            )
            if p1_action is not None:
                return p1_action

        if obs.mode == ScreenMode.DEPLOY:
            if obs.quest_claim_ready:
                return BotAction(
                    kind=ActionKind.CLAIM_QUEST_REWARD,
                    reason="Claim ready quest/equipment reward",
                )

            real_board_count_now = sum(
                1 for u in state.board.values() if not _is_board_modifier(u.troop_id)
            )
            # Round 1 equip timing: don't slap the starter item (especially Duchess' Dagger) onto a
            # lone R1 starter unit while R1 shop buys or auto-deploying bench purchases are still pending.
            r1_time_ok = effective_round <= 1 and (obs.time_left is None or obs.time_left > 5)
            r1_waiting_board_fill = False
            if r1_time_ok and real_board_count_now < effective_cap:
                has_bench_unit = any(
                    u is not None and not _is_board_modifier(u.troop_id) for u in state.bench
                )
                obs_board_occ = sum(1 for sr in obs.board_slots.values() if sr.occupied)
                auto_deploy_in_flight = (
                    (obs.team_deployed is not None and obs.team_deployed > real_board_count_now)
                    or obs_board_occ > real_board_count_now
                )
                has_affordable_shop = has_active_shop and any(
                    o.affordable
                    or getattr(state, "first_free_available", False)
                    or (
                        effective_elixir is not None
                        and o.cost is not None
                        and int(o.cost) <= int(effective_elixir)
                    )
                    for o in obs.shop
                )
                r1_waiting_board_fill = bool(
                    has_bench_unit or auto_deploy_in_flight or has_affordable_shop
                )

            defer_r1_equip = bool(r1_time_ok and (r1_waiting_board_fill or has_active_shop))
            if not defer_r1_equip:
                # Equip available inventory item immediately (even when time_left is 1..3),
                # before rescue, scouting, or shop actions so items never sit unequipped.
                equip_action = self._equip_inventory_item(
                    obs, state, assassin_threat=assassin_threat
                )
                if equip_action is not None:
                    return equip_action

            # Before scouting the actual opponent on R2+, only allow urgent dagger re-equips
            # (e.g., moving off a lower-star unit onto a clearly higher-star carry) so we don't
            # spend 2 live actions swapping same-star dagger holders on a blind self-mirror.
            defer_same_star_dagger = bool(
                state.ruler == "dagger_duchess"
                and self.duchess_logic
                and effective_round >= 2
                and obs.time_left is not None
                and obs.time_left >= 5
                and real_board_count_now >= effective_cap
                and matchup_slot(obs, state) is not None
                and not self._placement_search_opponents(effective_round)
            )
            reequip_action = self._maybe_reequip_item(
                obs, state, urgent_dagger_only=defer_same_star_dagger
            )
            if reequip_action is not None:
                return reequip_action

            # Get the real matchup before spending time repositioning.
            # Preserve cap fills, merges and urgent equips.
            if (state.ruler == "dagger_duchess" and self.duchess_logic and effective_round >= 2
                    and obs.time_left is not None and obs.time_left >= 5
                    and real_board_count_now >= effective_cap):
                primary = self._duchess_scout(obs, state, effective_cap, effective_elixir)
                if primary is not None:
                    return primary

            # Top-Priority Emergency Frontline Carry Rescue:
            # Pull any back_carry off rows 0-1 before scouting and non-merge shop actions.
            deployed_at_cap = real_board_count_now >= effective_cap or (
                obs.team_deployed is not None and obs.team_deployed >= effective_cap
            )
            if (
                deployed_at_cap
                and (obs.time_left is None or obs.time_left >= 4)
                and not self._has_instant_affordable_merge(
                    obs, state, effective_elixir=effective_elixir
                )
            ):
                rescue_action = self._rescue_frontline_carry(
                    obs, state, assassin_threat=assassin_threat
                )
                if rescue_action is not None:
                    return rescue_action

            # Active Opponent Scouting (DEPLOY, time_left >= 16, board at cap, no instant affordable merge)
            if not (
                defer_r1_equip
                and self._equip_inventory_item(obs, state, assassin_threat=assassin_threat) is not None
            ):
                scout_action = self._maybe_scout_opponent(
                    obs,
                    state,
                    effective_cap=effective_cap,
                    effective_elixir=effective_elixir,
                )
                if scout_action is not None:
                    return scout_action

        # Priority 2: Economy, Shop & Liquidation Lookahead (DEPLOY and BATTLE)
        if planned:
            pass
        elif obs.mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE) and has_active_shop:
            p2_action = self._priority_2_shop(
                obs,
                state,
                effective_cap=effective_cap,
                effective_hp=effective_hp,
                effective_round=effective_round,
                effective_elixir=effective_elixir,
                best_subset_unit_ids=best_subset_unit_ids,
                current_best_score=best_subset_opt_score,
                current_best_rank=best_subset_rank,
                subset_ctx=subset_ctx,
                belief=belief,
            )
            if p2_action is not None:
                return p2_action
        elif obs.mode == ScreenMode.DEPLOY and self._is_bench_full(obs, state):
            sell_state = self._state_with_live_full_bench(obs, state, True)
            cleanup_action = self._proactive_bench_cleanup(
                obs,
                sell_state,
                best_subset_unit_ids,
                effective_round=effective_round,
                effective_hp=effective_hp,
                arena_mod=_effective_arena_modifier(obs, state),
                raw_state=state,
            )
            if cleanup_action is not None:
                return cleanup_action

        # Deferred Round 1 equip: once R1 shop buys/sells are finished and the 2nd unit has landed
        # on state.board (no auto-deploy mid-flight), equip onto the assembled R1 board immediately.
        if (
            obs.mode == ScreenMode.DEPLOY
            and effective_round <= 1
            and (obs.time_left is None or obs.time_left > 5)
            and not r1_waiting_board_fill
        ):
            r1_equip_action = self._equip_inventory_item(
                obs, state, assassin_threat=assassin_threat
            )
            if r1_equip_action is not None:
                return r1_equip_action

        # Fallback Emergency Frontline Carry Rescue (covers under-cap boards without affordable shop buys)
        if obs.mode == ScreenMode.DEPLOY and (
            obs.time_left is None or obs.time_left >= 4
        ):
            rescue_action = self._rescue_frontline_carry(
                obs, state, assassin_threat=assassin_threat
            )
            if rescue_action is not None:
                return rescue_action

        # Priority 3: Hex Positioning
        # - Normal positioning when time_left is None or >= 4
        # - Last-second counter-positioning at 1 <= time_left <= 3 ONLY when scouted_board_slots is non-empty
        has_scouted_opp = bool(obs.scouted_board_slots) and any(
            sr.occupied
            and (_normalize_id(sr.troop_id) in TROOPS or _is_board_modifier(sr.troop_id))
            for sr in obs.scouted_board_slots.values()
        )
        if obs.mode == ScreenMode.DEPLOY and (
            obs.time_left is None
            or obs.time_left >= 4
            or (1 <= obs.time_left <= 3 and has_scouted_opp)
        ):
            p3_action = self._priority_3_equip_and_position(
                obs,
                state,
                assassin_threat=assassin_threat,
                counter_pos_only=(obs.time_left is not None and obs.time_left <= 3),
            )
            if p3_action is not None:
                return p3_action

        return BotAction(kind=ActionKind.WAIT, reason="No beneficial action needed")

    def _planned_turn(
        self, obs: ScreenObservation, state: MatchShadowState, cap: int
    ) -> tuple[bool, BotAction | None]:
        """Purchases, funding sales and the fielded team chosen by the match planner.

        (False, None) leaves the turn to the shop rules; (True, None) means the planner is done."""
        import mt_planner
        from mt_actions import EMERGENCY_HIGH_STAR_SALE

        planner = mt_planner.load()
        if planner is None:
            return False, None
        look = None
        if self.lookahead:
            import mt_lookahead
            look = mt_lookahead.engine(planner)
        decision = planner.decide(obs, state, cap, _effective_arena_modifier(obs, state), self.blocked_sales, look,
                                  self.wide_sales)
        self.last_plan = {"slot": decision.slot, "value": round(decision.value, 4),
                          "stop": round(decision.stop_value, 4), "names": decision.names, "look": decision.look}
        if decision.slot is None:
            return True, self._planned_deploy(planner, obs, state, cap)
        why = f"Planner {decision.value:+.3f} over {decision.stop_value:+.3f}: {decision.names[0]}"
        if decision.look:
            why += f" (played on {decision.look['samples']}x {decision.look['value']:+.3f}" + (
                f" instead of {decision.look['instead']})" if decision.look["instead"] else ")")
        if not decision.sales:
            return True, BotAction(ActionKind.BUY_SHOP, why, shop_slot=decision.slot)
        sale = min(decision.sales, key=lambda x: (x.bench_slot is None, x.item is not None))
        name = planner.names[sale.troop]
        if sale.item:
            return True, BotAction(ActionKind.UNEQUIP_ITEM, f"{why}, take {sale.item} off {name} to sell it",
                                   source_hex=sale.hex)
        prefix = f"{EMERGENCY_HIGH_STAR_SALE}: " if sale.level >= 2 else ""
        if sale.bench_slot is None:
            return True, BotAction(ActionKind.SELL_BENCH, f"{prefix}{why}, sell fielded {name}", source_hex=sale.hex)
        return True, BotAction(ActionKind.SELL_BENCH, f"{prefix}{why}, sell {name}", bench_slot=sale.bench_slot)

    def _planned_deploy(
        self, planner: Any, obs: ScreenObservation, state: MatchShadowState, cap: int
    ) -> BotAction | None:
        """Bring the planner's team onto the board, one drag per decision."""
        roster, where, seen = planner.read(obs, state, cap)
        team = planner.team(roster, seen["cap"])[1]
        want = {(t, roster[t].bit_length() - 1) for t in team}
        board = {k for k, (_, slot, _) in where.items() if slot is None}
        missing = sorted(want - board, key=lambda k: -planner.unit[k])
        if not missing:
            return None
        left = obs.time_left
        room = len(board) + seen["opaque_board"] < cap and not (obs.team_deployed is not None and obs.team_deployed >= cap)
        unit, slot, _ = where[missing[0]]
        ideal = self._optimal_board_assignment(
            [where[k][0] for k in want], assassin_threat=self._has_assassin_threat(state))
        if room:
            taken = set(state.board)
            goal = next((h for h, u in ideal.items() if u is unit and h not in taken), None)
            if goal is None:
                front = get_troop(unit.troop_id).position_role in ("front_tank", "front_bruiser")
                goal = next((HexCoord(r, c) for r in ((0, 1, 2, 3) if front else (3, 2, 1, 0))
                             for c in (2, 1, 3, 0, 4) if HexCoord(r, c) not in taken), None)
            if goal is None:
                return None
            return BotAction(ActionKind.BENCH_TO_BOARD, f"Planner team: field {unit.troop_id}",
                             bench_slot=slot, target_hex=goal)
        spare = board - want
        if self.reshuffles_frozen or not spare or (left is not None and left < 3):
            return None
        if planner.strength(want) - planner.strength(board) < PLANNER_SWAP_GAIN:
            return None
        front = planner.front[missing[0][0]]
        out = min(spare, key=lambda k: (planner.front[k[0]] != front, planner.unit[k]))
        return BotAction(ActionKind.BENCH_TO_BOARD,
                         f"Planner team: {unit.troop_id} for {planner.names[out[0]]}",
                         bench_slot=slot, target_hex=where[out][2])

    @staticmethod
    def _is_bench_full(obs: ScreenObservation | None, state: MatchShadowState) -> bool:
        return (
            all(slot is not None for slot in state.bench)
            or bool(getattr(obs, "bench_full_banner", False))
            or (
                obs is not None
                and len(obs.bench_slots) == BENCH_SIZE
                and all(s.occupied for s in obs.bench_slots)
            )
        )

    @staticmethod
    def _state_with_live_full_bench(
        obs: ScreenObservation | None,
        state: MatchShadowState,
        bench_full: bool,
    ) -> MatchShadowState:
        if not bench_full or all(slot is not None for slot in state.bench):
            return state
        banner_up = bool(getattr(obs, "bench_full_banner", False))
        eff_bench = list(state.bench)
        changed = False
        for idx in range(min(BENCH_SIZE, len(eff_bench))):
            if eff_bench[idx] is not None:
                continue
            sr = (
                obs.bench_slots[idx]
                if (obs is not None and idx < len(obs.bench_slots))
                else None
            )
            if (sr is not None and sr.occupied) or banner_up:
                raw_tid = _normalize_id(sr.troop_id) if sr is not None else ""
                syn_tid = raw_tid if raw_tid in TROOPS else "unknown"
                syn_stars = (
                    int(sr.stars)
                    if (
                        sr is not None
                        and sr.stars is not None
                        and 1 <= sr.stars <= 4
                    )
                    else 1
                )
                eff_bench[idx] = OwnedUnit(syn_tid, syn_stars)
                changed = True
        if not changed:
            return state
        return replace(state, bench=eff_bench)

    def _has_direct_no_sell_affordable_merge(
        self,
        obs: ScreenObservation,
        state: MatchShadowState,
        *,
        effective_elixir: int | None,
    ) -> bool:
        """True if at least one shop offer is an immediately affordable merge requiring zero bench sells."""
        effective_elixir_for_afford = None if obs.elixir is None else effective_elixir
        arena_mod = _effective_arena_modifier(obs, state)
        is_first_free = arena_mod == "first_free" and bool(
            getattr(state, "first_free_available", False)
        )
        is_first_choice = arena_mod == "first_choice" and bool(
            getattr(state, "first_choice_available", False)
        )
        buy_stars = 2 if is_first_choice else 1
        bench_is_full = self._is_bench_full(obs, state)
        for o in obs.shop:
            if not (o.troop_id is not None or o.cost is not None or o.affordable):
                continue
            if bench_is_full:
                if not self._can_buy_into_full_bench(o, state, obs, buy_stars=buy_stars):
                    continue
            elif not self._will_offer_merge(o, state, buy_stars=buy_stars, obs=obs):
                continue
            if self._can_afford(
                o,
                effective_elixir_for_afford,
                arena_mod=arena_mod,
                first_free_available=is_first_free,
            ):
                return True
        return False

    def _compute_2ply_roll_ev(
        self,
        sim_state: MatchShadowState | None,
        *,
        post_elixir: int,
        pool_maps: tuple[dict[str, int], dict[str, int], dict[str, int]],
        is_spirit_empress: bool,
        empress_quest_rush: bool,
        extra_bench_unit: OwnedUnit | None = None,
    ) -> float:
        """2-Ply Shop Expectimax: expected value of next 3-card shop refresh given post-buy pool & elixir."""
        if sim_state is None or self.tuning.expectimax_2ply_weight <= 1e-6 or post_elixir < 1:
            return 0.0
        _, _, opp_taken_map = pool_maps

        # Count post-buy copies & star masks per troop + disposable bench refund for Ply 2 affordability
        star_masks: dict[str, int] = {}
        board_tids: set[str] = set()
        owned_post: dict[str, int] = {}
        fodder_refund = 0
        for u_b in sim_state.board.values():
            if _is_board_modifier(u_b.troop_id):
                continue
            t = _normalize_id(u_b.troop_id)
            if t in TROOPS:
                st = _clamp_stars(u_b.stars)
                board_tids.add(t)
                star_masks[t] = star_masks.get(t, 0) | (1 << st)
                owned_post[t] = owned_post.get(t, 0) + (1 << (st - 1))
        bench_iter: list[OwnedUnit | None] = list(sim_state.bench)
        if extra_bench_unit is not None:
            bench_iter.append(extra_bench_unit)
        for u_s in bench_iter:
            if u_s is None or _is_board_modifier(u_s.troop_id):
                continue
            t = _normalize_id(u_s.troop_id)
            if t in TROOPS:
                st = _clamp_stars(u_s.stars)
                star_masks[t] = star_masks.get(t, 0) | (1 << st)
                owned_post[t] = owned_post.get(t, 0) + (1 << (st - 1))
                if st == 1 and t not in board_tids:
                    fodder_refund += sell_refund(t, 1)
                elif is_spirit_empress and st == 2 and t not in board_tids and u_s.item_id is None:
                    fodder_refund += sell_refund(t, 2)

        buying_power = post_elixir + fodder_refund
        if buying_power < 2:
            return 0.0

        total_rem_pool = 0
        rem_by_tid: dict[str, int] = {}
        for t, spec in TROOPS.items():
            if spec.quest_unlock and t not in sim_state.unlocked_quest_troops and t not in owned_post:
                continue
            t_cap = pool_capacity_for_troop(t)
            rem = max(0, t_cap - owned_post.get(t, 0) - opp_taken_map.get(t, 0))
            if rem > 0:
                rem_by_tid[t] = rem
                total_rem_pool += rem
        if total_rem_pool <= 0:
            return 0.0

        inv_total = 1.0 / float(total_rem_pool)
        # Real shops: 3 distinct troops, uniform over troops with a copy left (recordings).
        p_uniform = min(1.0, 3.0 / max(1, len(rem_by_tid)))
        ev_ply2 = 0.0
        for t, mask in star_masks.items():
            # Needs an active 1-star copy on board/bench to immediately merge on a 1* shop draw!
            if not (mask & (1 << 1)) or (mask & (1 << 4)):
                continue
            rem = rem_by_tid.get(t, 0)
            if rem <= 0:
                continue
            c = TROOPS[t].cost
            if buying_power < c:
                continue
            # Probability >= 1 copy of troop t appears across the 3 refreshed shop slots
            if getattr(self, "uniform_shop", UNIFORM_TROOP_SHOP):
                p_hit = p_uniform
            else:
                miss_one = max(0.0, 1.0 - float(rem) * inv_total)
                p_hit = 1.0 - (miss_one * miss_one * miss_one)
            if (mask & (1 << 2)) and (mask & (1 << 3)):
                payoff = 36.0  # Cascades 1*+1* -> 2*+2* -> 3*+3* -> 4*!
            elif mask & (1 << 2):
                payoff = 24.0  # Cascades 1*+1* -> 2*+2* -> 3*!
            elif t in board_tids:
                payoff = 12.0  # Direct 2* upgrade on board
            elif is_spirit_empress and empress_quest_rush and c <= 3:
                payoff = 8.5   # Cheap pair completion + free Empress merge elixir!
            else:
                payoff = 5.0
            ev_ply2 += p_hit * payoff

        return ev_ply2 * self.tuning.expectimax_2ply_weight

    def _has_instant_affordable_merge(
        self,
        obs: ScreenObservation,
        state: MatchShadowState,
        *,
        effective_elixir: int | None,
    ) -> bool:
        effective_elixir_for_afford = None if obs.elixir is None else effective_elixir
        arena_mod = _effective_arena_modifier(obs, state)
        is_first_free = arena_mod == "first_free" and bool(
            getattr(state, "first_free_available", False)
        )
        is_first_choice = arena_mod == "first_choice" and bool(
            getattr(state, "first_choice_available", False)
        )
        buy_stars = 2 if is_first_choice else 1
        max_bench_refund = 0
        if obs.mode == ScreenMode.DEPLOY and effective_elixir_for_afford is not None:
            max_bench_refund = sum(
                sell_refund(_normalize_id(u.troop_id), _clamp_stars(u.stars))
                for idx, u in enumerate(state.bench)
                if u is not None
                and not _is_board_modifier(u.troop_id)
                and not self._blocked_sale(idx, state, obs, u)
                and not (_clamp_stars(u.stars) >= 2 and get_troop(u.troop_id).cost >= 4)
            )
        bench_is_full = self._is_bench_full(obs, state)
        for o in obs.shop:
            if not (o.troop_id is not None or o.cost is not None or o.affordable):
                continue
            if bench_is_full:
                if not self._can_buy_into_full_bench(o, state, obs, buy_stars=buy_stars):
                    continue
            elif not self._will_offer_merge(o, state, buy_stars=buy_stars, obs=obs):
                continue
            if self._can_afford(
                o,
                effective_elixir_for_afford,
                arena_mod=arena_mod,
                first_free_available=is_first_free,
            ):
                return True
            if (
                obs.mode == ScreenMode.DEPLOY
                and effective_elixir_for_afford is not None
                and o.cost is not None
                and max_bench_refund > 0
            ):
                protected = self._protected_merge_bench_slots(o, state, obs, True)
                avail_refund = sum(
                    sell_refund(_normalize_id(u.troop_id), _clamp_stars(u.stars))
                    for idx, u in enumerate(state.bench)
                    if u is not None
                    and idx not in protected
                    and not _is_board_modifier(u.troop_id)
                    and not self._blocked_sale(idx, state, obs, u)
                    and not (_clamp_stars(u.stars) >= 2 and get_troop(u.troop_id).cost >= 4)
                )
                if effective_elixir_for_afford + avail_refund >= o.cost:
                    return True
        return False

    def _rescue_frontline_carry(
        self,
        obs: ScreenObservation | None,
        state: MatchShadowState,
        *,
        assassin_threat: bool | None = None,
    ) -> BotAction | None:
        if self.formation_by_hand == int((obs.round_number if obs else 0) or state.round_number or 0):
            return None     # It comes before the purchases: a move that may not be made would stop them.
        if assassin_threat is None:
            assassin_threat = self._has_assassin_threat(state)
        special_tiles = _effective_special_tiles(obs, state)

        # Resolve effective board occupancy & troop identities (state.board first, fallback to obs.board_slots)
        eff_units: dict[HexCoord, tuple[str, int, str | None, bool]] = {}
        for coord, u in state.board.items():
            st_tid = _normalize_id(u.troop_id)
            obs_sr = obs.board_slots.get(coord) if (obs is not None and obs.board_slots) else None
            obs_occ = bool(obs_sr is not None and obs_sr.occupied)
            obs_tid = _normalize_id(obs_sr.troop_id) if obs_occ else ""
            if _is_board_modifier(st_tid) or (
                st_tid in ("", "unknown") and _is_board_modifier(obs_tid)
            ):
                eff_units[coord] = (
                    st_tid if _is_board_modifier(st_tid) else obs_tid,
                    1,
                    None,
                    True,
                )
                continue
            eff_tid = st_tid if st_tid in TROOPS else (obs_tid if obs_tid in TROOPS else "unknown")
            obs_st = (
                int(obs_sr.stars)
                if (
                    obs_occ
                    and obs_sr is not None
                    and obs_sr.stars is not None
                    and 1 <= obs_sr.stars <= 4
                )
                else 1
            )
            eff_stars = max(_clamp_stars(u.stars), obs_st)
            eff_units[coord] = (eff_tid, eff_stars, u.item_id, False)

        if obs is not None and obs.board_slots:
            for coord, sr in obs.board_slots.items():
                if not sr.occupied or coord in eff_units:
                    continue
                obs_tid = _normalize_id(sr.troop_id)
                if _is_board_modifier(obs_tid):
                    eff_units[coord] = (obs_tid, 1, None, True)
                    continue
                obs_st = int(sr.stars) if (sr.stars is not None and 1 <= sr.stars <= 4) else 1
                eff_units[coord] = (
                    obs_tid if obs_tid in TROOPS else "unknown",
                    obs_st,
                    None,
                    False,
                )

        if not eff_units:
            return None

        assassin_trait_count = 0
        seen_ass_troops: set[str] = set()
        for tid, _, iid, is_mod in eff_units.values():
            if is_mod:
                continue
            has_a = tid in TROOPS and "assassin" in TROOPS[tid].traits
            if tid in TROOPS and tid not in seen_ass_troops:
                seen_ass_troops.add(tid)
                if has_a:
                    assassin_trait_count += 1
            if iid and get_item(iid).granted_trait == "assassin" and not has_a:
                assassin_trait_count += 1
        assassins_active = assassin_trait_count >= 2

        frontline_carries: list[tuple[HexCoord, str, int, str | None]] = []
        for coord, (tid, st, iid, is_mod) in eff_units.items():
            if is_mod or coord.row > 1 or tid not in TROOPS:
                continue
            if _unit_pos_group(tid, iid, assassins_active=assassins_active) in (
                PG_LINE_CARRY,
                PG_MAIN_CARRY,
            ):
                frontline_carries.append((coord, tid, st, iid))

        if not frontline_carries:
            return None

        empty_back = [h for h in ALL_HEXES if h.row >= 2 and h not in eff_units]
        non_carry_back = [
            c
            for c, (tid, _, iid, is_mod) in eff_units.items()
            if c.row >= 2
            and not is_mod
            and _unit_pos_group(tid, iid, assassins_active=assassins_active)
            not in (PG_LINE_CARRY, PG_MAIN_CARRY)
        ]
        if not empty_back and not non_carry_back:
            return None

        front_melee_count = sum(
            1
            for c, (tid, _, iid, is_mod) in eff_units.items()
            if c.row <= 1
            and not is_mod
            and _unit_pos_group(tid, iid, assassins_active=assassins_active)
            in (PG_MAIN_TANK, PG_FRONT_BRUISER)
        )
        corner_hexes = (HexCoord(3, 0), HexCoord(3, 4))
        back_corner_melee_count = sum(
            1
            for c, (tid, _, iid, is_mod) in eff_units.items()
            if c in corner_hexes
            and (
                (is_mod and tid == "trait_dummy")
                or (
                    not is_mod
                    and _unit_pos_group(tid, iid, assassins_active=assassins_active)
                    in (PG_MAIN_TANK, PG_FRONT_BRUISER)
                )
            )
        )

        opp_assassin_cols: set[int] = set()
        if state.ruler == "dagger_duchess":
            if obs and obs.scouted_opponent_slot == matchup_slot(obs, state) and obs.scouted_opponent_slot is not None:
                from mt_position import incoming
                opp_assassin_cols = {col for col, _ in incoming(obs)}
        elif obs is not None and getattr(obs, "scouted_board_slots", None):
            for o_coord, sr in obs.scouted_board_slots.items():
                if sr.occupied:
                    o_tid = _normalize_id(sr.troop_id)
                    if o_tid in TROOPS and TROOPS[o_tid].role_trait == "assassin":
                        opp_assassin_cols.add(o_coord.col)

        eff_board_owned: dict[HexCoord, OwnedUnit] = {
            c: OwnedUnit(tid, st, iid) for c, (tid, st, iid, _) in eff_units.items()
        }

        frontline_carries.sort(
            key=lambda item: (
                item[0].row,
                -item[2],
                -TROOPS[item[1]].base_power,
                item[0],
            )
        )

        has_safe_back_hex = any(
            _normalize_id(special_tiles.get(h)) not in ("jump", "cursed") for h in empty_back
        ) or any(
            _normalize_id(special_tiles.get(c)) not in ("jump", "cursed") for c in non_carry_back
        )

        for src_coord, src_tid, _, _ in frontline_carries:
            src_tile = _normalize_id(special_tiles.get(src_coord))
            if src_tile == "invisibility" and not has_safe_back_hex:
                continue

            # Priority 1: Swap directly with a melee front_tank / front_bruiser / flank_assassin sitting on row >= 2
            best_melee_dst: HexCoord | None = None
            best_melee_tid = ""
            best_melee_rank: tuple[int, float, float, int] = (-1, -1e9, -1e9, -1)
            for dst_coord in non_carry_back:
                dst_tid, dst_st, dst_iid, _ = eff_units[dst_coord]
                dst_pg = _unit_pos_group(dst_tid, dst_iid, assassins_active=assassins_active)
                if dst_pg not in (PG_MAIN_TANK, PG_FRONT_BRUISER, PG_FLANK_ASSASSIN):
                    continue
                is_sole_corner_bait = (
                    assassin_threat
                    and dst_pg in (PG_MAIN_TANK, PG_FRONT_BRUISER)
                    and dst_coord in corner_hexes
                    and front_melee_count >= 1
                    and back_corner_melee_count == 1
                )
                if is_sole_corner_bait:
                    continue
                dst_tile = _normalize_id(special_tiles.get(dst_coord))
                if dst_tile in ("jump", "cursed") and has_safe_back_hex:
                    continue
                sim_b = dict(eff_board_owned)
                sim_b[src_coord], sim_b[dst_coord] = sim_b[dst_coord], sim_b[src_coord]
                ev = self.evaluate_board(
                    sim_b,
                    ruler=state.ruler,
                    assassin_threat=assassin_threat,
                    special_tiles=special_tiles,
                )
                col_pen = -3.0 if dst_coord.col in opp_assassin_cols else 0.0
                dst_pow = unit_power(dst_tid, dst_st)
                is_true_front = 1 if dst_pg in (PG_MAIN_TANK, PG_FRONT_BRUISER) else 0
                rk = (is_true_front, round(ev + col_pen, 6), dst_pow, dst_coord.row)
                if rk > best_melee_rank:
                    best_melee_rank = rk
                    best_melee_dst = dst_coord
                    best_melee_tid = dst_tid

            if best_melee_dst is not None:
                return BotAction(
                    kind=ActionKind.MOVE_ON_BOARD,
                    source_hex=src_coord,
                    target_hex=best_melee_dst,
                    reason=(
                        f"Emergency frontline carry rescue: swapping {src_tid} "
                        f"({src_coord.row},{src_coord.col}) with {best_melee_tid} "
                        f"({best_melee_dst.row},{best_melee_dst.col})"
                    ),
                )

            # Priority 2: Move to the best empty backline hex row >= 2
            safe_empty_back = [
                h
                for h in empty_back
                if _normalize_id(special_tiles.get(h)) not in ("jump", "cursed")
            ]
            cand_empty = safe_empty_back if safe_empty_back else empty_back
            if cand_empty:
                best_empty_dst: HexCoord | None = None
                best_empty_rank: tuple[float, int, int] = (-1e9, -1, -99)
                for dst_coord in cand_empty:
                    sim_b = dict(eff_board_owned)
                    sim_b[dst_coord] = sim_b.pop(src_coord)
                    ev = self.evaluate_board(
                        sim_b,
                        ruler=state.ruler,
                        assassin_threat=assassin_threat,
                        special_tiles=special_tiles,
                    )
                    col_pen = -3.0 if dst_coord.col in opp_assassin_cols else 0.0
                    rk_e = (round(ev + col_pen, 6), dst_coord.row, -abs(dst_coord.col - 2))
                    if rk_e > best_empty_rank:
                        best_empty_rank = rk_e
                        best_empty_dst = dst_coord
                if best_empty_dst is not None:
                    return BotAction(
                        kind=ActionKind.MOVE_ON_BOARD,
                        source_hex=src_coord,
                        target_hex=best_empty_dst,
                        reason=(
                            f"Emergency frontline carry rescue: moving {src_tid} "
                            f"({src_coord.row},{src_coord.col})->({best_empty_dst.row},{best_empty_dst.col})"
                        ),
                    )

            # Fallback if all 10 backline hexes are occupied by non-carry units (e.g. flank_assassin)
            safe_other_back = [
                c
                for c in non_carry_back
                if _normalize_id(special_tiles.get(c)) not in ("jump", "cursed")
            ]
            cand_other = safe_other_back if safe_other_back else non_carry_back
            if cand_other:
                best_other_dst: HexCoord | None = None
                best_other_ev = -1e9
                for dst_coord in cand_other:
                    sim_b = dict(eff_board_owned)
                    sim_b[src_coord], sim_b[dst_coord] = sim_b[dst_coord], sim_b[src_coord]
                    ev = self.evaluate_board(
                        sim_b,
                        ruler=state.ruler,
                        assassin_threat=assassin_threat,
                        special_tiles=special_tiles,
                    )
                    if ev > best_other_ev:
                        best_other_ev = ev
                        best_other_dst = dst_coord
                if best_other_dst is not None:
                    return BotAction(
                        kind=ActionKind.MOVE_ON_BOARD,
                        source_hex=src_coord,
                        target_hex=best_other_dst,
                        reason=(
                            f"Emergency frontline carry rescue: swapping {src_tid} "
                            f"({src_coord.row},{src_coord.col})->({best_other_dst.row},{best_other_dst.col})"
                        ),
                    )

        return None

    def _has_urgent_affordable_shop_buy(
        self,
        obs: ScreenObservation,
        state: MatchShadowState,
        *,
        effective_elixir: int | None,
    ) -> bool:
        """Return True if high-elixir shopping has an urgent >=2* pair, frontline, or meta-core buy."""
        if effective_elixir is None or effective_elixir < 3:
            return False
        if self._is_bench_full(obs, state):
            return False
        arena_mod = _effective_arena_modifier(obs, state)
        is_first_free = arena_mod == "first_free" and bool(
            getattr(state, "first_free_available", False)
        )
        board_real = [u for u in state.board.values() if not _is_board_modifier(u.troop_id)]
        board_troops = {
            _normalize_id(u.troop_id)
            for u in board_real
            if _normalize_id(u.troop_id) in TROOPS
        }
        board_2plus = {
            _normalize_id(u.troop_id)
            for u in board_real
            if _normalize_id(u.troop_id) in TROOPS and 2 <= _clamp_stars(u.stars) < 4
        }
        has_front = any(
            get_troop(u.troop_id).position_role in ("front_tank", "front_bruiser")
            for u in board_real
        )
        ranked = self.score_meta_archetypes(state, obs=obs)
        top_arch = ranked[0][0] if ranked else None
        top_fit = ranked[0][1] if ranked else 0.0
        committed_cores = (
            set(top_arch.core_troops) if (top_arch is not None and top_fit >= 22.0) else set()
        )
        for offer in obs.shop:
            norm_id = _normalize_id(offer.troop_id)
            if norm_id not in TROOPS:
                continue
            if self._has_max_star_copy(norm_id, state, obs):
                continue
            if not self._can_afford(
                offer,
                effective_elixir,
                arena_mod=arena_mod,
                first_free_available=is_first_free,
            ):
                continue
            if norm_id in board_2plus:
                return True
            if (
                not has_front
                and board_real
                and TROOPS[norm_id].position_role in ("front_tank", "front_bruiser")
            ):
                return True
            if norm_id in committed_cores and norm_id not in board_troops:
                return True
        return False

    # Deploy seconds left at which the Duchess re-scouts the opponent (recordings: at 8 s the
    # battle board still differs from the refreshed scout in 48% of rounds, misread floor ~24%).
    SCOUT_REFRESH_LEFT = int(os.environ.get("MT_SCOUT_REFRESH_LEFT", "8"))

    def _duchess_scout(self, obs, state, cap, elixir):
        # Spending a peek on a different seat never satisfies this request.
        slot = matchup_slot(obs, state)
        late = self.SCOUT_REFRESH_LEFT
        if slot is None or obs.time_left is None or obs.time_left < min(5, late - 2):
            return None
        if obs.team_deployed is not None and obs.team_deployed < cap:
            return None
        if obs.team_deployed is None and sum(not _is_board_modifier(u.troop_id)
                                              for u in state.board.values()) < cap:
            return None
        rnd = obs.round_number or state.round_number
        key = (rnd, slot)
        if self._scout_misses.get(key, 0) >= 2:
            return None
        target_opp = next((o for o in obs.opponents if not o.is_self and o.slot == slot), None)
        is_dead_ghost = bool(target_opp is not None and (not target_opp.alive or target_opp.hp == 0))
        if is_dead_ghost and (
            slot in state.scouted_slots_this_round
            or obs.scout_age is not None
            or (slot in self._scouts_by_slot and self._scouts_by_slot[slot][0] == rnd)
            or slot in self._dead_ghost_scouts
        ):
            # Dead ghost boards are immutable — never double-scout or late-refresh them!
            return None
        first = slot not in state.scouted_slots_this_round and obs.scout_age is None
        incomplete = any(s.occupied and s.troop_id in (None, "unknown")
                         for s in obs.scouted_board_slots.values())
        urgent = self.late_game and rnd >= 5 and (incomplete or state.player_hp <= 3)
        early = rnd <= 2 and not first and not is_dead_ghost
        missing = sum(s.occupied and not _is_board_modifier(s.troop_id or "")
                      for s in obs.scouted_board_slots.values()) < min(6, rnd + 1)
        min_age = 3 if early and (missing or incomplete) else (5 if urgent or early else 8)
        refresh = ((rnd >= 3 or early) and obs.time_left <= late and key not in self._late_scouts
                   and (obs.scout_age is None or obs.scout_age >= min_age))
        if not (first or refresh) or self._has_instant_affordable_merge(obs, state, effective_elixir=elixir):
            return None
        if obs.time_left <= late:
            self._late_scouts.add(key)
        self._formation_searched.discard(key)
        self._formation_locked.pop(key, None)
        return BotAction(ActionKind.SCOUT_OPPONENT,
                         "Scout next opponent" if first else "Refresh opponent before combat",
                         opponent_slot=slot)

    def _maybe_scout_opponent(
        self,
        obs: ScreenObservation,
        state: MatchShadowState,
        *,
        effective_cap: int,
        effective_elixir: int | None,
    ) -> BotAction | None:
        if obs.mode != ScreenMode.DEPLOY:
            return None
        if state.ruler == "dagger_duchess" and self.duchess_logic:
            return self._duchess_scout(obs, state, effective_cap, effective_elixir)
        if obs.time_left is None or obs.time_left < 16:
            return None
        if not obs.opponents or len(state.scouted_slots_this_round) >= 2:
            return None

        effective_round = (
            obs.round_number if obs.round_number is not None else state.round_number
        )
        if effective_round < self._last_secondary_scout_round or (
            effective_round <= 1 and not state.scouted_slots_this_round
        ):
            self._last_secondary_scout_round = -99

        real_board_count = sum(
            1 for u in state.board.values() if not _is_board_modifier(u.troop_id)
        )
        deployed_count = (
            max(real_board_count, obs.team_deployed)
            if obs.team_deployed is not None
            else real_board_count
        )
        if deployed_count < effective_cap:
            return None

        if self._has_instant_affordable_merge(
            obs, state, effective_elixir=effective_elixir
        ):
            return None

        is_1v1, _ = self._is_1v1_endgame_state(
            state, obs, getattr(self, "_belief_tracker", None)
        )
        already_scouted = len(state.scouted_slots_this_round)

        # In 1v1 finals, ALWAYS flash-peek the sole surviving finalist once per round
        # before non-merge shopping so we know their 2*/3* star-block targets!
        if not (is_1v1 and already_scouted == 0):
            if self._has_urgent_affordable_shop_buy(
                obs, state, effective_elixir=effective_elixir
            ):
                return None

        candidates = [
            opp
            for opp in obs.opponents
            if not opp.is_self
            and opp.alive
            and 0 <= opp.slot < OPPONENT_BAR_SIZE
            and opp.slot not in state.scouted_slots_this_round
            and self._scout_misses.get((effective_round, opp.slot), 0) < 2
        ]
        if not candidates:
            return None

        next_opp_candidates = [opp for opp in candidates if opp.is_next_opponent]
        is_secondary_scout = False

        if next_opp_candidates:
            pool = next_opp_candidates
        elif is_1v1 and already_scouted == 0:
            pool = candidates
        else:
            # Top-1 discipline: default cap is 1 scout (next_opponent) per round.
            # Only peek a 2nd (or fallback non-next) un-scouted opponent episodically
            # every 2+ rounds once shopping is done (effective_elixir <= 2)!
            if effective_elixir is None or effective_elixir > 2:
                return None
            if already_scouted >= 1 and effective_round < 2:
                return None
            if effective_round - self._last_secondary_scout_round < 2:
                return None
            unscouted = [
                opp for opp in candidates if opp.slot not in state.opponent_traits_seen
            ]
            if not unscouted:
                return None
            pool = unscouted
            is_secondary_scout = True

        target = min(
            pool,
            key=lambda opp: (
                0 if opp.is_next_opponent else 1,
                0 if opp.slot not in state.opponent_traits_seen else 1,
                opp.hp if opp.hp is not None else 99,
                opp.slot,
            ),
        )
        if is_secondary_scout:
            self._last_secondary_scout_round = effective_round
        tag = "next opponent" if target.is_next_opponent else "opponent"
        return BotAction(
            kind=ActionKind.SCOUT_OPPONENT,
            opponent_slot=target.slot,
            reason=f"Scouting {tag} in slot {target.slot} for assassins and pool",
        )

    def _choose_quest(self, obs: ScreenObservation, state: MatchShadowState) -> BotAction:
        options = obs.quest_options
        waits = getattr(self, "_unknown_quest_waits", 0)
        can_wait_fade = obs.time_left is None or obs.time_left >= 5
        can_wait_all_unknown = obs.time_left is None or obs.time_left >= 1
        max_all_unknown_waits = 1 if obs.time_left == 1 else 2

        if not options:
            if (can_wait_fade and waits < 2) or (
                can_wait_all_unknown and waits < max_all_unknown_waits
            ):
                self._unknown_quest_waits = waits + 1
                return BotAction(
                    kind=ActionKind.WAIT,
                    reason="Waiting for quest modal fade-in",
                )
            return BotAction(
                kind=ActionKind.CHOOSE_QUEST,
                quest_index=0,
                reason="Quest modal open without parsed options; defaulting to option 0",
            )

        resolved_specs = [
            get_quest_reward(opt.reward_id, raw_label=opt.raw_label)
            for opt in options
        ]
        all_unknown = all(q.reward_id == "unknown_quest" for q in resolved_specs)

        if obs.quest_fading_in and (
            (can_wait_fade and waits < 8)
            or (all_unknown and can_wait_all_unknown and waits < max_all_unknown_waits)
        ):
            self._unknown_quest_waits = waits + 1
            return BotAction(
                kind=ActionKind.WAIT,
                reason="Waiting for quest modal fade-in",
            )

        if all_unknown:
            if (can_wait_fade and waits < 2) or (
                can_wait_all_unknown and waits < max_all_unknown_waits
            ):
                self._unknown_quest_waits = waits + 1
                return BotAction(
                    kind=ActionKind.WAIT,
                    reason="Waiting for quest modal fade-in",
                )
            return BotAction(
                kind=ActionKind.CHOOSE_QUEST,
                quest_index=0,
                reason="Persistent unknown quest options; defaulting to option 0",
            )

        if can_wait_fade and waits < 2 and any(
            q.reward_id == "unknown_quest" and float(opt.confidence) < 0.45
            for opt, q in zip(options, resolved_specs)
        ):
            self._unknown_quest_waits = waits + 1
            return BotAction(
                kind=ActionKind.WAIT,
                reason="Waiting for quest modal fade-in",
            )

        self._unknown_quest_waits = 0

        if self.planner_quests and self.purchase_planner and state.ruler == "dagger_duchess":
            import mt_planner

            planner = mt_planner.load()
            worth = planner and planner.reward_values(obs, state, max(1, state.team_cap), resolved_specs)
            if worth:
                pick = max(range(len(worth)), key=worth.__getitem__)
                return BotAction(ActionKind.CHOOSE_QUEST, quest_index=options[pick].index,
                                 reason="Planner quest " + ", ".join(
                                     f"{q.reward_id} {v:+.3f}" for q, v in zip(resolved_specs, worth)))

        effective_hp = obs.player_hp if obs.player_hp is not None else state.player_hp
        effective_round = obs.round_number if obs.round_number is not None else state.round_number
        assassin_threat = self._has_assassin_threat(state)
        current_board_score = self.evaluate_board(
            state.board, ruler=state.ruler, assassin_threat=assassin_threat
        )

        all_owned: list[OwnedUnit] = [
            u for u in state.board.values() if not _is_board_modifier(u.troop_id)
        ] + [
            u for u in state.bench if u is not None and not _is_board_modifier(u.troop_id)
        ]
        owned_trait_counts: Counter[str] = Counter()
        seen_owned_troops: set[str] = set()
        owned_troop_counts: Counter[str] = Counter()
        for u in all_owned:
            spec = get_troop(u.troop_id)
            if spec.troop_id != "unknown":
                owned_troop_counts[spec.troop_id] += 1
                if spec.troop_id not in seen_owned_troops:
                    seen_owned_troops.add(spec.troop_id)
                    for t in spec.traits:
                        owned_trait_counts[t] += 1
            if u.item_id:
                item = get_item(u.item_id)
                if item.kind == "emblem" and item.granted_trait and item.granted_trait not in spec.traits:
                    owned_trait_counts[item.granted_trait] += 1

        pair_count = sum(1 for c in owned_troop_counts.values() if c >= 2)
        real_board_units = [u for u in state.board.values() if not _is_board_modifier(u.troop_id)]
        owned_copies_map, max_stars_map, opp_taken_map = self._compute_pool_maps(state)
        ranked_meta = self.score_meta_archetypes(state, obs=obs)
        top_meta_arch = ranked_meta[0][0] if ranked_meta else None
        top_meta_fit = ranked_meta[0][1] if ranked_meta else 0.0
        meta_commit = min(1.0, max(0.0, (top_meta_fit - 16.0) / 24.0))

        is_spirit_empress = _normalize_id(state.ruler) == "spirit_empress"

        # A quest can appear during combat. Its displayed battle clock is not
        # necessarily a deployment deadline. Only use the clock with a deploy badge.
        if (self.late_game and state.ruler == "dagger_duchess" and effective_round >= 5
                and any(q.reward_id == "team_size" for q in resolved_specs)):
            cap = max(state.team_cap, obs.team_cap or 0)
            ready = [u for u in all_owned if _normalize_id(u.troop_id) in TROOPS]
            spare = len(ready) > cap
            developed = spare and any(
                u and u.stars >= 2 and _normalize_id(u.troop_id) in TROOPS for u in state.bench
            )
            short_clock = obs.team_deployed is not None and obs.time_left is not None and obs.time_left <= 4
            can_buy = (not short_clock and
                       (state.first_free_available or (obs.elixir is not None and obs.elixir >= 2)))
            for opt, q in zip(options, resolved_specs):
                if q.category != "recruit" or q.granted_stars != 3 or opt.confidence < 0.65:
                    continue
                merge = any(u.stars == 3 and _normalize_id(u.troop_id) == q.granted_troop_id for u in ready)
                need_body = not spare and (not can_buy or len(ready) < cap)
                # Full reserves can turn a non-merging grant into an automatic sale.
                immediate = (effective_hp <= 3 and not developed and need_body
                             and any(u is None for u in state.bench)
                             and (len(ready) < cap or any(u.stars < 3 for u in real_board_units)))
                # A ready 2* reserve plus a funded deployment is valuable for
                # several rounds. The zero-cash test for a 4* copy does not apply.
                take_merge = merge and (effective_hp <= 3 or not (developed and can_buy))
                if take_merge or immediate:
                    why = "guaranteed 4-star merge" if merge else "critical HP and no ready extra unit"
                    return BotAction(ActionKind.CHOOSE_QUEST, f"Choose {q.reward_id} over +1: {why}",
                                     quest_index=opt.index)

        def score_option(opt: QuestOption) -> tuple[float, float, int]:
            qspec = get_quest_reward(opt.reward_id, raw_label=opt.raw_label)
            if effective_round <= 2:
                base = qspec.early_score
            elif effective_round <= 4:
                base = qspec.mid_score
            else:
                base = qspec.late_score

            if effective_hp <= 3:
                if qspec.reward_id == "steady_income" or (
                    not is_spirit_empress
                    and qspec.reward_id in ("merge_elixir", "merge_more")
                ):
                    base *= 0.35
                base += qspec.low_hp_bonus
            elif effective_hp <= 4 and qspec.reward_id == "steady_income":
                base *= 0.6

            if qspec.reward_id in ("merge_elixir", "merge_more"):
                base += 4.0 * pair_count
                if is_spirit_empress:
                    base += 24.0 if effective_hp >= 4 else 12.0
            elif is_spirit_empress and qspec.reward_id == "extra_elixir":
                base += 12.0

            if qspec.category == "team_size" or qspec.reward_id == "team_size":
                # Keep the long-term capacity preference outside the tactical exceptions above.
                return (base + 200.0, float(opt.confidence), -int(opt.index))

            if qspec.reward_id == "hidden_recruit":
                # Prefer immediate three-star power if there is no developed reserve
                # to fill the extra slot. Keep Allied Advance attractive with a ready bench.
                ready_reserve = any(u and u.stars >= 2 and _normalize_id(u.troop_id) in TROOPS
                                    for u in state.bench)
                if not ready_reserve and (not real_board_units or any(u.stars <= 2 for u in real_board_units)):
                    base += 12.0
            elif qspec.reward_id == "trait_dummy":
                base += min(12.0, 2.5 * len(owned_trait_counts))
                if effective_hp <= 4:
                    base += 8.0
                if assassin_threat:
                    base += 5.0

            elif qspec.reward_id == "legendary_lance":
                if any(u.item_id is None for u in real_board_units):
                    base += 6.0
                if any(
                    get_troop(u.troop_id).position_role in ("front_tank", "front_bruiser")
                    for u in real_board_units
                ):
                    base += 4.0

            elif qspec.category == "emblem" and qspec.granted_item_id:
                item = get_item(qspec.granted_item_id)
                trait = item.granted_trait
                if trait:
                    cur_count = owned_trait_counts.get(trait, 0)
                    tspec = get_trait(trait)
                    if tspec and (cur_count + 1) in tspec.thresholds:
                        base += 24.0
                    elif cur_count >= 3:
                        base += 16.0
                    elif cur_count >= 2:
                        base += 9.0

                    # Simulate immediate board gain if a valid carrier exists
                    best_delta = 0.0
                    for coord, u in state.board.items():
                        if _is_board_modifier(u.troop_id):
                            continue
                        if u.item_id is None and trait not in get_troop(u.troop_id).traits:
                            sim = dict(state.board)
                            sim[coord] = OwnedUnit(u.troop_id, u.stars, item.item_id)
                            best_delta = max(
                                best_delta,
                                self.evaluate_board(
                                    sim, ruler=state.ruler, assassin_threat=assassin_threat
                                )
                                - current_board_score,
                            )
                    base += best_delta
                if top_meta_arch is not None and item.item_id in top_meta_arch.preferred_emblems:
                    base += 2.5 + 3.5 * meta_commit

            elif qspec.category == "equipment" and qspec.granted_item_id:
                item = get_item(qspec.granted_item_id)
                best_delta = 0.0
                for coord, u in state.board.items():
                    if _is_board_modifier(u.troop_id):
                        continue
                    if u.item_id is None:
                        sim = dict(state.board)
                        sim[coord] = OwnedUnit(u.troop_id, u.stars, item.item_id)
                        best_delta = max(
                            best_delta,
                            self.evaluate_board(
                                sim, ruler=state.ruler, assassin_threat=assassin_threat
                            )
                            - current_board_score,
                        )
                base += best_delta

            elif qspec.category == "recruit" and qspec.granted_troop_id:
                tid = qspec.granted_troop_id
                granted_stars = max(1, min(4, int(getattr(qspec, "granted_stars", 1) or 1)))
                if granted_stars == 1 and opt.raw_label and not qspec.reward_id.endswith("_1star"):
                    m_lbl = _QUEST_LABEL_STAR_RE.search(opt.raw_label)
                    if m_lbl:
                        granted_stars = int(m_lbl.group(1))
                tspec_troop = get_troop(tid)
                if granted_stars > 1:
                    base += (unit_power(tid, granted_stars) - unit_power(tid, 1)) * 0.8
                if any(_normalize_id(u.troop_id) == tid and _clamp_stars(u.stars) == granted_stars for u in all_owned):
                    base += 18.0 * granted_stars
                    if state.merge_elixir_charges > 0:
                        base += 10.0
                elif granted_stars > 1 and any(_normalize_id(u.troop_id) == tid for u in all_owned):
                    base += 6.0
                for t in tspec_troop.traits:
                    if owned_trait_counts.get(t, 0) >= 1:
                        base += 6.0
                rem_pool, _, opp_taken = self._remaining_pool_and_needed(
                    tid, owned_copies_map, max_stars_map, opp_taken_map
                )
                if granted_stars == 1 and rem_pool == 0 and opp_taken >= 6:
                    base -= 6.0
                if top_meta_arch is not None:
                    if tid in top_meta_arch.core_troops:
                        base += (2.5 + 3.5 * meta_commit) * (1.2 if granted_stars >= 2 else 1.0)
                    elif tid in top_meta_arch.flex_troops:
                        base += 1.2 + 1.5 * meta_commit
                if tid in TROOPS and TROOPS[tid].quest_unlock:
                    for q_arch, q_fit in ranked_meta[:4]:
                        if tid in q_arch.required_quest_troops and q_fit + 22.0 >= top_meta_fit - 2.0:
                            base += 5.5
                            break

            return (base, float(opt.confidence), -int(opt.index))

        best_opt = max(options, key=score_option)
        return BotAction(
            kind=ActionKind.CHOOSE_QUEST,
            quest_index=best_opt.index,
            reason=f"Selected quest option {best_opt.index} ({best_opt.reward_id or best_opt.raw_label or 'unknown'})",
        )

    @staticmethod
    def _build_group_from_entries(
        entries: list[tuple[str, HexCoord | int, OwnedUnit]],
        sig: tuple[str, int, str],
        is_forced: int,
    ) -> _SubsetGroup:
        ordered = sorted(entries, key=lambda e: 0 if e[0] == "board" else 1)
        prefix_bc = [0]
        acc = 0
        for loc, _, _ in ordered:
            if loc == "board":
                acc += 1
            prefix_bc.append(acc)

        unit = ordered[0][2]
        stars = _clamp_stars(sig[1])
        spec = get_troop(unit.troop_id)
        role = spec.position_role
        pg = _unit_pos_group(unit.troop_id, unit.item_id, assassins_active=False)
        pg_act = _unit_pos_group(unit.troop_id, unit.item_id, assassins_active=True)
        base_plus_item = unit_power(unit.troop_id, stars)
        native = spec.traits
        emblem_idx = -1
        has_noble = 1 if "noble" in native else 0

        if unit.item_id:
            item = get_item(unit.item_id)
            base_plus_item += item.power_bonus
            if role in item.preferred_roles:
                base_plus_item += 4.0
            if item.kind == "emblem" and item.granted_trait in TRAIT_INDEX:
                if item.granted_trait in native:
                    base_plus_item -= 2.0
                else:
                    emblem_idx = TRAIT_INDEX[item.granted_trait]
                    if emblem_idx == NOBLE_TRAIT_IDX:
                        has_noble = 1

        if spec.troop_id != "unknown":
            troop_bit = TROOP_BITS.get(spec.troop_id, 0)
            native_idxs = [TRAIT_INDEX[t] for t in native if t in TRAIT_INDEX]
            t0 = native_idxs[0] if len(native_idxs) >= 1 else -1
            t1 = native_idxs[1] if len(native_idxs) >= 2 else -1
        else:
            troop_bit = 0
            t0 = -1
            t1 = -1

        native_arity = (1 if t0 >= 0 else 0) + (1 if t1 >= 0 else 0)
        emblem_arity = 1 if emblem_idx >= 0 else 0
        pos_f = 1 if pg in (PG_MAIN_TANK, PG_FRONT_BRUISER) else 0
        pos_a = 1 if pg == PG_FLANK_ASSASSIN else 0
        pos_b = 1 if pg in (PG_LINE_CARRY, PG_MAIN_CARRY) else 0
        pos_x = 1 if pg == PG_FLEX else 0
        pos_f_act = 1 if pg_act in (PG_MAIN_TANK, PG_FRONT_BRUISER) else 0
        pos_a_act = 1 if pg_act == PG_FLANK_ASSASSIN else 0
        pos_b_act = 1 if pg_act in (PG_LINE_CARRY, PG_MAIN_CARRY) else 0
        pos_x_act = 1 if pg_act == PG_FLEX else 0
        rb_front = 1 if role in ("front_tank", "front_bruiser") else 0
        rb_dam = 1 if role in ("back_carry", "flank_assassin") else 0
        is_ace_cap = 1 if (stars >= 2 or spec.cost >= 4) else 0

        return _SubsetGroup(
            entries=tuple(ordered),
            count=len(ordered),
            prefix_bc=tuple(prefix_bc),
            base=base_plus_item,
            pg=pg,
            pg_act=pg_act,
            pos_f=pos_f,
            pos_a=pos_a,
            pos_b=pos_b,
            pos_x=pos_x,
            pos_f_act=pos_f_act,
            pos_a_act=pos_a_act,
            pos_b_act=pos_b_act,
            pos_x_act=pos_x_act,
            rb_front=rb_front,
            rb_dam=rb_dam,
            is_ace_cap=is_ace_cap,
            troop_bit=troop_bit,
            t0=t0,
            t1=t1,
            emblem_idx=emblem_idx,
            has_noble=has_noble,
            native_arity=native_arity,
            emblem_arity=emblem_arity,
            sig=sig,
            is_forced=is_forced,
        )

    @staticmethod
    def _build_ctx_from_groups(
        groups_list: list[_SubsetGroup],
        *,
        assassin_threat: bool = False,
        base_trait_counts: tuple[int, ...] = (0,) * NUM_TRAITS,
    ) -> _SubsetSearchContext:
        groups_list.sort(key=lambda g: (-g.is_forced, -g.base, -g.prefix_bc[-1], g.sig))
        groups = tuple(groups_list)
        g_len = len(groups)

        suf_units = [0] * (g_len + 1)
        suf_pos_f = [0] * (g_len + 1)
        suf_pos_a = [0] * (g_len + 1)
        suf_pos_b = [0] * (g_len + 1)
        suf_pos_x = [0] * (g_len + 1)
        suf_pos_f_act = [0] * (g_len + 1)
        suf_pos_a_act = [0] * (g_len + 1)
        suf_pos_b_act = [0] * (g_len + 1)
        suf_pos_x_act = [0] * (g_len + 1)
        suf_rb_front = [0] * (g_len + 1)
        suf_rb_dam = [0] * (g_len + 1)
        suf_noble = [0] * (g_len + 1)
        suf_ace_cap = [0] * (g_len + 1)
        suf_noble_mask = [0] * (g_len + 1)
        suf_noble_emblems = [0] * (g_len + 1)
        suf_troop_mask = [0] * (g_len + 1)
        suf_unknown_units = [0] * (g_len + 1)
        suf_native_masks: list[tuple[int, ...]] = [(0,) * NUM_TRAITS] * (g_len + 1)
        suf_emblem_counts: list[tuple[int, ...]] = [(0,) * NUM_TRAITS] * (g_len + 1)
        suf_base: list[tuple[float, ...]] = [(0.0,)] * (g_len + 1)
        suf_bc: list[tuple[int, ...]] = [(0,)] * (g_len + 1)
        suf_arity: list[tuple[int, ...]] = [(0,)] * (g_len + 1)

        nat_masks = [0] * NUM_TRAITS
        emb_counts = [0] * NUM_TRAITS
        has_ass_morph = False

        for i in range(g_len - 1, -1, -1):
            g = groups[i]
            c = g.count
            if g.pg != g.pg_act:
                has_ass_morph = True
            suf_units[i] = suf_units[i + 1] + c
            suf_pos_f[i] = suf_pos_f[i + 1] + (c if g.pos_f else 0)
            suf_pos_a[i] = suf_pos_a[i + 1] + (c if g.pos_a else 0)
            suf_pos_b[i] = suf_pos_b[i + 1] + (c if g.pos_b else 0)
            suf_pos_x[i] = suf_pos_x[i + 1] + (c if g.pos_x else 0)
            suf_pos_f_act[i] = suf_pos_f_act[i + 1] + (c if g.pos_f_act else 0)
            suf_pos_a_act[i] = suf_pos_a_act[i + 1] + (c if g.pos_a_act else 0)
            suf_pos_b_act[i] = suf_pos_b_act[i + 1] + (c if g.pos_b_act else 0)
            suf_pos_x_act[i] = suf_pos_x_act[i + 1] + (c if g.pos_x_act else 0)
            suf_rb_front[i] = suf_rb_front[i + 1] + (c if g.rb_front else 0)
            suf_rb_dam[i] = suf_rb_dam[i + 1] + (c if g.rb_dam else 0)
            suf_noble[i] = suf_noble[i + 1] + (c if g.has_noble else 0)
            suf_ace_cap[i] = suf_ace_cap[i + 1] + (c if g.is_ace_cap else 0)

            nb_bit = g.troop_bit if (g.t0 == NOBLE_TRAIT_IDX or g.t1 == NOBLE_TRAIT_IDX) else 0
            suf_noble_mask[i] = suf_noble_mask[i + 1] | nb_bit
            suf_noble_emblems[i] = suf_noble_emblems[i + 1] + (c if g.emblem_idx == NOBLE_TRAIT_IDX else 0)
            suf_troop_mask[i] = suf_troop_mask[i + 1] | g.troop_bit
            suf_unknown_units[i] = suf_unknown_units[i + 1] + (c if g.troop_bit == 0 else 0)

            if g.troop_bit:
                if g.t0 >= 0:
                    nat_masks[g.t0] |= g.troop_bit
                if g.t1 >= 0:
                    nat_masks[g.t1] |= g.troop_bit
            if g.emblem_idx >= 0:
                emb_counts[g.emblem_idx] += c

            suf_native_masks[i] = tuple(nat_masks)
            suf_emblem_counts[i] = tuple(emb_counts)

            bases_desc: list[float] = []
            total_bcs = 0
            arities_desc: list[int] = []
            tb_best: dict[int, tuple[int, int]] = {}
            for j in range(i, g_len):
                gj = groups[j]
                cj = gj.count
                bases_desc.extend((gj.base,) * cj)
                total_bcs += gj.prefix_bc[-1]
                tb = gj.troop_bit
                if tb:
                    prev = tb_best.get(tb)
                    if prev is None:
                        tb_best[tb] = (gj.native_arity, gj.emblem_arity)
                        if cj > 1:
                            arities_desc.extend((gj.emblem_arity,) * (cj - 1))
                    else:
                        nat_a, prev_max_emb = prev
                        if gj.emblem_arity > prev_max_emb:
                            arities_desc.append(prev_max_emb)
                            tb_best[tb] = (nat_a, gj.emblem_arity)
                            if cj > 1:
                                arities_desc.extend((gj.emblem_arity,) * (cj - 1))
                        else:
                            arities_desc.extend((gj.emblem_arity,) * cj)
                else:
                    arities_desc.extend((gj.emblem_arity,) * cj)
            for nat_a, max_emb in tb_best.values():
                arities_desc.append(nat_a + max_emb)

            if i == 0 and g.is_forced:
                bases_desc.sort(reverse=True)
            arities_desc.sort(reverse=True)

            b_pref = [0.0]
            b_acc = 0.0
            for v in bases_desc:
                b_acc += v
                b_pref.append(b_acc)
            suf_base[i] = tuple(b_pref)

            su_i = suf_units[i]
            suf_bc[i] = tuple(k if k <= total_bcs else total_bcs for k in range(su_i + 1))

            ar_pref = [0]
            ar_acc = 0
            for v in arities_desc:
                ar_acc += v
                ar_pref.append(ar_acc)
            suf_arity[i] = tuple(ar_pref)

        return _SubsetSearchContext(
            groups=groups,
            assassin_threat=assassin_threat,
            has_ass_morph=has_ass_morph,
            suf_units=tuple(suf_units),
            suf_pos_f=tuple(suf_pos_f),
            suf_pos_a=tuple(suf_pos_a),
            suf_pos_b=tuple(suf_pos_b),
            suf_pos_x=tuple(suf_pos_x),
            suf_pos_f_act=tuple(suf_pos_f_act),
            suf_pos_a_act=tuple(suf_pos_a_act),
            suf_pos_b_act=tuple(suf_pos_b_act),
            suf_pos_x_act=tuple(suf_pos_x_act),
            suf_rb_front=tuple(suf_rb_front),
            suf_rb_dam=tuple(suf_rb_dam),
            suf_noble=tuple(suf_noble),
            suf_ace_cap=tuple(suf_ace_cap),
            suf_noble_mask=tuple(suf_noble_mask),
            suf_noble_emblems=tuple(suf_noble_emblems),
            suf_troop_mask=tuple(suf_troop_mask),
            suf_unknown_units=tuple(suf_unknown_units),
            suf_native_masks=tuple(suf_native_masks),
            suf_emblem_counts=tuple(suf_emblem_counts),
            suf_base=tuple(suf_base),
            suf_bc=tuple(suf_bc),
            suf_arity=tuple(suf_arity),
            base_trait_counts=base_trait_counts,
        )

    def _prepare_subset_ctx(
        self,
        state: MatchShadowState,
        *,
        obs: ScreenObservation | None = None,
        forced_unit_id: int | None = None,
        assassin_threat: bool | None = None,
    ) -> _SubsetSearchContext | None:
        entries: list[tuple[str, HexCoord | int, OwnedUnit]] = [
            ("board", coord, unit)
            for coord, unit in sorted(state.board.items())
            if not _is_board_modifier(unit.troop_id)
        ] + [
            ("bench", idx, unit)
            for idx, unit in enumerate(state.bench)
            if unit is not None and not _is_board_modifier(unit.troop_id)
        ]
        if not entries:
            return None

        if assassin_threat is None:
            assassin_threat = self._has_assassin_threat(state)

        # Defensive cap raised to 20 (never truncating 8+5+1 = 14)
        if len(entries) > 20:
            forced_entries = [e for e in entries if forced_unit_id is not None and id(e[2]) == forced_unit_id]
            board_entries = [e for e in entries if e[0] == "board" and id(e[2]) != forced_unit_id]
            bench_entries = sorted(
                [e for e in entries if e[0] == "bench" and id(e[2]) != forced_unit_id],
                key=lambda e: (
                    -_clamp_stars(e[2].stars),
                    -get_troop(e[2].troop_id).base_power,
                ),
            )
            entries = (forced_entries + board_entries + bench_entries)[:20]

        grouped: dict[tuple[tuple[str, int, str], int], list[tuple[str, HexCoord | int, OwnedUnit]]] = {}
        for e in entries:
            loc, key_pos, u = e
            eff_stars = _clamp_stars(u.stars)
            if loc == "board" and obs is not None and isinstance(key_pos, HexCoord):
                obs_r = obs.board_slots.get(key_pos)
                if (
                    obs_r is not None
                    and obs_r.occupied
                    and obs_r.stars is not None
                    and 1 <= obs_r.stars <= 4
                ):
                    eff_stars = max(eff_stars, int(obs_r.stars))
            sig = (_normalize_id(u.troop_id), eff_stars, _normalize_id(u.item_id))
            is_f = 1 if (forced_unit_id is not None and id(u) == forced_unit_id) else 0
            key = (sig, is_f)
            bucket = grouped.get(key)
            if bucket is None:
                grouped[key] = [e]
            else:
                bucket.append(e)

        groups_list = [
            self._build_group_from_entries(bucket, sig, is_f)
            for (sig, is_f), bucket in grouped.items()
        ]
        base_tc_list = [0] * NUM_TRAITS
        for d_tr in self._effective_dummy_traits(state, obs):
            if d_tr in TRAIT_INDEX:
                base_tc_list[TRAIT_INDEX[d_tr]] += 1
        return self._build_ctx_from_groups(
            groups_list,
            assassin_threat=assassin_threat,
            base_trait_counts=tuple(base_tc_list),
        )

    def _find_best_subset_from_ctx(
        self,
        ctx: _SubsetSearchContext,
        effective_cap: int,
        *,
        seed_rank: tuple[float, int] | None = None,
    ) -> tuple[list[tuple[str, HexCoord | int, OwnedUnit]], float]:
        groups = ctx.groups
        g_len = len(groups)
        total_units = ctx.suf_units[0]
        target_n = min(effective_cap, total_units)
        if target_n <= 0 or g_len == 0:
            return [], 0.0

        assassin_threat = ctx.assassin_threat
        t_int = 1 if assassin_threat else 0

        g_entries = [g.entries for g in groups]
        g_count = [g.count for g in groups]
        g_prefix_bc = [g.prefix_bc for g in groups]
        g_base = [g.base for g in groups]
        g_pg = [g.pg for g in groups]
        g_pg_act = [g.pg_act for g in groups]
        g_pos_f = [g.pos_f for g in groups]
        g_pos_a = [g.pos_a for g in groups]
        g_pos_b = [g.pos_b for g in groups]
        g_pos_x = [g.pos_x for g in groups]
        g_pos_f_act = [g.pos_f_act for g in groups]
        g_pos_a_act = [g.pos_a_act for g in groups]
        g_pos_b_act = [g.pos_b_act for g in groups]
        g_pos_x_act = [g.pos_x_act for g in groups]
        g_rb_front = [g.rb_front for g in groups]
        g_rb_dam = [g.rb_dam for g in groups]
        g_is_ace_cap = [g.is_ace_cap for g in groups]
        g_troop_bit = [g.troop_bit for g in groups]
        g_t0 = [g.t0 for g in groups]
        g_t1 = [g.t1 for g in groups]
        g_emblem_idx = [g.emblem_idx for g in groups]
        g_has_noble = [g.has_noble for g in groups]
        g_is_forced = [g.is_forced for g in groups]

        suf_units = ctx.suf_units
        suf_pos_f = ctx.suf_pos_f
        suf_pos_a = ctx.suf_pos_a
        suf_pos_b = ctx.suf_pos_b
        suf_pos_x = ctx.suf_pos_x
        suf_pos_f_act = ctx.suf_pos_f_act
        suf_pos_a_act = ctx.suf_pos_a_act
        suf_pos_b_act = ctx.suf_pos_b_act
        suf_pos_x_act = ctx.suf_pos_x_act
        suf_rb_front = ctx.suf_rb_front
        suf_rb_dam = ctx.suf_rb_dam
        suf_noble = ctx.suf_noble
        suf_ace_cap = ctx.suf_ace_cap
        suf_noble_mask = ctx.suf_noble_mask
        suf_noble_emblems = ctx.suf_noble_emblems
        suf_troop_mask = ctx.suf_troop_mask
        suf_unknown_units = ctx.suf_unknown_units
        suf_native_masks = ctx.suf_native_masks
        suf_emblem_counts = ctx.suf_emblem_counts
        suf_base = ctx.suf_base
        suf_bc = ctx.suf_bc
        suf_arity = ctx.suf_arity

        init_tc = list(ctx.base_trait_counts)
        max_total_ass = (
            init_tc[ASSASSIN_TRAIT_IDX]
            + suf_native_masks[0][ASSASSIN_TRAIT_IDX].bit_count()
            + suf_emblem_counts[0][ASSASSIN_TRAIT_IDX]
        )
        use_ass_tracking = ctx.has_ass_morph and max_total_ass >= 2

        active_traits = tuple(
            t
            for t in range(NUM_TRAITS)
            if init_tc[t] > 0 or suf_native_masks[0][t] != 0 or suf_emblem_counts[0][t] > 0
        )

        trait_table = TRAIT_SCORE_TABLE
        delta_table = TRAIT_DELTA_TABLE
        init_trait_syn = sum(
            trait_table[t][min(20, init_tc[t])] for t in range(NUM_TRAITS) if init_tc[t] > 0
        )
        role_ext_ub = ROLE_EXT_UB_BY_THREAT[t_int]
        front_prefix = FRONT_PREFIX_THREAT if assassin_threat else FRONT_PREFIX_NORMAL
        ass_prefix = ASSASSIN_PREFIX_THREAT if assassin_threat else ASSASSIN_PREFIX_NORMAL
        back_prefix = BACK_PREFIX_THREAT if assassin_threat else BACK_PREFIX_NORMAL
        max_noble_cluster = MAX_NOBLE_CLUSTER_SCORE_ENV
        pos_cache = CANONICAL_POS_SCORE_CACHE

        has_role_balance = target_n >= 2
        extra_no_front_penalty = -8.0 if target_n >= 3 else 0.0

        best_rank: tuple[float, int] = seed_rank if seed_rank is not None else (-1e9, -1)
        best_eval_score: float = -1e9
        best_picks: list[int] | None = None

        def eval_picks(picks: list[int]) -> tuple[tuple[float, int], float]:
            base_sum = 0.0
            trait_syn = init_trait_syn
            rb_f = rb_d = nob = 0
            pg_l = [0, 0, 0, 0, 0, 0]
            nob_pg_l = [0, 0, 0, 0, 0, 0]
            pg_l_act = [0, 0, 0, 0, 0, 0] if use_ass_tracking else pg_l
            nob_pg_l_act = [0, 0, 0, 0, 0, 0] if use_ass_tracking else nob_pg_l
            bc = 0
            has_ace = 0
            seen = 0
            tc_l = init_tc[:]
            for gi, x in enumerate(picks):
                if x == 0:
                    continue
                base_sum += g_base[gi] * x
                bc += g_prefix_bc[gi][x]
                pg_i = g_pg[gi]
                pg_l[pg_i] += x
                if use_ass_tracking:
                    pg_ia = g_pg_act[gi]
                    pg_l_act[pg_ia] += x
                if g_rb_front[gi]:
                    rb_f += x
                elif g_rb_dam[gi]:
                    rb_d += x
                if g_has_noble[gi]:
                    nob += x
                    nob_pg_l[pg_i] += x
                    if use_ass_tracking:
                        nob_pg_l_act[g_pg_act[gi]] += x
                has_ace |= g_is_ace_cap[gi]
                tb = g_troop_bit[gi]
                if tb:
                    if not (seen & tb):
                        seen |= tb
                        if x > 1:
                            base_sum -= DUP_TROOP_PENALTY * (x - 1)
                        t0 = g_t0[gi]
                        if t0 >= 0:
                            c0 = tc_l[t0]
                            trait_syn += delta_table[t0][c0]
                            tc_l[t0] = c0 + 1
                        t1 = g_t1[gi]
                        if t1 >= 0:
                            c1 = tc_l[t1]
                            trait_syn += delta_table[t1][c1]
                            tc_l[t1] = c1 + 1
                    else:
                        base_sum -= DUP_TROOP_PENALTY * x
                em = g_emblem_idx[gi]
                if em >= 0:
                    ce = tc_l[em]
                    for _ in range(x):
                        trait_syn += delta_table[em][ce]
                        ce += 1
                    tc_l[em] = ce

            ace_b = 3.0 if (has_ace and tc_l[ACE_TRAIT_IDX] >= 2) else 0.0
            rb = 0.0
            if has_role_balance:
                rb += 8.0 if rb_f >= 1 else (-12.0 + extra_no_front_penalty)
                rb += 8.0 if rb_d >= 1 else -10.0

            has_nob_clust = nob >= 2 and tc_l[NOBLE_TRAIT_IDX] >= 2
            use_act = use_ass_tracking and tc_l[ASSASSIN_TRAIT_IDX] >= 2
            fin_pg = pg_l_act if use_act else pg_l
            fin_nob_pg = nob_pg_l_act if use_act else nob_pg_l
            pos_s = _canonical_pos_score_from_counts(
                fin_pg, fin_nob_pg if has_nob_clust else None, has_nob_clust, assassin_threat
            )
            ev = base_sum + trait_syn + ace_b + rb + pos_s
            return (round(ev + 0.01 * bc, 9), bc), ev

        # Distinct-troop greedy root seed
        seed_picks = [0] * g_len
        rem_seed = target_n
        seed_seen = 0
        for gi in range(g_len):
            if rem_seed <= 0:
                break
            tb = g_troop_bit[gi]
            if g_is_forced[gi] or tb == 0 or not (seed_seen & tb):
                seed_picks[gi] = 1
                rem_seed -= 1
                seed_seen |= tb
        if rem_seed > 0:
            for gi in range(g_len):
                avail = g_count[gi] - seed_picks[gi]
                if avail > 0:
                    take = avail if avail < rem_seed else rem_seed
                    seed_picks[gi] += take
                    rem_seed -= take
                    if rem_seed == 0:
                        break
        s_rk, s_ev = eval_picks(seed_picks)
        if s_rk > best_rank:
            best_rank = s_rk
            best_eval_score = s_ev
            best_picks = seed_picks

        cur_picks = [0] * g_len
        tc = init_tc[:]
        active_caps = [0] * NUM_TRAITS
        pg_cnt = [0, 0, 0, 0, 0, 0]
        nob_pg_cnt = [0, 0, 0, 0, 0, 0]
        pg_cnt_act = [0, 0, 0, 0, 0, 0]
        nob_pg_cnt_act = [0, 0, 0, 0, 0, 0]

        def dfs(
            g_idx: int,
            rem: int,
            base_sum: float,
            trait_syn: float,
            seen_mask: int,
            nf: int,
            na: int,
            nb: int,
            nx: int,
            nf_a: int,
            na_a: int,
            nb_a: int,
            nx_a: int,
            rb_f: int,
            rb_d: int,
            nob: int,
            nob_f: int,
            nob_a: int,
            nob_b: int,
            nob_nx: int,
            nob_f_a: int,
            nob_a_a: int,
            nob_b_a: int,
            nob_nx_a: int,
            has_ace: int,
            bc: int,
        ) -> None:
            nonlocal best_rank, best_eval_score, best_picks

            if rem == 0:
                ace_b = 3.0 if (has_ace and tc[ACE_TRAIT_IDX] >= 2) else 0.0
                rb = 0.0
                if has_role_balance:
                    rb += 8.0 if rb_f >= 1 else (-12.0 + extra_no_front_penalty)
                    rb += 8.0 if rb_d >= 1 else -10.0

                use_act = use_ass_tracking and tc[ASSASSIN_TRAIT_IDX] >= 2
                cur_pg_cnt = pg_cnt_act if use_act else pg_cnt
                cur_nob_pg_cnt = nob_pg_cnt_act if use_act else nob_pg_cnt
                has_nob_clust = nob >= 2 and tc[NOBLE_TRAIT_IDX] >= 2
                if not has_nob_clust:
                    ckey0 = (
                        cur_pg_cnt[0],
                        cur_pg_cnt[1],
                        cur_pg_cnt[2],
                        cur_pg_cnt[3],
                        cur_pg_cnt[4],
                        cur_pg_cnt[5],
                        0,
                        t_int,
                    )
                    pos_s = pos_cache.get(ckey0)
                    if pos_s is None:
                        pos_s = _canonical_pos_score_from_counts(
                            cur_pg_cnt, None, False, assassin_threat
                        )
                else:
                    ckey1 = (
                        cur_nob_pg_cnt[0],
                        cur_nob_pg_cnt[1],
                        cur_nob_pg_cnt[2],
                        cur_nob_pg_cnt[3],
                        cur_nob_pg_cnt[4],
                        cur_nob_pg_cnt[5],
                        cur_pg_cnt[0] - cur_nob_pg_cnt[0],
                        cur_pg_cnt[1] - cur_nob_pg_cnt[1],
                        cur_pg_cnt[2] - cur_nob_pg_cnt[2],
                        cur_pg_cnt[3] - cur_nob_pg_cnt[3],
                        cur_pg_cnt[4] - cur_nob_pg_cnt[4],
                        cur_pg_cnt[5] - cur_nob_pg_cnt[5],
                        1,
                        t_int,
                    )
                    pos_s = pos_cache.get(ckey1)
                    if pos_s is None:
                        if not assassin_threat:
                            if use_act:
                                p_ub = _tight_pos_ub_normal(
                                    nf_a, na_a, nb_a, nx_a, nob_f_a, nob_a_a, nob_b_a, nob_nx_a
                                )
                            else:
                                p_ub = _tight_pos_ub_normal(
                                    nf, na, nb, nx, nob_f, nob_a, nob_b, nob_nx
                                )
                            if base_sum + trait_syn + ace_b + rb + p_ub + 0.01 * bc < best_rank[0] - 1e-9:
                                return
                        pos_s = _canonical_pos_score_from_counts(
                            cur_pg_cnt, cur_nob_pg_cnt, True, assassin_threat
                        )
                ev = base_sum + trait_syn + ace_b + rb + pos_s
                rk = (round(ev + 0.01 * bc, 9), bc)
                if rk > best_rank:
                    best_rank = rk
                    best_eval_score = ev
                    best_picks = cur_picks.copy()
                return

            rem_units = suf_units[g_idx]
            if rem > rem_units:
                return

            if g_is_forced[g_idx]:
                min_x = 1
                max_x = 1
            else:
                cnt = g_count[g_idx]
                max_x = rem if rem < cnt else cnt
                rem_after = rem - suf_units[g_idx + 1]
                min_x = rem_after if rem_after > 0 else 0
                if min_x > max_x:
                    return

            inv_seen = ~seen_mask
            max_non_dup = (suf_troop_mask[g_idx] & inv_seen).bit_count() + suf_unknown_units[g_idx]
            min_dups = rem - max_non_dup
            max_base = (
                base_sum
                + suf_base[g_idx][rem]
                - (DUP_TROOP_PENALTY * min_dups if min_dups > 0 else 0.0)
            )
            max_bc = bc + suf_bc[g_idx][rem]

            max_rb = 0.0
            if has_role_balance:
                can_front = rb_f > 0 or suf_rb_front[g_idx] > 0
                can_dam = rb_d > 0 or suf_rb_dam[g_idx] > 0
                max_rb += 8.0 if can_front else (-12.0 + extra_no_front_penalty)
                max_rb += 8.0 if can_dam else -10.0

            max_nob_add = rem if rem < suf_noble[g_idx] else suf_noble[g_idx]
            max_nob = nob + max_nob_add
            max_nob_trait_add = (suf_noble_mask[g_idx] & inv_seen).bit_count() + suf_noble_emblems[g_idx]
            if max_nob_trait_add > rem:
                max_nob_trait_add = rem
            can_nob_clust = max_nob >= 2 and (tc[NOBLE_TRAIT_IDX] + max_nob_trait_add) >= 2

            def _calc_pos_ub(
                u_nf: int,
                u_na: int,
                u_nb: int,
                u_nx: int,
                u_nob_f: int,
                u_nob_a: int,
                u_nob_b: int,
                u_nob_nx: int,
                u_df: int,
                u_da: int,
                u_db: int,
                u_dx: int,
            ) -> float:
                total_r = u_nf + u_na + u_nb + rem
                if not can_nob_clust:
                    ub = role_ext_ub.get((u_nf, u_na, u_nb, rem), 1e9) if total_r <= 16 else 1e9
                    if not assassin_threat:
                        p_ub = (
                            front_prefix[min(20, u_nf + u_df)]
                            + ass_prefix[min(20, u_na + u_da)]
                            + back_prefix[min(20, u_nb + u_db)]
                        )
                        if p_ub < ub:
                            ub = p_ub
                    return ub
                if (not assassin_threat) and suf_noble[g_idx] == rem_units:
                    return _tight_ext_noble_ub_normal(
                        u_nf - u_nob_f,
                        u_na - u_nob_a,
                        u_nb - u_nob_b,
                        u_nx - u_nob_nx,
                        u_nob_f,
                        u_nob_a,
                        u_nob_b,
                        u_nob_nx,
                        rem,
                        u_df,
                        u_da,
                        u_db,
                        u_dx,
                    )
                role_ub = role_ext_ub.get((u_nf, u_na, u_nb, rem), 1e9) if total_r <= 16 else 1e9
                if not assassin_threat:
                    p_ub = (
                        front_prefix[min(20, u_nf + u_df)]
                        + ass_prefix[min(20, u_na + u_da)]
                        + back_prefix[min(20, u_nb + u_db)]
                    )
                    if p_ub < role_ub:
                        role_ub = p_ub
                return role_ub + max_noble_cluster[min(20, max_nob)]

            nat_masks_g = suf_native_masks[g_idx]
            emb_cnts_g = suf_emblem_counts[g_idx]
            if not use_ass_tracking:
                max_df = rem if rem < suf_pos_f[g_idx] else suf_pos_f[g_idx]
                max_da = rem if rem < suf_pos_a[g_idx] else suf_pos_a[g_idx]
                max_db = rem if rem < suf_pos_b[g_idx] else suf_pos_b[g_idx]
                max_dx = rem if rem < suf_pos_x[g_idx] else suf_pos_x[g_idx]
                pos_ub = _calc_pos_ub(
                    nf, na, nb, nx, nob_f, nob_a, nob_b, nob_nx,
                    max_df, max_da, max_db, max_dx,
                )
            else:
                cur_ass = tc[ASSASSIN_TRAIT_IDX]
                if cur_ass >= 2:
                    max_df_a = rem if rem < suf_pos_f_act[g_idx] else suf_pos_f_act[g_idx]
                    max_da_a = rem if rem < suf_pos_a_act[g_idx] else suf_pos_a_act[g_idx]
                    max_db_a = rem if rem < suf_pos_b_act[g_idx] else suf_pos_b_act[g_idx]
                    max_dx_a = rem if rem < suf_pos_x_act[g_idx] else suf_pos_x_act[g_idx]
                    pos_ub = _calc_pos_ub(
                        nf_a, na_a, nb_a, nx_a, nob_f_a, nob_a_a, nob_b_a, nob_nx_a,
                        max_df_a, max_da_a, max_db_a, max_dx_a,
                    )
                else:
                    ass_add = (nat_masks_g[ASSASSIN_TRAIT_IDX] & inv_seen).bit_count() + emb_cnts_g[ASSASSIN_TRAIT_IDX]
                    if ass_add > rem:
                        ass_add = rem
                    max_df = rem if rem < suf_pos_f[g_idx] else suf_pos_f[g_idx]
                    max_da = rem if rem < suf_pos_a[g_idx] else suf_pos_a[g_idx]
                    max_db = rem if rem < suf_pos_b[g_idx] else suf_pos_b[g_idx]
                    max_dx = rem if rem < suf_pos_x[g_idx] else suf_pos_x[g_idx]
                    pos_ub = _calc_pos_ub(
                        nf, na, nb, nx, nob_f, nob_a, nob_b, nob_nx,
                        max_df, max_da, max_db, max_dx,
                    )
                    if cur_ass + ass_add >= 2:
                        max_df_a = rem if rem < suf_pos_f_act[g_idx] else suf_pos_f_act[g_idx]
                        max_da_a = rem if rem < suf_pos_a_act[g_idx] else suf_pos_a_act[g_idx]
                        max_db_a = rem if rem < suf_pos_b_act[g_idx] else suf_pos_b_act[g_idx]
                        max_dx_a = rem if rem < suf_pos_x_act[g_idx] else suf_pos_x_act[g_idx]
                        pos_ub_a = _calc_pos_ub(
                            nf_a, na_a, nb_a, nx_a, nob_f_a, nob_a_a, nob_b_a, nob_nx_a,
                            max_df_a, max_da_a, max_db_a, max_dx_a,
                        )
                        if pos_ub_a > pos_ub:
                            pos_ub = pos_ub_a

            # Step 1: Independent trait upper bound
            indep_gain = 0.0
            sum_cap = 0
            cap_ace = 0
            for t in active_traits:
                cnt_t = (nat_masks_g[t] & inv_seen).bit_count() + emb_cnts_g[t]
                if cnt_t > 0:
                    cap_t = rem if rem < cnt_t else cnt_t
                    active_caps[t] = cap_t
                    c_cur = tc[t]
                    t_row = trait_table[t]
                    indep_gain += t_row[c_cur + cap_t] - t_row[c_cur]
                    sum_cap += cap_t
                    if t == ACE_TRAIT_IDX:
                        cap_ace = cap_t
                else:
                    active_caps[t] = 0

            ace_bonus = (
                3.0
                if ((has_ace or suf_ace_cap[g_idx] > 0) and (tc[ACE_TRAIT_IDX] + cap_ace >= 2))
                else 0.0
            )
            ub1 = max_base + trait_syn + indep_gain + ace_bonus + max_rb + pos_ub + 0.01 * max_bc
            if ub1 < best_rank[0] - 1e-9:
                return

            # Step 2: Unit-arity concave-hull fractional knapsack trait UB
            inc_budget = suf_arity[g_idx][rem]
            if sum_cap > inc_budget:
                segs: list[tuple[float, int]] = []
                for t in active_traits:
                    cap_t = active_caps[t]
                    if cap_t > 0:
                        segs.extend(_get_trait_hull_segments(t, tc[t], cap_t))
                segs.sort(key=lambda s: s[0], reverse=True)
                rem_b = inc_budget
                tight_gain = 0.0
                for slope, width in segs:
                    if rem_b <= 0:
                        break
                    take = width if width <= rem_b else rem_b
                    tight_gain += slope * take
                    rem_b -= take
                ub2 = max_base + trait_syn + tight_gain + ace_bonus + max_rb + pos_ub + 0.01 * max_bc
                if ub2 < best_rank[0] - 1e-9:
                    return

            # Branch x from max_x down to min_x
            gb = g_base[g_idx]
            gpbc = g_prefix_bc[g_idx]
            pg_i = g_pg[g_idx]
            pg_ia = g_pg_act[g_idx]
            gf = g_pos_f[g_idx]
            ga = g_pos_a[g_idx]
            gbk = g_pos_b[g_idx]
            gfx = g_pos_x[g_idx]
            gf_a = g_pos_f_act[g_idx]
            ga_a = g_pos_a_act[g_idx]
            gbk_a = g_pos_b_act[g_idx]
            gfx_a = g_pos_x_act[g_idx]
            grbf = g_rb_front[g_idx]
            grbd = g_rb_dam[g_idx]
            gace = g_is_ace_cap[g_idx]
            gnob = g_has_noble[g_idx]
            tb = g_troop_bit[g_idx]
            t0 = g_t0[g_idx]
            t1 = g_t1[g_idx]
            em = g_emblem_idx[g_idx]

            unseen_tb = tb and not (seen_mask & tb)
            base_syn_1 = trait_syn
            added_t0 = False
            added_t1 = False
            new_seen_1 = seen_mask
            if unseen_tb:
                new_seen_1 = seen_mask | tb
                if t0 >= 0:
                    c0 = tc[t0]
                    base_syn_1 += delta_table[t0][c0]
                    added_t0 = True
                if t1 >= 0:
                    c1 = tc[t1]
                    base_syn_1 += delta_table[t1][c1]
                    added_t1 = True

            for x in range(max_x, min_x - 1, -1):
                cur_picks[g_idx] = x
                if x == 0:
                    dfs(
                        g_idx + 1,
                        rem,
                        base_sum,
                        trait_syn,
                        seen_mask,
                        nf,
                        na,
                        nb,
                        nx,
                        nf_a,
                        na_a,
                        nb_a,
                        nx_a,
                        rb_f,
                        rb_d,
                        nob,
                        nob_f,
                        nob_a,
                        nob_b,
                        nob_nx,
                        nob_f_a,
                        nob_a_a,
                        nob_b_a,
                        nob_nx_a,
                        has_ace,
                        bc,
                    )
                else:
                    if added_t0:
                        tc[t0] += 1
                    if added_t1:
                        tc[t1] += 1
                    syn_x = base_syn_1
                    if em >= 0:
                        ce = tc[em]
                        for _ in range(x):
                            syn_x += delta_table[em][ce]
                            ce += 1
                        tc[em] = ce
                    pg_cnt[pg_i] += x
                    if gnob:
                        nob_pg_cnt[pg_i] += x
                    if use_ass_tracking:
                        pg_cnt_act[pg_ia] += x
                        if gnob:
                            nob_pg_cnt_act[pg_ia] += x

                    dup_pen = (
                        DUP_TROOP_PENALTY * (x - 1 if unseen_tb else x) if tb else 0.0
                    )
                    dfs(
                        g_idx + 1,
                        rem - x,
                        base_sum + gb * x - dup_pen,
                        syn_x,
                        new_seen_1,
                        nf + (x if gf else 0),
                        na + (x if ga else 0),
                        nb + (x if gbk else 0),
                        nx + (x if gfx else 0),
                        nf_a + (x if gf_a else 0),
                        na_a + (x if ga_a else 0),
                        nb_a + (x if gbk_a else 0),
                        nx_a + (x if gfx_a else 0),
                        rb_f + (x if grbf else 0),
                        rb_d + (x if grbd else 0),
                        nob + (x if gnob else 0),
                        nob_f + (x if (gnob and gf) else 0),
                        nob_a + (x if (gnob and ga) else 0),
                        nob_b + (x if (gnob and gbk) else 0),
                        nob_nx + (x if (gnob and gfx) else 0),
                        nob_f_a + (x if (gnob and gf_a) else 0),
                        nob_a_a + (x if (gnob and ga_a) else 0),
                        nob_b_a + (x if (gnob and gbk_a) else 0),
                        nob_nx_a + (x if (gnob and gfx_a) else 0),
                        has_ace | gace,
                        bc + gpbc[x],
                    )

                    if use_ass_tracking:
                        if gnob:
                            nob_pg_cnt_act[pg_ia] -= x
                        pg_cnt_act[pg_ia] -= x
                    if gnob:
                        nob_pg_cnt[pg_i] -= x
                    pg_cnt[pg_i] -= x
                    if em >= 0:
                        tc[em] -= x
                    if added_t1:
                        tc[t1] -= 1
                    if added_t0:
                        tc[t0] -= 1
            cur_picks[g_idx] = 0

        dfs(0, target_n, 0.0, init_trait_syn, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

        if best_picks is None:
            return [], -1e9

        result: list[tuple[str, HexCoord | int, OwnedUnit]] = []
        for gi, x in enumerate(best_picks):
            if x > 0:
                result.extend(g_entries[gi][:x])
        return result, best_eval_score

    def _find_best_subset_with_forced(
        self,
        base_ctx: _SubsetSearchContext,
        effective_cap: int,
        new_unit: OwnedUnit,
        *,
        seed_rank: tuple[float, int] | None = None,
    ) -> tuple[list[tuple[str, HexCoord | int, OwnedUnit]], float]:
        sig = (_normalize_id(new_unit.troop_id), _clamp_stars(new_unit.stars), _normalize_id(new_unit.item_id))
        forced_entry: tuple[str, HexCoord | int, OwnedUnit] = ("bench", BENCH_SIZE, new_unit)
        forced_group = self._build_group_from_entries([forced_entry], sig, is_forced=1)
        groups_list = [forced_group]
        groups_list.extend(base_ctx.groups)
        if len(groups_list) > 20 or base_ctx.suf_units[0] + 1 > 20:
            all_kept: list[_SubsetGroup] = []
            used_units = 1
            for g in base_ctx.groups:
                if used_units >= 20:
                    break
                if used_units + g.count <= 20:
                    all_kept.append(g)
                    used_units += g.count
                else:
                    take = 20 - used_units
                    all_kept.append(
                        self._build_group_from_entries(list(g.entries[:take]), g.sig, is_forced=g.is_forced)
                    )
                    used_units += take
            groups_list = [forced_group] + all_kept
        forced_ctx = self._build_ctx_from_groups(
            groups_list,
            assassin_threat=base_ctx.assassin_threat,
            base_trait_counts=base_ctx.base_trait_counts,
        )
        return self._find_best_subset_from_ctx(forced_ctx, effective_cap, seed_rank=seed_rank)

    def _find_best_subset(
        self,
        state: MatchShadowState,
        effective_cap: int,
        *,
        forced_unit_id: int | None = None,
        seed_rank: tuple[float, int] | None = None,
        subset_ctx: _SubsetSearchContext | None = None,
        use_meta: bool = False,
    ) -> tuple[list[tuple[str, HexCoord | int, OwnedUnit]], float]:
        ctx = subset_ctx
        if ctx is None:
            ctx = self._prepare_subset_ctx(state, forced_unit_id=forced_unit_id)
        if ctx is None:
            return [], 0.0
        best_entries, best_score = self._find_best_subset_from_ctx(
            ctx, effective_cap, seed_rank=seed_rank
        )
        if use_meta and best_entries:
            best_score += self.meta_archetype_subset_bonus(
                [e[2] for e in best_entries], state
            )
        return best_entries, best_score

    def _sim_traits(self, units: Sequence[SimUnit], state: MatchShadowState | None) -> dict[str, int] | None:
        """Build total counts for bonus traits on the candidate board, including emblems."""
        bonuses = Counter(getattr(self, "_active_dummy_traits", ()) or getattr(state, "dummy_traits", ()))
        if getattr(state, "ruler", None) == "barbarian_king":
            bonuses["clan"] += 1
        if getattr(state, "ruler", None) == "goblin_queen":
            bonuses["goblin"] += 1
        if not bonuses:
            return None
        seen = set()
        for u in units:
            if u.is_building or u.troop_id not in TROOPS:
                continue
            natural = TROOPS[u.troop_id].traits
            if u.troop_id not in seen:
                seen.add(u.troop_id)
                for trait in natural:
                    if trait in bonuses:
                        bonuses[trait] += 1
            for item in u.items:
                trait = get_item(item).granted_trait
                if trait in bonuses and trait not in natural:
                    bonuses[trait] += 1
        return dict(bonuses)

    def _sim_winrate_gain(
        self,
        before_board: Mapping[HexCoord, OwnedUnit],
        after_board: Mapping[HexCoord, OwnedUnit],
        *,
        obs: ScreenObservation | None = None,
        state: MatchShadowState | None = None,
        assassin_threat: bool = False,
    ) -> float:
        """Estimate combat winrate gain (after - before) via mt_sim across scouted/meta opponents."""
        special_tiles = _effective_special_tiles(obs, state)
        arena_mod = _effective_arena_modifier(obs, state) or None

        def _board_to_sim_list(bmap: Mapping[HexCoord, OwnedUnit]) -> list[SimUnit]:
            out_u: list[SimUnit] = []
            for coord, u in bmap.items():
                is_bldg = _is_board_modifier(u.troop_id)
                tid = _normalize_id(u.troop_id)
                if not is_bldg and tid not in TROOPS:
                    continue
                it_norm = _normalize_id(u.item_id)
                items_t = (it_norm,) if it_norm in ITEMS else ()
                tile_t = _normalize_id(special_tiles.get(coord)) if special_tiles else ""
                out_u.append(
                    SimUnit(
                        troop_id=tid,
                        stars=_clamp_stars(u.stars),
                        coord=(coord.row, coord.col),
                        items=items_t,
                        tile=tile_t or None,
                        is_building=is_bldg,
                    )
                )
            return out_u

        before_sim = _board_to_sim_list(before_board)
        after_sim = _board_to_sim_list(after_board)
        if not before_sim or not after_sim:
            return 0.0

        opp_boards: list[list[SimUnit]] = []
        if (obs is not None and obs.scouted_board_slots
                and (state is None or state.ruler != "dagger_duchess" or complete_scout(obs))):
            scouted_tiles = getattr(obs, "scouted_special_tiles", None) or {}
            scout_units: list[SimUnit] = []
            for o_coord, sr in obs.scouted_board_slots.items():
                if not sr.occupied:
                    continue
                o_tid = _normalize_id(sr.troop_id)
                is_bldg = _is_board_modifier(o_tid)
                if o_tid not in TROOPS and not is_bldg:
                    continue
                o_tile = _normalize_id(scouted_tiles.get(o_coord)) if scouted_tiles else ""
                scout_units.append(
                    SimUnit(
                        troop_id=o_tid,
                        stars=_clamp_stars(sr.stars),
                        coord=(o_coord.row, o_coord.col),
                        tile=o_tile or None,
                        items=_scout_items(sr),
                        is_building=is_bldg,
                    )
                )
            if len(scout_units) >= max(1, min(2, len(before_sim) - 1)):
                opp_boards.append(scout_units)

        if not opp_boards:
            real_stars = sorted(
                _clamp_stars(u.stars)
                for u in before_board.values()
                if not _is_board_modifier(u.troop_id)
            )
            peer_star = real_stars[len(real_stars) // 2] if real_stars else 2
            cap_k = max(2, min(6, len(real_stars) if real_stars else len(before_sim)))
            benchmarks = (
                ("mega_knight", "boss_bandit", "bandit", "mini_pekka", "magic_archer", "firecracker"),
                ("giant", "valkyrie", "pekka", "archer_queen", "archer", "dark_prince"),
                ("mega_knight", "knight", "royal_ghost", "skeleton_king", "witch", "princess"),
            )
            for b_tids in benchmarks:
                b_owned = [OwnedUnit(t, peer_star) for t in b_tids[:cap_k]]
                b_placed = self._optimal_board_assignment(b_owned, assassin_threat=False)
                opp_boards.append(
                    [
                        SimUnit(troop_id=u.troop_id, stars=u.stars, coord=(c.row, c.col))
                        for c, u in sorted(b_placed.items())
                    ]
                )

        n_rolls = 10 if len(opp_boards) == 1 else 8
        wr_before_sum = 0.0
        wr_after_sum = 0.0
        for idx_b, opp_u in enumerate(opp_boards):
            seed_base = 7001 + idx_b * 997
            est_b = estimate_matchup(
                before_sim, opp_u, n_rollouts=n_rolls, modifier=arena_mod, seed=seed_base,
                our_traits=self._sim_traits(before_sim, state),
            )
            est_a = estimate_matchup(
                after_sim, opp_u, n_rollouts=n_rolls, modifier=arena_mod, seed=seed_base,
                our_traits=self._sim_traits(after_sim, state),
            )
            wr_before_sum += est_b.win_prob
            wr_after_sum += est_a.win_prob

        return (wr_after_sum - wr_before_sum) / len(opp_boards)

    def _allows_2star_to_1star_swap(
        self,
        before_board_map: Mapping[HexCoord, OwnedUnit],
        after_board_map: Mapping[HexCoord, OwnedUnit],
        opt_after: Mapping[HexCoord, OwnedUnit],
        b_unit: OwnedUnit,
        *,
        obs: ScreenObservation | None = None,
        state: MatchShadowState | None = None,
        assassin_threat: bool = False,
    ) -> bool:
        """Require major 4/4+ trait milestone or urgent 0->1 frontline tank PLUS >= +12% mt_sim winrate gain."""
        dummy_trs = self._effective_dummy_traits(state, obs)

        def _count_traits_and_front(bmap: Mapping[HexCoord, OwnedUnit]) -> tuple[Counter[str], int]:
            tc: Counter[str] = Counter()
            for d_tr in dummy_trs:
                tc[d_tr] += 1
            seen_t: set[str] = set()
            front = 0
            for u in bmap.values():
                if _is_board_modifier(u.troop_id):
                    continue
                sp = get_troop(u.troop_id)
                if sp.position_role in ("front_tank", "front_bruiser"):
                    front += 1
                nat = set(sp.traits)
                if sp.troop_id != "unknown" and sp.troop_id not in seen_t:
                    seen_t.add(sp.troop_id)
                    for tr in nat:
                        tc[tr] += 1
                if u.item_id:
                    it = get_item(u.item_id)
                    if it.kind == "emblem" and it.granted_trait in TRAITS and it.granted_trait not in nat:
                        tc[it.granted_trait] += 1
            return tc, front

        before_tc, before_front = _count_traits_and_front(before_board_map)
        after_tc, after_front = _count_traits_and_front(after_board_map)

        unlocks_major_trait = False
        for tr, after_c in after_tc.items():
            before_c = before_tc.get(tr, 0)
            if after_c > before_c and after_c >= 4 and tr in TRAITS:
                if any(before_c < th <= after_c and th >= 4 for th in TRAITS[tr].thresholds):
                    unlocks_major_trait = True
                    break

        urgent_frontline = before_front == 0 and after_front >= 1
        if not (unlocks_major_trait or urgent_frontline):
            return False

        b_has_emblem = bool(b_unit.item_id and get_item(b_unit.item_id).kind == "emblem")
        if b_has_emblem and unlocks_major_trait:
            return True

        opt_before = self._optimal_board_assignment(
            [u for u in before_board_map.values() if not _is_board_modifier(u.troop_id)],
            assassin_threat=assassin_threat,
        )
        modifiers_fixed = {
            c: u for c, u in before_board_map.items() if _is_board_modifier(u.troop_id)
        }
        full_before = dict(modifiers_fixed)
        full_before.update(opt_before)
        full_after = dict(modifiers_fixed)
        full_after.update(opt_after)

        wr_gain = self._sim_winrate_gain(
            full_before,
            full_after,
            obs=obs,
            state=state,
            assassin_threat=assassin_threat,
        )
        return wr_gain >= 0.12

    def _swap_target_score(self, units, subset_score, *, ruler, assassin_threat, special_tiles):
        """Compare a proposed roster on the same scale as the current board.

        The branch-and-bound score excludes the network and uses unit coefficients.
        NNUE trains on differences, so its absolute zero has no meaning in a swap.
        """
        cfg = self.tuning
        if (not special_tiles
                and (self._nnue_model is None or cfg.nnue_blend_weight <= 0.)
                and cfg.star_power_weight == cfg.trait_synergy_weight == cfg.frontline_balance_weight == 1.):
            return subset_score
        return self.evaluate_board(
            self._optimal_board_assignment(units, assassin_threat=assassin_threat),
            ruler=ruler, assassin_threat=assassin_threat, special_tiles=special_tiles,
        )

    def _priority_1_deploy(
        self,
        state: MatchShadowState,
        effective_cap: int,
        best_subset_entries: list[tuple[str, HexCoord | int, OwnedUnit]],
        best_subset_opt_score: float,
        obs: ScreenObservation | None = None,
        *,
        assassin_threat: bool | None = None,
        effective_hp: int | None = None,
    ) -> BotAction | None:
        if assassin_threat is None:
            assassin_threat = self._has_assassin_threat(state)
        real_board_items = [
            (coord, unit)
            for coord, unit in state.board.items()
            if not _is_board_modifier(unit.troop_id)
        ]
        board_count = len(real_board_items)
        best_ids = {id(e[2]) for e in best_subset_entries}
        bench_entries = [
            (idx, unit)
            for idx, unit in enumerate(state.bench)
            if unit is not None and not _is_board_modifier(unit.troop_id)
        ]
        obs_within_cap = (
            obs is not None
            and obs.team_deployed is not None
            and obs.team_deployed <= effective_cap
        )

        def _live_board_stars(coord: HexCoord, unit: OwnedUnit) -> int:
            mem_s = _clamp_stars(unit.stars)
            if obs is None:
                return mem_s
            obs_r = obs.board_slots.get(coord)
            if (
                obs_r is not None
                and obs_r.occupied
                and obs_r.stars is not None
                and 1 <= obs_r.stars <= 4
            ):
                return max(mem_s, int(obs_r.stars))
            return mem_s

        # Case 1: Over-cap -> move excess/weakest board unit to an empty bench slot
        arena_mod = _effective_arena_modifier(obs, state)
        special_tiles = _effective_special_tiles(obs, state)
        if board_count > effective_cap and not obs_within_cap:
            non_kept = [
                (coord, unit)
                for coord, unit in real_board_items
                if id(unit) not in best_ids
            ]
            candidates = non_kept if non_kept else real_board_items
            # Hard star-dominance guard: NEVER bench a >= 3* unit if ANY < 3* unit is on board!
            under_3_all = [
                cu for cu in real_board_items if _live_board_stars(cu[0], cu[1]) < 3
            ]
            if under_3_all:
                under_3_cand = [
                    cu for cu in candidates if _live_board_stars(cu[0], cu[1]) < 3
                ]
                candidates = under_3_cand if under_3_cand else under_3_all
                # Prefer benching a 1* board unit over a 2* board unit unless keeping all 1* units
                # satisfies the strict 2* -> 1* major-milestone + >= +12% sim winrate rule!
                one_star_all = [
                    cu for cu in under_3_all if _live_board_stars(cu[0], cu[1]) == 1
                ]
                one_star_cand = [
                    cu for cu in candidates if _live_board_stars(cu[0], cu[1]) == 1
                ]
                if one_star_cand:
                    candidates = one_star_cand
                elif one_star_all:
                    cand_2_hex, cand_2_u = min(
                        candidates,
                        key=lambda cu: (
                            _live_board_stars(cu[0], cu[1]),
                            get_troop(cu[1].troop_id).base_power,
                        ),
                    )
                    cand_1_hex, cand_1_u = min(
                        one_star_all,
                        key=lambda cu: get_troop(cu[1].troop_id).base_power,
                    )
                    board_keep_2 = {
                        c: OwnedUnit(u.troop_id, _live_board_stars(c, u), u.item_id)
                        for c, u in real_board_items
                        if c != cand_1_hex
                    }
                    board_keep_1 = {
                        c: OwnedUnit(u.troop_id, _live_board_stars(c, u), u.item_id)
                        for c, u in real_board_items
                        if c != cand_2_hex
                    }
                    opt_keep_1 = self._optimal_board_assignment(
                        list(board_keep_1.values()), assassin_threat=assassin_threat
                    )
                    if not self._allows_2star_to_1star_swap(
                        board_keep_2,
                        board_keep_1,
                        opt_keep_1,
                        cand_1_u,
                        obs=obs,
                        state=state,
                        assassin_threat=assassin_threat,
                    ):
                        candidates = one_star_all
            weak_hex, weak_unit = min(
                candidates,
                key=lambda cu: (
                    _live_board_stars(cu[0], cu[1]),
                    get_troop(cu[1].troop_id).base_power,
                ),
            )
            if bool(getattr(obs, "bench_full_banner", False)):
                empty_slots: list[int] = []
            else:
                empty_slots = [
                    idx
                    for idx, u in enumerate(state.bench)
                    if u is None
                    and not (
                        obs is not None
                        and idx < len(obs.bench_slots)
                        and obs.bench_slots[idx].occupied
                    )
                ]
            if empty_slots:
                if arena_mod == "echo_bench" and 4 in empty_slots and (
                    _live_board_stars(weak_hex, weak_unit) >= 2
                    or get_troop(weak_unit.troop_id).cost >= 4
                ):
                    empty_slot: int | None = 4
                elif arena_mod == "pandoras_bench":
                    non_b4 = [s for s in empty_slots if s != 4]
                    if non_b4:
                        empty_slot = non_b4[0]
                    else:
                        w_tid = _normalize_id(weak_unit.troop_id)
                        w_stars = _live_board_stars(weak_hex, weak_unit)
                        has_partner = any(
                            _normalize_id(u.troop_id) == w_tid and c != weak_hex
                            for c, u in real_board_items
                        ) or any(
                            u is not None and _normalize_id(u.troop_id) == w_tid
                            for u in state.bench
                        )
                        empty_slot = None if (w_stars >= 3 or has_partner) else 4
                else:
                    empty_slot = empty_slots[0]
                if empty_slot is not None:
                    return BotAction(
                        kind=ActionKind.BOARD_TO_BENCH,
                        source_hex=weak_hex,
                        bench_slot=empty_slot,
                        reason=f"Board over cap ({board_count}>{effective_cap}); benching {weak_unit.troop_id}",
                    )
            return None

        # Case 2: Under-cap and bench has units -> deploy best bench unit to best empty hex
        obs_already_at_cap = (
            obs is not None
            and obs.team_deployed is not None
            and obs.team_deployed >= effective_cap
            and board_count >= 1
        )
        if board_count < effective_cap and bench_entries and not obs_already_at_cap:
            ranked_meta_deploy = self.score_meta_archetypes(state, obs=obs)
            top_core_set = (
                frozenset(ranked_meta_deploy[0][0].core_troops)
                if ranked_meta_deploy
                else frozenset()
            )
            in_best_bench = [
                (int(e[1]), e[2])
                for e in best_subset_entries
                if e[0] == "bench"
            ]
            if in_best_bench:
                b_slot, b_unit = max(
                    in_best_bench,
                    key=lambda su: (
                        _clamp_stars(su[1].stars),
                        1 if _normalize_id(su[1].troop_id) in top_core_set else 0,
                        get_troop(su[1].troop_id).base_power,
                    ),
                )
            else:
                b_slot, b_unit = max(
                    bench_entries,
                    key=lambda su: (
                        _clamp_stars(su[1].stars),
                        1 if _normalize_id(su[1].troop_id) in top_core_set else 0,
                        get_troop(su[1].troop_id).base_power,
                    ),
                )

            b_pg = _unit_pos_group(b_unit.troop_id, b_unit.item_id, assassins_active=False)
            occupied_live = (
                {coord for coord, sr in obs.board_slots.items() if sr.occupied}
                if (obs is not None and obs.board_slots)
                else set()
            )
            empty_hexes = [
                coord
                for coord in ALL_HEXES
                if coord not in state.board and coord not in occupied_live
            ]
            if not empty_hexes:
                empty_hexes = [coord for coord in ALL_HEXES if coord not in state.board]
            cand_hexes = empty_hexes
            if b_pg in (PG_LINE_CARRY, PG_MAIN_CARRY):
                back_hexes = [h for h in empty_hexes if h.row >= 2]
                safe_back = [
                    h
                    for h in back_hexes
                    if _normalize_id(special_tiles.get(h)) not in ("jump", "cursed")
                ]
                if safe_back:
                    cand_hexes = safe_back
                elif back_hexes:
                    cand_hexes = back_hexes
                else:
                    safe_any = [
                        h
                        for h in empty_hexes
                        if _normalize_id(special_tiles.get(h)) not in ("jump", "cursed")
                    ]
                    if safe_any:
                        cand_hexes = safe_any
            elif b_pg in (PG_MAIN_TANK, PG_FRONT_BRUISER):
                front_hexes = [
                    h
                    for h in empty_hexes
                    if h.row <= 1 or _normalize_id(special_tiles.get(h)) == "jump"
                ]
                if b_pg == PG_MAIN_TANK and front_hexes:
                    non_invis = [
                        h
                        for h in front_hexes
                        if _normalize_id(special_tiles.get(h)) != "invisibility"
                    ]
                    if non_invis:
                        front_hexes = non_invis
                has_front_anchor = any(
                    _unit_pos_group(u.troop_id, u.item_id) in (PG_MAIN_TANK, PG_FRONT_BRUISER)
                    and c.row <= 1
                    for c, u in real_board_items
                )
                has_carry_board = any(
                    _unit_pos_group(u.troop_id, u.item_id) in (PG_LINE_CARRY, PG_MAIN_CARRY)
                    for _, u in real_board_items
                )
                has_corner_bait = any(
                    c in (HexCoord(3, 0), HexCoord(3, 4))
                    and _unit_pos_group(u.troop_id, u.item_id) in (PG_MAIN_TANK, PG_FRONT_BRUISER)
                    for c, u in real_board_items
                )
                if assassin_threat and has_front_anchor and has_carry_board and not has_corner_bait:
                    allowed_front = [
                        h
                        for h in empty_hexes
                        if h.row <= 1
                        or h in (HexCoord(3, 0), HexCoord(3, 4))
                        or _normalize_id(special_tiles.get(h)) == "jump"
                    ]
                    if allowed_front:
                        cand_hexes = allowed_front
                elif front_hexes:
                    cand_hexes = front_hexes
            elif b_pg == PG_FLANK_ASSASSIN:
                non_cursed = [
                    h
                    for h in empty_hexes
                    if _normalize_id(special_tiles.get(h)) != "cursed"
                ]
                if non_cursed:
                    cand_hexes = non_cursed

            best_hex: HexCoord | None = None
            best_score = -1e9
            for coord in cand_hexes:
                sim = dict(state.board)
                sim[coord] = b_unit
                score = self.evaluate_board(
                    sim,
                    ruler=state.ruler,
                    assassin_threat=assassin_threat,
                    special_tiles=special_tiles,
                )
                if score > best_score:
                    best_score = score
                    best_hex = coord

            if best_hex is not None:
                return BotAction(
                    kind=ActionKind.BENCH_TO_BOARD,
                    bench_slot=b_slot,
                    target_hex=best_hex,
                    expected_troop=b_unit.troop_id, expected_stars=b_unit.stars,
                    reason=f"Deploying {b_unit.troop_id} to fill team cap ({board_count}/{effective_cap})",
                )

        # Case 3: At cap and bench has units -> swap only if symmetric composition gain > SWAP_HYSTERESIS
        if board_count == effective_cap and bench_entries:
            eff_hp = (
                effective_hp
                if effective_hp is not None
                else (
                    obs.player_hp
                    if (obs is not None and obs.player_hp is not None)
                    else state.player_hp
                )
            )
            eff_round = (
                obs.round_number
                if (obs is not None and obs.round_number is not None)
                else state.round_number
            )

            def unit_sig(u: OwnedUnit) -> tuple[str, int, str]:
                return (_normalize_id(u.troop_id), _clamp_stars(u.stars), _normalize_id(u.item_id))

            eff_board_map: dict[HexCoord, OwnedUnit] = {
                coord: (
                    OwnedUnit(u.troop_id, _live_board_stars(coord, u), u.item_id)
                    if not _is_board_modifier(u.troop_id)
                    else u
                )
                for coord, u in state.board.items()
            }
            eff_real_board_items = [
                (coord, eff_board_map[coord]) for coord, _ in real_board_items
            ]
            eff_best_units = [
                eff_board_map[e[1]]
                if (e[0] == "board" and isinstance(e[1], HexCoord) and e[1] in eff_board_map)
                else e[2]
                for e in best_subset_entries
            ]

            current_sigs = Counter(unit_sig(u) for _, u in eff_real_board_items)
            best_sigs = Counter(unit_sig(u) for u in eff_best_units)
            if current_sigs == best_sigs:
                return None

            current_opt_score = self.evaluate_board(
                self._optimal_board_assignment(
                    [u for _, u in eff_real_board_items], assassin_threat=assassin_threat
                ),
                ruler=state.ruler,
                assassin_threat=assassin_threat,
                special_tiles=special_tiles,
            )
            best_subset_cmp_score = self._swap_target_score(
                eff_best_units, best_subset_opt_score, ruler=state.ruler,
                assassin_threat=assassin_threat, special_tiles=special_tiles,
            )
            if best_subset_cmp_score > current_opt_score + SWAP_HYSTERESIS:
                bench_in = [(int(e[1]), e[2]) for e in best_subset_entries if e[0] == "bench"]
                board_out = [
                    (coord, eff_board_map[coord])
                    for coord, raw_u in real_board_items
                    if id(raw_u) not in best_ids
                ]
                if bench_in and board_out:
                    use_swap_memory = obs is not None and obs.time_left is not None
                    total_owned_star_sum = sum(
                        _clamp_stars(u.stars) * _clamp_stars(u.stars)
                        for _, u in eff_real_board_items
                    ) + sum(
                        _clamp_stars(u.stars) * _clamp_stars(u.stars)
                        for _, u in bench_entries
                    )
                    last_swap = self._last_case3_swap
                    board_tid_counts = Counter(
                        _normalize_id(u.troop_id)
                        for _, u in eff_real_board_items
                        if _normalize_id(u.troop_id) in TROOPS
                    )

                    best_pair: tuple[int, HexCoord, OwnedUnit, OwnedUnit] | None = None
                    best_pair_score = -1e9
                    best_pair_rank = -1e9
                    for b_slot, b_unit in bench_in:
                        b_stars = _clamp_stars(b_unit.stars)
                        b_tid = _normalize_id(b_unit.troop_id)
                        b_role = get_troop(b_tid).position_role
                        b_has_emblem = bool(
                            b_unit.item_id and get_item(b_unit.item_id).kind == "emblem"
                        )
                        for out_hex, out_unit in board_out:
                            if unit_sig(b_unit) == unit_sig(out_unit):
                                continue
                            out_tid = _normalize_id(out_unit.troop_id)
                            if b_tid not in TROOPS or out_tid not in TROOPS:
                                # Transient unlabelled slots during a merge cannot justify a swap.
                                continue
                            if b_tid == out_tid and b_stars < out_unit.stars:
                                continue
                            is_duplicate_board_copy = bool(
                                out_tid in TROOPS
                                and board_tid_counts.get(out_tid, 0) >= 2
                                and b_tid != out_tid
                                and b_tid not in board_tid_counts
                                and any(
                                    c2 != out_hex
                                    and _normalize_id(u2.troop_id) == out_tid
                                    and _clamp_stars(u2.stars) >= _clamp_stars(out_unit.stars)
                                    for c2, u2 in eff_real_board_items
                                )
                            )
                            if (
                                not is_duplicate_board_copy
                                and use_swap_memory
                                and last_swap is not None
                                and b_tid not in ("", "unknown")
                                and out_tid not in ("", "unknown")
                                and last_swap[0] == b_tid
                                and last_swap[1] == out_tid
                                and last_swap[2] == eff_round
                                and last_swap[3] == total_owned_star_sum
                            ):
                                continue
                            eff_out_stars = _clamp_stars(out_unit.stars)
                            # Hard >=3* board star-dominance: NEVER swap out a 3* or 4* unit for a 1*/2* (or lower-star) unit!
                            if eff_out_stars >= 3 and (b_stars < 3 or b_stars < eff_out_stars):
                                continue
                            sim = dict(eff_board_map)
                            sim[out_hex] = b_unit
                            opt_sim = self._optimal_board_assignment(
                                list(sim.values()), assassin_threat=assassin_threat
                            )
                            score = self.evaluate_board(
                                opt_sim,
                                ruler=state.ruler,
                                assassin_threat=assassin_threat,
                                special_tiles=special_tiles,
                            )
                            req_hyst = 0.0 if is_duplicate_board_copy else SWAP_HYSTERESIS
                            if (
                                not is_duplicate_board_copy
                                and eff_out_stars >= 2
                                and b_stars == eff_out_stars
                                and get_troop(out_tid).cost >= 5
                                and get_troop(b_tid).cost <= 2
                                and not b_has_emblem
                            ):
                                req_hyst = SWAP_HYSTERESIS + 8.0
                            if score <= current_opt_score + req_hyst:
                                continue
                            if eff_out_stars == 2 and b_stars == 1 and not is_duplicate_board_copy:
                                if not b_has_emblem and score <= current_opt_score + 16.0:
                                    continue
                                if not self._allows_2star_to_1star_swap(
                                    eff_board_map,
                                    sim,
                                    opt_sim,
                                    b_unit,
                                    obs=obs,
                                    state=state,
                                    assassin_threat=assassin_threat,
                                ):
                                    continue
                            row_tie_bonus = (
                                4.0
                                if (
                                    (b_role == "back_carry" and out_hex.row >= 2)
                                    or (
                                        b_role in ("front_tank", "front_bruiser", "flank_assassin")
                                        and out_hex.row <= 1
                                    )
                                )
                                else 0.0
                            )
                            meta_tie = 0.25 * (
                                self.meta_archetype_subset_bonus(list(sim.values()), state, obs=obs)
                                - self.meta_archetype_subset_bonus(
                                    list(eff_board_map.values()), state, obs=obs
                                )
                            )
                            rank_score = score + row_tie_bonus + meta_tie
                            if rank_score > best_pair_rank:
                                best_pair_rank = rank_score
                                best_pair_score = score
                                best_pair = (b_slot, out_hex, b_unit, out_unit)
                    if (
                        best_pair is not None
                        and best_pair_score > current_opt_score + SWAP_HYSTERESIS
                    ):
                        b_slot, out_hex, b_unit, out_unit = best_pair
                        if use_swap_memory:
                            in_tid = _normalize_id(b_unit.troop_id)
                            out_tid = _normalize_id(out_unit.troop_id)
                            if in_tid not in ("", "unknown") and out_tid not in ("", "unknown"):
                                self._last_case3_swap = (
                                    out_tid,
                                    in_tid,
                                    eff_round,
                                    total_owned_star_sum,
                                )
                        return BotAction(
                            kind=ActionKind.BENCH_TO_BOARD,
                            bench_slot=b_slot,
                            target_hex=out_hex,
                            expected_troop=b_unit.troop_id, expected_stars=b_unit.stars,
                            reason=f"Swapping stronger {b_unit.troop_id} onto board for {out_unit.troop_id}",
                        )
        return None

    def _can_afford(
        self,
        offer: ShopOffer,
        effective_elixir: int | None,
        *,
        arena_mod: str = "",
        first_free_available: bool = False,
    ) -> bool:
        if arena_mod == "first_free" and first_free_available:
            known_troop = _normalize_id(offer.troop_id) in TROOPS
            valid_cost = (
                isinstance(offer.cost, int)
                and not isinstance(offer.cost, bool)
                and offer.cost in (2, 3, 4, 5)
            )
            return bool(known_troop or offer.has_upgrade_arrow or valid_cost or offer.affordable)
        if effective_elixir is None:
            if not offer.affordable:
                return False
            if not (
                isinstance(offer.cost, int)
                and not isinstance(offer.cost, bool)
                and offer.cost in (2, 3, 4, 5)
            ):
                return False
            if arena_mod == "mystery_shop" and offer.slot == 2 and offer.cost == 3:
                return True
            known_troop = _normalize_id(offer.troop_id) in TROOPS
            return known_troop or bool(offer.has_upgrade_arrow)
        if offer.cost is not None:
            return effective_elixir >= offer.cost
        return bool(offer.affordable)

    @staticmethod
    def _has_max_star_copy(
        norm_id: str,
        state: MatchShadowState,
        obs: ScreenObservation | None = None,
    ) -> bool:
        """Return True if a 4-star (max-star, non-mergeable) copy of `norm_id` already exists."""
        if not norm_id or norm_id not in TROOPS:
            return False
        for coord, u in state.board.items():
            if _is_board_modifier(u.troop_id):
                continue
            mem_tid = _normalize_id(u.troop_id)
            sr = obs.board_slots.get(coord) if (obs is not None and obs.board_slots) else None
            live_occ = bool(sr is not None and sr.occupied)
            live_tid = _normalize_id(sr.troop_id) if live_occ else ""
            if mem_tid == norm_id or (mem_tid in ("", "unknown") and live_tid == norm_id):
                if _clamp_stars(u.stars) >= 4:
                    return True
                if (
                    live_occ
                    and sr is not None
                    and sr.stars is not None
                    and int(sr.stars) >= 4
                    and live_tid in ("", "unknown", norm_id)
                ):
                    return True
        if obs is not None and obs.board_slots:
            for sr in obs.board_slots.values():
                if (
                    sr.occupied
                    and _normalize_id(sr.troop_id) == norm_id
                    and sr.stars is not None
                    and int(sr.stars) >= 4
                ):
                    return True
        for idx, u in enumerate(state.bench):
            sr = (
                obs.bench_slots[idx]
                if (obs is not None and idx < len(obs.bench_slots))
                else None
            )
            live_occ = bool(sr is not None and sr.occupied)
            live_tid = _normalize_id(sr.troop_id) if live_occ else ""
            if u is not None and not _is_board_modifier(u.troop_id):
                mem_tid = _normalize_id(u.troop_id)
                if mem_tid == norm_id or (mem_tid in ("", "unknown") and live_tid == norm_id):
                    if _clamp_stars(u.stars) >= 4:
                        return True
                    if (
                        live_occ
                        and sr is not None
                        and sr.stars is not None
                        and int(sr.stars) >= 4
                        and live_tid in ("", "unknown", norm_id)
                    ):
                        return True
            if live_occ and live_tid == norm_id and sr is not None and sr.stars is not None:
                if int(sr.stars) >= 4:
                    return True
        return False

    def _can_buy_into_full_bench(
        self,
        offer: ShopOffer,
        state: MatchShadowState,
        obs: ScreenObservation | None,
        *,
        buy_stars: int = 1,
    ) -> bool:
        """Strict full-bench merge check: requires an actual confirmed <4* copy matching `buy_stars`."""
        if buy_stars < 1 or buy_stars >= 4:
            return False
        norm_id = _normalize_id(offer.troop_id)
        if not norm_id or norm_id not in TROOPS:
            return False
        if self._has_max_star_copy(norm_id, state, obs):
            return False

        for coord, u in state.board.items():
            if _is_board_modifier(u.troop_id):
                continue
            mem_tid = _normalize_id(u.troop_id)
            sr = obs.board_slots.get(coord) if (obs is not None and obs.board_slots) else None
            live_occ = bool(sr is not None and sr.occupied)
            live_tid = _normalize_id(sr.troop_id) if live_occ else ""
            eff_tid = mem_tid if mem_tid in TROOPS else (live_tid if live_tid in TROOPS else "")
            if eff_tid != norm_id:
                continue
            if live_occ and live_tid in TROOPS and live_tid != norm_id and not offer.has_upgrade_arrow:
                continue
            eff_stars = _clamp_stars(u.stars)
            if (
                live_occ
                and sr is not None
                and sr.stars is not None
                and 1 <= sr.stars <= 4
                and live_tid in ("", "unknown", norm_id)
            ):
                eff_stars = max(eff_stars, int(sr.stars))
            if eff_stars == buy_stars and eff_stars < 4:
                return True

        if obs is not None and obs.board_slots:
            for coord, sr in obs.board_slots.items():
                if coord in state.board or not sr.occupied:
                    continue
                if _normalize_id(sr.troop_id) == norm_id:
                    st = int(sr.stars) if (sr.stars is not None and 1 <= sr.stars <= 4) else 1
                    if st == buy_stars and st < 4:
                        return True

        for idx in range(BENCH_SIZE):
            u = state.bench[idx] if idx < len(state.bench) else None
            sr = (
                obs.bench_slots[idx]
                if (obs is not None and idx < len(obs.bench_slots))
                else None
            )
            live_occ = bool(sr is not None and sr.occupied)
            live_tid = _normalize_id(sr.troop_id) if live_occ else ""
            if u is not None and not _is_board_modifier(u.troop_id):
                mem_tid = _normalize_id(u.troop_id)
                eff_tid = mem_tid if mem_tid in TROOPS else (live_tid if live_tid in TROOPS else "")
                if eff_tid == norm_id:
                    if not (
                        live_occ
                        and live_tid in TROOPS
                        and live_tid != norm_id
                        and not offer.has_upgrade_arrow
                    ):
                        eff_stars = _clamp_stars(u.stars)
                        if (
                            live_occ
                            and sr is not None
                            and sr.stars is not None
                            and 1 <= sr.stars <= 4
                            and live_tid in ("", "unknown", norm_id)
                        ):
                            eff_stars = max(eff_stars, int(sr.stars))
                        if eff_stars == buy_stars and eff_stars < 4:
                            return True
            elif u is None and live_occ and live_tid == norm_id:
                st = (
                    int(sr.stars)
                    if (sr is not None and sr.stars is not None and 1 <= sr.stars <= 4)
                    else 1
                )
                if st == buy_stars and st < 4:
                    return True

        return False

    def _will_offer_merge(
        self,
        offer: ShopOffer,
        state: MatchShadowState,
        *,
        buy_stars: int = 1,
        obs: ScreenObservation | None = None,
    ) -> bool:
        if buy_stars < 1 or buy_stars >= 4:
            return False
        norm_id = _normalize_id(offer.troop_id)
        if not norm_id or norm_id not in TROOPS:
            if obs is not None and self._is_bench_full(obs, state):
                return False
            return bool(buy_stars == 1 and offer.has_upgrade_arrow)
        if self._has_max_star_copy(norm_id, state, obs):
            return False
        if obs is not None and self._is_bench_full(obs, state):
            return self._can_buy_into_full_bench(offer, state, obs, buy_stars=buy_stars)
        if self._can_buy_into_full_bench(offer, state, obs, buy_stars=buy_stars):
            return True
        if buy_stars == 1 and offer.has_upgrade_arrow:
            return True
        return False

    _will_merge_on_buy = _will_offer_merge

    def _simulate_buy_value(
        self,
        offer: ShopOffer,
        state: MatchShadowState,
        *,
        effective_cap: int,
        current_best_score: float,
        current_best_rank: tuple[float, int] | None = None,
        subset_ctx: _SubsetSearchContext | None = None,
        pool_maps: tuple[dict[str, int], dict[str, int], dict[str, int]] | None = None,
        effective_round: int | None = None,
        arena_mod: str = "",
        first_free_active: bool = False,
        first_choice_active: bool = False,
        belief: BeliefPoolTracker | None = None,
        obs: ScreenObservation | None = None,
    ) -> tuple[float, bool]:
        self._last_sim_board_delta = 0.0
        self._last_sim_denial_val = 0.0
        self._last_sim_trait_matches = 0
        self._last_sim_max_merged_stars = 0
        self._last_sim_progress3 = False
        buy_stars = 2 if first_choice_active else 1
        will_merge = self._will_offer_merge(offer, state, buy_stars=buy_stars, obs=obs)
        norm_id = _normalize_id(offer.troop_id)
        cost = (
            offer.cost
            if offer.cost is not None
            else (TROOPS[norm_id].cost if norm_id in TROOPS else 2)
        )
        assassin_threat = (
            subset_ctx.assassin_threat
            if subset_ctx is not None
            else self._has_assassin_threat(state)
        )

        if norm_id in TROOPS:
            is_duchess_merge_v2 = self._is_duchess_merge_v2(state)
            cur_round_sim = effective_round if effective_round is not None else state.round_number
            if pool_maps is None:
                pool_maps = self._compute_pool_maps(state)
            owned_copies_map, max_stars_map, opp_taken_map = pool_maps
            duchess_scout_fresh = True
            if is_duchess_merge_v2:
                opp_taken_map, _, duchess_scout_fresh = self._decay_opp_taken_for_duchess(
                    state, opp_taken_map, cur_round_sim, obs
                )
            remaining_pool, copies_needed, opp_taken = self._remaining_pool_and_needed(
                norm_id, owned_copies_map, max_stars_map, opp_taken_map
            )
            if belief is not None and (not is_duchess_merge_v2 or duchess_scout_fresh):
                hard_rem = belief.remaining_copies(norm_id, include_hidden=False)
                remaining_pool = min(remaining_pool, max(0, int(round(hard_rem))))
            max_star_owned = max_stars_map.get(norm_id, 0)
            if max_star_owned >= 4 or self._has_max_star_copy(norm_id, state, obs):
                max_star_owned = max(4, max_star_owned)
                will_merge = False

            all_owned = [
                u for u in state.board.values() if not _is_board_modifier(u.troop_id)
            ] + [
                u for u in state.bench if u is not None and not _is_board_modifier(u.troop_id)
            ]
            n_old = len(all_owned)
            new_unit = OwnedUnit(norm_id, buy_stars, None)

            star_counts = [0, 0, 0, 0]
            has_same_troop = False
            for u in all_owned:
                if _normalize_id(u.troop_id) == norm_id:
                    has_same_troop = True
                    st = _clamp_stars(u.stars)
                    if 1 <= st <= 3:
                        star_counts[st] += 1

            if max_star_owned >= 4:
                can_cascade = False
            elif buy_stars == 2:
                can_cascade = has_same_troop and (star_counts[2] >= 1 or star_counts[3] >= 2)
            else:
                can_cascade = has_same_troop and (
                    star_counts[1] >= 1 or star_counts[2] >= 2 or star_counts[3] >= 2
                )
            did_merge = False
            merges_done = 0
            max_merged_stars = 0
            sim_state: MatchShadowState | None = None

            if can_cascade:
                sim_board = {
                    coord: OwnedUnit(u.troop_id, _clamp_stars(u.stars), u.item_id)
                    for coord, u in state.board.items()
                    if not _is_board_modifier(u.troop_id)
                }
                sim_bench = [
                    OwnedUnit(u.troop_id, _clamp_stars(u.stars), u.item_id)
                    for u in state.bench
                    if u is not None and not _is_board_modifier(u.troop_id)
                ]
                sim_bench.append(new_unit)

                merged = True
                while merged:
                    merged = False
                    for star in (1, 2, 3):
                        board_matches = [
                            c
                            for c, u in sim_board.items()
                            if _normalize_id(u.troop_id) == norm_id and u.stars == star
                        ]
                        bench_matches = [
                            i
                            for i, u in enumerate(sim_bench)
                            if _normalize_id(u.troop_id) == norm_id and u.stars == star
                        ]
                        if len(board_matches) + len(bench_matches) >= 2:
                            if board_matches:
                                keep_hex = board_matches[0]
                                keep_unit = sim_board[keep_hex]
                                if bench_matches:
                                    del sim_bench[bench_matches[-1]]
                                else:
                                    drop_hex = board_matches[1]
                                    if keep_unit.item_id is None and sim_board[drop_hex].item_id is not None:
                                        keep_unit.item_id = sim_board[drop_hex].item_id
                                    del sim_board[drop_hex]
                                keep_unit.stars = star + 1
                            else:
                                keep_idx, drop_idx = bench_matches[0], bench_matches[1]
                                if sim_bench[keep_idx].item_id is None and sim_bench[drop_idx].item_id is not None:
                                    sim_bench[keep_idx].item_id = sim_bench[drop_idx].item_id
                                sim_bench[keep_idx].stars = star + 1
                                del sim_bench[drop_idx]
                            merged = True
                            did_merge = True
                            merges_done += 1
                            if star + 1 > max_merged_stars:
                                max_merged_stars = star + 1
                            break

                sim_state = MatchShadowState(
                    ruler=state.ruler,
                    round_number=state.round_number,
                    player_hp=state.player_hp,
                    team_cap=effective_cap,
                    bench=list(sim_bench),
                    board=sim_board,
                    lobby_has_assassins=assassin_threat,
                    dummy_traits=self._effective_dummy_traits(state, obs),
                )

            if did_merge and sim_state is not None:
                sim_total = len(sim_state.board) + len(sim_state.bench)
                merge_seed = (
                    (round(current_best_score, 9), 0)
                    if sim_total >= effective_cap
                    else None
                )
                _, sim_best_score = self._find_best_subset(
                    sim_state, effective_cap, seed_rank=merge_seed
                )
            else:
                use_seed = (
                    current_best_rank
                    if (current_best_rank is not None and n_old >= effective_cap)
                    else None
                )
                if subset_ctx is not None:
                    res, f_ev = self._find_best_subset_with_forced(
                        subset_ctx, effective_cap, new_unit, seed_rank=use_seed
                    )
                else:
                    if sim_state is None:
                        sim_bench_nc = [u for u in state.bench if u is not None]
                        sim_bench_nc.append(new_unit)
                        sim_state = MatchShadowState(
                            ruler=state.ruler,
                            round_number=state.round_number,
                            player_hp=state.player_hp,
                            team_cap=effective_cap,
                            bench=sim_bench_nc,
                            board=state.board,
                            lobby_has_assassins=assassin_threat,
                            dummy_traits=self._effective_dummy_traits(state, obs),
                        )
                    res, f_ev = self._find_best_subset(
                        sim_state,
                        effective_cap,
                        forced_unit_id=id(new_unit),
                        seed_rank=use_seed,
                    )

                if use_seed is not None:
                    if not res:
                        sim_best_score = current_best_score
                    else:
                        res_bc = sum(1 for e in res if e[0] == "board")
                        res_rank = (round(f_ev + 0.01 * res_bc, 9), res_bc)
                        sim_best_score = f_ev if res_rank > use_seed else current_best_score
                else:
                    if n_old >= effective_cap and res:
                        sim_best_score = max(current_best_score, f_ev)
                    elif res:
                        sim_best_score = f_ev
                    else:
                        sim_best_score = current_best_score

            board_delta = max(0.0, sim_best_score - current_best_score)
            real_board_items_sim = [
                (c, u) for c, u in state.board.items() if not _is_board_modifier(u.troop_id)
            ]
            real_board_count_sim = len(real_board_items_sim)
            if (
                not did_merge
                and not will_merge
                and board_delta > 0.0
                and res
                and real_board_count_sim >= effective_cap
            ):
                res_board_ids = {id(e[2]) for e in res if e[0] == "board"}
                removed_board = [
                    (c, u) for c, u in real_board_items_sim if id(u) not in res_board_ids
                ]
                if removed_board:
                    board_tid_counts_sim = Counter(
                        _normalize_id(u.troop_id)
                        for _, u in real_board_items_sim
                        if _normalize_id(u.troop_id) in TROOPS
                    )
                    can_deploy_any_removed = False
                    for out_c, out_u in removed_board:
                        out_tid = _normalize_id(out_u.troop_id)
                        out_stars = _clamp_stars(out_u.stars)
                        if obs is not None and obs.board_slots:
                            obs_r = obs.board_slots.get(out_c)
                            if (
                                obs_r is not None
                                and obs_r.occupied
                                and obs_r.stars is not None
                                and 1 <= obs_r.stars <= 4
                            ):
                                out_stars = max(out_stars, int(obs_r.stars))
                        is_dup_copy = bool(
                            out_tid in TROOPS
                            and board_tid_counts_sim.get(out_tid, 0) >= 2
                            and norm_id != out_tid
                            and norm_id not in board_tid_counts_sim
                            and any(
                                c2 != out_c
                                and _normalize_id(u2.troop_id) == out_tid
                                and _clamp_stars(u2.stars) >= out_stars
                                for c2, u2 in real_board_items_sim
                            )
                        )
                        # Mirror _priority_1_deploy Case 3 deployability gates:
                        # never swap out >=3* for lower star, and never swap non-emblem 1* onto 2* unless delta > 16.0.
                        if out_stars >= 3 and buy_stars < out_stars:
                            continue
                        if out_stars == 2 and buy_stars == 1 and not is_dup_copy:
                            if board_delta <= 16.0:
                                continue
                        can_deploy_any_removed = True
                        break
                    if not can_deploy_any_removed:
                        board_delta = 0.0
            self._last_sim_board_delta = board_delta

            pool_blocked = (
                max_star_owned >= 4 or remaining_pool == 0 or remaining_pool < copies_needed
            )
            contested = (not pool_blocked) and (
                opp_taken >= 4 or remaining_pool == copies_needed
            )
            uncontested = (not pool_blocked) and (not contested)

            has_two_star = any(
                _normalize_id(u.troop_id) == norm_id and _clamp_stars(u.stars) == 2
                for u in all_owned
            )
            if has_two_star:
                progress_bonus = 14.5 if (cost in (2, 3) and uncontested) else 12.0
                if belief is not None and not pool_blocked:
                    hit_prob = belief.prob_hit_in_rolls(
                        norm_id, rolls=2, needed=max(1, copies_needed)
                    )
                    progress_bonus += 2.0 * hit_prob
            else:
                progress_bonus = 0.0
            pool_penalty = 0.0

            if not will_merge:
                if pool_blocked:
                    progress_bonus = 0.0
                    if board_delta <= 0.0 and len(all_owned) >= effective_cap:
                        pool_penalty = -12.0
                elif contested:
                    progress_bonus *= 0.4
                    if board_delta <= 0.0 and len(all_owned) >= effective_cap:
                        pool_penalty = -4.0

            spec = TROOPS[norm_id]
            trait_matches = 0
            matched_distinct_traits: set[str] = set()
            seen_known: set[str] = set()
            for u in all_owned:
                uspec = get_troop(u.troop_id)
                if (
                    uspec.troop_id != "unknown"
                    and uspec.troop_id != norm_id
                    and uspec.troop_id not in seen_known
                ):
                    seen_known.add(uspec.troop_id)
                    if spec.origin in uspec.traits:
                        trait_matches += 1
                        matched_distinct_traits.add(spec.origin)
                    if spec.role_trait in uspec.traits:
                        trait_matches += 1
                        matched_distinct_traits.add(spec.role_trait)

            board_trait_set: set[str] = set()
            board_trait_counts: Counter[str] = Counter()
            two_star_board_traits: set[str] = set()
            seen_board_troops_sim: set[str] = set()
            on_board_now = False
            for u in state.board.values():
                if _is_board_modifier(u.troop_id):
                    continue
                if _normalize_id(u.troop_id) == norm_id:
                    on_board_now = True
                u_st = _clamp_stars(u.stars)
                uspec = get_troop(u.troop_id)
                if uspec.troop_id != "unknown":
                    board_trait_set.update(uspec.traits)
                    if u_st >= 2:
                        two_star_board_traits.update(uspec.traits)
                    if uspec.troop_id not in seen_board_troops_sim:
                        seen_board_troops_sim.add(uspec.troop_id)
                        for bt in uspec.traits:
                            board_trait_counts[bt] += 1
                if u.item_id:
                    uitem = get_item(u.item_id)
                    if uitem.kind == "emblem" and uitem.granted_trait in TRAITS:
                        board_trait_set.add(uitem.granted_trait)
                        if u_st >= 2:
                            two_star_board_traits.add(uitem.granted_trait)
                        if uitem.granted_trait not in uspec.traits:
                            board_trait_counts[uitem.granted_trait] += 1
                        if uitem.granted_trait in spec.traits:
                            matched_distinct_traits.add(uitem.granted_trait)
            for d_tr in self._effective_dummy_traits(state, obs):
                if d_tr in TRAITS:
                    board_trait_set.add(d_tr)
                    board_trait_counts[d_tr] += 1
                    if d_tr in spec.traits:
                        matched_distinct_traits.add(d_tr)
                        trait_matches += 1

            cur_round = effective_round if effective_round is not None else state.round_number
            free_bench_slots = sum(1 for slot in state.bench if slot is None)
            shares_board_trait = any(t in board_trait_set for t in spec.traits)
            in_shop_same_sim = (
                sum(1 for so in obs.shop if _normalize_id(so.troop_id) == norm_id)
                if (obs is not None and obs.shop)
                else 0
            )
            has_affordable_shop_pair_2c = (
                cur_round <= 4
                and cost == 2
                and in_shop_same_sim >= 2
                and free_bench_slots >= 2
                and (obs is None or obs.elixir is None or obs.elixir >= 2 * cost)
            )
            is_offboard_stray_1star = (
                is_duchess_merge_v2
                and cur_round >= 4
                and real_board_count_sim >= effective_cap
                and not will_merge
                and not did_merge
                and buy_stars == 1
                and board_delta <= 0.0
                and not has_same_troop
                and not first_free_active
                and not has_affordable_shop_pair_2c
            )
            if is_offboard_stray_1star:
                trait_bonus = 2.0 if shares_board_trait else 0.0
            else:
                trait_bonus = 10.0 if trait_matches >= 2 else (4.0 if trait_matches == 1 else 0.0)
            body_bonus = 18.0 if len(all_owned) < effective_cap else 0.0
            base_quality = card_quality(norm_id) * 0.6 + (
                cost * 0.4 if is_duchess_merge_v2 else cost * 1.5
            )
            if is_offboard_stray_1star:
                base_quality *= 0.4
            if first_choice_active:
                base_quality += card_quality(norm_id) * 1.1
            if will_merge:
                merge_bonus = (
                    self.tuning.merge_bonus_on_board
                    if (on_board_now or board_delta > 0.5)
                    else self.tuning.merge_bonus_off_board
                )
            else:
                merge_bonus = 0.0

            tempo_eco_adjust = 0.0
            if not will_merge:
                if (
                    not (first_free_active or first_choice_active)
                    and len(all_owned) >= effective_cap
                    and cost >= 5
                    and cur_round <= 4
                    and board_delta < 5.0
                    and len(matched_distinct_traits) < 2
                ):
                    tempo_eco_adjust -= 10.0
                elif (
                    not is_offboard_stray_1star
                    and cost in (2, 3)
                    and uncontested
                    and shares_board_trait
                    and free_bench_slots >= 2
                ):
                    tempo_eco_adjust += 3.5

            if is_duchess_merge_v2:
                if (
                    not will_merge
                    and not has_two_star
                    and not (first_free_active or first_choice_active)
                    and cur_round <= 4
                    and cost >= 4
                ):
                    if len(all_owned) >= effective_cap:
                        tempo_eco_adjust -= 14.0 if cost >= 5 else 10.0
                    else:
                        tempo_eco_adjust -= 4.0 if cost >= 5 else 2.5
                if not pool_blocked and cost == 2:
                    if star_counts[1] >= 1 and (
                        on_board_now or has_two_star or free_bench_slots >= 1
                    ):
                        # Pair-building / merge bonus for 8-copy 2-cost troops duplicating an owned 1*
                        tempo_eco_adjust += 8.0 if cur_round <= 4 else 4.0
                    elif has_two_star and not will_merge and free_bench_slots >= 2:
                        # 3rd copy toward 3* on an uncontested 2-cost when bench has cycling room
                        progress_bonus += 4.0
                    elif not will_merge and cur_round <= 4 and free_bench_slots >= 2:
                        in_shop_2c = (
                            sum(
                                1
                                for so in obs.shop
                                if _normalize_id(so.troop_id) == norm_id
                            )
                            if (obs is not None and obs.shop)
                            else 0
                        )
                        if in_shop_2c >= 2 and (
                            obs is None
                            or obs.elixir is None
                            or obs.elixir >= 2 * cost
                        ):
                            tempo_eco_adjust += 7.0

            quest_merge_bonus = 0.0
            if (will_merge or did_merge) and state.merge_elixir_charges > 0:
                effective_merges = min(max(1, merges_done), state.merge_elixir_charges)
                quest_merge_bonus = 14.0 * effective_merges
            elif has_two_star and progress_bonus > 0.0 and state.merge_elixir_charges >= 2:
                quest_merge_bonus = 4.0

            mod_bonus = 0.0
            if arena_mod == "merge_training":
                if will_merge or did_merge:
                    mod_bonus += 6.0 * max(1, merges_done)
                elif has_two_star:
                    mod_bonus += 2.0
            elif arena_mod == "trade_training":
                if will_merge or did_merge:
                    mod_bonus += 2.5
                elif cost <= 3:
                    mod_bonus += 1.0
            elif arena_mod == "smart_trade":
                if cost == 2 and free_bench_slots >= 2:
                    mod_bonus += 1.5
            elif arena_mod == "trait_training":
                if trait_matches >= 1 or len(matched_distinct_traits) >= 1:
                    mod_bonus += 5.0
            elif arena_mod == "trait_gift":
                if shares_board_trait:
                    mod_bonus += 4.5
            elif arena_mod == "last_stand":
                if spec.position_role in ("back_carry", "front_bruiser", "flank_assassin"):
                    mod_bonus += 3.5
                else:
                    mod_bonus += 1.5
            elif arena_mod == "monster_drink":
                if norm_id in RANGED_CARRY_TROOP_IDS or norm_id in MELEE_CARRY_TROOP_IDS:
                    mod_bonus += 2.5
            elif arena_mod == "youre_mine":
                mod_bonus += 2.0 if len(all_owned) < effective_cap else 1.0
            elif arena_mod == "orb_galore":
                if will_merge or did_merge:
                    mod_bonus += 1.5
            elif arena_mod == "tile_training":
                if spec.position_role in ("front_bruiser", "flank_assassin", "front_tank"):
                    mod_bonus += 2.5
            elif arena_mod == "cursed_tile":
                if spec.position_role == "front_tank":
                    mod_bonus += 2.5
            elif arena_mod == "invisibility_tile":
                if spec.position_role in ("back_carry", "flank_assassin"):
                    mod_bonus += 2.5
            if is_offboard_stray_1star and mod_bonus > 0.0:
                mod_bonus = 0.0

            denial_val = 0.0
            denial_bonus = 0.0
            opp_map_sim = self._opponent_copies_map(state, obs)
            eff_opp_taken = max(opp_taken, opp_map_sim.get(norm_id, 0))
            is_1v1_sim, _ = self._is_1v1_endgame_state(state, obs, belief)
            _, existing_denial_slots = self._active_1v1_denial_bench_slots(
                state,
                obs,
                is_1v1=is_1v1_sim,
                opp_map=opp_map_sim,
            )
            occupied_bench_sim = max(
                sum(1 for s in state.bench if s is not None),
                sum(1 for sr in obs.bench_slots if sr.occupied)
                if (obs is not None and obs.bench_slots)
                else 0,
            )
            # Rule A (strict 1v1 only), Rule B (max 1 denial bench slot),
            # Rule C (must leave >= 1 empty cycling slot AFTER non-merging denial buy -> occupied <= 3),
            # Spirit Empress Quest-First Rule: zero card-denial until Quest 3 (45 merges) or Round 8!
            empress_quest_rush = self._is_empress_quest_rush(state, obs)
            can_take_denial_slot = (
                is_1v1_sim
                and not empress_quest_rush
                and (
                    will_merge
                    or (
                        len(existing_denial_slots) == 0
                        and occupied_bench_sim <= BENCH_SIZE - 2
                    )
                )
            )
            if can_take_denial_slot:
                if belief is not None:
                    denial_val = belief.denial_value(norm_id, round_number=cur_round)
                    if denial_val >= 2.0:
                        denial_bonus = denial_val * 1.4
                        if eff_opp_taken >= 6:
                            denial_bonus += 15.0
                        elif eff_opp_taken >= 4:
                            denial_bonus += 5.0
                denial_tier_sim = (
                    self._is_1v1_denial_target(
                        norm_id,
                        eff_opp_taken,
                        is_1v1=True,
                    )
                    # A visible card is already reserved, excluded from remaining_pool.
                    if remaining_pool >= 1 or (obs and any(o.troop_id == norm_id for o in obs.shop))
                    else 0
                )
                our_copies_sim = owned_copies_map.get(norm_id, 0)
                if denial_tier_sim == 2:
                    if our_copies_sim == 0 or will_merge:
                        denial_val = max(denial_val, 22.0)
                        denial_bonus = max(
                            denial_bonus,
                            denial_val * 1.4 + (15.0 if eff_opp_taken >= 6 else 8.0),
                        )
                elif denial_tier_sim == 1 and our_copies_sim < 5:
                    denial_val = max(
                        denial_val, 15.0 if eff_opp_taken == 2 else 18.5
                    )
                    denial_bonus = max(denial_bonus, denial_val * 1.4)
            denial_bonus *= self.tuning.denial_bonus_scale
            self._last_sim_denial_val = denial_val * self.tuning.denial_bonus_scale
            if is_duchess_merge_v2 and cur_round >= 5 and real_board_count_sim >= effective_cap:
                board_2plus_sim = 0
                has_3star_sim = False
                for c_b, u_b in real_board_items_sim:
                    st_b = _clamp_stars(u_b.stars)
                    if obs is not None and obs.board_slots:
                        obs_br = obs.board_slots.get(c_b)
                        if (
                            obs_br is not None
                            and obs_br.occupied
                            and obs_br.stars is not None
                            and 1 <= obs_br.stars <= 4
                            and _normalize_id(obs_br.troop_id) in ("", "unknown", _normalize_id(u_b.troop_id))
                        ):
                            st_b = max(st_b, int(obs_br.stars))
                    if st_b >= 3:
                        has_3star_sim = True
                    if st_b >= 2:
                        board_2plus_sim += 1
                if (
                    not has_3star_sim
                    and board_2plus_sim >= 4
                    and not will_merge
                    and not has_same_troop
                    and not (first_free_active or first_choice_active)
                    and cost >= 4
                    and board_delta < 16.0
                    and denial_val < 14.0
                ):
                    tempo_eco_adjust -= 14.0 if cost >= 5 else 10.0

            # Spirit Empress Ruler Mode (abaz.mp4): Fusion Foresight (+1/merge up to 5/round)
            # stacks with merge_more (+2/merge pre-cap, +1/merge post-cap) & 3/20/45 merge quests!
            # Buying any c-cost 1* pair -> 2* merge -> sell (2c-1) is 0 net elixir (+1 net profit w/ merge_more).
            is_spirit_empress = _normalize_id(state.ruler) == "spirit_empress"
            empress_bonus = 0.0
            if is_spirit_empress:
                empress_bonus_used = int(
                    getattr(state, "empress_bonus_elixir_this_round", 0) or 0
                )
                has_active_merge_payout = (
                    empress_bonus_used < 5 or state.merge_elixir_charges > 0
                )
                quest_rush_bonus = (
                    self.tuning.empress_cheap_merge_extra_bonus
                    if empress_quest_rush
                    else 0.0
                )
                if will_merge or did_merge:
                    empress_bonus += (
                        self.tuning.empress_merge_bonus_active
                        if has_active_merge_payout
                        else 6.0
                    ) * max(1, merges_done)
                    empress_bonus += (
                        (4.0 + quest_rush_bonus) if cost <= 3 else (2.5 + 0.5 * quest_rush_bonus)
                    )
                else:
                    in_shop_copies = (
                        sum(
                            1
                            for so in obs.shop
                            if _normalize_id(so.troop_id) == norm_id
                        )
                        if (obs is not None and obs.shop)
                        else 0
                    )
                    if (
                        in_shop_copies >= 2
                        and has_active_merge_payout
                        and free_bench_slots >= 2
                        and not pool_blocked
                        and (
                            obs is None
                            or obs.elixir is None
                            or obs.elixir >= 2 * cost
                        )
                    ):
                        empress_bonus += 14.0 + (3.0 if (empress_quest_rush and cost <= 3) else 0.0)
                    elif (
                        has_active_merge_payout
                        and cost in (2, 3)
                        and free_bench_slots >= 2
                        and not pool_blocked
                    ):
                        empress_bonus += (
                            self.tuning.empress_cheap_pair_starter_bonus
                            if (empress_quest_rush and cost == 2)
                            else 2.5
                        )
                    # Season 12 Spear Goblins (+1/+2/+4/+8 bonus sell Elixir!) & Goblin Orb engine:
                    # When empress_offplan_buy_relax > 0, Spear Goblins is a 0-loss free reroll at 1*
                    # and a +2..+3 net Elixir generator when merged to 2* and sold!
                    if self.tuning.empress_offplan_buy_relax > 0.05:
                        relax = self.tuning.empress_offplan_buy_relax
                        if norm_id == "spear_goblin":
                            empress_bonus += 9.0 * relax
                        elif norm_id in ("stab_goblin", "dart_goblin"):
                            empress_bonus += 4.5 * relax
                        elif cost == 2 and free_bench_slots >= 2:
                            empress_bonus += 4.0 * relax
            self._last_sim_trait_matches = trait_matches + (
                1 if (trait_matches == 0 and shares_board_trait) else 0
            )
            self._last_sim_max_merged_stars = max_merged_stars
            # A copy toward a 3* of a 2* we field (recordings: Dark Prince 2* on board, Dark Prince
            # in the shop twice, a 2-cost body bought instead and the purchase rerolled it away).
            self._last_sim_progress3 = bool(
                not will_merge
                and not did_merge
                and not pool_blocked
                and buy_stars == 1
                and star_counts[1] == 0
                and any(
                    _normalize_id(u.troop_id) == norm_id and _clamp_stars(u.stars) == 2
                    for u in state.board.values()
                    if not _is_board_modifier(u.troop_id)
                )
            )

            comp_focus_adjust = 0.0
            if cur_round >= 3 and len(all_owned) >= effective_cap and not will_merge:
                advances_anchored_threshold = (not on_board_now) and any(
                    t in TRAITS
                    and (board_trait_counts.get(t, 0) + 1) in (2, 4)
                    and (board_trait_counts.get(t, 0) + 1) in TRAITS[t].thresholds
                    and (board_trait_counts.get(t, 0) >= 2 or t in two_star_board_traits)
                    for t in spec.traits
                )
                if advances_anchored_threshold and not is_offboard_stray_1star:
                    comp_focus_adjust += 4.5
                elif not shares_board_trait and board_delta <= 1.0 and denial_val < 8.0:
                    comp_focus_adjust -= 5.5

            meta_offer_bonus = self._score_shop_offer(
                norm_id,
                state,
                will_merge=will_merge,
                board_delta=board_delta,
                arena_mod=arena_mod,
                belief=belief,
            )
            if will_merge and not on_board_now and board_delta <= 0.5 and meta_offer_bonus > 0.0:
                meta_offer_bonus = 0.0
            if pool_blocked and not will_merge and meta_offer_bonus > 0.0:
                meta_offer_bonus = 0.0

            post_buy_elx = (
                (obs.elixir if (obs is not None and obs.elixir is not None) else 4)
                - (0 if first_free_active else cost)
            )
            if will_merge or did_merge:
                post_buy_elx += max(1, merges_done)
                if is_spirit_empress:
                    empress_used_now = int(getattr(state, "empress_bonus_elixir_this_round", 0) or 0)
                    post_buy_elx += max(0, min(5 - empress_used_now, max(1, merges_done)))
                if state.merge_elixir_charges > 0:
                    post_buy_elx += min(state.merge_elixir_charges, max(1, merges_done))
            expectimax_ev = self._compute_2ply_roll_ev(
                sim_state if sim_state is not None else state,
                post_elixir=post_buy_elx,
                pool_maps=pool_maps,
                is_spirit_empress=is_spirit_empress,
                empress_quest_rush=empress_quest_rush,
                extra_bench_unit=(new_unit if sim_state is None else None),
            )

            offer_value = (
                board_delta
                + progress_bonus
                + trait_bonus
                + body_bonus
                + base_quality
                + merge_bonus
                + quest_merge_bonus
                + pool_penalty
                + tempo_eco_adjust
                + comp_focus_adjust
                + mod_bonus
                + denial_bonus
                + meta_offer_bonus
                + empress_bonus
                + expectimax_ev
            )
            return offer_value, will_merge

        # Unknown card fallback
        real_board_count = sum(
            1 for u in state.board.values() if not _is_board_modifier(u.troop_id)
        )
        if arena_mod == "mystery_shop" and offer.slot == 2:
            free_bench_slots = sum(1 for slot in state.bench if slot is None)
            if belief is not None:
                ms_ev = belief.mystery_shop_ev(cost=cost)
                if real_board_count < effective_cap:
                    return max(18.0 + cost * 3.0, ms_ev.expected_value + 6.0), False
                base_ms = 15.5 if free_bench_slots >= 2 else 12.5
                return max(
                    base_ms,
                    ms_ev.expected_value * (1.0 if free_bench_slots >= 2 else 0.85),
                ), False
            if real_board_count < effective_cap:
                return 18.0 + cost * 3.0, False
            return (15.5 if free_bench_slots >= 2 else 12.5), False
        if will_merge:
            q_bonus = 14.0 if state.merge_elixir_charges > 0 else 0.0
            return 36.0 + cost * 4.0 + q_bonus, True
        if real_board_count < effective_cap:
            return 18.0 + cost * 3.0, False
        return 2.5, False

    def _is_duchess_merge_v2(self, state: MatchShadowState) -> bool:
        return bool(self.merge_v2 and _normalize_id(state.ruler) == "dagger_duchess")

    def _decay_opp_taken_for_duchess(
        self,
        state: MatchShadowState,
        opp_taken_map: dict[str, int],
        effective_round: int,
        obs: ScreenObservation | None = None,
    ) -> tuple[dict[str, int], dict[str, int], bool]:
        """Return (decayed_opp_taken, fresh_opp_taken, state_is_fresh) for Duchess Merge V2.

        Discounts stale `state.opponent_pool_taken` from earlier rounds so old scouting
        never falsely dumps live 1* copies at keep=0.4, while keeping current-round /
        live scout observations at full weight.
        """
        scout_age = getattr(obs, "scout_age", None) if obs is not None else None
        last_rnd = int(getattr(state, "last_scouted_round", 0) or 0)
        if last_rnd > 0:
            round_age = max(0, int(effective_round) - last_rnd)
        else:
            round_age = max(0, int(effective_round) - 1) if effective_round >= 2 else 0

        if round_age == 0:
            if scout_age is not None and scout_age > 25.0:
                scale = 0.7
                state_is_fresh = False
            else:
                scale = 1.0
                state_is_fresh = True
        elif round_age == 1:
            scale = 0.6
            state_is_fresh = False
        elif round_age == 2:
            scale = 0.3
            state_is_fresh = False
        else:
            scale = 0.0
            state_is_fresh = False

        decayed: dict[str, int] = {}
        fresh: dict[str, int] = {}
        for tid, cnt in opp_taken_map.items():
            if cnt <= 0:
                continue
            d_cnt = int(cnt * scale)
            if d_cnt > 0:
                decayed[tid] = d_cnt
            if state_is_fresh:
                fresh[tid] = cnt

        if obs is not None and (scout_age is None or scout_age <= 25.0):
            if getattr(obs, "scouted_board_slots", None):
                live_counts: Counter[str] = Counter()
                for sr in obs.scouted_board_slots.values():
                    if sr.occupied and _normalize_id(sr.troop_id) in TROOPS:
                        st = _clamp_stars(sr.stars)
                        live_counts[_normalize_id(sr.troop_id)] += 1 << (st - 1)
                for tid, cnt in live_counts.items():
                    if cnt > decayed.get(tid, 0):
                        decayed[tid] = min(8, cnt)
                    if cnt > fresh.get(tid, 0):
                        fresh[tid] = min(8, cnt)
        return decayed, fresh, state_is_fresh

    def _duchess_bench_protection_sets(
        self,
        state: MatchShadowState,
        best_subset_unit_ids: set[int],
        *,
        effective_round: int,
        owned_copies_map: dict[str, int],
        max_stars_map: dict[str, int],
        fresh_opp_taken: dict[str, int],
        board_troops: set[str],
        board_traits: Counter[str],
        bench_troop_counts: Counter[str],
        top_meta_cores: set[str],
        arena_mod: str = "",
        obs: ScreenObservation | None = None,
    ) -> tuple[set[int], set[int], set[int], set[int]]:
        """Classify Duchess Merge V2 near-3* 1* slots (cap 2) and off-board 2* slots (cap 1-2).

        Returns:
            (protected_near_3star_slots, excess_near_3star_slots,
             offboard_2star_slots, excess_offboard_2star_slots)
        """
        owned_two_stars: set[str] = set()
        dagger_tids: set[str] = set()
        for coord, u in state.board.items():
            if _is_board_modifier(u.troop_id):
                continue
            t = _normalize_id(u.troop_id)
            if t not in TROOPS:
                continue
            st = _clamp_stars(u.stars)
            if obs is not None and obs.board_slots:
                sr = obs.board_slots.get(coord)
                if sr is not None and sr.occupied and sr.stars is not None and 1 <= sr.stars <= 4:
                    if _normalize_id(sr.troop_id) in ("", "unknown", t):
                        st = max(st, int(sr.stars))
            if st == 2:
                owned_two_stars.add(t)
            if _normalize_id(u.item_id) == "dagger":
                dagger_tids.add(t)
        for idx, u in enumerate(state.bench):
            if u is None or _is_board_modifier(u.troop_id):
                continue
            t = _normalize_id(u.troop_id)
            if t not in TROOPS:
                continue
            st = _clamp_stars(u.stars)
            if obs is not None and idx < len(obs.bench_slots):
                sr = obs.bench_slots[idx]
                if sr.occupied and sr.stars is not None and 1 <= sr.stars <= 4:
                    if _normalize_id(sr.troop_id) in ("", "unknown", t):
                        st = max(st, int(sr.stars))
            if st == 2:
                owned_two_stars.add(t)
            if _normalize_id(u.item_id) == "dagger":
                dagger_tids.add(t)

        shop_arrow_tids: set[str] = set()
        if obs is not None and obs.shop:
            for so in obs.shop:
                so_tid = _normalize_id(so.troop_id)
                if so_tid in TROOPS and so.has_upgrade_arrow:
                    shop_arrow_tids.add(so_tid)

        near_3star_ranked: list[tuple[tuple[int, int, int, int, int, float, int], int]] = []
        offboard_2star_ranked: list[tuple[tuple[int, int, int, int, int, float, int], int]] = []

        for idx, unit in enumerate(state.bench):
            if unit is None or _is_board_modifier(unit.troop_id):
                continue
            if id(unit) in best_subset_unit_ids:
                continue
            if self._is_unsellable_high_star_bench_slot(idx, state, obs, unit):
                continue
            tid = _normalize_id(unit.troop_id)
            if tid not in TROOPS:
                continue
            spec = TROOPS[tid]
            stars = _clamp_stars(unit.stars)
            live_occ = obs is not None and idx < len(obs.bench_slots) and obs.bench_slots[idx].occupied
            live_stars = (
                int(obs.bench_slots[idx].stars)
                if (
                    live_occ
                    and obs is not None
                    and obs.bench_slots[idx].stars is not None
                    and 1 <= obs.bench_slots[idx].stars <= 4
                )
                else stars
            )
            eff_stars = max(stars, live_stars)

            if eff_stars == 1 and tid in owned_two_stars and max_stars_map.get(tid, 0) < 4:
                fresh_rem, copies_needed, _ = self._remaining_pool_and_needed(
                    tid, owned_copies_map, max_stars_map, fresh_opp_taken
                )
                self_rem = max(0, pool_capacity_for_troop(tid) - owned_copies_map.get(tid, 0))
                fresh_exhausted = (fresh_rem < copies_needed) or (self_rem < copies_needed)
                if not fresh_exhausted:
                    rank_key = (
                        1 if tid in board_troops else 0,
                        1 if tid in dagger_tids else 0,
                        1 if tid in top_meta_cores else 0,
                        1 if spec.cost <= 3 else 0,
                        MTGG_TIER_ORDER.get(MTGG_S12_TROOP_TIERS.get(tid, "B"), 2),
                        spec.base_power,
                        -idx,
                    )
                    near_3star_ranked.append((rank_key, idx))
            elif (
                stars == 2
                and live_stars == 2
                and unit.item_id is None
                and tid not in board_troops
                and bench_troop_counts.get(tid, 0) < 2
                and tid not in shop_arrow_tids
                and not (arena_mod == "echo_bench" and idx == 4)
            ):
                shared_t = sum(1 for t in spec.traits if board_traits.get(t, 0) >= 2)
                closes_major = any(
                    (board_traits.get(t, 0) + 1) >= 4
                    and (board_traits.get(t, 0) + 1) in TRAITS[t].thresholds
                    for t in spec.traits
                    if t in TRAITS
                )
                rank_key_2 = (
                    1 if tid in top_meta_cores else 0,
                    1 if closes_major else 0,
                    shared_t,
                    spec.cost,
                    MTGG_TIER_ORDER.get(MTGG_S12_TROOP_TIERS.get(tid, "B"), 2),
                    spec.base_power,
                    -idx,
                )
                offboard_2star_ranked.append((rank_key_2, idx))

        near_3star_ranked.sort(reverse=True)
        protected_near_3star = {idx for _, idx in near_3star_ranked[:2]}
        excess_near_3star = {idx for _, idx in near_3star_ranked[2:]}

        offboard_2star_ranked.sort(reverse=True)
        max_offboard_2star = 1 if effective_round >= 5 else 2
        offboard_2star_all = {idx for _, idx in offboard_2star_ranked}
        excess_offboard_2star = {idx for _, idx in offboard_2star_ranked[max_offboard_2star:]}
        return (
            protected_near_3star,
            excess_near_3star,
            offboard_2star_all,
            excess_offboard_2star,
        )

    def _bench_keep_values(
        self,
        state: MatchShadowState,
        best_subset_unit_ids: set[int],
        *,
        effective_round: int,
        effective_hp: int,
        pool_maps: tuple[dict[str, int], dict[str, int], dict[str, int]] | None = None,
        arena_mod: str = "",
        obs: ScreenObservation | None = None,
    ) -> list[tuple[int, OwnedUnit, float, int]]:
        """Score each bench unit's retention value and compute its sell_refund."""
        all_in = effective_hp <= 4
        early_protect = effective_round <= 2 and effective_hp >= 7
        is_duchess_merge_v2 = self._is_duchess_merge_v2(state)

        if pool_maps is None:
            pool_maps = self._compute_pool_maps(state)
        owned_copies_map, max_stars_map, opp_taken_map = pool_maps
        fresh_opp_taken: dict[str, int] = opp_taken_map
        if is_duchess_merge_v2:
            opp_taken_map, fresh_opp_taken, _ = self._decay_opp_taken_for_duchess(
                state, opp_taken_map, effective_round, obs
            )
        ranked_meta = self.score_meta_archetypes(state, obs=obs)
        is_1v1_keep, is_top2_late_keep = self._is_1v1_endgame_state(
            state,
            obs,
            getattr(self, "_belief_tracker", None) if obs is not None else None,
        )
        opp_map_keep = self._opponent_copies_map(state, obs)

        board_units = [u for u in state.board.values() if not _is_board_modifier(u.troop_id)]
        board_troops = {
            _normalize_id(u.troop_id)
            for u in board_units
            if _normalize_id(u.troop_id) not in ("", "unknown")
        }
        board_two_stars = {
            _normalize_id(u.troop_id)
            for u in board_units
            if _clamp_stars(u.stars) >= 2 and _normalize_id(u.troop_id) not in ("", "unknown")
        }
        board_three_plus_stars = {
            _normalize_id(u.troop_id)
            for u in board_units
            if _clamp_stars(u.stars) >= 3 and _normalize_id(u.troop_id) not in ("", "unknown")
        }
        board_traits: Counter[str] = Counter()
        seen_board_troops: set[str] = set()
        for u in board_units:
            uspec = get_troop(u.troop_id)
            if uspec.troop_id != "unknown" and uspec.troop_id not in seen_board_troops:
                seen_board_troops.add(uspec.troop_id)
                for t in uspec.traits:
                    board_traits[t] += 1
            if u.item_id:
                uitem = get_item(u.item_id)
                if uitem.kind == "emblem" and uitem.granted_trait in TRAITS:
                    if uitem.granted_trait not in uspec.traits:
                        board_traits[uitem.granted_trait] += 1

        all_bench = [u for u in state.bench if u is not None]
        bench_troop_counts = Counter(
            _normalize_id(u.troop_id)
            for u in all_bench
            if _normalize_id(u.troop_id) not in ("", "unknown")
        )
        is_spirit_empress = _normalize_id(state.ruler) == "spirit_empress"
        top_meta_cores: set[str] = set()
        if ranked_meta:
            top_meta_cores.update(ranked_meta[0][0].core_troops)
            if len(ranked_meta) > 1 and ranked_meta[1][1] >= ranked_meta[0][1] - 3.5:
                top_meta_cores.update(ranked_meta[1][0].core_troops)

        protected_near_3star_slots: set[int] = set()
        excess_near_3star_slots: set[int] = set()
        offboard_2star_slots: set[int] = set()
        excess_offboard_2star_slots: set[int] = set()
        if is_duchess_merge_v2:
            (
                protected_near_3star_slots,
                excess_near_3star_slots,
                offboard_2star_slots,
                excess_offboard_2star_slots,
            ) = self._duchess_bench_protection_sets(
                state,
                best_subset_unit_ids,
                effective_round=effective_round,
                owned_copies_map=owned_copies_map,
                max_stars_map=max_stars_map,
                fresh_opp_taken=fresh_opp_taken,
                board_troops=board_troops,
                board_traits=board_traits,
                bench_troop_counts=bench_troop_counts,
                top_meta_cores=top_meta_cores,
                arena_mod=arena_mod,
                obs=obs,
            )

        primary_denial_slot, _ = self._active_1v1_denial_bench_slots(
            state,
            obs,
            is_1v1=is_1v1_keep,
            opp_map=opp_map_keep,
            best_subset_unit_ids=best_subset_unit_ids,
        )
        is_bench_5of5 = len(all_bench) >= BENCH_SIZE or self._is_bench_full(obs, state)
        has_other_cyclable_slot = False
        if is_bench_5of5 and primary_denial_slot is not None:
            for o_idx, o_u in enumerate(state.bench):
                if o_u is None or o_idx == primary_denial_slot:
                    continue
                if arena_mod == "echo_bench" and o_idx == 4:
                    continue
                if self._is_unsellable_high_star_bench_slot(o_idx, state, obs, o_u):
                    continue
                if id(o_u) in best_subset_unit_ids:
                    continue
                o_tid = _normalize_id(o_u.troop_id)
                o_st = _clamp_stars(o_u.stars)
                o_pair = (o_tid in board_troops) or (bench_troop_counts.get(o_tid, 0) >= 2)
                if o_st == 1 and not o_pair and get_troop(o_tid).cost <= 3:
                    o_shared = sum(
                        1 for t in get_troop(o_tid).traits if board_traits.get(t, 0) >= 2
                    )
                    if o_shared == 0:
                        has_other_cyclable_slot = True
                        break
                elif (
                    is_spirit_empress
                    and o_st == 2
                    and o_u.item_id is None
                    and o_tid in TROOPS
                    and o_tid not in board_troops
                    and o_tid not in top_meta_cores
                ):
                    has_other_cyclable_slot = True
                    break

        results: list[tuple[int, OwnedUnit, float, int]] = []
        for idx, unit in enumerate(state.bench):
            if unit is None:
                continue
            tid = _normalize_id(unit.troop_id)
            stars = _clamp_stars(unit.stars)
            spec = get_troop(tid)
            refund = sell_refund(tid, stars)

            if self._is_unsellable_high_star_bench_slot(idx, state, obs, unit):
                keep_val = 10000.0
            elif id(unit) in best_subset_unit_ids:
                keep_val = 100.0
            else:
                if tid in TROOPS:
                    rem_pool, copies_needed, opp_taken = self._remaining_pool_and_needed(
                        tid, owned_copies_map, max_stars_map, opp_taken_map
                    )
                    max_st = max_stars_map.get(tid, 0)
                    pool_blocked = max_st >= 4 or rem_pool == 0 or rem_pool < copies_needed
                    if is_duchess_merge_v2 and idx in protected_near_3star_slots:
                        pool_blocked = False
                    contested = (not pool_blocked) and (opp_taken >= 4 or rem_pool <= 1)
                else:
                    rem_pool, copies_needed, opp_taken = pool_capacity_for_troop(tid), 1, 0
                    pool_blocked = False
                    contested = False

                raw_pair = (tid in board_troops) or (bench_troop_counts.get(tid, 0) >= 2)
                is_pair = raw_pair and not pool_blocked
                shared_traits = sum(1 for t in spec.traits if board_traits.get(t, 0) >= 2)
                closes_major_synergy = (tid not in board_troops) and any(
                    (board_traits.get(t, 0) + 1) >= 4
                    and (board_traits.get(t, 0) + 1) in TRAITS[t].thresholds
                    for t in spec.traits
                    if t in TRAITS
                )
                closes_minor_synergy = (
                    (not closes_major_synergy)
                    and (tid not in board_troops)
                    and any(
                        (board_traits.get(t, 0) + 1) in TRAITS[t].thresholds
                        for t in spec.traits
                        if t in TRAITS
                    )
                )
                closes_synergy = closes_major_synergy or closes_minor_synergy

                eff_opp_keep = max(opp_taken, opp_map_keep.get(tid, 0))
                if idx == primary_denial_slot and tid not in board_troops:
                    denial_tier_keep = self._is_1v1_denial_target(
                        tid,
                        eff_opp_keep,
                        is_1v1=is_1v1_keep,
                    )
                    # Rule C: On a 5/5 full bench with 0 other cyclable slots, release denial
                    # so at least 1 shop-cycling slot ALWAYS remains operational!
                    if is_bench_5of5 and not has_other_cyclable_slot:
                        denial_tier_keep = 0
                else:
                    denial_tier_keep = 0

                is_empress_cyclable_2star = (
                    is_spirit_empress
                    and stars == 2
                    and unit.item_id is None
                    and tid in TROOPS
                    and tid not in board_troops
                    and tid not in top_meta_cores
                    and not is_pair
                    and not closes_major_synergy
                )

                if max_stars_map.get(tid, 0) >= 4 and stars <= 2 and unit.item_id is None and denial_tier_keep == 0:
                    # We already own a 4* max-star copy of this troop: extra 1*/2* copies are 100% dead weight!
                    keep_val = 0.2
                elif pool_blocked and stars == 1 and not closes_synergy and denial_tier_keep == 0:
                    # Dead single copy whose remaining pool copies are exhausted by opponents
                    keep_val = 0.4
                elif is_empress_cyclable_2star:
                    # Spirit Empress off-meta unfielded 2* merge fodder: sellable for 2*cost - 1 elixir burst!
                    keep_val = self.tuning.empress_cyclable_2star_keep + 1.0 * shared_traits
                else:
                    if stars == 1 and not is_pair and shared_traits == 0 and not closes_synergy:
                        keep_val = 1.5
                    else:
                        keep_val = 2.0 + stars * 1.5

                    if contested and stars == 1 and not is_pair and denial_tier_keep == 0:
                        keep_val = max(0.6, keep_val - 0.8 - 0.1 * opp_taken)

                    if denial_tier_keep == 2:
                        keep_val += 24.0
                    elif denial_tier_keep == 1:
                        keep_val += 12.0

                    if is_pair:
                        if all_in and tid not in board_two_stars:
                            pair_b = 5.0
                        elif (
                            is_spirit_empress
                            and stars == 1
                            and bench_troop_counts.get(tid, 0) < 2
                            and tid in board_three_plus_stars
                        ):
                            # 3* on board + lone 1* on bench (5/8 copies, needs 3 more copies):
                            # modest bonus so it never clogs bench or blocks 3* merges!
                            pair_b = self.tuning.empress_3star_board_lone_1star_keep
                        elif (
                            is_spirit_empress
                            and stars == 1
                            and bench_troop_counts.get(tid, 0) < 2
                            and tid in board_two_stars
                        ):
                            # 2* on board + lone 1* on bench: protected from trash cleanup (>8.5),
                            # yet liquidatable in Step 2B when an immediate 3* cascade merge appears!
                            pair_b = self.tuning.empress_2star_board_lone_1star_keep
                        else:
                            pair_b = self.tuning.pair_keep_bonus_base
                        if contested:
                            pair_b *= 0.8
                        keep_val += pair_b
                        if state.merge_elixir_charges > 0:
                            keep_val += 14.0
                        if state.steady_income_rounds > 0 and not all_in:
                            keep_val += 4.0
                    elif state.merge_elixir_charges > 0 and stars == 1 and not contested and not all_in:
                        keep_val += 2.0

                    if stars >= 2:
                        if is_duchess_merge_v2 and idx in excess_offboard_2star_slots:
                            keep_val += 2.0
                        elif (
                            is_duchess_merge_v2
                            and effective_round >= 5
                            and idx in offboard_2star_slots
                        ):
                            keep_val += 4.0 if all_in else 8.0
                        else:
                            keep_val += 4.0 if all_in else 16.0

                    if closes_major_synergy:
                        keep_val += 4.0 if all_in else 12.0
                        if state.steady_income_rounds > 0 and not all_in:
                            keep_val += 3.0
                    elif closes_minor_synergy:
                        keep_val += 2.0 if all_in else (9.0 if spec.cost >= 4 else 4.5)
                        if state.steady_income_rounds > 0 and not all_in:
                            keep_val += 1.5

                    if shared_traits > 0:
                        keep_val += 2.0 if all_in else 6.0 * shared_traits
                    elif early_protect and any(board_traits.get(t, 0) >= 1 for t in spec.traits):
                        keep_val += 6.0

                    if not all_in and not pool_blocked and spec.cost >= 4:
                        keep_val += max(0, spec.cost - refund) * 3.5
                        if any(board_traits.get(t, 0) >= 1 for t in spec.traits):
                            keep_val += 3.0 * (spec.cost - 3)

                    if (
                        stars >= 2
                        or is_pair
                        or shared_traits > 0
                        or closes_major_synergy
                        or spec.cost >= 4
                    ):
                        keep_val += self._unit_keep_value(
                            tid,
                            state,
                            all_in=all_in,
                            pool_blocked=pool_blocked,
                            ranked_meta=ranked_meta,
                        )

                    if arena_mod == "echo_bench" and idx == 4:
                        keep_val += 24.0 + spec.cost * 3.0
                    elif arena_mod == "pandoras_bench" and idx == 4:
                        if stars == 1 and not is_pair:
                            keep_val += 4.0
                        elif stars >= 2:
                            keep_val = max(0.5, keep_val - 2.0)
                    elif arena_mod == "trade_training" and stars == 2 and not is_pair:
                        keep_val = max(1.0, keep_val - 3.0)
                    elif arena_mod == "merge_training" and is_pair:
                        keep_val += 5.0
                    elif arena_mod in ("trait_training", "trait_gift") and closes_synergy:
                        keep_val += 4.0
                    elif (
                        arena_mod == "orb_galore"
                        and len(all_bench) == BENCH_SIZE
                        and stars == 1
                        and not is_pair
                    ):
                        keep_val = max(0.5, keep_val - 1.5)

                if is_duchess_merge_v2:
                    if idx in protected_near_3star_slots:
                        keep_val = max(keep_val, 9.5)
                    elif idx in excess_near_3star_slots:
                        keep_val = min(keep_val, 8.0)
                    elif idx in excess_offboard_2star_slots:
                        keep_val = min(keep_val, 8.0)

            results.append((idx, unit, round(keep_val, 9), refund))
        return results

    def _rank_sellable_bench_units(self, state, best_subset_unit_ids, **kwargs):
        # Hypothetical post-purchase boards still need the values of cards
        # that have not landed. Apply the vision gate only to actual sales.
        ranks = self._bench_keep_values(state, best_subset_unit_ids, **kwargs)
        obs = kwargs.get("obs")
        if state.ruler == "dagger_duchess" and obs is not None:
            return [r for r in ranks if not self._blocked_sale(r[0], state, obs, r[1])]
        return ranks

    @staticmethod
    def _protected_merge_bench_slots(
        offer: ShopOffer,
        state: MatchShadowState,
        obs: ScreenObservation,
        will_merge: bool,
    ) -> set[int]:
        norm_offer_id = _normalize_id(offer.troop_id)
        protected: set[int] = set()
        has_confirmed_1star = False
        has_unknown_bench = False
        if norm_offer_id in TROOPS:
            for b_coord, u in state.board.items():
                if _is_board_modifier(u.troop_id):
                    continue
                b_tid = _normalize_id(u.troop_id)
                if b_tid not in TROOPS and obs.board_slots:
                    sr = obs.board_slots.get(b_coord)
                    if (
                        sr is not None
                        and sr.occupied
                        and _normalize_id(sr.troop_id) in TROOPS
                    ):
                        b_tid = _normalize_id(sr.troop_id)
                if b_tid == norm_offer_id and _clamp_stars(u.stars) == 1:
                    has_confirmed_1star = True
                    break
        for idx, u in enumerate(state.bench):
            if u is None or _is_board_modifier(u.troop_id):
                continue
            mem_tid = _normalize_id(u.troop_id)
            live_occ = idx < len(obs.bench_slots) and obs.bench_slots[idx].occupied
            live_tid = _normalize_id(obs.bench_slots[idx].troop_id) if live_occ else ""
            if mem_tid in ("", "unknown") or (live_occ and live_tid in ("", "unknown")):
                has_unknown_bench = True
            if norm_offer_id in TROOPS and not has_confirmed_1star:
                live_star = (
                    int(obs.bench_slots[idx].stars)
                    if (
                        live_occ
                        and obs.bench_slots[idx].stars is not None
                        and 1 <= obs.bench_slots[idx].stars <= 4
                    )
                    else _clamp_stars(u.stars)
                )
                if (mem_tid == norm_offer_id and _clamp_stars(u.stars) == 1) or (
                    live_occ and live_tid == norm_offer_id and live_star == 1
                ):
                    has_confirmed_1star = True

        has_unknown_board = any(
            not _is_board_modifier(u.troop_id)
            and _normalize_id(u.troop_id) in ("", "unknown")
            and _clamp_stars(u.stars) == 1
            for u in state.board.values()
        )
        has_higher_star_owned = norm_offer_id in TROOPS and any(
            not _is_board_modifier(u.troop_id)
            and _normalize_id(u.troop_id) == norm_offer_id
            and _clamp_stars(u.stars) >= 2
            for u in list(state.board.values()) + [b for b in state.bench if b is not None]
        )
        occupied_1star_known_bench = sum(
            1
            for u in state.bench
            if u is not None
            and not _is_board_modifier(u.troop_id)
            and _normalize_id(u.troop_id) in TROOPS
            and _clamp_stars(u.stars) == 1
        )
        merge_threat = bool(will_merge or offer.has_upgrade_arrow)
        for idx, u in enumerate(state.bench):
            if u is None:
                continue
            mem_tid = _normalize_id(u.troop_id)
            live_occ = idx < len(obs.bench_slots) and obs.bench_slots[idx].occupied
            live_tid = _normalize_id(obs.bench_slots[idx].troop_id) if live_occ else ""
            if norm_offer_id in TROOPS and (
                mem_tid == norm_offer_id or live_tid == norm_offer_id
            ):
                protected.add(idx)
                continue
            if merge_threat:
                if not has_confirmed_1star and (
                    mem_tid in ("", "unknown")
                    or (live_occ and live_tid in ("", "unknown"))
                ):
                    protected.add(idx)
                    continue
                if (
                    not has_confirmed_1star
                    and not has_higher_star_owned
                    and not has_unknown_board
                    and not has_unknown_bench
                    and occupied_1star_known_bench <= 2
                    and _clamp_stars(u.stars) == 1
                ):
                    protected.add(idx)
        return protected

    def _collect_proactive_cleanup_candidates(
        self,
        obs: ScreenObservation,
        state: MatchShadowState,
        best_subset_unit_ids: set[int],
        *,
        effective_round: int,
        effective_hp: int,
        pool_maps: tuple[dict[str, int], dict[str, int], dict[str, int]] | None = None,
        arena_mod: str = "",
        bench_info: list[tuple[int, OwnedUnit, float, int]] | None = None,
        raw_state: MatchShadowState | None = None,
    ) -> list[tuple[int, OwnedUnit, float, int]]:
        if obs.mode != ScreenMode.DEPLOY:
            return []
        orig_state = raw_state if raw_state is not None else state
        if pool_maps is None:
            pool_maps = self._compute_pool_maps(state)
        if bench_info is None:
            bench_info = self._rank_sellable_bench_units(
                state,
                best_subset_unit_ids,
                effective_round=effective_round,
                effective_hp=effective_hp,
                pool_maps=pool_maps,
                arena_mod=arena_mod,
                obs=obs,
            )
        if not bench_info:
            return []

        is_first_choice = arena_mod == "first_choice" and bool(
            getattr(state, "first_choice_available", False)
        )
        buy_stars = 2 if is_first_choice else 1
        protected: set[int] = set()
        for offer in obs.shop:
            if offer.troop_id is None and offer.cost is None and not offer.affordable:
                continue
            w_merge = self._will_offer_merge(offer, state, buy_stars=buy_stars, obs=obs)
            if w_merge or offer.has_upgrade_arrow:
                protected |= self._protected_merge_bench_slots(
                    offer, state, obs, w_merge
                )

        board_tids: set[str] = {
            _normalize_id(u.troop_id)
            for u in state.board.values()
            if not _is_board_modifier(u.troop_id)
            and _normalize_id(u.troop_id) in TROOPS
        }
        if obs.board_slots:
            for sr in obs.board_slots.values():
                if sr.occupied and _normalize_id(sr.troop_id) in TROOPS:
                    board_tids.add(_normalize_id(sr.troop_id))

        eff_bench_tids: Counter[str] = Counter()
        for idx, u in enumerate(state.bench):
            mem_t = _normalize_id(u.troop_id) if u is not None else ""
            live_occ = idx < len(obs.bench_slots) and obs.bench_slots[idx].occupied
            live_t = _normalize_id(obs.bench_slots[idx].troop_id) if live_occ else ""
            chosen_t = mem_t if mem_t in TROOPS else (live_t if live_t in TROOPS else "")
            if chosen_t:
                eff_bench_tids[chosen_t] += 1
            if live_t in TROOPS and live_t != chosen_t:
                eff_bench_tids[live_t] += 1

        owned_copies_map, max_stars_map, opp_taken_map = pool_maps
        is_spirit_empress = _normalize_id(state.ruler) == "spirit_empress"
        is_duchess_merge_v2 = self._is_duchess_merge_v2(state)
        fresh_opp_taken_cln: dict[str, int] = opp_taken_map
        if is_duchess_merge_v2:
            opp_taken_map, fresh_opp_taken_cln, _ = self._decay_opp_taken_for_duchess(
                state, opp_taken_map, effective_round, obs
            )
        is_bench_full = (
            self._is_bench_full(obs, state)
            or sum(1 for u in state.bench if u is not None) >= BENCH_SIZE
        )

        top_meta_cores: set[str] = set()
        board_traits: Counter[str] = Counter()
        primary_denial_slot: int | None = None
        empress_cash_stalled = False
        if is_spirit_empress or is_duchess_merge_v2:
            ranked_meta = self.score_meta_archetypes(state, obs=obs)
            if ranked_meta:
                top_meta_cores.update(ranked_meta[0][0].core_troops)
                if (
                    is_duchess_merge_v2
                    and len(ranked_meta) > 1
                    and ranked_meta[1][1] >= ranked_meta[0][1] - 3.5
                ):
                    top_meta_cores.update(ranked_meta[1][0].core_troops)
            seen_bt: set[str] = set()
            for b_u in state.board.values():
                if _is_board_modifier(b_u.troop_id):
                    continue
                bspec = get_troop(b_u.troop_id)
                if bspec.troop_id != "unknown" and bspec.troop_id not in seen_bt:
                    seen_bt.add(bspec.troop_id)
                    for t in bspec.traits:
                        board_traits[t] += 1
                if b_u.item_id:
                    bitem = get_item(b_u.item_id)
                    if (
                        bitem.kind == "emblem"
                        and bitem.granted_trait in TRAITS
                        and bitem.granted_trait not in bspec.traits
                    ):
                        board_traits[bitem.granted_trait] += 1
        if is_spirit_empress:
            min_visible_shop_cost = min(
                (
                    int(o_s.cost)
                    if (o_s.cost is not None and o_s.cost > 0)
                    else get_troop(o_s.troop_id).cost
                    for o_s in (obs.shop or ())
                    if _normalize_id(o_s.troop_id) in TROOPS
                ),
                default=None,
            )
            eff_elx_cln = obs.elixir if obs.elixir is not None else getattr(state, "elixir", None)
            real_board_cln = sum(
                1 for u_b in state.board.values() if not _is_board_modifier(u_b.troop_id)
            )
            eff_cap_cln = (
                obs.team_cap
                if (obs.team_cap is not None and obs.team_cap > 0)
                else max(1, state.team_cap)
            )
            empress_cash_stalled = bool(
                min_visible_shop_cost is not None
                and eff_elx_cln is not None
                and eff_elx_cln < min_visible_shop_cost
                and real_board_cln >= eff_cap_cln
            )
            is_1v1_cln, _ = self._is_1v1_endgame_state(
                state,
                obs,
                getattr(self, "_belief_tracker", None),
            )
            opp_map_cln = self._opponent_copies_map(state, obs)
            primary_denial_slot, _ = self._active_1v1_denial_bench_slots(
                state,
                obs,
                is_1v1=is_1v1_cln,
                opp_map=opp_map_cln,
                best_subset_unit_ids=best_subset_unit_ids,
            )

        protected_near_3star_cln: set[int] = set()
        excess_near_3star_cln: set[int] = set()
        offboard_2star_cln: set[int] = set()
        excess_offboard_2star_cln: set[int] = set()
        if is_duchess_merge_v2:
            (
                protected_near_3star_cln,
                excess_near_3star_cln,
                offboard_2star_cln,
                excess_offboard_2star_cln,
            ) = self._duchess_bench_protection_sets(
                state,
                best_subset_unit_ids,
                effective_round=effective_round,
                owned_copies_map=owned_copies_map,
                max_stars_map=max_stars_map,
                fresh_opp_taken=fresh_opp_taken_cln,
                board_troops=board_tids,
                board_traits=board_traits,
                bench_troop_counts=eff_bench_tids,
                top_meta_cores=top_meta_cores,
                arena_mod=arena_mod,
                obs=obs,
            )

        known_candidates: list[tuple[int, OwnedUnit, float, int]] = []
        unknown_candidates: list[tuple[int, OwnedUnit, float, int]] = []
        for idx, u, keep_val, refund in bench_info:
            if self._blocked_sale(idx, orig_state, obs, u):
                continue
            if self._blocked_sale(idx, state, obs, u):
                continue
            if self._is_unconfirmed_banner_placeholder(idx, orig_state, obs, u):
                continue
            if arena_mod == "echo_bench" and idx == 4:
                continue
            if not is_bench_full and not empress_cash_stalled and arena_mod == "pandoras_bench" and idx == 4:
                continue
            if idx in protected:
                continue
            if id(u) in best_subset_unit_ids:
                continue
            stars = _clamp_stars(u.stars)
            live_occ = idx < len(obs.bench_slots) and obs.bench_slots[idx].occupied
            live_stars = (
                int(obs.bench_slots[idx].stars)
                if (
                    live_occ
                    and obs.bench_slots[idx].stars is not None
                    and 1 <= obs.bench_slots[idx].stars <= 4
                )
                else stars
            )
            if live_stars >= 3 or stars >= 3:
                continue
            if not is_spirit_empress:
                if is_duchess_merge_v2 and idx in protected_near_3star_cln:
                    continue
                is_duchess_excess_2star = bool(
                    is_duchess_merge_v2
                    and idx in excess_offboard_2star_cln
                    and stars == 2
                    and live_stars == 2
                    and u.item_id is None
                    and keep_val <= 8.5
                )
                if not is_duchess_excess_2star and (
                    keep_val > 8.5 or stars != 1 or live_stars >= 2
                ):
                    continue
            else:
                if stars > 2 or live_stars > 2 or u.item_id is not None:
                    continue
            mem_t = _normalize_id(u.troop_id)
            live_t = _normalize_id(obs.bench_slots[idx].troop_id) if live_occ else ""
            is_live_pair = False
            is_meta_or_major = False
            for check_t in (mem_t, live_t):
                if check_t in TROOPS:
                    rem_p, need_p, _ = self._remaining_pool_and_needed(
                        check_t, owned_copies_map, max_stars_map, opp_taken_map
                    )
                    pool_blk = (
                        max_stars_map.get(check_t, 0) >= 4
                        or rem_p == 0
                        or rem_p < need_p
                    )
                    if not pool_blk:
                        if check_t in board_tids:
                            # Protect on-board pair (unless cash-stalled on a lone 1* copy of a >=3* board unit or C/D-tier >=2* board unit)
                            has_3star_board_copy = any(
                                not _is_board_modifier(bu_c.troop_id)
                                and _normalize_id(bu_c.troop_id) == check_t
                                and _clamp_stars(bu_c.stars) >= 3
                                for bu_c in state.board.values()
                            )
                            if not (
                                empress_cash_stalled
                                and stars == 1
                                and eff_bench_tids.get(check_t, 0) < 2
                                and (
                                    has_3star_board_copy
                                    or MTGG_S12_TROOP_TIERS.get(check_t, "B") in ("C", "D")
                                )
                            ) and not (
                                is_duchess_merge_v2
                                and is_bench_full
                                and idx in excess_near_3star_cln
                            ):
                                is_live_pair = True
                                break
                        elif not empress_cash_stalled and eff_bench_tids.get(check_t, 0) >= 2:
                            # Off-board bench pair: keep while liquid, but liquidate to unfreeze 0-elixir stall!
                            if not (
                                is_duchess_merge_v2
                                and is_bench_full
                                and idx in excess_near_3star_cln
                            ):
                                is_live_pair = True
                                break
                    if is_spirit_empress and not pool_blk and not empress_cash_stalled:
                        if check_t in top_meta_cores:
                            is_meta_or_major = True
                        elif check_t not in board_tids and any(
                            (board_traits.get(t, 0) + 1) >= 4
                            and (board_traits.get(t, 0) + 1) in TRAITS[t].thresholds
                            for t in TROOPS[check_t].traits
                            if t in TRAITS
                        ):
                            is_meta_or_major = True
            if is_live_pair:
                continue
            if is_spirit_empress:
                # Protect active 1v1 denial slot unless Rule C released it on a 5/5 full bench (keep_val <= 8.5)
                if idx == primary_denial_slot and (not is_bench_full or keep_val > 8.5):
                    continue
                if is_meta_or_major and (not is_bench_full or keep_val > 8.5):
                    continue
                if (mem_t not in TROOPS and live_t not in TROOPS) and keep_val > 8.5:
                    continue
            if mem_t in TROOPS or live_t in TROOPS:
                known_candidates.append((idx, u, keep_val, refund))
            else:
                unknown_candidates.append((idx, u, keep_val, refund))

        # Duchess Merge V2 Anti-Clog & Late-Game Off-Board 2* Breaker:
        # From R3 onward with elixir >= 2 on a 5/5 full bench, always free >= 1 cycling slot
        # by selling the lowest merge-proximity / keep-value safe bench unit (never >=3*, never board-critical).
        if is_duchess_merge_v2 and not known_candidates and is_bench_full and effective_round >= 3:
            eff_elx_dv2 = obs.elixir if obs.elixir is not None else getattr(state, "elixir", None)
            if eff_elx_dv2 is not None and eff_elx_dv2 >= 2:
                tiered: dict[int, list[tuple[int, OwnedUnit, float, int]]] = {
                    0: [],
                    1: [],
                    2: [],
                    3: [],
                    4: [],
                }
                for idx, u, keep_val, refund in bench_info:
                    if self._blocked_sale(idx, orig_state, obs, u):
                        continue
                    if self._blocked_sale(idx, state, obs, u):
                        continue
                    if self._is_unconfirmed_banner_placeholder(idx, orig_state, obs, u):
                        continue
                    if arena_mod == "echo_bench" and idx == 4:
                        continue
                    if idx in protected:
                        continue
                    if id(u) in best_subset_unit_ids:
                        continue
                    if u.item_id is not None:
                        continue
                    stars = _clamp_stars(u.stars)
                    live_occ = idx < len(obs.bench_slots) and obs.bench_slots[idx].occupied
                    live_stars = (
                        int(obs.bench_slots[idx].stars)
                        if (
                            live_occ
                            and obs.bench_slots[idx].stars is not None
                            and 1 <= obs.bench_slots[idx].stars <= 4
                        )
                        else stars
                    )
                    if stars >= 3 or live_stars >= 3:
                        continue
                    mem_t = _normalize_id(u.troop_id)
                    live_t = _normalize_id(obs.bench_slots[idx].troop_id) if live_occ else ""
                    tid = mem_t if mem_t in TROOPS else (live_t if live_t in TROOPS else "")
                    if not tid:
                        continue
                    if stars == 1 and live_stars == 1:
                        if tid not in board_tids and eff_bench_tids.get(tid, 0) < 2:
                            tiered[0].append((idx, u, keep_val, refund))
                        elif idx in excess_near_3star_cln or idx not in protected_near_3star_cln:
                            tiered[2].append((idx, u, keep_val, refund))
                        elif eff_elx_dv2 >= 6:
                            tiered[4].append((idx, u, keep_val, refund))
                    elif stars == 2 and live_stars == 2 and idx in offboard_2star_cln:
                        if idx in excess_offboard_2star_cln or (
                            effective_round >= 5 and eff_elx_dv2 >= 6
                        ):
                            tiered[1].append((idx, u, keep_val, refund))
                        else:
                            tiered[3].append((idx, u, keep_val, refund))
                for t_lvl in (0, 1, 2, 3, 4):
                    if tiered[t_lvl]:
                        return tiered[t_lvl]

        # Never sell an unknown/synthesized slot while any concrete known trash unit exists!
        return known_candidates if known_candidates else unknown_candidates

    def _proactive_bench_cleanup(
        self,
        obs: ScreenObservation,
        state: MatchShadowState,
        best_subset_unit_ids: set[int],
        *,
        effective_round: int,
        effective_hp: int,
        pool_maps: tuple[dict[str, int], dict[str, int], dict[str, int]] | None = None,
        arena_mod: str = "",
        bench_info: list[tuple[int, OwnedUnit, float, int]] | None = None,
        raw_state: MatchShadowState | None = None,
        candidates: list[tuple[int, OwnedUnit, float, int]] | None = None,
    ) -> BotAction | None:
        if candidates is None:
            candidates = self._collect_proactive_cleanup_candidates(
                obs,
                state,
                best_subset_unit_ids,
                effective_round=effective_round,
                effective_hp=effective_hp,
                pool_maps=pool_maps,
                arena_mod=arena_mod,
                bench_info=bench_info,
                raw_state=raw_state,
            )
        if not candidates:
            return None

        is_spirit_empress = _normalize_id(state.ruler) == "spirit_empress"
        if is_spirit_empress:
            worst_slot, worst_unit, worst_keep, _ = min(
                candidates,
                key=lambda item: (
                    0 if (_clamp_stars(item[1].stars) == 2 and item[2] <= 8.5) else 1,
                    MTGG_TIER_ORDER.get(
                        MTGG_S12_TROOP_TIERS.get(_normalize_id(item[1].troop_id), "B"), 2
                    ),
                    round(item[2], 2),
                    -item[3],
                    item[0],
                ),
            )
        else:
            worst_slot, worst_unit, worst_keep, _ = min(
                candidates,
                key=lambda item: (
                    round(item[2], 2),
                    MTGG_TIER_ORDER.get(
                        MTGG_S12_TROOP_TIERS.get(_normalize_id(item[1].troop_id), "B"), 2
                    ),
                    -item[3],
                    item[0],
                ),
            )
        w_stars = _clamp_stars(worst_unit.stars)
        return BotAction(
            kind=ActionKind.SELL_BENCH,
            bench_slot=worst_slot,
            reason=(
                f"Proactive bench cleanup: selling {w_stars}-star {worst_unit.troop_id} "
                f"(keep={worst_keep:.1f}) for shop cycling"
            ),
        )

    def _has_upgradeable_board_for_cycling(
        self,
        state: MatchShadowState,
        obs: ScreenObservation,
        pool_maps: tuple[dict[str, int], dict[str, int], dict[str, int]],
        *,
        is_spirit_empress: bool = False,
    ) -> bool:
        owned_copies_map, max_stars_map, opp_taken_map = pool_maps
        for b_coord, b_u in state.board.items():
            if _is_board_modifier(b_u.troop_id):
                continue
            b_tid = _normalize_id(b_u.troop_id)
            obs_r = obs.board_slots.get(b_coord) if obs.board_slots else None
            eff_st = max(
                _clamp_stars(b_u.stars),
                int(obs_r.stars)
                if (
                    obs_r is not None
                    and obs_r.occupied
                    and obs_r.stars is not None
                    and 1 <= obs_r.stars <= 4
                )
                else 1,
            )
            if eff_st < 3:
                if b_tid not in TROOPS:
                    return True
                rem_p, need_p, _ = self._remaining_pool_and_needed(
                    b_tid, owned_copies_map, max_stars_map, opp_taken_map
                )
                if rem_p >= need_p:
                    return True
            elif eff_st == 3 and b_tid in TROOPS:
                rem_p, need_p, opp_t = self._remaining_pool_and_needed(
                    b_tid, owned_copies_map, max_stars_map, opp_taken_map
                )
                if rem_p >= need_p and (opp_t < 4 or is_spirit_empress):
                    return True
        return False

    def _early_strength_adj(
        self,
        offer: ShopOffer,
        state: MatchShadowState,
        effective_round: int,
        will_merge: bool,
    ) -> float:
        """Rounds 1-3 (Duchess): w x (early sim win rate - median troop) / 0.10 for a new 1* unit."""
        w = float(getattr(self, "early_strength", 0.0) or 0.0)
        tid = _normalize_id(offer.troop_id)
        if w <= 0.0 or will_merge or tid not in TROOPS or not 1 <= int(effective_round or 0) <= 3:
            return 0.0
        per_elixir = bool(getattr(self, "early_strength_per_elixir", EARLY_STRENGTH_PER_ELIXIR))
        table = (_early_strength_pe_table() if per_elixir and int(effective_round) >= 2
                 else _early_strength_table())
        if tid not in table or not self._is_duchess_merge_v2(state):
            return 0.0
        return w * (table[tid] - table["__median__"]) / 0.10

    def _priority_2_shop(
        self,
        obs: ScreenObservation,
        state: MatchShadowState,
        *,
        effective_cap: int,
        effective_hp: int,
        effective_round: int,
        effective_elixir: int | None,
        best_subset_unit_ids: set[int],
        current_best_score: float | None = None,
        current_best_rank: tuple[float, int] | None = None,
        subset_ctx: _SubsetSearchContext | None = None,
        belief: BeliefPoolTracker | None = None,
    ) -> BotAction | None:
        active_offers = [
            o
            for o in obs.shop
            if o.troop_id is not None or o.cost is not None or o.affordable
        ]
        if not active_offers:
            return None

        if current_best_score is None:
            has_real_units = any(
                not _is_board_modifier(u.troop_id) for u in state.board.values()
            ) or any(
                u is not None and not _is_board_modifier(u.troop_id) for u in state.bench
            )
            if subset_ctx is None and has_real_units:
                subset_ctx = self._prepare_subset_ctx(state, obs=obs)
            best_entries, current_best_score = self._find_best_subset(
                state, effective_cap, subset_ctx=subset_ctx
            )
            best_bc = sum(1 for e in best_entries if e[0] == "board")
            current_best_rank = (round(current_best_score + 0.01 * best_bc, 9), best_bc)

        allow_sell_bench = (obs.mode == ScreenMode.DEPLOY) or (
            _normalize_id(state.ruler) == "spirit_empress"
            and obs.mode == ScreenMode.BATTLE
        )
        bench_full = self._is_bench_full(obs, state)
        sell_state = self._state_with_live_full_bench(obs, state, bench_full)
        arena_mod = _effective_arena_modifier(obs, state)
        is_first_free = (
            arena_mod == "first_free"
            and bool(getattr(state, "first_free_available", False))
        )
        is_first_choice = (
            arena_mod == "first_choice"
            and bool(getattr(state, "first_choice_available", False))
        )
        sell_margin = (
            12.0
            if (effective_round <= 2 and effective_hp >= 7)
            else (0.0 if effective_hp <= 4 else 4.0)
        )
        if state.steady_income_rounds > 0 and effective_hp >= 5:
            sell_margin += 3.0
        if arena_mod == "smart_trade":
            sell_margin = max(0.0, sell_margin - 2.0)
        sell_margin *= self.tuning.sell_margin_scale

        effective_elixir_for_afford = None if obs.elixir is None else effective_elixir
        real_board_count = sum(
            1 for u in state.board.values() if not _is_board_modifier(u.troop_id)
        )
        pool_maps = self._compute_pool_maps(sell_state)

        board_has_frontline = False
        for b_coord, b_u in state.board.items():
            if _is_board_modifier(b_u.troop_id):
                continue
            b_tid = _normalize_id(b_u.troop_id)
            if b_tid not in TROOPS and obs.board_slots:
                sr = obs.board_slots.get(b_coord)
                if (
                    sr is not None
                    and sr.occupied
                    and _normalize_id(sr.troop_id) in TROOPS
                ):
                    b_tid = _normalize_id(sr.troop_id)
            if b_tid in TROOPS and TROOPS[b_tid].position_role in (
                "front_tank",
                "front_bruiser",
            ):
                board_has_frontline = True
                break

        evaluated: list[tuple[ShopOffer, float, bool, int, bool, float, float, int, int]] = []
        progress3_slots: set[int] = set()
        for offer in active_offers:
            val, will_merge = self._simulate_buy_value(
                offer,
                state,
                effective_cap=effective_cap,
                current_best_score=current_best_score,
                current_best_rank=current_best_rank,
                subset_ctx=subset_ctx,
                pool_maps=pool_maps,
                effective_round=effective_round,
                arena_mod=arena_mod,
                first_free_active=is_first_free,
                first_choice_active=is_first_choice,
                belief=belief,
                obs=obs,
            )
            val += self._early_strength_adj(offer, state, effective_round, will_merge)
            sim_delta = getattr(self, "_last_sim_board_delta", 0.0)
            denial_val = getattr(self, "_last_sim_denial_val", 0.0)
            trait_matches = getattr(self, "_last_sim_trait_matches", 0)
            max_merged_stars = getattr(self, "_last_sim_max_merged_stars", 0)
            if getattr(self, "shop_keep", SHOP_KEEP) and getattr(self, "_last_sim_progress3", False):
                progress3_slots.add(offer.slot)
            cost = (
                offer.cost
                if offer.cost is not None
                else (get_troop(offer.troop_id).cost if _normalize_id(offer.troop_id) in TROOPS else 2)
            )
            affordable_now = self._can_afford(
                offer,
                effective_elixir_for_afford,
                arena_mod=arena_mod,
                first_free_available=is_first_free,
            )
            evaluated.append(
                (
                    offer,
                    val,
                    will_merge,
                    max(1, int(cost)),
                    affordable_now,
                    sim_delta,
                    denial_val,
                    trait_matches,
                    max_merged_stars,
                )
            )

        # Every purchase rerolls all 3 cards and the shop carries over between rounds (recordings,
        # 289/289 boundaries). A merge or 3* step we cannot pay for yet survives untouched until
        # next round's elixir unless another buy or a cycle rerolls it away (recordings: Pekka merge
        # in the shop at 2/3 elixir, a Stab Goblin cycle bought instead).
        shop_hold: tuple[ShopOffer, float, int] | None = None
        if getattr(self, "shop_keep", SHOP_KEEP) and effective_elixir_for_afford is not None and not is_first_free:
            holds = [
                (o_h, v_h, c_h)
                for o_h, v_h, wm_h, c_h, aff_h, _, _, _, _ in evaluated
                if not aff_h
                and (wm_h or o_h.slot in progress3_slots)
                and _normalize_id(o_h.troop_id) in TROOPS
                and v_h >= SHOP_HOLD_MIN_VALUE
                and c_h - effective_elixir_for_afford <= SHOP_HOLD_INCOME
            ]
            if holds:
                shop_hold = max(holds, key=lambda h: h[1])
        self._shop_hold = shop_hold

        is_1v1_endgame, _ = self._is_1v1_endgame_state(state, obs, belief)
        opp_map_shop = self._opponent_copies_map(state, obs)
        primary_denial_slot_shop, _ = self._active_1v1_denial_bench_slots(
            sell_state,
            obs,
            is_1v1=is_1v1_endgame,
            opp_map=opp_map_shop,
            best_subset_unit_ids=best_subset_unit_ids,
        )
        is_spirit_empress = _normalize_id(state.ruler) == "spirit_empress"
        is_duchess_merge_v2 = self._is_duchess_merge_v2(state)
        cycling_pool_maps = pool_maps
        duchess_board_tids: set[str] = set()
        duchess_bench_tids: Counter[str] = Counter()
        duchess_owned_2stars: set[str] = set()
        duchess_fresh_opp_p2: dict[str, int] = pool_maps[2]
        duchess_board_2plus_count = 0
        duchess_has_3star_board = False
        board_tids_p2: set[str] = set()
        board_2star_tids_p2: set[str] = set()
        for b_coord, b_u in state.board.items():
            if _is_board_modifier(b_u.troop_id):
                continue
            bt = _normalize_id(b_u.troop_id)
            eff_b_st = _clamp_stars(b_u.stars)
            if obs.board_slots:
                obs_br = obs.board_slots.get(b_coord)
                if (
                    obs_br is not None
                    and obs_br.occupied
                    and obs_br.stars is not None
                    and 1 <= obs_br.stars <= 4
                    and _normalize_id(obs_br.troop_id) in ("", "unknown", bt)
                ):
                    eff_b_st = max(eff_b_st, int(obs_br.stars))
            if eff_b_st >= 3:
                duchess_has_3star_board = True
            if eff_b_st >= 2:
                duchess_board_2plus_count += 1
            if bt in TROOPS:
                board_tids_p2.add(bt)
                if eff_b_st == 2:
                    board_2star_tids_p2.add(bt)
        if is_duchess_merge_v2:
            decayed_opp_p2, duchess_fresh_opp_p2, _ = self._decay_opp_taken_for_duchess(
                state, pool_maps[2], effective_round, obs
            )
            cycling_pool_maps = (pool_maps[0], pool_maps[1], decayed_opp_p2)
            duchess_board_tids = set(board_tids_p2)
            duchess_owned_2stars = set(board_2star_tids_p2)
            for s_u in sell_state.bench:
                if s_u is None or _is_board_modifier(s_u.troop_id):
                    continue
                st_tid = _normalize_id(s_u.troop_id)
                if st_tid in TROOPS:
                    duchess_bench_tids[st_tid] += 1
                    if _clamp_stars(s_u.stars) == 2:
                        duchess_owned_2stars.add(st_tid)
        duchess_late_no_3star_pivot_guard = (
            is_duchess_merge_v2
            and effective_round >= 5
            and not duchess_has_3star_board
            and duchess_board_2plus_count >= 4
            and real_board_count >= effective_cap
        )
        has_upgradeable_board = self._has_upgradeable_board_for_cycling(
            state,
            obs,
            cycling_pool_maps,
            is_spirit_empress=is_spirit_empress,
        )
        empress_board_tids: set[str] = set()
        empress_top_cores: set[str] = set()
        if is_spirit_empress:
            empress_board_tids = {
                _normalize_id(u.troop_id)
                for u in state.board.values()
                if not _is_board_modifier(u.troop_id)
                and _normalize_id(u.troop_id) in TROOPS
            }
            ranked_empress_meta = self.score_meta_archetypes(state, obs=obs)
            if ranked_empress_meta:
                empress_top_cores.update(ranked_empress_meta[0][0].core_troops)
                if (
                    len(ranked_empress_meta) > 1
                    and ranked_empress_meta[1][1] >= ranked_empress_meta[0][1] - 3.5
                ):
                    empress_top_cores.update(ranked_empress_meta[1][0].core_troops)

        rk_hold_ev = 0.0
        if (
            belief is not None
            and _normalize_id(state.ruler) == "royale_king"
            and effective_round <= 2
            and effective_hp >= 5
            and not is_first_free
            and not is_first_choice
        ):
            target_tids = [
                _normalize_id(u.troop_id)
                for u in list(state.board.values()) + [x for x in sell_state.bench if x is not None]
                if not _is_board_modifier(u.troop_id) and _normalize_id(u.troop_id) in TROOPS
            ]
            rk_hold_ev = belief.royale_king_hold_ev(
                round_number=effective_round,
                player_hp=effective_hp,
                elixir=effective_elixir if effective_elixir is not None else 0,
                target_troop_ids=target_tids,
            )

        bench_info = (
            self._rank_sellable_bench_units(
                sell_state,
                best_subset_unit_ids,
                effective_round=effective_round,
                effective_hp=effective_hp,
                pool_maps=pool_maps,
                arena_mod=arena_mod,
                obs=obs,
            )
            if allow_sell_bench
            else []
        )

        buy_stars_now = 2 if is_first_choice else 1
        occupied_bench_count = max(
            sum(1 for s in sell_state.bench if s is not None),
            sum(1 for sr in obs.bench_slots if sr.occupied) if obs.bench_slots else 0,
        )

        if (self.duchess_search and is_duchess_merge_v2 and effective_round == 1
                and obs.mode == ScreenMode.DEPLOY and effective_cap == 2 and real_board_count == 1
                and not occupied_bench_count and not is_first_free and (obs.time_left or 0) >= 5
                and obs.team_deployed == 1 and obs.elixir is not None
                and not any(it[2] or it[0].has_upgrade_arrow for it in evaluated)):
            from mt_search import opening_choice
            slot = matchup_slot(obs, state)
            opponents = tuple(o.ruler or "" for o in obs.opponents if not o.is_self and o.alive
                              and (slot is None or o.slot == slot))
            offers = [o for o, _, _, cost, ok, *_ in evaluated
                      if ok and o.troop_id in TROOPS and o.cost and cost <= obs.elixir]
            pick = opening_choice(state, offers, first_choice=is_first_choice,
                                  choose_carrier=self._choose_dagger_carrier,
                                  opponents=opponents, modifier=arena_mod)
            if pick is not None:
                return BotAction(ActionKind.BUY_SHOP, f"Opening pair with {pick.troop_id}",
                                 shop_slot=pick.slot)

        # Step 2A: Directly affordable offers
        best_direct: tuple[BotAction, float, bool] | None = None
        affordable_candidates = [item for item in evaluated if item[4]]
        has_competing_3plus_merge_2a = any(
            item[2] and item[8] >= 3 for item in affordable_candidates
        )
        allow_critical_denial_2a = is_1v1_endgame and not has_competing_3plus_merge_2a
        def _step2a_tier(item_t: tuple[ShopOffer, float, bool, int, bool, float, float, int, int]) -> float:
            if item_t[2] and item_t[8] >= 3:
                return 4
            if allow_critical_denial_2a and item_t[6] >= 18.0:
                return 3
            if item_t[2]:
                return 2
            if item_t[0].slot in progress3_slots:
                return 1.5
            if allow_critical_denial_2a and item_t[6] >= 14.0:
                return 1
            return 0

        if is_first_free:
            affordable_candidates.sort(
                key=lambda x: (
                    _step2a_tier(x),
                    x[1] + x[3] * 2.5,
                    x[3],
                    -x[0].slot,
                ),
                reverse=True,
            )
        else:
            affordable_candidates.sort(
                key=lambda x: (
                    _step2a_tier(x),
                    x[1] / x[3],
                    x[1],
                    -x[0].slot,
                ),
                reverse=True,
            )
        for offer, val, will_merge, cost, _, sim_delta, denial_val, trait_matches, _ in affordable_candidates:
            if (
                shop_hold is not None
                and not will_merge
                and offer.slot not in progress3_slots
                and val < shop_hold[1] + SHOP_HOLD_MARGIN
            ):
                continue
            norm_offer_id = _normalize_id(offer.troop_id)
            offer_needs_frontline = (
                not board_has_frontline
                and norm_offer_id in TROOPS
                and TROOPS[norm_offer_id].position_role in ("front_tank", "front_bruiser")
            )
            if (
                rk_hold_ev > 0.0
                and real_board_count >= 1
                and not will_merge
                and not offer_needs_frontline
                and norm_offer_id in TROOPS
                and cost <= 3
                and trait_matches == 0
                and denial_val < 10.0
            ):
                continue
            if (
                not will_merge
                and not (is_first_free or is_first_choice)
                and effective_round >= 3
                and real_board_count >= effective_cap
                and norm_offer_id in TROOPS
                and cost >= 4
                and trait_matches == 0
                and sim_delta <= 0.5
                and denial_val < 8.0
            ):
                continue
            if is_duchess_merge_v2 and effective_round >= 4 and real_board_count >= effective_cap:
                min_buy_value = 20.0
            else:
                min_buy_value = 9.0 if real_board_count >= effective_cap else 6.0
            if not will_merge and val < min_buy_value:
                continue
            # Duchess Merge V2 Early-Game Discipline (Rounds 1-4):
            # Block non-merge 4-5 cost 1* singles unless completing a 3* chase or below cap with no cheaper viable unit.
            if (
                is_duchess_merge_v2
                and not will_merge
                and not (is_first_free or is_first_choice)
                and effective_round <= 4
                and norm_offer_id in TROOPS
                and cost >= 4
                and denial_val < 14.0
                and norm_offer_id not in duchess_owned_2stars
            ):
                has_cheaper_viable_dv2 = any(
                    aff_c
                    and _normalize_id(o_c.troop_id) in TROOPS
                    and c_c <= 3
                    and (wm_c or v_c >= min_buy_value)
                    for o_c, v_c, wm_c, c_c, aff_c, _, _, _, _ in evaluated
                )
                if real_board_count >= effective_cap or has_cheaper_viable_dv2:
                    continue
            # Duchess Merge V2 Late-Game Pivot Discipline (R5+ with 0 3* and >=4 2*+ board):
            # Block stray 4-5 cost 1* singles that don't merge, aren't already owned, lack >=16 board_delta, and aren't 1v1 denial.
            if (
                duchess_late_no_3star_pivot_guard
                and not will_merge
                and not (is_first_free or is_first_choice)
                and norm_offer_id in TROOPS
                and cost >= 4
                and denial_val < 14.0
                and norm_offer_id not in duchess_board_tids
                and duchess_bench_tids.get(norm_offer_id, 0) == 0
                and sim_delta < 16.0
            ):
                continue
            # Spirit Empress Early-Round Merge-Engine Discipline (Rounds 1-3):
            # Never blow all early elixir on non-merging 4-5 cost 1* bricks while cheap 2-3 cost merge/cycle fuel exists!
            if (
                is_spirit_empress
                and not will_merge
                and not (is_first_free or is_first_choice)
                and norm_offer_id in TROOPS
                and effective_elixir_for_afford is not None
                and denial_val < 14.0
            ):
                has_cheaper_shop_fuel = any(
                    _normalize_id(o_c.troop_id) in TROOPS and c_c <= 3
                    for o_c, _, _, c_c, _, _, _, _, _ in evaluated
                )
                if (
                    effective_round <= 2
                    and cost >= 4
                    and effective_elixir_for_afford < 7
                    and (real_board_count >= effective_cap or has_cheaper_shop_fuel)
                ):
                    continue
                if (
                    effective_round == 3
                    and cost >= 5
                    and effective_elixir_for_afford <= 6
                    and real_board_count >= effective_cap
                ):
                    continue
            if (
                is_spirit_empress
                and allow_sell_bench
                and has_upgradeable_board
                and not will_merge
                and not (is_first_free or is_first_choice)
                and real_board_count >= effective_cap
                and sim_delta <= SWAP_HYSTERESIS
                and not offer_needs_frontline
                and denial_val < 14.0
                and norm_offer_id in TROOPS
                and norm_offer_id not in empress_board_tids
                and (
                    norm_offer_id not in empress_top_cores
                    or effective_round <= 3
                    or (effective_elixir_for_afford is not None and effective_elixir_for_afford <= 4 and cost >= 4)
                )
            ):
                in_shop_copies_2a = sum(
                    1
                    for o_i, _, _, _, _, _, _, _, _ in evaluated
                    if _normalize_id(o_i.troop_id) == norm_offer_id
                )
                allow_relaxed_cheap_pair = (
                    (
                        self.tuning.empress_offplan_buy_relax >= 0.15
                        and norm_offer_id == "spear_goblin"
                        and occupied_bench_count <= BENCH_SIZE - 2
                    )
                    or (
                        self.tuning.empress_offplan_buy_relax >= 0.30
                        and cost == 2
                        and occupied_bench_count <= BENCH_SIZE - 2
                        and self._is_empress_quest_rush(state, obs)
                    )
                    or (
                        self.tuning.empress_offplan_buy_relax >= 0.60
                        and cost == 3
                        and occupied_bench_count <= BENCH_SIZE - 2
                        and (effective_elixir_for_afford is None or effective_elixir_for_afford >= 5)
                        and self._is_empress_quest_rush(state, obs)
                    )
                )
                if in_shop_copies_2a < 2 and not allow_relaxed_cheap_pair:
                    continue

            can_direct_buy = (not bench_full) or (
                will_merge
                and self._can_buy_into_full_bench(
                    offer, state, obs, buy_stars=buy_stars_now
                )
            )
            if can_direct_buy:
                # Prevent 3/5 -> 4/5 or 4/5 -> 5/5 -> Step 2C immediate sell (-1 elixir thrashing loop)
                in_shop_copies_thrash = (
                    sum(
                        1
                        for o_i, _, _, _, _, _, _, _, _ in evaluated
                        if _normalize_id(o_i.troop_id) == norm_offer_id
                    )
                    if norm_offer_id in TROOPS
                    else 0
                )
                check_4of5_thrash = (
                    occupied_bench_count >= BENCH_SIZE - 1
                    and sim_delta <= SWAP_HYSTERESIS
                )
                check_3of5_thrash = (
                    not is_spirit_empress
                    and occupied_bench_count >= BENCH_SIZE - 2
                    and sim_delta <= 0.0
                    and denial_val < 14.0
                    and norm_offer_id not in board_tids_p2
                    and in_shop_copies_thrash < 2
                )
                if (
                    not bench_full
                    and allow_sell_bench
                    and not will_merge
                    and not (is_first_free or is_first_choice)
                    and not offer_needs_frontline
                    and real_board_count >= effective_cap
                    and norm_offer_id in TROOPS
                    and (check_4of5_thrash or check_3of5_thrash)
                ):
                    free_idx = next(
                        (i for i, slot_u in enumerate(sell_state.bench) if slot_u is None),
                        None,
                    )
                    if free_idx is not None:
                        post_bench = list(sell_state.bench)
                        post_bench[free_idx] = OwnedUnit(norm_offer_id, buy_stars_now)
                        post_state = replace(sell_state, bench=post_bench)
                        post_info = self._bench_keep_values(
                            post_state,
                            best_subset_unit_ids,
                            effective_round=effective_round,
                            effective_hp=effective_hp,
                            arena_mod=arena_mod,
                            obs=obs,
                        )
                        post_keep = next(
                            (kv for idx_k, _, kv, _ in post_info if idx_k == free_idx),
                            0.0,
                        )
                        if allow_critical_denial_2a and denial_val >= 2.0:
                            post_keep += denial_val * 1.4
                        if check_3of5_thrash and not check_4of5_thrash:
                            pushes_desperate_sell = bool(
                                DESPERATE_CYCLE_LOGIC
                                and has_upgradeable_board
                                and (obs.time_left is None or obs.time_left >= 3)
                                and self._must_improve_reason(
                                    obs, state, effective_hp, effective_round
                                )
                                is not None
                            )
                            if post_keep <= 8.5 and (
                                pushes_desperate_sell
                                or (is_duchess_merge_v2 and effective_round >= 4)
                            ):
                                continue
                        if check_4of5_thrash:
                            existing_min_keep = min(
                                (kv for _, _, kv, _ in bench_info), default=999.0
                            )
                            if post_keep <= 8.5 and (
                                existing_min_keep > 8.5
                                or (
                                    existing_min_keep >= 3.0
                                    and post_keep <= existing_min_keep + 1.0
                                )
                            ):
                                continue
                            if (
                                is_duchess_merge_v2
                                and effective_round >= 3
                                and denial_val < 14.0
                                and norm_offer_id not in duchess_owned_2stars
                                and post_keep <= existing_min_keep + 1.5
                            ):
                                continue

                action = BotAction(
                    kind=ActionKind.BUY_SHOP,
                    shop_slot=offer.slot,
                    reason=(
                        f"Buying {'merge ' if will_merge else ''}{offer.troop_id or 'unknown'} "
                        f"(cost={0 if is_first_free else cost}, value={val:.1f})"
                    ),
                )
                best_direct = (action, val, will_merge)
                break
            # Bench is 5/5 full and offer is not a confirmed direct merge (DEPLOY only):
            # sell worst ballast ONLY if strictly safe and won't trigger buy-sell thrashing!
            if allow_sell_bench and bench_info and not will_merge:
                protected_slots = self._protected_merge_bench_slots(
                    offer, sell_state, obs, will_merge
                )
                for other_o, _, other_m, _, _, _, _, _, _ in evaluated:
                    if other_o.slot != offer.slot and (other_m or other_o.has_upgrade_arrow):
                        protected_slots |= self._protected_merge_bench_slots(
                            other_o, sell_state, obs, other_m
                        )
                safe_bench_2a = [
                    item
                    for item in bench_info
                    if item[0] not in protected_slots
                    and not self._blocked_sale(
                        item[0], state, obs, item[1]
                    )
                    and not self._blocked_sale(
                        item[0], sell_state, obs, item[1]
                    )
                    and not self._is_unconfirmed_banner_placeholder(
                        item[0], state, obs, item[1]
                    )
                    and not (
                        _clamp_stars(item[1].stars) >= 2
                        and get_troop(item[1].troop_id).cost >= 4
                        and not (is_spirit_empress and item[2] <= 8.5)
                        and not (
                            is_duchess_merge_v2
                            and _clamp_stars(item[1].stars) == 2
                            and item[1].item_id is None
                            and (
                                item[2] <= 8.5
                                or (
                                    effective_round >= 5
                                    and effective_elixir_for_afford is not None
                                    and effective_elixir_for_afford >= 6
                                    and _normalize_id(item[1].troop_id) not in duchess_board_tids
                                    and duchess_bench_tids.get(_normalize_id(item[1].troop_id), 0) < 2
                                )
                            )
                        )
                    )
                ]
                if arena_mod == "echo_bench":
                    non_b4_2a = [item for item in safe_bench_2a if item[0] != 4]
                    if non_b4_2a:
                        safe_bench_2a = non_b4_2a
                known_2a = [
                    item
                    for item in safe_bench_2a
                    if _normalize_id(item[1].troop_id) in TROOPS
                ]
                if known_2a:
                    safe_bench_2a = known_2a
                if safe_bench_2a:
                    worst_slot, worst_unit, worst_keep, worst_refund = min(
                        safe_bench_2a,
                        key=lambda item: (
                            round(item[2], 2),
                            MTGG_TIER_ORDER.get(
                                MTGG_S12_TROOP_TIERS.get(
                                    _normalize_id(item[1].troop_id), "B"
                                ),
                                2,
                            ),
                            -item[3],
                            item[0],
                        ),
                    )
                    passes_post_keep = True
                    if (
                        real_board_count >= effective_cap
                        and sim_delta <= SWAP_HYSTERESIS
                        and not offer_needs_frontline
                    ):
                        if norm_offer_id not in TROOPS:
                            passes_post_keep = False
                        else:
                            post_bench_2a = list(sell_state.bench)
                            post_bench_2a[worst_slot] = OwnedUnit(
                                norm_offer_id, buy_stars_now
                            )
                            post_state_2a = replace(sell_state, bench=post_bench_2a)
                            post_info_2a = self._bench_keep_values(
                                post_state_2a,
                                best_subset_unit_ids,
                                effective_round=effective_round,
                                effective_hp=effective_hp,
                                arena_mod=arena_mod,
                                obs=obs,
                            )
                            post_keep_2a = next(
                                (
                                    kv
                                    for idx_k, _, kv, _ in post_info_2a
                                    if idx_k == worst_slot
                                ),
                                0.0,
                            )
                            if allow_critical_denial_2a and denial_val >= 2.0:
                                post_keep_2a += denial_val * 1.4
                            worst_loss = max(
                                0,
                                get_troop(worst_unit.troop_id).cost - worst_refund,
                            )
                            passes_post_keep = (
                                post_keep_2a > 9.5
                                and post_keep_2a
                                > worst_keep
                                + max(3.0, 0.5 * sell_margin)
                                + 2.0 * worst_loss
                            )
                    if (
                        passes_post_keep
                        and worst_keep + max(2.0, 0.5 * sell_margin) + 2.0 < val
                    ):
                        action = BotAction(
                            kind=ActionKind.SELL_BENCH,
                            bench_slot=worst_slot,
                            reason=f"Clearing full bench ({worst_unit.troop_id}) for stronger shop card {offer.troop_id}",
                        )
                        best_direct = (action, val - worst_keep, False)
                        break

        if best_direct is not None and best_direct[2]:
            return best_direct[0]

        # Step 2B: Liquidation Lookahead (DEPLOY only, when elixir is known and < cost)
        best_liq: tuple[BotAction, float, bool] | None = None
        if allow_sell_bench and effective_elixir is not None and bench_info and not is_first_free:
            protected_near_3star_2b: set[int] = set()
            if is_duchess_merge_v2:
                duchess_board_traits_2b: Counter[str] = Counter()
                seen_bt_2b: set[str] = set()
                for b_u in state.board.values():
                    if _is_board_modifier(b_u.troop_id):
                        continue
                    bspec = get_troop(b_u.troop_id)
                    if bspec.troop_id != "unknown" and bspec.troop_id not in seen_bt_2b:
                        seen_bt_2b.add(bspec.troop_id)
                        for t_b in bspec.traits:
                            duchess_board_traits_2b[t_b] += 1
                    if b_u.item_id:
                        bitem = get_item(b_u.item_id)
                        if (
                            bitem.kind == "emblem"
                            and bitem.granted_trait in TRAITS
                            and bitem.granted_trait not in bspec.traits
                        ):
                            duchess_board_traits_2b[bitem.granted_trait] += 1
                duchess_top_cores_2b: set[str] = set()
                ranked_meta_2b = self.score_meta_archetypes(state, obs=obs)
                if ranked_meta_2b:
                    duchess_top_cores_2b.update(ranked_meta_2b[0][0].core_troops)
                    if len(ranked_meta_2b) > 1 and ranked_meta_2b[1][1] >= ranked_meta_2b[0][1] - 3.5:
                        duchess_top_cores_2b.update(ranked_meta_2b[1][0].core_troops)
                protected_near_3star_2b, _, _, _ = self._duchess_bench_protection_sets(
                    sell_state,
                    best_subset_unit_ids,
                    effective_round=effective_round,
                    owned_copies_map=pool_maps[0],
                    max_stars_map=pool_maps[1],
                    fresh_opp_taken=duchess_fresh_opp_p2,
                    board_troops=duchess_board_tids,
                    board_traits=duchess_board_traits_2b,
                    bench_troop_counts=duchess_bench_tids,
                    top_meta_cores=duchess_top_cores_2b,
                    arena_mod=arena_mod,
                    obs=obs,
                )
            unaffordable_candidates = [
                item
                for item in evaluated
                if not item[4] and item[0].cost is not None and item[0].cost > effective_elixir
            ]
            has_competing_3plus_merge_2b = any(
                item[2] and item[8] >= 3 for item in evaluated
            )
            allow_critical_denial_2b = is_1v1_endgame and not has_competing_3plus_merge_2b
            unaffordable_candidates.sort(
                key=lambda x: (
                    3
                    if (x[2] and x[8] >= 3)
                    else (2 if (allow_critical_denial_2b and x[6] >= 18.0) else (1 if x[2] else 0)),
                    x[1] / x[3],
                    x[1],
                    -x[0].slot,
                ),
                reverse=True,
            )

            for offer, val, will_merge, cost, _, board_delta, denial_val, trait_matches, max_merged_stars in unaffordable_candidates:
                if (
                    shop_hold is not None
                    and offer.slot != shop_hold[0].slot
                    and not will_merge
                    and val < shop_hold[1] + SHOP_HOLD_MARGIN
                ):
                    continue
                norm_offer_id = _normalize_id(offer.troop_id)
                if bench_full and will_merge and not self._can_buy_into_full_bench(
                    offer, state, obs, buy_stars=buy_stars_now
                ):
                    will_merge = False
                offer_needs_frontline = (
                    not board_has_frontline
                    and norm_offer_id in TROOPS
                    and TROOPS[norm_offer_id].position_role in ("front_tank", "front_bruiser")
                )
                if (
                    rk_hold_ev > 0.0
                    and real_board_count >= 1
                    and not will_merge
                    and not offer_needs_frontline
                    and norm_offer_id in TROOPS
                    and cost <= 3
                    and trait_matches == 0
                    and denial_val < 10.0
                ):
                    continue
                if (
                    is_duchess_merge_v2
                    and not will_merge
                    and not (is_first_free or is_first_choice)
                    and effective_round <= 4
                    and norm_offer_id in TROOPS
                    and cost >= 4
                    and denial_val < 14.0
                    and norm_offer_id not in duchess_owned_2stars
                ):
                    cheaper_min_2b = (
                        20.0
                        if (effective_round >= 4 and real_board_count >= effective_cap)
                        else (9.0 if real_board_count >= effective_cap else 6.0)
                    )
                    has_cheaper_viable_2b = any(
                        _normalize_id(o_c.troop_id) in TROOPS
                        and c_c <= 3
                        and (wm_c or v_c >= cheaper_min_2b)
                        for o_c, v_c, wm_c, c_c, _, _, _, _, _ in evaluated
                    )
                    if real_board_count >= effective_cap or has_cheaper_viable_2b:
                        continue
                if (
                    duchess_late_no_3star_pivot_guard
                    and not will_merge
                    and not (is_first_free or is_first_choice)
                    and norm_offer_id in TROOPS
                    and cost >= 4
                    and denial_val < 14.0
                    and norm_offer_id not in duchess_board_tids
                    and duchess_bench_tids.get(norm_offer_id, 0) == 0
                    and board_delta < 16.0
                ):
                    continue
                # A transient upgrade arrow does not identify which bench
                # partner must survive liquidation. Wait for the shop label.
                if norm_offer_id not in TROOPS and (not will_merge or state.ruler == "dagger_duchess"):
                    continue
                offer_on_board = (
                    norm_offer_id in TROOPS
                    and any(
                        not _is_board_modifier(u.troop_id)
                        and _normalize_id(u.troop_id) == norm_offer_id
                        for u in state.board.values()
                    )
                )
                # Never liquidate bench units for a non-merging shop card that neither
                # improves the board nor pairs with a unit already on the board.
                if not will_merge and board_delta <= 1.5 and not offer_on_board:
                    continue
                board_upgrades_or_enters = (
                    board_delta >= 1.5
                    or offer_on_board
                    or (effective_hp <= 4 and will_merge and max_merged_stars >= 3)
                )
                allow_liq_near_3star = bool(
                    (will_merge and max_merged_stars >= 3 and (offer_on_board or board_delta >= 1.5))
                    or (board_delta >= 16.0)
                )
                deficit = cost - effective_elixir
                protected_slots = self._protected_merge_bench_slots(
                    offer, sell_state, obs, will_merge
                )
                liquidatable = [
                    item
                    for item in bench_info
                    if item[0] not in protected_slots
                    and not (
                        not allow_liq_near_3star
                        and (
                            item[0] in protected_near_3star_2b
                            or (
                                _clamp_stars(item[1].stars) == 1
                                and _normalize_id(item[1].troop_id) in board_2star_tids_p2
                                and not (will_merge and (offer_on_board or board_delta >= 1.5))
                            )
                        )
                    )
                    and not self._blocked_sale(
                        item[0], state, obs, item[1]
                    )
                    and not self._blocked_sale(
                        item[0], sell_state, obs, item[1]
                    )
                    and not self._is_unconfirmed_banner_placeholder(
                        item[0], state, obs, item[1]
                    )
                    and not (
                        _clamp_stars(item[1].stars) >= 2
                        and get_troop(item[1].troop_id).cost >= 4
                        and not (is_spirit_empress and item[2] <= 8.5)
                        and not (
                            effective_hp <= 2 and will_merge and max_merged_stars >= 3
                        )
                        and not (
                            is_duchess_merge_v2
                            and _clamp_stars(item[1].stars) == 2
                            and item[1].item_id is None
                            and (
                                item[2] <= 8.5
                                or (
                                    effective_round >= 5
                                    and will_merge
                                    and _normalize_id(item[1].troop_id) not in duchess_board_tids
                                    and duchess_bench_tids.get(_normalize_id(item[1].troop_id), 0) < 2
                                )
                            )
                        )
                    )
                    and not (
                        item[0] == primary_denial_slot_shop
                        and not (will_merge and max_merged_stars >= 3)
                    )
                    and item[2] < val - sell_margin
                    and (will_merge or not self._bought_this_round(item[1], effective_round))
                    and not (
                        will_merge
                        and norm_offer_id in TROOPS
                        and _normalize_id(item[1].troop_id) == norm_offer_id
                    )
                    and (
                        will_merge
                        or (
                            (board_delta >= 3.5 or get_troop(item[1].troop_id).cost < cost)
                            and not (_clamp_stars(item[1].stars) >= 2 and board_delta <= 1.5)
                        )
                    )
                    and (
                        board_upgrades_or_enters
                        or not (
                            get_troop(item[1].troop_id).cost >= 4
                            and item[3]
                            < get_troop(item[1].troop_id).cost
                            * (1 << (_clamp_stars(item[1].stars) - 1))
                        )
                    )
                ]
                if arena_mod == "echo_bench":
                    non_b4_liq = [item for item in liquidatable if item[0] != 4]
                    if non_b4_liq:
                        liquidatable = non_b4_liq

                def _liq_sort_key(
                    item: tuple[int, OwnedUnit, float, int],
                ) -> tuple[int, float, int, int, int]:
                    return (
                        0 if _normalize_id(item[1].troop_id) in TROOPS else 1,
                        round(item[2], 2),
                        MTGG_TIER_ORDER.get(
                            MTGG_S12_TROOP_TIERS.get(
                                _normalize_id(item[1].troop_id), "B"
                            ),
                            2,
                        ),
                        -item[3],
                        item[0],
                    )

                if liquidatable:
                    base_single_hurdle = (
                        (0.0 if board_upgrades_or_enters else 10.0)
                        if will_merge
                        else (12.0 if board_delta <= 1.5 else 6.0)
                    )
                    # Prefer single-step liquidation when one ballast unit covers the full deficit
                    single_covers = [item for item in liquidatable if item[3] >= deficit]
                    if single_covers:
                        chosen_slot, chosen_unit, chosen_keep, chosen_refund = min(
                            single_covers, key=_liq_sort_key
                        )
                        net_elixir_loss = 0 if will_merge else max(0, cost - chosen_refund)
                        if arena_mod == "trade_training" and _clamp_stars(chosen_unit.stars) == 2:
                            net_elixir_loss = max(0, net_elixir_loss - 2)
                        elif arena_mod == "smart_trade":
                            net_elixir_loss = max(0, net_elixir_loss - 1)
                        single_hurdle = base_single_hurdle + (3.0 * net_elixir_loss)
                        if val > chosen_keep + sell_margin + single_hurdle:
                            action = BotAction(
                                kind=ActionKind.SELL_BENCH,
                                bench_slot=chosen_slot,
                                reason=(
                                    f"Liquidation lookahead: sell {chosen_unit.troop_id} "
                                    f"(+{chosen_refund} elixir) to afford {offer.troop_id or 'upgrade'} (cost {cost})"
                                ),
                            )
                            best_liq = (action, val - chosen_keep, will_merge)
                            break

                    # Multi-unit liquidation lookahead
                    base_multi_hurdle = (
                        (0.0 if board_upgrades_or_enters else 12.0)
                        if will_merge
                        else (14.0 if board_delta <= 1.5 else 8.0)
                    )
                    ordered_liq = sorted(liquidatable, key=_liq_sort_key)
                    total_refund = 0
                    total_keep = 0.0
                    chosen_seq: list[tuple[int, OwnedUnit, float, int]] = []
                    for item in ordered_liq:
                        chosen_seq.append(item)
                        total_refund += item[3]
                        total_keep += item[2]
                        if total_refund >= deficit:
                            break

                    net_multi_loss = 0 if will_merge else max(0, cost - total_refund)
                    multi_hurdle = base_multi_hurdle + (3.0 * net_multi_loss)
                    if total_refund >= deficit and val > total_keep + sell_margin + multi_hurdle:
                        first_slot, first_unit, _, first_refund = chosen_seq[0]
                        action = BotAction(
                            kind=ActionKind.SELL_BENCH,
                            bench_slot=first_slot,
                            reason=(
                                f"Multi-sell liquidation lookahead: sell {first_unit.troop_id} "
                                f"(+{first_refund} elixir) toward {offer.troop_id or 'upgrade'} (cost {cost})"
                            ),
                        )
                        best_liq = (action, val - total_keep, will_merge)
                        break

                # Board-Swap Liquidation Lookahead (e.g. Screenshot 2: 0 elixir, Magic Archer green-arrow merge
                # cost=3 in shop, B0=1* Magic Archer partner, B1=1* Dark Prince (+2 < 3), Board (0,3)=1* Giant (+3)!):
                # Swap a non-partner bench unit onto a lower-tier 1* board unit so next tick sells it to complete the merge!
                offer_tier_ord = MTGG_TIER_ORDER.get(
                    MTGG_S12_TROOP_TIERS.get(norm_offer_id, "B"), 2
                )
                if (
                    obs.mode == ScreenMode.DEPLOY
                    and will_merge
                    and real_board_count >= effective_cap
                    and norm_offer_id in TROOPS
                    and val >= self.tuning.board_swap_liq_min_val
                    and (
                        max_merged_stars >= 3
                        or (
                            (board_upgrades_or_enters or is_spirit_empress)
                            and (board_upgrades_or_enters or offer_tier_ord >= 3)
                        )
                    )
                ):
                    board_other_tids_now = {
                        _normalize_id(u_o.troop_id)
                        for u_o in state.board.values()
                        if not _is_board_modifier(u_o.troop_id)
                        and _normalize_id(u_o.troop_id) in TROOPS
                    }
                    non_partner_bench = [
                        item
                        for item in bench_info
                        if item[0] not in protected_slots
                        and _normalize_id(item[1].troop_id) != norm_offer_id
                        and _normalize_id(item[1].troop_id) not in board_other_tids_now
                        and not self._is_unconfirmed_banner_placeholder(
                            item[0], state, obs, item[1]
                        )
                    ]
                    if non_partner_bench:
                        frontline_count = sum(
                            1
                            for u_f in state.board.values()
                            if not _is_board_modifier(u_f.troop_id)
                            and get_troop(u_f.troop_id).position_role
                            in ("front_tank", "front_bruiser")
                        )
                        board_1star_cands: list[tuple[int, float, HexCoord, OwnedUnit]] = []
                        for b_hex, b_u in state.board.items():
                            if _is_board_modifier(b_u.troop_id):
                                continue
                            b_tid = _normalize_id(b_u.troop_id)
                            if (
                                b_tid not in TROOPS
                                or b_tid == norm_offer_id
                                or _clamp_stars(b_u.stars) != 1
                                or b_u.item_id is not None
                            ):
                                continue
                            obs_br = obs.board_slots.get(b_hex) if obs.board_slots else None
                            if (
                                obs_br is not None
                                and obs_br.occupied
                                and obs_br.stars is not None
                                and obs_br.stars >= 2
                            ):
                                continue
                            b_tier_ord = MTGG_TIER_ORDER.get(
                                MTGG_S12_TROOP_TIERS.get(b_tid, "B"), 2
                            )
                            # Never sacrifice an S-tier 1* board unit (e.g. Mega Knight/Musketeer) or higher/equal-tier
                            # board unit just for a 2* merge; only allow sacrificing A-tier+ when completing >=3*!
                            if max_merged_stars < 3 and b_tier_ord >= offer_tier_ord:
                                continue
                            if max_merged_stars < 3 and b_tier_ord >= 4:
                                continue
                            b_ref = sell_refund(b_tid, 1)
                            board_1star_cands.append((b_ref, float(b_tier_ord), b_hex, b_u))
                        # Sort by sufficient refund & LOWEST S12 tier first (D=0 -> C=1 -> B=2 -> A=3)
                        board_1star_cands.sort(
                            key=lambda x: (x[1], -x[0], x[2].row, x[2].col)
                        )
                        for b_ref, _, b_hex, b_u in board_1star_cands:
                            b_is_front = get_troop(b_u.troop_id).position_role in (
                                "front_tank",
                                "front_bruiser",
                            )
                            for rep_slot, rep_u, rep_keep, _ in sorted(
                                non_partner_bench,
                                key=lambda it: (-_clamp_stars(it[1].stars), -it[2], it[0]),
                            ):
                                rep_is_front = get_troop(rep_u.troop_id).position_role in (
                                    "front_tank",
                                    "front_bruiser",
                                )
                                if b_is_front and frontline_count <= 1 and not rep_is_front:
                                    continue
                                extra_bench_ref = sum(
                                    it[3]
                                    for it in liquidatable
                                    if it[0] != rep_slot
                                )
                                if b_ref + extra_bench_ref >= deficit:
                                    self._pending_board_liq = (
                                        int(effective_round),
                                        _normalize_id(b_u.troop_id),
                                        norm_offer_id,
                                        4,
                                    )
                                    action = BotAction(
                                        kind=ActionKind.BENCH_TO_BOARD,
                                        bench_slot=rep_slot,
                                        target_hex=b_hex,
                                        reason=(
                                            f"Board-swap liquidation: swapping {rep_u.troop_id} onto "
                                            f"({b_hex.row},{b_hex.col}) to sell 1-star {b_u.troop_id} "
                                            f"(+{b_ref} elixir) for {offer.troop_id} merge"
                                        ),
                                    )
                                    best_liq = (action, val - 8.0, True)
                                    break
                            if best_liq is not None:
                                break
                if best_liq is not None:
                    break

        if best_liq is not None and (
            best_direct is None or best_liq[1] > best_direct[1] + 10.0
        ):
            return best_liq[0]

        if best_direct is not None:
            return best_direct[0]

        # Step 2C: Proactive Full-Bench / Spirit Empress Continuous Cycling Cleanup (DEPLOY only)
        empress_time_ok = (not is_spirit_empress) or (
            obs.time_left is None or obs.time_left >= 2
        )
        empress_fodder_cands: list[tuple[int, OwnedUnit, float, int]] | None = None
        empress_needs_open_slot = False
        # Desperate cycling (any ruler): at <=3 HP from round 5 every shop refresh is a shot at the
        # 3-star that saves the run, so sell fodder and roll the cheapest card like Spirit Empress does
        # (recordings: the player had to sell a goblin by hand to roll into Musketeer 3*).
        must_improve = (
            self._must_improve_reason(obs, state, effective_hp, effective_round)
            if DESPERATE_CYCLE_LOGIC and not is_spirit_empress
            else None
        )
        roll_down = int(getattr(self, "roll_down_round", 0) or 0)
        if (
            must_improve is None
            and roll_down > 0
            and self.econ_v2
            and is_duchess_merge_v2
            and effective_round >= roll_down
        ):
            rd_hp_cap = int(getattr(self, "roll_down_max_hp", ROLL_DOWN_MAX_HP))
            rd_p_cap = float(getattr(self, "roll_down_max_p", ROLL_DOWN_MAX_P))
            rd_econ = self._econ_urgency(obs, state, effective_hp, effective_round)
            rd_p = rd_econ["p"] if rd_econ else None
            if effective_hp is not None and effective_hp <= rd_hp_cap:
                must_improve = f"roll down (HP {effective_hp})"
            elif rd_p is not None and rd_p < rd_p_cap:
                must_improve = f"roll down (win {rd_p:.0%})"
        desperate_cycle = bool(
            must_improve is not None
            and has_upgradeable_board
            and real_board_count >= effective_cap
            and (obs.time_left is None or obs.time_left >= 3)
        )
        if (
            (is_spirit_empress or desperate_cycle)
            and allow_sell_bench
            and real_board_count >= effective_cap
            and empress_time_ok
            and bench_info
        ):
            empress_fodder_cands = self._collect_proactive_cleanup_candidates(
                obs,
                sell_state,
                best_subset_unit_ids,
                effective_round=effective_round,
                effective_hp=effective_hp,
                pool_maps=pool_maps,
                arena_mod=arena_mod,
                bench_info=bench_info,
                raw_state=state,
            )
            if empress_fodder_cands and str(must_improve).startswith("roll down"):
                # Roll-down funds rolls only with true 1* singletons: no 2*, no merge pairs,
                # nothing that is on the board, nothing the keep-value rates.
                rd_board = {_normalize_id(u_r.troop_id) for u_r in state.board.values()}
                rd_bench = Counter(
                    _normalize_id(u_r.troop_id) for u_r in state.bench[:BENCH_SIZE] if u_r is not None
                )
                rd_all = empress_fodder_cands
                empress_fodder_cands = [
                    it for it in rd_all
                    if _clamp_stars(it[1].stars) == 1
                    and _normalize_id(it[1].troop_id) not in rd_board
                    and rd_bench[_normalize_id(it[1].troop_id)] < 2
                    and it[2] <= 6.0
                ]
                # A nearly full bench (4+ of 5) also gives up its weakest lone 2*: without it the
                # roll-down has no slot for the copies it buys and the shop stalls.
                if ROLL_DOWN_SELL_2STAR and occupied_bench_count >= BENCH_SIZE - 1:
                    rd_2star = [
                        it for it in rd_all
                        if _clamp_stars(it[1].stars) == 2
                        and _normalize_id(it[1].troop_id) not in rd_board
                        and rd_bench[_normalize_id(it[1].troop_id)] < 2
                        and it[2] <= 8.5
                    ]
                    if rd_2star:
                        empress_fodder_cands.append(min(rd_2star, key=lambda it: it[2]))
            if empress_fodder_cands:
                min_shop_offer_cost = min(
                    (
                        c_i
                        for o_i, _, _, c_i, _, _, _, _, _ in evaluated
                        if _normalize_id(o_i.troop_id) in TROOPS
                    ),
                    default=None,
                )
                min_cycle_elixir_needed = (
                    (
                        max(2, min_shop_offer_cost)
                        if (self.econ_v2 and desperate_cycle) or min_shop_offer_cost < 5
                        else 6
                    )
                    if min_shop_offer_cost is not None
                    else None
                )
                disposable_fodder_refund = sum(
                    item[3] for item in empress_fodder_cands
                )
                empress_low_elixir_refuel = bool(
                    has_upgradeable_board
                    and min_cycle_elixir_needed is not None
                    and effective_elixir_for_afford is not None
                    and effective_elixir_for_afford < min_cycle_elixir_needed
                    and (effective_elixir_for_afford + disposable_fodder_refund)
                    >= min_cycle_elixir_needed
                )
                empress_quest_rush_refuel = bool(
                    self._is_empress_quest_rush(state, obs)
                    and has_upgradeable_board
                    and effective_elixir_for_afford is not None
                    and effective_elixir_for_afford <= 2
                    and any(
                        _clamp_stars(u_b.stars) == 1 and ref_b >= 2
                        for _, u_b, _, ref_b in empress_fodder_cands
                    )
                )
                empress_needs_open_slot = (
                    occupied_bench_count >= BENCH_SIZE - 1
                    or any(
                        _clamp_stars(u_b.stars) == 2 and kv_b <= 8.5
                        for _, u_b, kv_b, _ in empress_fodder_cands
                    )
                    or empress_low_elixir_refuel
                    or empress_quest_rush_refuel
                )
        duchess_excess_2star_cleanup = bool(
            is_duchess_merge_v2
            and allow_sell_bench
            and not bench_full
            and effective_round >= 5
            and real_board_count >= effective_cap
            and occupied_bench_count >= BENCH_SIZE - 1
            and any(
                _clamp_stars(u_b.stars) == 2 and kv_b <= 8.5
                for _, u_b, kv_b, _ in bench_info
            )
        )
        from mt_rules import cycle_has_followup
        # Evaluate the complete disposable-sell chain before its first irreversible
        # step. Visible upgrades, bench pressure, and quest sales have their own paths.
        if (is_duchess_merge_v2 and desperate_cycle and empress_needs_open_slot
                and occupied_bench_count < BENCH_SIZE - 1 and not bench_full):
            cash = effective_elixir_for_afford or 0
            can_roll = False
            for n, (_, _, _, refund) in enumerate(sorted(empress_fodder_cands, key=lambda x: x[2]), 1):
                cash += refund
                if cycle_has_followup(active_offers, cash, time_left=obs.time_left,
                                      modifier=arena_mod, sales=n):
                    can_roll = True
                    break
            if not can_roll:
                empress_needs_open_slot = False
        if allow_sell_bench and (bench_full or empress_needs_open_slot or duchess_excess_2star_cleanup):
            cleanup_act = self._proactive_bench_cleanup(
                obs,
                sell_state,
                best_subset_unit_ids,
                effective_round=effective_round,
                effective_hp=effective_hp,
                pool_maps=pool_maps,
                arena_mod=arena_mod,
                bench_info=bench_info,
                raw_state=state,
                candidates=empress_fodder_cands if (not bench_full and empress_needs_open_slot) else None,
            )
            if cleanup_act is not None:
                return cleanup_act

        if self.econ_v2 and desperate_cycle and allow_sell_bench and effective_elixir_for_afford is not None:
            refuel = self._econ_desperate_2star_refuel(
                obs, state, bench_info, best_subset_unit_ids, evaluated,
                elixir=effective_elixir_for_afford, must_improve=must_improve,
            )
            if refuel is not None:
                return refuel

        # Step 2D: Active Shop Cycling (Buy-and-Sell Reroll for 3*/4* upgrades in DEPLOY)
        has_free_bench_slot = (
            not bench_full
            and not bool(getattr(obs, "bench_full_banner", False))
            and any(s is None for s in state.bench)
            and (
                not obs.bench_slots
                or len(obs.bench_slots) < BENCH_SIZE
                or any(not sr.occupied for sr in obs.bench_slots)
            )
        )
        stall_cycle = bool(getattr(self, "stall_cycle", False)) and self.econ_v2 and is_duchess_merge_v2
        min_cycle_round = 1 if is_spirit_empress else (2 if stall_cycle else 3)
        if (
            allow_sell_bench
            and has_free_bench_slot
            and empress_time_ok
            and real_board_count >= effective_cap
            and effective_cap >= 1
            and effective_elixir_for_afford is not None
            and effective_round >= min_cycle_round
        ):
            if is_spirit_empress:
                cycle_threshold = max(2, int(self.tuning.empress_cycle_min_elixir))
            elif desperate_cycle:
                cycle_threshold = 2
            elif is_duchess_merge_v2:
                cycle_threshold = (
                    int(getattr(self, "duchess_cycle_late", 4))
                    if effective_round >= 3
                    else (5 if stall_cycle else 7)
                )
            else:
                cycle_threshold = (
                    8
                    if state.steady_income_rounds > 0
                    else (
                        4
                        if (effective_hp <= 4 and effective_round >= 3)
                        else (5 if effective_round >= 5 else 7)
                    )
                )
            if effective_elixir_for_afford >= cycle_threshold and has_upgradeable_board:
                # A buy+sell reroll costs 1 elixir whatever the card costs (refund = cost - 1)
                # and every buy refreshes all 3 cards: when the board must improve, any card we
                # can pay for is a roll (econ v2).
                econ_any_cost = self.econ_v2 and desperate_cycle
                # Stall cycling (recordings): a shop of 4/5-cost cards no longer freezes the
                # elixir, but a roll keeps 2 elixir above the card's cost.
                stall_e = effective_elixir_for_afford if stall_cycle else -1
                allow_3cost_cycle = (
                    econ_any_cost
                    or (is_spirit_empress and effective_elixir_for_afford >= 3)
                    or (is_duchess_merge_v2 and effective_elixir_for_afford >= 5)
                    or effective_elixir_for_afford >= 9
                    or arena_mod in ("smart_trade", "trade_training")
                )
                allow_4cost_cycle = (
                    econ_any_cost
                    or (is_spirit_empress and effective_elixir_for_afford >= 4)
                    or (is_duchess_merge_v2 and effective_elixir_for_afford >= 7)
                    or stall_e >= 6
                )
                allow_5cost_cycle = (
                    econ_any_cost
                    or (is_spirit_empress and effective_elixir_for_afford >= 6)
                    or (is_duchess_merge_v2 and effective_elixir_for_afford >= 9)
                    or stall_e >= 7
                )
                cycle_candidates = [
                    (
                        cost,
                        0 if (is_duchess_merge_v2 and _normalize_id(offer.troop_id) == "spear_goblin") else 1,
                        -val,
                        offer.slot,
                        offer,
                    )
                    for offer, val, _, cost, affordable_now, _, denial_v, _, _ in evaluated
                    if affordable_now
                    and denial_v < 8.0
                    and _normalize_id(offer.troop_id) in TROOPS
                    and (
                        cost == 2
                        or (cost == 3 and allow_3cost_cycle)
                        or (cost == 4 and allow_4cost_cycle)
                        or (cost == 5 and allow_5cost_cycle)
                    )
                ]
                if is_duchess_merge_v2:
                    cycle_candidates = [row for row in cycle_candidates if cycle_has_followup(
                        (row[-1],), effective_elixir_for_afford, time_left=obs.time_left, modifier=arena_mod)]
                if shop_hold is not None:
                    cycle_candidates = []
                if cycle_candidates:
                    cycle_candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
                    best_c_cost, _, _, _, best_c_offer = cycle_candidates[0]
                    return BotAction(
                        kind=ActionKind.BUY_SHOP,
                        shop_slot=best_c_offer.slot,
                        reason=(
                            f"Cycling shop ({best_c_offer.troop_id}, cost={best_c_cost}) "
                            f"with excess elixir={effective_elixir_for_afford} to roll upgrades"
                            + (f" [{must_improve}]" if desperate_cycle else "")
                        ),
                    )

        return None

    @staticmethod
    def _equipment_carrier_score(
        item_id: str, coord: HexCoord, unit: OwnedUnit, *, arena_mod: str = ""
    ) -> tuple[float, int, float]:
        item = get_item(item_id)
        spec = get_troop(unit.troop_id)
        stars = _clamp_stars(unit.stars)
        role = spec.position_role
        tid = spec.troop_id

        if item.item_id in TANK_ITEM_IDS:
            if role == "front_tank":
                role_fit = 26.0 + {
                    "mega_knight": 14.0,
                    "giant_skeleton": 16.5,
                    "boss_bandit": 3.5,
                    "giant": 2.0,
                    "knight": 5.0,
                    "goblin_machine": -10.0,
                }.get(tid, 0.0)
            elif role == "front_bruiser":
                role_fit = 16.0
            else:
                role_fit = 0.0
            row_fit = 6.0 if coord.row == 0 else (3.0 if coord.row == 1 else -3.0)
            star_w = stars * 14.0
        elif item.item_id in LANCE_ITEM_IDS:
            if role in ("front_bruiser", "front_tank"):
                role_fit = (25.0 if role == "front_bruiser" else 24.0) + {
                    "golden_knight": 4.0,
                    "dark_prince": 14.5,
                    "mega_knight": 9.5,
                    "pekka": 13.0,
                    "boss_bandit": 2.0,
                    "giant_skeleton": 12.5,
                    "valkyrie": 11.0,
                    "skeleton_king": -1.0,
                    "giant": 0.0,
                    "knight": 2.0,
                    "goblin_machine": -9.0,
                }.get(tid, 0.0)
            elif role == "flank_assassin":
                role_fit = 6.0
            else:
                role_fit = 0.0
            row_fit = 12.0 if coord.row == 0 else (3.0 if coord.row == 1 else -6.0)
            star_w = stars * 13.0
        elif item.item_id in MELEE_CARRY_ITEM_IDS:
            if role in ("front_bruiser", "flank_assassin"):
                role_fit = 24.0 + (4.0 if tid in MELEE_CARRY_TROOP_IDS else 0.0)
                if stars >= 2:
                    role_fit += 14.0
                role_fit += {
                    "golden_knight": 8.0,
                    "dark_prince": 22.5,
                    "pekka": 17.5,
                    "valkyrie": 16.5,
                    "bandit": 10.5,
                    "skeleton_king": 2.5,
                    "mini_pekka": 1.0,
                    "goblin_demolisher": 6.5,
                    "stab_goblin": -6.0,
                    "barbarian": -6.0,
                    "royal_ghost": -17.0,
                }.get(tid, 0.0)
            elif tid == "boss_bandit":
                role_fit = 20.0 + (14.0 if stars >= 2 else 0.0)
            elif role == "front_tank":
                role_fit = 8.0
            else:
                role_fit = 0.0
            row_fit = 4.0 if coord.row <= 1 else 0.0
            star_w = stars * 13.0
        elif item.item_id in RANGED_CARRY_ITEM_IDS:
            if role == "back_carry":
                role_fit = 26.0 + (4.0 if tid in RANGED_CARRY_TROOP_IDS else 0.0)
                if stars >= 2:
                    role_fit += 14.0
                role_fit += {
                    "musketeer": 19.0,
                    "princess": 11.5,
                    "executioner": 15.5,
                    "magic_archer": 15.0,
                    "archer_queen": 1.5,
                    "dart_goblin": 12.0,
                    "witch": 3.5,
                    "royal_giant": 2.5,
                    "firecracker": 5.0,
                    "bomber": 3.0,
                    "spear_goblin": 2.5,
                    "archer": -4.0,
                }.get(tid, 0.0)
            else:
                role_fit = 0.0
            row_fit = 4.0 if coord.row >= 2 else 0.0
            star_w = stars * 13.0
        else:
            role_fit = 15.0 if role in item.preferred_roles else 0.0
            row_fit = (
                4.0
                if (
                    ("front_tank" in item.preferred_roles and coord.row == 0)
                    or ("back_carry" in item.preferred_roles and coord.row == 3)
                )
                else 0.0
            )
            star_w = stars * 12.0

        score = role_fit + row_fit + star_w + spec.base_power
        if arena_mod == "last_stand" and role in ("back_carry", "front_bruiser", "flank_assassin"):
            score += 4.0
        return (score, stars, spec.base_power)

    def _equip_inventory_item(
        self,
        obs: ScreenObservation,
        state: MatchShadowState,
        *,
        assassin_threat: bool | None = None,
    ) -> BotAction | None:
        if not any(not _is_board_modifier(u.troop_id) for u in state.board.values()):
            return None

        _unknown_item_ids = (None, "", "unknown", "unknown_item")
        # A returned dagger can look like Prince's Lance. Use the same ID as record_action.
        if (state.ruler == "dagger_duchess" and state.inventory_item_id == "dagger"
                and obs.inventory_item_id == "princes_lance"):
            raw_item_id = "dagger"
        elif obs.inventory_item_id not in _unknown_item_ids:
            raw_item_id = obs.inventory_item_id
        elif state.inventory_item_id not in _unknown_item_ids:
            raw_item_id = state.inventory_item_id
        else:
            raw_item_id = (
                obs.inventory_item_id
                if obs.inventory_item_id is not None
                else state.inventory_item_id
            )
        has_item = bool(raw_item_id) or obs.has_inventory_item
        if not has_item:
            return None

        if assassin_threat is None:
            assassin_threat = self._has_assassin_threat(state)

        item = get_item(raw_item_id)
        unequipped = [
            (coord, unit)
            for coord, unit in sorted(state.board.items())
            if unit.item_id is None and not _is_board_modifier(unit.troop_id)
        ]
        if not unequipped:
            return None

        if item.kind == "emblem" and item.granted_trait:
            candidates = [
                (coord, unit)
                for coord, unit in unequipped
                if item.granted_trait not in get_troop(unit.troop_id).traits
            ]
            if candidates:
                base_score = self.evaluate_board(
                    state.board, ruler=state.ruler, assassin_threat=assassin_threat
                )

                def emblem_key(cu: tuple[HexCoord, OwnedUnit]) -> tuple[float, int, float]:
                    coord, unit = cu
                    sim = dict(state.board)
                    sim[coord] = OwnedUnit(unit.troop_id, unit.stars, item.item_id)
                    delta = (
                        self.evaluate_board(
                            sim, ruler=state.ruler, assassin_threat=assassin_threat
                        )
                        - base_score
                    )
                    return (
                        delta,
                        _clamp_stars(unit.stars),
                        get_troop(unit.troop_id).base_power,
                    )

                best_hex, best_unit = max(candidates, key=emblem_key)
                return BotAction(
                    kind=ActionKind.EQUIP_ITEM,
                    target_hex=best_hex,
                    reason=f"Equipping {item.item_id} onto {best_unit.troop_id} (lacks {item.granted_trait})",
                )
            return None

        if item.item_id == "dagger" and self.duchess_logic:
            arena_mod = _effective_arena_modifier(obs, state)
            eff_rnd_eq = int(obs.round_number if obs.round_number is not None else (state.round_number or 0))
            # Re-check the carrier even on a pending re-equip. A merge can have
            # changed the strongest available unit since the unequip action.
            stars = {c: self._effective_confirmed_stars(
                u, (obs.board_slots or {}).get(c), obs_is_deploy=obs.mode == ScreenMode.DEPLOY
            ) for c, u in unequipped}
            best = max(stars.values())
            eq_cands = [(c, u) for c, u in unequipped if stars[c] + 2 > best]
            if self._reequip_avoid_hex is not None and self._reequip_avoid_hex[0] == eff_rnd_eq:
                filtered_eq = [(c, u) for c, u in eq_cands if c != self._reequip_avoid_hex[1]]
                if filtered_eq:
                    eq_cands = filtered_eq
            tgt = self._reequip_target if self.hysteresis_v2 else None
            if tgt is not None and tgt[0] == eff_rnd_eq:
                # The last look weighed every unit in the full engine, so the star filter has no say
                # unless a merge has made a stronger unit since.
                pool = unequipped if self._layout_best_stars == (eff_rnd_eq, best) else eq_cands
                t_unit = next((u for c, u in pool if c == tgt[1]), None)
                if t_unit is not None and _normalize_id(t_unit.troop_id) == tgt[2]:
                    return BotAction(
                        kind=ActionKind.EQUIP_ITEM,
                        target_hex=tgt[1],
                        reason=f"Equipping Duchess' Dagger onto {t_unit.troop_id} (re-equip target)",
                    )
            best_hex, best_unit = self._choose_dagger_carrier(state, eq_cands, arena_mod, obs=obs)
            return BotAction(
                kind=ActionKind.EQUIP_ITEM,
                target_hex=best_hex,
                reason=f"Equipping Duchess' Dagger onto {best_unit.troop_id} (sim-chosen carrier)",
            )

        if item.kind == "equipment":
            arena_mod = _effective_arena_modifier(obs, state)
            best_hex, best_unit = max(
                unequipped,
                key=lambda cu: self._equipment_carrier_score(
                    item.item_id, cu[0], cu[1], arena_mod=arena_mod
                ),
            )
            return BotAction(
                kind=ActionKind.EQUIP_ITEM,
                target_hex=best_hex,
                reason=f"Equipping {item.item_id} onto {best_unit.troop_id}",
            )

        best_hex, best_unit = max(
            unequipped,
            key=lambda cu: (
                _clamp_stars(cu[1].stars) * 15.0 + get_troop(cu[1].troop_id).base_power,
                _clamp_stars(cu[1].stars),
            ),
        )
        return BotAction(
            kind=ActionKind.EQUIP_ITEM,
            target_hex=best_hex,
            reason=f"Equipping fallback item ({item.item_id}) onto strongest unequipped {best_unit.troop_id}",
        )

    DAGGER_CARRIER_ROLLOUTS = 16

    def _choose_dagger_carrier(
        self,
        state: MatchShadowState,
        unequipped: Sequence[tuple[HexCoord, OwnedUnit]],
        arena_mod: str = "",
        obs: ScreenObservation | None = None,
    ) -> tuple[HexCoord, OwnedUnit]:
        """Pick the Duchess' Dagger carrier: sim gain against a mirror of our own board + long-term carry value."""
        return max(unequipped, key=self._dagger_carrier_key(state, arena_mod, obs=obs))

    def _dagger_carrier_key(
        self,
        state: MatchShadowState,
        arena_mod: str = "",
        strip_hex: HexCoord | None = None,
        obs: ScreenObservation | None = None,
    ) -> Any:
        """Score function for dagger carriers; strip_hex = the current holder, scored as if unequipped."""
        obs_is_deploy = obs is not None and obs.mode == ScreenMode.DEPLOY
        obs_board = obs.board_slots if (obs_is_deploy and obs.board_slots) else {}
        eff_stars_by_coord: dict[HexCoord, int] = {}
        units: list[tuple[HexCoord, SimUnit]] = []
        for coord, u in sorted(state.board.items()):
            tid = _normalize_id(u.troop_id)
            is_bldg = _is_board_modifier(tid)
            if not is_bldg and tid not in TROOPS:
                continue
            it = None if coord == strip_hex else _normalize_id(getattr(u, "item_id", None))
            eff_st = (
                _clamp_stars(u.stars)
                if is_bldg
                else self._effective_confirmed_stars(
                    u, obs_board.get(coord), obs_is_deploy=obs_is_deploy
                )
            )
            eff_stars_by_coord[coord] = eff_st
            units.append(
                (
                    coord,
                    SimUnit(
                        troop_id=tid,
                        stars=eff_st,
                        card_level=state.card_levels.get(tid),
                        coord=(coord.row, coord.col),
                        items=(it,) if it in ITEMS else (),
                        tile=state.special_tiles.get(coord),
                        is_building=is_bldg,
                    ),
                )
            )
        mirror = [su for _, su in units]
        boards = self._placement_search_opponents(state.round_number) if self.duchess_search else []
        enemy = boards[0] if boards else mirror
        best_stars = max((su.stars for _, su in units if not su.is_building and not su.items), default=1)

        # A stationary board can be scored dozens of times over a deploy.
        # Remember only this position, using frozen snapshots (not OwnedUnit
        # identities). This also reuses the winner of max() in the margin check.
        position = (tuple(mirror), tuple(enemy) if boards else None, arena_mod,
                    state.ruler, tuple(getattr(self, "_active_dummy_traits", ()) or state.dummy_traits or ()),
                    state.fast_wins < 4, self.DAGGER_CARRIER_ROLLOUTS)
        if position != self._carrier_position:
            self._carrier_position = position
            self._carrier_scores = {}
        scores = self._carrier_scores
        def key(cu: tuple[HexCoord, OwnedUnit]) -> tuple[float, int, float]:
            coord, unit = cu
            tid = _normalize_id(unit.troop_id)
            stars = eff_stars_by_coord.get(
                coord,
                self._effective_confirmed_stars(
                    unit, obs_board.get(coord), obs_is_deploy=obs_is_deploy
                ),
            )
            key_id = (coord, tid, stars)
            if key_id in scores:
                return scores[key_id]
            ours = [
                replace(su, items=su.items + ("dagger",))
                if c == coord
                else su
                for c, su in units
            ]
            gain = 0.0
            if tid in TROOPS and mirror:
                est = estimate_matchup(
                    ours, enemy, n_rollouts=self.DAGGER_CARRIER_ROLLOUTS, modifier=arena_mod or None, seed=7717,
                    our_traits=self._sim_traits(ours, state), opp_traits=None if boards else self._sim_traits(mirror, state),
                )
                gain = est.win_prob
                if boards:
                    from mt_combat import fight, quest_seconds
                    from mt_search import planning_params
                    result = fight(ours, enemy, seed=7717, modifier=arena_mod, params=planning_params())
                    gain = .6*gain + .4*float(result.win) + .025*result.hp_delta
                    if fast_win(result.win, quest_seconds(result.elapsed_seconds)) and state.fast_wins < 4:
                        gain += .12
            # A mirror often saturates at 100% on many carriers. Break near ties
            # by developed power. Never put the dagger two tiers below an available carry.
            gain += DUCHESS_DAGGER_CARRY_BONUS.get(tid, 0.0) + 0.08 * stars
            if stars + 2 <= best_stars:
                gain -= 1.25
            score = (gain, stars, get_troop(unit.troop_id).base_power)
            scores[key_id] = score
            return score

        return key

    # Macro: when must the board change (so elixir goes into shop rolls instead of being saved)?
    MUST_IMPROVE_WIN_PROB = 0.35
    MUST_IMPROVE_ROLLOUTS = 24

    def _econ_desperate_2star_refuel(
        self,
        obs: ScreenObservation,
        state: MatchShadowState,
        bench_info: Sequence[tuple[int, OwnedUnit, float, int]],
        best_subset_unit_ids: set[int],
        evaluated: Sequence[tuple[Any, ...]],
        *,
        elixir: int,
        must_improve: str | None,
    ) -> BotAction | None:
        """When the run is on the line and no card is affordable, sell an off-board bench 2*
        (not in the best team, no item) to keep rolling: in recordings the player had to
        sell Firecracker 2* by hand at 3 HP in the final duel."""
        econ = self.last_econ or {}
        critical = bool(
            must_improve in ("critical HP", "final duel lost last round")
            or (econ.get("round") == int(state.round_number or 0) and econ.get("urgency", 0.0) >= 0.5)
        )
        if not critical or (obs.time_left is not None and obs.time_left < 5):
            return None
        costs = [c for o, _, _, c, *_ in evaluated if _normalize_id(o.troop_id) in TROOPS]
        if not costs:
            return None
        need = max(2, min(costs))
        if elixir >= need:
            return None
        one_star_refund = sum(r for _, u, _, r in bench_info if u is not None and _clamp_stars(u.stars) == 1)
        if elixir + one_star_refund >= need:
            return None  # cheaper 1* fodder covers the roll (Step 2C sells it)
        options = []
        for idx, u, keep_val, refund in bench_info:
            if u is None or _clamp_stars(u.stars) != 2 or u.item_id is not None:
                continue
            if id(u) in best_subset_unit_ids or elixir + refund < need:
                continue
            if self._blocked_sale(idx, state, obs, u) or self._is_unconfirmed_banner_placeholder(idx, state, obs, u):
                continue
            live = obs.bench_slots[idx] if idx < len(obs.bench_slots) else None
            if live is not None and live.occupied and live.stars is not None and live.stars != 2:
                continue
            options.append((keep_val, -refund, idx, u, refund))
        if not options:
            return self._econ_emergency_high_star_sale(
                obs, state, best_subset_unit_ids, elixir=elixir, need=need, must_improve=must_improve)
        _, _, idx, u, refund = min(options)
        return BotAction(
            kind=ActionKind.SELL_BENCH,
            bench_slot=idx,
            reason=(
                f"Desperate refuel: selling off-board {_normalize_id(u.troop_id)} 2* (+{refund}) "
                f"to keep rolling ({must_improve})"
            ),
        )

    def _econ_emergency_high_star_sale(
        self,
        obs: ScreenObservation,
        state: MatchShadowState,
        best_subset_unit_ids: set[int],
        *,
        elixir: int,
        need: int,
        must_improve: str | None,
    ) -> BotAction | None:
        """Last resort of the desperate refuel: sell a 3*/4* bench unit that is not in the best team.

        Off the board it adds nothing to this round's fight, while its refund (Stab Goblin 3* = 7)
        pays for several rolls. Only for critical HP / a lost final duel / urgency >= 0.5, and only
        when no 1*/2* fodder can pay for the next roll (the caller checked that)."""
        from mt_actions import EMERGENCY_HIGH_STAR_SALE, emergency_sale_evidence

        options = []
        for idx, u in enumerate(state.bench[:BENCH_SIZE]):
            if u is None or _clamp_stars(u.stars) < 3 or u.item_id is not None or id(u) in best_subset_unit_ids:
                continue
            if _is_board_modifier(u.troop_id):
                continue
            tid = _normalize_id(u.troop_id)
            if tid not in TROOPS:
                continue
            stars = _clamp_stars(u.stars)
            refund = sell_refund(tid, stars)
            reason = (f"{EMERGENCY_HIGH_STAR_SALE}: off-board {tid} {stars}* "
                      f"(+{refund}) to keep rolling ({must_improve})")
            if elixir + refund < need or not emergency_sale_evidence(state, obs, idx, reason):
                continue
            # Prefer the 3* worth least to the team: cheap troops first, 4* last.
            cost = get_troop(tid).cost
            options.append((stars, cost, idx, reason))
        if not options:
            return None
        _, _, idx, reason = min(options)
        return BotAction(kind=ActionKind.SELL_BENCH, bench_slot=idx, reason=reason)

    def _must_improve_reason(
        self,
        obs: ScreenObservation,
        state: MatchShadowState,
        effective_hp: int | None,
        effective_round: int,
    ) -> str | None:
        """Why the current board cannot stay as it is, or None.

        - critical HP (<= 3) from round 5;
        - final duel and we lost the last round (the same board loses again to the same player);
        - sim win chance vs the latest scouted enemy board < MUST_IMPROVE_WIN_PROB (round >= 5, HP <= 6)."""
        hp_by_round: dict[int, int] = getattr(self, "_hp_by_round", None) or {}
        self._hp_by_round = hp_by_round
        rnd = int(effective_round or 0)
        if effective_hp is not None and rnd >= 1 and rnd not in hp_by_round:
            hp_by_round[rnd] = int(effective_hp)
        if effective_hp is not None and effective_hp <= 3 and rnd >= (2 if self.econ_v2 else 5):
            return "critical HP"
        alive_opps = [
            o for o in (obs.opponents or ()) if not o.is_self and o.alive and (o.hp is None or o.hp > 0)
        ]
        known_opps = [o for o in (obs.opponents or ()) if not o.is_self]
        lost_last = (
            rnd - 1 in hp_by_round and rnd in hp_by_round and hp_by_round[rnd] < hp_by_round[rnd - 1]
        )
        if len(known_opps) >= 3 and len(alive_opps) == 1 and lost_last:
            return "final duel lost last round"
        if self.econ_v2 and rnd >= 2:
            econ = self._econ_urgency(obs, state, effective_hp, rnd)
            if econ is not None:
                self.last_econ = econ
                if econ["urgency"] >= self.ECON_URGENCY:
                    return f"forecast behind (win {econ['p']:.0%}, urgency {econ['urgency']:.2f})"
                return None
        if rnd >= 5 and effective_hp is not None and effective_hp <= 6:
            opp_boards = self._placement_search_opponents(rnd)
            if opp_boards:
                ours = self._own_sim_units(state)
                if ours:
                    traits = self._sim_traits(ours, state)
                    key = (rnd, tuple(ours), opp_boards[0], tuple(sorted((traits or {}).items())))
                    cache: dict[Any, float] = getattr(self, "_behind_cache", None) or {}
                    self._behind_cache = cache
                    if key not in cache:
                        if len(cache) > 64:
                            cache.clear()
                        cache[key] = estimate_matchup(
                            list(ours),
                            list(opp_boards[0]),
                            n_rollouts=self.MUST_IMPROVE_ROLLOUTS, our_traits=traits,
                            modifier=_effective_arena_modifier(obs, state) or None,
                            seed=4242,
                        ).win_prob
                    if cache[key] < self.MUST_IMPROVE_WIN_PROB:
                        return f"sim behind ({cache[key]:.2f})"
        return None

    @staticmethod
    def _own_sim_units(state: MatchShadowState) -> tuple[SimUnit, ...]:
        units: list[SimUnit] = []
        for coord, u in sorted(state.board.items()):
            tid = _normalize_id(u.troop_id)
            is_bldg = _is_board_modifier(tid)
            if not is_bldg and tid not in TROOPS:
                continue
            it = _normalize_id(getattr(u, "item_id", None))
            units.append(
                SimUnit(
                    troop_id=tid,
                    stars=_clamp_stars(u.stars),
                    coord=(coord.row, coord.col),
                    items=(it,) if it in ITEMS else (),
                    tile=state.special_tiles.get(coord),
                    card_level=state.card_levels.get(tid),
                    is_building=is_bldg,
                )
            )
        return tuple(units)

    # Re-equip: move an equipped item to a clearly better carrier (popup -> Unequip, then Equip).
    REEQUIP_MIN_TIME_LEFT = 7
    REEQUIP_DAGGER_MARGIN = 0.10
    REEQUIP_SAME_STAR_MARGIN = 0.30
    REEQUIP_DOWN_MARGIN = 0.80
    REEQUIP_EQUIPMENT_MARGIN = 12.0

    @staticmethod
    def _stars_seen(unit: OwnedUnit, slot: SlotReading | None, stars: int) -> bool:
        """Vision has shown this unit at >= stars (now or since it was last changed)."""
        confirmed = getattr(unit, "vision_confirmed_stars", None)
        if isinstance(confirmed, int) and confirmed >= stars:
            return True
        return bool(slot is not None and slot.occupied and slot.stars is not None and int(slot.stars) >= stars)

    def _maybe_reequip_item(
        self,
        obs: ScreenObservation,
        state: MatchShadowState,
        *,
        urgent_dagger_only: bool = False,
    ) -> BotAction | None:
        if not REEQUIP_LOGIC:
            return None
        if obs.time_left is not None and obs.time_left < self.REEQUIP_MIN_TIME_LEFT:
            return None
        if obs.has_inventory_item or obs.inventory_item_id or state.inventory_item_id:
            return None
        rnd = int(obs.round_number if obs.round_number is not None else (state.round_number or 0))
        if getattr(self, "_reequip_round", -1) == rnd:
            return None  # at most one move per round (no ping-pong)
        holders = [
            (c, u)
            for c, u in sorted(state.board.items())
            if not _is_board_modifier(u.troop_id)
            and _normalize_id(u.troop_id) in TROOPS
            and _normalize_id(getattr(u, "item_id", None)) in ITEMS
            and get_item(_normalize_id(u.item_id)).kind == "equipment"
        ]
        free = [
            (c, u)
            for c, u in sorted(state.board.items())
            if u.item_id is None and not _is_board_modifier(u.troop_id) and _normalize_id(u.troop_id) in TROOPS
        ]
        if not holders or not free:
            return None
        arena_mod = _effective_arena_modifier(obs, state)
        obs_is_deploy = obs.mode == ScreenMode.DEPLOY
        obs_board = obs.board_slots if (obs_is_deploy and obs.board_slots) else {}
        for h_coord, h_unit in holders:
            item_id = _normalize_id(h_unit.item_id)
            if item_id == "dagger" and self.duchess_logic:
                key = self._dagger_carrier_key(state, arena_mod, strip_hex=h_coord, obs=obs)
                cur = key((h_coord, h_unit))[0]
                b_coord, b_unit = max(free, key=key)
                gain = key((b_coord, b_unit))[0] - cur
                margin = self.REEQUIP_DAGGER_MARGIN
                h_stars_disp = self._effective_confirmed_stars(
                    h_unit, obs_board.get(h_coord), obs_is_deploy=obs_is_deploy
                )
                b_stars_disp = self._effective_confirmed_stars(
                    b_unit, obs_board.get(b_coord), obs_is_deploy=obs_is_deploy
                )
                if b_stars_disp + 2 <= h_stars_disp:
                    continue
                if urgent_dagger_only and (b_stars_disp <= h_stars_disp or gain < 0.50):
                    continue
                if self.hysteresis_v2:
                    if b_stars_disp < h_stars_disp:
                        margin = self.REEQUIP_DOWN_MARGIN
                    elif b_stars_disp == h_stars_disp:
                        margin = self.REEQUIP_SAME_STAR_MARGIN
                    prev = self._reequip_prev_holder
                    if prev is not None and prev[0] == b_coord and prev[1] == _normalize_id(b_unit.troop_id):
                        margin = max(margin, self.REEQUIP_DOWN_MARGIN)  # moving it back where it came from
                    if (obs_board and b_stars_disp > h_stars_disp
                            and not self._stars_seen(b_unit, obs_board.get(b_coord), b_stars_disp)):
                        continue  # higher stars only in memory (recordings: phantom spear_goblin 4*)
            else:
                cur = self._equipment_carrier_score(item_id, h_coord, h_unit, arena_mod=arena_mod)[0]
                b_coord, b_unit = max(
                    free, key=lambda cu: self._equipment_carrier_score(item_id, cu[0], cu[1], arena_mod=arena_mod)
                )
                gain = self._equipment_carrier_score(item_id, b_coord, b_unit, arena_mod=arena_mod)[0] - cur
                margin = self.REEQUIP_EQUIPMENT_MARGIN
                h_stars_disp = h_unit.stars
                b_stars_disp = b_unit.stars
            if gain >= margin:
                self._reequip_round = rnd
                self._reequip_avoid_hex = (rnd, h_coord)
                self._reequip_target = (rnd, b_coord, _normalize_id(b_unit.troop_id))
                self._reequip_prev_holder = (h_coord, _normalize_id(h_unit.troop_id), int(h_stars_disp))
                return BotAction(
                    kind=ActionKind.UNEQUIP_ITEM,
                    source_hex=h_coord,
                    reason=(
                        f"Re-equip {item_id}: {h_unit.troop_id} {h_stars_disp}* -> "
                        f"{b_unit.troop_id} {b_stars_disp}* (gain {gain:+.2f})"
                    ),
                )
        return None

    # ------------------------------------------------------------------
    # Simulator-backed placement search
    # ------------------------------------------------------------------
    PLACEMENT_SEARCH_ROLLOUTS = 12
    PLACEMENT_SEARCH_MIN_GAIN = 0.06
    PLACEMENT_SEARCH_STATIC_WEIGHT = 0.01

    def _remember_scouted_board(self, obs: ScreenObservation | None, state: MatchShadowState) -> None:
        slots = getattr(obs, "scouted_board_slots", None) if obs is not None else None
        if not slots:
            return
        is_complete = complete_scout(obs)
        is_duchess = state.ruler == "dagger_duchess"
        if is_duchess and not is_complete and not usable_scout(obs):
            return
        scouted_tiles = getattr(obs, "scouted_special_tiles", None) or {}
        known_units: list[SimUnit] = []
        search_units: list[SimUnit] = []
        for o_coord, sr in slots.items():
            if not sr.occupied:
                continue
            o_tid = _normalize_id(sr.troop_id)
            is_bldg = _is_board_modifier(o_tid)
            o_tile = _normalize_id(scouted_tiles.get(o_coord)) if scouted_tiles else ""
            if o_tid and (o_tid in TROOPS or is_bldg):
                su = SimUnit(
                    troop_id=o_tid,
                    stars=_clamp_stars(sr.stars),
                    coord=(o_coord.row, o_coord.col),
                    tile=o_tile or None,
                    items=_scout_items(sr),
                    card_level=sr.card_level,
                    is_building=is_bldg,
                )
                known_units.append(su)
                search_units.append(su)
            elif is_duchess:
                search_units.append(
                    SimUnit(
                        troop_id="unknown",
                        stars=_clamp_stars(sr.stars),
                        coord=(o_coord.row, o_coord.col),
                        tile=o_tile or None,
                        items=_scout_items(sr),
                        card_level=sr.card_level,
                        is_building=False,
                    )
                )
        rnd = int(obs.round_number if obs.round_number is not None else state.round_number)
        if (not is_duchess or is_complete) and sum(1 for u in known_units if not u.is_building) >= 2:
            board = tuple(sorted(known_units, key=lambda u: (u.coord, u.troop_id)))
            self._scout_memory = [(r, b) for r, b in self._scout_memory if b != board]
            self._scout_memory.append((rnd, board))
            if len(self._scout_memory) > 4:
                self._scout_memory = self._scout_memory[-4:]
        if is_duchess and sum(1 for u in search_units if not u.is_building) >= 2:
            s_board = tuple(sorted(search_units, key=lambda u: (u.coord, u.troop_id)))
            self._search_scout_memory = [(r, b) for r, b in self._search_scout_memory if b != s_board]
            self._search_scout_memory.append((rnd, s_board))
            if len(self._search_scout_memory) > 4:
                self._search_scout_memory = self._search_scout_memory[-4:]

    FORECAST_SAMPLES = 24

    def _note_forecast_scout(self, obs: ScreenObservation, state: MatchShadowState) -> None:
        """Keep this round's scout of the next opponent; forecast once right after the first one."""
        rnd = int(obs.round_number if obs.round_number is not None else (state.round_number or 0))
        slot = obs.scouted_opponent_slot
        boards = ([b for r, b in self._search_scout_memory if r == rnd]
                  or [b for r, b in self._scout_memory if r == rnd])
        if slot is None or not boards or slot != matchup_slot(obs, state):
            return
        opp = next((o for o in obs.opponents if not o.is_self and o.slot == slot), None)
        self._fc_enemy = {
            "round": rnd,
            "enemy": boards[-1],
            "slot": slot,
            "age": float(obs.scout_age or 0.0),
            "seen_at": time.monotonic(),
            "opp_ruler": (opp.ruler if opp is not None else None) or "",
            "opp_hp": None if opp is None else opp.hp,
            "ghost": bool(opp is not None and (not opp.alive or opp.hp == 0)),
            "modifier": _effective_arena_modifier(obs, state) or None,
        }
        if rnd not in self._fc_scout_rounds:
            fc = self._round_forecast(state, rnd, "scout")
            if fc is not None:
                self._fc_scout_rounds.add(rnd)
                self._fc_pending.append(fc)
                del self._fc_pending[:-16]

    def final_forecast(self, state: MatchShadowState, round_number: int) -> dict[str, Any] | None:
        """Forecast with the board we actually fight with (called once at battle start)."""
        return self._round_forecast(state, int(round_number or 0), "final")

    def pop_forecasts(self) -> list[dict[str, Any]]:
        out, self._fc_pending = self._fc_pending, []
        return out

    def _forecast_weights(self, state: MatchShadowState) -> dict[str, float]:
        unlocked = tuple(getattr(state, "unlocked_quest_troops", ()) or ())
        return {
            tid: self._belief_tracker.remaining_copies(tid)
            for tid, spec in TROOPS.items()
            if not spec.quest_unlock or tid in unlocked
        }

    # Economy v2: roll / sell to improve when (1 - p_win) x (share of our HP a loss costs) >= this.
    ECON_URGENCY = 0.20
    ECON_FINAL_STAKE = 0.6
    ECON_FORECAST_SAMPLES = 12

    def _econ_forecast(self, state: MatchShadowState, rnd: int) -> dict[str, Any] | None:
        """Forecast of the board as it stands now vs this round's scout (cached per board)."""
        fe = self._fc_enemy
        if not fe or fe["round"] != rnd:
            return None
        from mt_search import units as _search_units, win_forecast

        team = _search_units(state)
        age_bucket = int(fe["age"] // 5) if rnd >= 5 and not fe.get("ghost") else 0
        key = (rnd, team, fe["enemy"], fe["slot"], fe["modifier"], fe.get("ghost", False),
               fe["opp_ruler"], age_bucket)
        cache = self._econ_fc_cache
        if key not in cache:
            if len(cache) > 64:
                cache.clear()
            try:
                cache[key] = win_forecast(
                    team, fe["enemy"], round_number=rnd, scout_age=fe["age"],
                    rulers=(getattr(state, "ruler", "") or "", fe["opp_ruler"]),
                    modifier=fe["modifier"], weights=self._forecast_weights(state),
                    samples=self.ECON_FORECAST_SAMPLES, seed=5150, ghost=fe.get("ghost", False),
                )
            except Exception:
                cache[key] = None
        return cache[key]

    def _econ_urgency(
        self, obs: ScreenObservation, state: MatchShadowState, hp: int | None, rnd: int
    ) -> dict[str, Any] | None:
        """Chance of losing this round times the share of our remaining HP it costs."""
        fc = self._econ_forecast(state, rnd)
        if not fc:
            return None
        p = float(fc["p_cal"] if fc.get("p_cal") is not None else fc["p_win"])
        hp_now = max(1, int(hp if hp is not None else (state.player_hp or 10)))
        loss = max(2.0, float(fc.get("loss_hp") or 0.0))
        stake = min(1.0, loss / hp_now)
        known_opps = [o for o in (obs.opponents or ()) if not o.is_self]
        alive_opps = [o for o in known_opps if o.alive and (o.hp is None or o.hp > 0)]
        final = len(known_opps) >= 3 and len(alive_opps) == 1
        if final:
            stake = max(stake, self.ECON_FINAL_STAKE)
        bubble = len(known_opps) >= 3 and len(alive_opps) == 2
        # Mean damage hides the tail. Compare the sampled lethal fraction with
        # the calibrated cost, without charging for the same loss twice.
        margins = fc.get("margins") or ()
        lethal = sum(d <= -hp_now for d in margins) / len(margins) if margins else 0.0
        urgency = (1.0 - p) * stake
        if self.late_game and bubble and rnd >= 5 and state.ruler == "dagger_duchess":
            urgency = max(urgency, lethal)
        return {"round": rnd, "p": round(p, 3), "loss_hp": round(loss, 2), "stake": round(stake, 3),
                "bubble": bubble, "lethal": round(lethal, 3),
                "final": final, "urgency": round(urgency, 3)}

    def _round_forecast(self, state: MatchShadowState, rnd: int, phase: str) -> dict[str, Any] | None:
        from mt_search import units as _search_units, win_forecast

        fe = self._fc_enemy
        if not fe or fe["round"] != rnd:
            return None
        team = _search_units(state)
        weights = self._forecast_weights(state)
        age = fe["age"] + max(0.0, time.monotonic() - fe["seen_at"])
        fc = win_forecast(team, fe["enemy"], round_number=rnd, scout_age=age,
                          rulers=(getattr(state, "ruler", "") or "", fe["opp_ruler"]),
                          modifier=fe["modifier"], weights=weights, samples=self.FORECAST_SAMPLES,
                          ghost=fe.get("ghost", False))
        if fc is None:
            return None
        fc.update(
            phase=phase,
            round=rnd,
            opponent_slot=fe["slot"],
            opponent_ruler=fe["opp_ruler"] or None,
            opponent_hp=fe["opp_hp"],
            ghost=fe["ghost"],
            hp_now=getattr(state, "player_hp", None),
            our_sig=[[v.coord[0], v.coord[1], v.troop_id, v.stars, list(v.items)] for v in team],
            enemy=[[v.coord[0], v.coord[1], v.troop_id, v.stars] for v in fe["enemy"]],
        )
        return fc

    def _placement_search_opponents(self, round_number: int) -> list[tuple[SimUnit, ...]]:
        """Only use intel from this round against the selected opponent."""
        fresh = [b for r, b in self._scout_memory if r == round_number]
        return list(reversed(fresh))[:3]

    def _search_placement_move(
        self,
        obs: ScreenObservation | None,
        state: MatchShadowState,
        *,
        occupied: Sequence[HexCoord],
        empty_coords: Sequence[HexCoord],
        sigs: Sequence[tuple[str, int, str]],
        rgs: Sequence[int],
        noble_indices: Sequence[int],
        assassin_threat: bool,
        dummy_hex_idxs: Sequence[int],
        special_tiles: Mapping[HexCoord, str] | None,
        special_tiles_by_idx: Sequence[str | None] | None,
        opp_boards: Sequence[tuple[SimUnit, ...]],
        counter_pos_only: bool,
        round_number: int,
    ) -> BotAction | None:
        """One hill-climbing step: the single move/swap that most improves the simulated
        matchup score (win prob + 0.1 * HP delta, common random numbers) against the
        remembered opponent boards, plus a small static-layout prior as a regulariser."""
        n_occ = len(occupied)
        if n_occ == 0:
            return None
        arena_mod = _effective_arena_modifier(obs, state) or None

        def _unit(coord: HexCoord, k: int) -> SimUnit:
            tid, st, it = sigs[k]
            tile_t = _normalize_id(special_tiles.get(coord)) if special_tiles else ""
            return SimUnit(
                troop_id=tid,
                stars=st,
                coord=(coord.row, coord.col),
                items=(it,) if it in ITEMS else (),
                tile=tile_t or None,
                card_level=state.card_levels.get(tid),
            )

        fixed_mod = [
            SimUnit(
                troop_id=_normalize_id(m.troop_id),
                stars=_clamp_stars(m.stars),
                coord=(c.row, c.col),
                is_building=True,
            )
            for c, m in state.board.items()
            if _is_board_modifier(m.troop_id)
        ]
        base_units = [_unit(occupied[k], k) for k in range(n_occ)]
        traits = self._sim_traits(base_units, state)
        dive = DiveRisk.from_scout(obs, state, occupied)
        exposure = dive.exposure(occupied) if dive else 0.
        cache_key = (tuple(base_units), tuple(fixed_mod), tuple(opp_boards), arena_mod, counter_pos_only,
                     tuple(sorted((traits or {}).items())), tuple(rgs), assassin_threat,
                     dive.waves if dive else (), special_tiles_by_idx, tuple(empty_coords))
        if cache_key in self._placement_cache:
            hit = self._placement_cache[cache_key]
            if hit is None:
                return None
            src, dst, gain = hit
            return BotAction(
                kind=ActionKind.MOVE_ON_BOARD,
                source_hex=src,
                target_hex=dst,
                reason=f"Sim placement search ({src.row},{src.col})->({dst.row},{dst.col}) +{gain:.3f}",
            )
        if len(self._placement_cache) > 256:
            self._placement_cache.clear()

        rolls = self.PLACEMENT_SEARCH_ROLLOUTS if self.placement_search else 2
        weights = [2.0] + [1.0] * (len(opp_boards) - 1)
        w_sum = sum(weights)

        def _sim_score(units: list[SimUnit], n: int = rolls) -> float:
            tot = 0.0
            seq = units + fixed_mod
            for b_i, opp in enumerate(opp_boards):
                est = estimate_matchup(seq, list(opp), n_rollouts=n, modifier=arena_mod, seed=9001 + 131 * b_i, our_traits=traits)
                tot += weights[b_i] * est.score
            return tot / w_sum

        assigned = [HEX_TO_IDX[c] for c in occupied]

        def _static(asg: list[int]) -> float:
            return _eval_indexed_placement(
                asg, rgs, noble_indices, assassin_threat, dummy_hex_idxs,
                special_tiles_by_idx=special_tiles_by_idx,
            )

        base_static = _static(assigned)
        base_score = _sim_score(base_units)
        w_static = self.PLACEMENT_SEARCH_STATIC_WEIGHT
        best: tuple[float, HexCoord, HexCoord] | None = None

        candidates = []

        def _consider(cand_units: list[SimUnit], cand_asg: list[int], src: HexCoord, dst: HexCoord) -> None:
            delta = _static(cand_asg)-base_static
            if state.ruler == "dagger_duchess":
                if dive:
                    protection = dive.gain([ALL_HEXES[i] for i in cand_asg], exposure)
                    if protection < 0:
                        return
                    delta += protection
                elif any(rgs[i] in (PG_MAIN_TANK, PG_FRONT_BRUISER)
                         and occupied[i].row <= 1 and ALL_HEXES[h].row >= 2
                         and cand_units[i].tile != "jump" for i, h in enumerate(cand_asg)):
                    return
            candidates.append((delta, cand_units, src, dst))

        for i in range(n_occ):
            src = occupied[i]
            st_i = sigs[i][1]
            for dst in empty_coords:
                if counter_pos_only and st_i >= 3 and src.row <= 1 and dst.row >= 2:
                    continue
                cu = list(base_units)
                cu[i] = _unit(dst, i)
                ca = list(assigned)
                ca[i] = HEX_TO_IDX[dst]
                _consider(cu, ca, src, dst)
            for j in range(i + 1, n_occ):
                if sigs[i] == sigs[j]:
                    continue
                dst = occupied[j]
                if counter_pos_only and (
                    (st_i >= 3 and src.row <= 1 and dst.row >= 2)
                    or (sigs[j][1] >= 3 and dst.row <= 1 and src.row >= 2)
                ):
                    continue
                cu = list(base_units)
                cu[i] = _unit(dst, i)
                cu[j] = _unit(src, j)
                ca = list(assigned)
                ca[i], ca[j] = ca[j], ca[i]
                _consider(cu, ca, src, dst)

        shortlist = sorted(candidates, key=lambda x: -x[0])
        if not self.placement_search:
            shortlist = shortlist[:6]
        scored = []
        for static_gain, candidate, src, dst in shortlist:
            gain = _sim_score(candidate) - base_score + w_static * static_gain
            scored.append((gain, static_gain, candidate, src, dst))
            if best is None or gain > best[0]:
                best = (gain, src, dst)
        if not self.placement_search and best is not None and best[0] >= self.PLACEMENT_SEARCH_MIN_GAIN:
            # Two rollouts pick the move; a full-rollout re-check of the top two keeps only gains
            # that hold up (real-board check, Dec 15: 17% of 2-rollout picks fell below the bar).
            full = self.PLACEMENT_SEARCH_ROLLOUTS
            base_full = _sim_score(base_units, full)
            top = sorted(scored, key=lambda x: -x[0])[:2]
            best = max((_sim_score(c, full) - base_full + w_static * sg, src, dst)
                       for g, sg, c, src, dst in top if g >= self.PLACEMENT_SEARCH_MIN_GAIN)
        if best is None or best[0] < self.PLACEMENT_SEARCH_MIN_GAIN:
            self._placement_cache[cache_key] = None
            return None
        gain, src, dst = best
        self._placement_cache[cache_key] = (src, dst, gain)
        return BotAction(
            kind=ActionKind.MOVE_ON_BOARD,
            source_hex=src,
            target_hex=dst,
            reason=f"Sim placement search ({src.row},{src.col})->({dst.row},{dst.col}) +{gain:.3f}",
        )

    MOVE_BUDGET = 2

    def _priority_3_equip_and_position(
        self,
        obs: ScreenObservation,
        state: MatchShadowState,
        *,
        assassin_threat: bool | None = None,
        counter_pos_only: bool = False,
    ) -> BotAction | None:
        if not any(not _is_board_modifier(u.troop_id) for u in state.board.values()):
            return None
        if assassin_threat is None:
            assassin_threat = self._has_assassin_threat(state)

        # Step 3A: Equip inventory item (kept here for direct callers)
        equip_action = self._equip_inventory_item(
            obs, state, assassin_threat=assassin_threat
        )
        if equip_action is not None:
            return equip_action

        # Respect formation lock set by mt_search.refine ("Duchess formation" / "Keep formation")
        # until the round/opponent changes or our board composition changes.
        eff_lock_rnd = int(
            obs.round_number
            if (obs is not None and obs.round_number is not None)
            else state.round_number
        )
        lock_opp_slot = (
            obs.scouted_opponent_slot
            if (obs is not None and obs.scouted_opponent_slot is not None)
            else (matchup_slot(obs, state) if obs is not None else None)
        )
        if lock_opp_slot is not None:
            lock_scope = (eff_lock_rnd, lock_opp_slot)
            locked_sig = self._formation_locked.get(lock_scope)
            if locked_sig is not None:
                if locked_sig == self._board_comp_signature(state):
                    return None
                self._formation_locked.pop(lock_scope, None)
                self._formation_searched.discard(lock_scope)

        # Step 3B: Fast indexed hex positioning optimization (with hysteresis)
        occupied = sorted(
            coord
            for coord, unit in state.board.items()
            if not _is_board_modifier(unit.troop_id)
        )
        if not occupied:
            return None

        occupied_live = (
            {coord for coord, sr in obs.board_slots.items() if sr.occupied}
            if (obs is not None and obs.board_slots)
            else set()
        )
        empty_coords = [
            h for h in ALL_HEXES if h not in state.board and h not in occupied_live
        ]
        special_tiles = _effective_special_tiles(obs, state)
        special_tiles_by_idx = (
            tuple(_normalize_id(special_tiles.get(h)) for h in ALL_HEXES)
            if special_tiles
            else None
        )
        empty_idxs = [HEX_TO_IDX[h] for h in empty_coords]
        dummy_hex_idxs = tuple(
            HEX_TO_IDX[coord]
            for coord, unit in state.board.items()
            if _normalize_id(unit.troop_id) == "trait_dummy" and coord in HEX_TO_IDX
        )

        # Precompute fixed unit descriptors on current board
        assigned: list[int] = []
        sigs: list[tuple[str, int, str]] = []
        powers: list[float] = []
        unit_has_nob: list[bool] = []
        noble_trait_count = 0
        assassin_trait_count = 0
        seen_known: set[str] = set()

        for coord in occupied:
            u = state.board[coord]
            spec = get_troop(u.troop_id)
            st = _clamp_stars(u.stars)
            assigned.append(HEX_TO_IDX[coord])
            sigs.append((_normalize_id(u.troop_id), st, _normalize_id(u.item_id)))
            powers.append(unit_power(u.troop_id, st))

            has_n = "noble" in spec.traits
            has_a = "assassin" in spec.traits
            if spec.troop_id != "unknown" and spec.troop_id not in seen_known:
                seen_known.add(spec.troop_id)
                if has_n:
                    noble_trait_count += 1
                if has_a:
                    assassin_trait_count += 1
            if u.item_id:
                uitem = get_item(u.item_id)
                if uitem.kind == "emblem":
                    if uitem.granted_trait == "noble" and not has_n:
                        has_n = True
                        noble_trait_count += 1
                    elif uitem.granted_trait == "assassin" and not has_a:
                        assassin_trait_count += 1
            unit_has_nob.append(has_n)

        for d_tr in self._effective_dummy_traits(state, obs):
            if d_tr == "noble":
                noble_trait_count += 1
            elif d_tr == "assassin":
                assassin_trait_count += 1

        assassins_active = assassin_trait_count >= 2
        rgs = [
            _unit_pos_group(
                state.board[coord].troop_id,
                state.board[coord].item_id,
                assassins_active=assassins_active,
            )
            for coord in occupied
        ]

        noble_indices = (
            tuple(i for i, hn in enumerate(unit_has_nob) if hn)
            if noble_trait_count >= 2
            else ()
        )
        base_pos = _eval_indexed_placement(
            assigned,
            rgs,
            noble_indices,
            assassin_threat,
            dummy_hex_idxs,
            special_tiles_by_idx=special_tiles_by_idx,
        )

        best_move: tuple[HexCoord, HexCoord] | None = None
        best_delta = 0.0
        best_rank_key: tuple[float, float] = (0.0, 0.0)
        n_occ = len(occupied)
        dive = DiveRisk.from_scout(obs, state, occupied)
        exposure = dive.exposure(occupied) if dive else 0.

        def placement_delta():
            delta = _eval_indexed_placement(
                assigned, rgs, noble_indices, assassin_threat, dummy_hex_idxs,
                special_tiles_by_idx=special_tiles_by_idx,
            ) - base_pos
            if dive:
                protection = dive.gain([ALL_HEXES[h] for h in assigned], exposure)
                if protection < 0:
                    return -float("inf")
                delta += protection
            return delta

        bait_allowed = (
            (assassin_threat or dive is not None)
            and sum(1 for g in rgs if g in (PG_MAIN_TANK, PG_FRONT_BRUISER)) >= 2
            and any(g in (PG_LINE_CARRY, PG_MAIN_CARRY) for g in rgs)
        )

        def _hex_allowed_for_pg(
            pg: int, coord: HexCoord, *, unit_idx: int, swap_idx: int | None = None
        ) -> bool:
            tile = _normalize_id(special_tiles.get(coord)) if special_tiles else ""
            if pg in (PG_LINE_CARRY, PG_MAIN_CARRY):
                if tile in ("jump", "cursed"):
                    has_safe_back = any(
                        h.row >= 2
                        and _normalize_id(special_tiles.get(h)) not in ("jump", "cursed")
                        for h in empty_coords
                    ) or any(
                        occupied[k].row >= 2
                        and _normalize_id(special_tiles.get(occupied[k])) not in ("jump", "cursed")
                        and rgs[k] not in (PG_LINE_CARRY, PG_MAIN_CARRY)
                        for k in range(n_occ)
                        if k != unit_idx and k != swap_idx
                    )
                    if has_safe_back:
                        return False
                if coord.row >= 2:
                    return True
                return not any(h.row >= 2 for h in empty_coords) and not any(
                    occupied[k].row >= 2 and rgs[k] not in (PG_LINE_CARRY, PG_MAIN_CARRY)
                    for k in range(n_occ)
                    if k != unit_idx and k != swap_idx
                )
            if pg in (PG_MAIN_TANK, PG_FRONT_BRUISER):
                if pg == PG_MAIN_TANK and tile == "invisibility":
                    has_non_invis = any(
                        h.row <= 1 and _normalize_id(special_tiles.get(h)) != "invisibility"
                        for h in empty_coords
                    )
                    if has_non_invis:
                        return False
                if tile == "jump":
                    return True
                if coord.row <= 1:
                    return True
                if bait_allowed and (dive is not None or coord in (HexCoord(3, 0), HexCoord(3, 4))):
                    other_front = any(
                        k != unit_idx
                        and k != swap_idx
                        and rgs[k] in (PG_MAIN_TANK, PG_FRONT_BRUISER)
                        and occupied[k].row <= 1
                        for k in range(n_occ)
                    )
                    if not other_front and swap_idx is not None:
                        other_front = (
                            rgs[swap_idx] in (PG_MAIN_TANK, PG_FRONT_BRUISER)
                            and occupied[unit_idx].row <= 1
                        )
                    if other_front:
                        return True
                return False
            if pg == PG_FLANK_ASSASSIN and tile == "cursed":
                return False
            return True

        opp_sim_units: list[SimUnit] = []
        opp_assassin_cols: set[int] = set()
        if (obs is not None and obs.scouted_board_slots
                and (state.ruler != "dagger_duchess" or complete_scout(obs))):
            scouted_tiles = getattr(obs, "scouted_special_tiles", None) or {}
            for o_coord, sr in obs.scouted_board_slots.items():
                if not sr.occupied:
                    continue
                o_tid = _normalize_id(sr.troop_id)
                if not o_tid or o_tid == "unknown":
                    continue
                is_bldg = _is_board_modifier(o_tid)
                if o_tid not in TROOPS and not is_bldg:
                    continue
                o_tile = _normalize_id(scouted_tiles.get(o_coord)) if scouted_tiles else ""
                opp_sim_units.append(
                    SimUnit(
                        troop_id=o_tid,
                        stars=_clamp_stars(sr.stars),
                        coord=(o_coord.row, o_coord.col),
                        tile=o_tile or None,
                        is_building=is_bldg,
                    )
                )
                if state.ruler != "dagger_duchess" and not is_bldg and o_tid in TROOPS and TROOPS[o_tid].role_trait == "assassin":
                    opp_assassin_cols.add(o_coord.col)

        eff_move_round = int(
            obs.round_number
            if (obs is not None and obs.round_number is not None)
            else state.round_number
        )
        move_scope = (
            eff_move_round,
            n_occ,
            sum(s[1] for s in sigs),
            bool(assassin_threat),
            tuple(opp_sim_units), dive.waves if dive else (),
        )
        if move_scope != self._issued_move_scope:
            self._issued_move_scope = move_scope
            self._issued_board_moves.clear()

        use_placement_search = self.placement_search
        if not use_placement_search and DESPERATE_CYCLE_LOGIC and obs is not None:
            # Counter-positioning against the scouted board whenever the current board is losing
            # (final duel after a lost round, critical HP, sim says we are behind).
            hp_now = obs.player_hp if obs.player_hp is not None else state.player_hp
            use_placement_search = (
                self._must_improve_reason(obs, state, hp_now, int(eff_move_round or 0)) is not None
            )
        if use_placement_search:
            opp_boards = self._placement_search_opponents(eff_move_round)
            if opp_boards:
                return self._search_placement_move(
                    obs,
                    state,
                    occupied=occupied,
                    empty_coords=empty_coords,
                    sigs=sigs,
                    rgs=rgs,
                    noble_indices=noble_indices,
                    assassin_threat=bool(assassin_threat),
                    dummy_hex_idxs=dummy_hex_idxs,
                    special_tiles=special_tiles,
                    special_tiles_by_idx=special_tiles_by_idx,
                    opp_boards=opp_boards,
                    counter_pos_only=counter_pos_only,
                    round_number=eff_move_round,
                )

        if not opp_sim_units:
            for i in range(n_occ):
                src_coord = occupied[i]
                old_h = assigned[i]
                p_i = powers[i]
                st_i = sigs[i][1]

                for e_pos, dst_h in enumerate(empty_idxs):
                    dst_coord = empty_coords[e_pos]
                    if (dst_coord, src_coord) in self._issued_board_moves:
                        continue
                    if counter_pos_only and st_i >= 3 and src_coord.row <= 1 and dst_coord.row >= 2:
                        continue
                    if not _hex_allowed_for_pg(rgs[i], dst_coord, unit_idx=i):
                        continue
                    assigned[i] = dst_h
                    delta = placement_delta()
                    if delta > 0.0:
                        # Prefer keeping heavier tanks in front when two tanks tie on corner-bait delta
                        tie = -p_i if (assassin_threat and dst_h in (CORNER_LEFT_IDX, CORNER_RIGHT_IDX)) else p_i
                        rkey = (round(delta, 9), tie)
                        if rkey > best_rank_key:
                            best_rank_key = rkey
                            best_delta = delta
                            best_move = (src_coord, dst_coord)
                assigned[i] = old_h

                for j in range(i + 1, n_occ):
                    if sigs[i] == sigs[j]:
                        continue
                    dst_coord = occupied[j]
                    if (dst_coord, src_coord) in self._issued_board_moves or (
                        src_coord,
                        dst_coord,
                    ) in {
                        (b_dst, b_src) for b_src, b_dst in self._issued_board_moves
                    }:
                        continue
                    if counter_pos_only and (
                        (st_i >= 3 and src_coord.row <= 1 and dst_coord.row >= 2)
                        or (sigs[j][1] >= 3 and dst_coord.row <= 1 and src_coord.row >= 2)
                    ):
                        continue
                    if not (
                        _hex_allowed_for_pg(rgs[i], dst_coord, unit_idx=i, swap_idx=j)
                        and _hex_allowed_for_pg(rgs[j], src_coord, unit_idx=j, swap_idx=i)
                    ):
                        continue
                    hj = assigned[j]
                    assigned[i] = hj
                    assigned[j] = old_h
                    delta = placement_delta()
                    if delta > 0.0:
                        rkey = (round(delta, 9), p_i + powers[j])
                        if rkey > best_rank_key:
                            best_rank_key = rkey
                            best_delta = delta
                            best_move = (src_coord, dst_coord)
                    assigned[i] = old_h
                    assigned[j] = hj
        else:
            # Online mt_sim counter-positioning against scouted opponent board (top K=10 candidates)
            # tuple: (pre_score, tie, static_delta, src_coord, dst_coord, unit_i, swap_j_or_None)
            sim_candidates: list[
                tuple[float, float, float, HexCoord, HexCoord, int, int | None]
            ] = []
            for i in range(n_occ):
                src_coord = occupied[i]
                old_h = assigned[i]
                p_i = powers[i]
                st_i = sigs[i][1]
                is_carry_i = rgs[i] in (PG_LINE_CARRY, PG_MAIN_CARRY)

                for e_pos, dst_h in enumerate(empty_idxs):
                    dst_coord = empty_coords[e_pos]
                    if counter_pos_only and st_i >= 3 and src_coord.row <= 1 and dst_coord.row >= 2:
                        continue
                    if not _hex_allowed_for_pg(rgs[i], dst_coord, unit_idx=i):
                        continue
                    assigned[i] = dst_h
                    s_delta = placement_delta()
                    escape_boost = (
                        4.0
                        if (
                            is_carry_i
                            and src_coord.col in opp_assassin_cols
                            and dst_coord.col not in opp_assassin_cols
                        )
                        else 0.0
                    )
                    if s_delta + escape_boost <= -4.0:
                        continue
                    tie = -p_i if (assassin_threat and dst_h in (CORNER_LEFT_IDX, CORNER_RIGHT_IDX)) else p_i
                    sim_candidates.append(
                        (s_delta + escape_boost, tie, s_delta, src_coord, dst_coord, i, None)
                    )
                assigned[i] = old_h

                for j in range(i + 1, n_occ):
                    if sigs[i] == sigs[j]:
                        continue
                    dst_coord = occupied[j]
                    if counter_pos_only and (
                        (st_i >= 3 and src_coord.row <= 1 and dst_coord.row >= 2)
                        or (sigs[j][1] >= 3 and dst_coord.row <= 1 and src_coord.row >= 2)
                    ):
                        continue
                    if not (
                        _hex_allowed_for_pg(rgs[i], dst_coord, unit_idx=i, swap_idx=j)
                        and _hex_allowed_for_pg(rgs[j], src_coord, unit_idx=j, swap_idx=i)
                    ):
                        continue
                    hj = assigned[j]
                    assigned[i] = hj
                    assigned[j] = old_h
                    s_delta = placement_delta()
                    assigned[i] = old_h
                    assigned[j] = hj
                    escape_boost = (
                        4.0
                        if (
                            (is_carry_i and src_coord.col in opp_assassin_cols and dst_coord.col not in opp_assassin_cols)
                            or (rgs[j] in (PG_LINE_CARRY, PG_MAIN_CARRY) and dst_coord.col in opp_assassin_cols and src_coord.col not in opp_assassin_cols)
                        )
                        else 0.0
                    )
                    if s_delta + escape_boost <= -4.0:
                        continue
                    sim_candidates.append(
                        (s_delta + escape_boost, p_i + powers[j], s_delta, src_coord, dst_coord, i, j)
                    )

            if sim_candidates:
                sim_candidates.sort(key=lambda item: (round(item[0], 9), item[1]), reverse=True)
                top_candidates = sim_candidates[:10]

                def _build_our_sim_unit(coord: HexCoord, tid: str, st: int, item_id: str, is_bldg: bool) -> SimUnit:
                    items_t = (item_id,) if item_id in ITEMS else ()
                    tile_t = _normalize_id(special_tiles.get(coord)) if special_tiles else ""
                    return SimUnit(
                        troop_id=tid,
                        stars=st,
                        coord=(coord.row, coord.col),
                        items=items_t,
                        tile=tile_t or None,
                        is_building=is_bldg,
                    )

                base_occ_sim = [
                    _build_our_sim_unit(occupied[idx], sigs[idx][0], sigs[idx][1], sigs[idx][2], False)
                    for idx in range(n_occ)
                ]
                fixed_mod_sim = [
                    _build_our_sim_unit(
                        m_coord,
                        _normalize_id(m_unit.troop_id),
                        _clamp_stars(m_unit.stars),
                        _normalize_id(m_unit.item_id),
                        True,
                    )
                    for m_coord, m_unit in state.board.items()
                    if _is_board_modifier(m_unit.troop_id)
                ]
                arena_mod = _effective_arena_modifier(obs, state) or None
                traits = self._sim_traits(base_occ_sim, state)
                base_est = estimate_matchup(
                    base_occ_sim + fixed_mod_sim,
                    opp_sim_units,
                    our_traits=traits, n_rollouts=2,
                    modifier=arena_mod,
                )

                for _, tie, s_delta, src_coord, dst_coord, idx_i, idx_j in top_candidates:
                    cand_occ_sim = list(base_occ_sim)
                    cand_occ_sim[idx_i] = _build_our_sim_unit(
                        dst_coord, sigs[idx_i][0], sigs[idx_i][1], sigs[idx_i][2], False
                    )
                    if idx_j is not None:
                        cand_occ_sim[idx_j] = _build_our_sim_unit(
                            src_coord, sigs[idx_j][0], sigs[idx_j][1], sigs[idx_j][2], False
                        )
                    cand_est = estimate_matchup(
                        cand_occ_sim + fixed_mod_sim,
                        opp_sim_units,
                        our_traits=traits, n_rollouts=2,
                        modifier=arena_mod,
                    )
                    sim_gain = (cand_est.score - base_est.score) * 20.0
                    eff_delta = s_delta + sim_gain
                    if eff_delta > 0.0:
                        rkey = (round(eff_delta, 9), tie)
                        if rkey > best_rank_key:
                            best_rank_key = rkey
                            best_delta = eff_delta
                            best_move = (src_coord, dst_coord)

        if best_move is not None and best_delta >= MOVE_HYSTERESIS:
            src, dst = best_move
            if not opp_sim_units or self.hysteresis_v2:
                self._issued_board_moves.add((src, dst))
            return BotAction(
                kind=ActionKind.MOVE_ON_BOARD,
                source_hex=src,
                target_hex=dst,
                reason=f"Improving hex placement ({src.row},{src.col})->({dst.row},{dst.col}) +{best_delta:.1f}",
            )

        return None
