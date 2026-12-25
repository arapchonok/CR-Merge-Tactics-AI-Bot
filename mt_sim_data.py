"""Combat simulation catalog for Clash Royale: Merge Tactics (Season 12).

Read-only layer on top of ``mt_data.py`` defining combat stats, abilities,
trait tier bonuses, equipment/emblem effects, buildings, and arena modifiers
used by ``mt_sim.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

from mt_data import BOARD_MODIFIER_IDS, ITEMS, TRAITS, TROOPS, _normalize_id


@dataclass(frozen=True, slots=True)
class TroopSimSpec:
    troop_id: str
    hp: float
    damage: float
    hit_speed: float  # seconds between attacks (smaller = faster)
    range: int  # hex distance (1 = melee, 2..7 = ranged)
    move_speed: float  # seconds per 1-hex move (0.0 for buildings)
    star_hp_mult: float
    star_dmg_mult: float
    ability_type: str
    ability_params: tuple[float, ...]
    is_ranged: bool
    is_building: bool = False
    min_range: int = 1
    non_combatant: bool = False


@dataclass(frozen=True, slots=True)
class TraitSimSpec:
    trait_id: str
    thresholds: tuple[int, ...]
    tier_effects: tuple[tuple[float, ...], ...]
    description: str


@dataclass(frozen=True, slots=True)
class ItemSimSpec:
    item_id: str
    kind: str  # "equipment" | "emblem" | "unknown"
    granted_trait: str | None = None
    hp_mult: float = 1.0
    dmg_mult: float = 1.0
    as_mult: float = 1.0
    shield_ratio: float = 0.0
    lifesteal: float = 0.0
    crit_chance: float = 0.0
    crit_mult: float = 1.60
    dmg_reduction: float = 0.0
    aoe_dmg_reduction: float = 0.0
    ability_mult: float = 1.0
    effect_type: str = "none"
    effect_params: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class ModifierSimSpec:
    modifier_id: str
    category: str  # "combat" | "tile" | "economy"
    tile_type: str | None = None
    description: str = ""


# All 29 Season 12 troops (24 base + 5 quest-unlock) + "unknown" fallback.
TROOP_SIM_SPECS: dict[str, TroopSimSpec] = {
    # Clan (5)
    "archer": TroopSimSpec("archer", 480.0, 332.64, 2.31, 4, 0.45, 1.80, 1.80, "archer_focus", (6.0, 2.0, 3.0), True),
    "barbarian": TroopSimSpec("barbarian", 780.0, 351.12, 2.4024, 1, 0.45, 1.80, 1.80, "frenzy_as", (0.08, 5.0), False),
    "valkyrie": TroopSimSpec("valkyrie", 1170.0, 443.52, 2.772, 1, 0.50, 1.80, 1.80, "cleave_aoe", (1.0, 1.0), False),
    "giant": TroopSimSpec("giant", 2000.0, 498.96, 3.5112, 1, 0.60, 1.80, 1.80, "shield_slam", (3.0, 0.16, 1.40), False),
    "archer_queen": TroopSimSpec(
        "archer_queen", 1060.0, 711.48, 2.0328, 4, 0.45, 1.80, 1.80, "cloak_multi", (4.0, 2.0, 2.0, 0.55), True
    ),
    # Noble (5)
    "knight": TroopSimSpec("knight", 1000.0, 304.92, 2.772, 1, 0.50, 1.80, 1.80, "none", (), False),
    "musketeer": TroopSimSpec("musketeer", 715.0, 526.68, 2.5872, 4, 0.50, 1.80, 1.80, "knockback_shot", (3.0, 1.55, 0.60), True),
    "royal_giant": TroopSimSpec("royal_giant", 1325.0, 683.76, 3.3264, 5, 0.55, 1.80, 1.80, "siege_splash", (3.0, 1.65, 1.0), True),
    "princess": TroopSimSpec("princess", 800.0, 674.52, 3.8808, 5, 0.50, 1.80, 1.80, "arrow_splash", (1.0, 0.80), True),
    "golden_knight": TroopSimSpec("golden_knight", 1660.0, 739.2, 2.4024, 1, 0.42, 1.80, 1.80, "chain_dash", (3.0, 1.75, 3.0), False),
    # Goblin (5)
    "stab_goblin": TroopSimSpec("stab_goblin", 645.0, 388.08, 2.0328, 1, 0.40, 1.80, 1.80, "opener_crit", (1.90,), False),
    "spear_goblin": TroopSimSpec("spear_goblin", 460.0, 314.16, 2.5872, 4, 0.45, 1.80, 1.80, "rapid_opener", (2.0, 0.55), True),
    "dart_goblin": TroopSimSpec("dart_goblin", 610.0, 332.64, 1.5708, 4, 0.42, 1.80, 1.80, "rapid_ramp", (0.05, 6.0), True),
    "goblin_demolisher": TroopSimSpec(
        "goblin_demolisher", 980.0, 471.24, 2.772, 1, 0.45, 1.80, 1.80, "ko_bomb", (1.0, 2.0), False
    ),
    "goblin_machine": TroopSimSpec(
        "goblin_machine", 1830.0, 563.64, 2.9568, 1, 0.55, 1.80, 1.80, "rocket_farthest", (3.0, 1.85, 0.80), False
    ),
    # Undead (5)
    "bomber": TroopSimSpec("bomber", 510.0, 406.56, 3.234, 3, 0.50, 1.80, 1.80, "bomb_splash", (1.0, 0.75), True),
    "giant_skeleton": TroopSimSpec(
        "giant_skeleton", 1490.0, 388.08, 3.3264, 1, 0.55, 1.80, 1.80, "death_bomb", (2.0, 0.35, 1.0), False
    ),
    "royal_ghost": TroopSimSpec("royal_ghost", 870.0, 572.88, 2.5872, 1, 0.42, 1.80, 1.80, "ghost_invis", (3.0, 1.40, 1.45), False),
    "witch": TroopSimSpec("witch", 950.0, 508.2, 2.9568, 4, 0.50, 1.80, 1.80, "summon_skeleton", (4.0, 0.32, 0.35), True),
    "skeleton_king": TroopSimSpec(
        "skeleton_king", 1870.0, 748.44, 3.0492, 1, 0.50, 1.80, 1.80, "soul_cleave", (1.0, 0.65, 3.0, 1.60), False
    ),
    # Forest (4)
    "firecracker": TroopSimSpec("firecracker", 495.0, 388.08, 3.5112, 4, 0.45, 1.80, 1.80, "cone_shrapnel", (0.65,), True),
    "magic_archer": TroopSimSpec("magic_archer", 645.0, 452.76, 2.5872, 4, 0.48, 1.80, 1.80, "pierce_line", (2.0, 0.90), True),
    "bandit": TroopSimSpec("bandit", 1120.0, 406.0, 1.45, 1, 0.40, 1.80, 1.80, "dash_strike", (3.0, 1.75, 0.70), False),
    "boss_bandit": TroopSimSpec(
        "boss_bandit", 2170.0, 693.0, 2.5872, 1, 0.45, 1.80, 1.80, "boss_dash_cloak", (3.0, 1.85, 0.22, 1.0), False
    ),
    # Ace (5)
    "pekka": TroopSimSpec("pekka", 1320.0, 776.16, 3.6036, 1, 0.55, 1.80, 1.80, "heavy_strike", (3.0, 1.55), False),
    "dark_prince": TroopSimSpec("dark_prince", 1040.0, 471.24, 2.772, 1, 0.45, 1.80, 1.80, "shield_cleave", (0.35, 3.0, 1.40), False),
    "executioner": TroopSimSpec("executioner", 830.0, 526.68, 3.3264, 4, 0.50, 1.80, 1.80, "boomerang_line", (2.0, 0.80), True),
    "mini_pekka": TroopSimSpec("mini_pekka", 1170.0, 539.4, 1.74, 1, 0.45, 1.80, 1.80, "pancake_crit", (3.0, 1.80), False),
    "mega_knight": TroopSimSpec("mega_knight", 1940.0, 554.4, 3.3264, 1, 0.55, 1.80, 1.80, "jump_slam", (3.0, 1.55, 0.80), False),
    # Safe fallback
    "unknown": TroopSimSpec("unknown", 810.0, 332.64, 2.6796, 1, 0.50, 1.80, 1.80, "none", (), False),
}


# ---------------------------------------------------------------------------
# Reference stats (assets/troop_stats_reference.json, Season 12 / Dec-8 balance, level 16).
# The hand-written numbers above had per-hit damage 2-8x too high, hit intervals ~1.8x too long
# and a flat 1.8x per-star multiplier (real: 1.5x for 2-cost ... 1.8x for 5-cost), so fights
# ended in ~6s and troop balance was distorted.  Override HP / damage / hit speed / range /
# star multipliers / move speed from the reference; abilities keep their parameters.
# Set MT_SIM_REFERENCE_STATS=0 to use the legacy numbers.
# ---------------------------------------------------------------------------
_MOVE_LABEL_SECONDS = {"very_slow": 0.60, "slow": 0.55, "medium": 0.45, "fast": 0.38, "very_fast": 0.32}


def _apply_reference_stats() -> int:
    import json
    import os
    from dataclasses import replace
    from pathlib import Path

    if os.environ.get("MT_SIM_REFERENCE_STATS", "1") == "0":
        return 0
    ref_path = Path(__file__).resolve().parent / "assets" / "troop_stats_reference.json"
    if not ref_path.is_file():
        return 0
    try:
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    applied = 0
    for tid, r in ref.items():
        spec = TROOP_SIM_SPECS.get(tid)
        hp = r.get("hp")
        dmg = r.get("damage")
        if spec is None or not hp or not dmg or not r.get("hit_speed"):
            continue
        hp_mult = (float(hp[-1]) / float(hp[0])) ** (1.0 / (len(hp) - 1)) if len(hp) > 1 else spec.star_hp_mult
        dmg_mult = (float(dmg[-1]) / float(dmg[0])) ** (1.0 / (len(dmg) - 1)) if len(dmg) > 1 else spec.star_dmg_mult
        rng = int(r.get("range") or spec.range)
        TROOP_SIM_SPECS[tid] = replace(
            spec,
            hp=float(hp[0]),
            damage=float(dmg[0]),
            hit_speed=float(r["hit_speed"]),
            range=rng,
            is_ranged=rng > 1,
            move_speed=_MOVE_LABEL_SECONDS.get(str(r.get("move")), spec.move_speed),
            star_hp_mult=hp_mult,
            star_dmg_mult=dmg_mult,
        )
        applied += 1
    return applied


REFERENCE_STATS_APPLIED: int = _apply_reference_stats()


# 5 Buildings (from Building Training) + Trait Dummy.
BUILDING_SIM_SPECS: dict[str, TroopSimSpec] = {
    "mortar": TroopSimSpec(
        "mortar", 980.0, 554.4, 8.0388, 7, 0.0, 1.80, 1.80, "mortar_aoe", (1.0, 1.0), True, is_building=True, min_range=2
    ),
    "x_bow": TroopSimSpec(
        "x_bow", 890.0, 184.8, 0.96096, 6, 0.0, 1.80, 1.80, "none", (), True, is_building=True
    ),
    "tesla": TroopSimSpec(
        "tesla", 935.0, 471.24, 2.772, 3, 0.0, 1.80, 1.80, "tesla_shock", (0.35,), True, is_building=True
    ),
    "cannon": TroopSimSpec(
        "cannon", 890.0, 443.52, 2.4024, 4, 0.0, 1.80, 1.80, "none", (), True, is_building=True
    ),
    "elixir_collector": TroopSimSpec(
        "elixir_collector",
        765.0,
        0.0,
        99.0,
        0,
        0.0,
        1.80,
        1.80,
        "none",
        (),
        False,
        is_building=True,
        non_combatant=True,
    ),
    "trait_dummy": TroopSimSpec(
        "trait_dummy",
        1060.0,
        0.0,
        99.0,
        0,
        0.0,
        1.80,
        1.80,
        "none",
        (),
        False,
        is_building=True,
        non_combatant=True,
    ),
    # Season 12 ruler/building specials (kept outside legacy ALL_BUILDING_AND_DUMMY_IDS set)
    "the_echo": TroopSimSpec(
        "the_echo",
        600.0,
        0.0,
        9.0,
        8,
        0.0,
        1.50,
        1.0,
        "echo_strike",
        (9.0, 8.0, 6.0, 3.0),
        True,
        is_building=True,
    ),
    "inferno_tower": TroopSimSpec(
        "inferno_tower",
        800.0,
        80.0,
        0.5,
        3,
        0.0,
        1.50,
        1.60,
        "none",
        (),
        True,
        is_building=True,
    ),
    "tombstone": TroopSimSpec(
        "tombstone",
        200.0,
        0.0,
        3.0,
        8,
        0.0,
        2.7144,
        1.0,
        "summon_skeleton",
        (1.0, 0.30, 0.33),
        True,
        is_building=True,
    ),
}


ALL_BUILDING_AND_DUMMY_IDS: frozenset[str] = (
    frozenset({"mortar", "x_bow", "tesla", "cannon", "elixir_collector", "trait_dummy"})
    | BOARD_MODIFIER_IDS
)


# All 12 trait tier combat specifications (thresholds synced to mt_data.TRAITS).
TRAIT_SIM_SPECS: dict[str, TraitSimSpec] = {
    # Season 12 trait effects (mergetactics.gg, Dec-8 balance), mapped onto the simulator's
    # per-trait mechanics.  Time-limited / cross-round effects are folded into fight averages
    # (median simulated fight ~14s) where the simulator has no exact mechanic.
    "clan": TraitSimSpec(
        "clan",
        TRAITS["clan"].thresholds,
        ((0.04, 0.30), (0.07, 0.50), (0.14, 1.00)),
        "Clan: below 50% HP heal (30%/50%/100%) once + (15%/30%/60%) AS for 3s (folded to fight-average AS)",
    ),
    "noble": TraitSimSpec(
        "noble",
        TRAITS["noble"].thresholds,
        ((0.15, 0.15, 0.0), (0.30, 0.30, 0.0), (0.60, 0.60, 0.0)),
        "Noble: every Noble deals +(15%/30%/60%) damage and takes -(15%/30%/60%) damage",
    ),
    "goblin": TraitSimSpec(
        "goblin",
        TRAITS["goblin"].thresholds,
        ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        "Goblin: economy only (Goblin orbs at combat start); no direct combat stat bonus modelled",
    ),
    "undead": TraitSimSpec(
        "undead",
        TRAITS["undead"].thresholds,
        ((0.0, 0.10), (0.0, 0.20), (0.0, 0.40)),
        "Undead: +(1%/2%/4%) HP & damage per unit death this game (~10 stacks assumed mid-game)",
    ),
    "forest": TraitSimSpec(
        "forest",
        TRAITS["forest"].thresholds,
        ((0.15, 0.0), (0.30, 0.0), (0.60, 0.0)),
        "Forest: +(15%/30%) hit speed; periodic 2s invisibility of lowest-HP Forest not modelled",
    ),
    "ace": TraitSimSpec(
        "ace",
        TRAITS["ace"].thresholds,
        ((0.08, 0.24, 0.24), (0.15, 0.45, 0.45), (0.30, 0.90, 0.90)),
        "Ace: +(8%/15%/30%) damage and same lifesteal; Captain triple",
    ),
    "warrior": TraitSimSpec(
        "warrior",
        TRAITS["warrior"].thresholds,
        ((0.19, 0.0, 0.0), (0.39, 0.0, 0.0), (0.77, 0.0, 0.0)),
        "Warrior: +(30%/60%/120%) hit & move speed from 5s (folded to fight-average hit speed)",
    ),
    "tank": TraitSimSpec(
        "tank",
        TRAITS["tank"].thresholds,
        ((0.50, 0.0), (1.00, 0.0), (2.00, 0.0)),
        "Tank: combat-start shield (50%/100%/200%) Max HP, CC immune while shielded",
    ),
    "ranger": TraitSimSpec(
        "ranger",
        TRAITS["ranger"].thresholds,
        ((0.05, 10.0), (0.08, 10.0), (0.12, 10.0)),
        "Ranger: +(5%/8%) hit speed per attack, up to 10 stacks",
    ),
    "superstar": TraitSimSpec(
        "superstar",
        TRAITS["superstar"].thresholds,
        ((1.0, 0.17), (1.0, 0.33), (1.0, 0.50)),
        "Superstar: ability bar pre-filled (1/3, 2/3, 3/3) + 50% recast chance (folded to ability bonus)",
    ),
    "assassin": TraitSimSpec(
        "assassin",
        TRAITS["assassin"].thresholds,
        ((0.12, 1.75), (0.24, 1.75), (0.40, 1.75)),
        "Assassin: backline leap; +(50%/100%/200%) hit speed 3s per kill (folded to crit-equivalent)",
    ),
    "blaster": TraitSimSpec(
        "blaster",
        TRAITS["blaster"].thresholds,
        ((1.0, 0.10), (1.0, 0.15), (1.0, 0.30)),
        "Blaster: +1 range and +(10%/15%/30%) damage per hex distance",
    ),
}


# All 13 Equipment Items + 12 Emblems + unknown_item.
ITEM_SIM_SPECS: dict[str, ItemSimSpec] = {
    # Season 12 equipment (mergetactics.gg/equipment, checked 2026-12-11). Per-round effects that the
    # sim models in mt_sim (IT_* flags) are noted; "N hits immune" is approximated as an extra shield.
    # Lumberjack's Jar: +10% hit/move speed; on KO allies within 2 hexes +30% hit/move speed (5 s).
    "lumberjacks_jar": ItemSimSpec(
        "lumberjacks_jar", "equipment", as_mult=1.10, effect_type="rage_aura_ko", effect_params=(2.0, 0.30, 5.0)
    ),
    # Maiden's Shield: 10% max-HP shield + immune to damage/control for 5 hits per round (~+30% shield).
    "maidens_shield": ItemSimSpec(
        "maidens_shield", "equipment", shield_ratio=0.40, effect_type="shielded_dr"
    ),
    # Prince's Lance: +10% damage, pushes the target back 2 tiles on each of the first 3 hits.
    "princes_lance": ItemSimSpec(
        "princes_lance", "equipment", dmg_mult=1.10, effect_type="first_hits_knockback", effect_params=(3.0, 0.60)
    ),
    # Legendary Lance: first hit knocks the target out of the arena (once per round, single target).
    "legendary_lance": ItemSimSpec(
        "legendary_lance", "equipment", effect_type="first_hit_knockout", effect_params=(1.0,)
    ),
    # Legendary Shield: immune to damage/control, blocks 5 hits per round, knocks attackers back 3 tiles.
    "legendary_shield": ItemSimSpec(
        "legendary_shield", "equipment", shield_ratio=0.45, effect_type="block_hits", effect_params=(5.0,)
    ),
    # Valkyrie's Axe: +10% damage; first 3 hits deal 100% damage to enemies 1-2 hexes around the target.
    "valkyries_axe": ItemSimSpec(
        "valkyries_axe", "equipment", dmg_mult=1.10, effect_type="target_splash", effect_params=(3.0, 1.0, 2.0)
    ),
    # Legendary Axe: first 5 attacks pull enemies within 3 hexes of the target and hit them for 100%.
    "legendary_axe": ItemSimSpec(
        "legendary_axe", "equipment", effect_type="target_splash", effect_params=(5.0, 1.0, 3.0)
    ),
    # P.E.K.K.A's Sword: +50% damage, heals 30% of damage dealt.
    "pekkas_sword": ItemSimSpec("pekkas_sword", "equipment", dmg_mult=1.50, lifesteal=0.30, effect_type="lifesteal"),
    # Archer Queen's Cape: below 50% HP -> invisible 5 s and +50% hit speed, once per round.
    "archer_queens_cape": ItemSimSpec(
        "archer_queens_cape", "equipment", effect_type="low_hp_cloak", effect_params=(0.50, 5.0, 1.50)
    ),
    # Duchess' Dagger (S12): +20% damage; +1 range and +180% hit speed (first 8 attacks) live in mt_sim (IT_DAGGER).
    "dagger": ItemSimSpec("dagger", "equipment", dmg_mult=1.20, effect_type="duchess_dagger"),
    # Not in the S12 equipment list (kept for older recordings).
    "dragon_scale": ItemSimSpec(
        "dragon_scale",
        "equipment",
        hp_mult=1.30,
        aoe_dmg_reduction=0.20,
        effect_type="thorns",
        effect_params=(0.03,),
    ),
    # Battle Healer's Blessing: 10% max-HP shield; on KO heals allies within 2 hexes for 500 HP.
    "battle_healers_blessing": ItemSimSpec(
        "battle_healers_blessing", "equipment", shield_ratio=0.10, effect_type="ko_heal_allies", effect_params=(2.0, 500.0)
    ),
    "mage_wand": ItemSimSpec(
        "mage_wand", "equipment", as_mult=1.15, ability_mult=1.35, effect_type="ability_amp"
    ),
    "controllers_enchantment": ItemSimSpec(
        "controllers_enchantment", "equipment", as_mult=1.20, effect_type="periodic_stun", effect_params=(3.0, 0.90)
    ),
    # Fisherman's Hook: first attack pulls the farthest enemy within 5 tiles and slows it 50% for 3 s.
    "fishermans_hook": ItemSimSpec(
        "fishermans_hook", "equipment", effect_type="start_hook", effect_params=(1.0,)
    ),
    "unknown_item": ItemSimSpec("unknown_item", "unknown", hp_mult=1.05, dmg_mult=1.05),
}

for _item_id, _item_spec in ITEMS.items():
    if _item_id not in ITEM_SIM_SPECS and _item_spec.kind == "emblem":
        ITEM_SIM_SPECS[_item_id] = ItemSimSpec(
            _item_id,
            "emblem",
            granted_trait=_item_spec.granted_trait,
            hp_mult=1.10,
            dmg_mult=1.10,
            effect_type="emblem",
        )


# All 20 Arena Modifiers (8 combat/tile + 12 economy).
MODIFIER_SIM_SPECS: dict[str, ModifierSimSpec] = {
    # Combat / board / tile modifiers (8)
    "building_training": ModifierSimSpec(
        "building_training", "combat", None, "Combat Start: gain an orb containing a random 2-star building"
    ),
    "tile_training": ModifierSimSpec(
        "tile_training", "tile", "jump", "Jump Tile appears; Combat Start: tiled troop leaps to opponent backline"
    ),
    "last_stand": ModifierSimSpec(
        "last_stand", "combat", None, "Last troop standing on each side gains +100% damage"
    ),
    "monster_drink": ModifierSimSpec(
        "monster_drink", "combat", None, "Combat Start: lowest-HP troop gains +100% HP and +50% damage"
    ),
    "trait_dummy": ModifierSimSpec(
        "trait_dummy", "combat", None, "Start with a Trait Dummy carrying 2 random traits"
    ),
    "youre_mine": ModifierSimSpec(
        "youre_mine", "combat", None, "Gain a 1-star copy of the first enemy troop defeated"
    ),
    "cursed_tile": ModifierSimSpec(
        "cursed_tile", "tile", "cursed", "Cursed Tile: tiled troop loses HP over time and explodes on KO"
    ),
    "invisibility_tile": ModifierSimSpec(
        "invisibility_tile", "tile", "invisibility", "Invisibility Tile: tiled troop becomes invisible for 5s"
    ),
    # Economy / shop / bench modifiers (12) — safe combat no-ops
    "merge_training": ModifierSimSpec("merge_training", "economy", None, "Economy modifier (combat no-op)"),
    "trait_training": ModifierSimSpec("trait_training", "economy", None, "Economy modifier (combat no-op)"),
    "trade_training": ModifierSimSpec("trade_training", "economy", None, "Economy modifier (combat no-op)"),
    "equipment_training": ModifierSimSpec("equipment_training", "economy", None, "Economy modifier (combat no-op)"),
    "pandoras_bench": ModifierSimSpec("pandoras_bench", "economy", None, "Economy modifier (combat no-op)"),
    "orb_galore": ModifierSimSpec("orb_galore", "economy", None, "Economy modifier (combat no-op)"),
    "first_free": ModifierSimSpec("first_free", "economy", None, "Economy modifier (combat no-op)"),
    "smart_trade": ModifierSimSpec("smart_trade", "economy", None, "Economy modifier (combat no-op)"),
    "trait_gift": ModifierSimSpec("trait_gift", "economy", None, "Economy modifier (combat no-op)"),
    "first_choice": ModifierSimSpec("first_choice", "economy", None, "Economy modifier (combat no-op)"),
    "mystery_shop": ModifierSimSpec("mystery_shop", "economy", None, "Economy modifier (combat no-op)"),
    "echo_bench": ModifierSimSpec("echo_bench", "economy", None, "Economy modifier (combat no-op)"),
}

COMBAT_MODIFIER_IDS: frozenset[str] = frozenset(
    mid for mid, spec in MODIFIER_SIM_SPECS.items() if spec.category in ("combat", "tile")
)
ECONOMY_MODIFIER_IDS: frozenset[str] = frozenset(
    mid for mid, spec in MODIFIER_SIM_SPECS.items() if spec.category == "economy"
)

_MODIFIER_ALIASES: dict[str, str] = {
    "jump": "tile_training",
    "jump_tile": "tile_training",
    "cursed": "cursed_tile",
    "invisibility": "invisibility_tile",
    "invis": "invisibility_tile",
    "invis_tile": "invisibility_tile",
    "you_re_mine": "youre_mine",
    "youre_mine": "youre_mine",
    "pandora_s_bench": "pandoras_bench",
}

_TILE_ALIASES: dict[str, str] = {
    "jump": "jump",
    "jump_tile": "jump",
    "tile_training": "jump",
    "cursed": "cursed",
    "cursed_tile": "cursed",
    "invisibility": "invisibility",
    "invisibility_tile": "invisibility",
    "invis": "invisibility",
    "invis_tile": "invisibility",
}


def _clean_alnum_id(raw: str | None) -> str:
    norm = _normalize_id(raw)
    if not norm:
        return ""
    out_chars = [ch for ch in norm if ch.isalnum() or ch == "_"]
    return "".join(out_chars).strip("_")


def normalize_modifier_id(modifier_id: str | None) -> str | None:
    """Normalize an arena modifier name or alias to its canonical modifier_id."""
    cleaned = _clean_alnum_id(modifier_id)
    if not cleaned:
        return None
    if cleaned in MODIFIER_SIM_SPECS:
        return cleaned
    if cleaned in _MODIFIER_ALIASES:
        return _MODIFIER_ALIASES[cleaned]
    for prefix in ("bronze_1_", "bronze_2_", "bronze_3_", "silver_1_", "silver_2_", "silver_3_", "gold_1_", "gold_2_", "gold_3_", "diamond_1_"):
        if cleaned.startswith(prefix):
            stripped = cleaned[len(prefix) :]
            if stripped in MODIFIER_SIM_SPECS:
                return stripped
            if stripped in _MODIFIER_ALIASES:
                return _MODIFIER_ALIASES[stripped]
    for canonical in MODIFIER_SIM_SPECS:
        if canonical in cleaned:
            return canonical
    return None


def normalize_tile_id(tile_id: str | None) -> str | None:
    """Normalize a special tile identifier to 'jump', 'cursed', 'invisibility', or None."""
    cleaned = _clean_alnum_id(tile_id)
    if not cleaned:
        return None
    return _TILE_ALIASES.get(cleaned)


def get_troop_sim_spec(troop_id: str | None, *, is_building: bool = False) -> TroopSimSpec:
    """Safely look up combat specs for a troop, building, or fallback."""
    norm = _normalize_id(troop_id)
    if is_building and norm in BUILDING_SIM_SPECS:
        return BUILDING_SIM_SPECS[norm]
    if norm in BUILDING_SIM_SPECS:
        return BUILDING_SIM_SPECS[norm]
    if norm in TROOP_SIM_SPECS:
        return TROOP_SIM_SPECS[norm]
    return TROOP_SIM_SPECS["unknown"]


def get_trait_sim_spec(trait_id: str | None) -> TraitSimSpec | None:
    """Safely look up combat trait tier specs."""
    norm = _normalize_id(trait_id)
    return TRAIT_SIM_SPECS.get(norm)


def get_item_sim_spec(item_id: str | None) -> ItemSimSpec:
    """Safely look up combat item or emblem specs, falling back to 'unknown_item'."""
    norm = _normalize_id(item_id)
    if norm in ITEM_SIM_SPECS:
        return ITEM_SIM_SPECS[norm]
    return ITEM_SIM_SPECS["unknown_item"]


def get_modifier_sim_spec(modifier_id: str | None) -> ModifierSimSpec | None:
    """Safely look up an arena modifier spec."""
    norm = normalize_modifier_id(modifier_id)
    if norm is None:
        return None
    return MODIFIER_SIM_SPECS.get(norm)


def is_non_combatant_id(troop_id: str | None) -> bool:
    """Return True for non-combatant board modifiers (Elixir Collector, Trait Dummy)."""
    norm = _normalize_id(troop_id)
    spec = BUILDING_SIM_SPECS.get(norm)
    return bool(spec is not None and spec.non_combatant)


def sanity_check_catalog() -> None:
    """Verify catalog consistency with mt_data.py."""
    missing_troops = set(TROOPS.keys()) - set(TROOP_SIM_SPECS.keys())
    missing_traits = set(TRAITS.keys()) - set(TRAIT_SIM_SPECS.keys())
    missing_items = set(ITEMS.keys()) - set(ITEM_SIM_SPECS.keys())
    if missing_troops or missing_traits or missing_items:
        raise AssertionError(
            f"Catalog drift detected: troops={missing_troops}, traits={missing_traits}, items={missing_items}"
        )


sanity_check_catalog()
