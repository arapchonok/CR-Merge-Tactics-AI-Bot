"""Season 12 knowledge base for Clash Royale: Merge Tactics (Royale King)."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class TroopSpec:
    troop_id: str
    name: str
    cost: int
    origin: str
    role_trait: str
    position_role: str  # "front_tank" | "front_bruiser" | "flank_assassin" | "back_carry" | "flex"
    base_power: float
    quest_unlock: bool = False

    @property
    def traits(self) -> tuple[str, ...]:
        result: list[str] = []
        if self.origin and self.origin != "unknown":
            result.append(self.origin)
        if self.role_trait and self.role_trait != "unknown" and self.role_trait != self.origin:
            result.append(self.role_trait)
        return tuple(result)


@dataclass(frozen=True)
class TraitSpec:
    trait_id: str
    name: str
    category: str  # "origin" | "role"
    thresholds: tuple[int, ...]
    tier_bonuses: tuple[float, ...]
    adjacency_rule: str = "none"  # "none" | "adjacent_pair" | "captain" | "economy_early"
    early_weight: float = 1.0
    late_weight: float = 1.0


@dataclass(frozen=True)
class ItemSpec:
    item_id: str
    name: str
    kind: str  # "equipment" | "emblem" | "unknown"
    granted_trait: str | None = None
    preferred_roles: tuple[str, ...] = ()
    power_bonus: float = 6.0


@dataclass(frozen=True)
class QuestRewardSpec:
    reward_id: str
    name: str
    category: str  # "economy" | "tempo" | "emblem" | "equipment" | "recruit" | "team_size" | "modifier" | "unknown"
    early_score: float
    mid_score: float
    late_score: float
    low_hp_bonus: float = 0.0
    granted_item_id: str | None = None
    granted_troop_id: str | None = None
    granted_stars: int = 1
    granted_elixir: int = 0
    granted_team_cap: int = 0
    notes: str = ""


BOARD_MODIFIER_IDS: frozenset[str] = frozenset({"elixir_collector", "trait_dummy"})
BUILDING_MODIFIER_IDS: frozenset[str] = frozenset({"mortar", "x_bow", "tesla", "cannon", "inferno_tower", "the_echo", "tombstone"})


TROOPS: dict[str, TroopSpec] = {
    # Clan (5)
    "archer": TroopSpec("archer", "Archer", 2, "clan", "ranger", "back_carry", 10.4),
    "barbarian": TroopSpec("barbarian", "Barbarian", 2, "clan", "assassin", "flank_assassin", 10.2, quest_unlock=True),
    "valkyrie": TroopSpec("valkyrie", "Valkyrie", 3, "clan", "warrior", "front_bruiser", 14.8),
    "giant": TroopSpec("giant", "Giant", 4, "clan", "tank", "front_tank", 19.2),
    "archer_queen": TroopSpec("archer_queen", "Archer Queen", 5, "clan", "superstar", "back_carry", 26.5),
    # Noble (5)
    "knight": TroopSpec("knight", "Knight", 2, "noble", "tank", "front_tank", 10.3),
    "musketeer": TroopSpec("musketeer", "Musketeer", 3, "noble", "ranger", "back_carry", 14.4),
    "royal_giant": TroopSpec("royal_giant", "Royal Giant", 4, "noble", "superstar", "back_carry", 19.6, quest_unlock=True),
    "princess": TroopSpec("princess", "Princess", 4, "noble", "blaster", "back_carry", 19.8),
    "golden_knight": TroopSpec("golden_knight", "Golden Knight", 5, "noble", "warrior", "front_bruiser", 26.0),
    # Goblin (5)
    "stab_goblin": TroopSpec("stab_goblin", "Stab Goblin", 2, "goblin", "assassin", "flank_assassin", 10.2),
    "spear_goblin": TroopSpec("spear_goblin", "Spear Goblin", 2, "goblin", "blaster", "back_carry", 10.1),
    "dart_goblin": TroopSpec("dart_goblin", "Dart Goblin", 3, "goblin", "ranger", "back_carry", 14.6),
    "goblin_demolisher": TroopSpec("goblin_demolisher", "Goblin Demolisher", 3, "goblin", "warrior", "front_bruiser", 14.5, quest_unlock=True),
    "goblin_machine": TroopSpec("goblin_machine", "Goblin Machine", 4, "goblin", "superstar", "front_tank", 19.8),
    # Undead (5)
    "bomber": TroopSpec("bomber", "Bomber", 2, "undead", "blaster", "back_carry", 10.0),
    "giant_skeleton": TroopSpec("giant_skeleton", "Giant Skeleton", 3, "undead", "tank", "front_tank", 14.7, quest_unlock=True),
    "royal_ghost": TroopSpec("royal_ghost", "Royal Ghost", 3, "undead", "assassin", "flank_assassin", 14.9),
    "witch": TroopSpec("witch", "Witch", 4, "undead", "superstar", "back_carry", 19.7),
    "skeleton_king": TroopSpec("skeleton_king", "Skeleton King", 5, "undead", "warrior", "front_bruiser", 26.2),
    # Forest (4)
    "firecracker": TroopSpec("firecracker", "Firecracker", 2, "forest", "blaster", "back_carry", 10.3),
    "magic_archer": TroopSpec("magic_archer", "Magic Archer", 3, "forest", "ranger", "back_carry", 14.7),
    "bandit": TroopSpec("bandit", "Bandit", 4, "forest", "assassin", "flank_assassin", 19.4),
    "boss_bandit": TroopSpec("boss_bandit", "Boss Bandit", 5, "forest", "tank", "front_tank", 26.1),
    # Ace (5)
    "pekka": TroopSpec("pekka", "P.E.K.K.A", 3, "ace", "superstar", "front_bruiser", 15.0),
    "dark_prince": TroopSpec("dark_prince", "Dark Prince", 3, "ace", "warrior", "front_bruiser", 14.6),
    "executioner": TroopSpec("executioner", "Executioner", 3, "ace", "blaster", "back_carry", 14.9, quest_unlock=True),
    "mini_pekka": TroopSpec("mini_pekka", "Mini P.E.K.K.A", 4, "ace", "assassin", "flank_assassin", 19.6),
    "mega_knight": TroopSpec("mega_knight", "Mega Knight", 4, "ace", "tank", "front_tank", 20.0),
}


TRAITS: dict[str, TraitSpec] = {
    # Origins (6)
    "clan": TraitSpec("clan", "Clan", "origin", (2, 4, 6), (16.0, 42.0, 85.0), "none", 1.05, 1.15),
    "noble": TraitSpec("noble", "Noble", "origin", (2, 4, 6), (16.0, 42.0, 85.0), "adjacent_pair", 1.0, 1.15),
    "goblin": TraitSpec("goblin", "Goblin", "origin", (2, 4, 6), (16.0, 42.0, 85.0), "economy_early", 1.25, 0.9),
    "undead": TraitSpec("undead", "Undead", "origin", (2, 4, 6), (16.0, 42.0, 85.0), "none", 1.0, 1.15),
    "forest": TraitSpec("forest", "Forest", "origin", (2, 4, 6), (16.0, 42.0, 84.0), "none", 1.0, 1.1),
    "ace": TraitSpec("ace", "Ace", "origin", (2, 4, 6), (17.0, 44.0, 90.0), "captain", 1.05, 1.25),
    # Classes / role traits (6)
    "warrior": TraitSpec("warrior", "Warrior", "role", (2, 4, 6), (16.0, 42.0, 85.0), "none", 1.0, 1.1),
    "tank": TraitSpec("tank", "Tank", "role", (2, 4, 6), (16.0, 42.0, 85.0), "none", 1.1, 1.1),
    "ranger": TraitSpec("ranger", "Ranger", "role", (2, 4, 6), (16.0, 42.0, 84.0), "none", 1.0, 1.15),
    "superstar": TraitSpec("superstar", "Superstar", "role", (2, 4, 6), (16.0, 42.0, 85.0), "none", 1.0, 1.2),
    "assassin": TraitSpec("assassin", "Assassin", "role", (2, 4, 6), (16.0, 42.0, 85.0), "none", 1.05, 1.1),
    "blaster": TraitSpec("blaster", "Blaster", "role", (2, 4, 6), (16.0, 42.0, 85.0), "none", 1.0, 1.15),
}


ITEMS: dict[str, ItemSpec] = {
    # 13 Equipment items
    "lumberjacks_jar": ItemSpec(
        "lumberjacks_jar", "Lumberjack's Jar", "equipment", None, ("front_tank", "front_bruiser"), 7.0
    ),
    "maidens_shield": ItemSpec(
        "maidens_shield", "Maiden's Shield", "equipment", None, ("front_tank", "front_bruiser"), 7.5
    ),
    "princes_lance": ItemSpec(
        "princes_lance", "Prince's Lance", "equipment", None, ("front_bruiser", "front_tank"), 7.0
    ),
    "legendary_lance": ItemSpec(
        "legendary_lance", "Legendary Lance", "equipment", None, ("front_tank", "front_bruiser"), 9.5
    ),
    "valkyries_axe": ItemSpec(
        "valkyries_axe", "Valkyrie's Axe", "equipment", None, ("front_bruiser", "flank_assassin"), 7.0
    ),
    "pekkas_sword": ItemSpec(
        "pekkas_sword", "P.E.K.K.A's Sword", "equipment", None, ("front_bruiser", "flank_assassin"), 7.5
    ),
    "archer_queens_cape": ItemSpec(
        "archer_queens_cape", "Archer Queen's Cape", "equipment", None, ("back_carry",), 7.5
    ),
    "dagger": ItemSpec(
        "dagger", "Dagger", "equipment", None, ("front_bruiser", "flank_assassin"), 7.5
    ),
    "dragon_scale": ItemSpec(
        "dragon_scale", "Dragon Scale", "equipment", None, ("front_tank", "front_bruiser"), 7.5
    ),
    "battle_healers_blessing": ItemSpec(
        "battle_healers_blessing", "Battle Healer's Blessing", "equipment", None, ("front_tank", "front_bruiser"), 7.0
    ),
    "mage_wand": ItemSpec(
        "mage_wand", "Mage Wand", "equipment", None, ("back_carry",), 7.0
    ),
    "controllers_enchantment": ItemSpec(
        "controllers_enchantment", "Controller's Enchantment", "equipment", None, ("back_carry",), 7.0
    ),
    "fishermans_hook": ItemSpec(
        "fishermans_hook", "Fisherman's Hook", "equipment", None, ("front_tank", "front_bruiser"), 6.5
    ),
    "legendary_shield": ItemSpec(
        "legendary_shield", "Legendary Shield", "equipment", None, ("front_tank", "front_bruiser"), 9.0
    ),
    "legendary_axe": ItemSpec(
        "legendary_axe", "Legendary Axe", "equipment", None, ("front_bruiser", "flank_assassin"), 9.0
    ),
    # 12 Trait emblems
    "ace_emblem": ItemSpec("ace_emblem", "Ace Emblem", "emblem", "ace", (), 4.0),
    "clan_emblem": ItemSpec("clan_emblem", "Clan Emblem", "emblem", "clan", (), 4.0),
    "noble_emblem": ItemSpec("noble_emblem", "Noble Emblem", "emblem", "noble", (), 4.0),
    "goblin_emblem": ItemSpec("goblin_emblem", "Goblin Emblem", "emblem", "goblin", (), 4.0),
    "undead_emblem": ItemSpec("undead_emblem", "Undead Emblem", "emblem", "undead", (), 4.0),
    "forest_emblem": ItemSpec("forest_emblem", "Forest Emblem", "emblem", "forest", (), 4.0),
    "ranger_emblem": ItemSpec("ranger_emblem", "Ranger Emblem", "emblem", "ranger", (), 4.0),
    "tank_emblem": ItemSpec("tank_emblem", "Tank Emblem", "emblem", "tank", (), 4.0),
    "warrior_emblem": ItemSpec("warrior_emblem", "Warrior Emblem", "emblem", "warrior", (), 4.0),
    "superstar_emblem": ItemSpec("superstar_emblem", "Superstar Emblem", "emblem", "superstar", (), 4.0),
    "assassin_emblem": ItemSpec("assassin_emblem", "Assassin Emblem", "emblem", "assassin", (), 4.0),
    "blaster_emblem": ItemSpec("blaster_emblem", "Blaster Emblem", "emblem", "blaster", (), 4.0),
    # Safe fallback
    "unknown_item": ItemSpec("unknown_item", "Unknown Item", "unknown", None, (), 3.0),
}


QUEST_REWARDS: dict[str, QuestRewardSpec] = {
    "steady_income": QuestRewardSpec("steady_income", "Steady Income", "economy", 46.0, 28.0, 12.0, -25.0),
    "extra_elixir": QuestRewardSpec(
        "extra_elixir",
        "Extra Elixir",
        "tempo",
        30.0,
        30.0,
        28.0,
        30.0,
        granted_elixir=3,
        notes="Immediate bonus elixir",
    ),
    "random_recruit": QuestRewardSpec("random_recruit", "Random Recruit", "recruit", 26.0, 22.0, 18.0, 14.0),
    "hidden_recruit": QuestRewardSpec(
        "hidden_recruit", "Hidden Recruit", "recruit", 48.0, 50.0, 50.0, 14.0, granted_stars=3,
        notes="Random locked three-star troop, revealed after selection",
    ),
    "team_size": QuestRewardSpec(
        "team_size",
        "Team Size +1",
        "team_size",
        32.0,
        48.0,
        54.0,
        12.0,
        granted_team_cap=1,
        notes="Allied Advance / +1 Team Size",
    ),
    "merge_elixir": QuestRewardSpec("merge_elixir", "Merge Elixir", "economy", 34.0, 26.0, 14.0, -12.0),
    "merge_more": QuestRewardSpec(
        "merge_more",
        "Merge More",
        "economy",
        38.0,
        30.0,
        18.0,
        -12.0,
        notes="Bonus elixir economy on troop merges",
    ),
    "trait_dummy": QuestRewardSpec(
        "trait_dummy",
        "Trait Dummy",
        "modifier",
        34.0,
        42.0,
        44.0,
        10.0,
        notes="Spawns a Trait Dummy board modifier that does not consume team_cap",
    ),
    "legendary_lance": QuestRewardSpec(
        "legendary_lance",
        "Legendary Lance",
        "equipment",
        34.0,
        42.0,
        44.0,
        14.0,
        granted_item_id="legendary_lance",
        notes="Tier 3 quest equipment reward",
    ),
    "unknown_quest": QuestRewardSpec("unknown_quest", "Unknown Quest", "unknown", 10.0, 10.0, 10.0, 0.0),
}

# Register all emblems, equipment, and troop recruits (bare + 1★/2★/3★) into QUEST_REWARDS
for _item_id, _item in ITEMS.items():
    if _item_id in QUEST_REWARDS:
        continue
    if _item.kind == "emblem":
        QUEST_REWARDS[_item_id] = QuestRewardSpec(
            _item_id, _item.name, "emblem", 28.0, 34.0, 36.0, 6.0, granted_item_id=_item_id
        )
    elif _item.kind == "equipment":
        QUEST_REWARDS[_item_id] = QuestRewardSpec(
            _item_id, _item.name, "equipment", 26.0, 30.0, 30.0, 12.0, granted_item_id=_item_id
        )

for _troop_id, _troop in TROOPS.items():
    QUEST_REWARDS[_troop_id] = QuestRewardSpec(
        _troop_id,
        _troop.name,
        "recruit",
        28.0 + _troop.cost * 1.5,
        26.0 + _troop.cost * 1.5,
        24.0 + _troop.cost * 1.5,
        12.0,
        granted_troop_id=_troop_id,
        granted_stars=1,
    )
    QUEST_REWARDS[f"{_troop_id}_1star"] = QuestRewardSpec(
        f"{_troop_id}_1star",
        f"{_troop.name} (1-Star)",
        "recruit",
        28.0 + _troop.cost * 1.5,
        26.0 + _troop.cost * 1.5,
        24.0 + _troop.cost * 1.5,
        12.0,
        granted_troop_id=_troop_id,
        granted_stars=1,
    )
    QUEST_REWARDS[f"{_troop_id}_2star"] = QuestRewardSpec(
        f"{_troop_id}_2star",
        f"{_troop.name} (2-Star)",
        "recruit",
        42.0 + _troop.cost * 2.5,
        44.0 + _troop.cost * 2.5,
        42.0 + _troop.cost * 2.5,
        18.0,
        granted_troop_id=_troop_id,
        granted_stars=2,
    )
    QUEST_REWARDS[f"{_troop_id}_3star"] = QuestRewardSpec(
        f"{_troop_id}_3star",
        f"{_troop.name} (3-Star)",
        "recruit",
        62.0 + _troop.cost * 4.0,
        68.0 + _troop.cost * 4.0,
        72.0 + _troop.cost * 4.0,
        24.0,
        granted_troop_id=_troop_id,
        granted_stars=3,
    )


def _normalize_id(raw_id: str | None) -> str:
    if not raw_id or not isinstance(raw_id, str):
        return ""
    return raw_id.strip().lower().replace("-", "_").replace(" ", "_")


def max_plausible_stars(round_number: int | None) -> int:
    """Highest star level a unit really reaches by this round.

    Frame-labelled enemy boards and our own boards (Dec 2026): R1 at most 2*, R2-R4 at most 3*
    (a 4* at R4 is under 1%), 4* from R5. Scout reads above that were misread badges (a purple
    sprite over a bronze 1* badge reads as 4*)."""
    r = int(round_number or 0)
    if r <= 0:
        return 4
    return 2 if r <= 1 else 3 if r <= 4 else 4


def plausible_stars(stars: int | None, round_number: int | None) -> int | None:
    """Scout star reading, with readings above ``max_plausible_stars`` replaced by 2*
    (the commonest true level behind them in the labelled boards)."""
    if stars is None:
        return None
    cap = max_plausible_stars(round_number)
    return int(stars) if int(stars) <= cap else min(cap, 2)


def is_board_modifier(troop_id: str | None) -> bool:
    """Return True if troop_id refers to a non-unit board modifier (e.g. Elixir Collector, Trait Dummy, Buildings)."""
    return _normalize_id(troop_id) in (BOARD_MODIFIER_IDS | BUILDING_MODIFIER_IDS)


def get_troop(troop_id: str | None, *, fallback_cost: int | None = None) -> TroopSpec:
    """Safely look up a troop by ID, returning a neutral fallback on unknown/missing IDs."""
    norm = _normalize_id(troop_id)
    if norm in TROOPS:
        return TROOPS[norm]
    safe_cost = max(2, min(5, int(fallback_cost))) if fallback_cost is not None else 2
    return TroopSpec(
        troop_id="unknown",
        name="Unknown Troop",
        cost=safe_cost,
        origin="unknown",
        role_trait="unknown",
        position_role="flex",
        base_power=7.0 + safe_cost * 2.0,
        quest_unlock=False,
    )


def get_trait(trait_id: str | None) -> TraitSpec | None:
    """Safely look up a trait by ID, returning None if unknown or missing."""
    norm = _normalize_id(trait_id)
    return TRAITS.get(norm)


def get_item(item_id: str | None) -> ItemSpec:
    """Safely look up an item or emblem, falling back to ITEMS['unknown_item']."""
    norm = _normalize_id(item_id)
    if norm in ITEMS:
        return ITEMS[norm]
    return ITEMS["unknown_item"]


_QUEST_STAR_SUFFIX_RE = re.compile(r"^([a-z0-9_]+?)_([123])_?star$")
_QUEST_LABEL_STAR_RE = re.compile(
    r"(?:^|[^0-9])([123])(?:\s*[-_]?\s*star\b|\s*★)",
    re.IGNORECASE,
)


def get_quest_reward(
    reward_id: str | None,
    *,
    raw_label: str = "",
    stars: int | None = None,
) -> QuestRewardSpec:
    """Safely look up a quest reward, supporting bare/star-tiered recruits and raw_label star hints."""
    norm = _normalize_id(reward_id)
    if not norm:
        return QUEST_REWARDS["unknown_quest"]

    m_suffix = _QUEST_STAR_SUFFIX_RE.match(norm)
    if m_suffix and m_suffix.group(1) in TROOPS:
        troop_id = m_suffix.group(1)
        id_stars = int(m_suffix.group(2))
        target_stars = max(1, min(3, int(stars))) if stars is not None else id_stars
        return QUEST_REWARDS[f"{troop_id}_{target_stars}star"]

    if norm in TROOPS:
        if stars is not None:
            target_stars = max(1, min(3, int(stars)))
            return QUEST_REWARDS[f"{norm}_{target_stars}star"]
        if raw_label:
            m_lbl = _QUEST_LABEL_STAR_RE.search(raw_label)
            if m_lbl:
                target_stars = int(m_lbl.group(1))
                return QUEST_REWARDS[f"{norm}_{target_stars}star"]
        return QUEST_REWARDS[norm]

    if norm in QUEST_REWARDS:
        return QUEST_REWARDS[norm]

    if norm in ITEMS:
        item = ITEMS[norm]
        if item.kind == "emblem":
            return QuestRewardSpec(norm, item.name, "emblem", 28.0, 34.0, 36.0, 6.0, granted_item_id=norm)
        if item.kind == "equipment":
            return QuestRewardSpec(norm, item.name, "equipment", 26.0, 30.0, 30.0, 12.0, granted_item_id=norm)

    return QUEST_REWARDS["unknown_quest"]


def sell_refund(troop_id: str | None, stars: int | None) -> int:
    """Return Merge Tactics elixir refund: max(1, cost * 2**(stars - 1) - 1) for stars 1..4."""
    if stars is None:
        clamped_stars = 1
    else:
        stars_int = int(stars)
        if stars_int <= 0:
            return 0
        clamped_stars = min(4, stars_int)
    cost = get_troop(troop_id).cost
    return max(1, cost * (2 ** (clamped_stars - 1)) - 1)
