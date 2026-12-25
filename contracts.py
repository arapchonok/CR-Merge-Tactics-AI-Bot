"""Shared data contracts for the Merge Tactics bot.

IMPORTANT FOR PARALLEL AGENTS:
Do NOT rename or break existing fields in this file. All modules (`mt_layout`,
`mt_vision`, `mt_data`, `mt_brain`, `mt_state`, `mt_bot`) communicate strictly
through these types.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum

# Normalized [x, y] point and [left, top, width, height] rectangle in client coordinates (0.0..1.0).
NormPoint = tuple[float, float]
NormRect = tuple[float, float, float, float]

BENCH_SIZE = 5
SHOP_SIZE = 3
OPPONENT_BAR_SIZE = 4
SHARED_POOL_COPIES = 8
GRID_ROWS = 4  # row 0 = frontline (closest to river/enemy), row 3 = backline (closest to our bench)
GRID_COLS = 5  # col 0 = leftmost hex, col 4 = rightmost hex

ARENA_MODIFIER_IDS: frozenset[str] = frozenset({
    "merge_training",
    "trait_training",
    "equipment_training",
    "trade_training",
    "building_training",
    "tile_training",
    "last_stand",
    "pandoras_bench",
    "first_free",
    "orb_galore",
    "monster_drink",
    "smart_trade",
    "trait_dummy",
    "trait_gift",
    "first_choice",
    "youre_mine",
    "cursed_tile",
    "mystery_shop",
    "echo_bench",
    "invisibility_tile",
})
SPECIAL_TILE_TYPES: frozenset[str] = frozenset({"jump", "cursed", "invisibility"})
TILE_ARENAS: frozenset[str] = frozenset({"tile_training", "cursed_tile", "invisibility_tile"})


class ScreenMode(StrEnum):
    DEPLOY = "deploy"
    BATTLE = "battle"
    QUEST_CHOICE = "quest_choice"
    UNIT_POPUP = "unit_popup"
    SCOUTING = "scouting"
    UNKNOWN = "unknown"


class ActionKind(StrEnum):
    WAIT = "wait"
    CLOSE_DAMAGE_PANEL = "close_damage_panel"
    RETURN_FROM_SCOUT = "return_from_scout"
    SCOUT_OPPONENT = "scout_opponent"
    CLOSE_UNIT_POPUP = "close_unit_popup"
    CLAIM_QUEST_REWARD = "claim_quest_reward"
    CHOOSE_QUEST = "choose_quest"
    BUY_SHOP = "buy_shop"
    SELL_BENCH = "sell_bench"
    BENCH_TO_BOARD = "bench_to_board"
    BOARD_TO_BENCH = "board_to_bench"
    MOVE_ON_BOARD = "move_on_board"
    EQUIP_ITEM = "equip_item"
    UNEQUIP_ITEM = "unequip_item"
    COLLECT_ORB = "collect_orb"


@dataclass(frozen=True, order=True)
class HexCoord:
    """Coordinates on our 4x5 half of the hex battlefield.

    row: 0..3 where 0 is frontline (closest to enemy) and 3 is backline (closest to bench).
    col: 0..4 from left to right.
    """

    row: int
    col: int

    def __post_init__(self) -> None:
        if not (0 <= self.row < GRID_ROWS and 0 <= self.col < GRID_COLS):
            raise ValueError(f"HexCoord out of 4x5 bounds: ({self.row}, {self.col})")


@dataclass(frozen=True)
class ShopOffer:
    slot: int
    troop_id: str | None = None
    cost: int | None = None
    affordable: bool = False
    has_upgrade_arrow: bool = False
    confidence: float = 0.0


@dataclass(frozen=True)
class QuestOption:
    index: int  # 0 = upper card, 1 = lower card
    reward_id: str | None = None
    raw_label: str = ""
    confidence: float = 0.0


@dataclass(frozen=True)
class SlotReading:
    occupied: bool = False
    stars: int | None = None  # 1..4 when visible
    troop_id: str | None = None
    has_item: bool = False
    item_id: str | None = None
    card_level: int | None = field(default=None, compare=False)

@dataclass(frozen=True)
class OpponentSlotReading:
    slot: int  # 0..3 in top player bar
    is_self: bool = False
    is_next_opponent: bool = False  # pink/magenta highlight in top bar
    alive: bool = True
    hp: int | None = None
    popup_trait_id: str | None = None
    popup_troop_id: str | None = None
    popup_stars: int | None = None
    ruler: str | None = None
    # Hex of the nameplate (mt_vision.nameplate_signature): the panel re-sorts by HP every
    # round, so a slot index is not a player's identity across rounds.
    name_sig: str | None = None

@dataclass(frozen=True)
class ArenaOrb:
    color: str  # "green" | "blue" | "purple"
    center: NormPoint
    radius_px: float = 0.0


def _empty_shop() -> tuple[ShopOffer, ShopOffer, ShopOffer]:
    return (ShopOffer(0), ShopOffer(1), ShopOffer(2))


def _empty_bench_readings() -> tuple[SlotReading, ...]:
    return tuple(SlotReading() for _ in range(BENCH_SIZE))


@dataclass(frozen=True)
class ScreenObservation:
    mode: ScreenMode = ScreenMode.UNKNOWN
    round_number: int | None = None
    time_left: int | None = None
    elixir: int | None = None
    player_hp: int | None = None
    team_deployed: int | None = None
    team_cap: int | None = None
    damage_panel_open: bool = False
    scouting_back_visible: bool = False
    unit_popup_open: bool = False
    shop: tuple[ShopOffer, ShopOffer, ShopOffer] = field(default_factory=_empty_shop)
    inventory_item_id: str | None = None
    has_inventory_item: bool = False
    bench_slots: tuple[SlotReading, ...] = field(default_factory=_empty_bench_readings)
    board_slots: dict[HexCoord, SlotReading] = field(default_factory=dict)
    quest_options: tuple[QuestOption, QuestOption] | None = None
    quest_fading_in: bool = False
    quest_claim_ready: bool = False
    opponents: tuple[OpponentSlotReading, ...] = ()
    scouted_active_traits: tuple[str, ...] = ()
    scouted_board_slots: dict[HexCoord, SlotReading] = field(default_factory=dict)
    arena_orbs: tuple[ArenaOrb, ...] = ()
    arena_modifier: str | None = None
    special_tiles: dict[HexCoord, str] = field(default_factory=dict)
    scouted_bench_count: int | None = None
    scouted_special_tiles: dict[HexCoord, str] = field(default_factory=dict)
    bench_full_banner: bool = False
    active_trait_counts: dict[str, int] = field(default_factory=dict)
    scouted_opponent_slot: int | None = None
    scout_age: float | None = None
    battle_result: str | None = None
    eliminated: bool = False

@dataclass
class OwnedUnit:
    troop_id: str
    stars: int = 1
    item_id: str | None = None
    pool_copies: int | None = field(default=None, compare=False)

@dataclass
class MatchShadowState:
    ruler: str = "royale_king"
    round_number: int = 1
    player_hp: int = 10
    team_cap: int = 2
    bench: list[OwnedUnit | None] = field(default_factory=lambda: [None] * BENCH_SIZE)
    board: dict[HexCoord, OwnedUnit] = field(default_factory=dict)
    inventory_item_id: str | None = None
    unlocked_quest_troops: set[str] = field(default_factory=set)
    chosen_quests: list[str] = field(default_factory=list)
    merge_elixir_charges: int = 0
    steady_income_rounds: int = 0
    opponent_pool_taken: dict[str, int] = field(default_factory=dict)
    card_levels: dict[str, int] = field(default_factory=dict)
    opponent_traits_seen: dict[int, set[str]] = field(default_factory=dict)
    lobby_has_assassins: bool = False
    next_opponent_has_assassins: bool = False
    last_scouted_round: int = 0
    scouted_slots_this_round: set[int] = field(default_factory=set)
    arena_modifier: str | None = None
    special_tiles: dict[HexCoord, str] = field(default_factory=dict)
    first_free_available: bool = False
    first_choice_available: bool = False
    opponent_bench_counts: dict[int, int] = field(default_factory=dict)
    active_trait_counts: dict[str, int] = field(default_factory=dict)
    dummy_traits: tuple[str, ...] = ()
    fast_wins: int = 0
    matchup_slot: int | None = None
    matchup_round: int | None = None
    next_opponent_known: bool = False

    def validated_team(self, obs: ScreenObservation) -> ScreenObservation:
        """Validate HUD readings for both the tracker and the decision engine."""
        # A clipped opening HP digit (10 -> 3) can persist through the
        # reward overlay and trigger a false restart when 10 reappears.
        # Defer implausibly large R1 damage until the next deployment.
        if (self.round_number == 1 and self.player_hp == 10
                and (obs.round_number == 1 or self.team_cap == 2)
                and obs.round_number in (None, 1) and obs.team_cap in (None, 2)
                and obs.mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE, ScreenMode.QUEST_CHOICE)
                and obs.player_hp is not None and obs.player_hp <= 5):
            return replace(obs, player_hp=None)
        # A true restart has already reset the tracker. Do not feed a
        # rejected R1 reading back to the planner during the same match.
        if (obs.round_number == 1 and 2 <= self.round_number <= 10
                and obs.mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE)):
            obs = replace(obs, round_number=self.round_number)
        if obs.mode != ScreenMode.DEPLOY or obs.team_cap is None:
            return obs
        rnd = obs.round_number or self.round_number
        if rnd <= 1:
            return obs
        base = min(6, rnd + 1) - int(self.ruler == "battle_machine")
        floor = min(self.team_cap, base + int("team_size" in self.chosen_quests))
        if self.ruler == "dagger_duchess" and "team_size" in self.chosen_quests:
            # Use only accepted rounds for the lower bound. R4 +1 is 6, R5 +1 is 7.
            confirmed = min(6, self.round_number + 1) + 1
            if obs.team_cap < confirmed or obs.team_cap > 7:
                return replace(obs, team_cap=min(7, max(self.team_cap, confirmed)), team_deployed=None)
        if obs.team_cap < floor:
            return replace(obs, team_cap=self.team_cap, team_deployed=None)
        return obs


@dataclass(frozen=True)
class BotAction:
    kind: ActionKind
    reason: str = ""
    shop_slot: int | None = None
    bench_slot: int | None = None
    source_hex: HexCoord | None = None
    target_hex: HexCoord | None = None
    quest_index: int | None = None
    opponent_slot: int | None = None
    target_point: NormPoint | None = None
    expected_troop: str | None = field(default=None, compare=False)
    expected_stars: int | None = field(default=None, compare=False)
