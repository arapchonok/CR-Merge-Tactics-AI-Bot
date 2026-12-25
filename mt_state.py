"""Shadow state engine for Clash Royale — Merge Tactics (Season 12)."""

from __future__ import annotations

import re
import sys
from collections import Counter
from dataclasses import dataclass, replace
from typing import Collection

from contracts import (
    BENCH_SIZE,
    GRID_COLS,
    GRID_ROWS,
    OPPONENT_BAR_SIZE,
    SHARED_POOL_COPIES,
    SHOP_SIZE,
    ActionKind,
    BotAction,
    HexCoord,
    MatchShadowState,
    OwnedUnit,
    QuestOption,
    ScreenMode,
    ScreenObservation,
    ShopOffer,
    TILE_ARENAS,
    SlotReading,
)
from mt_actions import is_board_sale

KNOWN_TROOP_IDS: frozenset[str] = frozenset(
    {
        # Clan
        "archer",
        "barbarian",
        "valkyrie",
        "giant",
        "archer_queen",
        # Noble
        "knight",
        "musketeer",
        "royal_giant",
        "princess",
        "golden_knight",
        # Goblin
        "stab_goblin",
        "spear_goblin",
        "dart_goblin",
        "goblin_demolisher",
        "goblin_machine",
        # Undead
        "bomber",
        "giant_skeleton",
        "royal_ghost",
        "witch",
        "skeleton_king",
        # Forest
        "firecracker",
        "magic_archer",
        "bandit",
        "boss_bandit",
        # Ace
        "pekka",
        "dark_prince",
        "executioner",
        "mini_pekka",
        "mega_knight",
    }
)

_TROOP_COSTS: dict[str, int] = {
    # Clan
    "archer": 2,
    "barbarian": 2,
    "valkyrie": 3,
    "giant": 4,
    "archer_queen": 5,
    # Noble
    "knight": 2,
    "musketeer": 3,
    "royal_giant": 4,
    "princess": 4,
    "golden_knight": 5,
    # Goblin
    "stab_goblin": 2,
    "spear_goblin": 2,
    "dart_goblin": 3,
    "goblin_demolisher": 3,
    "goblin_machine": 4,
    # Undead
    "bomber": 2,
    "giant_skeleton": 3,
    "royal_ghost": 3,
    "witch": 4,
    "skeleton_king": 5,
    # Forest
    "firecracker": 2,
    "magic_archer": 3,
    "bandit": 4,
    "boss_bandit": 5,
    # Ace
    "pekka": 3,
    "dark_prince": 3,
    "executioner": 3,
    "mini_pekka": 4,
    "mega_knight": 4,
}

ASSASSIN_TROOP_IDS: frozenset[str] = frozenset(
    {
        "bandit",
        "stab_goblin",
        "royal_ghost",
        "mini_pekka",
        "barbarian",
    }
)

QUEST_UNLOCK_TROOP_IDS: frozenset[str] = frozenset(
    {
        "barbarian",
        "royal_giant",
        "goblin_demolisher",
        "giant_skeleton",
        "executioner",
    }
)

KNOWN_ITEM_IDS: frozenset[str] = frozenset(
    {
        # Equipment (13)
        "lumberjacks_jar",
        "maidens_shield",
        "princes_lance",
        "legendary_lance",
        "valkyries_axe",
        "pekkas_sword",
        "archer_queens_cape",
        "dagger",
        "legendary_shield",
        "legendary_axe",
        "dragon_scale",
        "battle_healers_blessing",
        "mage_wand",
        "controllers_enchantment",
        "fishermans_hook",
        # Emblems (12)
        "ace_emblem",
        "clan_emblem",
        "noble_emblem",
        "goblin_emblem",
        "undead_emblem",
        "forest_emblem",
        "ranger_emblem",
        "tank_emblem",
        "warrior_emblem",
        "superstar_emblem",
        "assassin_emblem",
        "blaster_emblem",
    }
)

BOARD_MODIFIER_IDS: frozenset[str] = frozenset(
    {
        "elixir_collector",
        "trait_dummy",
    }
)

_BUILDING_MODIFIER_IDS: frozenset[str] = frozenset(
    {
        "mortar",
        "x_bow",
        "xbow",
        "tesla",
        "cannon",
        "inferno_tower",
        "bomb_tower",
    }
)

NON_CAP_BUILDINGS: frozenset[str] = BOARD_MODIFIER_IDS | _BUILDING_MODIFIER_IDS

_FRONT_ROLE_TROOP_IDS: frozenset[str] = frozenset(
    {
        "valkyrie",
        "giant",
        "knight",
        "golden_knight",
        "goblin_demolisher",
        "goblin_machine",
        "giant_skeleton",
        "skeleton_king",
        "boss_bandit",
        "pekka",
        "dark_prince",
        "mega_knight",
    }
)

_BACK_ROLE_TROOP_IDS: frozenset[str] = frozenset(
    {
        "archer",
        "archer_queen",
        "musketeer",
        "royal_giant",
        "princess",
        "spear_goblin",
        "dart_goblin",
        "bomber",
        "witch",
        "firecracker",
        "magic_archer",
        "executioner",
    }
)

MACRO_QUEST_REWARDS: frozenset[str] = frozenset(
    {
        "steady_income",
        "extra_elixir",
        "random_recruit",
        "hidden_recruit",
        "team_size",
        "merge_elixir",
        "merge_more",
        "legendary_lance",
        "legendary_shield",
        "legendary_axe",
    }
)

_NON_TROOP_IDS: frozenset[str] = frozenset({"unknown", "unknown_item", "unknown_quest"})
SPECIAL_TILE_TYPES: frozenset[str] = frozenset({"jump", "cursed", "invisibility"})
HP_DROP_READS = 2  # agreeing reads before our HP is lowered
HP_RISE_READS = 3  # agreeing DEPLOY reads before a latched low HP is corrected upwards
_ACTIVE_HP_MODES: tuple[ScreenMode, ...] = (
    ScreenMode.DEPLOY,
    ScreenMode.BATTLE,
    ScreenMode.QUEST_CHOICE,
    ScreenMode.UNIT_POPUP,
)

_ALL_HEXES: tuple[HexCoord, ...] = tuple(
    HexCoord(row, col) for row in range(GRID_ROWS) for col in range(GRID_COLS)
)


def _norm_token(raw: str | None) -> str:
    if not raw or not isinstance(raw, str):
        return ""
    return raw.strip().lower().replace("-", "_").replace(" ", "_")


def validated_inventory(state: MatchShadowState, obs: ScreenObservation) -> ScreenObservation:
    """Keep a known quest reward if its icon resembles an already equipped Duchess dagger."""
    reward = state.inventory_item_id
    if (obs.inventory_item_id == "dagger" and state.ruler == "dagger_duchess"
            and reward and reward != "dagger" and reward in state.chosen_quests
            and any(u.item_id == "dagger" for u in state.board.values())):
        # recordings: the axe was repeatedly classified as a second dagger.
        # An actual second dagger from a quest sets inventory_item_id to dagger.
        return replace(obs, inventory_item_id=reward)
    return obs


def _get_mt_data():
    """Return already-imported mt_data module without triggering an eager import."""
    return sys.modules.get("mt_data")


def _get_board_modifier_ids() -> frozenset[str]:
    base = NON_CAP_BUILDINGS
    mod = _get_mt_data()
    if mod is not None:
        ext = getattr(mod, "BOARD_MODIFIER_IDS", None)
        ext_b = getattr(mod, "BUILDING_MODIFIER_IDS", None)
        if ext:
            base = base | frozenset(ext)
        if ext_b:
            base = base | frozenset(ext_b)
    return base


def _get_troop_role(troop_id: str | None) -> str:
    norm = _norm_token(troop_id)
    if not norm or norm in _NON_TROOP_IDS:
        return "unknown"
    mod = _get_mt_data()
    if mod is not None:
        troops = getattr(mod, "TROOPS", None)
        if isinstance(troops, dict) and norm in troops:
            role = getattr(troops[norm], "position_role", None)
            if isinstance(role, str):
                return role
    if norm in _FRONT_ROLE_TROOP_IDS:
        return "front_tank"
    if norm in _BACK_ROLE_TROOP_IDS:
        return "back_carry"
    if norm in ASSASSIN_TROOP_IDS:
        return "flank_assassin"
    return "unknown"


def _get_known_troop_ids() -> frozenset[str]:
    mod = _get_mt_data()
    if mod is not None:
        troops = getattr(mod, "TROOPS", None)
        if isinstance(troops, dict) and troops:
            return KNOWN_TROOP_IDS | frozenset(troops.keys())
    return KNOWN_TROOP_IDS


def _get_troop_cost(troop_id: str | None) -> int:
    norm = _norm_token(troop_id)
    mod = _get_mt_data()
    if mod is not None:
        troops = getattr(mod, "TROOPS", None)
        if isinstance(troops, dict) and norm in troops:
            cost = getattr(troops[norm], "cost", None)
            if isinstance(cost, int):
                return cost
    return _TROOP_COSTS.get(norm, 2)


def _is_modifier_or_unknown(troop_id: str | None) -> bool:
    if not troop_id:
        return True
    return troop_id in _NON_TROOP_IDS or troop_id in _get_board_modifier_ids()


def _is_known_troop(troop_id: str | None) -> bool:
    return bool(troop_id) and not _is_modifier_or_unknown(troop_id)


_RECRUIT_STAR_SUFFIX_RE = re.compile(r"^(.+?)_([1234])_?star$")
_LABEL_STAR_RE = re.compile(
    r"(?:^|[^0-9])([1234])(?:\s*[-_]?\s*star\b|\s*★)",
    re.IGNORECASE,
)


def _parse_recruit_quest_id(norm_id: str, raw_label: str = "") -> tuple[str, int] | None:
    troops = _get_known_troop_ids()
    if norm_id in troops:
        if raw_label:
            m_lbl = _LABEL_STAR_RE.search(raw_label)
            if m_lbl:
                return (norm_id, int(m_lbl.group(1)))
        return (norm_id, 1)
    m = _RECRUIT_STAR_SUFFIX_RE.match(norm_id)
    if m:
        base = m.group(1)
        if base in troops:
            return (base, int(m.group(2)))
    return None


def _merge_origin(primary: OwnedUnit, secondary: OwnedUnit) -> None:
    def backed(u):
        return u.pool_copies if u.pool_copies is not None else _stars_to_copies(u.stars)
    primary.pool_copies = backed(primary) + backed(secondary)


def _pick_merged_item(primary: OwnedUnit, secondary: OwnedUnit) -> str | None:
    if primary.item_id and (primary.item_id != "unknown_item" or not secondary.item_id):
        return primary.item_id
    return secondary.item_id


def _stars_to_copies(stars: int | None) -> int:
    clamped = stars if (stars is not None and 1 <= stars <= 4) else 1
    return 1 << (clamped - 1)


_VISION_HIGH_STAR_UPGRADE_STREAK = 3
_VISION_STAR_DOWNGRADE_STREAK = 6
# Deploy frames in a row that show one other unit, name and stars, in a remembered slot or hex.
_CONTRADICTION_STREAK = 12
# The same for units that stand in each other's places: no name is missing, so little can be misread.
_EXCHANGE_STREAK = 3
# Frames in which the unit from a face-down card may show up (about two seconds).
HIDDEN_BUY_FRAMES = 15


def _record_vision_confirmed_stars(unit: OwnedUnit, stars: int) -> None:
    if not (1 <= stars <= 4):
        return
    prev = getattr(unit, "vision_confirmed_stars", None)
    if isinstance(prev, int) and 1 <= prev <= 4:
        unit.vision_confirmed_stars = max(prev, stars)  # type: ignore[attr-defined]
    else:
        unit.vision_confirmed_stars = stars  # type: ignore[attr-defined]
    unit.vision_contradicted_stars = None  # type: ignore[attr-defined]


def _reset_vision_confirmed_stars(unit: OwnedUnit, stars: int) -> None:
    if 1 <= stars <= 4:
        unit.vision_confirmed_stars = stars  # type: ignore[attr-defined]
    else:
        unit.vision_confirmed_stars = None  # type: ignore[attr-defined]
    unit.vision_contradicted_stars = None  # type: ignore[attr-defined]


def _record_vision_contradicted_stars(unit: OwnedUnit, stars: int) -> None:
    if unit.stars < 3 or not (1 <= stars < unit.stars):
        return
    prev_confirmed = getattr(unit, "vision_confirmed_stars", None)
    if isinstance(prev_confirmed, int) and prev_confirmed >= unit.stars:
        return
    unit.vision_contradicted_stars = stars  # type: ignore[attr-defined]


def _clear_vision_contradiction(unit: OwnedUnit) -> None:
    if hasattr(unit, "vision_contradicted_stars"):
        unit.vision_contradicted_stars = None  # type: ignore[attr-defined]


def _clear_vision_star_tracking(unit: OwnedUnit) -> None:
    if hasattr(unit, "vision_confirmed_stars"):
        unit.vision_confirmed_stars = None  # type: ignore[attr-defined]
    if hasattr(unit, "vision_contradicted_stars"):
        unit.vision_contradicted_stars = None  # type: ignore[attr-defined]


def _copy_vision_star_tracking(src: OwnedUnit, dst: OwnedUnit) -> None:
    confirmed = getattr(src, "vision_confirmed_stars", None)
    if isinstance(confirmed, int) and 1 <= confirmed <= 4:
        dst.vision_confirmed_stars = min(confirmed, dst.stars)  # type: ignore[attr-defined]
    contradicted = getattr(src, "vision_contradicted_stars", None)
    if isinstance(contradicted, int) and 1 <= contradicted < dst.stars:
        dst.vision_contradicted_stars = contradicted  # type: ignore[attr-defined]


@dataclass(frozen=True)
class _PendingBoardMove:
    """Optimistic move to an empty hex or bench slot; never undo a newer occupant."""
    source: HexCoord
    target: HexCoord | int
    original: OwnedUnit
    moved: OwnedUnit
    buy_locked: bool
    confirmed: bool


@dataclass
class _BoardSwap:
    """One reversible occupied swap. Unit references are scoped to this gesture."""
    round_number: int
    source: HexCoord
    target: HexCoord
    first: OwnedUnit
    second: OwnedUnit
    was_locked: tuple[bool, bool]
    was_confirmed: tuple[bool, bool]
    withheld: bool = False
    conflicts: int = 0


@dataclass
class _BenchSwap:
    """Track only an exchange of two occupied, distinguishable endpoints."""
    round_number: int
    coord: HexCoord
    slot: int
    on_board: OwnedUnit
    benched: OwnedUnit
    board_item: str | None
    locked: tuple[bool, bool]
    confirmed: bool
    from_board: bool
    withheld: bool = False
    conflicts: int = 0


def _transferred_copies(
    transfer: tuple[OwnedUnit, bool] | None, troop_id: str, stars: int
) -> int | None:
    if transfer is None:
        return None
    unit, _ = transfer
    if unit.troop_id == troop_id and unit.stars == stars:
        return unit.pool_copies
    return None


class ShadowStateTracker:
    """Maintains an in-memory model of the match state with debounced vision sync."""

    state: MatchShadowState

    def __init__(self, ruler: str = "royale_king") -> None:
        self.match_generation: int = -1
        self._configured_ruler: str = ruler
        self.reset(ruler=ruler)

    def set_ruler(self, ruler: str, *, auto_detected: bool = False) -> None:
        norm_r = _norm_token(ruler) or "royale_king"
        if not auto_detected:
            self._configured_ruler = norm_r
            self._ruler_was_auto_detected = False
        else:
            self._ruler_was_auto_detected = True
        self.state.ruler = norm_r

    def reset(self, ruler: str | None = None) -> MatchShadowState:
        self.match_generation = getattr(self, "match_generation", -1) + 1
        self._new_match_streak: int = 0
        use_ruler = (
            ruler
            if ruler is not None
            else getattr(self, "_configured_ruler", "royale_king")
        )
        self._ruler_was_auto_detected: bool = False
        self.state = MatchShadowState(ruler=use_ruler)
        self._level_reads: dict[str, Counter] = {}
        self.state.merges_this_round = 0  # type: ignore[attr-defined]
        self.state.total_merges_this_match = 0  # type: ignore[attr-defined]
        self.state.empress_bonus_elixir_this_round = 0  # type: ignore[attr-defined]
        self._last_dagger_carrier: str | None = None
        self._seen_team_cap = False
        self._seen_round_obs: bool = False
        self._max_confirmed_round: int = 1
        self._pending_round_spike: int | None = None
        self._round_spike_streak: int = 0
        self._pending_player_hp: int | None = None
        self._player_hp_drop_streak: int = 0
        self._hp_anchored = False  # Large initial drops also need confirmation.
        self._pending_player_hp_up: int | None = None
        self._player_hp_up_streak: int = 0
        self._inventory_clear_streak = 0
        self._board_all_empty_streak = 0
        self._board_modifiers: dict[HexCoord, OwnedUnit] = {}
        self.state.board_modifiers = self._board_modifiers  # type: ignore[attr-defined]
        self._confirmed_troop_hexes: set[HexCoord] = set()
        self._confirmed_quest_unlocks: set[str] = set()
        self._immovable_hex_attempts: dict[HexCoord, int] = {}
        self._immovable_board_hexes: set[HexCoord] = set()
        self._pending_board_move: _PendingBoardMove | None = None
        self._board_swap: _BoardSwap | None = None
        self._bench_swap: _BenchSwap | None = None
        self._exchange_seen: tuple[dict, int] = ({}, 0)
        self._excess_board_streak: int = 0
        self._bench_full_banner_streak: int = 0
        self._pending_trait_dummy: int = 0
        self._modifier_pending: str | None = None
        self._modifier_streak: int = 0
        self._first_free_consumed_round: int | None = None
        self._first_choice_consumed_round: int | None = None
        self._special_tiles_empty_streak: int = 0

        # Passive quest tracking across QUEST_CHOICE -> DEPLOY/BATTLE transition
        self._pending_quest_options: list[QuestOption] | None = None
        self._confirmed_duchess_rewards = 0
        self._pre_quest_had_item: bool = False
        self._pre_quest_item_id: str | None = None
        self._pre_quest_team_cap: int = 2
        self._pre_quest_round: int = 1
        self._pre_quest_bench_occ: int = 0
        self._post_quest_deploy_frames: int = 0

        # Passive shop-purchase inference & unit transfer tracking
        self._last_shop_offers: tuple[ShopOffer, ...] | None = None
        self._last_elixir: int | None = None
        self._last_shop_round: int | None = None
        self._active_buy_since_reconcile: bool = False
        self._battle_merge_pending = False
        self._pending_inferred_purchase: tuple[str, int] | None = None
        # Mystery Shop: (bench slot that holds the nameless unit, frames left, name seen last, times seen).
        self._hidden_buy: tuple[int | None, int, str, int] | None = None
        self._pending_arrow_buy: tuple[str, int | None, int] | None = None
        self._recently_cleared_inventory_item: tuple[str, int] | None = None
        self._queued_inventory_items: list[str] = []
        self._dummy_traits_pending: tuple[str, ...] | None = None
        self._dummy_traits_streak: int = 0
        self._recently_vacated_bench: list[list[object]] = []
        self._recently_vacated_board: list[list[object]] = []
        self._was_unit_popup_open: bool = False
        self._bench_buy_locked: list[bool] = [False] * BENCH_SIZE
        self._bench_item_from_board: list[bool] = [False] * BENCH_SIZE
        self._board_buy_locked: set[HexCoord] = set()

        # Opponent pool & threat tracking
        self._opponent_holdings: dict[int, dict[str, int]] = {}
        self.state.opponent_holdings = {}  # type: ignore[attr-defined]
        self.state.opponent_slot_holdings = {}  # type: ignore[attr-defined]
        self._opponent_assassin_units: dict[int, set[str]] = {}
        self._opponent_alive: dict[int, bool] = {}
        self._self_slot: int | None = None
        self._next_opponent_slot: int | None = None
        # (round, slot) of the last highlighted next opponent: keeps the matchup known through
        # the odd frame where the pink highlight is not read.
        self._next_opponent_round_memory: tuple[int, int] | None = None
        self._active_scout_slot: int | None = None
        self._anonymous_scout_traits: set[str] = set()
        self._anonymous_scout_holdings: dict[str, int] = {}
        self._anonymous_scout_assassins: set[str] = set()

        self._reset_bench_streaks()
        self._blind_reward: tuple[int, OwnedUnit] | None = None      # Quest recruit booked behind the quest screen.
        self._reset_board_streaks()
        return self.state

    @property
    def board_modifiers(self) -> dict[HexCoord, OwnedUnit]:
        """Read-only snapshot of tracked board modifier buildings (non-troops)."""
        return dict(self._board_modifiers)

    def _return_item_to_inventory(self, item_id: str | None) -> None:
        """Return an equipped board unit's item to inventory when the unit moves to the bench."""
        if not item_id:
            return
        if self.state.inventory_item_id is None:
            self.state.inventory_item_id = item_id
        elif self.state.inventory_item_id == "unknown_item" and item_id != "unknown_item":
            self._queued_inventory_items.append("unknown_item")
            self.state.inventory_item_id = item_id
        else:
            self._queued_inventory_items.append(self.state.inventory_item_id)
            self.state.inventory_item_id = item_id
        self._inventory_clear_streak = 0
        self._recently_cleared_inventory_item = None

    def _undo_return_item_to_inventory(self, item_id: str | None) -> None:
        """Revert an optimistic bench-move item return if the board->bench drag failed."""
        if not item_id:
            return
        if self.state.inventory_item_id == item_id:
            self.state.inventory_item_id = (
                self._queued_inventory_items.pop() if self._queued_inventory_items else None
            )
        elif item_id in self._queued_inventory_items:
            self._queued_inventory_items.remove(item_id)

    def _detach_benched_board_item(
        self, unit: OwnedUnit | None, bench_slot: int
    ) -> bool:
        """Handle an item on a board unit moving to bench_slot.

        Returns True if the item was immediately returned to inventory (Dagger Duchess),
        or False if it awaits screen-confirmed inventory pop in reconcile().
        """
        if unit is None or unit.item_id is None:
            if 0 <= bench_slot < BENCH_SIZE:
                self._bench_item_from_board[bench_slot] = False
            return False
        if _norm_token(getattr(self.state, "ruler", None)) == "dagger_duchess":
            self._return_item_to_inventory(unit.item_id)
            unit.item_id = None
            if 0 <= bench_slot < BENCH_SIZE:
                self._bench_item_from_board[bench_slot] = False
            return True
        if 0 <= bench_slot < BENCH_SIZE:
            self._bench_item_from_board[bench_slot] = True
        return False

    def _reset_bench_streaks(self, index: int | None = None) -> None:
        if index is None:
            self._bench_empty_streak: list[int] = [0] * BENCH_SIZE
            self._bench_appear_streak: list[int] = [0] * BENCH_SIZE
            self._bench_appear_sig: list[tuple[str, int] | None] = [None] * BENCH_SIZE
            self._bench_star_streak: list[int] = [0] * BENCH_SIZE
            self._bench_pending_stars: list[int | None] = [None] * BENCH_SIZE
            self._bench_id_streak: list[int] = [0] * BENCH_SIZE
            self._bench_pending_id: list[str | None] = [None] * BENCH_SIZE
            self._bench_item_streak: list[int] = [0] * BENCH_SIZE
            self._bench_other: list[tuple[tuple[str, int | None] | None, int]] = [(None, 0)] * BENCH_SIZE
        else:
            self._bench_empty_streak[index] = 0
            self._bench_appear_streak[index] = 0
            self._bench_appear_sig[index] = None
            self._bench_star_streak[index] = 0
            self._bench_pending_stars[index] = None
            self._bench_id_streak[index] = 0
            self._bench_pending_id[index] = None
            self._bench_item_streak[index] = 0
            self._bench_other[index] = (None, 0)

    def _reset_board_streaks(self, coord: HexCoord | None = None) -> None:
        if coord is None:
            self._board_empty_streak: dict[HexCoord, int] = {}
            self._board_appear_streak: dict[HexCoord, int] = {}
            self._board_appear_sig: dict[HexCoord, tuple[str, int] | None] = {}
            self._board_star_streak: dict[HexCoord, int] = {}
            self._board_pending_stars: dict[HexCoord, int | None] = {}
            self._board_id_streak: dict[HexCoord, int] = {}
            self._board_pending_id: dict[HexCoord, str | None] = {}
            self._board_item_streak: dict[HexCoord, int] = {}
            self._board_item_clear_streak: dict[HexCoord, int] = {}
            self._board_other: dict[HexCoord, tuple[tuple[str, int | None] | None, int]] = {}
            self._modifier_appear_streak: dict[HexCoord, int] = {}
            self._modifier_empty_streak: dict[HexCoord, int] = {}
        else:
            self._board_empty_streak.pop(coord, None)
            self._board_appear_streak.pop(coord, None)
            self._board_appear_sig.pop(coord, None)
            self._board_star_streak.pop(coord, None)
            self._board_pending_stars.pop(coord, None)
            self._board_id_streak.pop(coord, None)
            self._board_pending_id.pop(coord, None)
            self._board_item_streak.pop(coord, None)
            self._board_item_clear_streak.pop(coord, None)
            self._board_other.pop(coord, None)
            self._modifier_appear_streak.pop(coord, None)
            self._modifier_empty_streak.pop(coord, None)

    def _consume_merge_charge(self) -> None:
        self.state.merges_this_round = int(getattr(self.state, "merges_this_round", 0)) + 1  # type: ignore[attr-defined]
        self.state.total_merges_this_match = int(getattr(self.state, "total_merges_this_match", 0)) + 1  # type: ignore[attr-defined]
        if _norm_token(self.state.ruler) == "spirit_empress":
            self.state.empress_bonus_elixir_this_round = min(  # type: ignore[attr-defined]
                5,
                int(getattr(self.state, "empress_bonus_elixir_this_round", 0)) + 1,
            )
        if self.state.merge_elixir_charges > 0:
            self.state.merge_elixir_charges -= 1

    @staticmethod
    def _is_unknown_1star_troop(unit: OwnedUnit | None) -> bool:
        if unit is None or unit.stars != 1:
            return False
        return _norm_token(unit.troop_id) in ("", "unknown")

    def _owns_mergeable_copy(self, troop_id: str, *, stars: int = 1) -> bool:
        norm = _norm_token(troop_id)
        if not _is_known_troop(norm):
            return False
        higher_star_counts: Counter[int] = Counter()
        for unit in self.state.board.values():
            if _norm_token(unit.troop_id) == norm:
                if unit.stars == stars:
                    return True
                if stars < unit.stars < 4:
                    higher_star_counts[unit.stars] += 1
        for unit in self.state.bench:
            if unit is not None and _norm_token(unit.troop_id) == norm:
                if unit.stars == stars:
                    return True
                if stars < unit.stars < 4:
                    higher_star_counts[unit.stars] += 1
        return any(cnt >= 2 for cnt in higher_star_counts.values())

    def _consume_buy_modifiers(self, used_first_free: bool, used_first_choice: bool) -> None:
        if used_first_free:
            self.state.first_free_available = False
            self._first_free_consumed_round = self.state.round_number
        if used_first_choice:
            self.state.first_choice_available = False
            self._first_choice_consumed_round = self.state.round_number

    def _predict_auto_deploy_hex(
        self, troop_id: str, obs: ScreenObservation | None
    ) -> HexCoord | None:
        """Hex the game auto-deploys a purchase onto, or None when it goes to the bench.

        Measured on live sessions (26/26): while the team is below cap, a melee purchase lands
        on the front row centre-out (0,2),(0,1),(0,3),(0,0),(0,4) and a ranged one on the back
        row (3,2),(3,1),(3,3),(3,0),(3,4).
        """
        if obs is None or obs.mode != ScreenMode.DEPLOY or obs.unit_popup_open:
            return None
        if obs.team_deployed is None or obs.team_cap is None:
            return None
        modifier_ids = _get_board_modifier_ids()
        real_board = sum(1 for u in self.state.board.values() if u.troop_id not in modifier_ids)
        if max(int(obs.team_deployed), real_board) >= int(obs.team_cap):
            return None
        occupied = set(self.state.board) | set(self._board_modifiers)
        occupied |= {c for c, sr in obs.board_slots.items() if sr.occupied}
        ranged = _get_troop_role(troop_id) == "back_carry"
        rows = (3, 2, 1, 0) if ranged else (0, 1, 2, 3)
        for row in rows:
            for col in (2, 1, 3, 0, 4):
                coord = HexCoord(row, col)
                if coord not in occupied:
                    return coord
        return None

    def _promote_unknown_unit(
        self,
        *,
        board_coord: HexCoord | None = None,
        bench_idx: int | None = None,
        troop_id: str,
    ) -> None:
        if board_coord is not None:
            unit = self.state.board.get(board_coord)
            if unit is not None:
                unit.troop_id = troop_id
                if _is_known_troop(troop_id):
                    self._confirmed_troop_hexes.add(board_coord)
                self._board_id_streak.pop(board_coord, None)
                self._board_pending_id.pop(board_coord, None)
        elif bench_idx is not None and 0 <= bench_idx < BENCH_SIZE:
            unit = self.state.bench[bench_idx]
            if unit is not None:
                unit.troop_id = troop_id
                self._bench_id_streak[bench_idx] = 0
                self._bench_pending_id[bench_idx] = None
        if troop_id in QUEST_UNLOCK_TROOP_IDS:
            self.state.unlocked_quest_troops.add(troop_id)
            self._confirmed_quest_unlocks.add(troop_id)

    def _promote_unknown_for_arrow_buy(
        self, troop_id: str, obs: ScreenObservation
    ) -> bool:
        board_unknowns = [
            coord
            for coord in sorted(self.state.board.keys())
            if self._is_unknown_1star_troop(self.state.board[coord])
        ]
        for coord in board_unknowns:
            reading = obs.board_slots.get(coord)
            if (
                reading is not None
                and reading.occupied
                and reading.stars in (None, 1)
            ):
                self._promote_unknown_unit(board_coord=coord, troop_id=troop_id)
                return True

        for coord in board_unknowns:
            if obs.board_slots.get(coord) is None:
                self._promote_unknown_unit(board_coord=coord, troop_id=troop_id)
                return True

        bench_unknowns = [
            idx
            for idx in range(BENCH_SIZE)
            if self._is_unknown_1star_troop(self.state.bench[idx])
        ]
        for idx in bench_unknowns:
            if idx < len(obs.bench_slots):
                b_read = obs.bench_slots[idx]
                if b_read.occupied and b_read.stars in (None, 1):
                    self._promote_unknown_unit(bench_idx=idx, troop_id=troop_id)
                    return True
        if bench_unknowns:
            self._promote_unknown_unit(bench_idx=bench_unknowns[0], troop_id=troop_id)
            return True

        if board_unknowns:
            self._promote_unknown_unit(
                board_coord=board_unknowns[0], troop_id=troop_id
            )
            return True

        # Fallback for vision-misidentified 1* units (e.g. spear_goblin misread as bandit)
        # when an upgrade-arrow shop purchase proves a matching 1* copy is owned.
        bench_misread = [
            idx
            for idx in range(BENCH_SIZE)
            if (
                self.state.bench[idx] is not None
                and self.state.bench[idx].stars == 1  # type: ignore[union-attr]
                and _is_known_troop(self.state.bench[idx].troop_id)  # type: ignore[union-attr]
                and self.state.bench[idx].troop_id != troop_id  # type: ignore[union-attr]
                and not self._bench_buy_locked[idx]
            )
        ]
        for idx in bench_misread:
            if idx < len(obs.bench_slots):
                b_read = obs.bench_slots[idx]
                if (
                    b_read.occupied
                    and b_read.stars in (None, 1)
                    and _norm_token(b_read.troop_id) == troop_id
                ):
                    self._promote_unknown_unit(bench_idx=idx, troop_id=troop_id)
                    return True

        live_bench_misread = [
            idx
            for idx in bench_misread
            if idx >= len(obs.bench_slots)
            or (obs.bench_slots[idx].occupied and obs.bench_slots[idx].stars in (None, 1))
        ]
        unlabeled_bench_misread = [
            idx
            for idx in live_bench_misread
            if idx < len(obs.bench_slots)
            and _norm_token(obs.bench_slots[idx].troop_id) in ("", "unknown")
        ]
        if len(unlabeled_bench_misread) == 1:
            self._promote_unknown_unit(
                bench_idx=unlabeled_bench_misread[0], troop_id=troop_id
            )
            return True

        board_misread = [
            coord
            for coord in sorted(self.state.board.keys())
            if (
                self.state.board[coord].stars == 1
                and _is_known_troop(self.state.board[coord].troop_id)
                and self.state.board[coord].troop_id != troop_id
                and coord not in self._board_buy_locked
            )
        ]
        for coord in board_misread:
            reading = obs.board_slots.get(coord)
            if (
                reading is not None
                and reading.occupied
                and reading.stars in (None, 1)
                and _norm_token(reading.troop_id) == troop_id
            ):
                self._promote_unknown_unit(board_coord=coord, troop_id=troop_id)
                return True

        live_board_misread = [
            coord
            for coord in board_misread
            if obs.board_slots.get(coord) is None
            or (
                obs.board_slots[coord].occupied
                and obs.board_slots[coord].stars in (None, 1)
            )
        ]
        if len(live_bench_misread) == 1 and not live_board_misread:
            self._promote_unknown_unit(
                bench_idx=live_bench_misread[0], troop_id=troop_id
            )
            return True
        if len(live_board_misread) == 1 and not live_bench_misread:
            self._promote_unknown_unit(
                board_coord=live_board_misread[0], troop_id=troop_id
            )
            return True

        return False

    def _deduce_upgrade_arrow_identities(self, obs: ScreenObservation) -> None:
        arrow_troops: list[str] = []
        for offer in obs.shop:
            if not offer.has_upgrade_arrow:
                continue
            tid = _norm_token(offer.troop_id)
            if not _is_known_troop(tid):
                continue
            if self._owns_mergeable_copy(tid):
                continue
            if tid not in arrow_troops:
                arrow_troops.append(tid)

        if len(arrow_troops) != 1:
            return

        modifier_ids = _get_board_modifier_ids()
        unknown_board: list[HexCoord] = [
            coord
            for coord in sorted(self.state.board.keys())
            if self._is_unknown_1star_troop(self.state.board[coord])
            and self.state.board[coord].troop_id not in modifier_ids
        ]
        unknown_bench: list[int] = [
            idx
            for idx in range(BENCH_SIZE)
            if self._is_unknown_1star_troop(self.state.bench[idx])
            and self.state.bench[idx].troop_id not in modifier_ids  # type: ignore[union-attr]
        ]

        if len(unknown_board) + len(unknown_bench) != 1:
            return

        resolved_tid = arrow_troops[0]
        if unknown_board:
            self._promote_unknown_unit(
                board_coord=unknown_board[0], troop_id=resolved_tid
            )
        else:
            self._promote_unknown_unit(
                bench_idx=unknown_bench[0], troop_id=resolved_tid
            )

    def _resolve_merges(self) -> bool:
        if self._battle_merge_pending:
            return False
        merged_any = False
        while True:
            found = False
            board_coords = sorted(self.state.board.keys())

            # Priority 1: Board copy takes precedence over bench (or secondary board copy).
            for idx_a, coord_a in enumerate(board_coords):
                unit_a = self.state.board[coord_a]
                if not _is_known_troop(unit_a.troop_id) or unit_a.stars >= 4:
                    continue

                for bench_idx in range(BENCH_SIZE):
                    bench_unit = self.state.bench[bench_idx]
                    if (
                        bench_unit is not None
                        and bench_unit.troop_id == unit_a.troop_id
                        and bench_unit.stars == unit_a.stars
                    ):
                        _merge_origin(unit_a, bench_unit)
                        unit_a.stars += 1
                        _clear_vision_contradiction(unit_a)
                        unit_a.item_id = _pick_merged_item(unit_a, bench_unit)
                        if self._bench_buy_locked[bench_idx]:
                            self._board_buy_locked.add(coord_a)
                        self.state.bench[bench_idx] = None
                        self._bench_buy_locked[bench_idx] = False
                        self._reset_bench_streaks(bench_idx)
                        self._reset_board_streaks(coord_a)
                        self._consume_merge_charge()
                        found = True
                        merged_any = True
                        break
                if found:
                    break

                for coord_b in board_coords[idx_a + 1 :]:
                    unit_b = self.state.board[coord_b]
                    if (
                        _is_known_troop(unit_b.troop_id)
                        and unit_b.troop_id == unit_a.troop_id
                        and unit_b.stars == unit_a.stars
                    ):
                        _merge_origin(unit_a, unit_b)
                        unit_a.stars += 1
                        _clear_vision_contradiction(unit_a)
                        unit_a.item_id = _pick_merged_item(unit_a, unit_b)
                        if coord_b in self._board_buy_locked:
                            self._board_buy_locked.add(coord_a)
                            self._board_buy_locked.discard(coord_b)
                        del self.state.board[coord_b]
                        self._reset_board_streaks(coord_a)
                        self._reset_board_streaks(coord_b)
                        self._consume_merge_charge()
                        found = True
                        merged_any = True
                        break
                if found:
                    break

            if found:
                continue

            # Priority 2: Bench-only merges keep leftmost bench index.
            for i in range(BENCH_SIZE):
                unit_i = self.state.bench[i]
                if unit_i is None or not _is_known_troop(unit_i.troop_id) or unit_i.stars >= 4:
                    continue
                for j in range(i + 1, BENCH_SIZE):
                    unit_j = self.state.bench[j]
                    if (
                        unit_j is not None
                        and _is_known_troop(unit_j.troop_id)
                        and unit_j.troop_id == unit_i.troop_id
                        and unit_j.stars == unit_i.stars
                    ):
                        _merge_origin(unit_i, unit_j)
                        unit_i.stars += 1
                        _clear_vision_contradiction(unit_i)
                        unit_i.item_id = _pick_merged_item(unit_i, unit_j)
                        if self._bench_buy_locked[j]:
                            self._bench_buy_locked[i] = True
                        self.state.bench[j] = None
                        self._bench_buy_locked[j] = False
                        self._reset_bench_streaks(i)
                        self._reset_bench_streaks(j)
                        self._consume_merge_charge()
                        found = True
                        merged_any = True
                        break
                if found:
                    break

            if not found:
                break

        return merged_any

    def _free_bench_slot(self, taken: Collection[int] = ()) -> int | None:
        free = [i for i, u in enumerate(self.state.bench) if u is None]
        return next((i for i in free if i not in taken), free[0] if free else None)

    def _add_unit_with_cascade(
        self,
        troop_id: str,
        stars: int = 1,
        item_id: str | None = None,
        *,
        from_shop: bool = False,
        generated: bool = False,
        taken: Collection[int] = (),
    ) -> bool:
        """`taken` holds slots that look occupied on screen although no unit is tracked there yet."""
        if not troop_id:
            return False

        stars = max(1, min(4, stars))
        if troop_id in _get_board_modifier_ids() or troop_id == "unknown_quest":
            return False

        empty_idx = self._free_bench_slot(taken)

        backed = 0 if generated else (1 if from_shop else None)
        # Never auto-merge unknown units.
        if not _is_known_troop(troop_id):
            if empty_idx is None:
                return False
            self.state.bench[empty_idx] = OwnedUnit(
                troop_id="unknown", stars=stars, item_id=item_id
            )
            self._bench_buy_locked[empty_idx] = False
            self._reset_bench_streaks(empty_idx)
            return True

        if troop_id in QUEST_UNLOCK_TROOP_IDS:
            self.state.unlocked_quest_troops.add(troop_id)
            self._confirmed_quest_unlocks.add(troop_id)

        # Merge directly into an eligible partner if one exists (keeps unit in-place on board/bench).
        if stars < 4:
            incoming = OwnedUnit(troop_id, stars, item_id, backed)
            for coord in sorted(self.state.board.keys()):
                board_unit = self.state.board[coord]
                if board_unit.troop_id == troop_id and board_unit.stars == stars:
                    _merge_origin(board_unit, incoming)
                    board_unit.stars += 1
                    _clear_vision_contradiction(board_unit)
                    board_unit.item_id = _pick_merged_item(board_unit, incoming)
                    self._confirmed_troop_hexes.add(coord)
                    if from_shop:
                        self._board_buy_locked.add(coord)
                    self._reset_board_streaks(coord)
                    self._consume_merge_charge()
                    self._resolve_merges()
                    return True

            for i in range(BENCH_SIZE):
                bench_unit = self.state.bench[i]
                if (
                    bench_unit is not None
                    and bench_unit.troop_id == troop_id
                    and bench_unit.stars == stars
                ):
                    _merge_origin(bench_unit, incoming)
                    bench_unit.stars += 1
                    _clear_vision_contradiction(bench_unit)
                    bench_unit.item_id = _pick_merged_item(bench_unit, incoming)
                    if from_shop:
                        self._bench_buy_locked[i] = True
                    self._reset_bench_streaks(i)
                    self._consume_merge_charge()
                    self._resolve_merges()
                    return True

        if empty_idx is not None:
            self.state.bench[empty_idx] = OwnedUnit(
                troop_id=troop_id, stars=stars, item_id=item_id, pool_copies=backed
            )
            self._bench_buy_locked[empty_idx] = from_shop
            self._reset_bench_streaks(empty_idx)
            self._resolve_merges()
            return True

        return False

    def _describe_quest_reward(
        self, raw_reward_id: str | None, raw_label: str = ""
    ) -> tuple[str, str, str | None, tuple[str, int] | None]:
        """Classify a quest reward into (reward_id, category, granted_item_id, (troop_id, stars))."""
        reward_id = _norm_token(raw_reward_id)
        if not reward_id or reward_id in _NON_TROOP_IDS:
            return ("", "unknown", None, None)

        modifier_ids = _get_board_modifier_ids()
        mod = _get_mt_data()
        qspec = None
        if mod is not None:
            get_qr = getattr(mod, "get_quest_reward", None)
            if callable(get_qr):
                qspec = get_qr(raw_reward_id, raw_label=raw_label)
            else:
                qmap = getattr(mod, "QUEST_REWARDS", None)
                if isinstance(qmap, dict):
                    qspec = qmap.get(reward_id)

        if reward_id == "team_size" or (
            qspec is not None and getattr(qspec, "category", None) == "team_size"
        ):
            return (reward_id, "team_size", None, None)

        if reward_id in modifier_ids:
            return (reward_id, "modifier", None, None)

        if qspec is not None and getattr(qspec, "granted_item_id", None):
            return (reward_id, "item", str(qspec.granted_item_id), None)

        if reward_id in KNOWN_ITEM_IDS or reward_id.endswith("_emblem"):
            return (reward_id, "item", reward_id, None)

        if qspec is not None and getattr(qspec, "granted_troop_id", None):
            tid = str(qspec.granted_troop_id)
            if tid not in modifier_ids:
                g_stars = int(getattr(qspec, "granted_stars", 1) or 1)
                return (reward_id, "recruit", None, (tid, max(1, min(4, g_stars))))

        parsed = _parse_recruit_quest_id(reward_id, raw_label=raw_label)
        if parsed is not None:
            return (reward_id, "recruit", None, parsed)

        return (reward_id, "macro", None, None)

    def _apply_quest_reward(self, raw_reward_id: str, raw_label: str = "") -> bool:
        reward_id, category, granted_item_id, granted_troop = self._describe_quest_reward(
            raw_reward_id, raw_label=raw_label
        )
        if not reward_id or category == "unknown":
            return False

        if category == "team_size" and self.state.ruler == "dagger_duchess":
            # Tier three contains a single Allied Advance. A repeated modal
            # acknowledgement or re-reading 7/7 must never add an eighth slot.
            if "team_size" in self.state.chosen_quests:
                return False
            raw_reward_id = "team_size"
        self.state.chosen_quests.append(raw_reward_id)

        if reward_id in ("merge_more", "merge_elixir"):
            self.state.merge_elixir_charges = 10
        elif reward_id == "steady_income":
            self.state.steady_income_rounds = 5

        if category == "team_size":
            self.state.team_cap += 1
            if self.state.ruler == "dagger_duchess":
                self.state.team_cap = min(7, self.state.team_cap)
            self._seen_team_cap = True
        elif category == "modifier":
            if reward_id == "trait_dummy":
                self._pending_trait_dummy += 1
        elif category == "item" and granted_item_id:
            self.state.inventory_item_id = granted_item_id
            self._inventory_clear_streak = 0
        elif category == "recruit" and granted_troop is not None:
            tid, stars = granted_troop
            before = list(self.state.bench)
            self._add_unit_with_cascade(tid, stars=stars, from_shop=True, generated=True)
            self._blind_reward = next(((i, u) for i, u in enumerate(self.state.bench)
                                       if u is not None and before[i] is None and u.troop_id == tid), None)

        return True

    def record_action(
        self, action: BotAction, obs: ScreenObservation | None = None
    ) -> MatchShadowState:
        kind = action.kind

        if kind in (
            ActionKind.WAIT,
            ActionKind.CLOSE_DAMAGE_PANEL,
            ActionKind.RETURN_FROM_SCOUT,
            ActionKind.CLOSE_UNIT_POPUP,
            ActionKind.CLAIM_QUEST_REWARD,
        ):
            if kind == ActionKind.RETURN_FROM_SCOUT:
                self._active_scout_slot = None
            return self.state

        if kind == ActionKind.SCOUT_OPPONENT:
            if (
                action.opponent_slot is not None
                and 0 <= action.opponent_slot < OPPONENT_BAR_SIZE
            ):
                if obs is not None:
                    accepted_r = self._accept_round_number(obs)
                    if accepted_r is not None:
                        self.state.round_number = accepted_r
                self._active_scout_slot = action.opponent_slot
                self.state.scouted_slots_this_round.add(action.opponent_slot)
                self.state.last_scouted_round = self.state.round_number
            return self.state

        # A newer placement supersedes the previous swap. Other gestures can
        # complete before a late swap frame, so check exact object identity too.
        if kind in (ActionKind.MOVE_ON_BOARD, ActionKind.BENCH_TO_BOARD, ActionKind.BOARD_TO_BENCH):
            self._board_swap = None
        if kind in (ActionKind.MOVE_ON_BOARD, ActionKind.BENCH_TO_BOARD, ActionKind.BOARD_TO_BENCH,
                    ActionKind.EQUIP_ITEM, ActionKind.UNEQUIP_ITEM, ActionKind.SELL_BENCH):
            self._bench_swap = None
        if kind == ActionKind.CHOOSE_QUEST:
            self._pending_quest_options = None
            self._post_quest_deploy_frames = 0
            if (
                action.quest_index is None
                or obs is None
                or obs.quest_options is None
                or not (0 <= action.quest_index < len(obs.quest_options))
            ):
                return self.state
            accepted_r = self._accept_round_number(obs)
            if accepted_r is not None:
                self.state.round_number = accepted_r
            opt = obs.quest_options[action.quest_index]
            if not opt.reward_id:
                return self.state
            accepted = self._apply_quest_reward(opt.reward_id, raw_label=opt.raw_label)
            if accepted and self.state.ruler == "dagger_duchess":
                # Live inputs are deferred until the reward screen disappears. Only
                # confirmed picks establish a lower bound, never inferred items or timers.
                from mt_rules import QUESTS
                thresholds = QUESTS["dagger_duchess"]
                self._confirmed_duchess_rewards = min(self._confirmed_duchess_rewards + 1, len(thresholds))
                self.state.fast_wins = max(self.state.fast_wins, thresholds[self._confirmed_duchess_rewards - 1])
            return self.state

        if kind == ActionKind.BUY_SHOP:
            if (
                action.shop_slot is None
                or not (0 <= action.shop_slot < SHOP_SIZE)
                or obs is None
                or not (0 <= action.shop_slot < len(obs.shop))
            ):
                return self.state
            offer = obs.shop[action.shop_slot]
            troop_id = offer.troop_id
            if (
                troop_id is None
                and self.state.arena_modifier == "mystery_shop"
                and action.shop_slot == 2
            ):
                troop_id = "unknown"
            if (
                not troop_id
                or troop_id in _get_board_modifier_ids()
                or troop_id == "unknown_quest"
            ):
                return self.state
            used_first_free = (
                self.state.arena_modifier == "first_free"
                and self.state.first_free_available
            )
            used_first_choice = (
                self.state.arena_modifier == "first_choice"
                and self.state.first_choice_available
            )
            offer_cost = getattr(offer, "cost", None)
            if (
                not used_first_free
                and obs.elixir is not None
                and offer_cost is not None
                and int(offer_cost) > int(obs.elixir)
            ):
                # Unaffordable tap: the game ignores it, so recording it would create a phantom
                # unit (and a phantom cascade merge -> inflated stars).
                return self.state
            buy_stars = 2 if used_first_choice else 1
            norm_tid = _norm_token(troop_id)
            promoted_for_arrow = False
            if _is_known_troop(norm_tid):
                troop_id = norm_tid
                if (
                    buy_stars == 1
                    and offer.has_upgrade_arrow
                    and not self._owns_mergeable_copy(troop_id, stars=1)
                ):
                    promoted_for_arrow = self._promote_unknown_for_arrow_buy(
                        troop_id, obs
                    )
            self._active_buy_since_reconcile = True
            self._pending_inferred_purchase = None
            # A gift of the last fight can lie on the bench before two frames confirmed it. The game
            # puts the purchase behind it. Booked in its slot, the purchase would name the gift.
            taken = [i for i, s in enumerate(obs.bench_slots) if s.occupied]
            had_mergeable = _is_known_troop(troop_id) and self._owns_mergeable_copy(
                troop_id, stars=buy_stars
            )
            if obs.mode == ScreenMode.BATTLE and self.state.ruler == "dagger_duchess":
                # During battle a purchase goes to the bench. In particular
                # a duplicate must not change the army already fighting.
                slot = self._free_bench_slot(taken)
                if slot is not None:
                    self.state.bench[slot] = OwnedUnit(troop_id, buy_stars, pool_copies=1)
                    self._bench_buy_locked[slot] = _is_known_troop(troop_id)
                    self._reset_bench_streaks(slot)
                    self._battle_merge_pending |= had_mergeable
                # A full shadow bench conflicts with a confirmed purchase.
                # Let the next visible slots settle it without editing combat.
                self._pending_arrow_buy = None
                if troop_id in QUEST_UNLOCK_TROOP_IDS:
                    self.state.unlocked_quest_troops.add(troop_id)
                    self._confirmed_quest_unlocks.add(troop_id)
                self._consume_buy_modifiers(used_first_free, used_first_choice)
                return self.state
            auto_hex = (
                self._predict_auto_deploy_hex(troop_id, obs)
                if (
                    _is_known_troop(troop_id)
                    and not had_mergeable
                    and not promoted_for_arrow
                    and not offer.has_upgrade_arrow
                )
                else None
            )
            if auto_hex is not None:
                # The game drops a purchase straight onto the board while the team is below
                # cap.  Booking it on the bench made the next buy land in a different tracked
                # slot than the real one and swapped identities (the bench "golden_knight" was
                # really the next purchase, the board "unknown" was the knight, which then got
                # dragged to the back row).  A wrong hex guess is repaired by the usual
                # vacated-board identity transfer.
                if troop_id in QUEST_UNLOCK_TROOP_IDS:
                    self.state.unlocked_quest_troops.add(troop_id)
                    self._confirmed_quest_unlocks.add(troop_id)
                self.state.board[auto_hex] = OwnedUnit(troop_id=troop_id, stars=buy_stars, pool_copies=1)
                self._board_buy_locked.add(auto_hex)
                self._reset_board_streaks(auto_hex)
                self._consume_buy_modifiers(used_first_free, used_first_choice)
                self._pending_arrow_buy = None
                return self.state
            placed_idx = (
                self._free_bench_slot(taken)
                if _is_known_troop(troop_id) and not had_mergeable
                else None
            )
            if self.state.arena_modifier == "mystery_shop" and not _is_known_troop(troop_id):
                self._hidden_buy = (self._free_bench_slot(taken), HIDDEN_BUY_FRAMES, "", 0)
            self._add_unit_with_cascade(troop_id, stars=buy_stars, from_shop=True, taken=taken)
            self._consume_buy_modifiers(used_first_free, used_first_choice)
            if (
                buy_stars == 1
                and offer.has_upgrade_arrow
                and _is_known_troop(troop_id)
                and not had_mergeable
                and not promoted_for_arrow
            ):
                self._pending_arrow_buy = (troop_id, placed_idx, 2)
            else:
                self._pending_arrow_buy = None
            return self.state

        if is_board_sale(action):
            unit = self.state.board.get(action.source_hex)
            if unit is None or unit.troop_id in _get_board_modifier_ids():
                return self.state
            self._pending_board_move = None
            self._board_swap = None
            del self.state.board[action.source_hex]
            self._confirmed_troop_hexes.discard(action.source_hex)
            self._board_buy_locked.discard(action.source_hex)
            self._recently_vacated_board.clear()
            self._reset_board_streaks(action.source_hex)
            return self.state

        if kind == ActionKind.SELL_BENCH:
            if action.bench_slot is None or not (0 <= action.bench_slot < BENCH_SIZE):
                return self.state
            self.state.bench[action.bench_slot] = None
            self._bench_buy_locked[action.bench_slot] = False
            self._bench_item_from_board[action.bench_slot] = False
            self._recently_vacated_bench.clear()
            self._reset_bench_streaks(action.bench_slot)
            return self.state

        if kind == ActionKind.BENCH_TO_BOARD:
            if (
                action.bench_slot is None
                or not (0 <= action.bench_slot < BENCH_SIZE)
                or action.target_hex is None
            ):
                return self.state
            bench_unit = self.state.bench[action.bench_slot]
            if bench_unit is None:
                return self.state
            self._pending_board_move = None
            self._begin_bench_swap(action.target_hex, action.bench_slot)
            self._bench_item_from_board[action.bench_slot] = False
            bench_locked = self._bench_buy_locked[action.bench_slot]
            board_locked = action.target_hex in self._board_buy_locked
            modifier_ids = _get_board_modifier_ids()
            if (
                bench_unit.troop_id in modifier_ids
                or bench_unit.troop_id == "unknown_quest"
            ):
                displaced = self.state.board.pop(action.target_hex, None)
                self._detach_benched_board_item(displaced, action.bench_slot)
                mod_tid = (
                    bench_unit.troop_id
                    if bench_unit.troop_id in modifier_ids
                    else self._default_modifier_tid()
                )
                self._board_modifiers[action.target_hex] = OwnedUnit(
                    troop_id=mod_tid,
                    stars=max(1, min(4, int(bench_unit.stars))),
                    item_id=None,
                )
                self._confirmed_troop_hexes.discard(action.target_hex)
                self._board_buy_locked.discard(action.target_hex)
                self.state.bench[action.bench_slot] = displaced
                self._bench_buy_locked[action.bench_slot] = (
                    board_locked if displaced is not None else False
                )
                self._recently_vacated_bench.clear()
                self._recently_vacated_board.clear()
                self._reset_bench_streaks(action.bench_slot)
                self._reset_board_streaks(action.target_hex)
                return self.state
            displaced = self.state.board.get(action.target_hex)
            self._detach_benched_board_item(displaced, action.bench_slot)
            self._board_modifiers.pop(action.target_hex, None)
            self._immovable_board_hexes.discard(action.target_hex)
            self._immovable_hex_attempts.pop(action.target_hex, None)
            self.state.board[action.target_hex] = bench_unit
            if _is_known_troop(bench_unit.troop_id):
                self._confirmed_troop_hexes.add(action.target_hex)
            else:
                self._confirmed_troop_hexes.discard(action.target_hex)
            self.state.bench[action.bench_slot] = displaced
            if bench_locked:
                self._board_buy_locked.add(action.target_hex)
            else:
                self._board_buy_locked.discard(action.target_hex)
            self._bench_buy_locked[action.bench_slot] = (
                board_locked if displaced is not None else False
            )
            self._recently_vacated_bench.clear()
            self._recently_vacated_board.clear()
            self._reset_bench_streaks(action.bench_slot)
            self._reset_board_streaks(action.target_hex)
            return self.state

        if kind == ActionKind.BOARD_TO_BENCH:
            if action.source_hex is None:
                return self.state
            if (
                action.source_hex in self._board_modifiers
                or action.source_hex in self._immovable_board_hexes
            ):
                return self.state
            board_unit = self.state.board.get(action.source_hex)
            if (
                board_unit is None
                or board_unit.troop_id in _get_board_modifier_ids()
                or board_unit.troop_id == "unknown_quest"
            ):
                return self.state
            slot = action.bench_slot
            if slot is None:
                slot = next(
                    (i for i, u in enumerate(self.state.bench) if u is None), None
                )
            if slot is None or not (0 <= slot < BENCH_SIZE):
                return self.state
            board_locked = action.source_hex in self._board_buy_locked
            bench_locked = self._bench_buy_locked[slot]
            displaced = self.state.bench[slot]
            self._begin_bench_swap(action.source_hex, slot)
            moved_snapshot = replace(board_unit)
            self._detach_benched_board_item(board_unit, slot)
            self.state.bench[slot] = board_unit
            self._bench_buy_locked[slot] = board_locked
            if displaced is not None:
                self._pending_board_move = None
                self._board_modifiers.pop(action.source_hex, None)
                self.state.board[action.source_hex] = displaced
                if _is_known_troop(displaced.troop_id):
                    self._confirmed_troop_hexes.add(action.source_hex)
                else:
                    self._confirmed_troop_hexes.discard(action.source_hex)
                if bench_locked:
                    self._board_buy_locked.add(action.source_hex)
                else:
                    self._board_buy_locked.discard(action.source_hex)
            else:
                self._pending_board_move = _PendingBoardMove(
                    action.source_hex, slot, moved_snapshot, board_unit,
                    board_locked, action.source_hex in self._confirmed_troop_hexes,
                )
                del self.state.board[action.source_hex]
                self._board_buy_locked.discard(action.source_hex)
                self._confirmed_troop_hexes.discard(action.source_hex)
            self._recently_vacated_bench.clear()
            self._recently_vacated_board.clear()
            self._reset_bench_streaks(slot)
            self._reset_board_streaks(action.source_hex)
            return self.state

        if kind == ActionKind.MOVE_ON_BOARD:
            if (
                action.source_hex is None
                or action.target_hex is None
                or action.source_hex == action.target_hex
            ):
                return self.state
            if (
                action.source_hex in self._board_modifiers
                or action.source_hex in self._immovable_board_hexes
            ):
                return self.state
            src_unit = self.state.board.get(action.source_hex)
            if src_unit is None:
                return self.state
            src_locked = action.source_hex in self._board_buy_locked
            dst_locked = action.target_hex in self._board_buy_locked
            src_confirmed = action.source_hex in self._confirmed_troop_hexes
            dst_confirmed = action.target_hex in self._confirmed_troop_hexes
            dst_unit = self.state.board.get(action.target_hex)
            self._board_modifiers.pop(action.target_hex, None)
            self._immovable_board_hexes.discard(action.target_hex)
            self._immovable_hex_attempts.pop(action.target_hex, None)
            self.state.board[action.target_hex] = src_unit
            if src_confirmed or _is_known_troop(src_unit.troop_id):
                self._confirmed_troop_hexes.add(action.target_hex)
            if src_locked or _is_known_troop(src_unit.troop_id):
                self._board_buy_locked.add(action.target_hex)
            else:
                self._board_buy_locked.discard(action.target_hex)
            if dst_unit is not None:
                self._pending_board_move = None
                if (_is_known_troop(src_unit.troop_id) and _is_known_troop(dst_unit.troop_id)
                        and (src_unit.troop_id, src_unit.stars) != (dst_unit.troop_id, dst_unit.stars)):
                    self._board_swap = _BoardSwap(
                        self.state.round_number, action.source_hex, action.target_hex, src_unit, dst_unit,
                        (src_locked, dst_locked), (src_confirmed, dst_confirmed),
                    )
                self._board_modifiers.pop(action.source_hex, None)
                self.state.board[action.source_hex] = dst_unit
                if dst_confirmed or _is_known_troop(dst_unit.troop_id):
                    self._confirmed_troop_hexes.add(action.source_hex)
                else:
                    self._confirmed_troop_hexes.discard(action.source_hex)
                if dst_locked or _is_known_troop(dst_unit.troop_id):
                    self._board_buy_locked.add(action.source_hex)
                else:
                    self._board_buy_locked.discard(action.source_hex)
            else:
                self._pending_board_move = _PendingBoardMove(
                    action.source_hex, action.target_hex, replace(src_unit), src_unit,
                    src_locked, src_confirmed,
                )
                del self.state.board[action.source_hex]
                self._board_buy_locked.discard(action.source_hex)
                self._confirmed_troop_hexes.discard(action.source_hex)
            self._recently_vacated_board.clear()
            self._reset_board_streaks(action.source_hex)
            self._reset_board_streaks(action.target_hex)
            return self.state

        if kind == ActionKind.EQUIP_ITEM:
            if action.target_hex is None:
                return self.state
            unit = self.state.board.get(action.target_hex)
            if unit is None:
                return self.state
            item_id = self.state.inventory_item_id
            if not item_id and obs is not None:
                if obs.inventory_item_id:
                    item_id = obs.inventory_item_id
                elif obs.has_inventory_item:
                    item_id = "unknown_item"
            if item_id:
                unit.item_id = item_id
                if item_id == "dagger":
                    self._last_dagger_carrier = unit.troop_id
                elif self._last_dagger_carrier == unit.troop_id and item_id != "unknown_item":
                    self._last_dagger_carrier = None
                self.state.inventory_item_id = (
                    self._queued_inventory_items.pop() if self._queued_inventory_items else None
                )
                self._inventory_clear_streak = 0
                self._recently_cleared_inventory_item = None
                self._reset_board_streaks(action.target_hex)
            return self.state

        if kind == ActionKind.UNEQUIP_ITEM:
            # Unit popup -> Unequip: the item goes back to the inventory slot.
            if action.source_hex is None:
                return self.state
            unit = self.state.board.get(action.source_hex)
            if unit is None or unit.item_id is None or self.state.inventory_item_id is not None:
                return self.state
            self._return_item_to_inventory(unit.item_id)
            if unit.item_id == "dagger":
                self._last_dagger_carrier = None
            unit.item_id = None
            self._reset_board_streaks(action.source_hex)
            return self.state

        return self.state

    def _scan_quest_unlocks(self, obs: ScreenObservation) -> None:
        for offer in obs.shop:
            if offer.troop_id in QUEST_UNLOCK_TROOP_IDS:
                self.state.unlocked_quest_troops.add(offer.troop_id)
                self._confirmed_quest_unlocks.add(offer.troop_id)
        for slot in obs.bench_slots:
            if slot.troop_id in QUEST_UNLOCK_TROOP_IDS:
                self.state.unlocked_quest_troops.add(slot.troop_id)
                self._confirmed_quest_unlocks.add(slot.troop_id)
        occupied_board_cnt = sum(
            1
            for c, sr in obs.board_slots.items()
            if sr.occupied and c not in self._board_modifiers
        )
        has_excess_board = (
            obs.mode == ScreenMode.DEPLOY
            and obs.team_deployed is not None
            and occupied_board_cnt > obs.team_deployed
        )
        for coord, slot in obs.board_slots.items():
            if coord in self._board_modifiers:
                continue
            if slot.troop_id in QUEST_UNLOCK_TROOP_IDS and not has_excess_board:
                self.state.unlocked_quest_troops.add(slot.troop_id)

    def _resolve_scout_target_slot(self, obs: ScreenObservation) -> int | None:
        # A highlighted ghost can still be scouted. Never transfer its
        # formation or traits to the last surviving player's slot.
        if self.state.ruler == "dagger_duchess" and obs.scouted_opponent_slot is not None:
            return obs.scouted_opponent_slot
        if obs.scouted_opponent_slot is not None and self._opponent_alive.get(obs.scouted_opponent_slot, True):
            return obs.scouted_opponent_slot
        if self._active_scout_slot is not None and self._opponent_alive.get(
            self._active_scout_slot, True
        ):
            return self._active_scout_slot
        for opp in obs.opponents:
            if not opp.is_self and opp.alive and opp.is_next_opponent:
                return opp.slot
        alive_opps = [opp.slot for opp in obs.opponents if not opp.is_self and opp.alive]
        if len(alive_opps) == 1:
            return alive_opps[0]
        return None

    def _reconcile_opponents(self, obs: ScreenObservation) -> None:
        is_scouting = obs.scouting_back_visible or obs.mode == ScreenMode.SCOUTING
        # A delayed scout may have no portraits. Keep the last known self
        # slot until the bar positively identifies a different occupant.
        own = next((o.slot for o in obs.opponents if o.is_self), None)
        if own is not None or any(o.slot == self._self_slot for o in obs.opponents):
            self._self_slot = own
        peek = obs.scouted_opponent_slot
        if peek is None:
            peek = self._active_scout_slot
        if peek is not None and peek == self._self_slot:
            # Never transfer stale evidence to the next opponent or anonymous pool.
            obs = replace(obs, scouted_opponent_slot=None, scouted_board_slots={},
                          scouted_bench_count=None, scouted_active_traits=())
            self._active_scout_slot = None
            is_scouting = False

        # Update top-bar opponent readings (alive/dead, next opponent, popups).
        explicit_next: int | None = None
        for opp in obs.opponents:
            slot = opp.slot
            if opp.is_self or not opp.alive:
                # The bar reorders by HP. A slot that is now ours must not
                # keep reserving copies for the previous occupant as well.
                if opp.is_self:
                    self.state.scouted_slots_this_round.discard(slot)
                    if self._next_opponent_round_memory == (self.state.round_number, slot):
                        self._next_opponent_round_memory = None
                self._opponent_alive[slot] = False
                self._opponent_holdings.pop(slot, None)
                self._opponent_assassin_units.pop(slot, None)
                self.state.opponent_traits_seen.pop(slot, None)
                self.state.opponent_bench_counts.pop(slot, None)
                if self._next_opponent_slot == slot:
                    self._next_opponent_slot = None
                if self._active_scout_slot == slot:
                    self._active_scout_slot = None
                continue

            self._opponent_alive[slot] = True
            if opp.is_next_opponent:
                explicit_next = slot

            traits_set = self.state.opponent_traits_seen.setdefault(slot, set())
            holdings = self._opponent_holdings.setdefault(slot, {})

            if opp.popup_trait_id:
                norm_trait = _norm_token(opp.popup_trait_id)
                if norm_trait and norm_trait not in _NON_TROOP_IDS:
                    traits_set.add(norm_trait)

            if opp.popup_troop_id:
                norm_troop = _norm_token(opp.popup_troop_id)
                if _is_known_troop(norm_troop):
                    copies = _stars_to_copies(opp.popup_stars)
                    holdings[norm_troop] = max(holdings.get(norm_troop, 0), copies)
                    # A purchase popup is not board evidence: opponents often keep bought
                    # assassins on the bench (live 12-12: Bandit + Stab Goblin popups, never
                    # fielded, pulled Mega Knight into the back corner as anti-assassin bait).
                    # The threat comes from the trait-activation popup or a scouted board.

        if explicit_next is not None:
            self._next_opponent_slot = explicit_next
            self._next_opponent_round_memory = (int(self.state.round_number), explicit_next)
        elif obs.opponents and any(not o.is_self for o in obs.opponents):
            # If the full opponent bar is visible and none has the pink highlight, clear stale highlight.
            if self._next_opponent_slot in {o.slot for o in obs.opponents if not o.is_self}:
                self._next_opponent_slot = None

        target_slot = self._resolve_scout_target_slot(obs)
        if is_scouting:
            self.state.last_scouted_round = self.state.round_number
            if target_slot is not None:
                self.state.scouted_slots_this_round.add(target_slot)
                scout_bench = getattr(obs, "scouted_bench_count", None)
                if scout_bench is not None:
                    self.state.opponent_bench_counts[target_slot] = max(
                        0, min(BENCH_SIZE, int(scout_bench))
                    )

        scout_active_norm: set[str] = set()
        if obs.scouted_active_traits:
            for raw_t in obs.scouted_active_traits:
                norm_t = _norm_token(raw_t)
                if not norm_t or norm_t in _NON_TROOP_IDS:
                    continue
                scout_active_norm.add(norm_t)
                if target_slot is not None:
                    self.state.opponent_traits_seen.setdefault(target_slot, set()).add(norm_t)
                else:
                    self._anonymous_scout_traits.add(norm_t)

        scout_board_assassins: set[str] = set()
        if obs.scouted_board_slots:
            board_counts: Counter[str] = Counter()
            for reading in obs.scouted_board_slots.values():
                if not reading.occupied:
                    continue
                norm_tid = _norm_token(reading.troop_id)
                if _is_known_troop(norm_tid):
                    board_counts[norm_tid] += _stars_to_copies(reading.stars)
                    if norm_tid in QUEST_UNLOCK_TROOP_IDS:
                        self.state.unlocked_quest_troops.add(norm_tid)
                    if norm_tid in ASSASSIN_TROOP_IDS:
                        scout_board_assassins.add(norm_tid)

            for tid, copies in board_counts.items():
                clamped = min(SHARED_POOL_COPIES, copies)
                if target_slot is not None:
                    holdings = self._opponent_holdings.setdefault(target_slot, {})
                    holdings[tid] = max(holdings.get(tid, 0), clamped)
                else:
                    self._anonymous_scout_holdings[tid] = max(
                        self._anonymous_scout_holdings.get(tid, 0), clamped
                    )

            if scout_board_assassins:
                if target_slot is not None:
                    assassins = self._opponent_assassin_units.setdefault(
                        target_slot, set()
                    )
                    assassins.update(scout_board_assassins)
                    if len(assassins) >= 2:
                        self.state.opponent_traits_seen.setdefault(
                            target_slot, set()
                        ).add("assassin")
                else:
                    self._anonymous_scout_assassins.update(scout_board_assassins)
                    if len(self._anonymous_scout_assassins) >= 2:
                        self._anonymous_scout_traits.add("assassin")

        if (
            is_scouting
            and (obs.scouted_active_traits or obs.scouted_board_slots)
            and "assassin" not in scout_active_norm
            and len(scout_board_assassins) < 2
        ):
            if target_slot is not None:
                self.state.opponent_traits_seen.get(target_slot, set()).discard("assassin")
                self._opponent_assassin_units[target_slot] = set(scout_board_assassins)
            else:
                self._anonymous_scout_traits = set(scout_active_norm)
                self._anonymous_scout_assassins.clear()

        if not is_scouting and obs.mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE):
            self._active_scout_slot = None

        # Recompute shared pool copies taken across all living opponents.
        pooled: dict[str, int] = dict(self._anonymous_scout_holdings)
        max_single: dict[str, int] = dict(self._anonymous_scout_holdings)
        alive_slot_holdings: dict[int, dict[str, int]] = {}
        for slot, holdings in self._opponent_holdings.items():
            if not self._opponent_alive.get(slot, True):
                continue
            slot_clean = {tid: copies for tid, copies in holdings.items() if copies > 0}
            if slot_clean:
                alive_slot_holdings[slot] = slot_clean
            for tid, copies in slot_clean.items():
                pooled[tid] = min(SHARED_POOL_COPIES, pooled.get(tid, 0) + copies)
                max_single[tid] = max(max_single.get(tid, 0), min(SHARED_POOL_COPIES, copies))
        self.state.opponent_pool_taken = {
            tid: cnt for tid, cnt in pooled.items() if cnt > 0
        }
        self.state.opponent_holdings = {  # type: ignore[attr-defined]
            tid: cnt for tid, cnt in max_single.items() if cnt > 0
        }
        self.state.opponent_slot_holdings = alive_slot_holdings  # type: ignore[attr-defined]

        # Recompute lobby and next-opponent Assassin threat flags.
        lobby_assassins = "assassin" in self._anonymous_scout_traits
        if not lobby_assassins:
            for slot, traits in self.state.opponent_traits_seen.items():
                if self._opponent_alive.get(slot, True) and "assassin" in traits:
                    lobby_assassins = True
                    break
        self.state.lobby_has_assassins = lobby_assassins

        next_slot = self._next_opponent_slot
        mem = self._next_opponent_round_memory
        if next_slot is None and mem is not None and mem[0] == int(self.state.round_number):
            next_slot = mem[1]
        next_known = next_slot is not None and self._opponent_alive.get(next_slot, True)
        next_assassins = bool(
            next_known
            and "assassin" in self.state.opponent_traits_seen.get(next_slot, set())  # type: ignore[arg-type]
        )
        if self.state.ruler == "dagger_duchess":
            from mt_position import incoming, matchup_slot
            current = matchup_slot(obs, self.state)
            same = (self.state.matchup_round, self.state.matchup_slot) == (self.state.round_number, current)
            next_known = current is not None
            next_assassins = same and next_known and self.state.next_opponent_has_assassins
            if is_scouting and current is not None and current == target_slot:
                next_assassins = bool(incoming(obs))
            self.state.matchup_round = self.state.round_number
            self.state.matchup_slot = current
        self.state.next_opponent_has_assassins = next_assassins
        self.state.next_opponent_known = next_known

    def _capture_pending_quest_options(
        self, obs: ScreenObservation, effective_round: int
    ) -> None:
        if obs.quest_options is None:
            return
        has_known = any(
            self._describe_quest_reward(q.reward_id, q.raw_label)[1] != "unknown"
            for q in obs.quest_options
        )
        if not has_known:
            return
        if self._pending_quest_options is None:
            self._pending_quest_options = list(obs.quest_options)
            self._pre_quest_had_item = self.state.inventory_item_id is not None
            self._pre_quest_item_id = self.state.inventory_item_id
            self._pre_quest_team_cap = self.state.team_cap
            self._pre_quest_round = effective_round
            self._pre_quest_bench_occ = sum(
                1 for u in self.state.bench if u is not None
            )
            self._post_quest_deploy_frames = 0
        else:
            merged = list(self._pending_quest_options)
            for idx, opt in enumerate(obs.quest_options):
                _, cat_new, _, _ = self._describe_quest_reward(
                    opt.reward_id, opt.raw_label
                )
                if idx >= len(merged):
                    merged.append(opt)
                    continue
                _, cat_old, _, _ = self._describe_quest_reward(
                    merged[idx].reward_id, merged[idx].raw_label
                )
                if cat_new != "unknown" and (
                    cat_old == "unknown" or opt.confidence >= merged[idx].confidence
                ):
                    merged[idx] = opt
            self._pending_quest_options = merged

    def _try_resolve_passive_quest(
        self, obs: ScreenObservation, effective_round: int
    ) -> None:
        if self._pending_quest_options is None:
            return
        if obs.mode in (
            ScreenMode.QUEST_CHOICE,
            ScreenMode.UNKNOWN,
            ScreenMode.SCOUTING,
        ) or obs.quest_options is not None:
            return

        described = [
            (opt, *self._describe_quest_reward(opt.reward_id, opt.raw_label))
            for opt in self._pending_quest_options
        ]
        known_entries = [d for d in described if d[2] != "unknown"]
        if not known_entries:
            self._pending_quest_options = None
            return

        obs_inv_norm = _norm_token(obs.inventory_item_id)
        obs_has_known_inv = bool(obs_inv_norm) and obs_inv_norm not in _NON_TROOP_IDS
        obs_has_any_inv = (
            obs_has_known_inv
            or obs.has_inventory_item
            or obs_inv_norm in ("unknown", "unknown_item")
        )

        # 1. Exact inventory item match
        if obs_has_known_inv:
            for opt, _rid, cat, g_item, _gt in known_entries:
                if cat == "item" and g_item == obs_inv_norm:
                    self._apply_quest_reward(opt.reward_id or "", opt.raw_label)
                    self._pending_quest_options = None
                    return

        # 2. Inventory slot became occupied after quest (e.g. pekkas_sword / princes_lance)
        if obs_has_any_inv and not self._pre_quest_had_item:
            item_entries = [d for d in known_entries if d[2] == "item"]
            if len(item_entries) == 1:
                opt = item_entries[0][0]
                self._apply_quest_reward(opt.reward_id or "", opt.raw_label)
                self._pending_quest_options = None
                return
            if len(item_entries) >= 2 and obs.mode == ScreenMode.DEPLOY:
                best_opt = max(item_entries, key=lambda d: d[0].confidence)[0]
                self._apply_quest_reward(best_opt.reward_id or "", best_opt.raw_label)
                self._pending_quest_options = None
                return

        # 3. Team cap increased beyond natural round cap progression
        natural_delta = (
            max(
                0,
                min(6, effective_round + 1) - min(6, self._pre_quest_round + 1),
            )
            if effective_round > self._pre_quest_round
            else 0
        )
        if (
            obs.team_cap is not None
            and obs.team_cap > self._pre_quest_team_cap + natural_delta
        ):
            cap_entries = [d for d in known_entries if d[2] == "team_size"]
            if cap_entries:
                opt = cap_entries[0][0]
                self._apply_quest_reward(opt.reward_id or "", opt.raw_label)
                self._pending_quest_options = None
                return

        # 4. Recruit landed on bench
        recruit_entries = [
            d for d in known_entries if d[2] == "recruit" and d[4] is not None
        ]
        if recruit_entries:
            new_bench_readings = [
                obs.bench_slots[i]
                for i in range(min(BENCH_SIZE, len(obs.bench_slots)))
                if self.state.bench[i] is None and obs.bench_slots[i].occupied
            ]
            for opt, _rid, _cat, _gi, g_troop in recruit_entries:
                assert g_troop is not None
                tid, stars = g_troop
                if any(_norm_token(r.troop_id) == tid for r in new_bench_readings):
                    self._apply_quest_reward(opt.reward_id or "", opt.raw_label)
                    self._pending_quest_options = None
                    return
            if len(recruit_entries) == 1 and new_bench_readings:
                opt, _rid, _cat, _gi, g_troop = recruit_entries[0]
                assert g_troop is not None
                _tid, stars = g_troop
                if any(r.stars in (None, stars) for r in new_bench_readings):
                    self._apply_quest_reward(opt.reward_id or "", opt.raw_label)
                    self._pending_quest_options = None
                    return

        # 5. Elimination on clean DEPLOY frame
        if obs.mode == ScreenMode.DEPLOY and not obs.unit_popup_open:
            self._post_quest_deploy_frames += 1
            vis_bench_occ = sum(
                1
                for i in range(min(BENCH_SIZE, len(obs.bench_slots)))
                if obs.bench_slots[i].occupied
            )
            any_star_up = any(
                self.state.bench[i] is not None
                and obs.bench_slots[i].occupied
                and obs.bench_slots[i].stars is not None
                and obs.bench_slots[i].stars > self.state.bench[i].stars  # type: ignore[operator]
                for i in range(min(BENCH_SIZE, len(obs.bench_slots)))
            ) or any(
                c in obs.board_slots
                and obs.board_slots[c].occupied
                and obs.board_slots[c].stars is not None
                and obs.board_slots[c].stars > u.stars  # type: ignore[operator]
                for c, u in self.state.board.items()
            )

            surviving = []
            for entry in known_entries:
                opt, _rid, cat, _gi, _gt = entry
                if cat == "item" and not obs_has_any_inv:
                    continue
                if (
                    cat == "team_size"
                    and obs.team_cap is not None
                    and obs.team_cap <= self._pre_quest_team_cap + natural_delta
                ):
                    continue
                if (
                    cat == "recruit"
                    and vis_bench_occ <= self._pre_quest_bench_occ
                    and not any_star_up
                ):
                    continue
                surviving.append(entry)

            if len(surviving) == 1:
                opt = surviving[0][0]
                self._apply_quest_reward(opt.reward_id or "", opt.raw_label)
                self._pending_quest_options = None
                return

            if self._post_quest_deploy_frames >= 2:
                self._pending_quest_options = None

    def _swap_growth_purchase(self, obs: ScreenObservation, unit: OwnedUnit, seen: SlotReading) -> bool:
        """A held endpoint should not block an independently evidenced merge."""
        if obs.damage_panel_open or _norm_token(seen.troop_id) != unit.troop_id:
            return False
        for offer in self._last_shop_offers or ():
            if _norm_token(offer.troop_id) != unit.troop_id:
                continue
            if (self._last_elixir is not None and obs.elixir is not None
                    and obs.elixir < self._last_elixir):
                return True
            if 0 <= offer.slot < len(obs.shop):
                replacement = _norm_token(obs.shop[offer.slot].troop_id)
                if _is_known_troop(replacement) and replacement != unit.troop_id:
                    return True
        return False

    def _name_hidden_purchase(self, obs: ScreenObservation, need: int) -> None:
        """Book the face-down card as an ordinary purchase once the screen shows what came out.

        It is a one-star unit in a cell where we track nothing, or a tracked unit that gained a star."""
        if self._hidden_buy is None:
            return
        slot, left, last, times = self._hidden_buy
        self._hidden_buy = (slot, left - 1, "", 0) if left > 1 else None
        nameless = (slot is not None and self.state.bench[slot] is not None
                    and not _is_known_troop(self.state.bench[slot].troop_id))
        found: dict[str, HexCoord | int | None] = {}
        for cell, seen in (*obs.board_slots.items(), *enumerate(obs.bench_slots[:BENCH_SIZE])):
            tid = _norm_token(seen.troop_id)
            if not seen.occupied or not _is_known_troop(tid) or seen.stars is None:
                continue
            mem = self.state.bench[cell] if isinstance(cell, int) else self.state.board.get(cell)
            if mem is None or nameless and cell == slot:
                if seen.stars == 1 and not self._owns_mergeable_copy(tid):
                    found[tid] = cell
            elif mem.troop_id == tid and seen.stars > mem.stars and self._owns_mergeable_copy(tid):
                found[tid] = None
        if len(found) != 1:
            return
        (tid, cell), = found.items()
        times = times + 1 if tid == last else 1
        if times < need:
            if self._hidden_buy is not None:
                self._hidden_buy = (slot, left - 1, tid, times)
            return
        self._hidden_buy = None
        if nameless:
            self.state.bench[slot] = None
            self._reset_bench_streaks(slot)
        if cell is None:
            self._add_unit_with_cascade(tid, from_shop=True)
            return
        if tid in QUEST_UNLOCK_TROOP_IDS:
            self.state.unlocked_quest_troops.add(tid)
            self._confirmed_quest_unlocks.add(tid)
        unit = OwnedUnit(troop_id=tid, stars=1, pool_copies=1)
        if isinstance(cell, int):
            self.state.bench[cell] = unit
            self._bench_buy_locked[cell] = True
            self._reset_bench_streaks(cell)
        else:
            self.state.board[cell] = unit
            self._board_buy_locked.add(cell)
            self._reset_board_streaks(cell)

    def _infer_passive_shop_purchase(self, obs: ScreenObservation) -> None:
        if (
            self._active_buy_since_reconcile
            # Three elixir may have paid for the face-down card as well as for a visible one.
            or self.state.arena_modifier == "mystery_shop"
            or obs.mode != ScreenMode.DEPLOY
            or obs.unit_popup_open
        ):
            return

        modifier_ids = _get_board_modifier_ids()
        new_unknown_bench = [
            i
            for i in range(min(BENCH_SIZE, len(obs.bench_slots)))
            if self.state.bench[i] is None
            and obs.bench_slots[i].occupied
            and not _is_known_troop(obs.bench_slots[i].troop_id)
            and obs.bench_slots[i].troop_id not in modifier_ids
            and obs.bench_slots[i].troop_id != "unknown_quest"
        ]
        # Ignore bench appearance if a board unit is simultaneously vacating to bench.
        board_vacating = any(
            not obs.board_slots.get(c, SlotReading(occupied=False)).occupied
            for c in self.state.board
        ) if obs.board_slots else False

        star_grown_bench = [
            i
            for i in range(min(BENCH_SIZE, len(obs.bench_slots)))
            if self.state.bench[i] is not None
            and (not self._swap_unreadable(i)
                 or self._swap_growth_purchase(obs, self.state.bench[i], obs.bench_slots[i]))
            and obs.bench_slots[i].occupied
            and obs.bench_slots[i].stars is not None
            and obs.bench_slots[i].stars > self.state.bench[i].stars  # type: ignore[operator]
        ]
        star_grown_board = [
            c
            for c, u in self.state.board.items()
            if c in obs.board_slots
            and (not self._swap_unreadable(c)
                 or self._swap_growth_purchase(obs, u, obs.board_slots[c]))
            and obs.board_slots[c].occupied
            and obs.board_slots[c].stars is not None
            and obs.board_slots[c].stars > u.stars  # type: ignore[operator]
        ]
        has_star_growth = bool(star_grown_bench or star_grown_board)

        # Apply deferred 1-frame in-flight purchase if a single new unknown bench unit just landed.
        if (
            self._pending_inferred_purchase is not None
            and len(new_unknown_bench) == 1
            and not board_vacating
            and not self._recently_vacated_board
        ):
            inferred_tid, _ttl = self._pending_inferred_purchase
            idx = new_unknown_bench[0]
            reading = obs.bench_slots[idx]
            stars = (
                reading.stars
                if (reading.stars is not None and 1 <= reading.stars <= 4)
                else 1
            )
            self.state.bench[idx] = OwnedUnit(
                troop_id=inferred_tid,
                stars=stars,
                item_id="unknown_item" if reading.has_item else None,
            )
            if inferred_tid in QUEST_UNLOCK_TROOP_IDS:
                self.state.unlocked_quest_troops.add(inferred_tid)
            self._bench_buy_locked[idx] = True
            self._reset_bench_streaks(idx)
            self._pending_inferred_purchase = None
            return

        if (
            self._last_shop_offers is None
            or self._last_shop_round != self.state.round_number
        ):
            return

        known_prev = [
            o for o in self._last_shop_offers if _is_known_troop(o.troop_id)
        ]
        if not known_prev:
            return

        free_mod = (
            self.state.arena_modifier == "first_free"
            and self.state.first_free_available
        )
        choice_mod = (
            self.state.arena_modifier == "first_choice"
            and self.state.first_choice_available
        )

        elixir_drop: int | None = None
        if self._last_elixir is not None and obs.elixir is not None:
            elixir_drop = self._last_elixir - obs.elixir
            if not has_star_growth:
                if free_mod:
                    if elixir_drop < 0:
                        return
                elif elixir_drop <= 0:
                    return

        candidates: list[tuple[tuple[int, int, int, int], ShopOffer]] = []
        for offer in known_prev:
            tid = _norm_token(offer.troop_id)
            cost = offer.cost if offer.cost is not None else _get_troop_cost(tid)
            if self._last_elixir is not None and not free_mod and cost > self._last_elixir:
                continue

            cur = obs.shop[offer.slot] if offer.slot < len(obs.shop) else None
            slot_changed = (cur is None) or (_norm_token(cur.troop_id) != tid)
            exact_cost = elixir_drop is not None and (
                (elixir_drop == cost) or (free_mod and elixir_drop == 0 and slot_changed)
            )
            max_merge_refund = 3 if self.state.ruler == "spirit_empress" else 2
            merge_cost_ok = (
                has_star_growth
                and (slot_changed or (elixir_drop is not None and elixir_drop > 0))
                and elixir_drop is not None
                and (
                    (0 <= (cost - elixir_drop) <= max_merge_refund)
                    or (free_mod and 0 <= (-elixir_drop) <= max_merge_refund)
                )
            )

            if not (slot_changed or exact_cost or merge_cost_ok):
                continue
            if elixir_drop is not None and not has_star_growth and not exact_cost:
                continue
            if elixir_drop is not None and has_star_growth and not (exact_cost or merge_cost_ok):
                continue

            partner_star = 2 if choice_mod else 1
            has_merge_partner = any(
                u.troop_id == tid and u.stars == partner_star
                for u in self.state.board.values()
            ) or any(
                u is not None and u.troop_id == tid and u.stars == partner_star
                for u in self.state.bench
            )

            if len(new_unknown_bench) == 1 and not has_star_growth:
                merge_fit = 0 if has_merge_partner else 1
            elif has_star_growth:
                merge_fit = 1 if (offer.has_upgrade_arrow or has_merge_partner) else 0
            else:
                merge_fit = 0

            score = (
                1 if exact_cost else 0,
                merge_fit,
                1 if slot_changed else 0,
                1 if offer.has_upgrade_arrow else 0,
            )
            candidates.append((score, offer))

        if not candidates:
            return

        candidates.sort(key=lambda item: item[0], reverse=True)
        top_score, top_offer = candidates[0]
        tied = [
            o
            for sc, o in candidates
            if sc == top_score and _norm_token(o.troop_id) != _norm_token(top_offer.troop_id)
        ]
        if tied:
            return

        inferred_tid = _norm_token(top_offer.troop_id)
        if not _is_known_troop(inferred_tid):
            return

        if (
            len(new_unknown_bench) == 1
            and not board_vacating
            and not self._recently_vacated_board
        ):
            idx = new_unknown_bench[0]
            reading = obs.bench_slots[idx]
            stars = (
                reading.stars
                if (reading.stars is not None and 1 <= reading.stars <= 4)
                else 1
            )
            self.state.bench[idx] = OwnedUnit(
                troop_id=inferred_tid,
                stars=stars,
                item_id="unknown_item" if reading.has_item else None,
            )
            if inferred_tid in QUEST_UNLOCK_TROOP_IDS:
                self.state.unlocked_quest_troops.add(inferred_tid)
            self._bench_buy_locked[idx] = True
            self._reset_bench_streaks(idx)
            self._pending_inferred_purchase = None
            if free_mod:
                self.state.first_free_available = False
                self._first_free_consumed_round = self.state.round_number
            if choice_mod and stars == 2:
                self.state.first_choice_available = False
                self._first_choice_consumed_round = self.state.round_number
            return

        if has_star_growth and not new_unknown_bench:
            partner_star_top = 2 if choice_mod else 1
            inferred_has_partner = any(
                u.troop_id == inferred_tid and u.stars == partner_star_top
                for u in self.state.board.values()
            ) or any(
                u is not None and u.troop_id == inferred_tid and u.stars == partner_star_top
                for u in self.state.bench
            )
            upgraded_any = False
            for idx in star_grown_bench:
                unit = self.state.bench[idx]
                if unit is None:
                    continue
                if _is_known_troop(unit.troop_id) and unit.troop_id != inferred_tid:
                    continue
                obs_st = obs.bench_slots[idx].stars
                if obs_st is None or not (1 <= int(obs_st) <= 4):
                    continue
                new_st = int(obs_st)
                if new_st >= 3 and new_st > unit.stars + 1 and not inferred_has_partner:
                    continue
                if not _is_known_troop(unit.troop_id):
                    unit.troop_id = inferred_tid
                unit.stars = new_st
                _record_vision_confirmed_stars(unit, new_st)
                self._reset_bench_streaks(idx)
                upgraded_any = True
            for coord in star_grown_board:
                b_unit = self.state.board[coord]
                if _is_known_troop(b_unit.troop_id) and b_unit.troop_id != inferred_tid:
                    continue
                obs_st = obs.board_slots[coord].stars
                if obs_st is None or not (1 <= int(obs_st) <= 4):
                    continue
                new_st = int(obs_st)
                if new_st >= 3 and new_st > b_unit.stars + 1 and not inferred_has_partner:
                    continue
                if not _is_known_troop(b_unit.troop_id):
                    b_unit.troop_id = inferred_tid
                b_unit.stars = new_st
                _record_vision_confirmed_stars(b_unit, new_st)
                self._reset_board_streaks(coord)
                upgraded_any = True
            if not upgraded_any:
                return
            if inferred_tid in QUEST_UNLOCK_TROOP_IDS:
                self.state.unlocked_quest_troops.add(inferred_tid)
            self._consume_merge_charge()
            self._resolve_merges()
            self._pending_inferred_purchase = None
            if free_mod:
                self.state.first_free_available = False
                self._first_free_consumed_round = self.state.round_number
            if choice_mod:
                self.state.first_choice_available = False
                self._first_choice_consumed_round = self.state.round_number
            return

        # Deferred 1-frame purchase (card bought and shop refreshed, landing on bench next frame).
        if top_score[0] == 1 and top_score[2] == 1:
            self._pending_inferred_purchase = (inferred_tid, 2)

    def _pop_matching_vacated_with_lock(
        self,
        pool: list[list[object]],
        *,
        observed_tid: str,
        stars: int,
        reading_stars: int | None,
        has_item: bool,
        target_coord: HexCoord | None = None,
        enforce_row_roles: bool = False,
    ) -> tuple[OwnedUnit, bool] | None:
        if not pool:
            return None
        best_pos: int | None = None
        best_rank: tuple[int, int, int, int, int] = (-1, -1, -1, -1, -99)
        obs_known = _is_known_troop(observed_tid)
        assassins_threat = bool(
            self.state.next_opponent_has_assassins
            or (self.state.ruler != "dagger_duchess" and self.state.lobby_has_assassins)
        )
        for pos, entry in enumerate(pool):
            unit = entry[0]
            assert isinstance(unit, OwnedUnit)
            if len(entry) > 4 and entry[4] == "exact" and (not obs_known or reading_stars is None):
                continue
            if obs_known and unit.troop_id != observed_tid:
                continue
            if reading_stars is not None and unit.stars != stars:
                continue
            role = _get_troop_role(unit.troop_id)
            if enforce_row_roles and not obs_known and target_coord is not None:
                if role == "back_carry" and target_coord.row <= 1:
                    continue
                if role in ("front_tank", "front_bruiser") and target_coord.row >= 2:
                    if not (
                        assassins_threat
                        and target_coord in (HexCoord(3, 0), HexCoord(3, 4))
                    ):
                        continue
            exact_stars = 1 if unit.stars == stars else 0
            item_match = 1 if (bool(unit.item_id) == bool(has_item)) else 0
            role_fit = 0
            if target_coord is not None:
                if (role in ("front_tank", "front_bruiser") and target_coord.row <= 1) or (
                    role == "back_carry" and target_coord.row >= 2
                ):
                    role_fit = 2
                elif role == "flank_assassin" and target_coord.row <= 1:
                    role_fit = 1
            known_id = 1 if _is_known_troop(unit.troop_id) else 0
            src_coord = entry[3] if len(entry) > 3 and isinstance(entry[3], HexCoord) else None
            dist_score = (
                -(abs(src_coord.row - target_coord.row) + abs(src_coord.col - target_coord.col))
                if (src_coord is not None and target_coord is not None)
                else 0
            )
            rank = (exact_stars, item_match, role_fit, known_id, dist_score)
            if rank > best_rank:
                best_rank = rank
                best_pos = pos
        if best_pos is None:
            return None
        entry = pool.pop(best_pos)
        matched = entry[0]
        assert isinstance(matched, OwnedUnit)
        buy_locked = bool(entry[2]) if len(entry) > 2 else False
        return (matched, buy_locked)

    def _pop_matching_vacated(
        self,
        pool: list[list[object]],
        *,
        observed_tid: str,
        stars: int,
        reading_stars: int | None,
        has_item: bool,
    ) -> OwnedUnit | None:
        res = self._pop_matching_vacated_with_lock(
            pool,
            observed_tid=observed_tid,
            stars=stars,
            reading_stars=reading_stars,
            has_item=has_item,
        )
        return res[0] if res is not None else None

    def _try_resolve_pending_arrow_buy(self, obs: ScreenObservation) -> None:
        if self._pending_arrow_buy is None:
            return
        arrow_tid, placed_idx, _ttl = self._pending_arrow_buy
        phantom_vacated = (
            placed_idx is None
            or placed_idx >= len(obs.bench_slots)
            or not obs.bench_slots[placed_idx].occupied
        )
        if not phantom_vacated:
            return

        bench_star_ups = [
            idx
            for idx in range(min(BENCH_SIZE, len(obs.bench_slots)))
            if idx != placed_idx
            and self.state.bench[idx] is not None
            and self.state.bench[idx].stars == 1  # type: ignore[union-attr]
            and not self._bench_buy_locked[idx]
            and obs.bench_slots[idx].occupied
            and obs.bench_slots[idx].stars == 2
        ]
        board_star_ups = [
            coord
            for coord in sorted(self.state.board.keys())
            if self.state.board[coord].stars == 1
            and coord not in self._board_buy_locked
            and coord in obs.board_slots
            and obs.board_slots[coord].occupied
            and obs.board_slots[coord].stars == 2
        ]
        if len(bench_star_ups) + len(board_star_ups) != 1:
            return

        if bench_star_ups:
            idx = bench_star_ups[0]
            unit = self.state.bench[idx]
            assert unit is not None
            unit.troop_id = arrow_tid
            unit.stars = 2
            self._bench_buy_locked[idx] = True
            self._reset_bench_streaks(idx)
        else:
            coord = board_star_ups[0]
            b_unit = self.state.board[coord]
            b_unit.troop_id = arrow_tid
            b_unit.stars = 2
            self._board_buy_locked.add(coord)
            self._reset_board_streaks(coord)

        if arrow_tid in QUEST_UNLOCK_TROOP_IDS:
            self.state.unlocked_quest_troops.add(arrow_tid)

        if placed_idx is not None and 0 <= placed_idx < BENCH_SIZE:
            p_unit = self.state.bench[placed_idx]
            if (
                p_unit is not None
                and p_unit.troop_id == arrow_tid
                and p_unit.stars == 1
            ):
                self.state.bench[placed_idx] = None
                self._bench_buy_locked[placed_idx] = False
                self._reset_bench_streaks(placed_idx)

        self._consume_merge_charge()
        self._resolve_merges()
        self._pending_arrow_buy = None

    def _has_unmerged_duplicate_copy(
        self,
        troop_id: str | None,
        stars: int,
        obs: ScreenObservation,
        *,
        exclude_bench: int | None = None,
        exclude_board: HexCoord | None = None,
    ) -> bool:
        norm_tid = _norm_token(troop_id)
        if not _is_known_troop(norm_tid) or not (1 <= stars <= 3):
            return False

        for idx in range(BENCH_SIZE):
            if idx == exclude_bench:
                continue
            u = self.state.bench[idx]
            if u is None or _norm_token(u.troop_id) != norm_tid or u.stars != stars:
                continue
            if idx < len(obs.bench_slots):
                b_read = obs.bench_slots[idx]
                if not b_read.occupied:
                    continue
                if b_read.stars is not None and b_read.stars != stars:
                    continue
            return True

        has_live_board = bool(obs.board_slots) and obs.mode == ScreenMode.DEPLOY
        for coord, u in self.state.board.items():
            if coord == exclude_board:
                continue
            if _norm_token(u.troop_id) != norm_tid or u.stars != stars:
                continue
            if has_live_board:
                c_read = obs.board_slots.get(coord)
                if c_read is None or not c_read.occupied:
                    continue
                if c_read.stars is not None and c_read.stars != stars:
                    continue
            return True

        return False

    def _apply_bench_full_banner(
        self, obs: ScreenObservation, *, need: int = 2
    ) -> None:
        if obs.mode not in (ScreenMode.DEPLOY, ScreenMode.BATTLE) or not getattr(
            obs, "bench_full_banner", False
        ):
            if obs.mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE):
                self._bench_full_banner_streak = 0
            return

        self._bench_full_banner_streak += 1
        # A toast is a negative buy acknowledgement. It never proves a slot exists.

        modifier_ids = _get_board_modifier_ids()
        for i in range(BENCH_SIZE):
            b_read = obs.bench_slots[i] if i < len(obs.bench_slots) else None
            obs_occ = bool(b_read is not None and b_read.occupied)
            if not obs_occ:
                continue
            obs_stars = (
                int(b_read.stars)
                if (
                    obs_occ
                    and b_read is not None
                    and b_read.stars is not None
                    and 1 <= b_read.stars <= 4
                )
                else None
            )
            obs_tid = (
                _norm_token(b_read.troop_id)
                if (obs_occ and b_read is not None)
                else ""
            )
            if obs_tid in modifier_ids or obs_tid == "unknown_quest":
                obs_tid = ""

            cur_unit = self.state.bench[i]
            if cur_unit is not None:
                # Never change existing bench unit stars via bench_full_banner (especially in BATTLE,
                # and never bypassing DEPLOY streak gating for >=3* upgrades in _reconcile_bench_occupied).
                if (
                    not _is_known_troop(cur_unit.troop_id)
                    and _is_known_troop(obs_tid)
                    and not self._has_unmerged_duplicate_copy(
                        obs_tid, cur_unit.stars, obs, exclude_bench=i
                    )
                ):
                    cur_unit.troop_id = obs_tid
                    if obs_tid in QUEST_UNLOCK_TROOP_IDS:
                        self.state.unlocked_quest_troops.add(obs_tid)
                        self._confirmed_quest_unlocks.add(obs_tid)
            else:
                appear_sig = self._bench_appear_sig[i]
                use_stars = (
                    obs_stars
                    if obs_stars is not None
                    else (appear_sig[1] if appear_sig is not None else 1)
                )
                if obs.mode == ScreenMode.BATTLE:
                    use_stars = min(use_stars, 2)
                elif (
                    use_stars >= 3
                    and self._bench_appear_streak[i] < _VISION_HIGH_STAR_UPGRADE_STREAK
                ):
                    use_stars = 2
                cand_tid = (
                    obs_tid
                    if _is_known_troop(obs_tid)
                    else (
                        appear_sig[0]
                        if (appear_sig is not None and _is_known_troop(appear_sig[0]))
                        else "unknown"
                    )
                )
                if _is_known_troop(cand_tid) and self._has_unmerged_duplicate_copy(
                    cand_tid, use_stars, obs, exclude_bench=i
                ):
                    cand_tid = "unknown"
                use_item = (
                    "unknown_item"
                    if (obs_occ and b_read is not None and b_read.has_item)
                    else None
                )
                new_bench_unit = OwnedUnit(
                    troop_id=cand_tid,
                    stars=max(1, min(4, use_stars)),
                    item_id=use_item,
                )
                if (
                    obs.mode == ScreenMode.DEPLOY
                    and obs_stars is not None
                    and new_bench_unit.stars == obs_stars
                ):
                    _record_vision_confirmed_stars(new_bench_unit, new_bench_unit.stars)
                self.state.bench[i] = new_bench_unit
                if cand_tid in QUEST_UNLOCK_TROOP_IDS:
                    self.state.unlocked_quest_troops.add(cand_tid)
                    self._confirmed_quest_unlocks.add(cand_tid)
                self._bench_buy_locked[i] = False
                self._reset_bench_streaks(i)

    def _reconcile_bench_empty(
        self,
        obs: ScreenObservation,
        need: int,
        *,
        protect_high_stars: bool = False,
    ) -> None:
        count = min(BENCH_SIZE, len(obs.bench_slots))
        for i in range(count):
            if self._swap_unreadable(i):
                continue
            reading = obs.bench_slots[i]
            if reading.occupied:
                continue
            mem = self.state.bench[i]
            move = self._pending_board_move
            waiting_for_move = move is not None and move.target == i and mem is move.moved
            no_formation = (
                need > 1 and self._bench_buy_locked[i] and not obs.board_slots
                and obs.team_deployed != 0 and not any(s.occupied for s in obs.bench_slots)
            )
            if waiting_for_move or no_formation:
                # A missing formation is not sale evidence for a tracked purchase.
                # Explicit sales, force-resync and the next round clear this guard.
                self._bench_empty_streak[i] = 0
                continue
            self._bench_appear_streak[i] = 0
            self._bench_appear_sig[i] = None
            self._bench_star_streak[i] = 0
            self._bench_pending_stars[i] = None
            self._bench_id_streak[i] = 0
            self._bench_pending_id[i] = None
            self._bench_item_streak[i] = 0
            if mem is not None:
                if protect_high_stars and mem.stars >= 3:
                    self._bench_empty_streak[i] = 0
                    continue
                slot_need = max(need, 4) if (obs.mode == ScreenMode.DEPLOY and mem.stars >= 4 and need > 1) else need
                self._bench_empty_streak[i] += 1
                if self._bench_empty_streak[i] >= slot_need:
                    if (
                        obs.mode == ScreenMode.DEPLOY
                        and not self._was_unit_popup_open
                        and (
                            _is_known_troop(mem.troop_id)
                            or mem.stars >= 2
                            or (mem.item_id is not None and mem.item_id != "unknown_item")
                        )
                    ):
                        self._recently_vacated_bench.append(
                            [mem, 4, self._bench_buy_locked[i], i]
                        )
                    self.state.bench[i] = None
                    self._bench_buy_locked[i] = False
                    self._bench_item_from_board[i] = False
                    self._bench_empty_streak[i] = 0
            else:
                self._bench_empty_streak[i] = 0

    def _contradicted(self, seen: tuple, mem: OwnedUnit, reading: SlotReading, reading_tid: str,
                      obs: ScreenObservation, **here) -> tuple[tuple, OwnedUnit | None]:
        """Give up a remembered unit when the screen keeps showing another one.

        The name and the star rules each wait for the other one to agree, so a wrong 3* entry would
        stay for the rest of the match and every drag of it would be refused. In 12 recorded cases
        that lasted, on the board, the screen was right every time.

        Returns the new (reading, frames) pair and the unit to remember instead, if it is time."""
        other = (reading_tid, reading.stars)
        if not (obs.mode == ScreenMode.DEPLOY and _is_known_troop(reading_tid) and _is_known_troop(mem.troop_id)
                and reading.stars and reading_tid != mem.troop_id and reading.stars != mem.stars
                and not self._has_unmerged_duplicate_copy(reading_tid, reading.stars, obs, **here)):
            return (None, 0), None
        n = seen[1] + 1 if seen[0] == other else 1
        if n < _CONTRADICTION_STREAK:
            return (other, n), None
        if reading_tid in QUEST_UNLOCK_TROOP_IDS:
            self.state.unlocked_quest_troops.add(reading_tid)
        return (None, 0), OwnedUnit(reading_tid, reading.stars, "unknown_item" if reading.has_item else None)

    def _replace_contradicted_bench_unit(self, i: int, mem: OwnedUnit, reading: SlotReading,
                                         reading_tid: str, obs: ScreenObservation) -> bool:
        self._bench_other[i], unit = self._contradicted(self._bench_other[i], mem, reading, reading_tid, obs,
                                                        exclude_bench=i)
        if unit is None:
            return False
        self.state.bench[i] = unit
        self._bench_buy_locked[i] = self._bench_item_from_board[i] = False
        self._reset_bench_streaks(i)
        return True

    def _replace_contradicted_board_unit(self, coord: HexCoord, mem: OwnedUnit, reading: SlotReading,
                                         reading_tid: str, obs: ScreenObservation) -> bool:
        self._board_other[coord], unit = self._contradicted(self._board_other.get(coord, (None, 0)), mem, reading,
                                                            reading_tid, obs, exclude_board=coord)
        if unit is None:
            return False
        if reading.has_item and mem.item_id:
            unit.item_id = mem.item_id
        self.state.board[coord] = unit
        self._board_buy_locked.discard(coord)
        self._reset_board_streaks(coord)
        return True

    def _move_reward_to_seen_slot(self, obs: ScreenObservation) -> None:
        """Put a quest recruit where the screen shows it.

        The quest screen covers the bench, so the reward was booked in the first slot free in memory.
        A gift that nobody saw yet can lie there. The reward then stands one slot further and would be
        counted a second time and merged with itself."""
        if self._blind_reward is None or obs.mode != ScreenMode.DEPLOY:
            return
        slot, unit = self._blind_reward
        read = lambda i: obs.bench_slots[i] if i < len(obs.bench_slots) else SlotReading()
        name = lambda i: _norm_token(read(i).troop_id)
        if self.state.bench[slot] is not unit:
            self._blind_reward = None
            return
        if not read(slot).occupied or not _is_known_troop(name(slot)):
            return
        if name(slot) == unit.troop_id:
            self._blind_reward = None
            return
        for i in range(BENCH_SIZE):
            if self.state.bench[i] is None and (name(i), read(i).stars) == (unit.troop_id, unit.stars):
                self.state.bench[i], self.state.bench[slot] = unit, None
                self._blind_reward = None
                self._bench_buy_locked[i], self._bench_buy_locked[slot] = self._bench_buy_locked[slot], False
                self._reset_bench_streaks(i)
                self._reset_bench_streaks(slot)
                return

    def _reconcile_bench_occupied(self, obs: ScreenObservation, need: int) -> None:
        self._move_reward_to_seen_slot(obs)
        count = min(BENCH_SIZE, len(obs.bench_slots))
        for i in range(count):
            if self._swap_unreadable(i):
                continue
            reading = obs.bench_slots[i]
            if not reading.occupied:
                continue
            mem = self.state.bench[i]
            reading_tid = _norm_token(reading.troop_id)

            self._bench_empty_streak[i] = 0
            if (self._hidden_buy is not None and self._hidden_buy[0] == i and mem is not None
                    and not _is_known_troop(mem.troop_id)):
                continue            # `_name_hidden_purchase` wants two agreeing frames.
            if mem is None:
                if (
                    reading_tid in _get_board_modifier_ids()
                    or reading_tid == "unknown_quest"
                ):
                    self._bench_appear_streak[i] = 0
                    self._bench_appear_sig[i] = None
                    continue
                tid = reading_tid if reading_tid else "unknown"
                stars = (
                    reading.stars
                    if (reading.stars is not None and 1 <= reading.stars <= 4)
                    else 1
                )
                prev_sig = self._bench_appear_sig[i]
                if prev_sig is not None and prev_sig[1] == stars and (
                    prev_sig[0] == tid
                    or prev_sig[0] == "unknown"
                    or tid == "unknown"
                ):
                    merged_tid = tid if _is_known_troop(tid) else prev_sig[0]
                    self._bench_appear_sig[i] = (merged_tid, stars)
                    self._bench_appear_streak[i] += 1
                else:
                    self._bench_appear_sig[i] = (tid, stars)
                    self._bench_appear_streak[i] = 1

                battle_mode = obs.mode == ScreenMode.BATTLE
                if battle_mode and not _is_known_troop(self._bench_appear_sig[i][0]):  # type: ignore[index]
                    # Bench HP bars are hidden in BATTLE: cyan spell/dash effects can fake an
                    # occupied slot.  Never materialise an *unidentified* bench unit mid-battle.
                    continue
                if self._bench_appear_streak[i] >= (max(need, 3) if battle_mode else need):
                    final_tid, final_stars = self._bench_appear_sig[i]  # type: ignore[misc]
                    transferred_res = (
                        self._pop_matching_vacated_with_lock(
                            self._recently_vacated_board,
                            observed_tid=final_tid,
                            stars=final_stars,
                            reading_stars=reading.stars,
                            has_item=reading.has_item,
                        )
                        if obs.mode == ScreenMode.DEPLOY
                        else None
                    )
                    if (transferred_res is None and obs.mode == ScreenMode.DEPLOY
                            and _is_known_troop(final_tid) and reading.stars is not None):
                        # A short dropout can hide a confirmed bench move. Reuse only
                        # the same slot, exact identity and tier within the existing TTL.
                        for pos in reversed(range(len(self._recently_vacated_bench))):
                            entry = self._recently_vacated_bench[pos]
                            prev = entry[0]
                            if (len(entry) > 3 and entry[3] == i and isinstance(prev, OwnedUnit)
                                    and prev.troop_id == final_tid and prev.stars == final_stars):
                                transferred_res = (prev, bool(entry[2]))
                                self._recently_vacated_bench.pop(pos)
                                break
                    if transferred_res is not None:
                        transferred, transferred_locked = transferred_res
                        if reading.stars is None and transferred_locked:
                            # A hidden star badge is not evidence of a one-star unit.
                            final_stars = transferred.stars
                        use_tid = (
                            final_tid
                            if _is_known_troop(final_tid)
                            else transferred.troop_id
                        )
                        pop_item_now = (
                            transferred.item_id is not None
                            and not reading.has_item
                            and (
                                _norm_token(getattr(self.state, "ruler", None)) == "dagger_duchess"
                                or obs.has_inventory_item
                                or bool(_norm_token(obs.inventory_item_id))
                            )
                        )
                        if pop_item_now:
                            # Inventory is reconciled before the two-frame board transfer.
                            # The visible icon and this return are one event, not two.
                            already_seen = (
                                (obs.has_inventory_item or obs.inventory_item_id)
                                and self.state.inventory_item_id in (transferred.item_id, "unknown_item")
                            )
                            if already_seen:
                                self.state.inventory_item_id = transferred.item_id
                            else:
                                self._return_item_to_inventory(transferred.item_id)
                            use_item = None
                            from_board_item = False
                        else:
                            use_item = (
                                transferred.item_id
                                if transferred.item_id is not None
                                else ("unknown_item" if reading.has_item else None)
                            )
                            from_board_item = (
                                transferred.item_id is not None and not reading.has_item
                            )
                        use_locked = transferred_locked and use_tid == transferred.troop_id
                    else:
                        use_tid = final_tid
                        use_item = "unknown_item" if reading.has_item else None
                        use_locked = False
                        from_board_item = False

                    if _is_known_troop(use_tid) and self._has_unmerged_duplicate_copy(
                        use_tid, final_stars, obs, exclude_bench=i
                    ):
                        if (
                            transferred_res is not None
                            and _is_known_troop(transferred_res[0].troop_id)
                            and not self._has_unmerged_duplicate_copy(
                                transferred_res[0].troop_id,
                                final_stars,
                                obs,
                                exclude_bench=i,
                            )
                        ):
                            use_tid = transferred_res[0].troop_id
                            use_locked = transferred_res[1]
                        else:
                            use_tid = "unknown"
                            use_locked = False

                    if battle_mode and final_stars >= 3:
                        final_stars = 1
                    new_unit = OwnedUnit(
                        troop_id=use_tid,
                        stars=final_stars,
                        item_id=use_item,
                        pool_copies=_transferred_copies(transferred_res, use_tid, final_stars),
                    )
                    if (
                        transferred_res is not None
                        and transferred_res[0].troop_id == use_tid
                    ):
                        _copy_vision_star_tracking(transferred_res[0], new_unit)
                    if (
                        obs.mode == ScreenMode.DEPLOY
                        and reading.stars is not None
                        and reading.stars == final_stars
                    ):
                        _record_vision_confirmed_stars(new_unit, final_stars)
                    self.state.bench[i] = new_unit
                    self._bench_buy_locked[i] = use_locked
                    self._bench_item_from_board[i] = from_board_item
                    if use_tid in QUEST_UNLOCK_TROOP_IDS:
                        self.state.unlocked_quest_troops.add(use_tid)
                    self._bench_appear_streak[i] = 0
                    self._bench_appear_sig[i] = None
                continue

            self._bench_appear_streak[i] = 0
            self._bench_appear_sig[i] = None
            if self._replace_contradicted_bench_unit(i, mem, reading, reading_tid, obs):
                continue

            if obs.mode == ScreenMode.BATTLE:
                # Never upgrade or change bench unit stars from vision readings during BATTLE
                # (bench HP bars are hidden and combat VFX cause phantom 3*/4* spikes).
                self._bench_star_streak[i] = 0
                self._bench_pending_stars[i] = None
            elif (
                obs.mode == ScreenMode.DEPLOY
                and reading.stars is not None
                and 1 <= reading.stars <= 4
                and reading.stars == mem.stars
            ):
                self._bench_star_streak[i] = 0
                self._bench_pending_stars[i] = None
                if (
                    not _is_known_troop(reading_tid)
                    or not _is_known_troop(mem.troop_id)
                    or reading_tid == mem.troop_id
                ):
                    _record_vision_confirmed_stars(mem, mem.stars)
            elif (
                obs.mode == ScreenMode.DEPLOY
                and reading.stars is not None
                and 1 <= reading.stars <= 4
                and reading.stars != mem.stars
            ):
                exact_tid_match = (
                    _is_known_troop(mem.troop_id)
                    and _is_known_troop(reading_tid)
                    and reading_tid == mem.troop_id
                )
                if reading.stars > mem.stars and reading.stars >= 3:
                    # Vision-only upgrades to >=3* require consecutive consistent DEPLOY readings
                    # matching troop_id and star level (never single-frame jumps).
                    tid_ok_for_high_up = exact_tid_match or (
                        not _is_known_troop(mem.troop_id) and _is_known_troop(reading_tid)
                    )
                    if not tid_ok_for_high_up:
                        self._bench_star_streak[i] = 0
                        self._bench_pending_stars[i] = None
                    else:
                        if self._bench_pending_stars[i] == reading.stars:
                            self._bench_star_streak[i] += 1
                        else:
                            self._bench_pending_stars[i] = reading.stars
                            self._bench_star_streak[i] = 1
                        if self._bench_star_streak[i] >= _VISION_HIGH_STAR_UPGRADE_STREAK:
                            mem.stars = reading.stars
                            _record_vision_confirmed_stars(mem, reading.stars)
                            self._bench_star_streak[i] = 0
                            self._bench_pending_stars[i] = None
                elif reading.stars < mem.stars:
                    if exact_tid_match:
                        _record_vision_contradicted_stars(mem, reading.stars)
                    if (
                        _is_known_troop(mem.troop_id)
                        and self._has_unmerged_duplicate_copy(
                            mem.troop_id, reading.stars, obs, exclude_bench=i
                        )
                    ):
                        self._bench_star_streak[i] = 0
                        self._bench_pending_stars[i] = None
                    elif (
                        mem.stars >= 3
                        and not exact_tid_match
                        and reading.stars != mem.stars - 1
                    ):
                        # Multi-tier drop without exact troop_id match is rejected (occlusion/noise).
                        self._bench_star_streak[i] = 0
                        self._bench_pending_stars[i] = None
                    else:
                        if self._bench_pending_stars[i] == reading.stars:
                            self._bench_star_streak[i] += 1
                        else:
                            self._bench_pending_stars[i] = reading.stars
                            self._bench_star_streak[i] = 1
                        if mem.stars >= 3:
                            star_need = (
                                _VISION_STAR_DOWNGRADE_STREAK
                                if exact_tid_match
                                else 12
                            )
                        else:
                            # Never allow force=True (need==1) to downgrade a >=2* bench unit on 1 noisy frame.
                            star_need = 4
                        if self._bench_star_streak[i] >= star_need:
                            mem.stars = reading.stars
                            if exact_tid_match:
                                _reset_vision_confirmed_stars(mem, reading.stars)
                            else:
                                _clear_vision_star_tracking(mem)
                            self._bench_star_streak[i] = 0
                            self._bench_pending_stars[i] = None
                else:
                    # Upward upgrade to 2* (1* -> 2*)
                    if self._bench_pending_stars[i] == reading.stars:
                        self._bench_star_streak[i] += 1
                    else:
                        self._bench_pending_stars[i] = reading.stars
                        self._bench_star_streak[i] = 1
                    star_need = 1 if need == 1 else need
                    if self._bench_star_streak[i] >= star_need:
                        mem.stars = reading.stars
                        if (
                            not _is_known_troop(reading_tid)
                            or not _is_known_troop(mem.troop_id)
                            or reading_tid == mem.troop_id
                        ):
                            _record_vision_confirmed_stars(mem, reading.stars)
                        self._bench_star_streak[i] = 0
                        self._bench_pending_stars[i] = None
            else:
                self._bench_star_streak[i] = 0
                self._bench_pending_stars[i] = None

            bench_star_flicker_drop = (
                mem.stars >= 3
                and reading.stars is not None
                and 1 <= reading.stars < mem.stars
            )
            # Upgrade unknown -> known immediately, but debounce known -> different_known
            # (with stronger protection for slots populated/merged via shop/quest) and
            # never assign a duplicate (troop_id, stars) for stars 1..3 with no merge occurring.
            if (
                not bench_star_flicker_drop
                and _is_known_troop(reading_tid)
                and reading_tid != mem.troop_id
            ):
                if self._has_unmerged_duplicate_copy(
                    reading_tid, mem.stars, obs, exclude_bench=i
                ):
                    self._bench_id_streak[i] = 0
                    self._bench_pending_id[i] = None
                elif not _is_known_troop(mem.troop_id):
                    mem.troop_id = reading_tid
                    if mem.troop_id in QUEST_UNLOCK_TROOP_IDS:
                        self.state.unlocked_quest_troops.add(mem.troop_id)
                        self._confirmed_quest_unlocks.add(mem.troop_id)
                    self._bench_id_streak[i] = 0
                    self._bench_pending_id[i] = None
                else:
                    if self._bench_pending_id[i] == reading_tid:
                        self._bench_id_streak[i] += 1
                    else:
                        self._bench_pending_id[i] = reading_tid
                        self._bench_id_streak[i] = 1
                    arrow_proves_id = (
                        any(
                            _norm_token(o.troop_id) == reading_tid and o.has_upgrade_arrow
                            for o in obs.shop
                        )
                        and not self._owns_mergeable_copy(reading_tid)
                    )
                    if need == 1 and mem.stars < 3:
                        id_need = 1
                    elif arrow_proves_id:
                        id_need = need
                    elif self._bench_buy_locked[i] or mem.stars >= 3:
                        id_need = max(need, 6)
                    else:
                        id_need = max(need, 4)
                    if self._bench_id_streak[i] >= id_need:
                        mem.troop_id = reading_tid
                        _clear_vision_star_tracking(mem)
                        if mem.troop_id in QUEST_UNLOCK_TROOP_IDS:
                            self.state.unlocked_quest_troops.add(mem.troop_id)
                            self._confirmed_quest_unlocks.add(mem.troop_id)
                        self._bench_buy_locked[i] = False
                        self._bench_id_streak[i] = 0
                        self._bench_pending_id[i] = None
            else:
                self._bench_id_streak[i] = 0
                self._bench_pending_id[i] = None

            if reading.has_item and mem.item_id is None:
                self._bench_item_streak[i] += 1
                if self._bench_item_streak[i] >= need:
                    if self._recently_cleared_inventory_item is not None:
                        mem.item_id = self._recently_cleared_inventory_item[0]
                        self._recently_cleared_inventory_item = None
                    else:
                        mem.item_id = "unknown_item"
                    self._bench_item_streak[i] = 0
            else:
                self._bench_item_streak[i] = 0

    def _reconcile_bench(self, obs: ScreenObservation, need: int) -> None:
        self._reconcile_bench_empty(obs, need)
        self._reconcile_bench_occupied(obs, need)

    def _default_modifier_tid(self, reading_tid: str = "") -> str:
        modifier_ids = _get_board_modifier_ids()
        if reading_tid in modifier_ids:
            return reading_tid
        if self._pending_trait_dummy > 0:
            self._pending_trait_dummy -= 1
            return "trait_dummy"
        if self.state.arena_modifier == "building_training":
            return "mortar"
        if self.state.arena_modifier == "trait_dummy":
            return "trait_dummy"
        return "elixir_collector"

    def _prune_unconfirmed_quest_unlock(self, troop_id: str) -> None:
        if (
            troop_id not in QUEST_UNLOCK_TROOP_IDS
            or troop_id in self._confirmed_quest_unlocks
        ):
            return
        still_owned = any(
            u.troop_id == troop_id for u in self.state.board.values()
        ) or any(
            u is not None and u.troop_id == troop_id for u in self.state.bench
        )
        if not still_owned:
            self.state.unlocked_quest_troops.discard(troop_id)

    def _promote_hex_to_modifier(
        self,
        coord: HexCoord,
        obs: ScreenObservation,
        *,
        immovable: bool = False,
    ) -> None:
        prev = self.state.board.pop(coord, None)
        self._board_buy_locked.discard(coord)
        self._confirmed_troop_hexes.discard(coord)
        self._reset_board_streaks(coord)
        if immovable:
            self._immovable_board_hexes.add(coord)
        sr = obs.board_slots.get(coord)
        r_tid = _norm_token(sr.troop_id) if sr is not None else ""
        mod_tid = self._default_modifier_tid(r_tid)
        mod_stars = (
            int(sr.stars)
            if (sr is not None and sr.stars is not None and 1 <= sr.stars <= 4)
            else (max(1, min(4, int(prev.stars))) if prev is not None else 1)
        )
        self._board_modifiers[coord] = OwnedUnit(
            troop_id=mod_tid, stars=mod_stars, item_id=None
        )
        if prev is not None:
            self._prune_unconfirmed_quest_unlock(prev.troop_id)

    def _begin_bench_swap(self, coord: HexCoord, slot: int) -> None:
        board, bench = self.state.board.get(coord), self.state.bench[slot]
        if (board is None or bench is None or not _is_known_troop(board.troop_id)
                or not _is_known_troop(bench.troop_id)
                or (board.troop_id, board.stars) == (bench.troop_id, bench.stars)):
            return
        self._bench_swap = _BenchSwap(
            self.state.round_number, coord, slot, board, bench, board.item_id,
            (coord in self._board_buy_locked, self._bench_buy_locked[slot]),
            coord in self._confirmed_troop_hexes, self._bench_item_from_board[slot],
        )

    def _verify_bench_swap(self, obs: ScreenObservation, need: int) -> None:
        swap = self._bench_swap
        if swap is None:
            return
        coord, slot = swap.coord, swap.slot
        board, bench = self.state.board.get(coord), self.state.bench[slot]
        if self.state.round_number != swap.round_number or not (
            (board is swap.on_board and bench is swap.benched)
            or (board is swap.benched and bench is swap.on_board)
        ):
            self._bench_swap = None
            return
        left = obs.board_slots.get(coord)
        right = obs.bench_slots[slot] if slot < len(obs.bench_slots) else None
        a, b = (board.troop_id, board.stars), (bench.troop_id, bench.stars)
        seen = None
        if left and left.occupied and right and right.occupied and not obs.damage_panel_open:
            seen = ((_norm_token(left.troop_id), left.stars), (_norm_token(right.troop_id), right.stars))
        if seen not in ((a, b), (b, a)):
            complete = seen is not None and all(
                _is_known_troop(tid) and stars is not None for tid, stars in seen
            )
            fewer = (
                not obs.damage_panel_open and obs.team_deployed is not None
                and obs.team_deployed < len(self.state.board)
                and obs.team_deployed == sum(s.occupied for s in obs.board_slots.values())
            )
            # Let the normal two-frame vacancy debounce start on the first
            # confirmed count decrease; a second debounce would lose a transfer.
            missing_bench = (
                need == 1 and not obs.damage_panel_open and left and left.occupied
                and right is not None and not right.occupied
            )
            swap.withheld = not (fewer or missing_bench)
            swap.conflicts = swap.conflicts + 1 if complete or fewer or missing_bench else 0
            if swap.conflicts >= need:
                self._bench_swap = None
            return
        swap.withheld = False
        swap.conflicts = 0
        if seen == (a, b):
            return
        original = bench is swap.on_board
        if original:
            if swap.board_item and bench.item_id is None:
                self._undo_return_item_to_inventory(swap.board_item)
                bench.item_id = swap.board_item
            self._bench_item_from_board[slot] = swap.from_board
        else:
            self._detach_benched_board_item(board, slot)
        self.state.board[coord], self.state.bench[slot] = bench, board
        board_locked, self._bench_buy_locked[slot] = swap.locked if original else swap.locked[::-1]
        if board_locked:
            self._board_buy_locked.add(coord)
        else:
            self._board_buy_locked.discard(coord)
        if not original or swap.confirmed:
            self._confirmed_troop_hexes.add(coord)
        else:
            self._confirmed_troop_hexes.discard(coord)
        self._reset_board_streaks(coord)
        self._reset_bench_streaks(slot)

    def _verify_board_swap(self, obs: ScreenObservation, need: int) -> None:
        # A per-cell rename would create a duplicate and is correctly vetoed.
        # When BOTH readings are the exact reverse, swap whole objects instead.
        swap = self._board_swap
        if swap is None:
            return
        a, b = swap.source, swap.target
        x, y = self.state.board.get(a), self.state.board.get(b)
        if self.state.round_number != swap.round_number or x is None or y is None or not (
            (x is swap.first and y is swap.second) or (x is swap.second and y is swap.first)
        ):
            self._board_swap = None
            return
        left, right = obs.board_slots.get(a), obs.board_slots.get(b)
        kx, ky = (x.troop_id, x.stars), (y.troop_id, y.stars)
        seen = None
        if left and left.occupied and right and right.occupied and not obs.damage_panel_open:
            seen = ((_norm_token(left.troop_id), left.stars), (_norm_token(right.troop_id), right.stars))
        if seen not in ((kx, ky), (ky, kx)):
            # Missing endpoints are not contradictory evidence. Debounce only
            # complete conflicting reads or a confirmed count decrease.
            complete = seen is not None and all(
                _is_known_troop(tid) and stars is not None for tid, stars in seen
            )
            fewer = (
                not obs.damage_panel_open and obs.team_deployed is not None
                and obs.team_deployed < len(self.state.board)
                and obs.team_deployed == sum(s.occupied for s in obs.board_slots.values())
            )
            swap.withheld = True
            swap.conflicts = swap.conflicts + 1 if complete or fewer else 0
            if swap.conflicts >= need:
                self._board_swap = None
            return
        swap.withheld = False
        swap.conflicts = 0
        if seen == (kx, ky):
            return
        self.state.board[a], self.state.board[b] = y, x
        original = y is swap.first
        for i, coord in enumerate((a, b)):
            if not original or swap.was_locked[i]:
                self._board_buy_locked.add(coord)
            else:
                self._board_buy_locked.discard(coord)
            if not original or swap.was_confirmed[i]:
                self._confirmed_troop_hexes.add(coord)
            else:
                self._confirmed_troop_hexes.discard(coord)
            self._reset_board_streaks(coord)

    def _follow_exchanged_units(self, obs: ScreenObservation, force: bool) -> None:
        """Own units that changed places without a gesture in our records.

        The rename of a single cell must refuse this: the unit it sees is still recorded elsewhere. The memory
        then stayed wrong until the end of the round. When the cells that disagree hold exactly the units that
        the screen shows there in another order, the whole objects follow the screen."""
        cells = {**self.state.board, **{i: u for i, u in enumerate(self.state.bench) if u is not None}}
        key = lambda c: (cells[c].troop_id, cells[c].stars)
        wrong = {}
        if not obs.damage_panel_open:
            for c in cells:
                r = obs.board_slots.get(c) if not isinstance(c, int) else (
                    obs.bench_slots[c] if c < len(obs.bench_slots) else None)
                if r is None or not r.occupied or not r.stars or not _is_known_troop(cells[c].troop_id):
                    continue
                seen = (_norm_token(r.troop_id), r.stars)
                if seen != key(c) and _is_known_troop(seen[0]):
                    wrong[c] = seen
        while True:
            have, show = Counter(map(key, wrong)), Counter(wrong.values())
            if have == show:
                break
            kept = {c: seen for c, seen in wrong.items() if seen in have and key(c) in show}
            wrong = kept if len(kept) < len(wrong) else {}
        reads = self._exchange_seen[1] + 1 if wrong and wrong == self._exchange_seen[0] else 1
        self._exchange_seen = (wrong, reads)
        if not wrong or reads < (1 if force else _EXCHANGE_STREAK):
            return
        self._exchange_seen = ({}, 0)
        self._board_swap = self._bench_swap = None
        locked = {c: self._bench_buy_locked[c] if isinstance(c, int) else c in self._board_buy_locked for c in wrong}
        given = {c: self._bench_item_from_board[c] for c in wrong if isinstance(c, int)}
        source, left = {}, list(wrong)
        for c, seen in wrong.items():
            source[c] = next(s for s in left if key(s) == seen)
            left.remove(source[c])
        units = {c: cells[s] for c, s in source.items()}
        for c, unit in units.items():
            if isinstance(c, int):
                self.state.bench[c] = unit
                self._bench_buy_locked[c] = locked[source[c]]
                self._bench_item_from_board[c] = given.get(source[c], False)
                if not isinstance(source[c], int):
                    self._detach_benched_board_item(unit, c)
                self._reset_bench_streaks(c)
            else:
                self.state.board[c] = unit
                self._confirmed_troop_hexes.add(c)
                if locked[source[c]]:
                    self._board_buy_locked.add(c)
                else:
                    self._board_buy_locked.discard(c)
                self._reset_board_streaks(c)

    def _swap_unreadable(self, cell: HexCoord | int) -> bool:
        """A cell or a reserve slot whose exchange is not settled: no rule for a single cell may judge it yet."""
        swap = self._board_swap
        cross = self._bench_swap
        return bool(cell in self._exchange_seen[0]
                    or (swap and swap.withheld and cell in (swap.source, swap.target))
                    or (cross and cross.withheld and cell in (cross.coord, cross.slot)))

    def _verify_pending_board_move(self, obs: ScreenObservation) -> None:
        move = self._pending_board_move
        if move is None or obs.damage_panel_open or obs.unit_popup_open:
            return
        src, dst = move.source, move.target
        if not obs.board_slots and obs.team_deployed != 0:
            return  # A dropped board read is not confirmation.
        if isinstance(dst, int):
            if dst >= len(obs.bench_slots):
                return
            dst_read = obs.bench_slots[dst]
            current = self.state.bench[dst]
        else:
            dst_read = obs.board_slots.get(dst)
            current = self.state.board.get(dst)
        src_read = obs.board_slots.get(src)
        if not (src_read and src_read.occupied) and not (dst_read and dst_read.occupied):
            return  # Neither endpoint is readable yet.
        self._pending_board_move = None
        if not (src_read and src_read.occupied) or (dst_read and dst_read.occupied):
            self._immovable_hex_attempts.pop(src, None)
            return

        # A later sale, replacement or merge supersedes the pending move.
        original = move.original
        if (current is not move.moved or src in self.state.board
                or current.stars != original.stars or current.troop_id != original.troop_id):
            return
        if isinstance(dst, int):
            if original.item_id and current.item_id is None:
                self._undo_return_item_to_inventory(original.item_id)
            self.state.bench[dst] = None
            self._bench_buy_locked[dst] = False
            self._bench_item_from_board[dst] = False
            self._reset_bench_streaks(dst)
        else:
            del self.state.board[dst]
            self._board_buy_locked.discard(dst)
            self._confirmed_troop_hexes.discard(dst)
            self._reset_board_streaks(dst)

        # Only unresolved phantoms are candidates for the immovable-building heuristic.
        known_source = _is_known_troop(original.troop_id) and (
            move.buy_locked or move.confirmed or _norm_token(src_read.troop_id) == original.troop_id
        )
        if known_source:
            self._immovable_hex_attempts.pop(src, None)
        else:
            attempts = self._immovable_hex_attempts.get(src, 0) + 1
            self._immovable_hex_attempts[src] = attempts
            if attempts >= 2:
                self._promote_hex_to_modifier(src, obs, immovable=True)
                return
        if src not in self._board_modifiers:
            self.state.board[src] = original
            if move.buy_locked:
                self._board_buy_locked.add(src)
            if move.confirmed:
                self._confirmed_troop_hexes.add(src)
            self._reset_board_streaks(src)

    def _reconcile_excess_board_vs_deployed(
        self, obs: ScreenObservation, need: int
    ) -> None:
        if (
            obs.mode != ScreenMode.DEPLOY
            or obs.unit_popup_open
            or obs.damage_panel_open
            or not obs.board_slots
            or obs.team_deployed is None
            or obs.team_deployed < 0
        ):
            self._excess_board_streak = 0
            return

        modifier_ids = _get_board_modifier_ids()
        occupied_non_mod = [
            c
            for c, sr in obs.board_slots.items()
            if sr.occupied
            and c not in self._board_modifiers
            and _norm_token(sr.troop_id) not in modifier_ids
            and _norm_token(sr.troop_id) != "unknown_quest"
        ]

        if (
            obs.team_deployed > 0
            and len(self.state.board) == obs.team_deployed
            and len(occupied_non_mod) == obs.team_deployed
            and all(
                obs.board_slots.get(c, SlotReading(occupied=False)).occupied
                for c in self.state.board
            )
        ):
            for c, u in self.state.board.items():
                if _is_known_troop(u.troop_id):
                    self._confirmed_troop_hexes.add(c)
            self._excess_board_streak = 0
            return

        building_context = (
            self.state.arena_modifier in ("building_training", "trait_dummy")
            or _norm_token(getattr(obs, "arena_modifier", None))
            in ("building_training", "trait_dummy")
            or self._pending_trait_dummy > 0
        )
        if obs.team_deployed == 0 and not building_context:
            has_unverified_or_immovable = any(
                not _is_known_troop(u.troop_id)
                or self._immovable_hex_attempts.get(c, 0) >= 2
                for c, u in self.state.board.items()
            )
            if not has_unverified_or_immovable:
                self._excess_board_streak = 0
                return

        if max(len(self.state.board), len(occupied_non_mod)) <= obs.team_deployed:
            self._excess_board_streak = 0
            return

        self._excess_board_streak += 1
        if self._excess_board_streak < max(2, need) or len(self.state.board) <= obs.team_deployed:
            return

        shop_arrow_tids = {
            _norm_token(o.troop_id)
            for o in obs.shop
            if o.has_upgrade_arrow and _is_known_troop(_norm_token(o.troop_id))
        }

        excess = len(self.state.board) - obs.team_deployed
        while excess > 0 and len(self.state.board) > obs.team_deployed:
            candidates: list[tuple[tuple[object, ...], HexCoord]] = []
            for c, u in self.state.board.items():
                sr = obs.board_slots.get(c)
                if sr is None or not sr.occupied:
                    continue
                immov = self._immovable_hex_attempts.get(c, 0)
                is_confirmed = c in self._confirmed_troop_hexes and _is_known_troop(
                    u.troop_id
                )
                if is_confirmed and immov < 2:
                    if not (
                        building_context
                        and excess == 1
                        and u.stars < 3
                        and u.item_id is None
                        and not sr.has_item
                    ):
                        continue

                other_same_tid = any(
                    oc != c and _norm_token(ou.troop_id) == _norm_token(u.troop_id)
                    for oc, ou in self.state.board.items()
                ) or any(
                    bu is not None
                    and _norm_token(bu.troop_id) == _norm_token(u.troop_id)
                    for bu in self.state.bench
                )
                arrow_proves_hex = (
                    _norm_token(u.troop_id) in shop_arrow_tids and not other_same_tid
                )
                r_tid = _norm_token(sr.troop_id)
                raw_conf = getattr(sr, "confidence", None)
                conf_val = float(raw_conf) if raw_conf is not None else 1.0
                score = (
                    int(immov >= 2),
                    int(immov >= 1),
                    int(not _is_known_troop(u.troop_id)),
                    int(
                        c not in self._confirmed_troop_hexes
                        and u.item_id is None
                        and not sr.has_item
                    ),
                    int(c not in self._board_buy_locked),
                    int(not arrow_proves_hex),
                    int(
                        u.troop_id in QUEST_UNLOCK_TROOP_IDS
                        and u.troop_id not in self._confirmed_quest_unlocks
                    ),
                    int(not _is_known_troop(r_tid) or r_tid != u.troop_id),
                    -conf_val,
                    int(u.stars < 3 and u.item_id is None),
                    c.row,
                    -abs(c.col - 2),
                )
                candidates.append((score, c))

            if not candidates:
                break
            candidates.sort(key=lambda item: item[0], reverse=True)
            chosen_hex = candidates[0][1]
            self._promote_hex_to_modifier(
                chosen_hex,
                obs,
                immovable=self._immovable_hex_attempts.get(chosen_hex, 0) >= 2,
            )
            excess -= 1

    def _reconcile_board_empty(self, obs: ScreenObservation, need: int) -> bool:
        modifier_ids = _get_board_modifier_ids()
        for coord in list(self.state.board.keys()):
            unit = self.state.board[coord]
            if unit.troop_id in modifier_ids or unit.troop_id == "unknown_quest":
                self._board_modifiers[coord] = OwnedUnit(
                    troop_id=unit.troop_id
                    if unit.troop_id in modifier_ids
                    else self._default_modifier_tid(),
                    stars=max(1, min(4, int(unit.stars))),
                    item_id=None,
                )
                del self.state.board[coord]
                self._board_buy_locked.discard(coord)
                self._confirmed_troop_hexes.discard(coord)
                self._reset_board_streaks(coord)

        if not obs.board_slots:
            if obs.team_deployed == 0:
                self._board_all_empty_streak += 1
                if self._board_all_empty_streak >= need:
                    # An empty last hex may be represented by an empty mapping. Keep
                    # the same transfer provenance as an explicit SlotReading(False).
                    appearing = {
                        (_norm_token(read.troop_id), read.stars)
                        for i, read in enumerate(obs.bench_slots[:BENCH_SIZE])
                        if read.occupied and self.state.bench[i] is None
                    }
                    if appearing and not self._was_unit_popup_open:
                        for coord, unit in self.state.board.items():
                            if (unit.troop_id, unit.stars) in appearing and _is_known_troop(unit.troop_id):
                                self._recently_vacated_board.append(
                                    [unit, 4, coord in self._board_buy_locked, coord]
                                )
                    self.state.board.clear()
                    self._board_buy_locked.clear()
                    self._confirmed_troop_hexes.clear()
                    self._immovable_board_hexes.clear()
                    self._immovable_hex_attempts.clear()
                    self._board_modifiers.clear()
                    self._reset_board_streaks()
                    self._board_all_empty_streak = 0
            else:
                self._board_all_empty_streak = 0
            return False

        self._board_all_empty_streak = 0

        occupied_troop_slots = 0
        has_newly_occupied_troop_hex = False
        for c, sr in obs.board_slots.items():
            if not sr.occupied:
                continue
            sr_tid = _norm_token(sr.troop_id)
            if (
                c in self._board_modifiers
                or sr_tid in modifier_ids
                or sr_tid == "unknown_quest"
            ):
                continue
            occupied_troop_slots += 1
            if c not in self.state.board:
                has_newly_occupied_troop_hex = True

        occluded_underread = (
            obs.mode == ScreenMode.DEPLOY
            and obs.team_deployed is not None
            and obs.team_deployed > 0
            and occupied_troop_slots < obs.team_deployed
            and len(self.state.board) <= obs.team_deployed
            and not has_newly_occupied_troop_hex
            and not self._recently_vacated_board
        )
        board_empty_need = max(need, 6) if occluded_underread else need

        # Pass 1: Process empty hexes first so vacating units are immediately available
        # for passive board->bench, bench->board, and board->board transfers regardless of ordering.
        for coord in _ALL_HEXES:
            reading = obs.board_slots.get(coord, SlotReading(occupied=False))
            if reading.occupied or self._swap_unreadable(coord):
                continue
            mem = self.state.board.get(coord)
            self._board_appear_streak.pop(coord, None)
            self._board_appear_sig.pop(coord, None)
            self._board_star_streak.pop(coord, None)
            self._board_pending_stars.pop(coord, None)
            self._board_id_streak.pop(coord, None)
            self._board_pending_id.pop(coord, None)
            self._board_item_streak.pop(coord, None)
            self._board_item_clear_streak.pop(coord, None)
            self._modifier_appear_streak.pop(coord, None)
            if mem is not None:
                move = self._pending_board_move
                if move is not None and move.target == coord and mem is move.moved:
                    self._board_empty_streak.pop(coord, None)
                    continue
                streak = self._board_empty_streak.get(coord, 0) + 1
                if streak >= board_empty_need:
                    if not self._was_unit_popup_open and (
                        _is_known_troop(mem.troop_id)
                        or (mem.item_id is not None and mem.item_id != "unknown_item")
                    ):
                        self._recently_vacated_board.append(
                            [mem, 4, coord in self._board_buy_locked, coord]
                        )
                    del self.state.board[coord]
                    self._board_buy_locked.discard(coord)
                    self._confirmed_troop_hexes.discard(coord)
                    self._immovable_board_hexes.discard(coord)
                    self._immovable_hex_attempts.pop(coord, None)
                    self._board_empty_streak.pop(coord, None)
                else:
                    self._board_empty_streak[coord] = streak
            else:
                self._board_empty_streak.pop(coord, None)
            if coord in self._board_modifiers:
                mod_empty = self._modifier_empty_streak.get(coord, 0) + 1
                if mod_empty >= need:
                    del self._board_modifiers[coord]
                    self._immovable_board_hexes.discard(coord)
                    self._immovable_hex_attempts.pop(coord, None)
                    self._modifier_empty_streak.pop(coord, None)
                else:
                    self._modifier_empty_streak[coord] = mod_empty
            else:
                self._modifier_empty_streak.pop(coord, None)

        return True

    def _reconcile_board_occupied(self, obs: ScreenObservation, need: int) -> None:
        modifier_ids = _get_board_modifier_ids()
        total_occupied_hexes = sum(
            1 for sr in obs.board_slots.values() if sr.occupied
        )
        vacating_board_count = sum(
            1
            for c in self.state.board
            if not obs.board_slots.get(c, SlotReading(occupied=False)).occupied
        )

        # Pass 2: Process occupied hexes.
        for coord in _ALL_HEXES:
            if self._swap_unreadable(coord):
                continue
            reading = obs.board_slots.get(coord, SlotReading(occupied=False))
            if not reading.occupied:
                continue
            mem = self.state.board.get(coord)

            self._board_empty_streak.pop(coord, None)
            self._modifier_empty_streak.pop(coord, None)

            active_board_len = max(0, len(self.state.board) - vacating_board_count)
            reading_tid = _norm_token(reading.troop_id)
            is_unlabeled = not reading_tid or reading_tid == "unknown"
            can_convert_board_to_modifier = (
                coord not in self.state.board
                or not _is_known_troop(self.state.board[coord].troop_id)
                or obs.team_deployed is None
                or active_board_len > obs.team_deployed
            )
            is_explicit_modifier = (
                (reading_tid in modifier_ids or reading_tid == "unknown_quest")
                and can_convert_board_to_modifier
            )
            is_existing_modifier = (
                coord in self._board_modifiers
                and coord not in self.state.board
                and (
                    not _is_known_troop(reading_tid)
                    or coord in self._immovable_board_hexes
                    or (
                        obs.team_deployed is not None
                        and (
                            active_board_len >= obs.team_deployed
                            or total_occupied_hexes > obs.team_deployed
                        )
                    )
                )
            )
            is_excess_unlabeled = (
                is_unlabeled
                and coord not in self.state.board
                and obs.team_deployed is not None
                and (obs.team_deployed == 0 or active_board_len >= obs.team_deployed)
            )
            is_reclassified_unknown = (
                is_unlabeled
                and coord in self.state.board
                and self.state.board[coord].troop_id == "unknown"
                and obs.team_deployed is not None
                and (obs.team_deployed == 0 or active_board_len > obs.team_deployed)
            )
            if (
                is_explicit_modifier
                or is_existing_modifier
                or is_excess_unlabeled
                or is_reclassified_unknown
            ):
                self._board_appear_streak.pop(coord, None)
                self._board_appear_sig.pop(coord, None)
                self._board_star_streak.pop(coord, None)
                self._board_pending_stars.pop(coord, None)
                self._board_id_streak.pop(coord, None)
                self._board_pending_id.pop(coord, None)
                self._board_item_streak.pop(coord, None)
                self._board_item_clear_streak.pop(coord, None)

                if is_explicit_modifier and coord in self.state.board:
                    if not _is_known_troop(self.state.board[coord].troop_id):
                        del self.state.board[coord]
                        self._board_buy_locked.discard(coord)
                    elif coord not in self._board_buy_locked:
                        streak = self._modifier_appear_streak.get(coord, 0) + 1
                        if streak >= need:
                            del self.state.board[coord]
                            mod_tid = (
                                reading_tid
                                if reading_tid in modifier_ids
                                else (
                                    "mortar"
                                    if self.state.arena_modifier == "building_training"
                                    else "elixir_collector"
                                )
                            )
                            mod_stars = (
                                max(1, min(4, int(reading.stars)))
                                if (reading.stars is not None and 1 <= reading.stars <= 4)
                                else 1
                            )
                            self._board_modifiers[coord] = OwnedUnit(
                                troop_id=mod_tid, stars=mod_stars, item_id=None
                            )
                            self._modifier_appear_streak.pop(coord, None)
                        else:
                            self._modifier_appear_streak[coord] = streak
                        continue
                    else:
                        continue

                if is_reclassified_unknown:
                    streak = self._modifier_appear_streak.get(coord, 0) + 1
                    if streak >= need:
                        del self.state.board[coord]
                        self._board_buy_locked.discard(coord)
                        if self._pending_trait_dummy > 0:
                            mod_tid = "trait_dummy"
                            self._pending_trait_dummy -= 1
                        elif self.state.arena_modifier == "building_training":
                            mod_tid = "mortar"
                        else:
                            mod_tid = "elixir_collector"
                        mod_stars = (
                            max(1, min(4, int(reading.stars)))
                            if (reading.stars is not None and 1 <= reading.stars <= 4)
                            else 1
                        )
                        self._board_modifiers[coord] = OwnedUnit(
                            troop_id=mod_tid, stars=mod_stars, item_id=None
                        )
                        self._modifier_appear_streak.pop(coord, None)
                    else:
                        self._modifier_appear_streak[coord] = streak
                    continue

                if coord in self._board_modifiers:
                    if reading_tid in modifier_ids:
                        self._board_modifiers[coord].troop_id = reading_tid
                    if reading.stars is not None and 1 <= reading.stars <= 4:
                        self._board_modifiers[coord].stars = int(reading.stars)
                    self._modifier_appear_streak.pop(coord, None)
                else:
                    streak = self._modifier_appear_streak.get(coord, 0) + 1
                    if streak >= need:
                        if reading_tid in modifier_ids:
                            mod_tid = reading_tid
                        elif self._pending_trait_dummy > 0:
                            mod_tid = "trait_dummy"
                            self._pending_trait_dummy -= 1
                        elif self.state.arena_modifier == "building_training":
                            mod_tid = "mortar"
                        else:
                            mod_tid = "elixir_collector"
                        mod_stars = (
                            max(1, min(4, int(reading.stars)))
                            if (reading.stars is not None and 1 <= reading.stars <= 4)
                            else 1
                        )
                        self._board_modifiers[coord] = OwnedUnit(
                            troop_id=mod_tid, stars=mod_stars, item_id=None
                        )
                        self._modifier_appear_streak.pop(coord, None)
                    else:
                        self._modifier_appear_streak[coord] = streak
                continue

            self._modifier_appear_streak.pop(coord, None)

            if mem is None:
                tid = reading_tid if reading_tid else "unknown"
                stars = (
                    reading.stars
                    if (reading.stars is not None and 1 <= reading.stars <= 4)
                    else 1
                )
                prev_sig = self._board_appear_sig.get(coord)
                if prev_sig is not None and prev_sig[1] == stars and (
                    prev_sig[0] == tid
                    or prev_sig[0] == "unknown"
                    or tid == "unknown"
                ):
                    merged_tid = tid if _is_known_troop(tid) else prev_sig[0]
                    self._board_appear_sig[coord] = (merged_tid, stars)
                    streak = self._board_appear_streak.get(coord, 0) + 1
                else:
                    self._board_appear_sig[coord] = (tid, stars)
                    streak = 1

                if streak >= need:
                    final_tid, final_stars = self._board_appear_sig[coord]  # type: ignore[misc]
                    transferred_res = self._pop_matching_vacated_with_lock(
                        self._recently_vacated_bench,
                        observed_tid=final_tid,
                        stars=final_stars,
                        reading_stars=reading.stars,
                        has_item=reading.has_item,
                        target_coord=coord,
                        enforce_row_roles=False,
                    )
                    from_vacated_bench = transferred_res is not None
                    if transferred_res is None:
                        transferred_res = self._pop_matching_vacated_with_lock(
                            self._recently_vacated_board,
                            observed_tid=final_tid,
                            stars=final_stars,
                            reading_stars=reading.stars,
                            has_item=reading.has_item,
                            target_coord=coord,
                            enforce_row_roles=True,
                        )

                    if transferred_res is not None:
                        transferred, transferred_locked = transferred_res
                        if reading.stars is None and transferred_locked:
                            # A hidden star badge is not evidence of a one-star unit.
                            final_stars = transferred.stars
                        use_tid = (
                            final_tid
                            if _is_known_troop(final_tid)
                            else transferred.troop_id
                        )
                        use_item = (
                            transferred.item_id
                            if transferred.item_id is not None
                            else ("unknown_item" if reading.has_item else None)
                        )
                        use_locked = transferred_locked and use_tid == transferred.troop_id
                    else:
                        use_tid = final_tid
                        use_item = "unknown_item" if reading.has_item else None
                        use_locked = False

                    if _is_known_troop(use_tid) and self._has_unmerged_duplicate_copy(
                        use_tid, final_stars, obs, exclude_board=coord
                    ):
                        if (
                            transferred_res is not None
                            and _is_known_troop(transferred_res[0].troop_id)
                            and not self._has_unmerged_duplicate_copy(
                                transferred_res[0].troop_id,
                                final_stars,
                                obs,
                                exclude_board=coord,
                            )
                        ):
                            use_tid = transferred_res[0].troop_id
                            use_locked = transferred_res[1]
                        else:
                            use_tid = "unknown"
                            use_locked = False

                    self._board_modifiers.pop(coord, None)
                    new_board_unit = OwnedUnit(
                        troop_id=use_tid,
                        stars=final_stars,
                        item_id=use_item,
                        pool_copies=_transferred_copies(transferred_res, use_tid, final_stars),
                    )
                    if (
                        transferred_res is not None
                        and transferred_res[0].troop_id == use_tid
                    ):
                        _copy_vision_star_tracking(transferred_res[0], new_board_unit)
                    if (
                        obs.mode == ScreenMode.DEPLOY
                        and reading.stars is not None
                        and reading.stars == final_stars
                    ):
                        _record_vision_confirmed_stars(new_board_unit, final_stars)
                    self.state.board[coord] = new_board_unit
                    if from_vacated_bench and _is_known_troop(use_tid):
                        self._confirmed_troop_hexes.add(coord)
                    if use_locked:
                        self._board_buy_locked.add(coord)
                    else:
                        self._board_buy_locked.discard(coord)
                    if use_tid in QUEST_UNLOCK_TROOP_IDS:
                        self.state.unlocked_quest_troops.add(use_tid)
                        if coord in self._confirmed_troop_hexes:
                            self._confirmed_quest_unlocks.add(use_tid)
                    self._board_appear_streak.pop(coord, None)
                    self._board_appear_sig.pop(coord, None)
                else:
                    self._board_appear_streak[coord] = streak
                continue

            self._board_appear_streak.pop(coord, None)
            self._board_appear_sig.pop(coord, None)
            if self._replace_contradicted_board_unit(coord, mem, reading, reading_tid, obs):
                continue

            if (
                obs.mode == ScreenMode.DEPLOY
                and reading.stars is not None
                and 1 <= reading.stars <= 4
                and reading.stars == mem.stars
            ):
                self._board_star_streak.pop(coord, None)
                self._board_pending_stars.pop(coord, None)
                if (
                    not _is_known_troop(reading_tid)
                    or not _is_known_troop(mem.troop_id)
                    or reading_tid == mem.troop_id
                ):
                    _record_vision_confirmed_stars(mem, mem.stars)
            elif (
                obs.mode == ScreenMode.DEPLOY
                and reading.stars is not None
                and 1 <= reading.stars <= 4
                and reading.stars != mem.stars
            ):
                exact_tid_match = (
                    _is_known_troop(mem.troop_id)
                    and _is_known_troop(reading_tid)
                    and reading_tid == mem.troop_id
                )
                if reading.stars > mem.stars and reading.stars >= 3:
                    # Vision-only upgrades to >=3* require consecutive consistent DEPLOY readings
                    # matching troop_id and star level (never single-frame 1*->4* or 3*->4* spikes).
                    tid_ok_for_high_up = exact_tid_match or (
                        not _is_known_troop(mem.troop_id) and _is_known_troop(reading_tid)
                    )
                    if not tid_ok_for_high_up:
                        self._board_star_streak.pop(coord, None)
                        self._board_pending_stars.pop(coord, None)
                    else:
                        if self._board_pending_stars.get(coord) == reading.stars:
                            streak = self._board_star_streak.get(coord, 0) + 1
                        else:
                            self._board_pending_stars[coord] = reading.stars
                            streak = 1
                        if streak >= _VISION_HIGH_STAR_UPGRADE_STREAK:
                            mem.stars = reading.stars
                            _record_vision_confirmed_stars(mem, reading.stars)
                            self._board_star_streak.pop(coord, None)
                            self._board_pending_stars.pop(coord, None)
                        else:
                            self._board_star_streak[coord] = streak
                elif reading.stars < mem.stars:
                    if exact_tid_match:
                        _record_vision_contradicted_stars(mem, reading.stars)
                    if (
                        _is_known_troop(mem.troop_id)
                        and self._has_unmerged_duplicate_copy(
                            mem.troop_id, reading.stars, obs, exclude_board=coord
                        )
                    ):
                        self._board_star_streak.pop(coord, None)
                        self._board_pending_stars.pop(coord, None)
                    elif (
                        mem.stars >= 3
                        and not exact_tid_match
                        and reading.stars != mem.stars - 1
                    ):
                        # Multi-tier drop without exact troop_id match is rejected (occlusion/noise).
                        self._board_star_streak.pop(coord, None)
                        self._board_pending_stars.pop(coord, None)
                    else:
                        if self._board_pending_stars.get(coord) == reading.stars:
                            streak = self._board_star_streak.get(coord, 0) + 1
                        else:
                            self._board_pending_stars[coord] = reading.stars
                            streak = 1
                        if mem.stars >= 3:
                            star_need = (
                                _VISION_STAR_DOWNGRADE_STREAK
                                if exact_tid_match
                                else 12
                            )
                        else:
                            # Protect >=2* board units from silver-star badge clipping downgrades (e.g. 2* Magic Archer -> 1*).
                            same_or_unlabeled = not _is_known_troop(reading_tid) or reading_tid == mem.troop_id
                            star_need = 10 if same_or_unlabeled else 4
                        if streak >= star_need:
                            mem.stars = reading.stars
                            if exact_tid_match:
                                _reset_vision_confirmed_stars(mem, reading.stars)
                            else:
                                _clear_vision_star_tracking(mem)
                            self._board_star_streak.pop(coord, None)
                            self._board_pending_stars.pop(coord, None)
                        else:
                            self._board_star_streak[coord] = streak
                else:
                    # Upward upgrade to 2* (1* -> 2*)
                    if self._board_pending_stars.get(coord) == reading.stars:
                        streak = self._board_star_streak.get(coord, 0) + 1
                    else:
                        self._board_pending_stars[coord] = reading.stars
                        streak = 1
                    star_need = 1 if need == 1 else need
                    if streak >= star_need:
                        mem.stars = reading.stars
                        if (
                            not _is_known_troop(reading_tid)
                            or not _is_known_troop(mem.troop_id)
                            or reading_tid == mem.troop_id
                        ):
                            _record_vision_confirmed_stars(mem, reading.stars)
                        self._board_star_streak.pop(coord, None)
                        self._board_pending_stars.pop(coord, None)
                    else:
                        self._board_star_streak[coord] = streak
            else:
                self._board_star_streak.pop(coord, None)
                self._board_pending_stars.pop(coord, None)

            star_flicker_drop = (
                mem.stars >= 3
                and reading.stars is not None
                and 1 <= reading.stars < mem.stars
            )
            if (
                not star_flicker_drop
                and _is_known_troop(reading_tid)
                and reading_tid != mem.troop_id
            ):
                if self._has_unmerged_duplicate_copy(
                    reading_tid, mem.stars, obs, exclude_board=coord
                ):
                    self._board_id_streak.pop(coord, None)
                    self._board_pending_id.pop(coord, None)
                elif not _is_known_troop(mem.troop_id):
                    mem.troop_id = reading_tid  # type: ignore[assignment]
                    if mem.troop_id in QUEST_UNLOCK_TROOP_IDS:
                        self.state.unlocked_quest_troops.add(mem.troop_id)
                        if coord in self._confirmed_troop_hexes:
                            self._confirmed_quest_unlocks.add(mem.troop_id)
                    self._board_id_streak.pop(coord, None)
                    self._board_pending_id.pop(coord, None)
                else:
                    if self._board_pending_id.get(coord) == reading_tid:
                        streak = self._board_id_streak.get(coord, 0) + 1
                    else:
                        self._board_pending_id[coord] = reading_tid
                        streak = 1
                    arrow_proves_id = (
                        any(
                            _norm_token(o.troop_id) == reading_tid and o.has_upgrade_arrow
                            for o in obs.shop
                        )
                        and not self._owns_mergeable_copy(reading_tid)
                    )
                    if need == 1 and mem.stars < 3 and coord not in self._board_buy_locked and coord not in self._confirmed_troop_hexes:
                        id_need = 1
                    elif arrow_proves_id:
                        id_need = need
                    elif coord in self._board_buy_locked or mem.stars >= 3:
                        id_need = max(need, 6)
                    else:
                        id_need = max(need, 4)
                    if streak >= id_need:
                        mem.troop_id = reading_tid  # type: ignore[assignment]
                        _clear_vision_star_tracking(mem)
                        if mem.troop_id in QUEST_UNLOCK_TROOP_IDS:
                            self.state.unlocked_quest_troops.add(mem.troop_id)
                            if coord in self._confirmed_troop_hexes:
                                self._confirmed_quest_unlocks.add(mem.troop_id)
                        self._board_buy_locked.discard(coord)
                        self._board_id_streak.pop(coord, None)
                        self._board_pending_id.pop(coord, None)
                    else:
                        self._board_id_streak[coord] = streak
            else:
                self._board_id_streak.pop(coord, None)
                self._board_pending_id.pop(coord, None)

            if reading.has_item:
                self._board_item_clear_streak.pop(coord, None)
                if mem.item_id is None:
                    streak = self._board_item_streak.get(coord, 0) + 1
                    if streak >= need:
                        if self._recently_cleared_inventory_item is not None:
                            mem.item_id = self._recently_cleared_inventory_item[0]
                            self._recently_cleared_inventory_item = None
                        else:
                            mem.item_id = "unknown_item"
                        self._board_item_streak.pop(coord, None)
                    else:
                        self._board_item_streak[coord] = streak
                else:
                    self._board_item_streak.pop(coord, None)
            else:
                self._board_item_streak.pop(coord, None)
                if mem.item_id is not None:
                    clear_streak = self._board_item_clear_streak.get(coord, 0) + 1
                    if clear_streak >= need:
                        mem.item_id = None
                        self._board_item_clear_streak.pop(coord, None)
                    else:
                        self._board_item_clear_streak[coord] = clear_streak
                else:
                    self._board_item_clear_streak.pop(coord, None)

    def _reconcile_board(self, obs: ScreenObservation, need: int) -> None:
        if self._reconcile_board_empty(obs, need):
            self._reconcile_board_occupied(obs, need)

    def _age_transfer_buffers(self) -> None:
        if self._recently_vacated_bench:
            next_bench = []
            for entry in self._recently_vacated_bench:
                ttl = int(entry[1]) - 1  # type: ignore[arg-type]
                if ttl > 0:
                    entry[1] = ttl
                    next_bench.append(entry)
            self._recently_vacated_bench = next_bench

        if self._recently_vacated_board:
            next_board = []
            for entry in self._recently_vacated_board:
                ttl = int(entry[1]) - 1  # type: ignore[arg-type]
                if ttl > 0:
                    entry[1] = ttl
                    next_board.append(entry)
            self._recently_vacated_board = next_board

        if self._pending_inferred_purchase is not None:
            tid, ttl = self._pending_inferred_purchase
            if ttl - 1 > 0:
                self._pending_inferred_purchase = (tid, ttl - 1)
            else:
                self._pending_inferred_purchase = None

        if self._pending_arrow_buy is not None:
            tid, placed_idx, ttl = self._pending_arrow_buy
            if ttl - 1 > 0:
                self._pending_arrow_buy = (tid, placed_idx, ttl - 1)
            else:
                self._pending_arrow_buy = None

        if self._recently_cleared_inventory_item is not None:
            iid, ttl = self._recently_cleared_inventory_item
            if ttl - 1 > 0:
                self._recently_cleared_inventory_item = (iid, ttl - 1)
            else:
                self._recently_cleared_inventory_item = None

    def _accept_round_number(self, obs: ScreenObservation) -> int | None:
        r = obs.round_number
        if r is None or r < 1:
            return None
        cur = self.state.round_number

        # Heal any impossible uncorroborated >10 state value back to a valid low round without resetting.
        if cur > 10 and self._max_confirmed_round < 2 and r <= 10:
            self._pending_round_spike = None
            self._round_spike_streak = 0
            self._seen_round_obs = True
            if r >= 2:
                self._max_confirmed_round = max(self._max_confirmed_round, r)
            return r

        if r < cur:
            self._pending_round_spike = None
            self._round_spike_streak = 0
            return None

        if r == cur:
            self._seen_round_obs = True
            if r >= 2:
                self._max_confirmed_round = max(self._max_confirmed_round, r)
            self._pending_round_spike = None
            self._round_spike_streak = 0
            return r

        delta = r - cur
        is_fresh_attach = (
            not self._seen_round_obs
            and cur == 1
            and not self._seen_team_cap
            and not self.state.board
            and all(u is None for u in self.state.bench)
        )
        if is_fresh_attach and delta >= 3:
            if r <= 11 and obs.team_cap is not None and obs.team_cap >= min(6, r):
                self._seen_round_obs = True
                self._max_confirmed_round = max(self._max_confirmed_round, r)
                self._pending_round_spike = None
                self._round_spike_streak = 0
                return r

        if delta >= 3 or (r > 10 and delta >= 2):
            eff_cap = (
                obs.team_cap
                if obs.team_cap is not None
                else (self.state.team_cap if self._seen_team_cap else 0)
            )
            if eff_cap >= r:
                if self._pending_round_spike == r:
                    self._round_spike_streak += 1
                else:
                    self._pending_round_spike = r
                    self._round_spike_streak = 1
                if self._round_spike_streak >= 6:
                    self._seen_round_obs = True
                    self._max_confirmed_round = max(self._max_confirmed_round, r)
                    self._pending_round_spike = None
                    self._round_spike_streak = 0
                    return r
            else:
                self._pending_round_spike = None
                self._round_spike_streak = 0
            return None

        self._seen_round_obs = True
        if r >= 2:
            self._max_confirmed_round = max(self._max_confirmed_round, r)
        self._pending_round_spike = None
        self._round_spike_streak = 0
        return r

    def _check_new_match_reset(
        self, obs: ScreenObservation, *, force: bool = False
    ) -> str:
        prev_round = self.state.round_number
        prev_cap = self.state.team_cap
        prev_hp = self.state.player_hp

        prior_reached_r2 = self._max_confirmed_round >= 2 or (
            2 <= prev_round <= 10
            and (prev_cap >= min(6, prev_round) or prev_hp < 10)
        )
        prior_progressed = (
            prior_reached_r2
            or (self._seen_team_cap and prev_cap >= 3)
            or prev_hp <= 6
        )

        obs_mod = _norm_token(getattr(obs, "arena_modifier", None))
        if obs_mod in ("", "none", "unknown", "unknown_modifier", "unknown_quest"):
            obs_mod = ""
        mod_changed = bool(
            self.state.arena_modifier
            and obs_mod
            and obs_mod != self.state.arena_modifier
        )

        uncorroborated_r1_only = (
            obs.round_number == 1
            and not mod_changed
            and obs.team_cap != 2
            # Repeated bad round OCR during a battle is not independent
            # evidence of a restart (R2 -> "1" -> R3 at 8 HP).
            and (obs.mode == ScreenMode.BATTLE or obs.player_hp is None or obs.player_hp < 9)
        )
        # Do not let an impossible numerator OCR glitch like "1/2" -> "7/2" (deployed > cap=2)
        # or a single-frame "10" -> "2" HP glitch on a confirmed (round=1, cap=2) screen veto reset.
        plausible_excess_deployed = (
            obs.team_deployed is not None
            and obs.team_deployed >= 3
            and (
                obs.team_cap is None
                or (obs.team_cap >= 3 and obs.team_deployed <= obs.team_cap + 1)
            )
        )
        hp_contradicts_r1 = (
            obs.player_hp is not None
            and obs.player_hp <= 7
            and not (obs.round_number == 1 and obs.team_cap == 2)
        )
        contradicts_r1 = (
            (obs.team_cap is not None and obs.team_cap >= 4)
            or hp_contradicts_r1
            or plausible_excess_deployed
        )

        round_reset = (
            prior_reached_r2
            and obs.round_number == 1
            and not uncorroborated_r1_only
            and not contradicts_r1
        )
        cap_drop = (
            (prior_reached_r2 or (self._seen_team_cap and prev_cap >= 3))
            and prev_cap >= 3
            and obs.team_cap == 2
            and obs.round_number in (None, 1)
            and (
                obs.player_hp is None
                or obs.player_hp >= 8
                or obs.round_number == 1
                or mod_changed
            )
        )
        mod_reset = (
            prior_progressed
            and mod_changed
            and obs.round_number in (None, 1)
            and (obs.team_cap is None or obs.team_cap == 2)
            and not (obs.team_cap is not None and obs.team_cap >= 4)
        )
        board_small = (
            obs.team_deployed is None
            or obs.team_deployed <= 2
            or (obs.team_cap == 2 and obs.team_deployed > obs.team_cap)
        ) and (sum(1 for sr in obs.board_slots.values() if sr.occupied) <= 2)
        hp_reset = (
            obs.mode == ScreenMode.DEPLOY
            and (prior_reached_r2 or (self._seen_team_cap and prev_cap >= 3))
            and prev_hp <= 5
            and obs.player_hp is not None
            and obs.player_hp >= 9
            and board_small
            and obs.round_number in (None, 1)
            and (obs.team_cap is None or obs.team_cap <= 3)
        )

        if not (round_reset or cap_drop or mod_reset or hp_reset):
            self._new_match_streak = 0
            return "none"

        self._new_match_streak += 1
        corroborated = (
            (
                round_reset
                and (
                    obs.team_cap == 2
                    or (obs.player_hp is not None and obs.player_hp >= 9)
                    or mod_changed
                )
            )
            or (
                cap_drop
                and (
                    obs.round_number == 1
                    or (obs.player_hp is not None and obs.player_hp >= 9)
                    or mod_changed
                )
            )
            or (
                mod_reset
                and (
                    obs.round_number == 1
                    or obs.team_cap == 2
                    or (obs.player_hp is not None and obs.player_hp >= 9)
                )
            )
        )

        if force or corroborated or self._new_match_streak >= 2:
            next_ruler = (
                self._configured_ruler
                if getattr(self, "_ruler_was_auto_detected", False)
                else self.state.ruler
            )
            self.reset(ruler=next_ruler)
            return "reset"
        return "hold"

    def _detect_new_match(self, obs: ScreenObservation, *, force: bool = False) -> str:
        return self._check_new_match_reset(obs, force=force)

    def _reconcile_dummy_traits(self, obs: ScreenObservation, need: int) -> None:
        """Infer Trait Dummy's 2 bonus traits directly from left-panel active_trait_counts minus board traits."""
        obs_tc = getattr(obs, "active_trait_counts", None)
        if not obs_tc:
            return
        self.state.active_trait_counts = {str(k): int(v) for k, v in obs_tc.items() if int(v) > 0}
        mod = _get_mt_data()
        troops_map = getattr(mod, "TROOPS", None) if mod is not None else None
        items_map = getattr(mod, "ITEMS", None) if mod is not None else None
        traits_map = getattr(mod, "TRAITS", None) if mod is not None else None
        if not isinstance(troops_map, dict) or not isinstance(traits_map, dict):
            return

        mod_ids = _get_board_modifier_ids()
        real_units = [
            u for u in self.state.board.values() if _norm_token(u.troop_id) not in mod_ids
        ]
        if any(not _is_known_troop(u.troop_id) or _norm_token(u.troop_id) not in troops_map for u in real_units):
            return
        if obs.team_deployed is not None and len(real_units) != int(obs.team_deployed):
            return
        if any(_norm_token(u.item_id) in ("unknown", "unknown_item") for u in real_units):
            return

        board_tc: Counter[str] = Counter()
        seen_tids: set[str] = set()
        for u in real_units:
            tid = _norm_token(u.troop_id)
            sp = troops_map[tid]
            nat = set(sp.traits)
            if tid not in seen_tids:
                seen_tids.add(tid)
                for tr in nat:
                    if tr in traits_map:
                        board_tc[tr] += 1
            it_id = _norm_token(u.item_id)
            if it_id and isinstance(items_map, dict) and it_id in items_map:
                it = items_map[it_id]
                if getattr(it, "kind", "") == "emblem":
                    gt = getattr(it, "granted_trait", None)
                    if gt in traits_map and gt not in nat:
                        board_tc[gt] += 1

        excess: list[str] = []
        for tr, seen_c in sorted(self.state.active_trait_counts.items()):
            if tr not in traits_map:
                continue
            diff = int(seen_c) - int(board_tc.get(tr, 0))
            if diff < 0:
                return
            for _ in range(diff):
                excess.append(tr)

        # Also verify no known board trait is missing from obs_tc when board_tc[tr] >= 2
        for tr, exp_c in board_tc.items():
            if exp_c >= 2 and int(self.state.active_trait_counts.get(tr, 0)) < exp_c:
                return

        if not (1 <= len(excess) <= 4):
            return

        has_dummy_ctx = (
            self.state.arena_modifier == "trait_dummy"
            or "trait_dummy" in self.state.chosen_quests
            or self._pending_trait_dummy > 0
            or any(_norm_token(u.troop_id) == "trait_dummy" for u in self.state.board.values())
            or any(_norm_token(u.troop_id) == "trait_dummy" for u in self._board_modifiers.values())
        )
        req_need = need if has_dummy_ctx else max(need, 2)
        cand = tuple(excess)
        if cand == self._dummy_traits_pending:
            self._dummy_traits_streak += 1
        else:
            self._dummy_traits_pending = cand
            self._dummy_traits_streak = 1
        if self._dummy_traits_streak >= req_need:
            if len(cand) >= len(self.state.dummy_traits):
                self.state.dummy_traits = cand

    def _restore_dagger_badge(self, obs: ScreenObservation) -> None:
        """Restore the known carrier after a move/merge temporarily hid its item badge."""
        if (not self._last_dagger_carrier or self.state.ruler != "dagger_duchess"
                or self.state.inventory_item_id or obs.has_inventory_item
                or not self._unequipped_duchess_dagger_expected()):
            return
        matches = [(h, u) for h, u in self.state.board.items()
                   if u.troop_id == self._last_dagger_carrier and u.item_id == "unknown_item"]
        if len(matches) == 1:
            h, unit = matches[0]
            sr = obs.board_slots.get(h)
            if sr and sr.occupied and sr.has_item and sr.troop_id == unit.troop_id:
                unit.item_id = "dagger"

    def _unequipped_duchess_dagger_expected(self) -> bool:
        """Dagger Duchess starts with her Dagger: an unrecognised inventory item is the Dagger
        while no owned unit carries it yet."""
        if _norm_token(getattr(self.state, "ruler", None)) != "dagger_duchess":
            return False
        for u in list(self.state.board.values()) + [b for b in self.state.bench if b is not None]:
            if _norm_token(getattr(u, "item_id", None)) == "dagger":
                return False
        return True

    def reconcile(
        self, obs: ScreenObservation, *, force: bool = False
    ) -> MatchShadowState:
        is_scouting = obs.scouting_back_visible or obs.mode == ScreenMode.SCOUTING
        match_status = "none"
        if not is_scouting and obs.mode != ScreenMode.UNKNOWN:
            match_status = self._check_new_match_reset(obs, force=force)
        obs = self.state.validated_team(obs)
        prev_round = self.state.round_number

        if not is_scouting and match_status != "hold":
            raw_mod = _norm_token(getattr(obs, "arena_modifier", None))
            if raw_mod in ("", "none", "unknown", "unknown_modifier", "unknown_quest"):
                raw_mod = ""
            if raw_mod:
                if (
                    self.state.arena_modifier is None
                    or force
                    or self.state.arena_modifier == raw_mod
                ):
                    self.state.arena_modifier = raw_mod
                    self._modifier_pending = None
                    self._modifier_streak = 0
                else:
                    if self._modifier_pending == raw_mod:
                        self._modifier_streak += 1
                    else:
                        self._modifier_pending = raw_mod
                        self._modifier_streak = 1
                    if self._modifier_streak >= 2:
                        self.state.arena_modifier = raw_mod
                        self._modifier_pending = None
                        self._modifier_streak = 0

            accepted_round = self._accept_round_number(obs)
            if accepted_round is not None:
                self.state.round_number = accepted_round
            elif obs.round_number is None and obs.team_cap is not None and obs.team_cap >= 4:
                inferred_round = (
                    obs.team_cap - 1 - self.state.chosen_quests.count("team_size")
                )
                if inferred_round > self.state.round_number:
                    self.state.round_number = inferred_round
                    self._seen_round_obs = True
                    if inferred_round >= 2:
                        self._max_confirmed_round = max(
                            self._max_confirmed_round, inferred_round
                        )

            if self.state.round_number != prev_round:
                self.state.merges_this_round = 0  # type: ignore[attr-defined]
                self.state.empress_bonus_elixir_this_round = 0  # type: ignore[attr-defined]
                if self.state.steady_income_rounds > 0:
                    self.state.steady_income_rounds -= 1
                if self.state.scouted_slots_this_round:
                    self.state.last_scouted_round = prev_round
                elif self.state.last_scouted_round > self.state.round_number:
                    self.state.last_scouted_round = 0
                self.state.scouted_slots_this_round.clear()
                self._recently_vacated_bench.clear()
                self._recently_vacated_board.clear()
                self._bench_buy_locked = [False] * BENCH_SIZE
                self._bench_item_from_board = [False] * BENCH_SIZE
                self._board_buy_locked.clear()
                self._pending_inferred_purchase = None
                self._hidden_buy = None
                self._pending_arrow_buy = None
                self._pending_board_move = None
                self._board_swap = None
                self._bench_swap = None
                self._excess_board_streak = 0
                self._bench_full_banner_streak = 0
                self._immovable_hex_attempts.clear()
                self._immovable_board_hexes.clear()
                self._recently_cleared_inventory_item = None
                self._last_shop_offers = None
                self._last_elixir = None
                self._last_shop_round = None
                self._anonymous_scout_traits.clear()
                self._anonymous_scout_assassins.clear()
                self._first_free_consumed_round = None
                self._first_choice_consumed_round = None
                self.state.special_tiles.clear()
                self._special_tiles_empty_streak = 0
                if (
                    self.state.arena_modifier == "pandoras_bench"
                    and self.state.bench[4] is not None
                ):
                    self.state.bench[4].troop_id = "unknown"
                    self._bench_buy_locked[4] = False
                    self._reset_bench_streaks(4)
                if not any(
                    not o.is_self and o.is_next_opponent for o in obs.opponents
                ):
                    self._next_opponent_slot = None

            self.state.first_free_available = (
                self.state.arena_modifier == "first_free"
                and self._first_free_consumed_round != self.state.round_number
            )
            self.state.first_choice_available = (
                self.state.arena_modifier == "first_choice"
                and self._first_choice_consumed_round != self.state.round_number
            )

            obs_tiles = getattr(obs, "special_tiles", None) or {}
            if self.state.arena_modifier and self.state.arena_modifier not in TILE_ARENAS:
                # Spell and panel colours were read as jump tiles in arenas that have no tiles.
                obs_tiles = {}
                self.state.special_tiles.clear()
            if obs_tiles:
                norm_tiles = {
                    coord: _norm_token(t_type)
                    for coord, t_type in obs_tiles.items()
                    if _norm_token(t_type)
                }
                if norm_tiles:
                    self.state.special_tiles = norm_tiles
                    self._special_tiles_empty_streak = 0
            elif (
                self.state.special_tiles
                and self.state.arena_modifier != "cursed_tile"  # Stays put all round, also behind a unit.
                and obs.mode == ScreenMode.DEPLOY
                and not obs.damage_panel_open
                and not obs.unit_popup_open
            ):
                all_tiles_unoccupied = all(
                    not obs.board_slots.get(c, SlotReading(occupied=False)).occupied
                    for c in self.state.special_tiles
                )
                if all_tiles_unoccupied:
                    self._special_tiles_empty_streak += 1
                    if self._special_tiles_empty_streak >= (1 if force else 2):
                        self.state.special_tiles.clear()
                        self._special_tiles_empty_streak = 0
                else:
                    self._special_tiles_empty_streak = 0

        self._reconcile_opponents(obs)

        if is_scouting:
            self._inventory_clear_streak = 0
            self._board_all_empty_streak = 0
            self._reset_bench_streaks()
            self._reset_board_streaks()
            return self.state

        effective_round = self.state.round_number
        # HP evidence (Dec 15): our HP only changes at a round boundary, so a lone misread must
        # never latch. Every drop needs HP_DROP_READS agreeing reads and a correction upwards
        # HP_RISE_READS agreeing DEPLOY reads. Frames without an HP read, scouting and other screens
        # are neutral; only a read of another value restarts the count (the old rule also reset on
        # them, which kept a misread 4-for-8 or 3-for-10 latched for whole rounds).
        if match_status == "hold":
            self._pending_player_hp_up = None
            self._player_hp_up_streak = 0
        if (
            match_status != "hold"
            and obs.player_hp is not None
            and obs.player_hp >= 0
        ):
            impossible_zero = (
                obs.player_hp == 0
                and obs.mode in _ACTIVE_HP_MODES
                and self.state.player_hp >= 1
            )
            impossible_early_collapse = (
                effective_round <= 3
                and self.state.player_hp >= 10
                and obs.player_hp <= 1
            )
            battle_drop = (
                obs.mode == ScreenMode.BATTLE
                and obs.player_hp < self.state.player_hp
            )
            impossible_recovery = (
                obs.player_hp > self.state.player_hp
                and self.state.player_hp > 0
                and (effective_round > 1 or self.state.player_hp < 10)
            )
            if impossible_zero or impossible_early_collapse or battle_drop:
                self._pending_player_hp = None
                self._player_hp_drop_streak = 0
                self._pending_player_hp_up = None
                self._player_hp_up_streak = 0
            elif impossible_recovery:
                self._pending_player_hp = None
                self._player_hp_drop_streak = 0
                ruler_tok = _norm_token(getattr(self.state, "ruler", None))
                max_plausible_hp = (
                    12 if ruler_tok in ("", "unknown", "goblin_queen") else 10
                )
                if obs.player_hp > max_plausible_hp:
                    self._pending_player_hp_up = None
                    self._player_hp_up_streak = 0
                elif self._pending_player_hp_up != obs.player_hp:
                    self._pending_player_hp_up = obs.player_hp
                    self._player_hp_up_streak = int(obs.mode == ScreenMode.DEPLOY)
                elif obs.mode == ScreenMode.DEPLOY:
                    self._player_hp_up_streak += 1
                if self._player_hp_up_streak >= HP_RISE_READS:
                    self.state.player_hp = obs.player_hp
                    self._hp_anchored = True
                    self._pending_player_hp_up = None
                    self._player_hp_up_streak = 0
            else:
                self._pending_player_hp_up = None
                self._player_hp_up_streak = 0
                first_plausible = not self._hp_anchored and self.state.player_hp - obs.player_hp <= 4
                if force or obs.player_hp == self.state.player_hp or first_plausible:
                    self.state.player_hp = obs.player_hp
                    self._hp_anchored = True
                    self._pending_player_hp = None
                    self._player_hp_drop_streak = 0
                else:
                    if self._pending_player_hp == obs.player_hp:
                        self._player_hp_drop_streak += 1
                    else:
                        self._pending_player_hp = obs.player_hp
                        self._player_hp_drop_streak = 1
                    if self._player_hp_drop_streak >= HP_DROP_READS:
                        self.state.player_hp = obs.player_hp
                        self._hp_anchored = True
                        self._pending_player_hp = None
                        self._player_hp_drop_streak = 0

        if obs.mode == ScreenMode.QUEST_CHOICE or obs.quest_options is not None:
            self._capture_pending_quest_options(obs, effective_round)
        else:
            self._try_resolve_passive_quest(obs, effective_round)

        if match_status != "hold":
            if obs.team_cap is not None and obs.team_cap >= 1:
                self.state.team_cap = obs.team_cap
                self._seen_team_cap = True
            elif self.state.ruler == "dagger_duchess":
                # R1..R5 have 2..6 slots. Use the accepted round, never a one-frame OCR spike.
                inferred_cap = min(6, effective_round + 1) + self.state.chosen_quests.count("team_size")
                self.state.team_cap = max(self.state.team_cap, inferred_cap)
            elif not self._seen_team_cap and obs.round_number is not None and obs.round_number >= 1:
                cap_round = (
                    obs.round_number
                    if (self.state.round_number >= 2 and obs.round_number <= 6)
                    else self.state.round_number
                )
                self.state.team_cap = max(
                    self.state.team_cap, min(6, cap_round + 2)
                )

        if obs.mode in (ScreenMode.QUEST_CHOICE, ScreenMode.UNKNOWN):
            self._inventory_clear_streak = 0
            self._board_all_empty_streak = 0
            self._reset_bench_streaks()
            self._reset_board_streaks()
            return self.state

        if obs.unit_popup_open or obs.mode == ScreenMode.UNIT_POPUP:
            self._was_unit_popup_open = True
            # A popup interrupts a transfer. Never reuse ambiguous matches across
            # it, but a locked purchase can still be recovered by exact ID and tier.
            for pool in (self._recently_vacated_bench, self._recently_vacated_board):
                pool[:] = [
                    entry[:4] + ["exact"] for entry in pool
                    if len(entry) >= 4 and entry[2]
                    and isinstance(entry[0], OwnedUnit) and _is_known_troop(entry[0].troop_id)
                ]

        self._scan_quest_unlocks(obs)

        need = 1 if force else 2

        if obs.mode == ScreenMode.DEPLOY and not obs.unit_popup_open:
            self._verify_bench_swap(obs, need)

        obs_inv = _norm_token(validated_inventory(self.state, obs).inventory_item_id)
        if (
            obs.mode == ScreenMode.DEPLOY
            and not obs.unit_popup_open
            and not obs.damage_panel_open
            and (obs.has_inventory_item or bool(obs_inv))
        ):
            # When an equipped board unit moves to the bench in Season 12, its item pops back
            # into the bottom-left inventory slot on screen; transfer its known item_id cleanly.
            candidate_slots = [
                idx for idx in range(BENCH_SIZE) if self._bench_item_from_board[idx]
            ] + [
                idx for idx in range(BENCH_SIZE) if not self._bench_item_from_board[idx]
            ]
            for b_idx in candidate_slots:
                b_unit = self.state.bench[b_idx]
                if b_unit is None or b_unit.item_id is None:
                    continue
                if b_idx < len(obs.bench_slots) and obs.bench_slots[b_idx].has_item:
                    continue
                if (
                    self._bench_item_from_board[b_idx]
                    or self.state.inventory_item_id in (None, "unknown_item")
                ):
                    popped_item = b_unit.item_id
                    b_unit.item_id = None
                    self._bench_item_from_board[b_idx] = False
                    self._return_item_to_inventory(popped_item)
                    break

        if (
            obs_inv in ("princes_lance", "unknown", "unknown_item")
            and (
                _norm_token(self.state.inventory_item_id) == "dagger"
                or (
                    self._unequipped_duchess_dagger_expected()
                    and int(self.state.round_number or 1) <= 1
                )
            )
        ):
            # Duchess' Dagger looks like a lance to the item bank; keep it as "dagger" in R1 and after unequip/bench return.
            obs_inv = "dagger"
        if obs_inv and obs_inv not in _NON_TROOP_IDS:
            self.state.inventory_item_id = obs_inv
            self._inventory_clear_streak = 0
        elif obs.has_inventory_item or obs_inv in ("unknown", "unknown_item"):
            # NEVER overwrite a known inventory_item_id (e.g. pekkas_sword, princes_lance)
            # with "unknown_item" while an item is present in the inventory slot!
            if self.state.inventory_item_id is None:
                self.state.inventory_item_id = (
                    "dagger" if self._unequipped_duchess_dagger_expected() else "unknown_item"
                )
            self._inventory_clear_streak = 0
        elif (
            obs.mode == ScreenMode.DEPLOY
            and not obs.unit_popup_open
            and not obs.damage_panel_open
        ):
            self._inventory_clear_streak += 1
            if self._inventory_clear_streak >= need:
                prev_inv = self.state.inventory_item_id
                if prev_inv and prev_inv not in _NON_TROOP_IDS:
                    self._recently_cleared_inventory_item = (prev_inv, 2)
                self.state.inventory_item_id = None
                self._queued_inventory_items.clear()
                self._inventory_clear_streak = 0

        if obs.mode == ScreenMode.DEPLOY and not obs.unit_popup_open:
            if self._battle_merge_pending:
                self._battle_merge_pending = False
                self._resolve_merges()
            self._verify_pending_board_move(obs)
            # Check both endpoints before treating a higher tier at one cell as a purchase.
            self._verify_board_swap(obs, need)
            self._follow_exchanged_units(obs, force)
            self._name_hidden_purchase(obs, need)
            self._infer_passive_shop_purchase(obs)
            self._reconcile_bench_empty(obs, need)
            has_board_slots = self._reconcile_board_empty(obs, need)
            self._try_resolve_pending_arrow_buy(obs)
            self._reconcile_bench_occupied(obs, need)
            if has_board_slots:
                self._reconcile_board_occupied(obs, need)
                self._restore_dagger_badge(obs)
            # Collection levels are constant across merges. A single animation must
            # never reassign another unit's level or authorize a later sale.
            readings = {}
            for c, sr in [*obs.board_slots.items(), *enumerate(obs.bench_slots)]:
                u = self.state.bench[c] if isinstance(c, int) else self.state.board.get(c)
                if (sr.occupied and sr.card_level and u and u.troop_id == sr.troop_id
                        and _is_known_troop(sr.troop_id)):
                    readings.setdefault(u.troop_id, set()).add(sr.card_level)
            for tid, levels in readings.items():
                if len(levels) == 1:
                    votes = self._level_reads.setdefault(tid, Counter())
                    votes.update(levels)
                    level, count = votes.most_common(1)[0]
                    if count >= 2 and count * 2 > sum(votes.values()):
                        self.state.card_levels[tid] = level
                    else:
                        self.state.card_levels.pop(tid, None)
            self._reconcile_excess_board_vs_deployed(obs, need)
            if not obs.damage_panel_open:
                self._reconcile_dummy_traits(obs, need)
            self._apply_bench_full_banner(obs, need=need)
            self._deduce_upgrade_arrow_identities(obs)
            self._age_transfer_buffers()
            self._was_unit_popup_open = False
            self._active_buy_since_reconcile = False
            if any(
                _is_known_troop(o.troop_id) or o.cost is not None for o in obs.shop
            ):
                self._last_shop_offers = obs.shop
            if obs.elixir is not None:
                self._last_elixir = obs.elixir
            self._last_shop_round = self.state.round_number
        elif obs.mode == ScreenMode.BATTLE and not obs.unit_popup_open:
            # Clash Royale hides bench HP bars during BATTLE; never clear tracked bench slots here.
            self._bench_empty_streak = [0] * BENCH_SIZE
            self._try_resolve_pending_arrow_buy(obs)
            self._reconcile_bench_occupied(obs, need)
            self._apply_bench_full_banner(obs, need=need)
            self._deduce_upgrade_arrow_identities(obs)
            self._board_all_empty_streak = 0
            self._reset_board_streaks()
            self._exchange_seen = ({}, 0)
        else:
            self._apply_bench_full_banner(obs, need=need)
            self._reset_bench_streaks()
            self._board_all_empty_streak = 0
            self._reset_board_streaks()
            self._exchange_seen = ({}, 0)

        return self.state

    def update(
        self, obs: ScreenObservation, *, force: bool = False
    ) -> MatchShadowState:
        """Alias for reconcile() so callers can pass single-frame peek observations uniformly."""
        return self.reconcile(obs, force=force)
