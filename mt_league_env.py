"""4-Player Merge Tactics (Season 12 — Dec 8 Patch) Self-Play Arena Simulator.

Synced 1-to-1 against https://mergetactics.gg/ Season 12 rules:
- Shared Shop Pool copies by Elixir cost (/guides/shop-pool):
  * 2-Elixir: 8 copies | 3-Elixir: 6 copies | 4-Elixir: 4 copies | 5-Elixir: 4 copies.
  * Shop-bought cards return to the shared pool when sold or when a player dies.
  * Starting 2-Elixir troop and generated copies (Goblin trait orbs, Goblin Queen,
    Quest Rewards, Echo Bench, Orb Galore, You're Mine) are outside the shared pool.
- Base Merge & Sell Economy (/guides/cycling & /troops):
  * Every merge grants +1 base Elixir to ALL Rulers.
  * Spirit Empress (Fusion Foresight): +1 extra Elixir per merge (Max: 5/round).
  * Spear Goblins sell for +1 / +2 / +4 / +8 bonus Elixir at 1* / 2* / 3* / 4*.
  * Stab Goblin ("Goblin") grants +1 / +2 / +4 / +8 Elixir after 6/5/4/3 combat hits (1x/round).
  * Goblin Trait [2]/[4]/[6]: Combat Start Goblin Orbs (2-3 cost / +3-4 cost / 2+3+4 cost,
    never Goblin Demolisher, outside shared pool).
  * Base round income = 5 Elixir per round (R2+).
- Rulers & Ruler Quests 2.0 (/rulers & /quest-orbs):
  * Spirit Empress: Merge 3 / 20 / 45 troops; +1 Elixir/merge (max 5/round).
  * Royale King: Lose 3 / 6 / 9 HP; Royal Commission +4..8 random Elixir on loss.
  * Barbarian King: +1 Clan trait; Lose 3 / 6 / 9 HP.
  * Goblin Queen: 12 HP, +1 Goblin trait, 33% Goblin drop per enemy KO; 2 / 8 / 20 Goblins.
  * Elixir Loong: +1 Elixir/round, +1 Team Size; Win 2 / 3 / 5 rounds.
  * Dagger Duchess: starts with Duchess' Dagger; Win 1 / 2 / 4 fast rounds (<10s).
  * Exact Tier 1 / Tier 2 / Tier 3 Quest Reward pools (/quest-orbs).
- All 20 Season 12 Arena Modifiers (/modifiers).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from typing import Any, Sequence

from contracts import (
    ActionKind,
    BENCH_SIZE,
    HexCoord,
    MatchShadowState,
    OpponentSlotReading,
    OwnedUnit,
    QuestOption,
    ScreenMode,
    ScreenObservation,
    SHOP_SIZE,
    ShopOffer,
    SlotReading,
)
from mt_data import (
    ITEMS,
    TRAITS,
    TROOPS,
    _normalize_id,
    get_item,
    get_quest_reward,
    get_troop,
    is_board_modifier,
    sell_refund,
)
from mt_sim import TICKS_PER_SECOND, SimUnit, simulate_round
from mt_combat import Side, quest_seconds
from mt_actions import board_sale_evidence, emergency_sale_evidence, is_board_sale, sell_evidence

from mt_rules import (
    POOL_COPIES_BY_COST, pool_capacity_for_troop, effective_sell_refund, QUESTS,
    BUILDING_POOL_IDS, LEGENDARY_EQUIPMENT_IDS, COPY_COST_WEIGHTS, fast_win,
)

BASE_POOL_TROOP_IDS: tuple[str, ...] = tuple(
    tid for tid, spec in TROOPS.items() if not spec.quest_unlock
)
QUEST_UNLOCK_TROOP_IDS: tuple[str, ...] = tuple(
    tid for tid, spec in TROOPS.items() if spec.quest_unlock
)
STARTER_2COST_TROOP_IDS: tuple[str, ...] = tuple(
    tid for tid, spec in TROOPS.items() if spec.cost == 2 and not spec.quest_unlock
)
BASE_2COST_TROOP_IDS: tuple[str, ...] = STARTER_2COST_TROOP_IDS
BASE_3COST_TROOP_IDS: tuple[str, ...] = tuple(
    tid for tid, spec in TROOPS.items() if spec.cost == 3 and not spec.quest_unlock
)
BASE_4COST_TROOP_IDS: tuple[str, ...] = tuple(
    tid for tid, spec in TROOPS.items() if spec.cost == 4 and not spec.quest_unlock
)
BASE_5COST_TROOP_IDS: tuple[str, ...] = tuple(
    tid for tid, spec in TROOPS.items() if spec.cost == 5 and not spec.quest_unlock
)

# Goblin Orbs & Goblin Queen NEVER grant Goblin Demolisher (/traits & /rulers)
GOBLIN_ORB_2_3_POOL: tuple[str, ...] = ("stab_goblin", "spear_goblin", "dart_goblin")
GOBLIN_ORB_3_4_POOL: tuple[str, ...] = ("dart_goblin", "goblin_machine")
GOBLIN_ORB_2_POOL: tuple[str, ...] = ("stab_goblin", "spear_goblin")

# Armory (8 regular equipment) & Legendary Find (4 legendary items) mapped to ITEMS
ARMORY_EQUIPMENT_IDS: tuple[str, ...] = (
    "pekkas_sword",
    "maidens_shield",
    "princes_lance",
    "fishermans_hook",
    "valkyries_axe",
    "lumberjacks_jar",
    "battle_healers_blessing",
    "archer_queens_cape",
)
ALL_EMBLEM_IDS: tuple[str, ...] = tuple(
    iid for iid, spec in ITEMS.items() if spec.kind == "emblem"
)

# Complete 20 Season 12 Arena Modifiers (/modifiers)
TRAINING_ARENA_MODIFIERS: tuple[str, ...] = (
    "merge_training",
    "trait_training",
    "trade_training",
    "equipment_training",
    "tile_training",
    "building_training",
    "pandoras_bench",
    "last_stand",
    "orb_galore",
    "first_free",
    "monster_drink",
    "smart_trade",
    "trait_dummy",
    "trait_gift",
    "first_choice",
    "youre_mine",
    "mystery_shop",
    "cursed_tile",
    "invisibility_tile",
    "echo_bench",
)

EMPRESS_QUEST_THRESHOLDS: tuple[int, int, int] = (3, 20, 45)
HP_LOSS_QUEST_THRESHOLDS: tuple[int, int, int] = (3, 6, 9)
GOBLIN_QUEEN_QUEST_THRESHOLDS: tuple[int, int, int] = (2, 8, 20)
ELIXIR_LOONG_WIN_THRESHOLDS: tuple[int, int, int] = (2, 3, 5)
DUCHESS_FAST_WIN_THRESHOLDS: tuple[int, int, int] = (1, 2, 4)


SIM_ROUND_SHOP_ROLL = __import__("os").environ.get("MT_SIM_ROUND_SHOP_ROLL", "0") == "1"
SIM_POOL_WEIGHTED_SHOP = __import__("os").environ.get("MT_SIM_POOL_WEIGHTED_SHOP", "0") == "1"


@dataclass
class CombatSample:
    """Recorded board-vs-board combat outcome for Merge-NNUE value distillation."""

    round_number: int
    arena_modifier: str | None
    board_a: list[tuple[str, int, tuple[int, int], str | None]]
    board_b: list[tuple[str, int, tuple[int, int], str | None]]
    win_a: float  # 1.0 if A won, 0.0 if B won, 0.5 draw
    hp_delta_a: int | None  # None when the combat margin is not observed


@dataclass
class SeatStats:
    """End-of-match telemetry for a single player seat in the 4-player lobby."""

    seat: int
    ruler: str
    placement: int  # 1 = 1st, 4 = 4th
    final_hp: int
    rounds_survived: int
    total_merges: int
    merges_by_r3: int
    merges_by_r5: int
    max_board_stars_sum: int
    three_star_count: int
    four_star_count: int
    quests_completed: int
    fast_rounds_won: int = 0
    quests_offered: int = 0
    first_3star_round: int | None = None


@dataclass
class LobbyMatchResult:
    """Complete result of a simulated 4-player Merge Tactics match."""

    arena_modifier: str
    rounds_played: int
    seat_stats: tuple[SeatStats, ...]
    combat_samples: list[CombatSample] = field(default_factory=list)


@dataclass
class _SeatRuntime:
    seat: int
    ruler: str
    brain: Any
    state: MatchShadowState
    elixir: int = 5  # recordings: 123/126 matches read 5 elixir in round 1
    alive: bool = True
    elimination_order: int = 0
    shop_tids: list[str | None] = field(default_factory=lambda: [None] * SHOP_SIZE)
    pool_backed_copies: dict[str, int] = field(default_factory=dict)
    dummy_traits: tuple[str, str] = ("clan", "tank")
    pending_quests: list[tuple[str, str]] = field(default_factory=list)
    queued_items: list[str] = field(default_factory=list)
    quests_claimed: int = 0
    total_merges: int = 0
    merges_by_r3: int = 0
    merges_by_r5: int = 0
    merges_this_round: int = 0
    two_stars_sold_this_round: int = 0
    empress_bonus_this_round: int = 0
    pending_next_round_elixir: int = 0
    trait_training_tiers_hit: set[int] = field(default_factory=set)
    hp_lost_cumulative: int = 0
    rounds_won: int = 0
    fast_rounds_won: int = 0
    goblins_spawned_count: int = 0
    extra_team_cap: int = 0
    rounds_survived: int = 0
    max_board_stars_sum: int = 0
    # Peak 3*/4* counts (board + bench) seen during the match: eliminated seats have their
    # units released to the pool before final stats, so end-of-match counts were always 0.
    peak_three_star_count: int = 0
    peak_four_star_count: int = 0
    first_3star_round: int | None = None
    lost_prev_round: bool = False
    losses: int = 0
    undead: float = 0.
    ability_progress: int = 0
    shield: str = "rage"
    summons: int = 0
    scouted: dict = field(default_factory=dict)
    ghost_board: dict[HexCoord, OwnedUnit] = field(default_factory=dict)

    def combat_side(self):
        return Side(self.ruler, self.losses, self.undead, self.shield)

def _unit_copies(stars: int) -> int:
    return 1 << (max(1, min(4, int(stars))) - 1)


def _base_team_cap_for_round(round_number: int) -> int:
    # Standard max team size is 6 troops (R1=2, R2=3, R3=4, R4=5, R5+=6)
    return min(6, max(2, round_number + 1))


class FourPlayerLobbyEnv:
    """Deterministic-seedable 4-player Merge Tactics Season 12 match simulator."""

    # Looking at the same rival again earlier than this ends the turn: a policy that only scouts would loop.
    rescout_seconds: float = 12

    def __init__(
        self,
        brains: Sequence[Any],
        *,
        rulers: Sequence[str] = (
            "spirit_empress",
            "spirit_empress",
            "spirit_empress",
            "royale_king",
        ),
        arena_modifier: str | None = None,
        seed: int = 42,
        max_rounds: int = 11,
        max_actions_per_round: int = 48,
        record_combats: bool = False,
    ) -> None:
        if len(brains) != 4 or len(rulers) != 4:
            raise ValueError("FourPlayerLobbyEnv requires exactly 4 brains and 4 rulers.")
        self.rng = random.Random(seed)
        self.max_rounds = max_rounds
        self.max_actions_per_round = max_actions_per_round
        self.record_combats = record_combats
        self.arena_modifier = (
            arena_modifier
            if arena_modifier is not None
            else self.rng.choice(TRAINING_ARENA_MODIFIERS)
        )

        # Shared Shop Pool: 2-cost=8, 3-cost=6, 4-cost=4, 5-cost=4; locked troops start at 0 until unlocked
        self.pool: dict[str, int] = {
            tid: pool_capacity_for_troop(tid) for tid in BASE_POOL_TROOP_IDS
        }
        for q_tid in QUEST_UNLOCK_TROOP_IDS:
            self.pool[q_tid] = 0

        all_trait_names = tuple(TRAITS.keys())
        self.special_tiles: dict[HexCoord, str] = self._init_special_tiles()
        self.seats: list[_SeatRuntime] = []
        for idx in range(4):
            brain = brains[idx]
            if callable(getattr(type(brain), "reset_match_state", None)):
                brain.reset_match_state()
            r_name = _normalize_id(rulers[idx]) or "spirit_empress"
            start_hp = 12 if r_name == "goblin_queen" else 10
            ruler_cap_bonus = 1 if r_name == "elixir_loong" else (-1 if r_name == "battle_machine" else 0)
            st = MatchShadowState(
                ruler=r_name,
                round_number=1,
                player_hp=start_hp,
                team_cap=max(1, 2 + ruler_cap_bonus),
                arena_modifier=self.arena_modifier,
                special_tiles=dict(self.special_tiles),
            )
            st.merges_this_round = 0  # type: ignore[attr-defined]
            st.total_merges_this_match = 0  # type: ignore[attr-defined]
            st.empress_bonus_elixir_this_round = 0  # type: ignore[attr-defined]
            d_tr = tuple(self.rng.choice([t for t in all_trait_names if TRAITS[t].category == cat])
                         for cat in ("origin", "role"))
            rt = _SeatRuntime(
                seat=idx,
                ruler=r_name,
                brain=brain,
                state=st,
                dummy_traits=(d_tr[0], d_tr[1]),
                extra_team_cap=ruler_cap_bonus,
            )
            self._grant_starting_unit(rt)
            if r_name == "dagger_duchess":
                rt.state.inventory_item_id = "dagger"
            if r_name == "grand_warden":
                rt.shield = self.rng.choices(("rage", "slow", "star", "lava"), (31, 31, 7, 31))[0]
            elif r_name == "echo_sage":
                self._place_non_cap_modifier(rt, "the_echo")
            elif r_name == "tomb_queen":
                self._place_non_cap_modifier(rt, "tombstone")
            if self.arena_modifier == "trait_dummy":
                self._place_non_cap_modifier(rt, "trait_dummy", stars=1)
            elif self.arena_modifier == "building_training":
                self._place_non_cap_modifier(rt, self.rng.choice(BUILDING_POOL_IDS), stars=2)
            elif self.arena_modifier == "equipment_training":
                self._grant_item_to_seat(rt, self.rng.choice(ARMORY_EQUIPMENT_IDS))
            self.seats.append(rt)

        self._elim_counter = 0
        self._combat_samples: list[CombatSample] = []

    def _init_special_tiles(self) -> dict[HexCoord, str]:
        if self.arena_modifier == "tile_training":
            return {HexCoord(1, self.rng.randint(1, 3)): "jump"}
        if self.arena_modifier == "cursed_tile":
            return {HexCoord(0, self.rng.randint(0, 4)): "cursed"}
        if self.arena_modifier == "invisibility_tile":
            return {HexCoord(3, self.rng.randint(1, 3)): "invisibility"}
        return {}

    def _place_non_cap_modifier(self, rt: _SeatRuntime, mod_unit_id: str, stars: int = 1) -> None:
        for c in (HexCoord(1, 2), HexCoord(1, 1), HexCoord(1, 3), HexCoord(2, 2), HexCoord(0, 0),
                  *(HexCoord(r, col) for r in range(4) for col in range(5))):
            if c not in rt.state.board:
                rt.state.board[c] = OwnedUnit(mod_unit_id, stars)
                return

    def _grant_item_to_seat(self, rt: _SeatRuntime, item_id: str) -> None:
        if rt.state.inventory_item_id is None:
            rt.state.inventory_item_id = item_id
            return
        for u in rt.state.board.values():
            if u.item_id is None and not is_board_modifier(u.troop_id):
                u.item_id = item_id
                return
        rt.queued_items.append(item_id)

    @staticmethod
    def _return_item(rt: _SeatRuntime, item_id: str) -> None:
        """A displaced item goes to the front of the inventory, as in the live tracker."""
        if rt.state.inventory_item_id is not None:
            rt.queued_items.append(rt.state.inventory_item_id)
        rt.state.inventory_item_id = item_id

    def _merge_item(self, rt: _SeatRuntime, recipient: OwnedUnit, item_id: str | None) -> None:
        if item_id is None:
            return
        if recipient.item_id is None:
            recipient.item_id = item_id
        else:
            self._return_item(rt, item_id)

    def _grant_starting_unit(self, rt: _SeatRuntime) -> None:
        # Starting random 2-Elixir troop is OUTSIDE the shared shop pool (/guides/shop-pool)!
        chosen = self.rng.choice(STARTER_2COST_TROOP_IDS)
        row = 0 if TROOPS[chosen].position_role in ("front_tank", "front_bruiser") else 3
        rt.state.board[HexCoord(row, 2)] = OwnedUnit(chosen, 1, pool_copies=0)

    def _return_unit_to_pool(self, rt: _SeatRuntime, unit: OwnedUnit | None) -> None:
        """Return only shop-backed copies of ``unit`` to the shared pool (generated copies don't pollute pool)."""
        if unit is None or is_board_modifier(unit.troop_id):
            return
        tid = _normalize_id(unit.troop_id)
        if tid not in self.pool:
            return
        backed = rt.pool_backed_copies.get(tid, 0)
        if backed <= 0:
            return
        ret = min(backed, unit.pool_copies if unit.pool_copies is not None else _unit_copies(unit.stars))
        rt.pool_backed_copies[tid] = backed - ret
        max_cap = pool_capacity_for_troop(tid)
        self.pool[tid] = min(max_cap, self.pool[tid] + ret)

    @staticmethod
    def _star_tier_counts(rt: _SeatRuntime) -> tuple[int, int]:
        all_u = [
            u for u in rt.state.board.values() if not is_board_modifier(u.troop_id)
        ] + [u for u in rt.state.bench if u is not None and not is_board_modifier(u.troop_id)]
        return (
            sum(1 for u in all_u if u.stars == 3),
            sum(1 for u in all_u if u.stars >= 4),
        )

    def _release_eliminated_player_pool(self, rt: _SeatRuntime) -> None:
        # Preserve a frozen copy of the eliminated player's final board for 3-player ghost fights
        # before releasing shop-backed copies back to the shared pool.
        rt.ghost_board = {
            c: OwnedUnit(u.troop_id, u.stars, u.item_id, 0)
            for c, u in rt.state.board.items()
        }
        for u in list(rt.state.board.values()):
            self._return_unit_to_pool(rt, u)
        for u in rt.state.bench:
            self._return_unit_to_pool(rt, u)
        for tid in rt.shop_tids:
            if tid and tid in self.pool:
                self.pool[tid] = min(pool_capacity_for_troop(tid), self.pool[tid] + 1)
        rt.pool_backed_copies.clear()
        rt.shop_tids = [None] * SHOP_SIZE
        rt.state.board.clear()
        rt.state.bench = [None] * BENCH_SIZE

    def _roll_shop(self, rt: _SeatRuntime) -> None:
        # Return previous unbought shop cards back into the shared pool first
        for old_tid in rt.shop_tids:
            if old_tid and old_tid in self.pool:
                self.pool[old_tid] = min(pool_capacity_for_troop(old_tid), self.pool[old_tid] + 1)
        rt.shop_tids = [None] * SHOP_SIZE

        allowed = [
            tid
            for tid, rem in self.pool.items()
            if rem > 0
            and (
                not TROOPS[tid].quest_unlock
                or tid in rt.state.unlocked_quest_troops
            )
        ]
        # recordings (3371 shops): the 3 cards are always distinct troops and every available
        # troop is equally likely (~4.2% each whatever its cost or copies left), so a draw is
        # uniform over troops with a copy in the pool, not weighted by the copies.
        for slot in range(SHOP_SIZE):
            avail = [tid for tid in allowed if self.pool.get(tid, 0) > 0
                     and (SIM_POOL_WEIGHTED_SHOP or tid not in rt.shop_tids)]
            if not avail:
                break
            if SIM_POOL_WEIGHTED_SHOP:
                pick = self.rng.choices(avail, weights=[self.pool[tid] for tid in avail], k=1)[0]
            else:
                pick = self.rng.choice(avail)
            self.pool[pick] -= 1
            rt.shop_tids[slot] = pick

    def _owns_merge_partner(self, rt: _SeatRuntime, tid: str, buy_stars: int = 1) -> bool:
        for u in rt.state.board.values():
            if _normalize_id(u.troop_id) == tid and u.stars == buy_stars and u.stars < 4:
                return True
        for u in rt.state.bench:
            if u is not None and _normalize_id(u.troop_id) == tid and u.stars == buy_stars and u.stars < 4:
                return True
        return False

    def _maybe_push_quests(self, rt: _SeatRuntime) -> None:
        total_q = rt.quests_claimed + len(rt.pending_quests)
        if total_q >= 3:
            return
        if rt.ruler == "spirit_empress":
            thresholds = EMPRESS_QUEST_THRESHOLDS
            progress = rt.total_merges
        elif rt.ruler in ("royale_king", "barbarian_king"):
            thresholds = HP_LOSS_QUEST_THRESHOLDS
            progress = rt.hp_lost_cumulative
        elif rt.ruler == "goblin_queen":
            thresholds = GOBLIN_QUEEN_QUEST_THRESHOLDS
            progress = rt.goblins_spawned_count
        elif rt.ruler == "elixir_loong":
            thresholds = ELIXIR_LOONG_WIN_THRESHOLDS
            progress = rt.rounds_won
        elif rt.ruler == "dagger_duchess":
            thresholds = DUCHESS_FAST_WIN_THRESHOLDS
            progress = rt.fast_rounds_won
        elif rt.ruler in QUESTS:
            thresholds, progress = QUESTS[rt.ruler], rt.ability_progress
        else:
            thresholds = HP_LOSS_QUEST_THRESHOLDS
            progress = rt.hp_lost_cumulative

        while (
            rt.quests_claimed + len(rt.pending_quests) < len(thresholds)
            and progress >= thresholds[rt.quests_claimed + len(rt.pending_quests)]
        ):
            tier_idx = rt.quests_claimed + len(rt.pending_quests)
            rt.pending_quests.append(self._sample_quest_pair(rt, tier_idx))

    def _record_merge_event(self, rt: _SeatRuntime) -> None:
        rt.merges_this_round += 1
        rt.total_merges += 1
        rt.state.merges_this_round = rt.merges_this_round  # type: ignore[attr-defined]
        rt.state.total_merges_this_match = rt.total_merges  # type: ignore[attr-defined]

        # Base Merge Rule (/guides/cycling): EVERY merge grants +1 Elixir to ALL Rulers!
        rt.elixir += 1

        # Spirit Empress Fusion Foresight (/rulers): +1 additional Elixir per merge (Max: 5 per round)
        if rt.ruler == "spirit_empress" and rt.empress_bonus_this_round < 5:
            rt.empress_bonus_this_round += 1
            rt.state.empress_bonus_elixir_this_round = rt.empress_bonus_this_round  # type: ignore[attr-defined]
            rt.elixir += 1

        # Tier 2 Quest Merge More: +1 Elixir each merge for next 10 merges
        if rt.state.merge_elixir_charges > 0:
            rt.state.merge_elixir_charges -= 1
            rt.elixir += 1

        # Modifier Merge Training (/modifiers): +1 / +2 / +3 Elixir Orb after 1st / 2nd / 3rd merge!
        if self.arena_modifier == "merge_training" and rt.merges_this_round <= 3:
            rt.elixir += rt.merges_this_round

        self._maybe_push_quests(rt)

    def _pick_board_or_cost_copy(self, rt: _SeatRuntime, tier_idx: int) -> str | None:
        weights = COPY_COST_WEIGHTS[tier_idx]
        for roster in (rt.state.board.values(), rt.state.bench):
            by_cost: dict[int, list[str]] = {}
            for unit in roster:
                if not unit or unit.stars >= 4:
                    continue
                tid = _normalize_id(unit.troop_id)
                if tid in TROOPS and TROOPS[tid].cost in weights:
                    by_cost.setdefault(TROOPS[tid].cost, []).append(tid)
            if by_cost:
                cost = self.rng.choices(list(by_cost), [weights[c] for c in by_cost])[0]
                return f"{self.rng.choice(by_cost[cost])}_{tier_idx + 1}star"
        return None

    def _trusty_trait(self, rt: _SeatRuntime) -> str | None:
        counts = self._active_board_trait_counts(rt)
        if not counts:
            return None
        best = max(counts.values())
        return self.rng.choice(sorted(t for t, n in counts.items() if n == best)) + "_emblem"

    def _sample_quest_pair(self, rt: _SeatRuntime, tier_idx: int) -> tuple[str, str]:
        """Exact Season 12 Ruler Quest 2.0 reward pools (/quest-orbs)."""
        locked_unowned = [
            t for t in QUEST_UNLOCK_TROOP_IDS if t not in rt.state.unlocked_quest_troops
        ] or list(QUEST_UNLOCK_TROOP_IDS)
        if tier_idx == 0:
            # Tier 1 (2 random from 5): Extra Elixir (+3), Steady Income (+1x5), New Recruit (1*), Armory, 1* Copy
            pool_q = [
                "extra_elixir",
                "steady_income",
                f"{self.rng.choice(locked_unowned)}_1star",
                self.rng.choice(ARMORY_EQUIPMENT_IDS),
                self._pick_board_or_cost_copy(rt, 0),
            ]
        elif tier_idx == 1:
            # Tier 2 (2 random from 5): Merge More (+1x10), Random Recruit (2*), Trusty Trait, Trait Dummy, 2* Copy
            pool_q = [
                "merge_more",
                f"{self.rng.choice(locked_unowned)}_2star",
                self._trusty_trait(rt),
                "trait_dummy",
                self._pick_board_or_cost_copy(rt, 1),
            ]
        else:
            # Tier 3 (2 random from 4): Allied Advance (+1 cap), Hidden Recruit (3*), Legendary Find, 3* Copy
            pool_q = [
                "team_size",
                "hidden_recruit",
                self.rng.choice(LEGENDARY_EQUIPMENT_IDS),
                self._pick_board_or_cost_copy(rt, 2),
            ]
        picks = self.rng.sample([q for q in pool_q if q], k=2)
        return (picks[0], picks[1])

    def _unlock_locked_troop_in_pool(self, rt: _SeatRuntime, tid: str) -> None:
        if tid in QUEST_UNLOCK_TROOP_IDS and tid not in rt.state.unlocked_quest_troops:
            rt.state.unlocked_quest_troops.add(tid)
            # Ensure shared pool is initialized once when first player unlocks this troop
            if self.pool.get(tid, 0) == 0 and not any(
                tid in s.pool_backed_copies for s in self.seats
            ):
                self.pool[tid] = pool_capacity_for_troop(tid)

    def _add_unit_with_cascade(
        self,
        rt: _SeatRuntime,
        tid: str,
        stars: int = 1,
        item_id: str | None = None,
        *,
        from_pool: bool = False,
        unlock_if_locked: bool = False,
        shop_copies: int | None = None,
    ) -> bool:
        stars = max(1, min(4, stars))
        if unlock_if_locked:
            self._unlock_locked_troop_in_pool(rt, tid)
        count = (_unit_copies(stars) if from_pool else 0) if shop_copies is None else shop_copies
        if count:
            rt.pool_backed_copies[tid] = rt.pool_backed_copies.get(tid, 0) + count

        # Direct merge into matching board copy first, then bench copy
        if stars < 4:
            for coord in sorted(rt.state.board.keys()):
                bu = rt.state.board[coord]
                if _normalize_id(bu.troop_id) == tid and bu.stars == stars:
                    bu.pool_copies = (bu.pool_copies or 0) + count
                    bu.stars += 1
                    self._merge_item(rt, bu, item_id)
                    self._record_merge_event(rt)
                    self._resolve_all_merges(rt)
                    return True
            for i in range(BENCH_SIZE):
                su = rt.state.bench[i]
                if su is not None and _normalize_id(su.troop_id) == tid and su.stars == stars:
                    su.pool_copies = (su.pool_copies or 0) + count
                    su.stars += 1
                    self._merge_item(rt, su, item_id)
                    self._record_merge_event(rt)
                    self._resolve_all_merges(rt)
                    return True

        empty_idx = next((i for i, u in enumerate(rt.state.bench) if u is None), None)
        if empty_idx is None:
            # Generated orb overflow when bench is full: convert to instant sell refund so orb value isn't lost
            if not from_pool and tid in TROOPS:
                rt.elixir += effective_sell_refund(tid, stars)
                if item_id is not None:
                    self._return_item(rt, item_id)
                return True
            if count:
                rt.pool_backed_copies[tid] -= count
            return False
        rt.state.bench[empty_idx] = OwnedUnit(tid, stars, item_id, count)
        self._resolve_all_merges(rt)
        return True

    def _resolve_all_merges(self, rt: _SeatRuntime) -> None:
        while True:
            merged = False
            coords = sorted(rt.state.board.keys())
            for idx_a, ca in enumerate(coords):
                ua = rt.state.board[ca]
                if is_board_modifier(ua.troop_id) or ua.stars >= 4:
                    continue
                for bi in range(BENCH_SIZE):
                    ub = rt.state.bench[bi]
                    if (
                        ub is not None
                        and _normalize_id(ub.troop_id) == _normalize_id(ua.troop_id)
                        and ub.stars == ua.stars
                    ):
                        ua.pool_copies = (ua.pool_copies or 0) + (ub.pool_copies or 0)
                        ua.stars += 1
                        self._merge_item(rt, ua, ub.item_id)
                        rt.state.bench[bi] = None
                        self._record_merge_event(rt)
                        merged = True
                        break
                if merged:
                    break
                for cb in coords[idx_a + 1 :]:
                    ub2 = rt.state.board[cb]
                    if (
                        _normalize_id(ub2.troop_id) == _normalize_id(ua.troop_id)
                        and ub2.stars == ua.stars
                    ):
                        ua.pool_copies = (ua.pool_copies or 0) + (ub2.pool_copies or 0)
                        ua.stars += 1
                        self._merge_item(rt, ua, ub2.item_id)
                        del rt.state.board[cb]
                        self._record_merge_event(rt)
                        merged = True
                        break
                if merged:
                    break
            if merged:
                continue
            for i in range(BENCH_SIZE):
                ui = rt.state.bench[i]
                if ui is None or is_board_modifier(ui.troop_id) or ui.stars >= 4:
                    continue
                for j in range(i + 1, BENCH_SIZE):
                    uj = rt.state.bench[j]
                    if (
                        uj is not None
                        and _normalize_id(uj.troop_id) == _normalize_id(ui.troop_id)
                        and uj.stars == ui.stars
                    ):
                        ui.pool_copies = (ui.pool_copies or 0) + (uj.pool_copies or 0)
                        ui.stars += 1
                        self._merge_item(rt, ui, uj.item_id)
                        rt.state.bench[j] = None
                        self._record_merge_event(rt)
                        merged = True
                        break
                if merged:
                    break
            if not merged:
                break

    def _apply_quest_reward(self, rt: _SeatRuntime, reward_id: str) -> None:
        qspec = get_quest_reward(reward_id)
        rt.state.chosen_quests.append(reward_id)
        rt.quests_claimed += 1
        if reward_id in ("merge_more", "merge_elixir"):
            rt.state.merge_elixir_charges += 10
        elif reward_id == "steady_income":
            rt.state.steady_income_rounds += 5
        elif reward_id == "extra_elixir":
            rt.elixir += qspec.granted_elixir
        elif reward_id == "team_size" or qspec.category == "team_size":
            rt.extra_team_cap += 1
            rt.state.team_cap += 1
        elif reward_id == "trait_dummy":
            self._place_non_cap_modifier(rt, "trait_dummy", stars=1)
        elif qspec.granted_item_id:
            self._grant_item_to_seat(rt, qspec.granted_item_id)
        elif qspec.granted_troop_id:
            tid = qspec.granted_troop_id
            g_stars = max(1, min(3, int(qspec.granted_stars or 1)))
            # Quest Reward copies are OUTSIDE the shared shop pool (/guides/shop-pool)!
            self._add_unit_with_cascade(
                rt,
                tid,
                stars=g_stars,
                from_pool=False,
                unlock_if_locked=(tid in QUEST_UNLOCK_TROOP_IDS),
            )
        elif reward_id in ("new_recruit", "random_recruit", "hidden_recruit"):
            locked = [t for t in QUEST_UNLOCK_TROOP_IDS if t not in rt.state.unlocked_quest_troops]
            pick = self.rng.choice(locked or QUEST_UNLOCK_TROOP_IDS)
            self._add_unit_with_cascade(
                rt, pick, stars={"hidden_recruit": 3, "random_recruit": 2, "new_recruit": 1}[reward_id], from_pool=False, unlock_if_locked=True
            )

    @staticmethod
    def _combat_board(rt: _SeatRuntime) -> dict[HexCoord, OwnedUnit]:
        return rt.state.board if rt.alive else rt.ghost_board

    def _active_board_trait_counts(self, rt: _SeatRuntime) -> dict[str, int]:
        counts: dict[str, int] = {}
        seen_troops: set[str] = set()
        has_dummy = False
        for u in self._combat_board(rt).values():
            tid = _normalize_id(u.troop_id)
            if tid == "trait_dummy":
                has_dummy = True
                continue
            if is_board_modifier(tid) or tid not in TROOPS:
                continue
            spec = TROOPS[tid]
            unit_traits = set(spec.traits)
            if tid not in seen_troops:
                seen_troops.add(tid)
                for tr in unit_traits:
                    counts[tr] = counts.get(tr, 0) + 1
            if u.item_id:
                ispec = get_item(u.item_id)
                if ispec.kind == "emblem" and ispec.granted_trait in TRAITS:
                    if ispec.granted_trait not in unit_traits:
                        counts[ispec.granted_trait] = counts.get(ispec.granted_trait, 0) + 1
        if has_dummy:
            for d_tr in rt.dummy_traits:
                counts[d_tr] = counts.get(d_tr, 0) + 1
        if rt.ruler == "goblin_queen":
            counts["goblin"] = counts.get("goblin", 0) + 1
        elif rt.ruler == "barbarian_king":
            counts["clan"] = counts.get("clan", 0) + 1
        return counts

    def _spawn_goblin_trait_orbs(self, rt: _SeatRuntime) -> None:
        """Goblin Trait [2]/[4]/[6] Combat Start Goblin Orbs (/traits #3)."""
        gob_cnt = self._active_board_trait_counts(rt).get("goblin", 0)
        if gob_cnt < 2:
            return
        drops: list[str] = []
        if gob_cnt >= 6:
            drops.append(self.rng.choice(GOBLIN_ORB_2_POOL))
            drops.append("dart_goblin")
            drops.append("goblin_machine")
        elif gob_cnt >= 4:
            drops.append(self.rng.choice(GOBLIN_ORB_2_3_POOL))
            drops.append(self.rng.choice(GOBLIN_ORB_3_4_POOL))
        else:
            drops.append(self.rng.choice(GOBLIN_ORB_2_3_POOL))

        for g_tid in drops:
            rt.goblins_spawned_count += 1
            self._add_unit_with_cascade(rt, g_tid, stars=1, from_pool=False)
        self._maybe_push_quests(rt)

    def _build_observation(
        self,
        rt: _SeatRuntime,
        *,
        round_number: int,
        next_opp_seat: int,
        time_left: int,
        scouted_seat: int | None = None,
    ) -> ScreenObservation:
        if (rt.state.matchup_round, rt.state.matchup_slot) != (round_number, next_opp_seat):
            rt.state.next_opponent_has_assassins = False
        rt.state.matchup_round = round_number
        rt.state.matchup_slot = next_opp_seat
        rt.state.next_opponent_known = True
        opponents_bar: list[OpponentSlotReading] = []
        for s_other in self.seats:
            # A portrait popup is a transient merge event. Never synthesize one
            # from an opponent's strongest unit at every decision before scouting.
            opponents_bar.append(
                OpponentSlotReading(
                    slot=s_other.seat,
                    is_self=(s_other.seat == rt.seat),
                    is_next_opponent=(s_other.seat == next_opp_seat),
                    alive=s_other.alive,
                    hp=max(0, s_other.state.player_hp),
                    ruler=s_other.ruler,
                )
            )

        if rt.pending_quests:
            q0, q1 = rt.pending_quests[0]
            return ScreenObservation(
                mode=ScreenMode.QUEST_CHOICE,
                round_number=round_number,
                time_left=time_left,
                elixir=rt.elixir,
                player_hp=rt.state.player_hp,
                team_deployed=sum(
                    1 for u in rt.state.board.values() if not is_board_modifier(u.troop_id)
                ),
                team_cap=rt.state.team_cap,
                quest_options=(
                    QuestOption(0, reward_id=q0, raw_label=q0, confidence=0.99),
                    QuestOption(1, reward_id=q1, raw_label=q1, confidence=0.99),
                ),
                opponents=tuple(opponents_bar),
                arena_modifier=self.arena_modifier,
                special_tiles=dict(self.special_tiles),
            )

        buy_stars = (
            2
            if (self.arena_modifier == "first_choice" and rt.state.first_choice_available)
            else 1
        )
        is_free = self.arena_modifier == "first_free" and rt.state.first_free_available
        offers: list[ShopOffer] = []
        for slot_i in range(SHOP_SIZE):
            tid = rt.shop_tids[slot_i]
            if tid is None:
                offers.append(ShopOffer(slot_i))
            elif self.arena_modifier == "mystery_shop" and slot_i == 2:
                eff_c = 0 if is_free else 3
                offers.append(
                    ShopOffer(
                        slot=slot_i,
                        troop_id=None,
                        cost=3,
                        affordable=(rt.elixir >= eff_c),
                        has_upgrade_arrow=False,
                        confidence=0.95,
                    )
                )
            else:
                c = TROOPS[tid].cost
                eff_c = 0 if is_free else c
                offers.append(
                    ShopOffer(
                        slot=slot_i,
                        troop_id=tid,
                        cost=c,
                        affordable=(rt.elixir >= eff_c),
                        has_upgrade_arrow=self._owns_merge_partner(rt, tid, buy_stars),
                        confidence=0.98,
                    )
                )

        bench_readings = tuple(
            SlotReading(
                occupied=(u is not None),
                stars=(u.stars if u is not None else None),
                troop_id=(u.troop_id if u is not None else None),
                has_item=bool(u is not None and u.item_id is not None),
            )
            for u in rt.state.bench
        )
        board_readings = {
            coord: SlotReading(
                occupied=True,
                stars=u.stars,
                troop_id=u.troop_id,
                has_item=(u.item_id is not None),
            )
            for coord, u in rt.state.board.items()
        }

        scouted_board: dict[HexCoord, SlotReading] = {}
        scouted_traits: tuple[str, ...] = ()
        scouted_tiles: dict[HexCoord, str] = {}
        if scouted_seat is not None and 0 <= scouted_seat < 4 and scouted_seat != rt.seat:
            opp_rt = self.seats[scouted_seat]
            scouted_traits = tuple(sorted(t for t, n in self._active_board_trait_counts(opp_rt).items() if n >= 2))
            scouted_tiles = dict(opp_rt.state.special_tiles)
            for c_o, u_o in self._combat_board(opp_rt).items():
                scouted_board[c_o] = SlotReading(
                    occupied=True,
                    stars=u_o.stars,
                    troop_id=u_o.troop_id,
                    has_item=(u_o.item_id is not None), item_id=u_o.item_id,
                    card_level=opp_rt.state.card_levels.get(u_o.troop_id),
                )
            scouted_board = self._scout_view(opp_rt, scouted_board)

        active_tc = self._active_board_trait_counts(rt)
        has_dummy_on_board = any(
            _normalize_id(u.troop_id) == "trait_dummy" for u in rt.state.board.values()
        )
        rt.state.active_trait_counts = dict(active_tc)
        rt.state.dummy_traits = rt.dummy_traits if has_dummy_on_board else ()

        return ScreenObservation(
            mode=ScreenMode.DEPLOY,
            round_number=round_number,
            time_left=time_left,
            elixir=rt.elixir,
            player_hp=rt.state.player_hp,
            team_deployed=sum(
                1 for u in rt.state.board.values() if not is_board_modifier(u.troop_id)
            ),
            team_cap=rt.state.team_cap,
            shop=(offers[0], offers[1], offers[2]),
            inventory_item_id=rt.state.inventory_item_id,
            has_inventory_item=(rt.state.inventory_item_id is not None),
            bench_slots=bench_readings,
            board_slots=board_readings,
            opponents=tuple(opponents_bar),
            scouted_board_slots=scouted_board,
            scouted_active_traits=scouted_traits,
            scouted_special_tiles=scouted_tiles,
            scouted_opponent_slot=scouted_seat,
            scout_age=0. if scouted_board else None,
            arena_modifier=self.arena_modifier,
            special_tiles=dict(self.special_tiles),
            active_trait_counts=active_tc,
        )

    def _scout_view(self, opponent: _SeatRuntime, board: dict[HexCoord, SlotReading]) -> dict[HexCoord, SlotReading]:
        """What a scout of ``opponent`` shows. The base league has perfect vision."""
        return board

    def _sync_scout_intel(self, rt: _SeatRuntime, target_seat: int, round_number: int) -> None:
        if not (0 <= target_seat < 4) or target_seat == rt.seat:
            return
        rt.state.scouted_slots_this_round.add(target_seat)
        rt.state.last_scouted_round = round_number

        # No peeking at other seats' benches, hidden shop cards or unscouted boards.
        opponent = self.seats[target_seat]
        opp_board = self._combat_board(opponent)
        if (rt.state.matchup_round, rt.state.matchup_slot) == (round_number, target_seat):
            rt.state.next_opponent_has_assassins = self._active_board_trait_counts(opponent).get("assassin", 0) >= 2
        rt.scouted[target_seat] = tuple((u.troop_id, u.stars) for u in opp_board.values()
                                        if u.troop_id in TROOPS)
        rt.state.opponent_bench_counts[target_seat] = (
            sum(b is not None for b in opponent.state.bench) if opponent.alive else 0
        )
        taken = {}
        rt.state.opponent_traits_seen.clear()
        rt.state.lobby_has_assassins = False
        for seat, board in rt.scouted.items():
            assassins = {tid for tid, _ in board if "assassin" in TROOPS[tid].traits}
            if not self.seats[seat].alive:
                continue
            traits = set()
            for tid, stars in board:
                taken[tid] = taken.get(tid, 0) + _unit_copies(stars)
                traits.update(TROOPS[tid].traits)
            rt.state.opponent_traits_seen[seat] = traits
            rt.state.lobby_has_assassins |= len(assassins) >= 2
        rt.state.opponent_pool_taken = taken

    def _deploy_time_left(self, rt: _SeatRuntime, step_idx: int) -> int:
        """Displayed clock before an action. Zero ends the phase."""
        return max(2, 30 - (step_idx * 26) // max(1, self.max_actions_per_round))

    def _wait_continues(self, rt: _SeatRuntime) -> bool:
        """True when the policy is asked again later in the phase instead of ending its turn."""
        return False

    def _action_lands(self, rt: _SeatRuntime, action: Any) -> bool:
        """Charge execution costs. False means that the input had no effect in the game."""
        return True

    def _execute_deploy_turn(
        self, rt: _SeatRuntime, round_number: int, next_opp_seat: int
    ) -> None:
        last_scouted: int | None = None
        last_peek_left = 0
        for step_idx in range(self.max_actions_per_round):
            time_left = self._deploy_time_left(rt, step_idx)
            if time_left <= 0:
                break
            obs = self._build_observation(
                rt,
                round_number=round_number,
                next_opp_seat=next_opp_seat,
                time_left=time_left,
                scouted_seat=last_scouted,
            )
            if obs.scouted_board_slots:
                # The deploy loop advances a simulated clock. A remembered scout
                # does not become fresh every time the brain makes a purchase.
                obs = replace(obs, scout_age=float(max(0, last_peek_left - time_left)))
            action = rt.brain.choose_action(obs, rt.state)
            kind = action.kind

            if kind == ActionKind.WAIT:
                if self._wait_continues(rt):
                    continue
                break
            if not self._action_lands(rt, action):
                continue

            if kind == ActionKind.CHOOSE_QUEST and rt.pending_quests:
                q_pair = rt.pending_quests.pop(0)
                q_idx = 1 if action.quest_index == 1 else 0
                self._apply_quest_reward(rt, q_pair[q_idx])
                continue

            if kind == ActionKind.SCOUT_OPPONENT:
                target = action.opponent_slot
                if target is None or target == rt.seat or not (0 <= target < 4):
                    break
                if target in rt.state.scouted_slots_this_round and last_scouted == target and time_left > self.rescout_seconds:
                    break
                self._sync_scout_intel(rt, target, round_number)
                last_scouted = target
                last_peek_left = time_left
                continue

            if kind == ActionKind.RETURN_FROM_SCOUT:
                last_scouted = None
                continue

            if kind == ActionKind.EQUIP_ITEM:
                th = action.target_hex
                if (
                    rt.state.inventory_item_id is not None
                    and th is not None
                    and th in rt.state.board
                    and rt.state.board[th].item_id is None
                    and not is_board_modifier(rt.state.board[th].troop_id)
                ):
                    rt.state.board[th].item_id = rt.state.inventory_item_id
                    rt.state.inventory_item_id = rt.queued_items.pop() if rt.queued_items else None
                    continue
                break

            if kind == ActionKind.UNEQUIP_ITEM:
                sh = action.source_hex
                if (
                    rt.state.inventory_item_id is None
                    and sh is not None
                    and sh in rt.state.board
                    and rt.state.board[sh].item_id is not None
                ):
                    rt.state.inventory_item_id = rt.state.board[sh].item_id
                    rt.state.board[sh].item_id = None
                    continue
                break

            if kind == ActionKind.BUY_SHOP:
                s_idx = action.shop_slot
                if s_idx is None or not (0 <= s_idx < SHOP_SIZE):
                    break
                tid = rt.shop_tids[s_idx]
                if tid is None:
                    break
                is_free = (
                    self.arena_modifier == "first_free" and rt.state.first_free_available
                )
                is_choice = (
                    self.arena_modifier == "first_choice" and rt.state.first_choice_available
                )
                raw_cost = 3 if (self.arena_modifier == "mystery_shop" and s_idx == 2) else TROOPS[tid].cost
                cost = 0 if is_free else raw_cost
                buy_stars = 2 if is_choice else 1
                if rt.elixir < cost:
                    break
                can_fit = any(u is None for u in rt.state.bench) or self._owns_merge_partner(
                    rt, tid, buy_stars
                )
                if not can_fit:
                    break
                rt.elixir -= cost
                rt.shop_tids[s_idx] = None
                if is_free:
                    rt.state.first_free_available = False
                if is_choice:
                    rt.state.first_choice_available = False
                    # First Choice extra copy is modifier-generated outside the pool (/guides/shop-pool),
                    # while 1 copy came from the shop slot itself:
                    self._add_unit_with_cascade(rt, tid, stars=2, shop_copies=1)
                else:
                    self._add_unit_with_cascade(rt, tid, stars=1, from_pool=True)
                # Every purchase in Merge Tactics refreshes all 3 shop slots!
                self._roll_shop(rt)
                continue

            if is_board_sale(action):
                u_sell = rt.state.board.get(action.source_hex)
                if u_sell is None or not board_sale_evidence(rt.state, obs, action.source_hex, action.reason):
                    break
                refund = effective_sell_refund(u_sell.troop_id, u_sell.stars)
                if self.arena_modifier == "smart_trade":
                    rt.pending_next_round_elixir += 1
                elif self.arena_modifier == "trade_training" and u_sell.stars == 2:
                    rt.two_stars_sold_this_round += 1
                    if rt.two_stars_sold_this_round <= 3:
                        refund += rt.two_stars_sold_this_round + 1
                rt.elixir += refund
                self._return_unit_to_pool(rt, u_sell)
                del rt.state.board[action.source_hex]
                continue

            if kind == ActionKind.SELL_BENCH:
                b_idx = action.bench_slot
                if b_idx is None or not (0 <= b_idx < BENCH_SIZE):
                    break
                u_sell = rt.state.bench[b_idx]
                if u_sell is None or not (
                    sell_evidence(rt.state, obs, b_idx)
                    or emergency_sale_evidence(rt.state, obs, b_idx, action.reason)
                ):
                    break
                refund = effective_sell_refund(u_sell.troop_id, u_sell.stars)
                if self.arena_modifier == "smart_trade":
                    # Exact /modifiers Smart Trade: +1 Elixir NEXT round per troop sold!
                    rt.pending_next_round_elixir += 1
                elif self.arena_modifier == "trade_training" and u_sell.stars == 2:
                    # Exact /modifiers Trade Training: +2 / +3 / +4 Elixir for 1st / 2nd / 3rd 2-Star sold!
                    rt.two_stars_sold_this_round += 1
                    if rt.two_stars_sold_this_round <= 3:
                        refund += rt.two_stars_sold_this_round + 1
                rt.elixir += refund
                if u_sell.item_id is not None:
                    self._return_item(rt, u_sell.item_id)
                self._return_unit_to_pool(rt, u_sell)
                rt.state.bench[b_idx] = None
                continue

            if kind == ActionKind.BENCH_TO_BOARD:
                b_idx = action.bench_slot
                th = action.target_hex
                if (
                    b_idx is None
                    or not (0 <= b_idx < BENCH_SIZE)
                    or th is None
                    or rt.state.bench[b_idx] is None
                ):
                    break
                real_board = sum(
                    1 for u in rt.state.board.values() if not is_board_modifier(u.troop_id)
                )
                displaced = rt.state.board.get(th)
                if displaced is None and real_board >= rt.state.team_cap:
                    break
                if displaced is not None and is_board_modifier(displaced.troop_id):
                    break
                if displaced is not None and displaced.item_id is not None:
                    self._return_item(rt, displaced.item_id)
                    displaced.item_id = None
                rt.state.board[th] = rt.state.bench[b_idx]  # type: ignore[assignment]
                rt.state.bench[b_idx] = displaced
                continue

            if kind == ActionKind.BOARD_TO_BENCH:
                sh = action.source_hex
                if sh is None or sh not in rt.state.board:
                    break
                if is_board_modifier(rt.state.board[sh].troop_id):
                    break
                b_idx = action.bench_slot
                if b_idx is None:
                    b_idx = next((i for i, u in enumerate(rt.state.bench) if u is None), None)
                if b_idx is None or not (0 <= b_idx < BENCH_SIZE):
                    break
                disp = rt.state.bench[b_idx]
                benched_u = rt.state.board[sh]
                if benched_u.item_id is not None:
                    self._return_item(rt, benched_u.item_id)
                    benched_u.item_id = None
                rt.state.bench[b_idx] = benched_u
                if disp is not None:
                    rt.state.board[sh] = disp
                else:
                    del rt.state.board[sh]
                continue

            if kind == ActionKind.MOVE_ON_BOARD:
                sh = action.source_hex
                th = action.target_hex
                if (
                    sh is None
                    or th is None
                    or sh == th
                    or sh not in rt.state.board
                    or is_board_modifier(rt.state.board[sh].troop_id)
                ):
                    break
                src_u = rt.state.board[sh]
                dst_u = rt.state.board.get(th)
                if dst_u is not None and is_board_modifier(dst_u.troop_id):
                    break
                rt.state.board[th] = src_u
                if dst_u is not None:
                    rt.state.board[sh] = dst_u
                else:
                    del rt.state.board[sh]
                continue

            break

        # End-of-deploy safety auto-fill (mirrors Merge Tactics auto-deploy if under team cap)
        real_board = sum(
            1 for u in rt.state.board.values() if not is_board_modifier(u.troop_id)
        )
        while real_board < rt.state.team_cap:
            b_idx = next((i for i, u in enumerate(rt.state.bench) if u is not None), None)
            if b_idx is None:
                break
            u_dep = rt.state.bench[b_idx]
            assert u_dep is not None
            pref_rows = (
                (0, 1, 2, 3)
                if get_troop(u_dep.troop_id).position_role in ("front_tank", "front_bruiser")
                else (3, 2, 1, 0)
            )
            placed = False
            for r in pref_rows:
                for c in (2, 1, 3, 0, 4):
                    hc = HexCoord(r, c)
                    if hc not in rt.state.board:
                        rt.state.board[hc] = u_dep
                        rt.state.bench[b_idx] = None
                        real_board += 1
                        placed = True
                        break
                if placed:
                    break
            if not placed:
                break

        # Pandora's Bench B4 transform / Echo Bench B4 1-Star clone (outside pool!)
        if self.arena_modifier == "pandoras_bench":
            b4 = rt.state.bench[4]
            if b4 is not None and not is_board_modifier(b4.troop_id):
                target_cost = get_troop(b4.troop_id).cost
                same_cost = [
                    t
                    for t in BASE_POOL_TROOP_IDS
                    if TROOPS[t].cost == target_cost
                    and t != _normalize_id(b4.troop_id)
                ]
                if same_cost:
                    new_t = self.rng.choice(same_cost)
                    self._return_unit_to_pool(rt, b4)
                    rt.state.bench[4] = None
                    self._add_unit_with_cascade(
                        rt, new_t, stars=b4.stars, item_id=b4.item_id, from_pool=False
                    )
        elif self.arena_modifier == "echo_bench":
            b4 = rt.state.bench[4]
            if b4 is not None and not is_board_modifier(b4.troop_id):
                tid_e = _normalize_id(b4.troop_id)
                if tid_e in TROOPS:
                    self._add_unit_with_cascade(rt, tid_e, stars=1, from_pool=False)

    def _apply_combat_start_and_combat_elixir(
        self,
        rt: _SeatRuntime,
        *,
        won: bool,
        ticks: int,
        enemies_defeated: int,
        first_kill_tid: str | None,
        elapsed_seconds: float | None = None,
        combat_elixir: int = 0,
        ruler_progress: int = 0,
        undead_gain: float = 0.,
    ) -> None:
        # 1. Trait Training (/modifiers): 1 / 3 / 10 Elixir first time any Trait hits [2] / [4] / [6]
        t_counts = self._active_board_trait_counts(rt)
        if self.arena_modifier == "trait_training":
            max_t = max(t_counts.values(), default=0)
            for tier_n, bonus_e in ((2, 1), (4, 3), (6, 10)):
                if max_t >= tier_n and tier_n not in rt.trait_training_tiers_hit:
                    rt.trait_training_tiers_hit.add(tier_n)
                    rt.elixir += bonus_e

        # 2. Goblin Trait [2]/[4]/[6] Combat-Start Goblin Orbs (/traits #3)
        self._spawn_goblin_trait_orbs(rt)

        combat_sec = elapsed_seconds if elapsed_seconds is not None else ticks / TICKS_PER_SECOND
        rt.elixir += combat_elixir
        rt.ability_progress += ruler_progress
        rt.undead += undead_gain
        if rt.lost_prev_round:
            rt.losses += 1
        if rt.ruler in ("echo_sage", "tomb_queen"):
            tid, thresholds = (("the_echo", (2, 4, 8)) if rt.ruler == "echo_sage"
                               else ("tombstone", (4, 8, 16)))
            for unit in rt.state.board.values():
                if unit.troop_id == tid:
                    unit.stars = 1 + sum(rt.ability_progress >= n for n in thresholds)
        # 4. Goblin Queen Greener Grin (/rulers #3): 33% chance per defeated enemy to gain a Goblin
        if rt.ruler == "goblin_queen" and enemies_defeated > 0:
            for _ in range(enemies_defeated):
                if self.rng.random() < 0.33:
                    g_pick = self.rng.choices(
                        ("stab_goblin", "spear_goblin", "dart_goblin", "goblin_machine"),
                        weights=(31.25, 31.25, 25.0, 12.5),
                        k=1,
                    )[0]
                    rt.goblins_spawned_count += 1
                    self._add_unit_with_cascade(rt, g_pick, stars=1, from_pool=False)

        # 5. You're Mine (/modifiers #16): Gain 1-Star copy of first enemy troop defeated
        if self.arena_modifier == "youre_mine" and first_kill_tid:
            fk = _normalize_id(first_kill_tid)
            if fk in TROOPS and not is_board_modifier(fk):
                self._add_unit_with_cascade(rt, fk, stars=1, from_pool=False)

        # 6. Trait Gift (/modifiers #14): Round End +1 Elixir per active Trait (>= 2)
        if self.arena_modifier == "trait_gift":
            active_tr = sum(1 for cnt in t_counts.values() if cnt >= 2)
            rt.elixir += active_tr

        # 7. Win / Fast-Win Quest Tracking (Elixir Loong & Dagger Duchess)
        if won:
            rt.rounds_won += 1
            if fast_win(won, combat_sec):
                rt.fast_rounds_won += 1
                rt.state.fast_wins = rt.fast_rounds_won
        self._maybe_push_quests(rt)

    def _to_sim_units(self, rt: _SeatRuntime) -> list[SimUnit]:
        units: list[SimUnit] = []
        for coord, u in self._combat_board(rt).items():
            bldg = is_board_modifier(u.troop_id)
            items = (u.item_id,) if (u.item_id and u.item_id in ITEMS) else ()
            tile = self.special_tiles.get(coord)
            units.append(
                SimUnit(
                    troop_id=_normalize_id(u.troop_id),
                    stars=max(1, min(4, int(u.stars))),
                    coord=(coord.row, coord.col),
                    items=items,
                    tile=tile,
                    is_building=bldg,
                    card_level=rt.state.card_levels.get(_normalize_id(u.troop_id)),
                )
            )
        return units

    def run_match(self) -> LobbyMatchResult:
        rounds_played = 0
        for rnd in range(1, self.max_rounds + 1):
            alive_seats = [rt for rt in self.seats if rt.alive]
            if len(alive_seats) <= 1:
                break
            rounds_played = rnd
            base_cap = _base_team_cap_for_round(rnd)
            # Refresh random Jump Tile each round in Tile Training (/modifiers #5)
            if self.arena_modifier == "tile_training":
                self.special_tiles = self._init_special_tiles()
                for rt_s in alive_seats:
                    rt_s.state.special_tiles = dict(self.special_tiles)

            # Pair alive opponents for this round
            alive_ids = [rt.seat for rt in alive_seats]
            self.rng.shuffle(alive_ids)
            pairings: list[tuple[int, int, bool]] = []  # (seat_a, seat_b, b_is_ghost)
            if len(alive_ids) == 4:
                pairings.append((alive_ids[0], alive_ids[1], False))
                pairings.append((alive_ids[2], alive_ids[3], False))
            elif len(alive_ids) == 3:
                pairings.append((alive_ids[0], alive_ids[1], False))
                eliminated_ghosts = [
                    rt for rt in self.seats if not rt.alive and rt.ghost_board
                ]
                if eliminated_ghosts:
                    ghost_seat = max(eliminated_ghosts, key=lambda r: r.elimination_order).seat
                    pairings.append((alive_ids[2], ghost_seat, True))
                else:
                    pairings.append((alive_ids[2], alive_ids[0], True))
            elif len(alive_ids) == 2:
                pairings.append((alive_ids[0], alive_ids[1], False))

            next_opp_for: dict[int, int] = {}
            for sa, sb, ghost in pairings:
                next_opp_for[sa] = sb
                if not ghost:
                    next_opp_for[sb] = sa

            # Start-of-round economy, quests, and shop refresh
            for rt in alive_seats:
                rt.rounds_survived = rnd
                rt.state.round_number = rnd
                rt.state.team_cap = max(1, min(8, base_cap + rt.extra_team_cap))
                if rt.ruler == "battle_machine" and rnd in (1, 3, 5, 8):
                    # Replace the previous ruler building, keeping arena buildings.
                    previous = getattr(rt, "_machine_unit", None)
                    for coord, unit in list(rt.state.board.items()):
                        if previous is unit:
                            del rt.state.board[coord]
                    old = set(rt.state.board)
                    self._place_non_cap_modifier(rt, self.rng.choice(BUILDING_POOL_IDS),
                                                 (1, 3, 5, 8).index(rnd)+1)
                    rt._machine_unit = next((v for k, v in rt.state.board.items() if k not in old), None)
                rt.merges_this_round = 0
                rt.two_stars_sold_this_round = 0
                rt.empress_bonus_this_round = 0
                rt.state.merges_this_round = 0  # type: ignore[attr-defined]
                rt.state.empress_bonus_elixir_this_round = 0  # type: ignore[attr-defined]
                rt.state.scouted_slots_this_round.clear()
                rt.state.next_opponent_has_assassins = False
                rt.state.first_free_available = self.arena_modifier == "first_free"
                rt.state.first_choice_available = self.arena_modifier == "first_choice"

                # Base round Elixir income (/updates/season-11-november-rotation & S12): 5 Elixir/round!
                if rnd > 1:
                    rt.elixir += 5
                if rt.ruler == "elixir_loong":
                    rt.elixir += 1
                if rt.pending_next_round_elixir > 0:
                    rt.elixir += rt.pending_next_round_elixir
                    rt.pending_next_round_elixir = 0
                # Exact /quest-orbs Steady Income: +1 Elixir at start of round for 5 rounds!
                if rt.state.steady_income_rounds > 0:
                    rt.elixir += 1
                    rt.state.steady_income_rounds -= 1
                # Orb Galore (/modifiers #9): 1-Star 3-Elixir Troop Orb each round!
                if self.arena_modifier == "orb_galore" and rnd >= 2:
                    self._add_unit_with_cascade(
                        rt, self.rng.choice(BASE_3COST_TROOP_IDS), stars=1, from_pool=False
                    )
                # Royale King Royal Commission (/rulers #1): Losing grants +4..8 random bonus Elixir!
                if rt.ruler == "royale_king" and rt.lost_prev_round:
                    rt.elixir += self.rng.randint(4, 8)
                rt.lost_prev_round = False

                self._maybe_push_quests(rt)
                # The shop carries over between rounds (recordings: 289/289 round boundaries
                # kept the same 3 cards); only purchases refresh it. MT_SIM_ROUND_SHOP_ROLL=1 restores
                # the old free reroll every round.
                if SIM_ROUND_SHOP_ROLL or all(t is None for t in rt.shop_tids):
                    self._roll_shop(rt)

            # Deploy turns
            for rt in alive_seats:
                self._execute_deploy_turn(rt, rnd, next_opp_for.get(rt.seat, (rt.seat + 1) % 4))
                if rnd == 3:
                    rt.merges_by_r3 = rt.total_merges
                elif rnd == 5:
                    rt.merges_by_r5 = rt.total_merges
                stars_sum = sum(
                    u.stars for u in rt.state.board.values() if not is_board_modifier(u.troop_id)
                )
                if stars_sum > rt.max_board_stars_sum:
                    rt.max_board_stars_sum = stars_sum
                c3_now, c4_now = self._star_tier_counts(rt)
                rt.peak_three_star_count = max(rt.peak_three_star_count, c3_now)
                rt.peak_four_star_count = max(rt.peak_four_star_count, c4_now)
                if (c3_now > 0 or c4_now > 0) and rt.first_3star_round is None:
                    rt.first_3star_round = rnd

            # Combat resolution via mt_sim.simulate_round
            newly_eliminated: list[tuple[int, _SeatRuntime]] = []
            for sa, sb, b_is_ghost in pairings:
                rta = self.seats[sa]
                rtb = self.seats[sb]
                units_a = self._to_sim_units(rta)
                units_b = self._to_sim_units(rtb)
                c_seed = self.rng.randint(1, 1_000_000_000)
                sim_res = simulate_round(
                    units_a,
                    units_b,
                    seed=c_seed,
                    our_traits=self._active_board_trait_counts(rta),
                    opp_traits=self._active_board_trait_counts(rtb),
                    modifier=self.arena_modifier,
                    context=(rta.combat_side(), rtb.combat_side()),
                )

                if self.record_combats and units_a and units_b:
                    win_v = 1.0 if sim_res.win else (0.5 if sim_res.hp_delta == 0 else 0.0)
                    self._combat_samples.append(
                        CombatSample(
                            round_number=rnd,
                            arena_modifier=self.arena_modifier,
                            board_a=[
                                (u.troop_id, u.stars, u.coord, u.items[0] if u.items else None)
                                for u in units_a
                                if not u.is_building
                            ],
                            board_b=[
                                (u.troop_id, u.stars, u.coord, u.items[0] if u.items else None)
                                for u in units_b
                                if not u.is_building
                            ],
                            win_a=win_v,
                            hp_delta_a=sim_res.hp_delta,
                        )
                    )

                defeated_by_a, defeated_by_b = sim_res.defeated

                if sim_res.hp_delta < 0:
                    dmg_to_a = abs(sim_res.hp_delta)
                    rta.state.player_hp -= dmg_to_a
                    rta.hp_lost_cumulative += dmg_to_a
                    rta.lost_prev_round = True
                elif sim_res.hp_delta > 0 and not b_is_ghost:
                    dmg_to_b = abs(sim_res.hp_delta)
                    rtb.state.player_hp -= dmg_to_b
                    rtb.hp_lost_cumulative += dmg_to_b
                    rtb.lost_prev_round = True

                self._apply_combat_start_and_combat_elixir(
                    rta,
                    won=(sim_res.hp_delta > 0),
                    ticks=sim_res.ticks,
                    elapsed_seconds=quest_seconds(sim_res.elapsed_seconds),
                    enemies_defeated=defeated_by_a,
                    first_kill_tid=sim_res.first_kills[0], combat_elixir=sim_res.combat_elixir[0],
                    ruler_progress=sim_res.ruler_progress[0], undead_gain=sim_res.undead_gain[0],
                )
                if not b_is_ghost:
                    self._apply_combat_start_and_combat_elixir(
                        rtb,
                        won=(sim_res.hp_delta < 0),
                        ticks=sim_res.ticks,
                        elapsed_seconds=quest_seconds(sim_res.elapsed_seconds),
                        enemies_defeated=defeated_by_b,
                        first_kill_tid=sim_res.first_kills[1], combat_elixir=sim_res.combat_elixir[1],
                        ruler_progress=sim_res.ruler_progress[1], undead_gain=sim_res.undead_gain[1],
                    )

            for rt in alive_seats:
                if rt.state.player_hp <= 0:
                    rt.alive = False
                    newly_eliminated.append((rt.state.player_hp, rt))

            newly_eliminated.sort(key=lambda item: item[0])
            for _, rt_dead in newly_eliminated:
                self._elim_counter += 1
                rt_dead.elimination_order = self._elim_counter
                self._release_eliminated_player_pool(rt_dead)
                # Orb Galore (/modifiers #9): Every time a player is eliminated, survivors get a 3-cost Troop Orb!
                if self.arena_modifier == "orb_galore":
                    for rt_surv in self.seats:
                        if rt_surv.alive:
                            self._add_unit_with_cascade(
                                rt_surv,
                                self.rng.choice(BASE_3COST_TROOP_IDS),
                                stars=1,
                                from_pool=False,
                            )

        ranked_all = sorted(
            self.seats,
            key=lambda rt: (
                1 if rt.alive else 0,
                rt.state.player_hp if rt.alive else rt.elimination_order,
                rt.max_board_stars_sum,
                rt.total_merges,
            ),
            reverse=True,
        )
        placement_by_seat: dict[int, int] = {}
        for rank_idx, rt in enumerate(ranked_all, start=1):
            placement_by_seat[rt.seat] = rank_idx

        stats_out: list[SeatStats] = []
        for rt in self.seats:
            c3_end, c4_end = self._star_tier_counts(rt)
            c3 = max(c3_end, rt.peak_three_star_count)
            c4 = max(c4_end, rt.peak_four_star_count)
            m_r3 = rt.merges_by_r3 if rt.rounds_survived >= 3 else rt.total_merges
            m_r5 = rt.merges_by_r5 if rt.rounds_survived >= 5 else rt.total_merges
            stats_out.append(
                SeatStats(
                    seat=rt.seat,
                    ruler=rt.ruler,
                    placement=placement_by_seat[rt.seat],
                    final_hp=rt.state.player_hp,
                    rounds_survived=rt.rounds_survived,
                    total_merges=rt.total_merges,
                    merges_by_r3=m_r3,
                    merges_by_r5=m_r5,
                    max_board_stars_sum=rt.max_board_stars_sum,
                    three_star_count=c3,
                    four_star_count=c4,
                    quests_completed=rt.quests_claimed,
                    fast_rounds_won=rt.fast_rounds_won,
                    quests_offered=rt.quests_claimed + len(rt.pending_quests),
                    first_3star_round=rt.first_3star_round,
                )
            )

        return LobbyMatchResult(
            arena_modifier=self.arena_modifier,
            rounds_played=rounds_played,
            seat_stats=tuple(stats_out),
            combat_samples=self._combat_samples,
        )
