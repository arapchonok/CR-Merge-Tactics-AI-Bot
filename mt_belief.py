"""Stage 3A: Open-card profile & Bayesian shared-pool belief tracker (`mt_belief.py`).

Models:
- Open-card catalog `A = BASE_24 | unlocked_quest_troops` (24 base troops + up to 5 quest unlocks).
- Exact visible subtractions (our board/bench/shop + scouted opponent boards/popups) with
  star-to-copy equivalence (`1★=1, 2★=2, 3★=4, 4★=8`) and board-modifier filtering.
- Eliminated opponent handling (dead slots clear hidden pressure and return pool copies).
- Bayesian Dirichlet / trait-affinity hidden opponent bench & 3-slot shop reserve priors.
- Exact / interpolated hypergeometric roll hit probabilities.
- 1v1 / 4★ card denial value, Mystery Shop EV, and Royale King hold-streak EV helpers.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from contracts import (
    BENCH_SIZE,
    SHOP_SIZE,
    MatchShadowState,
    OpponentSlotReading,
    ScreenObservation,
    ShopOffer,
)
from mt_rules import pool_capacity_for_troop
from mt_data import ITEMS, TRAITS, TROOPS, _normalize_id, is_board_modifier

BASE_24_TROOP_IDS: frozenset[str] = frozenset(
    tid for tid, spec in TROOPS.items() if not spec.quest_unlock
)
BASE_24: frozenset[str] = BASE_24_TROOP_IDS

QUEST_UNLOCK_TROOP_IDS: frozenset[str] = frozenset(
    tid for tid, spec in TROOPS.items() if spec.quest_unlock
)
QUEST_UNLOCK_TROOPS: frozenset[str] = QUEST_UNLOCK_TROOP_IDS

_ALL_TROOP_IDS: frozenset[str] = frozenset(TROOPS.keys())
_TROOP_TRAITS: dict[str, tuple[str, ...]] = {
    tid: spec.traits for tid, spec in TROOPS.items()
}
_TROOP_COSTS: dict[str, int] = {tid: spec.cost for tid, spec in TROOPS.items()}
_TROOP_POWERS: dict[str, float] = {tid: spec.base_power for tid, spec in TROOPS.items()}
_VALID_TRAIT_IDS: frozenset[str] = frozenset(TRAITS.keys())


def _fast_norm_id(raw_id: Any) -> str:
    if not isinstance(raw_id, str) or not raw_id:
        return ""
    if raw_id in _ALL_TROOP_IDS:
        return raw_id
    return _normalize_id(raw_id)


def _fast_norm_trait(raw_trait: Any) -> str:
    if not isinstance(raw_trait, str) or not raw_trait:
        return ""
    if raw_trait in _VALID_TRAIT_IDS:
        return raw_trait
    return _normalize_id(raw_trait)


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def copies_for_stars(stars: int | None) -> int:
    """Return shared-pool copy count for a unit's star tier (1->1, 2->2, 3->4, 4->8)."""
    if stars is None or isinstance(stars, bool):
        return 0
    try:
        stars_int = int(stars)
    except (TypeError, ValueError):
        return 0
    if stars_int <= 0:
        return 0
    clamped = 4 if stars_int > 4 else stars_int
    return 1 << (clamped - 1)


def active_catalog(
    unlocked_quest_troops: Iterable[str] | None = None,
    *,
    extra_observed: Iterable[str] | None = None,
) -> set[str]:
    """Return active pool catalog A = BASE_24 union valid normalized troop IDs."""
    catalog: set[str] = set(BASE_24_TROOP_IDS)
    for source in (unlocked_quest_troops, extra_observed):
        if source is None:
            continue
        for raw_tid in source:
            norm = _fast_norm_id(raw_tid)
            if norm in _ALL_TROOP_IDS and not is_board_modifier(norm):
                catalog.add(norm)
    return catalog


def _exact_hypergeom_at_least(population: int, successes: int, draws: int, needed: int) -> float:
    """Exact P(X >= needed) for X ~ Hypergeometric(N=population, K=successes, n=draws)."""
    if needed <= 0:
        return 1.0
    if population <= 0 or draws <= 0 or successes < needed or draws < needed:
        return 0.0
    if draws >= population:
        return 1.0
    failures = population - successes
    if draws > failures + needed - 1:
        return 1.0

    total_ways = math.comb(population, draws)
    if total_ways <= 0:
        return 0.0

    max_hits = min(successes, draws)
    min_hits = max(0, draws - failures)
    if min_hits >= needed:
        return 1.0

    # Choose the shorter summation side: complement P(X < needed) vs direct P(X >= needed).
    if needed - min_hits <= max_hits - needed + 1:
        below_ways = 0
        for hits in range(min_hits, needed):
            below_ways += math.comb(successes, hits) * math.comb(failures, draws - hits)
        prob = 1.0 - (below_ways / total_ways)
    else:
        hit_ways = 0
        for hits in range(needed, max_hits + 1):
            hit_ways += math.comb(successes, hits) * math.comb(failures, draws - hits)
        prob = hit_ways / total_ways

    if prob <= 0.0:
        return 0.0
    if prob >= 1.0:
        return 1.0
    return prob


# The real shop draws 3 distinct troops uniformly among those with a copy left (recordings);
# MT_UNIFORM_TROOP_SHOP=0 restores the copy-weighted hypergeometric model.
UNIFORM_TROOP_SHOP = __import__("os").environ.get("MT_UNIFORM_TROOP_SHOP", "1") != "0"


def hypergeom_at_least(
    population: int,
    successes: float,
    draws: int,
    needed: int = 1,
) -> float:
    """Hypergeometric P(X >= needed) supporting fractional successes via linear interpolation."""
    if needed <= 0:
        return 1.0
    if population <= 0 or draws <= 0 or successes <= 0.0:
        return 0.0

    pop = int(population)
    drw = min(pop, int(draws))
    if drw < needed:
        return 0.0

    succ_f = min(float(pop), float(successes))
    k_lo = int(math.floor(succ_f))
    k_hi = int(math.ceil(succ_f))
    if k_hi < needed:
        return 0.0

    if k_lo == k_hi:
        return _exact_hypergeom_at_least(pop, k_lo, drw, needed)

    frac = succ_f - k_lo
    p_lo = _exact_hypergeom_at_least(pop, k_lo, drw, needed)
    p_hi = _exact_hypergeom_at_least(pop, k_hi, drw, needed)
    prob = (1.0 - frac) * p_lo + frac * p_hi
    if prob <= 0.0:
        return 0.0
    if prob >= 1.0:
        return 1.0
    return prob


@dataclass(frozen=True, slots=True)
class MysteryShopValuation:
    expected_cost: float
    expected_elixir_gain: float
    expected_base_power: float
    merge_hit_prob: float
    synergy_hit_prob: float
    expected_value: float


class BeliefPoolTracker:
    """Bayesian shared-pool and opponent hidden-belief tracker for Merge Tactics."""

    def __init__(
        self,
        *,
        pool_copies: int | None = None,
        shop_reserve_weight: float = 0.25,
    ) -> None:
        self._pool_copies = None if pool_copies is None else max(1, int(pool_copies))
        self._shop_reserve_weight = max(0.0, float(shop_reserve_weight))
        self.reset()

    def reset(self) -> None:
        """Reset all tracked pool, catalog, and opponent beliefs for a fresh match."""
        self._unlocked_quest_troops: set[str] = set()
        self._active_catalog: set[str] = set(BASE_24_TROOP_IDS)
        self._known_taken: dict[str, int] = {}
        self._our_taken: dict[str, int] = {}
        self._shop_taken: dict[str, int] = {}
        self._opp_known_taken: dict[str, int] = {}
        self._hard_remaining: dict[str, float] = {
            tid: float(self._pool_copies or pool_capacity_for_troop(tid)) for tid in BASE_24_TROOP_IDS
        }
        self._effective_remaining: dict[str, float] = dict(self._hard_remaining)
        self._total_remaining_hard = sum(float(self._pool_copies or pool_capacity_for_troop(t)) for t in BASE_24_TROOP_IDS)
        self._total_remaining_effective: float = self._total_remaining_hard

        self._alive_opponent_slots: set[int] = set()
        self._eliminated_slots: set[int] = set()
        self._opponent_bench_counts: dict[int, int] = {}
        self._opponent_traits_seen: dict[int, set[str]] = {}
        self._slot_hidden_probs: dict[int, dict[str, float]] = {}
        self._slot_expected_hidden: dict[int, dict[str, float]] = {}
        self._slot_weights: dict[int, dict[str, float]] = {}
        self._expected_hidden_bench: dict[str, float] = {}
        self._expected_hidden_shop: dict[str, float] = {}
        self._num_living_shop: int = 0

        self._round_number: int = 1
        self._arena_modifier: str | None = None
        self._owned_copies: dict[str, int] = {}
        self._owned_traits: set[str] = set()

    def active_catalog(
        self,
        unlocked_quest_troops: Iterable[str] | None = None,
        *,
        extra_observed: Iterable[str] | None = None,
    ) -> set[str]:
        """Return active catalog A. Uses tracked unlocks when unlocked_quest_troops is None."""
        source = (
            self._unlocked_quest_troops
            if unlocked_quest_troops is None
            else unlocked_quest_troops
        )
        return active_catalog(source, extra_observed=extra_observed)

    def _collect_unlocks(
        self,
        state: MatchShadowState | Mapping[str, Any] | None,
        opps: Sequence[Any],
        obs: ScreenObservation | None,
        shop_items: Sequence[Any],
    ) -> set[str]:
        unlocks: set[str] = set()

        def _maybe_add(raw_tid: Any) -> None:
            norm = _fast_norm_id(raw_tid)
            if norm in QUEST_UNLOCK_TROOP_IDS:
                unlocks.add(norm)

        raw_unlocks = _get_field(state, "unlocked_quest_troops", None)
        if raw_unlocks:
            for tid in raw_unlocks:
                _maybe_add(tid)

        board = _get_field(state, "board", None)
        if isinstance(board, Mapping):
            for unit in board.values():
                if unit is not None:
                    _maybe_add(_get_field(unit, "troop_id", None))

        bench = _get_field(state, "bench", None)
        if bench:
            for unit in bench:
                if unit is not None:
                    _maybe_add(_get_field(unit, "troop_id", None))

        opp_taken = _get_field(state, "opponent_pool_taken", None)
        if isinstance(opp_taken, Mapping):
            for tid, count in opp_taken.items():
                if count and float(count) > 0.0:
                    _maybe_add(tid)

        for offer in shop_items:
            if offer is not None:
                _maybe_add(_get_field(offer, "troop_id", None))

        if obs is not None:
            obs_bench = _get_field(obs, "bench_slots", None)
            if obs_bench:
                for slot_reading in obs_bench:
                    if slot_reading is not None:
                        _maybe_add(_get_field(slot_reading, "troop_id", None))

            obs_board = _get_field(obs, "board_slots", None)
            if isinstance(obs_board, Mapping):
                for slot_reading in obs_board.values():
                    if slot_reading is not None:
                        _maybe_add(_get_field(slot_reading, "troop_id", None))

            scouted_board = _get_field(obs, "scouted_board_slots", None)
            if isinstance(scouted_board, Mapping):
                for slot_reading in scouted_board.values():
                    if slot_reading is not None:
                        _maybe_add(_get_field(slot_reading, "troop_id", None))

        for opp in opps:
            if opp is not None:
                _maybe_add(_get_field(opp, "popup_troop_id", None))

        return unlocks

    def update_from_state(
        self,
        state: MatchShadowState | Mapping[str, Any] | None,
        opponents: Sequence[OpponentSlotReading] | None = None,
        *,
        obs: ScreenObservation | None = None,
        shop: Sequence[ShopOffer] | None = None,
        opponent_bench_counts: Mapping[int, int] | None = None,
        arena_modifier: str | None = None,
    ) -> None:
        """Recompute pool counts, active catalog, and Bayesian opponent beliefs cleanly."""
        round_raw = _get_field(state, "round_number", None)
        if round_raw is None and obs is not None:
            round_raw = _get_field(obs, "round_number", 1)
        round_num = int(round_raw) if round_raw is not None else 1
        if round_num < self._round_number:
            self.reset()
        self._round_number = max(1, round_num)

        if arena_modifier is not None:
            self._arena_modifier = arena_modifier
        else:
            self._arena_modifier = _get_field(
                state, "arena_modifier", _get_field(obs, "arena_modifier", None)
            )

        shop_items: Sequence[Any]
        if shop is not None:
            shop_items = shop
        elif obs is not None:
            shop_items = _get_field(obs, "shop", ()) or ()
        else:
            shop_items = ()

        opps: Sequence[Any]
        if opponents is not None:
            opps = opponents
        elif obs is not None:
            opps = _get_field(obs, "opponents", ()) or ()
        else:
            opps = ()

        # 1. Active catalog A = BASE_24 | observed/unlocked quest troops.
        self._unlocked_quest_troops = self._collect_unlocks(state, opps, obs, shop_items)
        catalog = set(BASE_24_TROOP_IDS) | self._unlocked_quest_troops
        self._active_catalog = catalog

        # 2. Exact visible subtractions: our board + our bench + visible shop + opponent known taken.
        our_taken: dict[str, int] = {}
        owned_traits: set[str] = set()

        def _add_our_unit(unit: Any) -> None:
            if unit is None:
                return
            tid = _fast_norm_id(_get_field(unit, "troop_id", None))
            if tid not in catalog or is_board_modifier(tid):
                return
            stars = _get_field(unit, "stars", 1)
            backed = _get_field(unit, "pool_copies", None)
            copies = copies_for_stars(stars) if backed is None else min(copies_for_stars(stars), max(0, backed))
            if copies > 0:
                our_taken[tid] = our_taken.get(tid, 0) + copies
            for tr in _TROOP_TRAITS[tid]:
                owned_traits.add(tr)
            item_id = _fast_norm_id(_get_field(unit, "item_id", None))
            if item_id in ITEMS:
                granted = ITEMS[item_id].granted_trait
                if granted:
                    owned_traits.add(granted)

        if state is not None:
            board = _get_field(state, "board", None)
            if isinstance(board, Mapping):
                for unit in board.values():
                    _add_our_unit(unit)
            bench = _get_field(state, "bench", None)
            if bench:
                for unit in bench:
                    _add_our_unit(unit)
        elif obs is not None:
            obs_board = _get_field(obs, "board_slots", None)
            if isinstance(obs_board, Mapping):
                for slot_r in obs_board.values():
                    if _get_field(slot_r, "occupied", False):
                        _add_our_unit(slot_r)
            obs_bench = _get_field(obs, "bench_slots", None)
            if obs_bench:
                for slot_r in obs_bench:
                    if _get_field(slot_r, "occupied", False):
                        _add_our_unit(slot_r)

        shop_taken: dict[str, int] = {}
        for offer in shop_items:
            if offer is None:
                continue
            tid = _fast_norm_id(_get_field(offer, "troop_id", None))
            if tid in catalog and not is_board_modifier(tid):
                shop_taken[tid] = shop_taken.get(tid, 0) + 1

        # 3. Opponent alive / eliminated tracking + known taken.
        alive_slots: set[int] = set()
        eliminated_slots: set[int] = set()
        self_slots: set[int] = set()
        next_opp_slot: int | None = None
        popup_counts: dict[str, int] = {}

        for opp in opps:
            if opp is None:
                continue
            slot_val = _get_field(opp, "slot", None)
            if slot_val is None:
                continue
            slot = int(slot_val)
            if _get_field(opp, "is_self", False):
                self_slots.add(slot)
                continue
            hp_val = _get_field(opp, "hp", None)
            alive_flag = bool(_get_field(opp, "alive", True))
            is_dead = (not alive_flag) or (hp_val is not None and int(hp_val) <= 0)
            if is_dead:
                eliminated_slots.add(slot)
                continue
            alive_slots.add(slot)
            if _get_field(opp, "is_next_opponent", False):
                next_opp_slot = slot
            p_tid = _fast_norm_id(_get_field(opp, "popup_troop_id", None))
            if p_tid in catalog and not is_board_modifier(p_tid):
                p_stars = _get_field(opp, "popup_stars", 1)
                c = copies_for_stars(1 if p_stars is None else p_stars)
                if c > 0:
                    popup_counts[p_tid] = max(popup_counts.get(p_tid, 0), c)

        opp_known_taken: dict[str, int] = {}
        raw_opp_taken = _get_field(state, "opponent_pool_taken", None)
        # If opps were explicitly provided and ALL opponents are eliminated, ignore any stale opp taken.
        all_opps_eliminated = bool(opps) and bool(eliminated_slots) and not alive_slots
        if not all_opps_eliminated and isinstance(raw_opp_taken, Mapping):
            for raw_tid, count_val in raw_opp_taken.items():
                tid = _fast_norm_id(raw_tid)
                if tid in catalog and not is_board_modifier(tid):
                    c = max(0, int(count_val))
                    if c > 0:
                        opp_known_taken[tid] = opp_known_taken.get(tid, 0) + c

        if not all_opps_eliminated:
            for tid, c in popup_counts.items():
                if opp_known_taken.get(tid, 0) < c:
                    opp_known_taken[tid] = c
            if obs is not None:
                scouted_board = _get_field(obs, "scouted_board_slots", None)
                if isinstance(scouted_board, Mapping):
                    scouted_counts: dict[str, int] = {}
                    for slot_r in scouted_board.values():
                        if slot_r is None or not _get_field(slot_r, "occupied", False):
                            continue
                        tid = _fast_norm_id(_get_field(slot_r, "troop_id", None))
                        if tid in catalog and not is_board_modifier(tid):
                            stars = _get_field(slot_r, "stars", 1)
                            scouted_counts[tid] = scouted_counts.get(tid, 0) + copies_for_stars(
                                1 if stars is None else stars
                            )
                    for tid, c in scouted_counts.items():
                        if opp_known_taken.get(tid, 0) < c:
                            opp_known_taken[tid] = c

        known_taken: dict[str, int] = {}
        hard_remaining: dict[str, float] = {}
        total_hard = 0.0
        for tid in catalog:
            pool_cap = self._pool_copies or pool_capacity_for_troop(tid)
            taken = our_taken.get(tid, 0) + shop_taken.get(tid, 0) + opp_known_taken.get(tid, 0)
            if taken > pool_cap:
                taken = pool_cap
            known_taken[tid] = taken
            hr = pool_cap - float(taken)
            if hr < 0.0:
                hr = 0.0
            hard_remaining[tid] = hr
            total_hard += hr

        self._owned_copies = dict(our_taken)
        self._owned_traits = owned_traits
        self._our_taken = our_taken
        self._shop_taken = shop_taken
        self._opp_known_taken = opp_known_taken
        self._known_taken = known_taken
        self._hard_remaining = hard_remaining
        self._total_remaining_hard = total_hard

        # 4. Collect opponent bench counts & traits seen (filtering out self & eliminated slots).
        excluded_slots = eliminated_slots | self_slots
        raw_bc = (
            opponent_bench_counts
            if opponent_bench_counts is not None
            else (_get_field(state, "opponent_bench_counts", None) or {})
        )
        bench_counts: dict[int, int] = {}
        if isinstance(raw_bc, Mapping):
            for slot_k, bc_val in raw_bc.items():
                slot = int(slot_k)
                if slot in excluded_slots:
                    continue
                bc = max(0, min(BENCH_SIZE, int(bc_val)))
                bench_counts[slot] = bc
        scout_slot = _get_field(obs, "scouted_opponent_slot", None)
        if scout_slot is None:
            scout_slot = next_opp_slot
        if scout_slot in excluded_slots:
            scout_slot = None
        if obs is not None and scout_slot is not None and scout_slot not in bench_counts:
            scouted_bc = _get_field(obs, "scouted_bench_count", None)
            if scouted_bc is not None:
                bench_counts[scout_slot] = max(0, min(BENCH_SIZE, int(scouted_bc)))

        raw_traits = _get_field(state, "opponent_traits_seen", None) or {}
        traits_seen: dict[int, set[str]] = {}
        if isinstance(raw_traits, Mapping):
            for slot_k, tr_set in raw_traits.items():
                slot = int(slot_k)
                if slot in excluded_slots or not tr_set:
                    continue
                norm_trs = {
                    nt for nt in (_fast_norm_trait(t) for t in tr_set) if nt in _VALID_TRAIT_IDS
                }
                if norm_trs:
                    traits_seen[slot] = norm_trs
        if obs is not None and scout_slot is not None:
            scouted_trs = _get_field(obs, "scouted_active_traits", ()) or ()
            if scouted_trs:
                s_trs = traits_seen.setdefault(scout_slot, set())
                for t in scouted_trs:
                    nt = _fast_norm_trait(t)
                    if nt in _VALID_TRAIT_IDS:
                        s_trs.add(nt)

        hidden_slots = set(alive_slots)
        for slot in bench_counts:
            if slot not in excluded_slots:
                hidden_slots.add(slot)
        for slot in traits_seen:
            if slot not in excluded_slots:
                hidden_slots.add(slot)

        self._alive_opponent_slots = alive_slots if opps else set(hidden_slots)
        self._eliminated_slots = eliminated_slots
        self._opponent_bench_counts = bench_counts
        self._opponent_traits_seen = traits_seen

        # 5. Bayesian Dirichlet / trait-affinity hidden opponent bench & shop beliefs.
        slot_probs: dict[int, dict[str, float]] = {}
        slot_expected: dict[int, dict[str, float]] = {}
        slot_weights: dict[int, dict[str, float]] = {}
        expected_hidden_bench: dict[str, float] = {tid: 0.0 for tid in catalog}

        for slot in sorted(hidden_slots):
            bc = bench_counts.get(slot, 0)
            s_traits = traits_seen.get(slot, ())
            alphas: dict[str, float] = {}
            alpha_sum = 0.0

            for tid in catalog:
                hr = hard_remaining[tid]
                if hr <= 0.0:
                    alphas[tid] = 0.0
                    continue
                if s_traits:
                    matches = 0
                    for tr in _TROOP_TRAITS[tid]:
                        if tr in s_traits:
                            matches += 1
                    if matches >= 2:
                        affinity = 9.0
                    elif matches == 1:
                        affinity = 4.5
                    else:
                        affinity = 1.0
                else:
                    affinity = 1.0
                a = hr * affinity
                alphas[tid] = a
                alpha_sum += a

            weights: dict[str, float] = {}
            probs: dict[str, float] = {}
            exp_copies: dict[str, float] = {}

            if alpha_sum > 0.0:
                inv_alpha_sum = 1.0 / alpha_sum
                for tid in catalog:
                    w = alphas[tid] * inv_alpha_sum
                    weights[tid] = w
                    if bc > 0 and w > 0.0:
                        p = 1.0 - (1.0 - w) ** bc
                        if p < 0.0:
                            p = 0.0
                        elif p > 1.0:
                            p = 1.0
                        probs[tid] = p
                        ec = bc * w
                        if ec > hard_remaining[tid]:
                            ec = hard_remaining[tid]
                        exp_copies[tid] = ec
                        expected_hidden_bench[tid] += ec
                    else:
                        probs[tid] = 0.0
                        exp_copies[tid] = 0.0
            else:
                for tid in catalog:
                    weights[tid] = 0.0
                    probs[tid] = 0.0
                    exp_copies[tid] = 0.0

            slot_weights[slot] = weights
            slot_probs[slot] = probs
            slot_expected[slot] = exp_copies

        self._slot_weights = slot_weights
        self._slot_hidden_probs = slot_probs
        self._slot_expected_hidden = slot_expected
        self._expected_hidden_bench = expected_hidden_bench

        # Living opponents' 3-slot shop reserve.
        if opps:
            num_living_shop = len(alive_slots)
        else:
            num_living_shop = len(hidden_slots)
        self._num_living_shop = num_living_shop

        shop_reserve_total = self._shop_reserve_weight * float(SHOP_SIZE) * float(num_living_shop)
        expected_hidden_shop: dict[str, float] = {}
        effective_remaining: dict[str, float] = {}
        total_effective = 0.0

        for tid in catalog:
            hr = hard_remaining[tid]
            if hr <= 0.0:
                expected_hidden_shop[tid] = 0.0
                effective_remaining[tid] = 0.0
                continue
            sh = (shop_reserve_total * (hr / total_hard)) if (total_hard > 0.0 and shop_reserve_total > 0.0) else 0.0
            expected_hidden_shop[tid] = sh
            hidden_total = expected_hidden_bench[tid] + sh
            if hidden_total > hr:
                hidden_total = hr
            eff = hr - hidden_total
            if eff < 0.0:
                eff = 0.0
            effective_remaining[tid] = eff
            total_effective += eff

        self._expected_hidden_shop = expected_hidden_shop
        self._effective_remaining = effective_remaining
        self._total_remaining_effective = total_effective

    def remaining_copies(self, troop_id: str, *, include_hidden: bool = True) -> float:
        """Return remaining pool copies for troop_id (0.0 if unknown or outside active catalog)."""
        norm = _fast_norm_id(troop_id)
        if norm not in self._active_catalog:
            return 0.0
        if include_hidden:
            return self._effective_remaining.get(norm, 0.0)
        return self._hard_remaining.get(norm, 0.0)

    def total_remaining_pool(self, *, include_hidden: bool = True) -> float:
        """Return total remaining copies summed across the active catalog."""
        return self._total_remaining_effective if include_hidden else self._total_remaining_hard

    def opponent_hidden_probs(
        self,
        opponent_slot: int | None = None,
        *,
        include_shop_reserve: bool = False,
    ) -> dict[str, float]:
        """Return per-troop probability in [0.0, 1.0] that opponent(s) hold >= 1 hidden copy."""
        if opponent_slot is not None:
            slot = int(opponent_slot)
            if slot in self._eliminated_slots or slot not in self._slot_hidden_probs:
                return {}
            base = dict(self._slot_hidden_probs[slot])
            if not include_shop_reserve or self._shop_reserve_weight <= 0.0:
                return base
            total_hard = self._total_remaining_hard
            if total_hard <= 0.0:
                return base
            draw_frac = self._shop_reserve_weight * float(SHOP_SIZE)
            out: dict[str, float] = {}
            for tid, p_bench in base.items():
                hr = self._hard_remaining.get(tid, 0.0)
                if hr <= 0.0:
                    out[tid] = 0.0
                    continue
                w_shop = hr / total_hard
                p_shop = 1.0 - (1.0 - w_shop) ** draw_frac
                p = 1.0 - (1.0 - p_bench) * (1.0 - p_shop)
                out[tid] = max(0.0, min(1.0, p))
            return out

        # Aggregate across all active hidden opponent slots: P(any opponent holds >= 1 copy).
        if not self._slot_hidden_probs and not (include_shop_reserve and self._num_living_shop > 0):
            return {}
        out_agg: dict[str, float] = {}
        total_hard = self._total_remaining_hard
        shop_draws = (
            self._shop_reserve_weight * float(SHOP_SIZE) * float(self._num_living_shop)
            if include_shop_reserve and self._num_living_shop > 0
            else 0.0
        )
        for tid in self._active_catalog:
            not_held = 1.0
            for probs in self._slot_hidden_probs.values():
                not_held *= 1.0 - probs.get(tid, 0.0)
            if shop_draws > 0.0 and total_hard > 0.0:
                hr = self._hard_remaining.get(tid, 0.0)
                if hr > 0.0:
                    w_shop = hr / total_hard
                    p_shop = 1.0 - (1.0 - w_shop) ** shop_draws
                    not_held *= 1.0 - p_shop
            p_any = 1.0 - not_held
            if p_any < 0.0:
                p_any = 0.0
            elif p_any > 1.0:
                p_any = 1.0
            out_agg[tid] = p_any
        return out_agg

    def prob_hit_in_rolls(
        self,
        troop_id: str,
        rolls: int = 1,
        needed: int = 1,
        *,
        slots_per_roll: int = SHOP_SIZE,
    ) -> float:
        """Hypergeometric probability of seeing >= needed copies of troop_id in `rolls` refreshes."""
        norm = _fast_norm_id(troop_id)
        if norm not in self._active_catalog:
            return 0.0
        if rolls <= 0 or slots_per_roll <= 0:
            return 0.0
        if needed <= 0:
            return 1.0

        k = self.remaining_copies(norm, include_hidden=True)
        if k <= 0.0 or math.ceil(k) < needed:
            return 0.0

        if getattr(self, "uniform_shop", UNIFORM_TROOP_SHOP):
            # recordings (3371 shops): 3 distinct troops, each available troop equally likely,
            # so a roll shows at most one copy with p = slots / troops still in the pool.
            n_troops = sum(
                1 for t in self._active_catalog if self.remaining_copies(t, include_hidden=True) > 0.0
            )
            p = min(1.0, slots_per_roll / max(1, n_troops))
            n = int(rolls)
            if needed > n:
                return 0.0
            return sum(math.comb(n, j) * p**j * (1.0 - p) ** (n - j) for j in range(needed, n + 1))

        n_float = self.total_remaining_pool(include_hidden=True)
        n_int = max(int(math.ceil(k)), int(round(n_float)))
        draws = int(rolls) * int(slots_per_roll)
        return hypergeom_at_least(n_int, k, draws, needed)

    def denial_value(
        self,
        troop_id: str,
        *,
        state: MatchShadowState | Mapping[str, Any] | None = None,
        opponents: Sequence[OpponentSlotReading] | None = None,
        is_1v1: bool | None = None,
        round_number: int | None = None,
    ) -> float:
        """Estimate strategic value of buying `troop_id` to deny opponents a 3★/4★ merge."""
        norm = _fast_norm_id(troop_id)

        # Allow optional state/opponents snapshot overrides without mutating self.
        if state is not None or opponents is not None:
            snapshot = BeliefPoolTracker(
                pool_copies=self._pool_copies,
                shop_reserve_weight=self._shop_reserve_weight,
            )
            snapshot.update_from_state(
                state,
                opponents=opponents,
            )
            return snapshot.denial_value(
                norm,
                is_1v1=is_1v1,
                round_number=round_number,
            )

        if norm not in self._active_catalog:
            return 0.0

        rem = self.remaining_copies(norm, include_hidden=True)
        if rem <= 0.0:
            return 0.0

        opp_taken = float(self._opp_known_taken.get(norm, 0))
        hidden_bench = self._expected_hidden_bench.get(norm, 0.0)
        effective_opp_copies = opp_taken + 0.5 * hidden_bench
        if effective_opp_copies <= 0.0:
            return 0.0

        pool_cap = float(self._pool_copies or pool_capacity_for_troop(norm))
        base_threat = (min(pool_cap, effective_opp_copies) / pool_cap) ** 1.4
        if opp_taken >= 6.0:
            base_threat += 0.70
        elif opp_taken >= 4.0:
            base_threat += 0.35

        max_trait_match = 0
        troop_traits = _TROOP_TRAITS[norm]
        for s_traits in self._opponent_traits_seen.values():
            m = 0
            for tr in troop_traits:
                if tr in s_traits:
                    m += 1
            if m > max_trait_match:
                max_trait_match = m
        trait_mult = 1.0 + 0.25 * max_trait_match

        scarcity = 1.0 / max(1.0, rem)

        if is_1v1 is not None:
            eff_1v1 = bool(is_1v1)
        elif self._alive_opponent_slots:
            eff_1v1 = len(self._alive_opponent_slots) == 1
        else:
            eff_1v1 = False

        eff_round = self._round_number if round_number is None else int(round_number)
        phase_mult = (1.8 if eff_1v1 else 1.0) * (1.25 if eff_round >= 5 else 1.0)

        unit_weight = _TROOP_COSTS[norm] * 2.5 + _TROOP_POWERS[norm] * 0.25
        val = base_threat * trait_mult * scarcity * phase_mult * unit_weight
        return max(0.0, val)

    def mystery_shop_ev(
        self,
        cost: int = 3,
        *,
        state: MatchShadowState | Mapping[str, Any] | None = None,
        slot_cost: int = 3,
    ) -> MysteryShopValuation:
        """Compute expected value of buying the Mystery Shop slot over active catalog A."""
        price = int(slot_cost) if slot_cost != 3 else int(cost)

        catalog = self._active_catalog
        owned_copies = self._owned_copies
        owned_traits = self._owned_traits
        weights_map = self._effective_remaining

        if state is not None:
            snap = BeliefPoolTracker(
                pool_copies=self._pool_copies,
                shop_reserve_weight=self._shop_reserve_weight,
            )
            snap.update_from_state(state)
            catalog = snap._active_catalog
            owned_copies = snap._owned_copies
            owned_traits = snap._owned_traits
            weights_map = snap._effective_remaining

        total_w = 0.0
        sum_cost = 0.0
        sum_power = 0.0
        sum_merge = 0.0
        sum_synergy = 0.0

        for tid in catalog:
            w = weights_map.get(tid, 0.0)
            if w <= 0.0:
                continue
            if getattr(self, "uniform_shop", UNIFORM_TROOP_SHOP):
                w = 1.0  # every troop with a copy left is equally likely (recordings)
            total_w += w
            sum_cost += w * float(_TROOP_COSTS[tid])
            sum_power += w * _TROOP_POWERS[tid]
            if owned_copies.get(tid, 0) > 0:
                sum_merge += w
            for tr in _TROOP_TRAITS[tid]:
                if tr in owned_traits:
                    sum_synergy += w
                    break

        if total_w <= 0.0:
            return MysteryShopValuation(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        inv_w = 1.0 / total_w
        exp_cost = sum_cost * inv_w
        exp_elixir_gain = exp_cost - float(price)
        exp_power = sum_power * inv_w
        merge_prob = sum_merge * inv_w
        synergy_prob = sum_synergy * inv_w
        exp_value = (
            exp_power
            + exp_elixir_gain * 3.0
            + merge_prob * 14.0
            + synergy_prob * 6.0
        )
        return MysteryShopValuation(
            expected_cost=exp_cost,
            expected_elixir_gain=exp_elixir_gain,
            expected_base_power=exp_power,
            merge_hit_prob=merge_prob,
            synergy_hit_prob=synergy_prob,
            expected_value=exp_value,
        )

    def royale_king_hold_ev(
        self,
        *,
        round_number: int,
        player_hp: int,
        elixir: int,
        target_troop_ids: Iterable[str] = (),
        lose_streak_bonus: int = 2,
    ) -> float:
        """Estimate Royale King passive EV of holding elixir for lose-streak / R3+ spike."""
        r = max(1, int(round_number))
        hp = int(player_hp)
        el = max(0, int(elixir))
        bonus = max(0, int(lose_streak_bonus))

        if hp <= 3:
            return -12.0 - float(4 - hp) * 4.0
        if hp == 4 and r >= 2:
            return -4.0

        if hp >= 6:
            hp_safety = 1.0
        elif hp == 5:
            hp_safety = 0.65
        else:
            hp_safety = 0.25

        if r <= 2:
            round_mult = 1.35 if r == 1 else 1.2
        elif r == 3:
            round_mult = 0.55
        else:
            round_mult = 0.25

        economy_ev = float(bonus) * 2.5 * round_mult * hp_safety

        # Uplift in hitting any requested target troop with extra future rolls from saved + bonus elixir.
        rolls_now = el // 2
        rolls_hold = (el + bonus + 4) // 2
        miss_now = 1.0
        miss_hold = 1.0
        has_valid_target = False
        for raw_tid in target_troop_ids:
            tid = _fast_norm_id(raw_tid)
            if tid not in self._active_catalog:
                continue
            has_valid_target = True
            miss_now *= 1.0 - self.prob_hit_in_rolls(tid, rolls=rolls_now)
            miss_hold *= 1.0 - self.prob_hit_in_rolls(tid, rolls=rolls_hold)

        hit_uplift = 0.0
        if has_valid_target:
            hit_uplift = max(0.0, (1.0 - miss_hold) - (1.0 - miss_now)) * 12.0 * hp_safety

        return economy_ev + hit_uplift
