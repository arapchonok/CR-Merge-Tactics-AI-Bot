"""Bounded information-set search for the Dagger Duchess.

Compare legal first actions on common random scenarios. Only completed batches
are ranked. The four-place forecast is an uncalibrated survival model, not an
empirical win rate. See docs for its assumptions.
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace
from dataclasses import dataclass, replace
from collections import Counter

from contracts import ActionKind as K, BotAction, HexCoord, OwnedUnit
from mt_actions import sell_evidence
from mt_belief import UNIFORM_TROOP_SHOP
from mt_combat import Side, default_combat_params, quest_seconds
from mt_combat import fight as _fight

_PLANNING: tuple = (None, None)


def planning_params():
    """Calibrated params without the timing noise (tempo/start jitter).

    The jitter makes exact-board win odds realistic for training and the benchmark. The move
    search compares a few seeds and models its own uncertainty, so it goes without. The forecast
    did too (Dec 15) until the tempo was measured, see ``win_forecast``."""
    global _PLANNING
    base = default_combat_params()
    if _PLANNING[0] is not base:
        p = base
        if getattr(base, "tempo_jitter", 0) or getattr(base, "start_jitter", 0):
            p = replace(base, tempo_jitter=0.0, start_jitter=0.0)
        _PLANNING = (base, p)
    return _PLANNING[1]


def fight(*args, **kwargs):
    kwargs.setdefault("params", planning_params())
    return _fight(*args, **kwargs)
from mt_data import TROOPS, is_board_modifier
from mt_rules import VERSION, effective_sell_refund, fast_win, pool_capacity_for_troop
from mt_sim import SimUnit
from mt_position import DiveRisk, matchup_slot


@dataclass(frozen=True)
class Plan:
    action: BotAction
    board: tuple
    money: int
    follow: str = ""
    bought_slot: int | None = None
    merges: int = 0
    reserve: tuple = ()
    gestures: int = 1


def units(state):
    return tuple(SimUnit(u.troop_id, u.stars, (c.row, c.col),
                         (u.item_id,) if u.item_id else (), state.special_tiles.get(c),
                         is_board_modifier(u.troop_id), state.card_levels.get(u.troop_id)) for c, u in sorted(state.board.items()))


def opening_choice(state, offers, *, first_choice, choose_carrier, opponents=(), modifier=""):
    """Compare the first two-unit teams, without reading the next shop or the future scout."""
    team = units(state)
    if len(team) != 1 or team[0].troop_id not in TROOPS or team[0].items:
        return None
    if len(offers) < 2 or any(o.troop_id == team[0].troop_id for o in offers):
        return None  # preserve an immediate merge
    # The matchup is often unmarked at the first shop. Cover visible rulers
    # instead of using future scouts. Pair each offer with the same scenarios.
    enemies = []
    for opp in sorted(set(opponents) or {""}):
        for front, back in (("knight", "archer"), ("valkyrie", "bomber"),
                            ("dark_prince", "spear_goblin"), ("knight", "dart_goblin")):
            for col in (0, 4):
                buff_front = first_choice and front != "knight"
                rival = (SimUnit(front, 2 if buff_front else 1, (0, 2)),
                         SimUnit(back, 2 if first_choice and not buff_front else 1, (3, col)))
                if opp == "elixir_loong":
                    rival += (SimUnit("stab_goblin", 1, (0, 1)),)
                if opp == "battle_machine":
                    rival += (SimUnit("tesla", 1, (1, 3), is_building=True),)
                if opp == "dagger_duchess":
                    carrier = 1 if first_choice and not buff_front else 0
                    rival = tuple(replace(u, items=("dagger",)) if i == carrier else u
                                  for i, u in enumerate(rival))
                enemies.append((rival, (Side(state.ruler), Side(opp))))
    def rank(offer):
        t = offer.troop_id
        row = 3 if TROOPS[t].position_role == "back_carry" else 0
        coord = next((row,c) for c in (2,1,3) if team[0].coord != (row,c))
        # Use the same carrier as the subsequent equip action. Assuming a
        # different carrier here can invert the ranking of entire pairs.
        board = {**state.board, HexCoord(*coord): OwnedUnit(t, 2 if first_choice else 1)}
        preview = replace(state, board=board)
        carrier, _ = choose_carrier(preview, list(board.items()), modifier)
        pair = tuple(replace(u, items=("dagger",)) if u.coord == (carrier.row, carrier.col) else u
                     for u in units(preview))
        battles = [fight(pair, enemy, context=ctx, modifier=modifier, seed=900+j)
                   for j, (enemy, ctx) in enumerate(enemies)]
        return sum(r.win for r in battles), sum(r.hp_delta for r in battles), -offer.cost, -offer.slot
    return max(offers, key=rank)


def _merge_income(state, count, previous=0):
    """Credit only bonuses still available after earlier purchases in this line."""
    extra = min(count, max(0, state.merge_elixir_charges - previous))
    if state.arena_modifier == "merge_training":
        already = getattr(state, "merges_this_round", 0) + previous
        extra += sum(range(already + 1, min(3, already + count) + 1))
    return count + extra


def _purchase(team, tid, level, reserve, cash, state, *, previous=0, allow_fill=False):
    """Apply a purchase to a private board and bench, including all forced merges."""
    board = list(team)
    bench = list(reserve)
    acquired = None
    item = ()
    merges = 0
    while level < 4:
        found = next((v for v in board if v.troop_id == tid and v.stars == level), None)
        partner = next((u for u in bench if u.troop_id == tid and u.stars == level), None)
        if found:
            board.remove(found)
            acquired, item = found, found.items or item
        elif partner:
            bench.remove(partner)
            item = partner.items or item
        else:
            break
        level += 1
        merges += 1

    def vacancy(troop):
        front = TROOPS[troop].position_role in ("front_tank", "front_bruiser")
        rows = (0, 1, 2, 3) if front else (3, 2, 1, 0)
        return next(((r,c) for r in rows for c in (2,1,3,0,4)
                     if all(u.coord != (r,c) for u in board)), None)

    def deploy(u):
        p = vacancy(u.troop_id)
        if p is None:
            return False
        board.append(replace(u, coord=p, tile=state.special_tiles.get(HexCoord(*p))))
        return True

    gestures = 0
    if acquired:
        board.append(replace(acquired, stars=level, items=item))
    elif not merges and (not allow_fill or len(bench) >= len(state.bench)):
        return None
    elif sum(not v.is_building for v in board) < state.team_cap:
        if not deploy(SimUnit(tid, level, (0,0), item, card_level=state.card_levels.get(tid))):
            return None
        gestures += 1
    elif merges:
        eligible = [u for u in board if not u.items and u.troop_id in TROOPS and u.stars < level]
        if not eligible:
            return None
        weak = min(eligible, key=lambda a: TROOPS[a.troop_id].base_power*a.stars)
        board[board.index(weak)] = replace(weak, troop_id=tid, stars=level, items=item, card_level=state.card_levels.get(tid))
        bench.append(replace(weak, tile=None))
        gestures += 1
    else:
        return None
    while allow_fill and sum(not v.is_building for v in board) < state.team_cap:
        ready = [u for u in bench if u.troop_id in TROOPS]
        if not ready:
            break
        best = max(ready, key=lambda u: (u.stars, TROOPS[u.troop_id].base_power))
        if not deploy(best):
            break
        bench.remove(best)
        gestures += 1
    return tuple(board), cash + _merge_income(state, merges, previous), merges, tuple(bench), gestures


def _buy(team, tid, level, bench, cash, state, *, previous=0):
    reserve = [SimUnit(t, s, (-1, -1)) for (t,s), n in bench.items() for _ in range(n)]
    result = _purchase(team, tid, level, reserve, cash, state, previous=previous)
    return result[:3] if result else None


def proposals(obs, state, root, team, *, avoid_equip_hex=None, late_game=True, enemy=()):
    money = obs.elixir or 0
    late = late_game and state.round_number >= 5
    if root.kind in (K.BUY_SHOP, K.SELL_BENCH):
        confirmed = (obs.team_cap == state.team_cap
                     and obs.team_deployed == sum(not u.is_building for u in team))
        for offer in obs.shop:
            tid = offer.troop_id
            if tid not in TROOPS or (offer.cost is None and not state.first_free_available):
                continue
            cost = 0 if state.first_free_available else offer.cost
            st = 2 if state.first_choice_available else 1
            sold = None
            cash = money
            if cost > money and root.kind == K.SELL_BENCH:
                sold = root.bench_slot
                if sold is None or not sell_evidence(state, obs, sold):
                    continue
                b = state.bench[sold]
                cash += effective_sell_refund(b.troop_id, b.stars)
                if cash < cost or b.troop_id == tid or b.item_id:
                    continue
            elif cost > money or not (state.first_free_available or offer.affordable):
                continue
            reserve = tuple(SimUnit(b.troop_id, b.stars, (-1,i), (b.item_id,) if b.item_id else (),
                                    card_level=state.card_levels.get(b.troop_id))
                            for i,b in enumerate(state.bench) if b and i != sold)
            bought = _purchase(team, tid, st, reserve, cash-cost, state, allow_fill=late)
            if bought:
                board, remaining, merges, left, deploys = bought
                if not merges and not confirmed:
                    continue
                steps = 1 + deploys + int(sold is not None)
                if late and obs.time_left is not None and steps + 1 > obs.time_left:
                    continue
                first = root if sold is not None else BotAction(
                    K.BUY_SHOP, "Duchess merge" if merges else "Fill team", shop_slot=offer.slot)
                follow = ([f"buy {offer.slot}"] if sold is not None else []) + ["deploy"]*deploys
                yield Plan(first, board, remaining, ", ".join(follow), offer.slot, merges, left, steps)
        return
    if root.kind == K.EQUIP_ITEM and state.inventory_item_id == "dagger":
        cands = [v for v in team if not v.items and not v.is_building]
        best_stars = max((u.stars for u in cands), default=0)
        cands = [v for v in cands if v.stars + 2 > best_stars]
        if avoid_equip_hex is not None:
            avoid_rc = (avoid_equip_hex.row, avoid_equip_hex.col)
            filtered = [v for v in cands if v.coord != avoid_rc]
            if filtered:
                cands = filtered
        for v in cands:
            action = BotAction(K.EQUIP_ITEM, "Duchess dagger", target_hex=HexCoord(*v.coord))
            yield Plan(action, tuple(replace(w, items=("dagger",)) if w == v else w for w in team), money)
        return
    if root.kind not in (K.MOVE_ON_BOARD, K.WAIT):
        return
    yield Plan(BotAction(K.WAIT, "Keep formation"), team, money)
    # Reposition the carry and screen it. Never drag a building or a hidden unit.
    movable = [u for u in team if not u.is_building and u.troop_id in TROOPS]
    if not movable:
        return
    carry = max(movable, key=lambda u: ("dagger" in u.items, u.stars, TROOPS[u.troop_id].base_power))
    moves = []
    if root.source_hex and root.target_hex:
        moves.append((root.source_hex, root.target_hex))
    moves.extend((HexCoord(*carry.coord), HexCoord(carry.coord[0], col)) for col in (0, 4, 2))
    if late and enemy:
        from mt_late import experimental_weights, features, move
        weights = experimental_weights()
        if weights:
            tiles = {(c.row, c.col): t for c,t in state.special_tiles.items()}
            def rank(col):
                board = move(team, carry.coord, (carry.coord[0], col), tiles)
                return sum(x*w for x,w in zip(features(board, enemy), weights))
            best = max((1, 3), key=rank)
            moves.append((HexCoord(*carry.coord), HexCoord(carry.coord[0], best)))
    moves.extend((HexCoord(*carry.coord), c) for c in state.special_tiles)
    coords = tuple(HexCoord(*v.coord) for v in team if not v.is_building)
    dive = DiveRisk.from_scout(obs, state, coords)
    exposure = dive.exposure(coords) if dive else 0.
    for a, b in dict.fromkeys(moves):
        if a == b or a not in state.board or any(c in state.board and is_board_modifier(state.board[c].troop_id)
                                                  for c in (a, b)):
            continue
        if not all(c in obs.board_slots and obs.board_slots[c].occupied
                   and obs.board_slots[c].troop_id == state.board[c].troop_id for c in (a,b) if c in state.board):
            continue
        swap = {(a.row, a.col): b, (b.row,b.col): a}
        board = tuple(replace(v, coord=(dest.row,dest.col), tile=state.special_tiles.get(dest))
                      if (dest := swap.get(v.coord)) else v for v in team)
        if dive:
            if dive.gain([HexCoord(*u.coord) for u in board if not u.is_building], exposure) < 0:
                continue
        elif any(u.coord[0] <= 1 and v.coord[0] >= 2 and v.tile != "jump" and u.troop_id in TROOPS
                 and TROOPS[u.troop_id].position_role in ("front_tank", "front_bruiser")
                 for u, v in zip(team, board)):
            continue
        yield Plan(BotAction(K.MOVE_ON_BOARD, "Duchess formation", source_hex=a, target_hex=b), board, money)


def _next_shop(weights, offers, bought_slot, roll, *, uniform=UNIFORM_TROOP_SHOP):
    """The belief excludes the visible shop. Return unbought copies before the next draw."""
    available = dict(weights)
    for offer in offers:
        if offer.slot != bought_slot and offer.troop_id in TROOPS:
            tid = offer.troop_id
            available[tid] = available.get(tid, 0) + 1
    rng = random.Random(roll)
    if uniform:
        # The same random permutation couples all plans, even when a purchase exhausts a troop.
        order = list(TROOPS)
        rng.shuffle(order)
        return [tid for tid in order if available.get(tid, 0) > 0][:3]
    shop = []
    for _ in range(3):
        if not available:
            break
        tid = rng.choices(list(available), weights=list(available.values()))[0]
        shop.append(tid)
        available[tid] -= 1
        if available[tid] <= 0:
            del available[tid]
    return shop


def sampled_enemy(enemy, obs, state, rng, weights, *, ruler=None, changes=None, unknown=0):
    age = obs.scout_age if obs.scout_age is not None else 20.
    board = list(enemy)
    used = {v.coord for v in board}
    # Buildings (including The Echo and Tombstone) do not consume a troop slot.
    expected = min(6, max(2, state.round_number + 1))
    expected += int(ruler == "elixir_loong") - int(ruler == "battle_machine")
    ids = list(weights)
    if ids:
        for _ in range(max(0, expected-sum(not v.is_building for v in board))):
            tid = rng.choices(ids, weights=list(weights.values()))[0]
            empty = [(r, c) for r in range(4) for c in range(5) if (r,c) not in used]
            if not empty:
                break
            pos = rng.choice(empty)
            used.add(pos)
            board.append(SimUnit(tid, 1, pos))
    possible = [j for j,v in enumerate(board) if v.stars < 4 and v.troop_id in weights]
    if changes and state.round_number >= 5 and age > 0:
        from mt_late import change_odds
        weak = sum(u.stars < 3 and not u.is_building for u in enemy)
        up, moved = change_odds(changes, age, state.round_number, weak, unknown)
        if possible and rng.random() < up:
            j = rng.choice(possible)
            board[j] = replace(board[j], stars=board[j].stars+1)
        if rng.random() < moved:
            movable = [j for j,u in enumerate(board) if u.troop_id in TROOPS and not u.is_building]
            if movable:
                j = rng.choice(movable)
                u = board[j]
                positions = [(u.coord[0], c) for c in range(5) if (u.coord[0], c) not in used]
                if positions:
                    board[j] = replace(u, coord=rng.choice(positions), tile=None)
        return tuple(board)
    for _ in range(min(3, 1+int(age/15))):
        if possible and rng.random() < min(.85, age/35):
            j = rng.choice(possible)
            possible.remove(j)
            board[j] = replace(board[j], stars=board[j].stars+1)
    return tuple(board)


def placement(hp, delta, power, rng):
    """Roll remaining life totals to elimination, using a local board-strength prior."""
    hp = hp.copy()
    hp[0] += min(0, delta)
    hp[1] -= max(0, delta)
    for turn in range(30):
        alive = [j for j, v in enumerate(hp) if v > 0]
        if 0 not in alive:
            return min(len(hp), 1+len(alive))
        if len(alive) == 1:
            return 1
        rng.shuffle(alive)
        for a,b in zip(alive[::2], alive[1::2]):
            advantage = power*((a==0)-(b==0))/(1+.2*turn)
            loser = b if rng.random() < .5 + .35*math.tanh(advantage) else a
            hp[loser] -= rng.randint(2, 5)
    return 1+sum(h > hp[0] for h in hp[1:])


def select(rows, final=False, *, bubble=False):
    floor = max(r["top2"] for r in rows) - .02
    eligible = [r for r in rows if final or r["top2"] >= floor]
    if bubble and not final:
        floor_lethal = min(r["lethal"] for r in eligible)
        eligible = [r for r in eligible if r["lethal"] <= floor_lethal + .02]
    return max(eligible, key=lambda r: (r["p"][0], r["win"], r["fast"], r["hp"], r["cash"]))


_EARLY_MELEE_PROXIES = ("knight", "barbarian", "valkyrie", "dark_prince")
_LATE_MELEE_PROXIES = ("pekka", "mega_knight", "dark_prince", "knight")
_EARLY_RANGED_PROXIES = ("archer", "firecracker", "musketeer", "dart_goblin")
_LATE_RANGED_PROXIES = ("musketeer", "princess", "magic_archer", "archer")


# What actually stands in each row of frame-labelled enemy boards (Dec 2026, 700 units):
# an unread scout sprite is drawn from these, a fresh draw per simulated fight.
_ROW_MIX = {
    ("front", False): {"knight": 25, "stab_goblin": 17, "valkyrie": 16, "pekka": 16, "giant": 12,
                       "boss_bandit": 11, "mega_knight": 10, "dark_prince": 6, "skeleton_king": 5,
                       "royal_ghost": 5, "goblin_machine": 5, "golden_knight": 4, "mini_pekka": 4},
    ("front", True): {"pekka": 22, "mega_knight": 22, "valkyrie": 16, "dark_prince": 14, "goblin_machine": 12,
                      "stab_goblin": 11, "skeleton_king": 9, "giant": 8, "bandit": 7, "golden_knight": 7,
                      "boss_bandit": 6, "royal_ghost": 6, "knight": 4},
    ("back", False): {"spear_goblin": 32, "firecracker": 25, "archer": 23, "dart_goblin": 18, "bomber": 17,
                      "musketeer": 17, "magic_archer": 12, "archer_queen": 7, "princess": 5, "witch": 5},
    ("back", True): {"musketeer": 28, "magic_archer": 21, "firecracker": 17, "dart_goblin": 17, "archer": 16,
                     "witch": 16, "spear_goblin": 11, "bomber": 9, "archer_queen": 7, "boss_bandit": 7,
                     "princess": 6, "executioner": 4},
}
# False: one fixed proxy per unread sprite (the pre-Dec-15 behaviour).
PROXY_SAMPLING = True


def _resolve_enemy_proxies(enemy, state, rng=None):
    """Replace unknown/None enemy units with round/row-plausible proxies.

    Without ``rng`` the proxy is fixed (deterministic); with it, it is drawn from ``_ROW_MIX``."""
    existing = {v.troop_id for v in enemy if not v.is_building and v.troop_id in TROOPS}
    rnd = getattr(state, "round_number", 1) or 1
    resolved = []
    for idx, v in enumerate(enemy):
        if v.is_building or v.troop_id in TROOPS:
            resolved.append(v)
            continue
        row, col = v.coord
        stars = max(1, min(4, v.stars or 1))
        late = rnd >= 4 or stars >= 2
        if rng is not None:
            mix = {t: w for t, w in _ROW_MIX[("front" if row <= 1 else "back", rnd >= 4)].items()
                   if t in TROOPS and t not in existing}
            if mix:
                chosen = rng.choices(list(mix), weights=list(mix.values()))[0]
                existing.add(chosen)
                resolved.append(replace(v, troop_id=chosen, stars=stars, is_building=False))
                continue
        pool = (_LATE_MELEE_PROXIES if late else _EARLY_MELEE_PROXIES) if row <= 1 else (
            _LATE_RANGED_PROXIES if late else _EARLY_RANGED_PROXIES
        )
        start = (row * 5 + col + idx) % len(pool)
        chosen = pool[start]
        for k in range(len(pool)):
            cand = pool[(start + k) % len(pool)]
            if cand not in existing:
                chosen = cand
                break
        existing.add(chosen)
        resolved.append(replace(v, troop_id=chosen, stars=stars, is_building=False))
    return tuple(resolved)


def refine(obs, state, action, enemy, belief, *, budget_ms=75, samples=6, seed=7717, avoid_equip_hex=None, late_game=True):
    start = time.perf_counter()
    team = units(state)
    if not enemy or not team or any(v.troop_id not in TROOPS and not v.is_building for v in team):
        return action, None
    late = late_game and state.round_number >= 5
    plans = list(proposals(obs, state, action, team, avoid_equip_hex=avoid_equip_hex,
                           late_game=late, enemy=enemy))
    if len(plans) < 2:
        return action, None
    if action.kind == K.BUY_SHOP and not any(p.bought_slot == action.shop_slot for p in plans):
        # The merge-only evaluator cannot compare a strategic non-merge against its alternatives.
        return action, None
    target_slot = matchup_slot(obs, state)
    if obs.scouted_opponent_slot is None or target_slot != obs.scouted_opponent_slot:
        return action, None
    next_opp = next((o for o in obs.opponents if not o.is_self and o.slot == obs.scouted_opponent_slot), None)
    if next_opp is None:
        return action, None
    is_ghost = bool((not next_opp.alive or next_opp.hp == 0) and next_opp.is_next_opponent)
    if (not next_opp.alive or next_opp.hp == 0) and not is_ghost:
        return action, None
    other_alive = [o for o in obs.opponents if o.alive and not o.is_self and o.hp != 0 and o.slot != next_opp.slot]
    if is_ghost:
        hp = [state.player_hp, 0] + [o.hp or 6 for o in other_alive]
        is_final = len(other_alive) == 1
    else:
        hp = [state.player_hp, next_opp.hp or 6] + [o.hp or 6 for o in other_alive]
        is_final = len(hp) == 2
    bubble = late and sum(x > 0 for x in hp) == 3
    enemy = with_ruler_units(enemy, next_opp.ruler, state.round_number)
    proxy_rng = random.Random(seed ^ 0x5EED) if PROXY_SAMPLING else None
    weights = {tid: belief.remaining_copies(tid) if belief else pool_capacity_for_troop(tid)
               for tid, spec in TROOPS.items() if not spec.quest_unlock or tid in state.unlocked_quest_troops}
    weights = {k:v for k,v in weights.items() if v > 0}
    rng = random.Random(seed)
    from mt_late import experimental_changes
    changes = experimental_changes() if late and not is_ghost else None
    unknown = sum(not u.is_building and u.troop_id not in TROOPS for u in enemy)
    scores = [[] for _ in plans]
    cache = {}
    ctx = (Side(state.ruler), Side(next_opp.ruler or ""))
    for j in range(samples):
        resolved = _resolve_enemy_proxies(enemy, state, proxy_rng)
        scenario = resolved if is_ghost else sampled_enemy(
            resolved, obs, state, rng, weights, ruler=next_opp.ruler, changes=changes, unknown=unknown)
        roll = rng.randrange(2**30)
        batch = []
        for plan in plans:
            if budget_ms and (time.perf_counter()-start)*1000 >= budget_ms:
                break
            board, money = plan.board, plan.money
            if plan.bought_slot is not None and (obs.time_left or 0) > 3 + plan.gestures:
                shop = _next_shop(weights, obs.shop, plan.bought_slot, roll ^ 0x51A7)
                options = []
                for slot, tid in enumerate(shop):
                    if state.arena_modifier == "mystery_shop" and slot == 2:
                        continue  # The hidden card cannot be chosen by its future identity.
                    cost = TROOPS[tid].cost
                    if money >= cost:
                        upgraded = _purchase(board, tid, 1, plan.reserve if late else (), money-cost,
                                             state, previous=plan.merges, allow_fill=late)
                        if upgraded and plan.gestures + upgraded[4] + 2 <= obs.time_left:
                            options.append(upgraded)
                            if not late:
                                break
                if options:
                    # No oracle about the combat result. Choose the visible cascade
                    # with the largest board gain, then replan from the next real frame.
                    board, money, *_ = max(options, key=lambda x: (
                        sum(TROOPS[u.troop_id].base_power * 1.8**(u.stars-1)
                            for u in x[0] if u.troop_id in TROOPS), x[1]))
            key = board, scenario, roll
            if key not in cache:
                cache[key] = fight(board, scenario, modifier=state.arena_modifier, context=ctx, seed=roll)
            res = cache[key]
            fast = fast_win(res.win, quest_seconds(res.elapsed_seconds))
            bonus = .16 if fast and state.fast_wins+1 in (1, 2, 4) else 0
            future = res.hp_delta*.12 + bonus + min(8, money+res.combat_elixir[0])*.025
            ranks = [placement(hp, res.hp_delta, future, random.Random(roll+k)) for k in range(16)]
            batch.append((ranks, res.win, fast, res.hp_delta, money))
        if len(batch) != len(plans):
            break
        for row, value in zip(scores, batch):
            row.append(value)
    n = len(scores[0])
    if n < 2:
        return action, None
    rows = []
    for idx, (plan, row) in enumerate(zip(plans, scores)):
        counts = Counter(rank for ranks,*_ in row for rank in ranks)
        ps = [counts[i]/(16*n) for i in range(1,5)]
        means = [sum(v)/n for v in list(zip(*row))[1:]]
        a = plan.action
        rows.append(dict(idx=idx, action=str(a.kind), shop=a.shop_slot, bench=a.bench_slot,
                         source=str(a.source_hex), target=str(a.target_hex), follow=plan.follow, p=ps,
                         gestures=plan.gestures, lethal=sum(v[3] <= -hp[0] for v in row)/n,
                         top2=ps[0]+ps[1], win=means[0], fast=means[1], hp=means[2], cash=means[3]))
    best = select(rows, is_final, bubble=bubble)
    selected = best["idx"]
    saves_life = bubble and best["lethal"] < rows[0]["lethal"] and best["top2"] >= rows[0]["top2"]
    if action.kind in (K.WAIT, K.MOVE_ON_BOARD) and best["hp"] < rows[0]["hp"]+.25 and not saves_life:
        selected = 0
    chosen = plans[selected].action
    report = dict(rules=VERSION, seed=seed, samples=n, elapsed_ms=round((time.perf_counter()-start)*1000, 2),
                  age=obs.scout_age, slot=obs.scouted_opponent_slot, model="uncalibrated",
                  selected=selected, alternatives=rows)
    return chosen, report


# ---------------------------------------------------------------------------
# Round win forecast (logged once after the scout and once at battle start)
# ---------------------------------------------------------------------------
FORECAST_CALIBRATION_PATH = Path(__file__).resolve().parent / "assets" / "forecast_calibration.json"
_FORECAST_CAL: dict | None = None


def forecast_calibration() -> dict:
    """Logistic map from the simulated HP margin to a win chance, fitted by tools/forecast_report.py."""
    global _FORECAST_CAL
    if _FORECAST_CAL is None:
        try:
            _FORECAST_CAL = json.loads(FORECAST_CALIBRATION_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _FORECAST_CAL = {}
    return _FORECAST_CAL


def calibrated_win(features: dict, cal: dict | None = None) -> float | None:
    """Calibrated win chance from forecast features (hp margin, raw p_win, unread sprites...)."""
    cal = forecast_calibration() if cal is None else cal
    names, weights = cal.get("features") if cal else None, cal.get("w") if cal else None
    if not names or not weights or len(weights) != len(names) + 1:
        return None
    try:
        z = float(weights[0]) + sum(float(w) * float(features[n]) for n, w in zip(names, weights[1:]))
    except (KeyError, TypeError, ValueError):
        return None
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def calibrated_damage(fc: dict, cal: dict | None = None) -> tuple[float | None, float | None]:
    """Real HP the loser loses if we win / if we lose, mapped from the simulated figures.

    The simulator's survivor counts run high (tools/sim_benchmark.py); the linear maps under
    "dealt" / "lost" in the calibration file are fitted on real rounds by tools/forecast_report.py."""
    cal = forecast_calibration() if cal is None else cal
    out: list[float | None] = []
    for key, raw_key, side in (("dealt", "win_hp", "team_n"), ("lost", "loss_hp", "enemy_n")):
        spec = (cal or {}).get(key) or {}
        names, w = spec.get("features"), spec.get("w")
        raw = fc.get(raw_key)
        if not names or not w or len(w) != len(names) + 1:
            out.append(None if not raw else float(raw))
            continue
        feats = dict(fc)
        if not raw:  # no sampled fight went this way: use the training mean
            feats[raw_key] = spec.get("raw_mean", 0.0)
        try:
            v = float(w[0]) + sum(float(c) * float(feats.get(n) or 0.0) for n, c in zip(names, w[1:]))
        except (TypeError, ValueError):
            out.append(None)
            continue
        cap = 1 + int(fc.get(side) or 0)
        out.append(round(max(1.0, min(float(cap), v)), 2))
    return out[0], out[1]


def win_forecast(team, enemy, *, round_number, scout_age=None, rulers=("", ""), modifier=None,
                 weights=None, unlocked=(), samples=24, seed=9091, ghost=False):
    """Chance that ``team`` beats the scouted ``enemy`` this round.

    ``p_seen`` fights the board exactly as scouted (unknown sprites become proxies);
    ``p_win`` also lets the opponent add units / stars the way ``refine`` assumes
    (``sampled_enemy``, scaled by scout age). ``hp`` is the mean HP margin of the
    sampled fights (positive: damage we deal). Returns None without both boards."""
    team = tuple(team)
    enemy = tuple(enemy)
    if samples < 1 or not any(not v.is_building and v.troop_id in TROOPS for v in team) or not any(not v.is_building for v in enemy):
        return None
    start = time.perf_counter()
    team = tuple(v for v in team if v.is_building or v.troop_id in TROOPS)
    rnd = SimpleNamespace(round_number=int(round_number or 1))
    enemy = with_ruler_units(enemy, rulers[1], round_number)
    unknown = sum(1 for v in enemy if not v.is_building and v.troop_id not in TROOPS)
    resolved = _resolve_enemy_proxies(enemy, rnd)
    if weights is None:
        weights = {tid: pool_capacity_for_troop(tid) for tid, spec in TROOPS.items()
                   if not spec.quest_unlock or tid in unlocked}
    weights = {k: v for k, v in weights.items() if v > 0}
    ctx = (Side(rulers[0] or ""), Side(rulers[1] or ""))
    prng = random.Random(seed ^ 0x5EED) if (PROXY_SAMPLING and unknown) else None
    # Real fights vary, and with the measured tempo the timing noise makes the forecast better (1188 rounds,
    # Dec 24: Brier 0.173 -> 0.163). With the old tempo it was left out, as in ``planning_params``.
    noisy = dict(params=default_combat_params()) if default_combat_params().windup > 0 else {}
    seen = [fight(team, _resolve_enemy_proxies(enemy, rnd, prng) if prng else resolved, modifier=modifier,
                  context=ctx, seed=seed + j, **noisy)
            for j in range(max(4, samples // 3))]
    rng = random.Random(seed)
    age = SimpleNamespace(scout_age=scout_age)
    from mt_late import experimental_changes
    changes = experimental_changes() if rnd.round_number >= 5 and not ghost else None
    sampled = []
    for _ in range(samples):
        base = _resolve_enemy_proxies(enemy, rnd, prng) if prng else resolved
        scenario = base if ghost else sampled_enemy(base, age, rnd, rng, weights, ruler=rulers[1],
                                                      changes=changes, unknown=unknown)
        sampled.append(fight(team, scenario, modifier=modifier, context=ctx, seed=rng.randrange(2**30), **noisy))
    out = dict(
        p_win=round(sum(r.win for r in sampled) / len(sampled), 3),
        p_seen=round(sum(r.win for r in seen) / len(seen), 3),
        p_cal=None,
        hp=round(sum(r.hp_delta for r in sampled) / len(sampled), 2),
        hp_seen=round(sum(r.hp_delta for r in seen) / len(seen), 2),
        # HP we lose in the sampled fights we lose (0 when none is lost).
        loss_hp=round(sum(-r.hp_delta for r in sampled if not r.win) / max(1, sum(not r.win for r in sampled)), 2),
        # HP the opponent loses in the sampled fights we win (0 when none is won).
        win_hp=round(sum(r.hp_delta for r in sampled if r.hp_delta > 0) / max(1, sum(r.hp_delta > 0 for r in sampled)), 2),
        margins=[r.hp_delta for r in sampled],
        samples=len(sampled),
        unknown=unknown,
        team_n=sum(not v.is_building for v in team),
        enemy_n=sum(not v.is_building for v in enemy),
        scout_age=None if scout_age is None else round(float(scout_age), 1),
        ms=round((time.perf_counter() - start) * 1000, 1),
        model=VERSION,
    )
    out["size_diff"] = out["team_n"] - out["enemy_n"]
    # Rounds past R4: the sim overrates us late (R7+ +0.12) and underrates us early.
    out["late"] = max(0, int(round_number or 1) - 4)
    if (pc := calibrated_win(out)) is not None:
        out["p_cal"] = round(pc, 3)
    out["dmg_win"], out["dmg_loss"] = calibrated_damage(out)
    return out


# Units a ruler brings that take no team slot (mergetactics.gg S12): Tomb Queen's Tombstone and
# Echo Sage's The Echo. The scout reads them in only 8 / 7 of 726 rounds (Dec 13-16) while ~3-5%
# of opponents play these rulers, so a missing one is added at the levels the reads show.
RULER_UNITS = {"tomb_queen": "tombstone", "echo_sage": "the_echo"}


def with_ruler_units(units, ruler, round_number) -> tuple:
    """``units`` plus the ruler's own unit when the scout missed it."""
    units = tuple(units)
    tid = RULER_UNITS.get(ruler or "")
    if not tid or any(u.troop_id == tid for u in units):
        return units
    taken = {u.coord for u in units}
    coord = next((c for c in ((3, 2), (3, 1), (3, 3), (2, 2), (3, 0), (3, 4), (2, 1), (2, 3))
                  if c not in taken), None)
    if coord is None:
        return units
    rnd = int(round_number or 1)
    stars = 1 if rnd <= 2 else 2 if rnd <= 4 else 3
    return units + (SimUnit(tid, stars, coord, (), None, True),)


# Scouted enemy units that carry an unidentified item fight with a sampled one (mt_combat._proxy_item).
ENEMY_ITEM_PROXY = os.environ.get("MT_ENEMY_ITEM_PROXY", "1") != "0"


def enemy_items(item_id, has_item) -> tuple:
    """Items for a scouted enemy unit: its read id, else a proxy when the scout saw an item."""
    if item_id and item_id not in ("unknown", "unknown_item"):
        return (item_id,)
    return ("unknown_item",) if (has_item or item_id) and ENEMY_ITEM_PROXY else ()


def sim_units_from_fr(board, round_number=None) -> tuple:
    """SimUnits from a FlightRecorder board dict {"r,c": {troop_id, stars, item_id}}.

    With ``round_number`` (a scouted enemy board) implausible star reads are corrected the way
    the live bot does (``mt_data.plausible_stars``)."""
    from mt_data import plausible_stars

    out = []
    for key, u in sorted((board or {}).items()):
        if not isinstance(u, dict):
            continue
        try:
            r, c = (int(x) for x in str(key).split(","))
        except ValueError:
            continue
        tid = u.get("troop_id") or "unknown"
        item = u.get("item_id")
        stars = u.get("stars")
        if round_number is not None:
            stars = plausible_stars(stars, round_number)
            items = enemy_items(item, u.get("has_item"))
        else:
            items = (item,) if item else ()
        out.append(SimUnit(tid, max(1, min(4, int(stars or 1))), (r, c),
                           items, None, is_board_modifier(tid), u.get("card_level")))
    return tuple(out)
