"""Visible evidence for a gesture, independent of optimistic shadow-state updates."""
from __future__ import annotations

from dataclasses import dataclass
import math
from contracts import ActionKind as K, BotAction, MatchShadowState, ScreenMode, ScreenObservation


def _orb_dist_px(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return math.hypot((p1[0] - p2[0]) * 608.0, (p1[1] - p2[1]) * 1094.0)


def reserve_needed(state: MatchShadowState, obs: ScreenObservation) -> bool:
    """Keep enough confirmed bodies for Allied Advance, including during liquidation."""
    if state.ruler != "dagger_duchess" or ("team_size" not in state.chosen_quests and state.team_cap < 7):
        return False
    from mt_data import TROOPS, _normalize_id, is_board_modifier
    obs = state.validated_team(obs)
    cap = max(state.team_cap, obs.team_cap or 0)
    deployed = sum(not is_board_modifier(u.troop_id) for u in state.board.values())
    if obs.team_deployed is not None:
        deployed = min(deployed, obs.team_deployed)
    reserves = sum(1 for u, s in zip(state.bench, obs.bench_slots)
                   if u and s.occupied and _normalize_id(u.troop_id) in TROOPS
                   and _normalize_id(u.troop_id) == _normalize_id(s.troop_id))
    return deployed < cap and deployed + reserves <= cap


def bench_source_conflict(action, state, obs):
    """Check a frozen intent against the tracked unit and the actual source slot."""
    i = action.bench_slot
    if i is None or obs is None or not 0 <= i < min(len(obs.bench_slots), len(state.bench)):
        return True
    seen, old = obs.bench_slots[i], state.bench[i]
    if not seen.occupied:
        return True
    if (action.kind == K.BENCH_TO_BOARD and action.expected_troop is None
            and not action.reason and action.target_hex is not None
            and not getattr(obs.board_slots.get(action.target_hex), "occupied", False)
            and obs.team_deployed is not None and obs.team_cap is not None
            and obs.team_deployed < obs.team_cap and seen.troop_id not in (None, "unknown")):
        # An untyped fill of an empty cell accepts any confirmed reserve.
        return False
    tid = action.expected_troop or (old.troop_id if old else None)
    stars = action.expected_stars or (old.stars if old else None)
    if tid in (None, "unknown"):
        return action.kind == K.SELL_BENCH
    if old is not None and old.troop_id not in (None, "unknown", tid):
        return True
    if seen.troop_id not in (None, "unknown", tid) or (stars and seen.stars and seen.stars != stars):
        return True
    known_level = state.card_levels.get(tid)
    if known_level and seen.card_level and seen.card_level != known_level:
        return True
    return (seen.troop_id in (None, "unknown") and
            (action.kind == K.SELL_BENCH or (state.arena_modifier == "pandoras_bench" and i == 4)))


def sell_evidence(state: MatchShadowState, obs: ScreenObservation | None, slot: int) -> bool:
    from mt_data import TROOPS, _normalize_id
    if obs is None or obs.mode != ScreenMode.DEPLOY or not 0 <= slot < min(len(obs.bench_slots), len(state.bench)):
        return False
    if reserve_needed(state, obs):
        return False
    seen, stored = obs.bench_slots[slot], state.bench[slot]
    return bool(stored and seen.occupied and seen.stars in (1, 2) and seen.stars == stored.stars
                and _normalize_id(seen.troop_id) in TROOPS
                and _normalize_id(seen.troop_id) == _normalize_id(stored.troop_id))


def is_board_sale(action) -> bool:
    """SELL_BENCH with a source hex and no bench slot sells a fielded unit through its popup."""
    return action.kind == K.SELL_BENCH and action.source_hex is not None and action.bench_slot is None


def board_sale_evidence(state: MatchShadowState, obs: ScreenObservation | None, cell,
                        reason: str | None = None, worn: bool = False) -> bool:
    """A 1-2* fielded unit without an item, identified the same way by the screen and the tracker.

    A marked sale (EMERGENCY_HIGH_STAR_SALE) may take a 3* unit as well. `worn` asks about a unit whose
    equipment has to come off before the sale: the game returns it to the inventory, which must be empty."""
    from mt_data import TROOPS, _normalize_id, get_item
    if obs is None or obs.mode != ScreenMode.DEPLOY or cell is None or reserve_needed(state, obs):
        return False
    seen, stored = obs.board_slots.get(cell), state.board.get(cell)
    if not (stored and seen and seen.occupied):
        return False
    if worn:
        ready = (seen.has_item and stored.item_id and get_item(stored.item_id).kind == "equipment"
                 and not (state.inventory_item_id or obs.inventory_item_id or obs.has_inventory_item))
    else:
        ready = stored.item_id is None and not seen.has_item and not seen.item_id
    most = 3 if (reason or "").startswith(EMERGENCY_HIGH_STAR_SALE) else 2
    return bool(ready and seen.stars in range(1, most + 1) and seen.stars == stored.stars
                and _normalize_id(seen.troop_id) in TROOPS
                and _normalize_id(seen.troop_id) == _normalize_id(stored.troop_id))


# Reason prefix of the only sales allowed to touch a >=3-star unit: the run is on the line and that
# unit is not in the best team (recordings: Stab Goblin 3* sat on the bench at 2 HP while
# the bot rolled on 1-2 elixir), or the match planner wants its elixir.
EMERGENCY_HIGH_STAR_SALE = "Emergency high-star sale"


def emergency_sale_evidence(state: MatchShadowState, obs: ScreenObservation | None, slot: int,
                            reason: str | None) -> bool:
    """A marked emergency sale of a 3*/4* bench unit, seen on screen with its stars and no item."""
    if not (reason or "").startswith(EMERGENCY_HIGH_STAR_SALE):
        return False
    if obs is None or obs.mode != ScreenMode.DEPLOY or not 0 <= slot < min(len(obs.bench_slots), len(state.bench)):
        return False
    from mt_data import TROOPS, _normalize_id
    if reserve_needed(state, obs):
        return False
    seen, stored = obs.bench_slots[slot], state.bench[slot]
    return bool(stored is not None and seen.occupied and seen.stars in (3, 4)
                and seen.stars == stored.stars and stored.item_id is None
                and not seen.has_item and not seen.item_id
                and _normalize_id(stored.troop_id) in TROOPS
                and _normalize_id(seen.troop_id) == _normalize_id(stored.troop_id))


def visible(obs):
    def unit(u):
        return [u.troop_id, u.stars, u.has_item] if u.occupied else None
    return dict(mode=str(obs.mode), round=obs.round_number, hp=obs.player_hp, elixir=obs.elixir,
                bench=[unit(u) for u in obs.bench_slots],
                board={f"{h.row},{h.col}": unit(u) for h, u in obs.board_slots.items() if u.occupied},
                shop=[[u.troop_id, u.cost] for u in obs.shop], item=obs.inventory_item_id,
                has_item=obs.has_inventory_item, orbs=[(o.color, o.center) for o in obs.arena_orbs],
                quests=[q.reward_id for q in obs.quest_options or ()])


def fingerprint(action, obs):
    # Exclude clock, reason, transient text, and unrelated arena animations.
    return (action.kind, action.bench_slot, action.shop_slot, action.source_hex, action.target_hex,
            action.quest_index, action.opponent_slot, obs.round_number, obs.mode, obs.elixir,
            tuple(u.troop_id for u in obs.shop), obs.bench_slots,
            tuple(sorted(obs.board_slots.items())), obs.inventory_item_id, action.target_point)


def believed_ends(a, state):
    """(source, target) troop ids in our own records: an idle pose can be unreadable for a moment."""
    from mt_data import TROOPS

    def name(cell):
        if cell is not None:
            unit = state.board.get(cell)
        else:
            unit = state.bench[a.bench_slot] if a.bench_slot is not None and 0 <= a.bench_slot < len(state.bench) else None
        return unit.troop_id if unit and unit.troop_id in TROOPS else None
    return name(a.source_hex), name(a.target_hex)


def _as_believed(src, old, left, dst, believed):
    """The drag ends exactly as our records foresee it, whatever name or star count was misread before it."""
    unit, other = believed
    on = lambda slot: slot.troop_id if slot and slot.occupied else None
    if not unit or on(old) == unit:
        return False
    if other is None:
        return on(dst) == unit and not (old and old.occupied) and not (left and left.occupied)
    return (unit != other and on(left) == other and on(src) != other
            and (on(dst) == unit or on(src) == unit and on(dst) in (None, "unknown")))


def _swap_seen(src, old, left, dst, believed):
    """Two units changed places. One name that moved to the other end is enough: the bot
    once disbelieved 21 of 82 swaps because one of the four names was unread, and dragged three pairs back."""
    known = lambda x: None if x in (None, "unknown") else x
    was, was_old = known(src.troop_id), known(old.troop_id)
    read = bool(was and was_old)
    # Our records only fill a gap. They never overrule a name on the screen.
    was = was or (believed[0] if believed[0] != was_old else None)
    was_old = was_old or (believed[1] if believed[1] != was else None)
    now, now_old = known(dst.troop_id), known(left.troop_id)
    if not was or not was_old or (now_old and old.stars and left.stars and old.stars != left.stars):
        return False
    if was == was_old:
        return bool(now == now_old == was and src.stars and old.stars and src.stars != old.stars
                    and (dst.stars, left.stars) == (src.stars, old.stars))
    return (now, now_old) == (was, was_old) or read and (now, now_old) in ((was, None), (None, was_old))


def _drop_seen(a, before, after, believed=(None, None)):
    """Require evidence at both ends, including when a destination was already occupied."""
    if (after.mode != ScreenMode.DEPLOY or after.unit_popup_open or after.damage_panel_open
            or (before.round_number and after.round_number and before.round_number != after.round_number)):
        return False
    if a.kind in (K.BENCH_TO_BOARD, K.BOARD_TO_BENCH) and (
            a.bench_slot is None or not 0 <= a.bench_slot < min(len(before.bench_slots), len(after.bench_slots))):
        return False

    def endpoint(frame, cell):
        if cell is not None:
            return frame.board_slots.get(cell)
        if a.bench_slot is not None and 0 <= a.bench_slot < len(frame.bench_slots):
            return frame.bench_slots[a.bench_slot]
        return None

    src, old = endpoint(before, a.source_hex), endpoint(before, a.target_hex)
    left, dst = endpoint(after, a.source_hex), endpoint(after, a.target_hex)
    if not (src and src.occupied and dst and dst.occupied):
        return False
    if _as_believed(src, old, left, dst, believed):
        return True
    if src.stars and dst.stars and src.stars != dst.stars:
        return False
    if not (old and old.occupied):
        # Empty hexes can be absent from the mapping. Never infer a bench
        # vacancy when no bench slot was specified.
        if a.source_hex is None and left is None:
            return False
        return (not left or not left.occupied) and (
            dst.troop_id in (None, "unknown", src.troop_id) or src.troop_id in (None, "unknown"))
    return bool(left and left.occupied and _swap_seen(src, old, left, dst, believed))


@dataclass
class Pending:
    seq: int
    action: BotAction
    before: ScreenObservation
    started: float
    verified_inline: bool = False
    believed: tuple = (None, None)      # believed_ends() of a drag, taken before it

    def outcome(self, obs, now):
        from mt_rules import effective_sell_refund
        a, b = self.action, self.before
        k = a.kind
        if self.verified_inline:
            return "confirmed"
        active = obs.mode in (ScreenMode.DEPLOY, ScreenMode.BATTLE) and not obs.quest_fading_in
        if b.round_number and obs.round_number and b.round_number != obs.round_number:
            return "unknown"
        changed = False
        if is_board_sale(a):
            # The refund is the proof. The sold model can stay readable for a moment.
            u, left = b.board_slots.get(a.source_hex), obs.board_slots.get(a.source_hex)
            paid = (obs.mode == ScreenMode.DEPLOY and u and b.elixir is not None and obs.elixir is not None
                    and obs.elixir >= b.elixir + effective_sell_refund(u.troop_id, u.stars))
            changed = bool(paid and (not (left and left.occupied) or now - self.started >= .45))
        elif (k == K.SELL_BENCH and a.bench_slot is not None
                and 0 <= a.bench_slot < min(len(b.bench_slots), len(obs.bench_slots))):
            u = b.bench_slots[a.bench_slot]
            changed = (obs.mode == ScreenMode.DEPLOY and b.elixir is not None and obs.elixir is not None
                       and obs.elixir >= b.elixir + effective_sell_refund(u.troop_id, u.stars)
                       and u.occupied and not obs.bench_slots[a.bench_slot].occupied)
        elif k == K.BUY_SHOP:
            spent = obs.elixir is not None and b.elixir is not None and obs.elixir < b.elixir
            # A label disappearing or becoming readable is not a reroll.
            refreshed = any(x.troop_id != y.troop_id
                            and x.troop_id not in (None, "", "unknown")
                            and y.troop_id not in (None, "", "unknown")
                            for x, y in zip(b.shop, obs.shop))
            changed = active and not obs.bench_full_banner and (spent or refreshed)
        elif k in (K.MOVE_ON_BOARD, K.BENCH_TO_BOARD, K.BOARD_TO_BENCH):
            changed = _drop_seen(a, b, obs, self.believed)
        elif k in (K.EQUIP_ITEM, K.UNEQUIP_ITEM):
            dest = obs.board_slots.get(a.target_hex or a.source_hex)
            changed = (obs.mode == ScreenMode.DEPLOY and dest and dest.occupied and
                       dest.has_item == (k == K.EQUIP_ITEM) and obs.has_inventory_item != b.has_inventory_item)
        elif k == K.CHOOSE_QUEST:
            changed = (active and not obs.quest_options and a.quest_index is not None
                       and 0 <= a.quest_index < len(b.quest_options or ()))
        elif k == K.CLAIM_QUEST_REWARD:
            changed = bool(obs.quest_options)
        elif k == K.COLLECT_ORB:
            if obs.unit_popup_open or obs.mode == ScreenMode.UNIT_POPUP or obs.bench_full_banner:
                return "unchanged"
            pt = a.target_point
            tapped = None
            if pt is not None and b.arena_orbs:
                near = [
                    (_orb_dist_px(o.center, pt), o)
                    for o in b.arena_orbs
                    if _orb_dist_px(o.center, pt) <= 25.0
                ]
                if near:
                    tapped = min(near, key=lambda item: item[0])[1]
            elif pt is None and b.arena_orbs:
                tapped = b.arena_orbs[0]
            if tapped is not None:
                ref_pts = (pt, tapped.center) if pt is not None else (tapped.center,)
                still_present = any(
                    o.color == tapped.color
                    and any(_orb_dist_px(o.center, rp) <= 25.0 for rp in ref_pts)
                    for o in obs.arena_orbs
                )
                changed = active and not still_present
            elif pt is not None and b.arena_orbs:
                still_present = any(
                    _orb_dist_px(o.center, pt) <= 25.0 for o in obs.arena_orbs
                )
                changed = active and not still_present and len(obs.arena_orbs) < len(b.arena_orbs)
            else:
                changed = False
        elif k == K.SCOUT_OPPONENT:
            changed = (obs.mode == ScreenMode.SCOUTING
                       and obs.scouted_opponent_slot in (None, a.opponent_slot))
        else:
            changed = obs.mode != b.mode
        if changed:
            return "confirmed"
        if now - self.started < .45:
            return "pending"
        return "unchanged" if visible(b) == visible(obs) else "unknown"
