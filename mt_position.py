"""Opponent selection and the opening dive forecast for Dagger Duchess formations."""
from __future__ import annotations

from dataclasses import dataclass

from contracts import MatchShadowState, ScreenObservation
from mt_data import TROOPS, _normalize_id, is_board_modifier
from mt_sim import DIST, opponent_jump_order, player_to_global


def matchup_slot(obs: ScreenObservation, state: MatchShadowState) -> int | None:
    """A highlighted portrait wins over history, even for a defeated player's ghost."""
    marked = [o.slot for o in obs.opponents if not o.is_self and o.is_next_opponent]
    if marked:
        return marked[0] if len(marked) == 1 else None
    alive = [o.slot for o in obs.opponents if not o.is_self and o.alive and o.hp != 0]
    if len(obs.opponents) == 4 and len(alive) == 1:
        return alive[0]
    if state.matchup_round == (obs.round_number or state.round_number) and state.matchup_slot in alive:
        return state.matchup_slot
    return None


def complete_scout(obs):
    return all(not s.occupied or (s.stars and (_normalize_id(s.troop_id) in TROOPS
                                               or is_board_modifier(s.troop_id)))
               for s in obs.scouted_board_slots.values())


def usable_scout(obs) -> bool:
    """Return True when a scouted board has enough known units for tactical search.

    Requires >= 1 known unit, >= 50% known among occupied slots, and at most 2
    unknown units (at most 1 when fewer than 4 occupied units).
    """
    slots = getattr(obs, "scouted_board_slots", None)
    if not slots:
        return False
    occupied = [s for s in slots.values() if s.occupied]
    if not occupied:
        return False
    known = sum(
        1
        for s in occupied
        if s.stars and (_normalize_id(s.troop_id) in TROOPS or is_board_modifier(s.troop_id))
    )
    unknown = len(occupied) - known
    if known < 1 or known * 2 < len(occupied):
        return False
    return unknown <= (2 if len(occupied) >= 4 else 1)


def incoming(obs):
    """Only fielded, distinct identities activate Assassin. No lobby popup counts."""
    members = set()
    seen = []
    for h, sr in obs.scouted_board_slots.items():
        tid = _normalize_id(sr.troop_id)
        if not sr.occupied or tid not in TROOPS:
            continue
        member = "assassin" in TROOPS[tid].traits or sr.item_id == "assassin_emblem"
        if member:
            members.add(tid)
        seen.append((h, member, sr.stars or 1))
    # A scouted active trait can provide the second count (dummy or
    # unidentified unit). It cannot tell us the location of an unseen jumper.
    active = len(members) >= 2 or "assassin" in obs.scouted_active_traits
    return tuple(sorted((h.col, stars) for h, member, stars in seen
                        if (member and active) or obs.scouted_special_tiles.get(h) == "jump"))


@dataclass(frozen=True)
class DiveRisk:
    waves: tuple
    values: tuple
    fixed: frozenset
    tiles: dict
    screens: tuple
    protected: tuple
    initial: tuple

    @classmethod
    def from_scout(cls, obs, state, coords):
        if obs is None or state.ruler != "dagger_duchess":
            return None
        slot = matchup_slot(obs, state)
        if slot is None or obs.scouted_opponent_slot != slot or (obs.scout_age or 0.) > 15.:
            return None
        waves = incoming(obs)
        if not waves:
            return None
        values, screens, protected = [], [], []
        for i, h in enumerate(coords):
            u = state.board[h]
            spec = TROOPS.get(_normalize_id(u.troop_id))
            carry = bool(spec and spec.position_role == "back_carry")
            if spec and spec.position_role in ("front_tank", "front_bruiser"):
                screens.append(i)
            if u.item_id == "dagger" or u.stars >= 3:
                protected.append(i)
            values.append((1 + .35 * (u.stars - 1) + .5 * (u.item_id == "dagger")) if carry else 0.)
        if not any(values):
            return None
        fixed = frozenset(player_to_global(h.row, h.col) for h in state.board if h not in coords)
        return cls(waves, tuple(values), fixed, obs.special_tiles or state.special_tiles,
                   tuple(screens), tuple(protected), tuple(coords))

    def exposure(self, coords):
        """Estimate first targets using the combat simulator's ordered free hexes.

        Equal-distance targets share risk. Enemy jump order is uncertain, so
        average both directions for competing landings.
        """
        occupied = set(self.fixed)
        targets = [(p, 0.) for p in self.fixed]
        for h, value in zip(coords, self.values):
            if self.tiles.get(h) == "jump":
                continue
            p = player_to_global(h.row, h.col)
            occupied.add(p)
            if self.tiles.get(h) != "invisibility":
                targets.append((p, value))
        if not targets:
            return 0.
        orders = (self.waves, self.waves[::-1]) if len(self.waves) > 1 else (self.waves,)
        total = 0.
        for order in orders:
            busy = occupied.copy()
            for col, stars in order:
                landing = next((p for p in opponent_jump_order(col) if p not in busy), None)
                if landing is None:
                    continue
                busy.add(landing)
                distances = DIST[landing]
                nearest = min(distances[p] for p, _ in targets)
                tied = [v for p, v in targets if distances[p] == nearest]
                total += (1 + .35 * (stars - 1)) * sum(tied) / (len(tied) * max(1, nearest))
        return total / len(orders)

    def gain(self, coords, baseline):
        improvement = baseline - self.exposure(coords)
        for i in self.screens:
            if self.initial[i].row <= 1 and coords[i].row >= 2 and self.tiles.get(coords[i]) != "jump":
                if (improvement <= 0 or i in self.protected
                        or not any(coords[j].row <= 1 for j in self.screens)):
                    return -float("inf")
        return 6. * improvement
