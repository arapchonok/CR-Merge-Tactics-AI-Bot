"""Only public observations and belief counts enter a determinization."""
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from mt_data import TROOPS, is_board_modifier
from mt_position import matchup_slot, incoming
from mt_rules import pool_capacity_for_troop, REFERENCE
from mt_sim import SimUnit, DIST, player_to_global, opponent_jump_order


@dataclass
class Profile:
    ruler: str = ""
    sightings: deque = field(default_factory=lambda: deque(maxlen=64))
    bench: int | None = None
    peek: object = None
    rnd: int = -1
    last: tuple = ()


class Intelligence:
    def __init__(self):
        self.seats = {}

    def observe(self, obs, state):
        for o in obs.opponents:
            if o.is_self:
                continue
            p = self.seats.setdefault(o.slot, Profile())
            p.ruler = o.ruler or p.ruler
            p.bench = state.opponent_bench_counts.get(o.slot,p.bench)
            event = (state.round_number,o.popup_troop_id,o.popup_stars,o.popup_trait_id)
            if p.last != event and any(event[1:]):
                p.sightings.append(event)
            p.last = event
        slot = matchup_slot(obs,state)
        if slot is None or obs.scouted_opponent_slot != slot or (obs.scout_age or 0)>15:
            return None
        p = self.seats.setdefault(slot,Profile())
        p.peek, p.rnd = obs, state.round_number
        return p

    @staticmethod
    def pool(state, belief, obs):
        own = Counter()
        for u in list(state.board.values())+state.bench:
            if u:
                own[u.troop_id] += (getattr(u,"pool_copies",None) if getattr(u,"pool_copies",None) is not None
                                    else 1 << (u.stars-1))
        seen = Counter()
        for u in obs.scouted_board_slots.values():
            if u.occupied and u.troop_id in TROOPS:
                seen[u.troop_id] += 1 << ((u.stars or 1)-1)
        pool = {}
        for tid,t in TROOPS.items():
            if t.quest_unlock and tid not in state.unlocked_quest_troops:
                continue
            n = pool_capacity_for_troop(tid) - own[tid] - max(seen[tid],state.opponent_pool_taken.get(tid,0))
            pool[tid] = max(0,min(n,belief.remaining_copies(tid)) if belief else n)
        return pool

    @staticmethod
    def sample(profile, pool, rng):
        obs = profile.peek
        enemy = []
        likely = {x[1] for x in profile.sightings if x[0]==profile.rnd}
        for h,s in sorted(obs.scouted_board_slots.items()):
            if not s.occupied:
                continue
            tid = s.troop_id
            stars = s.stars or 1
            copies = 1 << (stars-1)
            if tid not in TROOPS and not is_board_modifier(tid):
                choices = [t for t,n in pool.items() if n>=copies]
                if not choices:
                    return ()
                tid = rng.choices(choices,[pool[t]*(3 if t in likely else 1) for t in choices])[0]
                pool[tid] -= copies
            enemy.append(SimUnit(tid,stars,(h.row,h.col),(s.item_id,) if s.item_id else (),
                                 obs.scouted_special_tiles.get(h),is_board_modifier(tid)))
        return tuple(enemy)


def advance(enemy,pool,rng,cap):
    choices = [t for t,n in pool.items() if n>0]
    if not choices:
        return enemy
    # Uniformly model three offers from the unseen copies, one improvement per future round.
    offers = rng.choices(choices,[pool[t] for t in choices],k=3)
    for i,u in enumerate(enemy):
        if u.stars == 1 and u.troop_id in offers:
            pool[u.troop_id] -= 1
            return enemy[:i]+(replace(u,stars=2),)+enemy[i+1:]
    if sum(not u.is_building for u in enemy)<cap:
        t = offers[0]
        used = {u.coord for u in enemy}
        cells = [(r,c) for r in (0,3,1,2) for c in (2,1,3,0,4) if (r,c) not in used]
        if cells:
            pool[t] -= 1
            return enemy+(SimUnit(t,1,cells[0]),)
    return enemy


def threat_map(obs,state):
    """Expected raw first-hit damage, no speculative jump columns or crits."""
    slot = matchup_slot(obs,state)
    if slot is None or obs.scouted_opponent_slot!=slot or (obs.scout_age or 0)>15:
        return []
    targets = {player_to_global(h.row,h.col):h for h in state.board if state.special_tiles.get(h)!="jump"}
    waves = incoming(obs)
    damage = Counter()
    for order in (waves,waves[::-1]):
        busy = set(targets)
        for col,stars in order:
            cell = next((p for p in opponent_jump_order(col) if p not in busy),None)
            if cell is None:
                continue
            busy.add(cell)
            options = [p for p,h in targets.items() if state.special_tiles.get(h)!="invisibility"]
            if not options:
                continue
            d = min(DIST[cell][p] for p in options)
            nearest = [p for p in options if DIST[cell][p]==d]
            attacks = [REFERENCE[s.troop_id]["damage"][stars-1] for c,s in obs.scouted_board_slots.items()
                       if c.col==col and (s.stars or 1)==stars and s.troop_id in TROOPS and
                       ("assassin" in TROOPS[s.troop_id].traits or s.item_id=="assassin_emblem"
                        or obs.scouted_special_tiles.get(c)=="jump")]
            for p in nearest:
                damage[col,cell,str(targets[p])] += sum(attacks)/max(1,len(attacks))/len(nearest)/2
    return [dict(column=c,landing_global=h,target=t,raw_hit=v) for (c,h,t),v in damage.items()]
