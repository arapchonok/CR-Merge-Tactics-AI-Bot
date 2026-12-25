"""Immutable deploy transitions. No future shop is visible before a purchase."""
from dataclasses import dataclass,replace
from itertools import combinations
from contracts import ActionKind as K, BotAction, HexCoord
from mt_actions import sell_evidence
from mt_data import TROOPS
from mt_rules import effective_sell_refund
from mt_search import units, proposals
from mt_sim import SimUnit


@dataclass(frozen=True)
class Position:
    team: tuple
    bench: tuple
    cash: int
    cap: int
    free: bool=False
    choice: bool=False
    charges: int=0
    income: int=0


@dataclass(frozen=True)
class Line:
    steps: tuple
    pos: Position
    bought: str=""


def initial(obs,state):
    return Position(units(state),tuple((u.troop_id,u.stars) if u else None for u in state.bench),
                    obs.elixir or 0,state.team_cap,state.first_free_available,state.first_choice_available,
                    state.merge_elixir_charges)


def buy(pos,tid,cost):
    if tid not in TROOPS or cost is None or cost < 0:
        return None
    price = 0 if pos.free else cost
    if price > pos.cash:
        return None
    level = 2 if pos.choice else 1
    board,bench = list(pos.team),list(pos.bench)
    acquired = None
    cash,charges = pos.cash-price,pos.charges
    while level < 4:
        unit = next((v for v in board if v.troop_id==tid and v.stars==level),None)
        if unit:
            board.remove(unit)
            if acquired and acquired.items and unit.items:
                return None
            acquired = acquired if acquired and acquired.items else unit
        elif (tid,level) in bench:
            bench[bench.index((tid,level))] = None
        else:
            break
        cash += 1 + (charges>0)
        charges = max(0,charges-1)
        level += 1
    if acquired:
        board.append(replace(acquired,stars=level))
    elif None in bench:
        bench[bench.index(None)] = (tid,level)
    else:
        return None
    return replace(pos,team=tuple(board),bench=tuple(bench),cash=cash,charges=charges,free=False,choice=False)


def value(t,st):
    return TROOPS[t].base_power*(1.55**(st-1)) if t in TROOPS else 0.


def prior(pos):
    return (sum(value(v.troop_id,v.stars) for v in pos.team)
            + .12*sum(value(*b) for b in pos.bench if b) + .1*pos.cash)


def deploy(pos, index, coord, tiles):
    if not pos.bench[index]:
        return None
    team,bench = list(pos.team),list(pos.bench)
    old = next((v for v in team if v.coord==coord),None)
    if old and (old.is_building or old.items):
        return None
    if not old and sum(not v.is_building for v in team)>=pos.cap:
        return None
    tid,stars = bench[index]
    if tid not in TROOPS:
        return None
    if old:
        team.remove(old)
    bench[index] = (old.troop_id,old.stars) if old else None
    team.append(SimUnit(tid,stars,coord,tile=tiles.get(HexCoord(*coord))))
    return replace(pos,team=tuple(team),bench=tuple(bench))


def fill(pos,tiles):
    if sum(not v.is_building for v in pos.team)>=pos.cap:
        return pos
    ids = [i for i,b in enumerate(pos.bench) if b and b[0] in TROOPS]
    if not ids:
        return pos
    i = max(ids,key=lambda j:value(*pos.bench[j]))
    row = 3 if TROOPS[pos.bench[i][0]].position_role=="back_carry" else 0
    used = {u.coord for u in pos.team}
    cell = next(((r,c) for r in (row,abs(row-1),2,1) for c in (2,1,3,0,4)
                 if (r,c) not in used and tiles.get(HexCoord(r,c))!="cursed"),None)
    return (deploy(pos,i,cell,tiles) or pos) if cell else pos


def lines(obs,state,root):
    pos = initial(obs,state)
    wait = BotAction(K.WAIT,"Save elixir")
    yield Line((wait,),pos)
    if root.kind in (K.EQUIP_ITEM,K.MOVE_ON_BOARD,K.WAIT):
        for plan in proposals(obs,state,root,pos.team):
            if plan.action.kind!=K.WAIT:
                yield Line((plan.action,),replace(pos,team=plan.board))
    if root.kind in (K.UNEQUIP_ITEM,K.EQUIP_ITEM):
        if root.kind==K.UNEQUIP_ITEM and root.source_hex:
            source = (root.source_hex.row,root.source_hex.col)
            if any(u.coord==source and "dagger" in u.items for u in pos.team):
                for v in pos.team:
                    if v.items or v.is_building:
                        continue
                    target = BotAction(K.EQUIP_ITEM,"Transfer dagger",target_hex=HexCoord(*v.coord))
                    team = tuple(replace(u,items=()) if u.coord==source else
                                 replace(u,items=("dagger",)) if u==v else u for u in pos.team)
                    yield Line((root,target),replace(pos,team=team))
        return
    if root.kind==K.BENCH_TO_BOARD and root.bench_slot is not None and root.target_hex:
        dst = (root.target_hex.row,root.target_hex.col)
        after = deploy(pos,root.bench_slot,dst,state.special_tiles)
        if after:
            yield Line((root,),after)
    if root.kind not in (K.BUY_SHOP,K.SELL_BENCH,K.WAIT,K.BENCH_TO_BOARD):
        return
    for offer in obs.shop:
        t = offer.troop_id
        if t not in TROOPS or offer.cost is None:
            continue
        gesture = BotAction(K.BUY_SHOP,"Buy and recalculate shop",shop_slot=offer.slot)
        after = buy(pos,t,offer.cost)
        if after:
            if offer.affordable or pos.free:
                yield Line((gesture,),after,t)
            continue
        # A sale is admissible only when the incumbent permits that first sale.
        if root.kind!=K.SELL_BENCH or root.bench_slot is None or state.arena_modifier=="trade_training":
            continue
        legal = [i for i,b in enumerate(pos.bench) if b and b[0]!=t and not state.bench[i].item_id
                 and sell_evidence(state,obs,i)]
        if root.bench_slot not in legal:
            continue
        legal.remove(root.bench_slot)
        for n in range(min(4,len(legal))+1):
            for other in combinations(legal,n):
                reserve = list(pos.bench)
                cash = pos.cash
                steps = []
                for i in (root.bench_slot,)+other:
                    cash += effective_sell_refund(*reserve[i])
                    reserve[i] = None
                    steps.append(BotAction(K.SELL_BENCH,"Fund visible purchase",bench_slot=i))
                income = len(steps) if state.arena_modifier=="smart_trade" else 0
                after = buy(replace(pos,bench=tuple(reserve),cash=cash,income=income),t,offer.cost)
                if after:
                    yield Line(tuple(steps)+(gesture,),after,t)
                    break
            else:
                continue
            break


def offers(pool,rng):
    left = pool.copy()
    for _ in range(3):
        tids = [t for t,v in left.items() if v>0]
        if not tids:
            return
        tid = rng.choices(tids,[left[t] for t in tids])[0]
        left[tid] -= 1
        yield tid
