"""Sample hidden armies, average common chance draws, and reuse information-set statistics."""
import math
import random
import time
from collections import defaultdict
from dataclasses import replace,asdict
from contracts import ActionKind as K, ScreenMode
from mt_rules import fast_win,QUESTS,VERSION
from mt_data import TROOPS
from mt_combat import Side,fight,quest_seconds
from mt_position import matchup_slot
from dd2.economy import lines,offers,buy,prior,fill
from dd2.evaluation import backend
from dd2.opponents import Intelligence,advance,threat_map


def budget(seconds):
    return 250 if seconds>15 else 150 if seconds>=8 else 75 if seconds>=4 else 25


def select(rows,final=False):
    floor = max(r["top2"] for r in rows)-.02
    return sorted(rows,key=lambda r:(final or r["top2"]+1e-10>=floor,
                  r["p"][0],-r["p"][3],r["hp"],r["cash"],r["prior"]),reverse=True)


def safe_board(obs,state):
    return (len(state.board)>0 and all(
        c in obs.board_slots and obs.board_slots[c].occupied and
        obs.board_slots[c].troop_id==u.troop_id and obs.board_slots[c].stars==u.stars
        for c,u in state.board.items()) and
        all(not s.occupied or c in state.board for c,s in obs.board_slots.items()))


def options(pos,shop,tiles,modifier):
    yield "",pos
    for i,t in enumerate(shop):
        price = 3 if modifier=="mystery_shop" and i==2 else TROOPS[t].cost
        after = buy(pos,t,price)
        if after:
            yield t,fill(after,tiles)


def project_round(pos, state, d):
    now = min(6, max(2, state.round_number + 1))
    base = min(6, max(2, state.round_number + d + 1))
    bonus = max(0, state.team_cap - now)
    return replace(pos, cap=min(8, max(pos.cap, base + bonus)),
                   cash=pos.cash + 5 + pos.income + int(state.steady_income_rounds >= d),
                   income=0, free=state.arena_modifier == "first_free",
                   choice=state.arena_modifier == "first_choice")


class Search:
    def __init__(self,depth=2,samples=6,seed=7717,*,lobby_economy=False):
        self.lobby_economy = lobby_economy
        self.depth = min(5,max(2,depth))
        self.samples = max(2,samples)
        self.seed = seed
        self.intel = Intelligence()
        self.rank = backend()
        self.searched = set()

    def reset(self):
        self.searched.clear()
        self.intel.seats.clear()

    def decide(self,obs,state,root,belief=None,*,limit=None,cancel=lambda:False):
        start = time.perf_counter()
        if state.ruler!="dagger_duchess" or obs.mode!=ScreenMode.DEPLOY:
            return root,None
        profile = self.intel.observe(obs,state)
        if (not profile or not obs.scouted_board_slots or not safe_board(obs,state)
                or obs.quest_options or obs.unit_popup_open or obs.damage_panel_open
                or obs.elixir is None or not obs.time_left or root.kind not in
                (K.WAIT,K.BUY_SHOP,K.SELL_BENCH,K.EQUIP_ITEM,K.UNEQUIP_ITEM,K.MOVE_ON_BOARD,K.BENCH_TO_BOARD)):
            return root,None
        slot = matchup_slot(obs,state)
        scope = (state.round_number,slot,root.kind)
        if scope in self.searched:
            return root,None
        active = sorted([o for o in obs.opponents if not o.is_self and o.alive and o.hp!=0],
                        key=lambda o:o.slot!=slot)
        if not active or active[0].slot!=slot:
            return root,None
        hp = [state.player_hp]+[o.hp or 6 for o in active]
        ms = budget(obs.time_left) if limit is None else limit
        deadline = start+ms/1000 if ms else math.inf
        def expired():
            return time.perf_counter()>=deadline or cancel()
        pool = self.intel.pool(state,belief,obs)
        candidates = list(lines(obs,state,root))
        candidates = [p for p in candidates if len(p.steps)<=min(6,obs.time_left)]
        candidates = sorted(candidates,key=lambda x:(x.steps[0].kind==K.WAIT,prior(x.pos)),reverse=True)[:12]
        def matches(a,b):
            return replace(a,reason="")==replace(b,reason="")
        incumbent = next((i for i,p in enumerate(candidates) if matches(p.steps[0],root)),None)
        if len(candidates)<2 or incumbent is None:
            return root,None
        # Hidden data never indexes the tree. Each information set includes only the visible shop.
        tree = defaultdict(lambda:defaultdict(lambda:[0,0.]))
        cache,acc = {},[[] for _ in candidates]
        rng = random.Random(self.seed+state.round_number*131+slot)
        ctx = (Side(state.ruler),Side(profile.ruler))
        for iteration in range(self.samples):
            if iteration>=2 and time.perf_counter()+(time.perf_counter()-start)*1.3/iteration>=deadline:
                break
            draw = rng.getrandbits(30)
            remaining = pool.copy()
            opponent = self.intel.sample(profile,remaining,random.Random(draw))
            if not opponent:
                break
            batch = []
            for line in candidates:
                if expired():
                    break
                pos,enemy,life = line.pos,opponent,hp.copy()
                stock = remaining.copy()
                if line.bought:
                    stock[line.bought] = max(0,stock.get(line.bought,0)-1)
                visited = []
                fast_count, actions = state.fast_wins,len(line.steps)
                total = 0
                for d in range(self.depth):
                    if expired():
                        return root,None
                    if d:
                        if self.lobby_economy:
                            pos = project_round(pos,state,d)
                        else:
                            pos = replace(pos,cap=max(pos.cap,min(6,state.round_number+d+1)),
                                          cash=pos.cash+4+pos.income+int(state.steady_income_rounds>=d),
                                          income=0,free=state.arena_modifier=="first_free")
                        actions = 0
                        enemy = advance(enemy,stock,random.Random(draw+300*d),pos.cap)
                    if actions<6 and (d or line.bought):
                        shop = tuple(offers(stock,random.Random(draw+7+d)))
                        choices = list(options(pos,shop,state.special_tiles,state.arena_modifier))
                        node = tree[d,pos,shop,tuple(life)]
                        n = sum(x[0] for x in node.values())
                        def ucb(option):
                            name,new = option
                            count,gain = node[name]
                            return (gain/(count or 1)+.8*math.sqrt(math.log(2+n)/(1+count))
                                    +.2*math.tanh((prior(new)-prior(pos))*.1))
                        chosen,new = max(choices,key=ucb)
                        visited.append(node[chosen])
                        if chosen:
                            stock[chosen] -= 1
                            actions += 1
                            pos = new
                    if actions<6:
                        pos = fill(pos,state.special_tiles)
                    key = (pos.team,enemy,draw+d)
                    if key not in cache:
                        cache[key] = fight(pos.team,enemy,modifier=state.arena_modifier,context=ctx,seed=draw+d)
                    result = cache[key]
                    total += result.hp_delta
                    life[0] += min(0,result.hp_delta)
                    life[1] -= max(0,result.hp_delta)
                    fast_count += fast_win(result.win,quest_seconds(result.elapsed_seconds))
                    pos = replace(pos,cash=pos.cash+result.combat_elixir[0])
                    if min(life[:2])<=0:
                        break
                quests = sum(state.fast_wins<q<=fast_count for q in QUESTS["dagger_duchess"])
                edge = int(3500*math.tanh(.12*total+.16*quests+.025*min(8,pos.cash)))
                batch.append(((life,edge,draw),visited,total,pos.cash))
            if len(batch)!=len(candidates) or expired():
                break
            ranks = self.rank([b[0] for b in batch],16)
            for record,counts,(_,visited,total,money) in zip(acc,ranks,batch):
                record.append((counts,total,money))
                for entry in visited:
                    entry[0] += 1
                    entry[1] += (counts[0]+.5*counts[1])/16
        n = len(acc[0])
        if n<2 or expired():
            return root,None
        rows = []
        for i,(line,stats) in enumerate(zip(candidates,acc)):
            ps = [sum(x[0][j] for x in stats)/(16*n) for j in range(4)]
            rows.append(dict(idx=i,action=str(line.steps[0].kind),steps=[asdict(a) for a in line.steps],
                             p=ps,top2=sum(ps[:2]),hp=sum(x[1] for x in stats)/n,
                             cash=sum(x[2] for x in stats)/n,prior=prior(line.pos)))
        order = select(rows,len(hp)==2)
        best = order[0]
        anchor = rows[incumbent]
        chosen = candidates[best["idx"]].steps[0]
        # WAIT ends a simulated turn. Preserve access to visible merges,
        # avoid speculative liquidation and require a material paired gain.
        merge = (root.kind==K.BUY_SHOP and root.shop_slot is not None
                 and obs.shop[root.shop_slot].has_upgrade_arrow)
        gain = best["p"][0] - anchor["p"][0]
        hold = (merge or (chosen.kind==K.WAIT and root.kind!=K.WAIT)
                or root.kind in (K.SELL_BENCH,K.BENCH_TO_BOARD,K.UNEQUIP_ITEM)
                or (root.kind==K.WAIT and chosen.kind==K.BUY_SHOP)
                or (root.kind==K.WAIT and obs.time_left>8)
                or best["hp"] < anchor["hp"]+.5 or gain < .06
                or (len(hp)>2 and best["top2"]+.02<anchor["top2"]))
        if hold or matches(chosen,root):
            chosen = root
        # Never strand an unfilled board or skip a mandatory item decision.
        if chosen.kind==K.WAIT and (root.kind in (K.EQUIP_ITEM,K.BENCH_TO_BOARD) or
                sum(not u.is_building for u in candidates[0].pos.team)<state.team_cap):
            chosen = root
        if expired():
            return root,None
        self.searched.add(scope)
        return chosen,dict(model="dd2-uncalibrated",rules=VERSION,slot=slot,samples=n,
                           depth=self.depth,nodes=len(tree),combats=len(cache),alternatives=order[:3],
                           incumbent=anchor,override=chosen!=root,
                           selected=asdict(chosen),threat=threat_map(obs,state),budget_ms=ms,
                           elapsed_ms=round((time.perf_counter()-start)*1000,3))
