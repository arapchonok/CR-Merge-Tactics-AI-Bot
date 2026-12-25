"""Paired action traces for the NNUE integration. No network or policy updates."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import mean

from mt_brain import BrainTuningConfig, RoyaleKingBrain, SWAP_HYSTERESIS
from mt_nnue import MergeNNUE
from tools.ab_late import paired_placements, run_arm

DEFAULT = Path("runs/late_lab/nnue.candidate.npz")
HISTORY = Path("runs/late_lab/league_0ms_16120400_nnue1.jsonl")


class Trace(RoyaleKingBrain):
    def __init__(self, mode, model, blend):
        super().__init__(load_default_nnue=False, search_budget_ms=0, late_game=True,
                         nnue_model=model if mode != "base" else None,
                         tuning=BrainTuningConfig(nnue_blend_weight=blend if mode != "base" else 0.))
        self.mode = mode
        self.actions = []
        self.swaps = []
        self.last_score = None

    def evaluate_board(self, board, **kwargs):
        self.last_score = super().evaluate_board(board, **kwargs)
        return self.last_score

    def _swap_target_score(self, units, subset_score, **kwargs):
        current = self.last_score
        fixed = super()._swap_target_score(units, subset_score, **kwargs)
        old = fixed if kwargs["special_tiles"] else subset_score
        self.swaps.append(dict(turn=len(self.actions), old=round(old-current,4),
                               fixed=round(fixed-current,4), threshold=SWAP_HYSTERESIS,
                               blocked=old-current <= SWAP_HYSTERESIS < fixed-current,
                               added=fixed-current <= SWAP_HYSTERESIS < old-current))
        return old if self.mode == "legacy" else fixed

    def choose_action(self, obs, state):
        a = super().choose_action(obs, state)
        def rc(h):
            return [h.row,h.col] if h else None
        move = [a.kind.value,a.shop_slot,a.bench_slot,rc(a.source_hex),rc(a.target_hex),
                a.quest_index,a.opponent_slot,a.target_point]
        self.actions.append(dict(round=state.round_number, hp=state.player_hp, elixir=obs.elixir,
                                 move=move, reason=a.reason))
        return a


def first_change(a,b):
    for i,(l,r) in enumerate(zip(a.actions,b.actions)):
        if l["move"] != r["move"] or l["round"] != r["round"]:
            return dict(turn=i, baseline=l, other=r,
                        swap=next((x for x in b.swaps if x["turn"]==i), None))
    if len(a.actions)!=len(b.actions):
        return dict(turn=min(len(a.actions),len(b.actions)), length_changed=True)
    return None


def replay(job):
    i, seed, net, blend, history = job
    model = MergeNNUE.load(net)
    if model is None:
        raise ValueError(f"Bad model {net}")
    traces, result = {}, dict(seed=seed)
    for name in ("base","legacy","fixed"):
        hero = traces[name] = Trace(name,model,blend)
        st = run_arm(i,seed,0,hero)
        result[name] = dict(place=st.placement, stars=st.max_board_stars_sum, merges=st.total_merges,
                            actions=dict(Counter(a["move"][0] for a in hero.actions)),
                            gates=len(hero.swaps), blocked=sum(x["blocked"] for x in hero.swaps),
                            extra=sum(x["added"] for x in hero.swaps))
    if history:
        result["matches_history"] = all(result[arm]["place"] == history[old]["place"]
                                         for arm,old in (("base","old"),("legacy","new")))
    for name in ("legacy","fixed"):
        result[name]["divergence"] = first_change(traces["base"],traces[name])
    result["gate_change"] = first_change(traces["legacy"],traces["fixed"])
    return result


def summarize(rows):
    out = dict(n=len(rows), reproductions=sum(r.get("matches_history",False) for r in rows),
               first_gate_changes=sum(bool(r["gate_change"]) for r in rows))
    for arm in ("base","legacy","fixed"):
        counts = Counter()
        changes = Counter()
        first_blocked = 0
        for row in rows:
            counts.update(row[arm]["actions"])
            event = row[arm].get("divergence")
            if event and event.get("other"):
                changes[event["baseline"]["move"][0]+" -> "+event["other"]["move"][0]] += 1
                first_blocked += int(bool((event.get("swap") or {}).get("blocked")))
        out[arm] = dict(top1=sum(r[arm]["place"]==1 for r in rows),
                        top2=sum(r[arm]["place"]<=2 for r in rows),
                        place=mean(r[arm]["place"] for r in rows),
                        changed_place=sum(r[arm]["place"]!=r["base"]["place"] for r in rows),
                        actions=dict(counts), first_move_changes=dict(changes), first_blocked=first_blocked,
                        **{k:sum(r[arm][k] for r in rows) for k in ("gates","blocked","extra")})
    out["paired"] = {f"{a}_to_{b}": paired_placements(rows,a,b)
                     for a,b in (("base","legacy"),("legacy","fixed"),("base","fixed"))}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nnue",type=Path,default=DEFAULT)
    parser.add_argument("--out",type=Path,default=Path("runs/strategy/trace"))
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--games",type=int,default=80)
    parser.add_argument("--seed",type=int,default=16120400)
    parser.add_argument("--blend",type=float,default=1.)
    args = parser.parse_args()
    if args.games < 1 or args.workers < 1 or not 0 < args.blend <= 3:
        parser.error("games and workers must be positive, blend must be in (0, 3]")
    args.out.mkdir(exist_ok=True,parents=True)
    history = {}
    if HISTORY.is_file() and args.blend==1 and args.nnue==DEFAULT:
        history = {r["seed"]:r for r in map(json.loads,HISTORY.read_text().splitlines())}
    jobs = [(i,args.seed+i,args.nnue,args.blend,history.get(args.seed+i)) for i in range(args.games)]
    with get_context("spawn").Pool(args.workers) as pool, (args.out/"trace.jsonl").open("w",encoding="utf-8") as f:
        rows = []
        for row in pool.imap(replay,jobs):
            f.write(json.dumps(row)+"\n")
            f.flush()
            rows.append(row)
    summary = dict(sha256=hashlib.sha256(args.nnue.read_bytes()).hexdigest(),
                   blend=args.blend, seed=args.seed, **summarize(rows))
    (args.out/"report.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
