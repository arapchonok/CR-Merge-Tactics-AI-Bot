"""Duchess strategy search. No NNUE, no publication. Run with python -m tools.tune_strategy."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from math import isfinite
from multiprocessing import get_context
import os
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

from mt_brain import BrainTuningConfig, TUNING_PARAMETER_SPECS
from mt_rules import VERSION
from tools.train_selfplay import SepCMAES, _eval_candidate_worker, placement_gate

# Keep composition scoring and the combat model fixed while tuning shop decisions.
ACTIVE = ("merge_bonus_on_board", "merge_bonus_off_board", "pair_keep_bonus_base",
          "meta_archetype_weight", "tier_list_weight", "denial_bonus_scale",
          "sell_margin_scale", "board_swap_liq_min_val", "expectimax_2ply_weight")
INDEX = tuple(next(i for i,spec in enumerate(TUNING_PARAMETER_SPECS) if spec[0] == k) for k in ACTIVE)
BASE = BrainTuningConfig().to_dict()
OUT = Path("runs/strategy")


def config(vec):
    if len(vec) != len(INDEX):
        raise ValueError("Unexpected search dimension")
    raw = BrainTuningConfig().to_unit_vector()
    for i, val in zip(INDEX, vec):
        raw[i] = float(val)
    return BrainTuningConfig.from_unit_vector(raw).to_dict()


def play(job):
    idx, policy, seed, index = job
    if policy["nnue_blend_weight"] != 0. or BASE["nnue_blend_weight"] != 0.:
        raise ValueError("Strategic experiment cannot blend an NNUE")
    result = _eval_candidate_worker((idx, policy, BASE, BASE, BASE, [seed], "", False, index, ""))
    return idx, seed, index, result["places"][seed], result["fitness_by_seed"][seed]


def stats(rows):
    places = [r[3] for r in rows]
    return dict(n=len(rows), top1=places.count(1)/len(rows), top2=sum(p<=2 for p in places)/len(rows),
                avg_place=mean(places), score=mean(r[4] for r in rows),
                placements=dict(sorted(Counter(places).items())))


def compare(a, b):
    """Report differences on the same unique scenarios. No automatic release."""
    left, right = [{(r[1],r[2]):r for r in rows} for rows in (a,b)]
    if (not left or left.keys() != right.keys() or len(a) != len(left) or len(b) != len(right)
            or len({key[0] for key in left}) != len(left)):
        raise ValueError("Invalid pairing")
    def delta(fn):
        d = [fn(left[k])-fn(right[k]) for k in left]
        se = stdev(d)/len(d)**.5 if len(d)>1 else None
        return dict(diff=mean(d), se=se, lower95=mean(d)-1.645*se if se is not None else None,
                    improved=sum(x>0 for x in d), worse=sum(x<0 for x in d))
    gate = placement_gate(*[{"places":{r[1]:r[3] for r in rows}} for rows in (a,b)])
    fitness = delta(lambda r: r[4])
    score_ok = fitness["se"] is not None and fitness["diff"] >= max(.03, 2 * fitness["se"])
    return dict(top1=delta(lambda r: int(r[3] == 1)), top2=delta(lambda r: int(r[3] <= 2)),
                fitness=fitness, placement_gate=gate, fitness_gate=score_ok)


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2)+"\n", encoding="utf-8")
    tmp.replace(path)


def batch(pool, out, name, policies, start, n, offset):
    """Resume completed trials by seed, policy and scenario. Every candidate sees the same games."""
    path = out / (name+".jsonl")
    info = dict(policies=policies, start=start, n=n, offset=offset, rules=VERSION)
    meta = path.with_suffix(".spec.json")
    if meta.exists():
        if json.loads(meta.read_text(encoding="utf-8")) != info:
            raise ValueError(f"Different experiment already exists in {out}")
    elif path.exists():
        raise ValueError("Missing trial specification")
    else:
        write_json(meta, info)
    jobs = {(i,start+j,offset+j):(i,policy,start+j,offset+j)
            for j in range(n) for i,policy in enumerate(policies)}
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if (not isinstance(row, list) or len(row) != 5
                    or any(type(x) is not int for x in row[:4]) or not 1 <= row[3] <= 4
                    or type(row[4]) not in (int, float) or not isfinite(row[4])):
                raise ValueError(f"Invalid trial in {path}")
            k = tuple(row[:3])
            if k not in jobs or k in done:
                raise ValueError(f"Unexpected trial in {path}")
            done[k] = row
    t0 = perf_counter()
    pending = [job for k,job in jobs.items() if k not in done]
    # A fully written last row can lack its newline after interruption.
    separate = bool(done and pending and not path.read_bytes().endswith(b"\n"))
    with path.open("a",encoding="utf-8") as f:
        if separate:
            f.write("\n")
        for row in pool.imap_unordered(play,pending,chunksize=1):
            f.write(json.dumps(row)+"\n")
            f.flush()
            done[row[:3]] = row
    rows = [[done[(i,start+j,offset+j)] for j in range(n)] for i in range(len(policies))]
    metrics = [stats(x) for x in rows]
    summary = dict(policies=policies, metrics=metrics, comparisons=[compare(x,rows[0]) for x in rows[1:]])
    write_json(out/(name+".report.json"),summary)
    print(name,len(jobs),"games",round(perf_counter()-t0,1),"sec",
          [round(m["score"],4) for m in metrics],flush=True)
    return summary


def check_protocol(args):
    """Refuse to mix trials across versions, model assets or search configurations."""
    root = Path(__file__).resolve().parents[1]
    files = ("mt_brain.py", "mt_league_env.py", "mt_nnue.py", "mt_search.py", "mt_rules.py",
             "mt_late.py", "mt_position.py", "mt_belief.py", "mt_combat.py", "mt_sim.py",
             "mt_sim_data.py", "mt_data.py", "contracts.py", "tools/train_selfplay.py",
             "tools/tune_strategy.py", "assets/combat_params_s12.json", "assets/forecast_calibration.json",
             "assets/early_strength.json", "assets/troop_stats_reference.json", "assets/s12_outcomes.json")
    hashes = {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in files}
    env = sorted((k, v) for k, v in os.environ.items() if k.startswith("MT_"))
    protocol = dict(rules=VERSION, seed=args.seed, sigma=args.sigma, games=args.games,
                    generations=args.generations, population=args.population, screen=args.screen,
                    active=list(ACTIVE), ruler="dagger_duchess", nnue=False, hashes=hashes,
                    env_sha256=hashlib.sha256(json.dumps(env).encode()).hexdigest())
    path = args.out / "protocol.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != protocol:
            raise ValueError("Changed experiment settings or engine. Choose a new --out directory.")
    else:
        write_json(path, protocol)


def optimize(pool, args):
    center = BrainTuningConfig().to_unit_vector()
    cma = SepCMAES([center[i] for i in INDEX], pop_size=args.population,
                   seed=args.seed, sigma=args.sigma)
    history = []
    for g in range(args.generations):
        policies = [BASE]+[config(v) for v in cma.ask()]
        report = batch(pool,args.out,f"gen{g+1:02d}",policies,
                       args.seed+g*args.games,args.games,g*args.games)
        scores = [m["score"] for m in report["metrics"][1:]]
        cma.tell(scores)
        best = max(range(len(scores)),key=scores.__getitem__)
        history.append(dict(generation=g+1, policy=policies[best+1],
                            improvement=scores[best]-report["metrics"][0]["score"],
                            center=config(cma.mean), sigma=cma.sigma))
        write_json(args.out/"history.json",history)
    # Choose the final center and two individual proposals for a fresh screening block.
    top = sorted(history,key=lambda h:-h["improvement"])[:2]
    choices = [BASE,history[-1]["center"]]+[h["policy"] for h in top]
    report = batch(pool,args.out,"screen",choices,args.seed+100000,args.screen,0)
    idx = max(range(1,len(choices)), key=lambda i:report["metrics"][i]["score"])
    candidate = dict(weights=choices[idx],metadata=dict(status="unapproved", rules=VERSION,
                     ruler="dagger_duchess", nnue=False, chosen=idx,
                     screen=report["comparisons"][idx-1], seed=args.seed))
    write_json(args.out/"strategy.candidate.json",candidate)
    print(json.dumps(candidate["metadata"]),flush=True)
    if args.pairs:
        test = batch(pool,args.out,"test",[BASE,choices[idx]],args.seed+200000,args.pairs,0)
        print(json.dumps(test["comparisons"][0]),flush=True)
    if args.confirm:
        check = batch(pool, args.out, "confirm", [BASE, choices[idx]], args.seed+300000, args.confirm, 0)
        print(json.dumps(check["comparisons"][0]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--generations",type=int,default=8)
    parser.add_argument("--population",type=int,default=8)
    parser.add_argument("--games",type=int,default=20)
    parser.add_argument("--screen",type=int,default=80)
    parser.add_argument("--pairs", type=int, default=0, help="Independent paired pilot on the selected weights")
    parser.add_argument("--confirm", type=int, default=0, help="Optional fresh confirmation block, minimum 1200 pairs")
    parser.add_argument("--seed",type=int,default=72400000)
    parser.add_argument("--sigma",type=float,default=.16)
    args = parser.parse_args()
    if (min(args.workers,args.generations,args.games,args.screen)<1 or args.population<4 or
            args.pairs < 0 or args.seed < 0 or not isfinite(args.sigma) or args.sigma <= 0
            or (args.confirm != 0 and args.confirm < 1200)
            or max(args.generations*args.games, args.screen, args.pairs) > 100000):
        parser.error("Invalid sizes or overlapping scenario blocks")
    os.environ["MT_TRAIN_RULER"] = "dagger_duchess"
    os.environ["PYTHONHASHSEED"] = "0"
    for env in ("MT_LATE_SCOUT","MT_LATE_VISION","MT_LATE_RANKER"):
        if os.environ.get(env):
            parser.error(f"Disable {env} for this experiment")
    args.out.mkdir(exist_ok=True,parents=True)
    check_protocol(args)
    print("CMA-ES",vars(args),ACTIVE,flush=True)
    with get_context("spawn").Pool(args.workers) as pool:
        optimize(pool,args)


if __name__ == "__main__":
    main()
