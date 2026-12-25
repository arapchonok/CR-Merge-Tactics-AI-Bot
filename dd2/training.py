"""Candidate-only training. Never installs a champion or creates a paid instance."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
import hashlib
import os
import json
from pathlib import Path
import math
import random
import time
import zipfile

from dd2.evaluation import ROOT
from dd2.search import Search
from mt_brain import RoyaleKingBrain,BrainTuningConfig
from mt_league_env import CombatSample,FourPlayerLobbyEnv,TRAINING_ARENA_MODIFIERS
from tools.train_selfplay import SepCMAES, lobby_rulers, _distill_nnue_from_buffer
from tools.pack_runpod import CORE_FILES, V3_DATASET, training_data_files
from tools.train_selfplay import extract_flight_recorder_combats, seat_for_game

SCHEDULE = ["champion"]*6+["history"]*5+["experiment"]*4+["counter"]*3+["random"]*2


def allowance(hourly,spent=0.,reserve=1.):
    if not math.isfinite(hourly) or hourly<=0 or not 0<=spent<9 or not 1<=reserve<10:
        raise ValueError("Invalid budget")
    return max(0,math.floor((10-reserve-spent)*3600/hourly)-60)


def bundle():
    base = ROOT.parents[1]
    paths = list(CORE_FILES)+[p.relative_to(base).as_posix() for p in (base/"dd2").glob("*.py")]
    paths += ["tools/pack_runpod.py","requirements.txt","assets/dd2_observations.json","native/Cargo.toml","native/Cargo.lock","native/src/lib.rs",
              "native/pyproject.toml","runs/dd2/combats/verified.jsonl","runs/dd2/combats/report.json"]
    paths.extend(training_data_files(base))
    with zipfile.ZipFile(ROOT/"pilot.zip","w",zipfile.ZIP_DEFLATED) as z:
        for path in sorted(set(paths)):
            z.write(base/path,path)
    print("Packed",len(set(paths)))


def play(task):
    cfg,index,seed,history,variants = task
    base = BrainTuningConfig()
    group = SCHEDULE[index%20]
    rng = random.Random(seed)
    def opponent(j):
        if group=="history":
            return rng.choice(history)
        if group=="experiment":
            return rng.choice(variants)
        if group=="random":
            return BrainTuningConfig.from_unit_vector([rng.random() for _ in base.to_unit_vector()])
        if group=="counter":
            name = ("denial_bonus_scale","frontline_balance_weight","trait_synergy_weight")[j]
            return replace(base,**{name:1.45})
        return base
    agents = [RoyaleKingBrain(tuning=c,load_default_nnue=False,duchess_search=True,
                               search_budget_ms=0) for c in [cfg]+[opponent(j) for j in range(3)]]
    agents[0].dd2,agents[0].dd2_mode=Search(),"candidate"
    seat = seat_for_game(index)
    rulers = list(lobby_rulers(index))
    rulers[0],rulers[seat] = rulers[seat],rulers[0]
    agents[0],agents[seat] = agents[seat],agents[0]
    game = FourPlayerLobbyEnv(agents,rulers=tuple(rulers),seed=seed,record_combats=True,
                              arena_modifier=TRAINING_ARENA_MODIFIERS[index%20])
    result = game.run_match()
    if agents[seat].dd2_errors:
        raise RuntimeError("Training policy failed")
    return result.seat_stats[seat].placement,result.combat_samples


def save(name,data):
    temp = ROOT/(name+".tmp")
    temp.write_text(json.dumps(data,indent=2,default=lambda x:x.tolist()))
    temp.replace(ROOT/name)


def training_id():
    from dd2.league import revision
    src=Path(__file__).read_bytes()+(ROOT.parents[1]/"tools/train_selfplay.py").read_bytes()
    project = ROOT.parents[1]
    h = hashlib.sha256(revision().encode() + src)
    for name in ("tools/combat_data.py", "tools/combat_data_v3.py", "tools/fit_combat.py", V3_DATASET):
        path = project / name
        h.update(path.read_bytes() if path.is_file() else b"absent")
    return h.hexdigest()


def _policy(vector):
    # play() evaluates the heuristic alone. Never export an untested network blend.
    return replace(BrainTuningConfig.from_unit_vector(vector), nnue_blend_weight=0.0)


def _training_combats():
    project = ROOT.parents[1]
    if not training_data_files(project):
        return [], {"combat_pairs": 0}
    samples, summary = extract_flight_recorder_combats(str(project / V3_DATASET))
    if not samples or summary.get("skipped_by_reason"):
        raise ValueError(f"Unusable v3 combat rows: {summary}")
    return samples, summary


def train(generations=1,workers=3,pop=4,*,resume=False):
    if os.getenv("RUNPOD_POD_ID"):
        raise RuntimeError("Managed billing limit and provider-side shutdown are required for RunPod")
    if pop<4 or generations<1:
        raise ValueError("invalid training size")
    ROOT.mkdir(exist_ok=True,parents=True)
    base=BrainTuningConfig()
    cma=SepCMAES(base.to_unit_vector(),pop_size=pop,seed=431)
    history=[base]
    start=time.monotonic()
    key=training_id()
    combats, audit = _training_combats()
    report=dict(games=0,spend_usd=0,source="local",schedule=SCHEDULE,epochs=[],training_id=key,
                flight_recorder=audit)
    restored=None
    if resume:
        restored=json.loads((ROOT/"checkpoint.json").read_text())
        if restored.get("training_id")!=key or restored["pop"]!=pop:
            raise ValueError("Incompatible checkpoint")
        report=restored["report"]
        start-=report["seconds"]
        # Replay the deterministic optimizer only, never the paid games.
        for epoch in report["epochs"]:
            previous=cma.ask()
            scores=epoch["quality"]
            history.append(_policy(previous[max(range(pop),key=scores.__getitem__)]))
            history=history[-8:]
            cma.tell(scores)
    with ProcessPoolExecutor(workers) as executor:
        for gen in range(len(report["epochs"]),generations):
            variants=[_policy(u) for u in cma.ask()]
            places=[[] for _ in variants]
            buffer=[]
            jobs=[(v,i+gen*20,310000000+gen*20+i,history,variants) for i in range(20) for v in variants]
            seen=0
            if restored:
                seen=restored["seen"]
                places=restored["places"]
                if (restored["gen"]!=gen or seen!=sum(map(len,places)) or seen>len(jobs)
                        or [v.to_dict() for v in variants]!=restored["candidates"]):
                    raise ValueError("Invalid training progress")
                buffer=[CombatSample(**r) for r in restored["buffer"]]
                restored=None
            last=time.monotonic()
            def checkpoint(done):
                report["seconds"]=time.monotonic()-start
                save("checkpoint.json",dict(gen=gen,seen=done,places=places,seed=431,pop=pop,
                     training_id=key,report=report,buffer=[asdict(x) for x in buffer],
                     candidates=[c.to_dict() for c in variants],mean=cma.mean,sigma=cma.sigma,
                     diag=cma.diag_d,pc=cma.pc,ps=cma.ps,rng=cma.rng.bit_generator.state))
            pending=[executor.submit(play,job) for job in jobs[seen:]]
            for j,future in enumerate(pending,seen):
                while True:
                    try:
                        rank,samples=future.result(timeout=max(.01,285-(time.monotonic()-last)))
                        break
                    except TimeoutError:
                        if future.done():
                            rank,samples=future.result()
                            break
                        checkpoint(j)
                        last=time.monotonic()
                places[j%pop].append(rank)
                buffer.extend(samples)
                report["games"]+=1
                now=time.monotonic()
                if now-last>=285 or (j+1)%10==0:
                    last=now
                    checkpoint(j+1)
                    print("games",report["games"],flush=True)
            quality = [sum((1,.35,0,-.12)[p-1] for p in player)/len(player) for player in places]
            cma.tell(quality)
            winner=variants[max(range(pop),key=quality.__getitem__)]
            history.append(winner)
            history=history[-8:]
            save("training_candidate.json",winner.to_dict())
            nnue=_distill_nnue_from_buffer(buffer,combats,ROOT/"training_candidate.npz",epochs=8,seed=431+gen)
            report["epochs"].append(dict(quality=quality,placements=places,nnue=nnue))
            report["seconds"]=time.monotonic()-start
            report["games_per_second"]=report["games"]/report["seconds"]
            save("training.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--bundle",action="store_true")
    parser.add_argument("--generations",type=int,default=1)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.bundle:
        bundle()
    else:
        train(args.generations,args.workers,resume=args.resume)
