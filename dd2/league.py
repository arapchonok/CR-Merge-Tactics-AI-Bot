"""Paired, deterministic comparisons. Baseline opponents never run the candidate."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tools.train_selfplay import placement_gate,lobby_rulers,seat_for_game
from mt_rules import VERSION
from mt_league_env import TRAINING_ARENA_MODIFIERS,FourPlayerLobbyEnv
from mt_brain import RoyaleKingBrain
from dd2.search import Search
from dd2.evaluation import ROOT


def revision():
    root = ROOT.parents[1]
    h = hashlib.sha256()
    for pat in ("mt_*.py","contracts.py","dd2/search.py","dd2/evaluation.py","dd2/opponents.py",
                "dd2/economy.py","dd2/league.py","tools/train_selfplay.py","native/src/lib.rs","assets/troop_stats_reference.json",
                "assets/combat_params_s12.json","assets/forecast_calibration.json","assets/early_strength.json",
                "assets/learned_weights.json","assets/learned_nnue.npz"):
        for p in sorted(root.glob(pat)):
            h.update(p.read_bytes())
    return h.hexdigest()


def pair(task):
    i,seed,*settings = task
    seat,variant = settings if settings else (seat_for_game(i), "dd2")
    if seat not in range(4) or variant not in ("dd2","projection"):
        raise ValueError(f"Bad pairing: {task}")
    rulers = list(lobby_rulers(i))
    rulers[0],rulers[seat] = rulers[seat],rulers[0]
    arena = TRAINING_ARENA_MODIFIERS[i%len(TRAINING_ARENA_MODIFIERS)]
    row = dict(seed=seed,seat=seat,rulers=rulers,arena=arena)
    for arm in ("baseline","candidate"):
        agents = [RoyaleKingBrain(load_default_nnue=False,duchess_search=j==seat,search_budget_ms=0)
                  for j in range(4)]
        b = agents[seat]
        if arm=="candidate" or variant=="projection":
            b.dd2,b.dd2_mode = Search(lobby_economy=variant=="projection" and arm=="candidate"),"candidate"
        env = FourPlayerLobbyEnv(agents,rulers=tuple(rulers),arena_modifier=arena,seed=seed)
        result = env.run_match().seat_stats[seat]
        if b.dd2_errors:
            raise RuntimeError(f"search failure on {seed}, {b.dd2_report}")
        row[arm] = result.placement
        row[arm+"_decisions"] = b.dd2_decisions
    row["decisions"] = row["candidate_decisions"]
    return row


def summarize(rows):
    import statistics,math
    stats = {}
    for arm in ("baseline","candidate"):
        stats[arm] = [sum(x[arm]==k for x in rows) for k in range(1,5)]
    for k in (1,2):
        changes = [int(x["candidate"]<=k)-int(x["baseline"]<=k) for x in rows]
        m = statistics.mean(changes)
        stats[f"top{k}"] = dict(delta=m,lower95=m-1.645*statistics.stdev(changes)/math.sqrt(len(rows))
                                if len(rows)>1 else None)
    stats["gate"] = placement_gate(*({"places":{x["seed"]:x[a] for x in rows}}
                                      for a in ("candidate","baseline")))
    return stats


def evaluate(stage,workers):
    manifest = json.loads((ROOT/"baseline/manifest.json").read_text())
    rev = revision()
    if stage=="holdout":
        screen = json.loads((ROOT/"screen.json").read_text())
        if screen["rev"]!=rev or not screen["passed"]:
            raise ValueError("screen gate")
    seeds = manifest[stage]
    rows = []
    with ProcessPoolExecutor(workers) as executor:
        for r in executor.map(pair,enumerate(seeds)):
            rows.append(r)
            if len(rows)%10==0:
                print(len(rows),summarize(rows),flush=True)
    stats = summarize(rows)
    passed = (stats["top1"]["delta"]>=0 and stats["top2"]["delta"]>=-.02
              if stage=="screen" else stats["gate"])
    report = dict(rev=rev,rules=VERSION,stats=stats,rows=rows,
                  passed=passed and sum(r["decisions"] for r in rows)>0 and revision()==rev)
    (ROOT/f"{stage}.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--stage", choices=("screen","holdout"),default="screen")
    p.add_argument("--workers",type=int,default=5)
    evaluate(**vars(p.parse_args()))
