"""Promotion is local, atomic and fail-closed. No UI, downloads or paid work."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import sys
import subprocess
from pathlib import Path
from dd2.evaluation import ROOT
from dd2.league import revision, summarize
from mt_rules import VERSION

PROJECT = ROOT.parents[1]
SUITES = (
    "tests.e2e.test_e2e_bot_and_match.TestF8StateTrackerTier1",
    "tests.e2e.test_e2e_bot_and_match.TestF8StateTrackerTier2",
    "tests.e2e.test_e2e_bot_and_match.TestF9BotAndCliTier1",
    "tests.e2e.test_e2e_data_and_brain",
    "tests.e2e.test_e2e_v6_and_stockfish.TestF13OnlineStockfishTier1",
    "tests.e2e.test_e2e_v6_and_stockfish.TestCrossFeatureCombinationsTier3.test_T3_05_jump_tile_vision_plus_counter_positioning",
    "tests.e2e.test_e2e_v6_and_stockfish.TestCrossFeatureCombinationsTier3.test_T3_09_last_stand_and_monster_drink_plus_sim_plus_counter_pos",
    "tests.e2e.test_e2e_v6_and_stockfish.TestRealWorldScenariosTier4.test_T4_05_full_deploy_phase_sim_counter_pos_and_belief_under_25ms",
)


def load(name):
    try:
        return json.loads((ROOT/name).read_text(encoding="utf-8-sig"))
    except (OSError,ValueError):
        return {}


def save(name,data):
    ROOT.mkdir(exist_ok=True,parents=True)
    tmp=ROOT/(name+".tmp")
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(ROOT/name)


def signature():
    h=hashlib.sha256(revision().encode())
    for name in ("vision/bank.npz","vision/scout_index.npz","vision/badges.npz","vision/candidate.onnx","vision/model.json","native.json"):
        path=ROOT/name
        h.update(path.read_bytes() if path.exists() else b"absent")
    for pattern in ("dd2/*.py","assets/templates/*.npz","tests/test_dd2*.py","assets/dd2*.json","assets/scouts_*.json",
                    "tools/build_unit_dataset.py","tools/train_selfplay.py","tools/duchess.py",
                    "tools/combat_data.py","tools/sim_calibration.py","runs/dd2/vision/splits.json",
                    "runs/dd2/combats/verified.jsonl","runs/dd2/baseline/manifest.json"):
        for path in sorted(PROJECT.glob(pattern)):
            h.update(path.relative_to(PROJECT).as_posix().encode())
            h.update(path.read_bytes())
    return h.hexdigest()


def validate_pairing(data,seeds,rev,stage):
    rows=data.get("rows",[])
    required=200 if stage=="screen" else 1200
    if (len(rows)!=required or len(seeds)!=required or len(set(seeds))!=required or data.get("rev")!=rev
            or data.get("rules")!=VERSION or not data.get("passed")):
        return False
    from tools.train_selfplay import lobby_rulers, seat_for_game
    from mt_league_env import TRAINING_ARENA_MODIFIERS
    for i,(r,s) in enumerate(zip(rows,seeds)):
        seat=seat_for_game(i)
        rulers=list(lobby_rulers(i))
        rulers[0],rulers[seat]=rulers[seat],rulers[0]
        if (r.get("seed")!=s or r.get("seat")!=seat or r.get("rulers")!=rulers or
                r.get("arena")!=TRAINING_ARENA_MODIFIERS[i%len(TRAINING_ARENA_MODIFIERS)]
                or any(r.get(k) not in (1,2,3,4) for k in ("baseline","candidate"))):
            return False
    if not sum(r.get("decisions",0) for r in rows):
        return False
    stats=summarize(rows)
    return (stats["top1"]["delta"]>=0 and stats["top2"]["delta"]>=-.02
            if stage=="screen" else stats["gate"])


def gates():
    rev=revision()
    sig=signature()
    manifest=load("baseline/manifest.json")
    tests=load("tests.json")
    replay=load("replay.json")
    vision=load("vision/certification.json")
    fights=load("combat.json")
    combat=fights.get("summary",{})
    checks=replay.get("checks",{})
    required={803,804,805,968,969,970,1191,2961,1568,3265,3295}
    same=replay.get("rev")==rev and replay.get("signature")==sig
    dry=[replay]
    for path in sorted((ROOT/"shadow").glob("session_*/replay.json")):
        extra=load(path.relative_to(ROOT))
        if (extra.get("session")==path.parent.name and extra["session"]!=replay.get("session")
                and extra.get("signature")==sig and extra.get("rev")==rev):
            dry.append(extra)
    screen=manifest.get("screen",[])
    holdout=manifest.get("holdout",[])
    return dict(
        regression=tests.get("signature")==sig and tests.get("passed",False) and tests.get("count",0)>=573,
        replay=same and replay.get("frames")==3296 and replay.get("errors")==0 and
               all(checks.get(str(n)) is True for n in required),
        shadow=same and sum(r.get("searches",0) for r in dry)>=500
               and all(r.get("critical")==0 and r.get("errors")==0 for r in dry),
        latency=same and all(0<r.get("mean_read_ms",1000)<=15 and r.get("late")==0 for r in dry),
        vision=vision.get("signature")==sig and vision.get("independent",False)
               and vision.get("precision",0)>=.98 and vision.get("coverage",0)>=.95
               and vision.get("stars",0)>=.98 and vision.get("scouts",0)>=.8,
        combat=fights.get("signature")==sig and combat.get("n",0)>=100
               and len({s.get("id") for s in fights.get("samples",[]) if s.get("id")})==combat["n"]
               and combat.get("accuracy",0)>=.8 and combat.get("brier",1)<combat.get("constant",0),
        screen=validate_pairing(load("screen.json"),screen,rev,"screen"),
        holdout=set(screen).isdisjoint(holdout) and validate_pairing(load("holdout.json"),holdout,rev,"holdout"))


def approved():
    active=load("active.json")
    return active.get("mode")=="candidate" and active.get("signature")==signature() and all(gates().values())


def run_tests():
    ROOT.mkdir(exist_ok=True,parents=True)
    sig=signature()
    modules=["tests."+p.stem for p in sorted((PROJECT/"tests").glob("test_*.py"))]
    path=ROOT/"tests.log"
    with path.open("w",encoding="utf-8") as log:
        proc=subprocess.run([sys.executable,"-B","-m","unittest","-v",*modules,*SUITES],
                            cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT)
    log=path.read_text(errors="replace")
    matches=re.findall(r"^Ran (\d+) tests",log,re.M)
    count=int(matches[-1]) if matches else 0
    save("tests.json",dict(signature=sig,count=count,passed=proc.returncode==0 and sig==signature()
                           and bool(re.search(r"^OK$",log,re.M))))
    print("tests",count,"exit",proc.returncode)


def promote():
    result=gates()
    save("gates.json",result)
    if all(result.values()):
        active=load("active.json")
        if active.get("signature")!=signature():
            save("previous.json",active or dict(mode="off"))
            save("active.json",dict(signature=signature(),mode="candidate"))
    print(result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--tests",action="store_true")
    p.add_argument("--rollback",action="store_true")
    args=p.parse_args()
    if args.rollback:
        save("active.json",dict(mode="off"))
    else:
        if args.tests:
            run_tests()
        promote()
