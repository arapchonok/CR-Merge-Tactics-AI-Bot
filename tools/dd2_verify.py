"""One local, non-interactive check of the evidence for the frozen strategy."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

from dd2.evaluation import ROOT
from dd2.release import gates,load,signature
from tools.dd2_baseline import check


def assess():
    manifest,_=check()
    sig=signature()
    reports=[load("replay.json")]
    for path in sorted((ROOT/"shadow").glob("*/replay.json")):
        r=load(path.relative_to(ROOT))
        if r.get("signature")==sig:
            reports.append(r)
    totals={k:sum(r[k] for r in reports) for k in ("frames","shadow","searches","critical","late","errors",
                                                  "peeks","complete_before","complete_after","changed")}
    tests=load("tests.json")
    vision=load("vision/certification.json")
    combat=load("combat.json")
    holdout=load("holdout.json")
    from dd2.league import summarize,revision
    if not all(report.get("signature")==sig for report in (tests,vision,combat,*reports)):
        raise ValueError("Mixed versions. Rerun --refresh")
    if len(set(r["session"] for r in reports))!=len(reports):
        raise ValueError("Duplicate recording")
    if (holdout.get("rev")!=revision() or [r["seed"] for r in holdout["rows"]]!=manifest["holdout"]
            or summarize(holdout["rows"])!=holdout["stats"]):
        raise ValueError("The held-out results no longer match the policy")
    verified=load("bundle_check/runs/dd2/training.json")
    pilot=load("training.json")
    if not pilot.get("epochs"):
        raise ValueError("Missing pilot results")
    if verified and verified["epochs"]!=pilot["epochs"]:
        raise ValueError("Training reproduction mismatch")
    with zipfile.ZipFile(ROOT/"pilot.zip") as archive:
        for name in archive.namelist():
            if Path(name).suffix not in {".rs",".py",".json",".jsonl",".toml",".lock",".txt"}:
                raise ValueError("Unexpected pilot archive member")
            if archive.read(name)!=(ROOT.parents[1]/name).read_bytes():
                raise ValueError(f"Stale bundle member {name}")
    current=gates()
    if current!=load("gates.json"):
        raise ValueError("Stale gating report. Rerun dd2.release")
    report=dict(signature=sig,revision=revision(),rules=manifest["rules"],passed=current,tests=tests,
                primary=reports[0],all_replays=totals,recordings=len(reports),
                scouting={k:v for k,v in vision.items() if k!="discrepancies"},
                combat=combat["summary"],native=load("native.json"),screen=load("screen.json")["stats"],
                paired=holdout["stats"],cost_usd=pilot["spend_usd"],pilot_reproduced=bool(verified),
                dashboard_sha256=hashlib.sha256((ROOT/"dashboard.html").read_bytes()).hexdigest())
    (ROOT/"report.json").write_text(json.dumps(report,indent=2))
    print("Recordings",len(reports),totals)
    print("Outstanding", [k for k,v in current.items() if not v])


def run(*args):
    subprocess.run([sys.executable,"-B","-m",*args],check=True,cwd=ROOT.parents[1])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--refresh",action="store_true",help="Rebuild the local replay, tests and calibration reports")
    args=parser.parse_args()
    check()
    if args.refresh:
        run("tools.combat_data","--out","runs/dd2/combats","--labels","assets/dd2_battles.json")
        run("dd2.release","--tests")
        run("dd2.audit")
        run("dd2.certify")
        run("dd2.replay","session_rec20","session_rec14","session_rec15",
            "session_rec16","session_rec17","session_rec18","session_rec19")
        run("dd2.training","--bundle")
    run("dd2.release")
    run("tools.dd2_dashboard")
    assess()
