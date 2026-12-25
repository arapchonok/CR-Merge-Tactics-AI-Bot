"""Verify the frozen sources, split and historical fixtures, optionally replay selected seeds."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"runs/dd2"
SNAPSHOT = ROOT/"baseline"


def check():
    manifest = json.loads((SNAPSHOT/"manifest.json").read_text(encoding="utf-8-sig"))
    for name,digest in manifest["files"].items():
        path = (SNAPSHOT/name).resolve()
        if not path.is_relative_to(SNAPSHOT) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Unverified snapshot file {name}")
    history = json.loads((SNAPSHOT/"runs/dd11_history.json").read_text(encoding="utf-8-sig"))
    seeds = [r["seed"] for r in history["pairs"]]
    if (len(seeds),len(manifest["screen"]),len(manifest["holdout"]))!=(1200,200,1200):
        raise ValueError("Unexpected comparison size")
    union = seeds+manifest["screen"]+manifest["holdout"]
    if len(set(union))!=len(union) or history["rules"]!=manifest["rules"]:
        raise ValueError("Scenario overlap or rules mismatch")
    return manifest,history["pairs"]


def run(count):
    manifest,history=check()
    if not 0<=count<=len(history):
        raise ValueError("Expected 0 to 1200 historical fixtures")
    result=dict(files=len(manifest["files"]),rules=manifest["rules"],historical=len(history),
                screen=len(manifest["screen"]),held_out=len(manifest["holdout"]),fixtures=[])
    if count:
        from dd2.league import pair
        # Run the old sources in their own interpreter so module caches cannot leak across versions.
        code=("import sys,json;from tools.duchess import play_pair;"
              "print(json.dumps([play_pair((i,r['seed'],r)) for i,r in enumerate(json.load(sys.stdin))]))")
        raw=subprocess.run([sys.executable,"-B","-c",code],cwd=SNAPSHOT,check=True,
                           input=json.dumps(history[:count]),capture_output=True,text=True)
        for i,row in enumerate(json.loads(raw.stdout)):
            current=pair((i,row["seed"]))
            frozen=row["candidate"]["place"]
            expected=history[i]["candidate"]["place"]
            if (frozen!=expected or current["baseline"]!=frozen or
                any(list(current[k])!=row[k] if k=="rulers" else current[k]!=row[k]
                    for k in ("seed","arena","seat","rulers"))):
                raise ValueError(f"Reference result changed at fixture {i}")
            result["fixtures"].append(dict(seed=row["seed"],historical=expected,
                                      snapshot=frozen,current=current["baseline"],candidate=current["candidate"]))
    (ROOT/"baseline_check.json").write_text(json.dumps(result,indent=2))
    print("Verified",result["files"],"files and",len(result["fixtures"]),"replayed historical games")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--replay",type=int,default=0)
    run(parser.parse_args().replay)
