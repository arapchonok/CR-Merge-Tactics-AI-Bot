"""Save a local, portable audit package without the game videos or runtime environment."""
from pathlib import Path
import hashlib
import json
from zipfile import ZipFile,ZIP_DEFLATED
from tools.dd2_baseline import ROOT,check
from dd2.release import signature


def export():
    project=ROOT.parents[1]
    manifest,_=check()
    report=json.loads((ROOT/"report.json").read_text())
    if report["signature"]!=signature():
        raise ValueError("Validate this revision first")
    files=set()
    for path in manifest["files"]:
        files.add(ROOT/"baseline"/path)
        if not path.startswith("runs/"):
            files.add(project/path)
    files.add(ROOT/"baseline/manifest.json")
    files.add(project/"runs/dd11_audit.json")
    for pattern in ("dd2/*.py","tests/**/*.py","tools/dd2_*.py","native/src/lib.rs",
                    "native/Cargo.*","native/pyproject.toml","assets/dd2*.json","assets/s12*.json",
                    "requirements-dd2.txt","ENGINE2.md"):
        files.update(project.glob(pattern))
    for pattern in ("report.json","dashboard.html","gates.json","tests.json","tests.log","baseline_check.json",
                    "screen.json","trial1/screen.json","holdout.json","vision/*.json","vision/candidate.onnx",
                    "vision/bank.npz","vision/badges.npz","native.json","combat.json","mechanics.json",
                    "knowledge.json","timing_experiment.json","timing_cases.jsonl","combats/verified.jsonl",
                    "combats/report.json","traces/*.json","replay.json","decisions.jsonl","shadow/*/replay.json",
                    "shadow/*/decisions.jsonl","training.json","training_candidate.*","pilot.zip"):
        files.update(ROOT.glob(pattern))
    output=ROOT/"duchess-engine2.zip"
    tmp=output.with_suffix(".tmp")
    hashes={}
    with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=5) as z:
        for path in sorted(files):
            name=path.resolve().relative_to(project).as_posix()
            data=path.read_bytes()
            hashes[name]=hashlib.sha256(data).hexdigest()
            z.writestr(name,data)
        z.writestr("SHA256.json",json.dumps(hashes,indent=2))
    with ZipFile(tmp) as z:
        for name,digest in hashes.items():
            if hashlib.sha256(z.read(name)).hexdigest()!=digest:
                raise ValueError(name)
    tmp.replace(output)
    print(output,len(files),output.stat().st_size)


if __name__=="__main__":
    export()
