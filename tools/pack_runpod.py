"""Package a lightweight ``runpod_bundle.zip`` for RunPod training.

Includes:
- Core simulation, brain, league environment, NNUE, and training scripts.
- Development telemetry, v3 verified examples and the active calibration assets.
  Excludes the sealed session and media.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent

CORE_FILES: tuple[str, ...] = (
    "contracts.py",
    "mt_data.py",
    "mt_sim_data.py",
    "mt_sim.py",
    "mt_rules.py",
    "mt_combat.py",
    "mt_search.py",
    "mt_late.py",
    "tools/late_lab.py",
    "tools/ab_late.py",
    "tools/nnue_trace.py",
    "tools/tune_strategy.py",
    "tools/late_validation.py",
    "mt_actions.py",
    "mt_position.py",
    "mt_belief.py",
    "mt_nnue.py",
    "mt_brain.py",
    "mt_league_env.py",
    "tools/train_selfplay.py",
    "tools/calibrate_sim.py",
    "tools/combat_data.py",
    "tools/combat_data_v3.py",
    "tools/fit_combat.py",
    "assets/combat_params_s12.json",
    "assets/forecast_calibration.json",
    "assets/early_strength.json",
    "tools/sim_calibration.py",
    "tools/ab_duchess.py",
    "tools/ab_placement_search.py",
    "assets/troop_stats_reference.json",
    "assets/s12_outcomes.json",
    "tools/duchess.py",
)


V3_DATASET = "runs/combat_dataset_v3/verified.jsonl"


def training_data_files(root: Path) -> tuple[str, ...]:
    """Never ship a holdout export, even if it was accidentally built at the default path."""
    from tools.combat_data_v3 import is_sealed_holdout

    data = root / V3_DATASET
    report_path = data.with_name("report.json")
    if not data.exists() and not report_path.exists():
        return ()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in data.read_text(encoding="utf-8").splitlines() if line.strip()]
    if (report.get("holdout_excluded") is not True or report.get("mode") != "dev_excluding_holdout"
            or report.get("accepted") != len(rows) or not rows
            or len({r.get("sample_id") for r in rows}) != len(rows)
            or any(not r.get("session") or not r.get("sample_id")
                   or is_sealed_holdout(r["session"]) or is_sealed_holdout(r["sample_id"].split("/")[0])
                   for r in rows)):
        raise ValueError("Invalid training split. Rebuild with python -m tools.combat_data_v3")
    return V3_DATASET, report_path.relative_to(root).as_posix()


def build_runpod_bundle(out_path: str | Path | None = None) -> tuple[Path, int, int]:
    dest = Path(out_path) if out_path is not None else (_REPO_ROOT / "runpod_bundle.zip")
    from tools.combat_data_v3 import is_sealed_holdout
    dataset = training_data_files(_REPO_ROOT)
    files_added = 0
    telemetry_added = 0

    for rel in CORE_FILES:
        if not (_REPO_ROOT / rel).is_file():
            raise FileNotFoundError(rel)
    temp = dest.with_suffix(".tmp.zip")
    with zipfile.ZipFile(temp, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in CORE_FILES:
            p = _REPO_ROOT / rel
            if p.is_file():
                zf.write(p, arcname=rel)
                files_added += 1

        # Include any existing learned checkpoints so RunPod can resume/warm-start
        for opt_rel in ("assets/learned_weights.json", "assets/learned_nnue.npz",
                        *dataset):
            p_opt = _REPO_ROOT / opt_rel
            if p_opt.is_file():
                zf.write(p_opt, arcname=opt_rel)
                files_added += 1

        # Include all lightweight JSONL flight recorder logs (skipping .jpg frames)
        fr_root = _REPO_ROOT / "runs" / "flight_recorder"
        if fr_root.is_dir():
            for jsonl in sorted(fr_root.glob("*/telemetry.jsonl")):
                if is_sealed_holdout(jsonl.parent.name):
                    continue
                rel_j = jsonl.relative_to(_REPO_ROOT).as_posix()
                zf.write(jsonl, arcname=rel_j)
                files_added += 1
                telemetry_added += 1

    temp.replace(dest)
    return dest, files_added, telemetry_added


def main() -> int:
    parser = argparse.ArgumentParser(description="Create lightweight runpod_bundle.zip for RunPod training.")
    parser.add_argument("--out", default=str(_REPO_ROOT / "runpod_bundle.zip"), help="Output zip path.")
    args = parser.parse_args()
    dest, total_f, telem_f = build_runpod_bundle(args.out)
    size_kb = dest.stat().st_size / 1024.0
    if not (_REPO_ROOT / V3_DATASET).is_file():
        print("No v3 dataset packed. Run python -m tools.combat_data_v3 to include verified fights.")
    print(
        f"Packed {total_f} files ({telem_f} FlightRecorder telemetry logs) -> "
        f"{dest} ({size_kb:.1f} KB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
