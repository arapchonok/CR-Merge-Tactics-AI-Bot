"""Simulator-vs-reality calibration report from FlightRecorder sessions.

For every recorded round (``round_outcome`` event) with both our board and an enemy board, run
``mt_sim`` and compare its win probability with the real result (HP lost = round lost).

Use manual labels from battle_start frames. A same-slot peek may be stale.
The verified.jsonl export is self-contained and takes precedence over local labels.

    python -m tools.sim_calibration                 # all sessions
    python -m tools.sim_calibration --rollouts 64 --json runs/sim_calibration/report.json

Label file format (keys: "<session dir name>/<match_generation>/<round>"):
    {"session_rec10/1/4": {"0,2": {"troop_id": "pekka", "stars": 2}, ...}}
Enemy coordinates use the same (row, col) frame as scouted boards.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from mt_data import TROOPS, _normalize_id, is_board_modifier  # noqa: E402
from mt_sim import SimUnit
from mt_combat import fight
from tools.combat_data import result_label
from tools.combat_data import LABELS_PATH, training_rejection, with_battle_label




@dataclass
class Fight:
    key: str
    source: str
    ours: list[SimUnit]
    enemy: list[SimUnit]
    modifier: str | None
    real_win: float
    real_hp_delta: int
    round_number: int
    pred_win: float = 0.0
    pred_hp: float = 0.0
    battle_frames: list[str] = field(default_factory=list)


def _board_units(raw: dict[str, Any], *, with_items: bool) -> tuple[list[SimUnit], int]:
    units: list[SimUnit] = []
    unknown = 0
    for rc_key, info in (raw or {}).items():
        if not isinstance(info, dict) or "," not in str(rc_key):
            continue
        tid = _normalize_id(info.get("troop_id"))
        if not tid:
            unknown += 1
            continue
        bldg = is_board_modifier(tid)
        if not bldg and tid not in TROOPS:
            unknown += 1
            continue
        r_s, c_s = str(rc_key).split(",", 1)
        rc = (max(0, min(3, int(r_s))), max(0, min(4, int(c_s))))
        st = max(1, min(4, int(info.get("stars", 1) or 1)))
        item = _normalize_id(info.get("item_id")) if with_items else ""
        units.append(SimUnit(tid, st, rc, items=(item,) if item else (), is_building=bldg))
    return units, unknown


def load_fights(pattern: str) -> tuple[list[Fight], dict[str, int]]:
    labels: dict[str, Any] = {}
    if LABELS_PATH.is_file():
        from tools.combat_data import read_labels
        labels = read_labels(LABELS_PATH)
    fights: list[Fight] = []
    skipped: dict[str, int] = defaultdict(int)
    seen = set()
    for path_str in sorted(glob.glob(str(_REPO_ROOT / pattern))):
        sess = Path(path_str).parent.name
        frames_by_round: dict[tuple[int, int], list[str]] = defaultdict(list)
        events: list[dict[str, Any]] = []
        for line in Path(path_str).read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            events.append(ev)
            if ev.get("event") == "keyframe" and str(ev.get("category", "")).startswith("battle_"):
                frames_by_round[(int(ev.get("match_generation", 0)), int(ev.get("round", 0)))].append(
                    ev.get("file")
                )
        for ev in events:
            if ev.get("event") != "round_outcome":
                continue
            if ev.get("hp_before") is None or ev.get("hp_after") is None:
                skipped["no_hp"] += 1
                continue
            mg = int(ev.get("match_generation", 0))
            rnd = int(ev.get("prev_round", 0) or 0)
            key = ev.get("sample_id") or f"{sess}/{mg}/{rnd}"
            if not ev.get("battle_enemy_board") and key in labels:
                ev.setdefault("battle_frames", frames_by_round.get((mg, rnd), []))
                ev = with_battle_label(ev, labels[key])
            if sess.endswith(("rec18", "rec19")):
                ev = dict(ev, mixed=True)
            reason = "duplicate" if key in seen else training_rejection(ev)
            if reason:
                skipped[reason] += 1
                continue
            seen.add(key)
            ours, unk_a = _board_units(ev["prev_round_board"], with_items=True)
            enemy, unk_b = _board_units(ev["battle_enemy_board"], with_items=True)
            source = "label"
            if unk_a or unk_b:
                skipped["unknown_units"] += 1
                continue
            if not any(not u.is_building for u in ours) or not any(not u.is_building for u in enemy):
                skipped["empty_board"] += 1
                continue
            hp_d = int(ev["hp_after"]) - int(ev["hp_before"])
            fights.append(
                Fight(
                    key=key,
                    source=source,
                    ours=ours,
                    enemy=enemy,
                    modifier=ev.get("arena_modifier"),
                    real_win=result_label(ev),
                    real_hp_delta=hp_d,
                    round_number=rnd,
                    battle_frames=ev.get("battle_frames", frames_by_round.get((mg, rnd), [])),
                )
            )
    return fights, dict(skipped)


def evaluate(fights: list[Fight], rollouts: int) -> dict[str, Any]:
    for f in fights:
        outcomes = [fight(f.ours, f.enemy, modifier=f.modifier, seed=4242+i)
                    for i in range(max(1, rollouts))]
        f.pred_win = sum(.5 if o.hp_delta == 0 else float(o.win) for o in outcomes)/len(outcomes)
        f.pred_hp = sum(o.hp_delta for o in outcomes)/len(outcomes)

    def _metrics(group: list[Fight]) -> dict[str, Any] | None:
        n = len(group)
        if n == 0:
            return None
        wins = sum(f.real_win for f in group)
        acc = sum((f.pred_win >= 0.5) == (f.real_win >= 0.5) for f in group) / n
        brier = sum((f.pred_win - f.real_win) ** 2 for f in group) / n
        p_mean = wins / n
        brier_base = sum((p_mean - f.real_win) ** 2 for f in group) / n
        eps = 1e-3
        logloss = -sum(
            f.real_win * math.log(max(eps, f.pred_win)) + (1 - f.real_win) * math.log(max(eps, 1 - f.pred_win))
            for f in group
        ) / n
        return {
            "fights": n,
            "real_win_rate": round(p_mean, 3),
            "accuracy": round(acc, 3),
            "majority_baseline": round(max(p_mean, 1 - p_mean), 3),
            "brier": round(brier, 4),
            "brier_constant_baseline": round(brier_base, 4),
            "logloss": round(logloss, 4),
        }

    bins = []
    for lo in (0.0, 0.2, 0.4, 0.6, 0.8):
        g = [f for f in fights if lo <= f.pred_win < lo + 0.2 or (lo == 0.8 and f.pred_win == 1.0)]
        if g:
            bins.append(
                {
                    "pred_range": f"{lo:.1f}-{lo + 0.2:.1f}",
                    "fights": len(g),
                    "mean_pred": round(sum(f.pred_win for f in g) / len(g), 3),
                    "real_win_rate": round(sum(f.real_win for f in g) / len(g), 3),
                }
            )

    # Per-troop residual (real - predicted): positive on our side = sim underrates that troop.
    res_ours: dict[str, list[float]] = defaultdict(list)
    res_enemy: dict[str, list[float]] = defaultdict(list)
    for f in fights:
        r = f.real_win - f.pred_win
        for t in {u.troop_id for u in f.ours if not u.is_building}:
            res_ours[t].append(r)
        for t in {u.troop_id for u in f.enemy if not u.is_building}:
            res_enemy[t].append(-r)
    troop_bias = []
    for t in sorted(set(res_ours) | set(res_enemy)):
        vals = res_ours.get(t, []) + res_enemy.get(t, [])
        if len(vals) < 3:
            continue
        m = sum(vals) / len(vals)
        se = math.sqrt(sum((v - m) ** 2 for v in vals) / max(1, len(vals) - 1) / len(vals))
        troop_bias.append({"troop": t, "fights": len(vals), "underrated_by": round(m, 3), "se": round(se, 3)})
    troop_bias.sort(key=lambda d: -abs(d["underrated_by"]) / max(0.05, d["se"]))

    worst = sorted(fights, key=lambda f: -abs(f.real_win - f.pred_win))[:15]
    return {
        "all": _metrics(fights),
        "by_source": {s: _metrics([f for f in fights if f.source == s]) for s in sorted({f.source for f in fights})},
        "calibration_bins": bins,
        "troop_bias": troop_bias,
        "worst_fights": [
            {
                "key": f.key,
                "source": f.source,
                "real": {1.: "win", .5: "draw", 0.: f"loss {f.real_hp_delta}"}[f.real_win],
                "pred_win": round(f.pred_win, 2),
                "ours": [f"{u.troop_id}{u.stars}@{u.coord[0]},{u.coord[1]}" for u in f.ours],
                "enemy": [f"{u.troop_id}{u.stars}@{u.coord[0]},{u.coord[1]}" for u in f.enemy],
                "battle_frames": f.battle_frames,
            }
            for f in worst
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pattern", default="runs/flight_recorder/*/telemetry.jsonl")
    ap.add_argument("--rollouts", type=int, default=64)
    ap.add_argument("--json", default="runs/sim_calibration/report.json")
    a = ap.parse_args()
    fights, skipped = load_fights(a.pattern)
    report = evaluate(fights, a.rollouts)
    report["skipped"] = skipped
    out = _REPO_ROOT / a.json
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"fights={len(fights)} skipped={skipped}")
    for name, m in [("all", report["all"])] + list(report["by_source"].items()):
        if m:
            print(f"  {name:10s} {m}")
    print("calibration:", report["calibration_bins"])
    print("troop bias (top 8):", report["troop_bias"][:8])
    print(f"-> {out}")


if __name__ == "__main__":
    main()
