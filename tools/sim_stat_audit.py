"""Compare simulator troop stats with an in-game reference table.

The reference lives in assets/troop_stats_reference.json and is filled from in-game troop info
cards (screenshots), one entry per troop; any field may be null / omitted:

    {"knight": {"hp": [1040, 1560, 2340, 3510], "damage": [65, 97, 145, 218],
                "hit_speed": 1.42, "range": 1, "source": "in-game card 2026-12-09"}}

    python -m tools.sim_stat_audit            # table of sim stats + diffs vs reference
    python -m tools.sim_stat_audit --template # write a reference template with all troops

Sim stats per star s (1..4): hp * star_hp_mult**(s-1), damage * star_dmg_mult**(s-1);
DPS = damage / hit_speed.  Diffs above --tol (default 10%) are flagged.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from mt_data import TROOPS  # noqa: E402
from mt_sim_data import TROOP_SIM_SPECS  # noqa: E402

REF_PATH = _REPO_ROOT / "assets" / "troop_stats_reference.json"


def sim_row(tid: str) -> dict[str, object]:
    sp = TROOP_SIM_SPECS[tid]
    hp = [round(sp.hp * sp.star_hp_mult ** s) for s in range(4)]
    dmg = [round(sp.damage * sp.star_dmg_mult ** s) for s in range(4)]
    return {"hp": hp, "damage": dmg, "hit_speed": sp.hit_speed, "range": sp.range, "move_speed": sp.move_speed}


def _pct(a: float, b: float) -> float:
    return (a - b) / b if b else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", action="store_true")
    ap.add_argument("--tol", type=float, default=0.10)
    a = ap.parse_args()
    troops = [t for t in TROOP_SIM_SPECS if t in TROOPS and t != "unknown"]

    if a.template:
        if REF_PATH.exists():
            print(f"{REF_PATH} already exists; not overwriting")
            return
        tpl = {
            t: {"cost": TROOPS[t].cost, "hp": None, "damage": None, "hit_speed": None, "range": None, "source": None}
            for t in troops
        }
        REF_PATH.write_text(json.dumps(tpl, indent=2), encoding="utf-8")
        print(f"template -> {REF_PATH}")
        return

    ref = json.loads(REF_PATH.read_text(encoding="utf-8")) if REF_PATH.is_file() else {}
    flagged = 0
    print(f"{'troop':18s} {'hp 1-4*':26s} {'dmg 1-4*':22s} {'hs':>5s} {'dps1':>5s} {'rng':>3s}  diffs vs reference")
    for t in troops:
        s = sim_row(t)
        dps1 = s["damage"][0] / s["hit_speed"]  # type: ignore[index,operator]
        notes: list[str] = []
        r = ref.get(t) or {}
        for k in ("hp", "damage"):
            rv = r.get(k)
            if isinstance(rv, list):
                for i, (sv, rv_i) in enumerate(zip(s[k], rv)):  # type: ignore[arg-type]
                    if rv_i and abs(_pct(sv, rv_i)) > a.tol:
                        notes.append(f"{k}{i + 1}* {sv} vs {rv_i} ({_pct(sv, rv_i):+.0%})")
        for k in ("hit_speed", "range"):
            rv = r.get(k)
            if rv is not None and s[k] and abs(_pct(float(s[k]), float(rv))) > (a.tol if k == "hit_speed" else 0):  # type: ignore[arg-type]
                notes.append(f"{k} {s[k]} vs {rv}")
        if r.get("damage") and r.get("hit_speed"):
            rdps = r["damage"][0] / r["hit_speed"]
            if abs(_pct(dps1, rdps)) > a.tol:
                notes.append(f"dps1 {dps1:.0f} vs {rdps:.0f} ({_pct(dps1, rdps):+.0%})")
        flagged += bool(notes)
        hp_s = "/".join(str(v) for v in s["hp"])  # type: ignore[union-attr]
        dmg_s = "/".join(str(v) for v in s["damage"])  # type: ignore[union-attr]
        tag = "; ".join(notes) if notes else ("ok" if r else "no reference")
        print(f"{t:18s} {hp_s:26s} {dmg_s:22s} {s['hit_speed']:5.2f} {dps1:5.0f} {s['range']:3d}  {tag}")
    print(f"\n{flagged} troops differ from the reference by more than {a.tol:.0%}; reference entries: {len(ref)}")


if __name__ == "__main__":
    main()
