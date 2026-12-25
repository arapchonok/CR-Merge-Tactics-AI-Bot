"""Early-round strength of each troop: sim win rate of a 1* (and 2*) copy, paired with a typical
partner, against the real enemy boards of rounds 1-3 from FlightRecorder (labels and scouts).

The brain's shop heuristic rated Royal Ghost / Stab Goblin like Magic Archer in round 1, yet real
round-1 loss rates were Knight 57%, Stab Goblin 45%, Royal Ghost 44% vs Firecracker 15%, Archer 20%.
Unit stats stay the site's; this only measures matchups in the simulator.

    python -m tools.early_strength            # writes assets/early_strength.json
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mt_combat import Side, default_combat_params, fight  # noqa: E402
from mt_data import TROOPS  # noqa: E402
from mt_sim import SimUnit  # noqa: E402
from tools.sim_benchmark import load_rounds  # noqa: E402

OUT = ROOT / "assets" / "early_strength.json"
PARTNERS = ("archer", "knight", "bomber", "stab_goblin", "firecracker", "spear_goblin", "valkyrie", "dart_goblin")
SEEDS = 3


def _pos(tid: str, col: int) -> tuple[int, int]:
    return (3, col) if TROOPS[tid].position_role == "back_carry" else (0, col)


def strength(tid: str, stars: int, enemies: list, prm) -> float:
    wins = []
    for p in PARTNERS:
        a, b = _pos(tid, 2), _pos(p, 3)
        ours = (SimUnit(troop_id=tid, stars=stars, coord=a), SimUnit(troop_id=p, stars=1, coord=b))
        for e in enemies:
            for s in range(SEEDS):
                z = fight(ours, e, seed=s, context=(Side("dagger_duchess"), Side("")), params=prm)
                wins.append(1.0 if z.hp_delta > 0 else 0.5 if z.hp_delta == 0 else 0.0)
    return statistics.mean(wins)


def main() -> int:
    rounds = [r for r in load_rounds() if r.round_number in (1, 2, 3) and not r.impossible]
    enemies = [r.enemy for r in rounds if 2 <= sum(not u.is_building for u in r.enemy) <= 4]
    prm = default_combat_params()
    table = {}
    for tid in sorted(t for t in TROOPS if not TROOPS[t].quest_unlock):
        table[tid] = {str(st): round(strength(tid, st, enemies, prm), 4) for st in (1, 2)}
        print(f"{tid:16s} {TROOPS[tid].cost} 1* {table[tid]['1']:.3f} 2* {table[tid]['2']:.3f}", flush=True)
    OUT.write_text(json.dumps({"enemy_boards": len(enemies), "partners": PARTNERS, "strength": table},
                              indent=1), encoding="utf-8")
    print(f"wrote {OUT} ({len(enemies)} enemy boards)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
