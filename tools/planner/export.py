"""Pack a trained network (tools/planner, Go) and its rules for `mt_planner`.

    python -B tools/planner/export.py runs/planner/net.json [assets/planner_s12.npz]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main(net, out=ROOT / "assets" / "planner_s12.npz", game=ROOT / "runs" / "planner" / "game.json"):
    n = json.loads(Path(net).read_text(encoding="utf8"))
    g = json.loads(Path(game).read_text(encoding="utf8"))
    meta = {k: g[k] for k in ("names", "cost", "traits", "unit", "front", "trait", "front_bonus", "item")}
    np.savez_compressed(out, A=np.array(n["A"], np.float32), B=np.array(n["B"], np.float32),
                        C=np.array(n["C"], np.float32), D=np.float32(n["D"]), meta=json.dumps(meta))
    print(out, Path(out).stat().st_size)


if __name__ == "__main__":
    main(*sys.argv[1:])
