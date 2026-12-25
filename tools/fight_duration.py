"""Real fight length from battle keyframes vs the combat simulator.

A battle phase lasts until every pair in the lobby has finished, so the phase timer says nothing
about our own fight. Our fight ends when the top panel marks our slot or our opponent's slot
with LOSE (violet) / WIN (cyan; opponent names are red, ours is cyan): the self slot has the cyan
portrait glow, the current opponent the red one. Keyframes come every ~3 s, so each fight gets
an interval [t_lo, t_hi] (seconds after the battle timer started at 30).

    python -m tools.fight_duration                      # all sessions, cache + report
    python -m tools.fight_duration --set hit_speed_mult=0.8
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CACHE = ROOT / "runs" / "fight_duration" / "real_end.json"
BATTLE_CATS = {"battle", "battle_start", "battle_mid", "orb"}
SLOT_W = 152


def _slot_marks(bgr: np.ndarray) -> list[dict]:
    hsv = cv2.cvtColor(bgr[:120], cv2.COLOR_BGR2HSV)
    out = []
    for s in range(4):
        x = s * SLOT_W
        por = hsv[5:60, x + 5:x + 30]
        sat = (por[..., 1] > 120) & (por[..., 2] > 150)
        glow_self = float(((por[..., 0] >= 85) & (por[..., 0] <= 105) & sat).mean())
        glow_opp = float((((por[..., 0] >= 165) | (por[..., 0] <= 5)) & sat).mean())
        lab = hsv[98:114, x + 20:x + 132]
        lit = (lab[..., 1] > 80) & (lab[..., 2] > 150)
        out.append({
            "self": glow_self > 0.3, "opp": glow_opp > 0.3,
            "violet": int(((lab[..., 0] >= 120) & (lab[..., 0] <= 150) & lit).sum()),
            "cyan": int(((lab[..., 0] >= 80) & (lab[..., 0] <= 100) & lit).sum()),
        })
    return out


def _ended(marks: list[dict]) -> str | None:
    """'loss' / 'win' when our fight is over in this frame, else None."""
    me = next((m for m in marks if m["self"]), None)
    opp = next((m for m in marks if m["opp"]), None)
    if me is not None and me["violet"] > 100:
        return "loss"
    if opp is not None and (opp["violet"] > 100 or opp["cyan"] > 100):
        return "win" if opp["violet"] > 100 else "loss"
    return None


def scan_session(session_dir: Path, reader) -> dict[str, dict]:
    events = [json.loads(line) for line in (session_dir / "telemetry.jsonl").read_text(
        encoding="utf-8", errors="replace").splitlines() if '"keyframe"' in line]
    by_round: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for e in events:
        if e.get("event") == "keyframe" and e.get("category") in BATTLE_CATS:
            by_round[(int(e.get("match_generation") or 0), int(e.get("round") or 0))].append(e)
    out: dict[str, dict] = {}
    for (mg, rnd), frames in sorted(by_round.items()):
        if not any(f["category"] == "battle_start" for f in frames):
            continue
        frames.sort(key=lambda f: f["ts"])
        starts, prev_ts, end = [], None, None
        for f in frames:
            img = cv2.imread(str(session_dir / f["file"]))
            if img is None:
                continue
            obs = reader.read(img)
            if obs.mode.value != "battle":
                continue
            tl = obs.time_left
            res = _ended(_slot_marks(img))
            if res is None and tl is not None and 5 <= tl <= 29:
                starts.append(f["ts"] - (30 - tl))
            if res is not None:
                end = (prev_ts, f["ts"], res)
                break
            prev_ts = f["ts"]
        if end is None or not starts or end[0] is None:
            continue
        t0 = statistics.median(starts)
        out[f"{session_dir.name}/{mg}/{rnd}"] = {
            "t_lo": round(max(0.0, end[0] - t0), 2), "t_hi": round(end[1] - t0, 2), "result": end[2]}
    return out


def load_real(*, refresh: bool = False) -> dict[str, dict]:
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.is_file() else {}
    from mt_vision import ScreenReader
    reader = None
    done = {k.split("/")[0] for k in cache.get("_sessions", [])}
    changed = False
    for tel in sorted(glob.glob(str(ROOT / "runs" / "flight_recorder" / "*" / "telemetry.jsonl"))):
        sdir = Path(tel).parent
        if not (sdir / "frames").is_dir() or (sdir.name in done and not refresh):
            continue
        reader = reader or ScreenReader()
        cache.update(scan_session(sdir, reader))
        cache.setdefault("_sessions", []).append(sdir.name)
        changed = True
    if changed:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return {k: v for k, v in cache.items() if not k.startswith("_")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--set", action="append", default=[], help="combat param override k=v")
    ap.add_argument("--rollouts", type=int, default=16)
    ap.add_argument("--labels-only", action="store_true")
    args = ap.parse_args(argv)

    from mt_combat import Side, default_combat_params, fight, parse_combat_params
    from tools.sim_benchmark import load_rounds

    real = load_real(refresh=args.refresh)
    params = default_combat_params().to_dict()
    for kv in args.set:
        k, v = kv.split("=", 1)
        params[k] = float(v)
    params = parse_combat_params(params)
    rows = []
    for r in load_rounds():
        if r.key not in real or (args.labels_only and r.source != "label") or r.impossible:
            continue
        ctx = (Side(r.rulers[0]), Side(r.rulers[1]))
        res = [fight(r.ours, r.enemy, seed=500 + i, context=ctx, modifier=r.modifier, params=params)
               for i in range(args.rollouts)]
        x = real[r.key]
        rows.append({
            "key": r.key, "source": r.source, "n": len(r.ours) + len(r.enemy),
            "real_lo": x["t_lo"], "real_hi": x["t_hi"], "real_mid": (x["t_lo"] + x["t_hi"]) / 2,
            "sim": statistics.mean(z.elapsed_seconds for z in res), "real_win": r.real_win,
            "sim_p": statistics.mean(1.0 if z.hp_delta > 0 else 0.5 if z.hp_delta == 0 else 0.0 for z in res),
        })
    if not rows:
        print("no rounds")
        return 1
    inside = sum(1 for w in rows if w["real_lo"] <= w["sim"] <= w["real_hi"])
    below = sum(1 for w in rows if w["sim"] < w["real_lo"])
    print(f"fights {len(rows)} (labels {sum(w['source'] == 'label' for w in rows)}) "
          f"real mid {statistics.mean(w['real_mid'] for w in rows):.1f}s "
          f"(lo {statistics.mean(w['real_lo'] for w in rows):.1f} hi {statistics.mean(w['real_hi'] for w in rows):.1f}) "
          f"sim {statistics.mean(w['sim'] for w in rows):.1f}s | sim inside {inside} shorter {below} "
          f"longer {len(rows) - inside - below}")
    by_n: dict[int, list] = defaultdict(list)
    for w in rows:
        by_n[min(12, w["n"] // 2 * 2)].append(w)
    for n in sorted(by_n):
        g = by_n[n]
        print(f"  units {n:2d}-{n + 1:2d}: {len(g):3d} fights real {statistics.mean(w['real_mid'] for w in g):5.1f}s "
              f"sim {statistics.mean(w['sim'] for w in g):5.1f}s ratio "
              f"{statistics.mean(w['real_mid'] for w in g) / max(0.1, statistics.mean(w['sim'] for w in g)):.2f}")
    out = ROOT / "runs" / "fight_duration" / "rows.json"
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
