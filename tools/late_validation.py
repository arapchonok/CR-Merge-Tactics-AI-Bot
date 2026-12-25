"""Compare old and extended NNUE on identical unseen sessions, plus a calibrated heuristic."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from contracts import OwnedUnit, HexCoord
from mt_brain import BrainTuningConfig, RoyaleKingBrain
from mt_combat import default_combat_params
from mt_nnue import MergeNNUE, encode_board_features, train_merge_nnue
from tools.combat_data_v3 import is_sealed_holdout
from tools.fit_combat import rows_to_examples, simulate_example
from tools.late_lab import ROOT, OUT, alternatives


def boards(units):
    return {HexCoord(*u.coord): OwnedUnit(u.troop_id, u.stars, u.items[0] if u.items else None)
            for u in units if not u.is_building}


def probability(x):
    return 1/(1+np.exp(-np.clip(x, -35, 35)))


def heuristic_slope(x, y):
    """Fit temperature on the other sessions without a side advantage."""
    z = x / max(float(x.std()), 1e-6)
    slope = 0.
    for _ in range(20):
        p = probability(slope*z)
        slope = max(0., slope - ((p-y) @ z + slope) / (np.sum(z*z*p*(1-p)) + 1.))
    return slope / max(float(x.std()), 1e-6)


def evaluate(rows, *, candidate=None):
    if any(is_sealed_holdout(r["sample_id"].split("/")[0]) for r in rows):
        raise ValueError("Sealed holdout in training data")
    ex = rows_to_examples(rows)
    if len(ex) != len(rows) or any(r.real_win is None for r in ex):
        raise ValueError("Missing or unusable rows")
    session = np.array([r.session for r in ex])
    new = np.array([str(r.get("label_source")).endswith("duchess_late_88.json") for r in rows])
    if len(set(session[~new])) < 2:
        raise ValueError("Need at least two historical training sessions")
    late = np.array([r.prev_round >= 5 for r in ex])
    y = np.array([r.real_win for r in ex], dtype=float)
    a = np.stack([encode_board_features(boards(r.ours), arena_modifier=r.modifier) for r in ex])
    b = np.stack([encode_board_features(boards(r.enemy), arena_modifier=r.modifier) for r in ex])
    brain = RoyaleKingBrain(load_default_nnue=False, tuning=BrainTuningConfig())
    score = np.array([brain.evaluate_board(boards(r.ours), ruler=r.ruler) -
                      brain.evaluate_board(boards(r.enemy), ruler=r.enemy_ruler) for r in ex])
    sim = [simulate_example(r, default_combat_params(), seed_base=711000+16*i, rollouts=16)
           for i,r in enumerate(ex)]
    prob = {"sim_reference": np.array([p.p_win for p in sim])}
    for model in ("constant", "heuristic", "old_nnue", "new_nnue", "hybrid"):
        prob[model] = np.full(len(rows), np.nan)
    for s in sorted(set(session)):
        valid = session == s
        tr = ~valid
        prob["constant"][valid] = y[tr].mean()
        prob["heuristic"][valid] = probability(heuristic_slope(score[tr],y[tr])*score[valid])
        for name, mask in (("old_nnue", tr & ~new), ("new_nnue",tr)):
            model, _ = train_merge_nnue(a[mask], b[mask], y[mask], np.full(mask.sum(), np.nan),
                                        seed=42, epochs=30, prefer_cuda=False)
            diff = model.predict_batch(a[valid])-model.predict_batch(b[valid])
            prob[name][valid] = probability(diff)
            if name == "new_nnue":
                # Runtime blend=1 adds four raw logits to an uncalibrated board score.
                # Fit only the temperature outside the held-out session. This tests static
                # boards; a game also has scouting, shop opportunities and action thresholds.
                hybrid = score + 4.*(model.predict_batch(a) - model.predict_batch(b))
                scale = heuristic_slope(hybrid[tr], y[tr])
                prob["hybrid"][valid] = probability(scale * hybrid[valid])
    result = {}
    for key, use in (("all", np.ones(len(rows),bool)), ("late", late), ("extra", new)):
        if not use.any():
            continue
        result[key] = dict(n=int(use.sum()), sessions=len(set(session[use])))
        for name,p in prob.items():
            if not np.isfinite(p).all():
                raise ValueError("Missing predictions")
            result[key][name] = dict(brier=round(float(np.mean((p[use]-y[use])**2)),5),
                                     accuracy=round(float(np.mean((p[use]>.5)==(y[use]>.5))),5))
    if candidate is not None:
        model, metrics = train_merge_nnue(a, b, y, np.full(len(rows), np.nan),
                                          seed=42, epochs=30, prefer_cuda=False)
        model.save(candidate)
        if MergeNNUE.load(candidate) is None:
            raise ValueError("Could not reload experimental weights")
        result["candidate"] = dict(path=candidate.name, internal_validation=metrics["val_samples"],
                                   backend=metrics["backend"])
    return result, [dict(sample_id=r.sample_id, y=r.real_win, **{k:float(v[i]) for k,v in prob.items()})
                    for i,r in enumerate(ex)]


def movement_check(rows, positions):
    """Can the encoder distinguish lateral options that change simulated win rates?"""
    examples = {ex.sample_id: ex for ex in rows_to_examples(rows)}
    seen = set()
    total = identical = changed = 0
    for pos in positions:
        ex = examples[pos["sample_id"]]
        if ex.sample_id in seen:
            raise ValueError("Repeated sample in position file")
        seen.add(ex.sample_id)
        options = list(alternatives(ex.ours, dict(ex.our_tiles)))
        if [m for m, _ in options] != [o["move"] for o in pos["options"]]:
            raise ValueError("Stale position alternatives")
        base = encode_board_features(boards(ex.ours), arena_modifier=ex.modifier)
        for (_, team), stat in zip(options[1:], pos["options"][1:]):
            total += 1
            x = encode_board_features(boards(team), arena_modifier=ex.modifier)
            if np.array_equal(base, x):
                identical += 1
                changed += int(abs(stat["win"] - pos["options"][0]["win"]) >= .1)
    return dict(boards=len(seen), moves=total, identical_encoding=identical,
                identical_with_simulated_change_ge_10pp=changed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--positions", type=Path, help="Optional positions.jsonl from tools.late_lab")
    args = parser.parse_args()
    data = ROOT / "runs/combat_dataset_v3/verified.jsonl"
    rows = [json.loads(l) for l in data.read_text(encoding="utf-8").splitlines() if l.strip()]
    args.out.mkdir(exist_ok=True, parents=True)
    summary, preds = evaluate(rows, candidate=args.out / "nnue.candidate.npz")
    if args.positions:
        positions = [json.loads(l) for l in args.positions.read_text(encoding="utf-8").splitlines() if l.strip()]
        summary["movement"] = movement_check(rows, positions)
    (args.out / "session_cv.jsonl").write_text("".join(json.dumps(a)+"\n" for a in preds), encoding="utf-8")
    (args.out / "session_cv.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
