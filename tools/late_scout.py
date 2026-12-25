"""Audit visual retrieval and changes between a Duchess scout and the annotated battle."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from mt_data import TROOPS
from mt_vision import ScreenReader, _extract_patch_features_batch
from tools.combat_data_v3 import is_sealed_holdout

ROOT = Path(__file__).resolve().parents[1]


def paired(rows):
    for session in sorted({r["session"] for r in rows}):
        if is_sealed_holdout(session):
            raise ValueError("Sealed combat in training set")
        folder = ROOT / "runs/flight_recorder" / session
        frames = {}
        for line in (folder / "telemetry.jsonl").read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            if e.get("event") == "keyframe":
                frames[e["file"]] = e
        for row in rows:
            if row["session"] != session:
                continue
            ev = row["outcome_evidence"]
            battle = frames[ev["frame"]]
            scouts = [s for s in frames.values() if s.get("category") == "scout_enemy_item"
                      and s.get("opponent_slot") == battle.get("next_opponent_slot")
                      and s.get("match_generation") == row["match_generation"]
                      and s.get("round") == row["prev_round"]
                      and 0 < battle["mono_ts"] - s["mono_ts"] < 45]
            scouts.sort(key=lambda s: s["mono_ts"])
            if scouts and scouts[-1]["file"] == ev["scout"]:
                yield row, folder, battle, scouts


def observations(row, battle, scout):
    raw = scout["scouted_board"]
    target = row["battle_enemy_board"]
    common = [k for k,u in raw.items() if u.get("troop_id") in TROOPS
              and target.get(k, {}).get("troop_id") == u["troop_id"]]
    known = {k:u["troop_id"] for k,u in raw.items() if u.get("troop_id") in TROOPS}
    tid = [v["troop_id"] for v in target.values()]
    shifted = any(tid.count(t) == 1 and list(known.values()).count(t) == 1
                  and target.get(k, {}).get("troop_id") != t for k,t in known.items())
    return dict(sample_id=row["sample_id"], session=row["session"], rnd=row["prev_round"],
                age=round(battle["mono_ts"]-scout["mono_ts"], 2), same=len(common),
                upgrade=any(target[k]["stars"] > (raw[k].get("stars") or 4) for k in common),
                downgrade=any(target[k]["stars"] < (raw[k].get("stars") or 1) for k in common),
                moved=shifted, weak=sum((u.get("stars") or 1) < 3 and u.get("troop_id") in TROOPS
                                         for u in raw.values()),
                unknown=sum(not u.get("troop_id") for u in raw.values()))


def fit(rows):
    from mt_late import change_features
    x = np.asarray([change_features(a["age"], a["rnd"], a["weak"], a["unknown"]) for a in rows])
    y = np.asarray([[a["upgrade"], a["moved"]] for a in rows], dtype=float)
    return np.linalg.solve(x.T @ x + np.diag([0,8,8,8,8]), x.T @ y).T.tolist()


def validate(rows):
    from mt_late import change_odds
    scores = []
    for session in sorted({a["session"] for a in rows}):
        weights = fit([a for a in rows if a["session"] != session])
        for a in rows:
            if a["session"] != session:
                continue
            up, move = change_odds(weights, a["age"], a["rnd"], a["weak"], a["unknown"])
            old = 1 - (1-min(.85, a["age"]/35))**min(3, 1+int(a["age"]/15))
            scores.append([(old-a["upgrade"])**2, (up-a["upgrade"])**2,
                           float(a["moved"]), (move-a["moved"])**2])
    return np.mean(scores, axis=0).tolist()


def retrieve(patches, out):
    from mt_late import retrieve_id
    x = _extract_patch_features_batch([p[0] for p in patches])
    ids = np.asarray([p[1] for p in patches])
    sessions = np.asarray([p[2] for p in patches])
    matches = np.asarray([p[3] == p[1] and p[1] is not None for p in patches])
    bank = x[matches], ids[matches], sessions[matches]
    np.savez_compressed(out / "scout.candidate.npz", vectors=bank[0], ids=bank[1].astype(str),
                        sessions=bank[2])
    unseen = correct = guesses = 0
    recovered = []
    for i, (_, target, session, pred, name, key) in enumerate(patches):
        if pred is not None:
            continue
        unseen += 1
        mask = bank[2] != session
        guess = retrieve_id(x[i], *(v[mask] for v in bank))
        if guess:
            guesses += 1
            correct += int(guess == target)
            recovered.append(dict(file=name, key=key, predicted=guess, battle=target))
    return dict(patches=len(x), unknown=unseen, prototypes=int(matches.sum()), recovered=guesses,
                same_as_battle=correct, details=recovered)


def main():
    if os.environ.get("MT_LATE_VISION"):
        raise ValueError("Disable MT_LATE_VISION before building the scout bank")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/late_lab")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data = ROOT / "runs/combat_dataset_v3/verified.jsonl"
    rows = [json.loads(l) for l in data.read_text(encoding="utf-8").splitlines() if l.strip()]
    if any(is_sealed_holdout(r["sample_id"].split("/")[0]) or is_sealed_holdout(r["session"]) for r in rows):
        raise ValueError("Sealed session in training data")
    rows = [r for r in rows if (r.get("outcome_evidence") or {}).get("review") and
            r["outcome_evidence"].get("scout")]
    reader = ScreenReader()
    reader.capture_unit_patches = True
    pairs, patches, refreshes = [], [], []
    for row, folder, battle, scouts in paired(rows):
        last = observations(row, battle, scouts[-1])
        if not row["outcome_evidence"]["ghost"] and last["same"] >= 3:
            pairs.append(last)
            if len(scouts) > 1:
                first = observations(row, battle, scouts[0])
                refreshes.append((first["same"], last["same"]))
        f = folder / scouts[-1]["file"]
        rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        reader.last_unit_patches.clear()
        reader._read_scouting_board_and_traits(rgb)
        for _, pos, patch, stars, pred in reader.last_unit_patches:
            key = f"{pos.row},{pos.col}"
            target = row["battle_enemy_board"].get(key, {})
            if target and target["stars"] == stars:
                patches.append((patch, target["troop_id"], row["session"], pred, str(f.relative_to(ROOT)), key))
    model = fit(pairs)
    report = dict(paired=len(pairs), stronger=sum(r["upgrade"] for r in pairs),
                  weaker=sum(r["downgrade"] for r in pairs), moved=sum(r["moved"] for r in pairs),
                  refresh_n=len(refreshes), refresh_common_before_after=np.mean(refreshes, axis=0).tolist()
                  if refreshes else [], loso_brier=validate(pairs), weights=model, vision=retrieve(patches,args.out))
    (args.out / "scout_pairs.jsonl").write_text("".join(json.dumps(a)+"\n" for a in pairs), encoding="utf-8")
    (args.out / "scout_report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
