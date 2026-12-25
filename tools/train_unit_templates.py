"""Clean the FlightRecorder unit dataset and extend bench/board troop templates in bank.npz.

Pipeline:
1. Weak labels from the shadow tracker are noisy (phantom buys, swapped identities).  A label is
   kept only when the sample's nearest neighbours from *other matches* agree with it.
2. Exemplars per (kind, troop) are picked by greedy farthest-point sampling so that poses,
   star tiers and backgrounds are covered without bloating the bank.
3. Leave-one-session-out evaluation applies the exact runtime matcher
   (``_best_per_id_grouped`` with the live thresholds) and compares old vs extended banks.

Manual labels may also mark a crop as ``occlusion`` (a unit hidden under a merge/spawn flash or
splash).  Those crops never become troop exemplars; they are written as the negative
``{bench,board}_occlusion_vecs`` sets that ``mt_vision._occlusion_veto`` uses to leave such sprites
unread instead of guessing a troop.

Usage:
    python -m tools.train_unit_templates --evaluate            # report only
    python -m tools.train_unit_templates --write               # back up + write bank.npz
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mt_data import TROOPS  # noqa: E402
from mt_vision import DEFAULT_BANK_PATH, _best_per_id_grouped, _group_bank, _occlusion_veto  # noqa: E402

OCCLUSION_LABEL = "occlusion"
# A troop crop this close to a known occluded crop is itself mostly flash: never an exemplar.
OCCLUSION_EXCLUDE_SIM = 0.85
# A new exemplar this close to an existing one of the same troop adds nothing.
NOVELTY_SIM = 0.90

# Runtime thresholds (mt_vision._read_bench_and_board / _read_scouting_board_and_traits)
RUNTIME_RULES = {
    "bench": dict(threshold=0.68, margin_threshold=0.05),
    "board": dict(threshold=0.60, margin_threshold=0.05),
    "scout": dict(threshold=0.58, margin_threshold=0.05),
}
BANK_KEY = {"bench": "bench_troop", "board": "board_troop", "scout": "board_troop"}


def _match_group(session: str, frame: str) -> str:
    m = re.search(r"_m(\d+)_", frame)
    return f"{session}#{m.group(1) if m else '0'}"


def clean_labels(feats: np.ndarray, labels: np.ndarray, groups: np.ndarray, k: int = 10, rounds: int = 2) -> np.ndarray:
    """Iterated cross-match neighbour agreement; later rounds vote only with samples kept so far."""
    voters = labels != ""
    keep = voters
    for _ in range(rounds):
        keep = _clean_round(feats, labels, groups, voters, k)
        voters = keep
    return keep


def _clean_round(feats: np.ndarray, labels: np.ndarray, groups: np.ndarray, voters: np.ndarray, k: int) -> np.ndarray:
    idx = np.where(labels != "")[0]
    k = min(k, max(0, len(idx) - 1))
    voter_mask = voters[idx]
    keep = np.zeros(len(labels), dtype=bool)
    X = feats[idx]
    lab = labels[idx]
    grp = groups[idx]
    other_count: dict[tuple[str, str], int] = {}
    per_label_groups: dict[str, Counter] = defaultdict(Counter)
    for g, l in zip(grp, lab):
        per_label_groups[l][g] += 1
    for start in range(0, len(idx), 512):
        sims = X[start : start + 512] @ X.T
        for row in range(sims.shape[0]):
            i = start + row
            s = sims[row].copy()
            s[grp == grp[i]] = -1.0  # other matches only
            s[~voter_mask] = -1.0
            top = np.argpartition(-s, k)[:k]
            top = top[s[top] > 0.0]
            votes: Counter = Counter()
            for j in top:
                votes[lab[j]] += float(s[j])
            total = sum(votes.values())
            label_elsewhere = sum(c for g, c in per_label_groups[lab[i]].items() if g != grp[i])
            if label_elsewhere < 3:
                # Rare troop seen in only one match: fall back to same-match neighbours from other frames.
                s2 = sims[row].copy()
                s2[i] = -1.0
                s2[~voter_mask] = -1.0
                top2 = np.argpartition(-s2, k)[:k]
                v2: Counter = Counter()
                for j in top2:
                    if s2[j] > 0:
                        v2[lab[j]] += float(s2[j])
                keep[idx[i]] = bool(v2) and v2.most_common(1)[0][0] == lab[i]
                continue
            if total <= 0:
                continue
            share = votes.get(lab[i], 0.0) / total
            keep[idx[i]] = share >= 0.5 and votes.most_common(1)[0][0] == lab[i]
    return keep


def farthest_point_exemplars(X: np.ndarray, n: int) -> list[int]:
    if len(X) <= n:
        return list(range(len(X)))
    centroid = X.mean(0)
    first = int(np.argmax(X @ centroid))  # most typical sample first
    chosen = [first]
    best_sim = X @ X[first]
    while len(chosen) < n:
        j = int(np.argmin(best_sim))
        chosen.append(j)
        best_sim = np.maximum(best_sim, X @ X[j])
    return chosen


def select_exemplars(
    feats: np.ndarray, labels: np.ndarray, kinds: np.ndarray, mask: np.ndarray, per_class: int
) -> dict[str, tuple[list[str], np.ndarray]]:
    out: dict[str, tuple[list[str], np.ndarray]] = {}
    for kind in ("bench", "board"):
        ids: list[str] = []
        vecs: list[np.ndarray] = []
        km = mask & (kinds == kind) & (labels != OCCLUSION_LABEL)
        occ = np.where(mask & (labels == OCCLUSION_LABEL))[0]
        for tid in sorted(set(labels[km].tolist())):
            sel = np.where(km & (labels == tid))[0]
            if len(occ):
                sel = sel[(feats[sel] @ feats[occ].T).max(1) < OCCLUSION_EXCLUDE_SIM]
            for j in farthest_point_exemplars(feats[sel], per_class):
                ids.append(tid)
                vecs.append(feats[sel[j]])
        out[kind] = (ids, np.stack(vecs).astype(np.float32) if vecs else np.zeros((0, feats.shape[1]), np.float32))
    return out


def select_occlusion(
    feats: np.ndarray, labels: np.ndarray, kinds: np.ndarray, mask: np.ndarray, per_class: int
) -> dict[str, np.ndarray]:
    """Negative exemplars per kind; a kind with too few own crops borrows the other kind's."""
    occ = mask & (labels == OCCLUSION_LABEL)
    out: dict[str, np.ndarray] = {}
    for kind in ("bench", "board"):
        sel = np.where(occ & (kinds == kind))[0]
        if len(sel) < 10:
            sel = np.where(occ)[0]
        vecs = [feats[sel[j]] for j in farthest_point_exemplars(feats[sel], per_class)] if len(sel) else []
        out[kind] = np.stack(vecs).astype(np.float32) if vecs else np.zeros((0, feats.shape[1]), np.float32)
    return out


def _classify(feats: np.ndarray, ids: list[str], vecs: np.ndarray, rule: dict,
              occ_vecs: np.ndarray | None = None) -> list[str]:
    s_ids, s_vecs, uniq, starts = _group_bank(list(ids), vecs)
    if not uniq:
        return [""] * len(feats)
    sims = feats @ s_vecs.T
    occ_sims = feats @ occ_vecs.T if occ_vecs is not None and len(occ_vecs) else np.zeros((len(feats), 0))
    out = []
    for row, occ_row in zip(sims, occ_sims):
        tid, conf = _best_per_id_grouped(row, uniq, starts, fallback_id="unknown", **rule)
        if tid != "unknown" and _occlusion_veto(conf, occ_row, rule["margin_threshold"]):
            tid = "unknown"
        out.append(tid if tid in TROOPS else "")
    return out


def evaluate(ds: dict, keep: np.ndarray, bank: dict, per_class: int) -> dict:
    """Leave-one-session-out: ``old`` is ``bank`` as is; ``new`` adds the fold's exemplars and
    applies the fold's occlusion veto."""
    feats, labels, kinds, sessions = ds["feats"], ds["labels"], ds["kinds"], ds["sessions"]
    orig_kinds = ds["orig_kinds"]
    report: dict = {}
    manual = ds.get("manual", np.zeros(len(labels), dtype=bool))
    # Recompute vetoes from the original bank and clean each training fold in isolation.
    # Otherwise examples in a test session can vote to keep their own neighbours.
    train_labels = labels.copy()
    for kind in ("bench", "board", "scout"):
        mask = (orig_kinds == kind) & (labels != "") & ~manual
        if not mask.any():
            continue
        key = BANK_KEY[kind]
        guesses = np.array(_classify(feats[mask], bank[f"{key}_ids"].tolist(), bank[f"{key}_vecs"],
                                     RUNTIME_RULES[kind]))
        veto = (guesses != "") & (guesses != labels[mask])
        train_labels[np.flatnonzero(mask)[veto]] = ""
    folds = {}
    for sess in sorted(set(sessions[keep].tolist())):
        allowed = sessions != sess
        train_mask = clean_labels(feats, np.where(allowed, train_labels, ""), ds["groups"])
        train_mask[manual] = allowed[manual] & (labels[manual] != "")
        folds[sess] = (select_exemplars(feats, labels, kinds, train_mask, per_class),
                       select_occlusion(feats, labels, kinds, train_mask, per_class))
    for kind in ("bench", "board", "scout"):
        bank_kind = "bench" if kind == "bench" else "board"
        old_ids = [str(x) for x in bank[f"{BANK_KEY[kind]}_ids"].tolist()]
        old_vecs = np.asarray(bank[f"{BANK_KEY[kind]}_vecs"], dtype=np.float32)
        stats = {k: Counter() for k in ("old", "new", "manual_old", "manual_new", "occlusion_old", "occlusion_new")}
        per_troop: dict[str, Counter] = defaultdict(Counter)
        for sess in sorted(set(sessions.tolist())):
            test = keep & (orig_kinds == kind) & (sessions == sess)
            if not test.any():
                continue
            ex = folds[sess][0][bank_kind]
            occ_vecs = folds[sess][1][bank_kind]
            new_ids = old_ids + ex[0]
            new_vecs = np.vstack([old_vecs, ex[1]]) if len(ex[0]) else old_vecs
            for name, (ids, vecs, occ) in (("old", (old_ids, old_vecs, None)), ("new", (new_ids, new_vecs, occ_vecs))):
                preds = _classify(feats[test], ids, vecs, RUNTIME_RULES[kind], occ)
                for p, t, checked in zip(preds, labels[test], manual[test]):
                    if t == OCCLUSION_LABEL:
                        stats["occlusion_" + name]["read_as_troop" if p else "unread"] += 1
                        continue
                    res = "correct" if p == t else ("unknown" if p == "" else "wrong")
                    stats[name][res] += 1
                    if checked:
                        stats["manual_" + name][res] += 1
                    if name == "new":
                        per_troop[str(t)][res] += 1
        report[kind] = {
            name: {k: round(v / max(1, sum(c.values())), 3) for k, v in c.items()} | {"n": sum(c.values())}
            for name, c in stats.items()
        }
        report[kind]["new_per_troop_correct"] = {
            t: round(c["correct"] / max(1, sum(c.values())), 2) for t, c in sorted(per_troop.items())
        }
    return report


def load_dataset(path: Path) -> dict:
    d = np.load(path)
    ds = {k: d[k] for k in d.files}
    ds["groups"] = np.array([_match_group(s, f) for s, f in zip(ds["sessions"], ds["frames"])])
    return ds


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default=str(_REPO_ROOT / "runs/unit_dataset/dataset.npz"))
    ap.add_argument("--bank", default=str(DEFAULT_BANK_PATH))
    ap.add_argument("--per-class", type=int, default=40)
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--prepare", action="store_true",
                    help="Save the cleaned label mask and report beside the dataset without updating the bank")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--extra-labels",
                    help="JSON {index: troop_id|'' } manual overrides (verified scout/unlabelled crops)")
    args = ap.parse_args(argv)

    ds = load_dataset(Path(args.dataset))
    labels = ds["labels"].astype("<U32").copy()
    weak_count = int((labels != "").sum())
    extra_path = Path(args.extra_labels) if args.extra_labels else Path(args.dataset).with_name("manual_labels.json")
    manual_idx: set[int] = set()
    if extra_path.is_file():
        for k, v in json.loads(extra_path.read_text(encoding="utf-8")).items():
            labels[int(k)] = v
            manual_idx.add(int(k))
    ds["labels"] = labels
    ds["manual"] = np.zeros(len(labels), dtype=bool)
    ds["manual"][list(manual_idx)] = True
    # Scouted crops are classified against the board bank at runtime.
    ds["orig_kinds"] = ds["kinds"].copy()
    kinds = ds["kinds"].copy()
    kinds[kinds == "scout"] = "board"
    ds["kinds"] = kinds

    # Veto: the hand-calibrated bank rarely errs (~1% wrong), so a confident different
    # prediction from it marks a systematic tracker mislabel (e.g. PEKKA logged as Bandit).
    preds = ds["preds"]
    vetoed = (labels != "") & (preds != "") & (preds != labels)
    keep = clean_labels(ds["feats"], np.where(vetoed, "", labels), ds["groups"])
    for i in manual_idx:
        keep[i] = labels[i] != ""
    summary = {
        "samples": int(len(labels)),
        "weak_labelled": weak_count,
        "manual_overrides": len(manual_idx),
        "manual_kept": sum(bool(keep[i]) for i in manual_idx),
        "labelled_after_overrides": int((labels != "").sum()),
        "kept_after_cleaning": int(keep.sum()),
        "kept_per_troop": dict(Counter(labels[keep].tolist()).most_common()),
    }
    print(json.dumps(summary, ensure_ascii=False))
    if args.write or args.prepare:
        np.save(Path(args.dataset).with_name("keep_mask.npy"), keep)

    with np.load(args.bank) as b:
        bank = {k: b[k] for k in b.files}
    backup = Path(args.bank).with_name("bank_before_unit_dataset.npz")
    if args.evaluate:
        # Never use the extended bank (which includes the held-out frames) as baseline.
        with np.load(backup if backup.is_file() else args.bank) as source:
            baseline = {k: source[k] for k in source.files}
        summary["evaluation"] = evaluate(ds, keep, baseline, args.per_class)
        print(json.dumps(summary["evaluation"], ensure_ascii=False, indent=1))
    if args.prepare:
        Path(args.dataset).with_name("report.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.write:
        ex = select_exemplars(ds["feats"], labels, kinds, keep, args.per_class)
        occ = select_occlusion(ds["feats"], labels, kinds, keep, args.per_class)
        occ_feats = ds["feats"][keep & (labels == OCCLUSION_LABEL)]
        if not backup.exists():
            shutil.copy2(args.bank, backup)
        snapshot = Path(args.bank).with_name("bank_before_occlusion.npz")
        if not snapshot.exists():
            shutil.copy2(args.bank, snapshot)
        with np.load(backup) as source:
            hand = {k: source[k] for k in source.files}
        # Append to the current bank so earlier exemplars, curated labels, items and traits survive.
        base = bank
        for kind in ("bench", "board"):
            key = BANK_KEY[kind]
            ids = [str(x) for x in base[f"{key}_ids"].tolist()]
            vecs = np.asarray(base[f"{key}_vecs"], np.float32)
            # Purge dataset-derived exemplars that are really flash/splash crops: they make every
            # flashing unit read as their troop.  Hand-calibrated exemplars (the backup prefix) stay.
            n_hand = len(hand[f"{key}_ids"])
            purged = 0
            if len(occ_feats) and np.array_equal(vecs[:n_hand], np.asarray(hand[f"{key}_vecs"], np.float32)):
                bad = (vecs[n_hand:] @ occ_feats.T).max(1) >= OCCLUSION_EXCLUDE_SIM
                keep_rows = np.concatenate([np.ones(n_hand, bool), ~bad])
                purged = int(bad.sum())
                ids = [t for t, k in zip(ids, keep_rows) if k]
                vecs = vecs[keep_rows]
            # Only add exemplars that show something the bank does not cover yet.
            added = 0
            for tid, vec in zip(*ex[kind]):
                same = vecs[[i for i, t in enumerate(ids) if t == tid]]
                if len(same) and float((same @ vec).max()) >= NOVELTY_SIM:
                    continue
                vecs = np.vstack([vecs, vec[None]])
                ids.append(tid)
                added += 1
            base[f"{key}_ids"] = np.array(ids)
            base[f"{key}_vecs"] = vecs.astype(np.float32)
            base[f"{kind}_occlusion_vecs"] = occ[kind]
            print(f"{kind}: {len(ids)} vectors ({added} new, {purged} purged), ids={len(set(ids))}, "
                  f"occlusion={len(occ[kind])}")
        np.savez_compressed(args.bank, **base)
        print(f"wrote {args.bank} (backups {backup.name}, {snapshot.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
