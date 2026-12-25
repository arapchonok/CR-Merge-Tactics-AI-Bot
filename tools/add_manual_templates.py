"""Append hand-verified sprite crops of one or more troops to the template bank.

``tools.train_unit_templates --write`` appends exemplars for every weakly labelled troop of a dataset.
This tool adds only the crops listed in a JSON file ``{dataset_index: troop_id}`` (checked on a
contact sheet), for troops the bank is missing or misreads: e.g. Barbarian, which Pandora's Bench
and quest rewards put on the board but which had no exemplar and read as Stab Goblin / Spear
Goblin / Giant (recordings).

Before writing it reports, per kind, how the current bank and the extended bank classify every
cleaned weak label of the dataset (other troops must not lose accuracy) and the listed crops
themselves, leaving one scene (session + match) out at a time.

Usage:
    python -m tools.add_manual_templates --dataset runs/unit_dataset_v5/dataset.npz \
        --labels runs/unit_dataset_v5/barbarian_labels.json [--per-class 12] [--write]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mt_vision import DEFAULT_BANK_PATH  # noqa: E402
from tools.train_unit_templates import (  # noqa: E402
    BANK_KEY,
    NOVELTY_SIM,
    RUNTIME_RULES,
    _classify,
    farthest_point_exemplars,
)


def _scene(session: str, frame: str) -> str:
    m = re.search(r"_m(\d+)_", frame)
    return f"{session}#{m.group(1) if m else '0'}"


def exemplars(feats: np.ndarray, idx: np.ndarray, per_class: int, bank_vecs: np.ndarray) -> np.ndarray:
    """Farthest-point exemplars of ``idx`` that are not near-duplicates of each other or the bank."""
    chosen = [idx[j] for j in farthest_point_exemplars(feats[idx], per_class)]
    out: list[np.ndarray] = []
    for i in chosen:
        v = feats[i]
        pool = np.vstack([bank_vecs] + out) if (len(bank_vecs) or out) else np.zeros((0, len(v)))
        if len(pool) and float((pool @ v).max()) >= NOVELTY_SIM:
            continue
        out.append(v[None])
    return np.vstack(out).astype(np.float32) if out else np.zeros((0, feats.shape[1]), np.float32)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--labels", required=True, help="JSON {index: troop_id} of verified crops")
    ap.add_argument("--bank", default=str(DEFAULT_BANK_PATH))
    ap.add_argument("--per-class", type=int, default=12)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)

    ds = np.load(args.dataset)
    feats, kinds, weak = ds["feats"], ds["kinds"].copy(), ds["labels"]
    scenes = np.array([_scene(s, f) for s, f in zip(ds["sessions"], ds["frames"])])
    kinds[kinds == "scout"] = "board"  # scouted crops are read against the board bank
    manual = {int(k): v for k, v in json.loads(Path(args.labels).read_text(encoding="utf-8")).items()}
    m_idx = np.array(sorted(manual), dtype=int)
    m_lab = np.array([manual[i] for i in m_idx])
    with np.load(args.bank) as b:
        bank = {k: b[k] for k in b.files}

    report: dict = {}
    new_bank = dict(bank)
    for kind in ("bench", "board"):
        key = BANK_KEY[kind]
        ids = [str(x) for x in bank[f"{key}_ids"].tolist()]
        vecs = np.asarray(bank[f"{key}_vecs"], np.float32)
        occ = bank.get(f"{kind}_occlusion_vecs")
        rule = RUNTIME_RULES[kind]
        mine = m_idx[kinds[m_idx] == kind]
        if not len(mine):
            continue
        add_ids: list[str] = []
        add_vecs: list[np.ndarray] = []
        for tid in sorted(set(m_lab[kinds[m_idx] == kind].tolist())):
            sel = np.array([i for i in mine if manual[int(i)] == tid])
            ex = exemplars(feats, sel, args.per_class, vecs[[j for j, t in enumerate(ids) if t == tid]])
            add_ids += [tid] * len(ex)
            add_vecs.append(ex)
        ext_ids = ids + add_ids
        ext_vecs = np.vstack([vecs] + add_vecs)
        # Other troops: cleaned weak labels (the bank's own prediction agrees) must stay correct.
        others = np.flatnonzero((kinds == kind) & (weak != "") & ~np.isin(np.arange(len(weak)), m_idx))
        old_p = _classify(feats[others], ids, vecs, rule, occ)
        new_p = _classify(feats[others], ext_ids, ext_vecs, rule, occ)
        changed = Counter((str(weak[i]), o, n) for i, o, n in zip(others, old_p, new_p) if o != n)
        # Listed crops: leave one scene out so a crop never matches its own exemplars.
        hits = Counter()
        for sc in sorted(set(scenes[mine].tolist())):
            test = mine[scenes[mine] == sc]
            train = np.array([i for i in mine if scenes[i] != sc])
            if not len(train):
                hits["no_other_scene"] += len(test)
                continue
            f_ids, f_vecs = list(ids), [vecs]
            for tid in sorted(set(manual[int(i)] for i in train)):
                sel = np.array([i for i in train if manual[int(i)] == tid])
                ex = exemplars(feats, sel, args.per_class, np.zeros((0, feats.shape[1]), np.float32))
                f_ids += [tid] * len(ex)
                f_vecs.append(ex)
            preds = _classify(feats[test], f_ids, np.vstack(f_vecs), rule, occ)
            for i, p in zip(test, preds):
                hits["correct" if p == manual[int(i)] else ("unread" if p == "" else f"as_{p}")] += 1
        report[kind] = {
            "added": dict(Counter(add_ids)),
            "others_n": int(len(others)),
            "others_changed": {f"{t}: {o or '-'} -> {n or '-'}": c for (t, o, n), c in changed.most_common(15)},
            "listed_leave_scene_out": dict(hits),
            "listed_before": dict(Counter(_classify(feats[mine], ids, vecs, rule, occ))),
        }
        new_bank[f"{key}_ids"] = np.array(ext_ids)
        new_bank[f"{key}_vecs"] = ext_vecs.astype(np.float32)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if args.write:
        backup = Path(args.bank).with_name("bank_before_manual_templates.npz")
        if not backup.exists():
            shutil.copy2(args.bank, backup)
        np.savez_compressed(args.bank, **new_bank)
        print(f"wrote {args.bank} (backup {backup.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
