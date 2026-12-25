"""Collect scouted units from recordings, check and fit ``assets/rival_units.npz``.

    python -m tools.train_rival_reader scan [--since session_YYYYMMDD] [--data runs/rival_reads]
    python -m tools.train_rival_reader check        # leave one recording session out
    python -m tools.train_rival_reader write        # fit on everything and save

``scan`` rereads the scout keyframes and writes ``scan.npz`` (crops, shape features, the reader's names).
``labels.json`` beside it maps "session|frame|row,col" to the troop seen on the crop ('' = nothing can be
made out), ``stars.json`` to the stars of its badge. Units without a label are listed and left out: look at
them before adding a name.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mt_rival_reader import (  # noqa: E402
    BADGE_H, BADGE_W, DEFAULT_PATH, MIN_GAP, RivalReader, badge_features, design,
)

SEALED = "session_rec23"
RIDGE = 0.003


def _read_frames(files: list[str]) -> list[tuple]:
    import cv2

    from mt_vision import ScreenReader, _extract_patch_features_batch

    cv2.setNumThreads(1)
    reader = ScreenReader()
    reader.capture_unit_patches = True
    # Keep the older readers' own answers for comparison.
    reader._rival_reader = RivalReader(np.zeros((1, 1), np.float32), [""])
    reader._rival_reader.settle = lambda feats, crops, bank: bank
    out = []
    blank = np.zeros((BADGE_H, BADGE_W, 3), np.uint8)
    for f in files:
        img = cv2.imread(f)
        if img is None:
            continue
        reader.last_unit_patches = []
        reader.read(np.ascontiguousarray(img[:, :, ::-1]))
        caps = [c for c in reader.last_unit_patches if c[0] == "scout"]
        crops = [cv2.resize(c[2], (48, 64)) for c in caps]
        path = Path(f)
        for c, crop, v in zip(caps, crops, _extract_patch_features_batch(crops)):
            badge, stars = reader.last_star_badges[c[1]]
            key = f"{path.parent.parent.name}|{path.name}|{c[1].row},{c[1].col}"
            out.append((key, c[4] or "", path.parent.parent.name, int(stars), crop, v,
                        badge if badge.shape == blank.shape else blank))
    return out


def scan(data: Path, since: str) -> None:
    jobs = []
    for d in sorted(Path("runs/flight_recorder").glob("session_*")):
        if d.name == SEALED or d.name < since:
            continue
        files = sorted(str(f) for f in (d / "frames").glob("*scout_enemy_item*.jpg"))
        jobs += [files[i : i + 60] for i in range(0, len(files), 60)]
    with cf.ProcessPoolExecutor(10) as pool:
        rows = [x for part in pool.map(_read_frames, jobs) for x in part]
    data.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        data / "scan.npz",
        key=np.array([r[0] for r in rows]), name=np.array([r[1] for r in rows]),
        session=np.array([r[2] for r in rows]), stars=np.array([r[3] for r in rows], np.int16),
        badge=np.stack([r[6] for r in rows]), patch=np.stack([r[4] for r in rows]), feat=np.stack([r[5] for r in rows]).astype(np.float32),
    )
    print(f"{len(rows)} rival units, {sum(not r[1] for r in rows)} unread")


class Fit:
    """Ridge regression to one-of-n answers, rarer troops weighted up; sessions can be left out cheaply."""

    def __init__(self, x: np.ndarray, labels: np.ndarray, sessions: np.ndarray) -> None:
        self.ids = sorted(set(labels.tolist()))
        y = np.array([self.ids.index(t) for t in labels])
        w = (1 / np.sqrt(np.bincount(y)[y])).astype(np.float32)
        target = np.eye(len(self.ids), dtype=np.float32)[y]
        self.parts = {}
        for s in sorted(set(sessions.tolist())):
            m = sessions == s
            z = x[m] * w[m, None]
            self.parts[s] = (z.T @ x[m], z.T @ target[m])

    def solve(self, without: str | None = None) -> np.ndarray:
        a = sum(p[0] for s, p in self.parts.items() if s != without)
        b = sum(p[1] for s, p in self.parts.items() if s != without)
        a = a + np.eye(len(a), dtype=np.float32) * RIDGE * np.trace(a) / len(a)
        return np.linalg.solve(a, b).astype(np.float32)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("scan", "check", "write"))
    ap.add_argument("--data", type=Path, default=Path("runs/rival_reads"))
    ap.add_argument("--since", default="session_")
    args = ap.parse_args(argv)
    if args.what == "scan":
        scan(args.data, args.since)
        return 0
    d = np.load(args.data / "scan.npz")
    known = json.loads((args.data / "labels.json").read_text(encoding="utf8"))
    keep = np.array([k in known for k in d["key"]])
    print(f"{keep.sum()} labelled units, {(~keep).sum()} without a label left out")
    labels = np.array([known[k] for k in d["key"][keep]])
    bank, sessions = d["name"][keep], d["session"][keep]
    x = design(d["feat"][keep], list(d["patch"][keep]))
    fit = Fit(x, labels, sessions)
    ids = np.array(fit.ids)
    known_stars = json.loads((args.data / "stars.json").read_text(encoding="utf8"))
    has = np.array([k in known_stars for k in d["key"]]) & d["badge"].any(axis=(1, 2, 3))
    stars = np.array([known_stars[k] for k in d["key"][has]])
    badges, star_sessions = badge_features(list(d["badge"][has])), d["session"][has]
    star_fit = Fit(badges, stars, star_sessions)
    assert star_fit.ids == [1, 2, 3, 4]
    if args.what == "check":
        final = np.empty(len(labels), dtype=labels.dtype)
        for s in fit.parts:
            m = sessions == s
            score = x[m] @ fit.solve(without=s)
            order = np.argsort(-score, axis=1)
            rows = np.arange(m.sum())
            sure = score[rows, order[:, 0]] - score[rows, order[:, 1]] >= MIN_GAP
            final[m] = np.where(sure, ids[order[:, 0]], bank[m])
        for title, got in (("template bank", bank), ("bank + rival reader", final)):
            seen = labels != ""
            print(f"{title}: right {(got == labels)[seen].mean():.2%}, wrong {((got != labels) & (got != ''))[seen].sum()}, "
                  f"unread {(got == '')[seen].sum()} of {seen.sum()}; named though hidden {(got[~seen] != '').sum()} of {(~seen).sum()}")
        read = np.empty(len(stars), int)
        for s in star_fit.parts:
            m = star_sessions == s
            read[m] = (badges[m] @ star_fit.solve(without=s)).argmax(axis=1) + 1
        for title, got in (("colour rules", d["stars"][has]), ("star reader", read)):
            print(f"{title}: wrong stars {(got != stars).sum()} of {len(stars)}; "
                  f"4-star units read as fewer {((got != 4) & (stars == 4)).sum()} of {(stars == 4).sum()}")
        return 0
    weights = fit.solve()
    if DEFAULT_PATH.exists():
        shutil.copy2(DEFAULT_PATH, args.data / "rival_units_before.npz")
    np.savez_compressed(DEFAULT_PATH, weights=weights, ids=ids, star_weights=star_fit.solve())
    print(f"wrote {DEFAULT_PATH}: {weights.shape[1]} names from {len(labels)} crops")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
