"""Build a labelled unit-sprite dataset from FlightRecorder sessions.

Every keyframe is re-read with ``ScreenReader(capture_unit_patches=True)`` so the crops are
exactly the patches the live bot classifies.  Own bench/board crops get weak labels from the
shadow tracker state logged in ``telemetry.jsonl`` around the keyframe; a label is kept only
when the tracker held the same troop at that slot/hex both before and after the frame, which
filters out moves, sells and buys that happened in between.  Scouted enemy crops are stored
unlabelled (``label=""``) for later manual / clustering review.

Usage:
    python -m tools.build_unit_dataset --out runs/unit_dataset/dataset.npz
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from contracts import HexCoord  # noqa: E402
from mt_data import TROOPS, is_board_modifier  # noqa: E402
from mt_vision import ScreenReader, _extract_patch_features_batch  # noqa: E402

PATCH_H, PATCH_W = 64, 48


def _norm_patch(patch: np.ndarray) -> np.ndarray:
    if patch.size == 0:
        return np.zeros((PATCH_H, PATCH_W, 3), dtype=np.uint8)
    return cv2.resize(patch, (PATCH_W, PATCH_H), interpolation=cv2.INTER_AREA)


def _slot_key(kind: str, key: object) -> str:
    if isinstance(key, HexCoord):
        return f"{key.row},{key.col}"
    return str(key)


def _tracker_label(ev: dict, kind: str, key: str) -> str | None:
    if kind == "board":
        info = (ev.get("board") or {}).get(key)
        return None if info is None else info.get("troop_id")
    if kind == "bench":
        for item in ev.get("bench") or []:
            if str(item.get("slot")) == key:
                return item.get("troop_id")
    return None


def _valid_label(tid: str | None) -> bool:
    return bool(tid) and (tid in TROOPS or is_board_modifier(tid))


def build(session_glob: str, out_path: Path, max_gap_s: float = 4.0, *, extended=False) -> dict:
    reader = ScreenReader()
    reader.capture_unit_patches = True

    patches: list[np.ndarray] = []
    labels: list[str] = []
    kinds: list[str] = []
    stars: list[int] = []
    sessions: list[str] = []
    frames: list[str] = []
    keys: list[str] = []
    preds: list[str] = []
    feats: list[np.ndarray] = []
    items, frame_counts = [], {}

    for sess_dir in sorted(glob.glob(session_glob)):
        tel = os.path.join(sess_dir, "telemetry.jsonl")
        if not os.path.isfile(tel):
            continue
        reader.reset_match_cache()
        with open(tel, encoding="utf-8") as stream:
            events = [json.loads(l) for l in stream if l.strip()]
        state_events = [e for e in events if e.get("event") in ("action", "round_start")]
        keyframes = [e for e in events if e.get("event") == "keyframe" and e.get("file")]
        sess_name = os.path.basename(sess_dir.rstrip("/\\"))
        frame_counts[sess_name] = 0
        for kf in keyframes:
            img_path = os.path.join(sess_dir, kf["file"])
            bgr = cv2.imread(img_path)
            if bgr is None:
                continue
            rgb = np.ascontiguousarray(bgr[:, :, ::-1])
            obs = reader.read(rgb)
            frame_counts[sess_name] += 1
            caps = list(reader.last_unit_patches)
            if extended and obs.mode.value == "deploy" and rgb.shape[:2] == (1094, 608):
                if not (obs.quest_options or obs.unit_popup_open or obs.damage_panel_open):
                    empty = [i for i, u in enumerate(obs.bench_slots) if not u.occupied]
                    if empty:
                        i = empty[frame_counts[sess_name] % len(empty)]
                        caps.append(("empty", i, reader._slice(rgb, reader._r_bench_sprites[i]), 0, "empty"))
                    ports = reader._r_shop_min_portraits if reader._last_shop_has_mini else reader._r_shop_portraits
                    for o in obs.shop:
                        if o.troop_id in TROOPS:
                            caps.append(("shop", o.slot, reader._slice(rgb, ports[o.slot]), 0, o.troop_id))
            if not caps:
                continue
            gen = kf.get("match_generation")
            ts = float(kf["mono_ts"])
            same_gen = [e for e in state_events if e.get("match_generation") == gen and e.get("round") == kf.get("round")]
            before = [e for e in same_gen if float(e["mono_ts"]) < ts - 1e-3]
            after = [e for e in same_gen if float(e["mono_ts"]) >= ts - 1e-3]
            ev_b = before[-1] if before and ts - float(before[-1]["mono_ts"]) <= max_gap_s else None
            ev_a = after[0] if after and float(after[0]["mono_ts"]) - ts <= max_gap_s else None
            cap_feats = _extract_patch_features_batch([c[2] for c in caps])
            for (kind, key, patch, st, pred), feat in zip(caps, cap_feats):
                k = _slot_key(kind, key)
                label = ""
                if kind in ("board", "bench") and ev_b is not None and ev_a is not None:
                    lb = _tracker_label(ev_b, kind, k)
                    la = _tracker_label(ev_a, kind, k)
                    if _valid_label(lb) and lb == la:
                        label = str(lb)
                if extended:
                    slot = (obs.bench_slots[key] if kind == "bench" else
                            obs.board_slots.get(key) if kind == "board" else
                            obs.scouted_board_slots.get(key) if kind == "scout" else None)
                    item = (slot.item_id or ("present" if slot.has_item else "none")) if slot else ""
                    if kind in ("empty", "shop"):
                        label = pred
                    if label and slot and slot.has_item and ev_b and ev_a:
                        def badge(e):
                            u = ((e.get("board") or {}).get(k) if kind == "board" else
                                 next((x for x in e.get("bench", []) if str(x["slot"]) == k), None))
                            return (u or {}).get("item_id")
                        known = badge(ev_b)
                        if known and known == badge(ev_a):
                            item = known
                    items.append(item)
                patches.append(_norm_patch(patch))
                labels.append(label)
                kinds.append(kind)
                stars.append(int(st) if st is not None else 0)
                sessions.append(sess_name)
                frames.append(kf["file"])
                keys.append(k)
                preds.append(pred or "")
                feats.append(feat)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        **({"items":np.array(items)} if extended else {}),
        patches=np.stack(patches) if patches else np.zeros((0, PATCH_H, PATCH_W, 3), np.uint8),
        labels=np.array(labels),
        kinds=np.array(kinds),
        stars=np.array(stars, dtype=np.int16),
        sessions=np.array(sessions),
        frames=np.array(frames),
        keys=np.array(keys),
        preds=np.array(preds),
        feats=np.stack(feats).astype(np.float32) if feats else np.zeros((0, 1280), np.float32),
    )
    labelled = sum(1 for l in labels if l)
    if extended:
        out_path.with_name("frames.json").write_text(json.dumps(frame_counts, indent=2))
    return {"samples": len(labels), "labelled": labelled, "out": str(out_path)}


def remap_manual_labels(source: Path, target: Path) -> int:
    """Never use positional labels from an older extraction on different crops."""
    old_labels = json.loads(source.with_name("manual_labels.json").read_text(encoding="utf-8"))

    def identities(path: Path):
        with np.load(path) as ds:
            return [(s, f, k, cell, patch.tobytes()) for s, f, k, cell, patch in
                    zip(ds["sessions"], ds["frames"], ds["kinds"], ds["keys"], ds["patches"])]

    if source.resolve() == target.resolve():
        raise ValueError("Use a separate directory for the new dataset")
    old = identities(source)
    lookup = {old[int(idx)]: label for idx, label in old_labels.items()}
    new = {str(i): lookup[key] for i, key in enumerate(identities(target)) if key in lookup}
    target.with_name("manual_labels.json").write_text(json.dumps(new, indent=2), encoding="utf-8")
    return len(new)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sessions", default=str(_REPO_ROOT / "runs/flight_recorder/session_*"))
    ap.add_argument("--out", default=str(_REPO_ROOT / "runs/unit_dataset/dataset.npz"))
    ap.add_argument("--labels-from", type=Path, help="Older dataset.npz with adjacent manual_labels.json")
    ap.add_argument("--extended", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if args.labels_from and args.labels_from.resolve().parent == out.resolve().parent:
        ap.error("Use a new output directory to preserve the original annotations")
    if out.with_name("manual_labels.json").exists() and not args.labels_from:
        ap.error("Existing positional labels need --labels-from and a new output directory")
    result = build(args.sessions, out, extended=args.extended)
    if args.labels_from:
        result["manual_overrides"] = remap_manual_labels(args.labels_from, out)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
