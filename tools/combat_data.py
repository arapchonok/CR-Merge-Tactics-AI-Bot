"""Rebuild combat examples from local recordings without editing the original logs.

python -m tools.combat_data
Only build() needs OpenCV. The trainer imports the validation rules on RunPod.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from mt_data import TROOPS, is_board_modifier

ROOT = Path(__file__).resolve().parents[1]


LABELS_PATH = ROOT / "runs/sim_calibration/enemy_labels.json"


def assisted_matches(events, session):
    """Include interrupted commands and legacy sessions known to have manual input."""
    return {(e.get("session", session), e.get("match_generation")) for e in events
            if (e.get("manual") or e.get("mixed") or e.get("status") == "interrupted"
                or str(e.get("session", session)).endswith(("rec18", "rec19")))}


def recorded_place(session_dir, event, frames):
    """Resolve missing placements from local result frames, never from Play Again alone."""
    if event.get("place") in (1, 2, 3, 4):
        return event["place"], None
    import cv2
    from mt_results import read_post_match_place

    root = session_dir.resolve()
    for frame in frames:
        if frame.get("category") != "post_match":
            continue
        path = (root / frame["file"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            continue
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        place = read_post_match_place(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if place and not (event.get("placement_signal") == "leave_3rd_4th" and place <= 2):
            return place, frame["file"]
    return None, None


def read_labels(path=LABELS_PATH):
    labels = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    evidence = ROOT / "assets/s12_outcomes.json"
    if evidence.is_file():
        for key, row in json.loads(evidence.read_text(encoding="utf-8")).items():
            if key in labels and labels[key].get("frame") == row.get("frame") and row.get("after"):
                labels[key].setdefault("outcome", row["outcome"])
                labels[key]["evidence"] = row
    return labels


def rejection(ev: dict) -> str | None:
    """Check a peek for review. Even a matching slot can be stale by battle start."""
    target = ev.get("next_opponent_slot")
    if type(target) is not int or target not in range(4):
        return "unverified_opponent"
    if ev.get("scouted_opponent_slot") != target or ev.get("scouted_is_next_opponent") is not True:
        return "wrong_opponent" if ev.get("scouted_enemy_board") else "no_enemy_board"
    return _validate_round(ev, "scouted_enemy_board")


def result_label(ev: dict) -> float | None:
    if ev.get("hp_after") is None or ev.get("hp_before") is None:
        return None
    if ev["hp_after"] < ev["hp_before"]:
        return 0. if ev.get("outcome") not in ("win", "draw") else None
    if ev["hp_after"] != ev["hp_before"]:
        return None
    return {"draw": .5, "win": 1.}.get(ev.get("outcome"))


def training_rejection(ev: dict) -> str | None:
    """A frame-labelled army replaces, and never inherits units from, a peek."""
    if not ev.get("battle_enemy_board"):
        return rejection(ev) or "scout_only"
    frame = ev.get("battle_frame")
    if not frame or frame not in (ev.get("battle_frames") or []):
        return "missing_battle_frame"
    reason = _validate_round(ev, "battle_enemy_board")
    if reason:
        return reason
    if ev.get("manual") or ev.get("mixed"):
        return "manual_control"
    if ev.get("rules_version"):
        from mt_rules import VERSION
        if ev["rules_version"] != VERSION:
            return "rules_mismatch"
    return None if result_label(ev) is not None else "unknown_result"


def with_battle_label(ev: dict, label: dict) -> dict:
    """Bind the manual annotation to this round's recorded frame, preserving raw OCR."""
    frames = ev.get("battle_frames") or []
    frame = label.get("frame") or (frames[0] if len(frames) == 1 else None)
    if not frame or frame not in frames:
        return ev
    board = {cell: dict(unit) for cell, unit in (ev.get("prev_round_board") or {}).items()}
    for cell, item in label.get("our_items", {}).items():
        if cell not in board:
            return ev
        board[cell]["item_id"] = item
    return dict(ev, outcome=label.get("outcome", ev.get("outcome")), outcome_evidence=label.get("evidence"),
                enemy_ruler=label.get("enemy_ruler",ev.get("enemy_ruler")), battle_frame=frame, battle_enemy_board=label.get("board", label),
                recorded_own_board=ev.get("prev_round_board"), prev_round_board=board)


def check_evidence(directory, row):
    evidence = row.get("outcome_evidence") or {}
    if "sha256" not in evidence:
        return  # Historical labels predate per-frame hashes.
    hashes = evidence["sha256"]
    if set(hashes) != {row["battle_frame"], evidence.get("after")} or len(hashes) != 2:
        raise ValueError(f"Missing frame evidence for {row['sample_id']}")
    for name, digest in hashes.items():
        path = (directory/name).resolve()
        if (not path.is_relative_to(directory.resolve())
                or hashlib.sha256(path.read_bytes()).hexdigest() != digest):
            raise ValueError(f"Frame changed for {row['sample_id']}")
    if any(row[key] != evidence[key] for key in ("hp_before", "hp_after")):
        raise ValueError(f"HP changed for {row['sample_id']}")
    if row["outcome"] == "win" and not (
        row["hp_after"] == row["hp_before"]
        and evidence["enemy_slot_before"] == row.get("next_opponent_slot")
        and evidence["enemy_hp_after"] < evidence["enemy_hp_before"]
    ):
        raise ValueError(f"Unverified win for {row['sample_id']}")


def _validate_round(ev: dict, enemy_key: str) -> str | None:
    rnd = ev.get("prev_round")
    if type(rnd) is not int or rnd < 1 or ev.get("round") != rnd + 1:
        return "round_gap"
    before, after = ev.get("hp_before"), ev.get("hp_after")
    if type(before) is not int or type(after) is not int or not 0 <= after <= before or before == 0:
        return "invalid_hp"
    for key in ("prev_round_board", enemy_key):
        board = ev.get(key)
        if not isinstance(board, dict) or not board:
            return "empty_board"
        real = 0
        for cell, unit in board.items():
            if not isinstance(unit, dict) or not isinstance(cell, str) or not re.fullmatch(r"[0-3],[0-4]", cell):
                return "invalid_cell"
            tid = unit.get("troop_id")
            if not isinstance(tid, str) or not tid or (tid not in TROOPS and not is_board_modifier(tid)):
                return "unknown_unit"
            if type(unit.get("stars")) is not int or unit["stars"] not in range(1, 5):
                return "unknown_stars"
            real += int(tid in TROOPS)
        if not real:
            return "empty_board"
    return None


def recover_scout(ev: dict, scouts: list[dict], read_board) -> dict:
    """A secondary peek can overwrite the correct one in legacy telemetry."""
    target = ev.get("next_opponent_slot")
    if target is None or rejection(ev) is None:
        return ev
    for frame in reversed(scouts):
        if frame.get("opponent_slot") != target:
            continue
        old = frame.get("scouted_board") or {}
        board = read_board(frame)
        # A re-read must not drop an occupied cell, invent another or change known labels.
        if not board or set(old) != set(board):
            continue
        if any((u.get("troop_id") and u["troop_id"] != board[c]["troop_id"])
               or (u.get("stars") and u["stars"] != board[c]["stars"]) for c, u in old.items()):
            continue
        candidate = dict(ev, scouted_enemy_board=board, scouted_opponent_slot=target,
                         scouted_is_next_opponent=True, recovered_from=frame["file"])
        if rejection(candidate) is None:
            return candidate
    return ev


def build(root: Path, out: Path, labels_path: Path = LABELS_PATH) -> dict:
    import cv2
    from mt_vision import ScreenReader

    reader = ScreenReader()
    labels = read_labels(labels_path)
    accepted, scouted, review, matches = [], [], [], []
    reasons = Counter()
    seen = set()
    for log in sorted(root.glob("*/telemetry.jsonl")):
        reader.reset_match_cache()
        session = log.parent.name
        events = []
        frames = defaultdict(list)
        results = {}
        for line in log.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                reasons["malformed_line"] += 1
                continue
            events.append(e)
            if e.get("event") == "keyframe":
                frames[e.get("match_generation"), e.get("round")].append(e)

        def image(frame):
            path = (log.parent / frame["file"]).resolve()
            if not path.is_relative_to(log.parent.resolve()) or not path.is_file():
                return None
            bgr = cv2.imread(str(path))
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else None

        def read_board(frame):
            rgb = image(frame)
            if rgb is None:
                return {}
            obs = reader.read(rgb)
            return {f"{h.row},{h.col}": dict(troop_id=u.troop_id, stars=u.stars, has_item=u.has_item)
                    for h, u in obs.scouted_board_slots.items() if u.occupied}

        assisted = assisted_matches(events, session)
        for e in events:
            gen = e.get("match_generation")
            if e.get("event") == "match_end" and e.get("placement_signal") != "play_again_after_leave":
                match = results.setdefault(gen, dict(e, session=session, mixed=(session, gen) in assisted))
                place, source = recorded_place(log.parent, match, frames[gen, e.get("round")])
                if source:
                    match.update(place=place, place_source=source)
            if e.get("event") != "round_outcome":
                continue
            rnd = e.get("prev_round")
            key = f"{session}/{gen}/{rnd}"
            group = frames[gen, rnd]
            row = dict(e, session=session, sample_id=key,
                       mixed=(session, gen) in assisted,
                       battle_frames=[f["file"] for f in group if f.get("category") == "battle_start"])
            scouts = [f for f in group if f.get("category") == "scout_enemy_item"]
            row = recover_scout(row, scouts, read_board)
            if key not in seen and rejection(row) is None:
                scouted.append(row)
            if key in labels:
                labelled = with_battle_label(row, labels[key])
                if labelled.get("battle_frame") and image({"file": labelled["battle_frame"]}) is not None:
                    check_evidence(log.parent, labelled)
                    row = labelled
            reason = "duplicate" if key in seen else training_rejection(row)
            if reason:
                reasons[reason] += 1
                review.append(dict(row, rejection=reason))
            else:
                accepted.append(row)
                seen.add(key)
        matches.extend(results.values())
    report = dict(accepted=len(accepted), matched_scouts=len(scouted),
                  recovered_scouts=sum("recovered_from" in x for x in scouted),
                  review=len(review), reasons=dict(reasons), matches=len(matches),
                  exact_places=sum(m.get("place") is not None for m in matches),
                  accepted_by_session=dict(Counter(x["session"] for x in accepted)),
                  accepted_by_ruler=dict(Counter(x.get("ruler") for x in accepted)),
                  hp_loss=sum(x["hp_after"] < x["hp_before"] for x in accepted))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("verified", accepted), ("scouted", scouted), ("review", review), ("matches", matches)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                           encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT / "runs/flight_recorder")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/combat_dataset")
    ap.add_argument("--labels", type=Path, default=LABELS_PATH)
    args = ap.parse_args()
    if not any(args.root.glob("*/telemetry.jsonl")):
        ap.error("No telemetry logs found")
    print(json.dumps(build(args.root, args.out, args.labels), indent=2))
