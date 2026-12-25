"""Additive Dec 13 visual audit, development only. No holdout or simulator reads.

    python -B -m tools.replay_manifest_v2              # deterministic, read only
    python -B -m tools.replay_manifest_v2 --out NEW_DIR

dev.delta.jsonl contains only new or superseding, full HP transitions. Append
to v1 dev.verified, never blindly append to the old 27. Terminals use direct
HUD evidence and deliberately have a different event schema: no invented
following round, damage, after HP or outcome inferred from placement.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from mt_data import ITEMS, TROOPS, is_board_modifier
from tools import replay_manifest as rm


BASE = rm.ROOT / "runs/flight_recorder" / rm.DEV
V1 = rm.ROOT / "runs/dd2/replay_v1"
LABELS = rm.ROOT / "tools/replay_labels_v2.json"
IDENTITY = "blue_owner_red_target_portrait_continuity"

# Some digits were hidden by Start! or shield effects. Preserve the actual
# corroborating frame; these are not exact single-image OCR targets.
CELL_SUPPORT = {
    "4/3": {"0,3": 1586},
    "7/3": {"0,2": 2694},
    "7/4": {"0,1": 2765, "0,2": 2765, "0,3": 2765},
    "7/6": {"0,1": 2884, "0,2": 2884, "0,3": 2884},
    "8/3": {"0,2": 3056},
    "9/2": {"0,2": 3235},
    "11/3": {"0,1": 3949, "0,3": 3949},
    "12/3": {"0,2": 4359},
}


def unique(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate annotation field {k}")
        out[k] = v
    return out


def checks(test, message):
    if not test:
        raise ValueError(message)


def validate_raw(row, raw, review):
    key = row["sample_id"]
    checks(key.startswith(rm.DEV + "/") and not row["assisted"] and not row["issues"]
           and row["rules_version"] == rm.VERSION, f"Ineligible sample: {key}")
    digest = rm.digest(rm.canonical({k: v for k, v in raw.items() if k != "_line"}))
    checks(review["record_sha256"] == digest, f"Combat record drift: {key}")
    checks(review["frame"] == row["battle_start"]["file"], f"Start drift: {key}")


def validate_support(base, row, review, frames):
    key = row["sample_id"]
    _, g, r = key.split("/")
    b = row["battle_start"]["line"]
    target = row["snapshot"]["next_opponent_slot"]
    kinds = []
    hashes = set(review["evidence"]["sha256"].values())
    for source in review["support"]:
        f = frames.get(source["file"])
        checks(f and rm.frame_ref(base, f, int(g), int(r)) == source
               and source["sha256"] not in hashes, f"Support drift: {key}")
        hashes.add(source["sha256"])
        if f["category"] == "scout_enemy_item":
            checks(row["start_line"] < f["_line"] < b and target == f["opponent_slot"],
                   f"Wrong scout: {key}")
            kinds.append("scout")
        else:
            checks(f["category"] in {"battle", "battle_mid", "orb", "act_collect_orb"}
                   and b < f["_line"] < row["result_line"], f"Not in this battle: {key}")
            kinds.append("battle")
    checks({"scout", "battle"} <= set(kinds), f"Insufficient visual evidence: {key}")


def boards(row, review):
    """Check both complete cell maps; levels and uncertain equipment stay separate."""
    key = row["sample_id"]
    own = row["snapshot"]["prev_round_board"]
    checks(review.get("board_method") == "manual_start_and_adjacent_frames"
           and review.get("enemy_ruler") in rm.QUESTS
           and rm.digest(rm.canonical(own)) == review["own_board_sha256"], f"Board drift: {key}")
    out, unresolved = {}, []
    for side, army in (("own", own), ("enemy", review["board"])):
        levels = review[side + "_levels"]
        checks(army and set(levels) == set(army)
               and any(u["troop_id"] in TROOPS for u in army.values()), f"Incomplete board: {key}")
        out[side] = {}
        for cell, unit in army.items():
            tid, stars, item = unit["troop_id"], unit["stars"], unit.get("item_id")
            level = levels[cell]
            checks(re.fullmatch(r"[0-3],[0-4]", cell) and (tid in TROOPS or is_board_modifier(tid))
                   and type(stars) is int and stars in range(1, 5)
                   and (level is None or (type(level) is int and level > 0))
                   and (item is None or item in ITEMS), f"Invalid {side} cell: {key} {cell}")
            visible_unknown = item is None and unit.get("has_item") is True
            if visible_unknown:
                unresolved.append(f"{side}:{cell}")
            source = ("telemetry" if side == "own" else "annotation") if item else "unknown"
            out[side][cell] = dict(printed_level=level, item_id=item, item_source=source,
                                   visible_unidentified_item=visible_unknown)
    for cell, fid in CELL_SUPPORT.get(key.removeprefix(rm.DEV + "/"), {}).items():
        candidates = [s for s in review["support"] if s["file"].startswith(f"frames/f{fid:04d}_")]
        checks(cell in out["enemy"] and len(candidates) == 1, f"Missing cell support: {key}")
        out["enemy"][cell]["corroborating_frame"] = candidates[0]["file"]
    return dict(observations=out, unresolved_items=sorted(unresolved), board_note=review["board_note"],
                supporting_frames=review["support"], board_method=review["board_method"])


def banner_result(evidence, target):
    """Only opposing HUD badges from the two participants count. No skull inference."""
    checks(evidence["identity_method"] == IDENTITY
           and target == evidence["enemy_slot_before"], "Wrong participant")
    for when in ("before", "after"):
        slots = [evidence[f"{role}_slot_{when}"] for role in ("own", "enemy")]
        checks(all(type(s) is int and s in range(4) for s in slots)
               and slots[0] != slots[1], "Ambiguous HUD identity")
    for prefix in ("", "enemy_"):
        value = evidence[prefix + "hp_before"]
        checks(type(value) is int and value > 0 and evidence[prefix + "hp_after"] is None,
               "Never impute terminal HP")
    badges = (evidence["own_banner"], evidence["enemy_banner"])
    allowed = {("WIN", "LOSE"): "win", ("LOSE", "WIN"): "loss", (None, None): None}
    checks(badges in allowed, "Not paired WIN/LOSE badges")
    return allowed[badges]


def terminal(base, row, review, frames, start, end):
    validate_raw(row, end, review)
    key, ev = row["sample_id"], review["evidence"]
    _, g, r = key.split("/")
    b = row["battle_start"]
    f = frames.get(ev["after"])
    checks(row["kind"] == "terminal" and end["event"] == "match_end"
           and not end.get("terminal_combat", {}).get("manual")
           and f and f["category"] in {"battle", "battle_mid", "orb", "act_collect_orb"}
           and b["line"] < f["_line"] < row["result_line"]
           and frames[b["file"]]["mono_ts"] < f["mono_ts"] <= end["mono_ts"],
           f"Missing same-round pre-end evidence: {key}")
    result = rm.frame_ref(base, f, int(g), int(r))
    checks({a["file"]: a["sha256"] for a in (b, result)} == ev["sha256"]
           and b["sha256"] != result["sha256"], f"Badge frame drift: {key}")
    outcome = banner_result(ev, row["snapshot"]["next_opponent_slot"])
    checks(outcome == review["outcome"], f"Badge disagreement: {key}")
    conflict = ev["hp_before"] != start["hp"]
    entry = dict(sample_id=key, event="terminal_visual_audit", session=rm.DEV,
                 match_generation=int(g), round=int(r), rules_version=row["rules_version"],
                 battle_frame=b["file"], battle_start=b, result_frame=result,
                 annotation_sha256=rm.digest(rm.canonical(review)), raw_record_sha256=review["record_sha256"],
                 outcome=outcome, outcome_evidence=ev, hp_before=ev["hp_before"], hp_after=None,
                 telemetry_hp_before=start["hp"], hp_conflict=conflict, review_note=review["review_note"],
                 tier="banner_only" if outcome else "unknown")
    if "board" in review:
        checks(outcome and not conflict, f"No fully evidenced terminal pair: {key}")
        validate_support(base, row, review, frames)
        entry.update(tier="banner_and_board", ruler=row["ruler"], arena_modifier=row["arena_modifier"],
                     enemy_ruler=review["enemy_ruler"], battle_enemy_board=review["board"],
                     prev_round_board=row["snapshot"]["prev_round_board"], **boards(row, review))
    return entry


def verify_split(labels, rows, accepted_ids):
    checks(labels["version"] == 2 and labels["session"] == rm.DEV, "Wrong session")
    groups = [set(labels[field]) for field in ("transitions", "terminals", "rejected")]
    union = set.union(*groups)
    checks(len(union) == sum(map(len, groups)) and not (union & accepted_ids)
           and union <= set(rows) and all(k.startswith(rm.DEV + "/") for k in union),
           "Overlapping, sealed or orphan annotations")
    required = {k for k, r in rows.items() if r["kind"] == "terminal"
                and not r["assisted"] and not r["issues"]}
    checks(required == groups[1], "Incomplete terminal inventory")


def build():
    source = LABELS.read_bytes()
    labels = json.loads(source, object_pairs_hook=unique)
    prior = rm.read_file(V1, "dev.verified.jsonl")
    checks(labels["previous_sha256"] == rm.digest(prior), "Development v1 drift")
    prior_rows = [json.loads(line) for line in prior.splitlines()]
    used = {a["sample_id"] for a in prior_rows}
    checks(len(used) == len(prior_rows), "Duplicated v1 IDs")
    stats, indexed, _, _ = rm.index_session(BASE)
    raw = rm.read_file(BASE, "telemetry.jsonl")
    checks(stats["telemetry_sha256"] == labels["source_sha256"] == rm.digest(raw), "Recorder drift")
    events = {e["_line"]: e for e in rm.events(raw)}
    images = [e for e in events.values() if e["event"] == "keyframe"]
    frames = {f["file"]: f for f in images}
    checks(len(frames) == len(images), "Duplicated frame names")
    rows = {r["sample_id"]: r for r in indexed}
    verify_split(labels, rows, used)
    old_source = rm.REVIEWS.read_bytes()
    old_labels = json.loads(old_source, object_pairs_hook=unique)
    delta, terminals, rejected = [], [], []
    for key, row in rows.items():
        end = events[row["result_line"]]
        if key in labels["terminals"]:
            terminals.append(terminal(BASE, row, labels["terminals"][key], frames,
                                      events[row["start_line"]], end))
        elif key in labels["rejected"]:
            note = labels["rejected"][key]
            checks(not row["assisted"] and not row["issues"] and row["kind"] == "transition"
                   and note["frame"] == row["battle_start"] and note["after"] == row["after"]
                   and note["reason"], f"Rejected sample drift: {key}")
            rejected.append(dict(sample_id=key, **note))
        elif key in labels["transitions"]:
            review = labels["transitions"][key]
            validate_raw(row, end, review)
            validate_support(BASE, row, review, frames)
            old = old_labels.get(key)
            if old:
                checks(old.get("board_review") and old.get("prior_sha256")
                       and review.get("supersedes_sha256") == old["prior_sha256"]
                       and review["evidence"] == old["evidence"]
                       and review["outcome"] == old["outcome"]
                       and review["own_levels"] == old["own_levels"], f"Invalid supersession: {key}")
            else:
                checks("supersedes_sha256" not in review, f"Unknown prior: {key}")
            checks(not {"our_items", "prior_sha256", "board_review"} & review.keys(),
                   f"Unexpected transition override: {key}")
            fight = rm.verify_pair(end, row, review, None)
            checks(fight is not None, f"Unverified transition: {key}")
            fight.update(**boards(row, review), raw_record_sha256=review["record_sha256"])
            if old:
                fight.update(annotation_source="corrected_prior", supersedes_sha256=old["prior_sha256"])
            delta.append(fight)
    tables = {"dev.delta.jsonl": delta, "dev.terminals.jsonl": terminals, "dev.rejected.jsonl": rejected}
    data = {n: b"".join(rm.canonical(row) + b"\n" for row in entries) for n, entries in tables.items()}
    manifest = dict(version=2, session=rm.DEV, rules=rm.VERSION, telemetry_sha256=rm.digest(raw),
                    previous_labels_sha256=rm.digest(old_source),
                    previous_verified_sha256=rm.digest(prior), labels_sha256=rm.digest(source),
                    script_sha256=rm.digest(Path(__file__).read_bytes()),
                    verifier_v1_sha256=rm.digest(Path(rm.__file__).read_bytes()),
                    files={n: rm.digest(b) for n, b in data.items()},
                    delta=len(delta), by_source=dict(Counter(f["annotation_source"] for f in delta)),
                    delta_outcomes=dict(Counter(f["outcome"] for f in delta)),
                    delta_by_round=dict(Counter(str(f["prev_round"]) for f in delta)),
                    unresolved_equipment=[f["sample_id"] for f in delta if f["unresolved_items"]],
                    dev_distinct_transitions=len(used) + len(delta), rejected=len(rejected),
                    terminal_tiers=dict(Counter(t["tier"] for t in terminals)),
                    terminal_badges=dict(Counter(t["outcome"] or "unknown" for t in terminals)),
                    terminal_hp_conflicts=[t["sample_id"] for t in terminals if t["hp_conflict"]],
                    notes=["Development only. Not a blind benchmark. No holdout data read.",
                           "Join v1 by sample_id; replace corrected_prior in legacy labels, never count it twice.",
                           "Front row 0. Columns increase left to right on both halves. Never mirror the scout.",
                           "A null item or level is unknown, not absent. unresolved_items marks visible unidentified gear.",
                           "Unknown end HUD or unclear boards stay outside the complete pairs. No placement proxy.",
                           "Terminal rows have no post-combat HP and are not load_fights inputs.",
                           "Rejected rows are explicit exclusions from this pass, not an exhaustive error inventory."])
    return manifest, data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    opt = cli.parse_args()
    manifest, data = build()
    if opt.out:
        rm.export(opt.out, manifest, data)
    print(json.dumps(manifest, indent=2, sort_keys=True))
