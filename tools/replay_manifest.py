"""Audit only the two Dec 13 local recorder sessions. Never drives the game.

python -B -m tools.replay_manifest                 # read-only summary
python -B -m tools.replay_manifest --out NEW_DIR  # refuses to overwrite

The dev.verified rows are for *development*, not a blind benchmark. "Verified"
means paired result + a source-bound starting board, not exact combat mechanics.
Positions, unknown equipment, levels and annotation uncertainty are separate.
Only hashes and locators leave the second session; no holdout targets, starting
boards or features are exported. Hashes detect drift, not annotation mistakes.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from mt_rules import VERSION, QUESTS
from tools.combat_data import training_rejection, with_battle_label


ROOT = Path(__file__).resolve().parents[1]
DEV = "session_rec22"
SEALED = "session_rec23"
REVIEWS = ROOT / "tools/replay_labels.json"
PRIOR = ROOT / "assets/dd2_battles.json"
DEPLOY = {"deploy", "unknown_unit", "orb", "act_buy_shop"}
CONTEXT = ("prev_round_board", "prev_round_board_vision", "scouted_enemy_board",
           "next_opponent_slot", "scouted_opponent_slot", "scouted_is_next_opponent",
           "scout_age", "dummy_traits", "special_tiles", "battle_start_mono_ts")


def canonical(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def digest(blob):
    return sha256(blob).hexdigest()


def read_file(base, name):
    path = (base / name).resolve(strict=True)
    if not path.is_relative_to(base.resolve()) or path != base.resolve() / name:
        raise ValueError(f"Untrusted evidence path: {name}")
    return path.read_bytes()


def frame_ref(base, event, gen, rnd):
    name = event["file"]
    category = event["category"]
    if not (event.get("saved") is True
            and event["round"] == rnd and event["match_generation"] == gen
            and re.fullmatch(rf"frames/f[0-9]+_m{gen}_r{rnd}_{re.escape(category)}\.jpg", name)):
        raise ValueError(f"Frame metadata mismatch: {name}")
    data = read_file(base, name)
    if not (data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9")):
        raise ValueError(f"Bad JPEG envelope: {name}")
    return dict(file=name, line=event["_line"], sha256=digest(data))


def events(blob):
    for line, raw in enumerate(blob.splitlines(), 1):
        if not raw.strip():
            continue
        ev = json.loads(raw)
        gen, rnd = ev.get("match_generation"), ev.get("round")
        if type(gen) is not int or gen < 0:
            raise ValueError(f"Invalid generation at line {line}")
        if ev.get("event") in {"keyframe", "round_start", "round_outcome", "match_end"}:
            if type(rnd) is not int or rnd <= 0:
                raise ValueError(f"Invalid round at line {line}")
        yield dict(ev, _line=line)


def group(blob):
    groups = defaultdict(list)
    for ev in events(blob):
        groups[ev["match_generation"]].append(ev)
    for gen in sorted(groups):
        block = groups[gen]
        starts, outcomes, frames = {}, {}, defaultdict(list)
        assisted = False
        end = None
        for e in block:
            kind, rnd = e["event"], e.get("round")
            assisted |= bool(e.get("manual") or e.get("mixed") or kind == "manual_input"
                             or e.get("status") == "interrupted")
            if kind == "keyframe":
                frames[rnd].append(e)
            elif kind == "match_end" and e.get("placement_signal") != "play_again_after_leave":
                if end is not None:
                    raise ValueError(f"Duplicate match_end m{gen}")
                end = e
            elif kind in {"round_start", "round_outcome"}:
                target = starts if kind == "round_start" else outcomes
                r = rnd if kind == "round_start" else e.get("prev_round")
                if type(r) is not int or r <= 0 or r in target:
                    raise ValueError(f"Ambiguous {kind} m{gen} r{r}")
                target[r] = e
        if set(outcomes) - starts.keys() or (end and end["round"] not in starts):
            raise ValueError(f"Orphan event m{gen}")
        if end and (max(starts) != end["round"] or end["round"] in outcomes):
            raise ValueError(f"Ambiguous terminal combat m{gen}")
        yield gen, starts, outcomes, frames, end, assisted


def verify_pair(raw, row, review, prior):
    """Treat visual readings as annotations, not labels deduced from slots or HP alone."""
    key = row["sample_id"]
    evidence = review["evidence"]
    start, after = row["battle_start"], row["after"]
    if digest(canonical({k: v for k, v in raw.items() if k != "_line"})) != review["record_sha256"]:
        raise ValueError(f"Changed raw combat record: {key}")
    if (row["kind"] != "transition" or row["issues"] or row["assisted"]
            or raw.get("rules_version") != VERSION or not key.startswith(DEV + "/")):
        raise ValueError(f"Non-independent or incomplete round: {key}")
    hashes = {f["file"]: f["sha256"] for f in (start, after)}
    if (review["frame"] != start["file"] or evidence["after"] != after["file"]
            or hashes != evidence["sha256"] or len(set(hashes.values())) != 2):
        raise ValueError(f"Changed evidence: {key}")
    if evidence.get("identity_method") not in {"visible_name_and_ruler", "ruler_name_and_win_banner"}:
        raise ValueError(f"Missing identity review: {key}")
    for when in ("before", "after"):
        slots = [evidence[f"{role}_slot_{when}"] for role in ("own", "enemy")]
        if slots[0] == slots[1] or any(type(s) is not int or s not in range(4) for s in slots):
            raise ValueError(f"Ambiguous players: {key}")
        if evidence["hp_" + when] != raw["hp_" + when]:
            raise ValueError(f"HP drift: {key}")
    if evidence["enemy_slot_before"] != raw["next_opponent_slot"]:
        raise ValueError(f"Target mismatch: {key}")
    a, b, c, d = (evidence[k] for k in ("hp_before", "hp_after", "enemy_hp_before", "enemy_hp_after"))
    if not all(type(v) is int and v >= 0 for v in (a, b, c, d)) or min(a, c) == 0:
        raise ValueError(f"Invalid HP: {key}")
    outcome = "win" if a == b and c > d else "loss" if a > b and c == d else None
    if not outcome or outcome != review.get("outcome") or raw.get("hp_delta") != b - a:
        raise ValueError(f"Ambiguous outcome: {key}")
    if prior is not None:
        if digest(canonical(prior)) != review.get("prior_sha256"):
            raise ValueError(f"Changed prior label: {key}")
        if ("board" in review or prior.get("outcome") != outcome or prior.get("frame") != review["frame"]
                or any(evidence.get(k) != val for k, val in prior["evidence"].items())):
            raise ValueError(f"Conflicting prior: {key}")
    elif "prior_sha256" in review:
        raise ValueError(f"Missing prior: {key}")
    row["review"] = review
    if review.get("board_review"):
        row["tier"] = "visual_result_only"
        return None
    if evidence["identity_method"] != "visible_name_and_ruler":
        raise ValueError(f"Obscured names cannot supply combat labels: {key}")
    label = {**(prior or {}), **review}
    ev = {k: v for k, v in raw.items() if not k.startswith("_")}
    ev.update(session=DEV, sample_id=key, mixed=False, battle_frames=[start["file"]])
    verified = with_battle_label(ev, label)
    reason = training_rejection(verified)
    if reason or label.get("enemy_ruler") not in QUESTS:
        raise ValueError(f"Invalid board: {key} {reason or 'unknown ruler'}")
    observations = {}
    for side, field in (("own", "prev_round_board"), ("enemy", "battle_enemy_board")):
        board = verified[field]
        levels = review[side + "_levels"]
        if set(levels) != set(board) or any(
                n is not None and (type(n) is not int or n <= 0) for n in levels.values()):
            raise ValueError(f"Invalid printed levels: {key}")
        # A null item value means unidentified/not visible, NOT confirmed absent.
        observations[side] = {
            cell: {"printed_level": levels[cell], "item_id": unit.get("item_id"),
                   "item_source": ("telemetry" if side == "own" and cell not in label.get("our_items", {}) else "annotation")
                   if unit.get("item_id") else "unknown"}
            for cell, unit in board.items()
        }
    row["tier"] = "prior_rechecked" if prior is not None else "new_visual_pair"
    verified.update(annotation_source=row["tier"], observations=observations,
                    annotation_sha256=digest(canonical(review)))
    return verified


def index_session(base, reviews=None, prior=None):
    """No linking across match_generation boundaries, including apparent recorder resets."""
    session = base.name
    if session not in {DEV, SEALED} or base.is_symlink() or base.resolve().name != session:
        raise ValueError("Unexpected session")
    reviews, prior = reviews or {}, prior or {}
    if (session == SEALED and (reviews or prior)) or any(
            not k.startswith(DEV + "/") for k in set(reviews) | set(prior)):
        raise ValueError("Holdout reviews are prohibited")
    blob = read_file(base, "telemetry.jsonl")
    rows, quarantine, accepted, used = [], [], [], set()
    seen_images = set()
    for gen, starts, outcomes, frames, end, assisted in group(blob):
        for rnd, start in sorted(starts.items()):
            key = f"{session}/{gen}/{rnd}"
            terminal = bool(end and end["round"] == rnd)
            result = end if terminal else outcomes.get(rnd)
            b = [e for e in frames[rnd] if e.get("category") == "battle_start"]
            if len(b) > 1:
                raise ValueError(f"Duplicate battle start: {key}")
            image = frame_ref(base, b[0], gen, rnd) if b else None
            if image:
                if image["sha256"] in seen_images:
                    raise ValueError(f"Repeated battle pixels: {key}")
                seen_images.add(image["sha256"])
            row = dict(sample_id=key, start_line=start["_line"], assisted=assisted,
                       battle_start=image, result_line=result["_line"] if result else None)
            if not end:
                quarantine.append(dict(row, reason="no_match_end"))
                continue
            if not result:
                raise ValueError(f"Missing result in completed generation: {key}")
            ctx = (result.get("terminal_combat") or {}) if terminal else result
            issues = []
            if not image:
                issues.append("no_battle_start")
            elif (not start["_line"] < image["line"] < result["_line"]
                  or not start["mono_ts"] <= b[0]["mono_ts"] <= result["mono_ts"]
                  or not isinstance(ctx.get("battle_start_mono_ts"), (float, int))
                  or abs(ctx["battle_start_mono_ts"] - b[0]["mono_ts"]) > .001):
                issues.append("inconsistent_battle_clock")
            elif b[0].get("next_opponent_slot") != ctx.get("next_opponent_slot"):
                issues.append("opponent_mismatch")
            if not ctx.get("prev_round_board"):
                issues.append("no_own_snapshot")
            if start.get("rules_version") != VERSION:
                issues.append("rules_mismatch")
            after = None
            if terminal:
                posts = [e for e in frames[rnd] if e.get("category") == "post_match"
                         and e["_line"] > result["_line"]]
                if len(posts) == 1:
                    after = frame_ref(base, posts[0], gen, rnd)
            else:
                nxt = starts.get(rnd + 1)
                if (result["round"] != rnd + 1 or not nxt
                        or result["_line"] >= nxt["_line"] or nxt["_line"] >= end["_line"]):
                    issues.append("round_gap")
                else:
                    if (start.get("hp") != result.get("hp_before")
                            or result.get("hp_after") != nxt.get("hp")):
                        issues.append("hp_history_mismatch")
                    for frame in frames[rnd + 1]:
                        if frame.get("category") == "battle_start":
                            break
                        if frame["_line"] > nxt["_line"] and frame.get("category") in DEPLOY:
                            after = frame_ref(base, frame, gen, rnd + 1)
                            break
            if not after:
                issues.append("missing_after")
            row.update(kind="terminal" if terminal else "transition",
                       after=after, issues=issues, tier="sealed")
            rows.append(row)
            if session == SEALED:
                continue
            row.update(snapshot={k: ctx.get(k) for k in CONTEXT}, tier="unreviewed",
                       rules_version=start.get("rules_version"),
                       ruler=result.get("ruler"), arena_modifier=result.get("arena_modifier"))
            if terminal:
                row["recorded_placement"] = result.get("place")
                row["tier"] = "terminal_snapshot_only"
            else:
                row["recorded_hp"] = [ctx.get("hp_before"), ctx.get("hp_after")]
            if issues:
                row["tier"] = "invalid"
            elif assisted:
                row["tier"] = "assisted"
            if key in reviews:
                sample = verify_pair(result, row, reviews[key], prior.get(key))
                used.add(key)
                if sample is not None:
                    accepted.append(sample)
    if used != set(reviews) or set(prior) - used:
        raise ValueError("Orphan annotations")
    stats = dict(telemetry_sha256=digest(blob), completed_generations=len({x["sample_id"].split("/")[1] for x in rows}),
                 starts=len(rows), battle_starts=sum(bool(x["battle_start"]) for x in rows),
                 terminals=sum(x["kind"] == "terminal" for x in rows),
                 paired_frames=sum(bool(x["battle_start"] and x["after"]) for x in rows),
                 assisted=sum(x["assisted"] for x in rows), excluded=len(quarantine),
                 issues=dict(Counter(issue for x in rows for issue in x["issues"])),
                 tiers=dict(Counter(x["tier"] for x in rows)))
    return stats, rows, quarantine, accepted


def build(root=ROOT / "runs/flight_recorder"):
    reviews_blob, prior_blob = REVIEWS.read_bytes(), PRIOR.read_bytes()
    prior = {k: v for k, v in json.loads(prior_blob).items() if k.startswith(DEV + "/")}
    dev, rows, q1, accepted = index_session(root / DEV, json.loads(reviews_blob), prior)
    sealed, index, q2, _ = index_session(root / SEALED)
    def hashes(records):
        return {r["battle_start"]["sha256"] for r in records if r["battle_start"]}
    if hashes(rows + q1) & hashes(index + q2):
        raise ValueError("Development and held-out starting frames overlap")
    files = {"dev.evidence.jsonl": rows, "dev.verified.jsonl": accepted,
             "sealed.index.jsonl": index, "quarantine.jsonl": q1 + q2}
    payload = {name: b"".join(canonical(r) + b"\n" for r in values) for name, values in files.items()}
    manifest = dict(version=1, rules=VERSION, development={DEV: dev}, sealed={SEALED: sealed},
                    reviews_sha256=digest(reviews_blob), prior_subset_sha256=digest(canonical(prior)),
                    script_sha256=digest(Path(__file__).read_bytes()),
                    files={name: digest(raw) for name, raw in payload.items()},
                    notes=["All rows refer to recorded generations, not stitched or independently inferred matches.",
                           "Paired frames are not labels. Terminal placement is never a combat outcome.",
                           "dev.verified includes rechecked prior rows. Deduplicate by sample_id.",
                           "Visual review of screenshots, no simulator output. Unknown levels/items stay null.",
                           "Sealed index is for auditing only, not for features or tuning."])
    return manifest, payload


def export(out, manifest, payload):
    if {k: digest(v) for k, v in payload.items()} != manifest["files"]:
        raise ValueError("Manifest mismatch")
    if any(not re.fullmatch(r"[a-z.]+\.jsonl", name) for name in payload):
        raise ValueError("Unsafe output name")
    out.mkdir(parents=True, exist_ok=False)
    for name, raw in [*payload.items(), ("manifest.json", json.dumps(manifest, indent=2, sort_keys=True).encode() + b"\n")]:
        with (out / name).open("xb") as f:
            f.write(raw)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    opt = cli.parse_args()
    manifest, payload = build()
    if opt.out:
        export(opt.out, manifest, payload)
    print(json.dumps(manifest, indent=2, sort_keys=True))
