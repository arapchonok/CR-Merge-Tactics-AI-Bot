"""Clean v3 combat calibration dataset builder (Season 12).

Merges verified enemy battle-start boards from all provided ``--labels`` files
(JSON dicts, wrapped label manifests, or verified JSONL exports), runs
sequence-aware HP cleaning against ``hp_raw`` and Merge Tactics damage rules,
allows manual/mixed matches when battle-start boards are visually verified, and
strictly excludes the sealed holdout session (``session_rec23``) by
default.

Usage:
    python -m tools.combat_data_v3 --out runs/combat_dataset_v3
    python -m tools.combat_data_v3 --labels assets/dd2_battles.json --labels assets/battle_labels_L1.json
    python -m tools.combat_data_v3 --include-sealed-holdout-only --labels ... --out ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from mt_data import TROOPS, _normalize_id, is_board_modifier
from mt_rules import VERSION as RULES_VERSION

ROOT = Path(__file__).resolve().parents[1]

SEALED_HOLDOUT_SESSION = "session_rec23"
OUTCOMES_EVIDENCE_PATH = ROOT / "assets/s12_outcomes.json"

DEFAULT_LABEL_PATHS: tuple[Path, ...] = (
    ROOT / "assets/dd2_battles.json",
    ROOT / "runs/dd2/replay_v1/dev.verified.jsonl",
    ROOT / "runs/dd2/replay_v2/dev.delta.jsonl",
    ROOT / "assets/battle_labels_L1.json",
    ROOT / "assets/battle_labels_L2.json",
    ROOT / "assets/battle_labels_S1.json",
    ROOT / "assets/duchess_late_88.json",
)

_CELL_RE = re.compile(r"^[0-3],[0-4]$")
_LEGACY_ASSISTED_SUFFIXES = ("rec18", "rec19")


def is_sealed_holdout(session: str | None) -> bool:
    """Return True if *session* is the sealed holdout session."""
    if not session:
        return False
    s = str(session)
    return s == SEALED_HOLDOUT_SESSION or s.endswith("rec23")


def _session_allowed(session: str | None, *, include_sealed_holdout_only: bool) -> bool:
    sealed = is_sealed_holdout(session)
    return sealed if include_sealed_holdout_only else (not sealed)


def assisted_matches(events: Sequence[Mapping[str, Any]], session: str) -> set[tuple[str, Any]]:
    """Identify (session, match_generation) pairs that had manual or interrupted input."""
    out: set[tuple[str, Any]] = set()
    legacy_assisted = str(session).endswith(_LEGACY_ASSISTED_SUFFIXES)
    for e in events:
        sess = str(e.get("session", session))
        mg = e.get("match_generation")
        if (
            legacy_assisted
            or e.get("manual")
            or e.get("mixed")
            or e.get("status") == "interrupted"
            or e.get("event") == "manual_input"
            or sess.endswith(_LEGACY_ASSISTED_SUFFIXES)
        ):
            out.add((sess, mg))
    return out


def _looks_like_board(obj: Any) -> bool:
    return isinstance(obj, dict) and bool(obj) and all(
        isinstance(k, str) and bool(_CELL_RE.match(k)) and isinstance(v, dict)
        for k, v in obj.items()
    )


def _extract_frame_ref(entry: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """Return (frame_rel_path, frame_sha256) from a label entry if available."""
    raw_frame = entry.get("battle_frame") or entry.get("frame")
    frame_path: str | None = None
    frame_sha: str | None = None
    if isinstance(raw_frame, str) and raw_frame:
        frame_path = raw_frame
    elif isinstance(raw_frame, Mapping):
        f = raw_frame.get("file")
        if isinstance(f, str) and f:
            frame_path = f
        sh = raw_frame.get("sha256")
        if isinstance(sh, str) and sh:
            frame_sha = sh

    if not frame_sha:
        for k in ("frame_sha256", "battle_frame_sha256"):
            v = entry.get(k)
            if isinstance(v, str) and v:
                frame_sha = v
                break
    if not frame_sha and isinstance(entry.get("battle_start"), Mapping):
        sh = entry["battle_start"].get("sha256")
        if isinstance(sh, str) and sh:
            frame_sha = sh
    if not frame_sha:
        ev = entry.get("outcome_evidence") or entry.get("evidence")
        if isinstance(ev, Mapping) and isinstance(ev.get("sha256"), Mapping) and frame_path:
            sh = ev["sha256"].get(frame_path)
            if isinstance(sh, str) and sh:
                frame_sha = sh
    if not frame_sha and isinstance(entry.get("sha256"), str):
        frame_sha = entry["sha256"]
    return frame_path, frame_sha


def _normalize_label_entry(key: str, raw: Mapping[str, Any], source: str) -> dict[str, Any] | None:
    """Normalize a single label entry from JSON/JSONL into a uniform dict."""
    if _looks_like_board(raw):
        board = dict(raw)
        return {
            "sample_id": key,
            "board": board,
            "source": source,
        }

    board = raw.get("battle_enemy_board") or raw.get("enemy_board") or raw.get("board")
    if not isinstance(board, Mapping) or not board:
        return None

    frame_path, frame_sha = _extract_frame_ref(raw)
    evidence = raw.get("outcome_evidence") or raw.get("evidence")
    outcome = raw.get("outcome")
    if outcome is not None:
        outcome = str(outcome).strip().lower()
        if outcome not in ("win", "loss", "draw", "unknown"):
            outcome = "unknown"

    entry: dict[str, Any] = {
        "sample_id": key,
        "board": {str(c): dict(u) for c, u in board.items() if isinstance(u, Mapping)},
        "frame": frame_path,
        "frame_sha256": frame_sha,
        "outcome": outcome,
        "evidence": dict(evidence) if isinstance(evidence, Mapping) else None,
        "enemy_ruler": raw.get("enemy_ruler"),
        "our_items": dict(raw["our_items"]) if isinstance(raw.get("our_items"), Mapping) else None,
        "own_board": (
            {str(c): dict(u) for c, u in (raw.get("own_board") or raw.get("prev_round_board")).items() if isinstance(u, Mapping)}
            if isinstance(raw.get("own_board") or raw.get("prev_round_board"), Mapping)
            else None
        ),
        "hp_before": raw.get("hp_before"),
        "hp_after": raw.get("hp_after"),
        "source": source,
    }
    return entry


def _sample_id_from_row(row: Mapping[str, Any]) -> str | None:
    sid = row.get("sample_id")
    if isinstance(sid, str) and sid.count("/") == 2:
        return sid
    sess = row.get("session")
    mg = row.get("match_generation")
    rnd = row.get("prev_round") if row.get("prev_round") is not None else row.get("round")
    if sess is not None and mg is not None and rnd is not None:
        return f"{sess}/{mg}/{rnd}"
    return None


def load_merged_labels(
    label_paths: Sequence[Path],
    *,
    outcomes_path: Path | None = OUTCOMES_EVIDENCE_PATH,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Load and merge verified battle-start labels from JSON and JSONL files.

    Missing files are skipped gracefully (recorded in ``stats["missing_files"]``).
    Later files in *label_paths* supersede earlier entries with the same ``sample_id``.
    """
    merged_labels: dict[str, dict[str, Any]] = {}
    self_contained: dict[str, dict[str, Any]] = {}
    explicitly_rejected: set[str] = set()
    loaded_files: list[str] = []
    missing_files: list[str] = []
    per_source_counts: dict[str, int] = {}

    for raw_path in label_paths:
        path = Path(raw_path)
        if not path.is_file():
            missing_files.append(str(path))
            continue
        source_name = path.as_posix()
        try:
            source_name = path.resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            source_name = path.name
        loaded_files.append(source_name)
        count = 0

        if path.suffix.lower() == ".jsonl":
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, dict):
                    continue
                sid = _sample_id_from_row(row)
                if not sid:
                    continue
                norm = _normalize_label_entry(sid, row, source_name)
                if norm is None:
                    continue
                merged_labels[sid] = norm
                explicitly_rejected.discard(sid)
                if isinstance(row.get("prev_round_board"), Mapping) and row.get("battle_enemy_board"):
                    self_contained[sid] = dict(row, _label_source=source_name)
                count += 1
        else:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                for item in payload:
                    if not isinstance(item, Mapping):
                        continue
                    sid = _sample_id_from_row(item)
                    if not sid:
                        continue
                    norm = _normalize_label_entry(sid, item, source_name)
                    if norm is None:
                        continue
                    merged_labels[sid] = norm
                    explicitly_rejected.discard(sid)
                    count += 1
            elif isinstance(payload, Mapping):
                rej_raw = payload.get("rejected")
                if isinstance(rej_raw, Mapping):
                    for rkey in rej_raw:
                        if isinstance(rkey, str) and rkey not in merged_labels:
                            explicitly_rejected.add(rkey)
                elif isinstance(rej_raw, list):
                    for item in rej_raw:
                        rkey = item if isinstance(item, str) else (_sample_id_from_row(item) if isinstance(item, Mapping) else None)
                        if rkey and rkey not in merged_labels:
                            explicitly_rejected.add(rkey)
                containers: list[Mapping[str, Any]] = []
                for container_key in ("labels", "battles", "transitions"):
                    sub = payload.get(container_key)
                    if isinstance(sub, Mapping):
                        containers.append(sub)
                if isinstance(payload.get("samples"), list):
                    for item in payload["samples"]:
                        if isinstance(item, Mapping):
                            sid = _sample_id_from_row(item)
                            if sid:
                                norm = _normalize_label_entry(sid, item, source_name)
                                if norm is not None:
                                    merged_labels[sid] = norm
                                    explicitly_rejected.discard(sid)
                                    count += 1
                if not containers and "samples" not in payload:
                    containers = [payload]
                for mapping in containers:
                    for key, val in mapping.items():
                        if not isinstance(key, str) or key.count("/") != 2 or not isinstance(val, Mapping):
                            continue
                        norm = _normalize_label_entry(key, val, source_name)
                        if norm is None:
                            continue
                        merged_labels[key] = norm
                        explicitly_rejected.discard(key)
                        count += 1
        per_source_counts[source_name] = count

    # Enrich outcome/evidence from s12_outcomes.json when frame matches and outcome not set.
    if outcomes_path is not None and Path(outcomes_path).is_file():
        outcomes_raw = json.loads(Path(outcomes_path).read_text(encoding="utf-8"))
        if isinstance(outcomes_raw, Mapping):
            for key, ev_row in outcomes_raw.items():
                if key not in merged_labels or not isinstance(ev_row, Mapping):
                    continue
                lab = merged_labels[key]
                if lab.get("frame") and ev_row.get("frame") == lab["frame"] and ev_row.get("after"):
                    if not lab.get("outcome") and ev_row.get("outcome"):
                        lab["outcome"] = str(ev_row["outcome"]).strip().lower()
                    if not lab.get("evidence"):
                        lab["evidence"] = dict(ev_row)

    stats = {
        "loaded_files": loaded_files,
        "missing_files": missing_files,
        "per_source_counts": per_source_counts,
        "unique_labels": len(merged_labels),
        "self_contained_records": len(self_contained),
        "explicitly_rejected": len(explicitly_rejected),
    }
    return merged_labels, self_contained, stats


def validate_board(board: Any) -> tuple[dict[str, dict[str, Any]] | None, str | None]:
    """Validate and normalize a half-board mapping ``{'r,c': {'troop_id': ..., 'stars': ...}}``."""
    if not isinstance(board, Mapping) or not board:
        return None, "empty_board"
    cleaned: dict[str, dict[str, Any]] = {}
    real_troops = 0
    for cell, unit in board.items():
        if not isinstance(cell, str) or not _CELL_RE.match(cell) or not isinstance(unit, Mapping):
            return None, "invalid_cell"
        raw_tid = unit.get("troop_id")
        tid = _normalize_id(raw_tid) if isinstance(raw_tid, str) else ""
        if not tid or (tid not in TROOPS and not is_board_modifier(tid)):
            return None, "unknown_unit"
        stars = unit.get("stars")
        if type(stars) is not int or stars not in (1, 2, 3, 4):
            return None, "unknown_stars"
        raw_item = unit.get("item_id")
        item_id = _normalize_id(raw_item) if isinstance(raw_item, str) and raw_item else None
        if item_id == "unknown_item":
            item_id = None
        entry: dict[str, Any] = {
            "troop_id": tid,
            "stars": stars,
            "item_id": item_id,
        }
        if "has_item" in unit:
            entry["has_item"] = bool(unit.get("has_item"))
        cleaned[cell] = entry
        if tid in TROOPS:
            real_troops += 1
    if real_troops == 0:
        return None, "empty_board"
    return cleaned, None


def count_real_troops(board: Mapping[str, Mapping[str, Any]] | None) -> int:
    if not board:
        return 0
    return sum(
        1
        for u in board.values()
        if isinstance(u, Mapping) and _normalize_id(u.get("troop_id")) in TROOPS
    )


def _int_hp(val: Any) -> int | None:
    if type(val) is int and 0 <= val <= 20:
        return val
    return None


def clean_match_hp(
    outcomes: Sequence[Mapping[str, Any]],
    starts_by_round: Mapping[int, Mapping[str, Any]] | None = None,
    *,
    label_hp_overrides: Mapping[int, tuple[int, int]] | None = None,
    enemy_troop_counts: Mapping[int, int] | None = None,
    strict_r1_max_loss: int | None = None,
    repair_sandwiches: bool = True,
) -> dict[int, dict[str, Any]]:
    """Clean and validate per-round HP transitions for a single match.

    Cross-checks telemetry ``hp_before``/``hp_after`` against:
      1. Visually audited ``outcome_evidence`` HP overrides (highest priority).
      2. Sequence monotonicity across rounds (detects and repairs unambiguous
         ``A -> B -> A`` OCR rebound glitches such as ``10 -> 3 -> 10`` when
         confirmed by subsequent HP or ``hp_raw``, and drops ambiguous spikes
         such as ``10 -> 3 -> 8``).
      3. ``round_start.hp_raw`` cross-check (ignoring 1-frame low ``hp_raw``
         truncations like R1 ``hp_raw=1`` before R2 ``hp_raw=10``, while
         rejecting tracker-latching discrepancies where reliable ``hp_raw``
         disagrees with recorded ``hp_before``/``hp_after``).
      4. Merge Tactics S12 damage bounds: ``hp_loss <= 1 + enemy_troops``
         (which implies R1 loss ``<= 2`` for 1 enemy troop, ``<= 3`` for 2,
         ``<= 4`` for 3 under Elixir Loong; optional ``strict_r1_max_loss``
         can cap R1 further).
    """
    starts = starts_by_round or {}
    overrides = label_hp_overrides or {}
    troop_counts = enemy_troop_counts or {}

    # Index valid consecutive transitions by prev_round.
    sorted_outcomes = sorted(
        outcomes,
        key=lambda e: (
            e.get("prev_round") if isinstance(e.get("prev_round"), int) else -1,
            e.get("mono_ts") or 0.0,
        ),
    )

    # Collect raw HP readings per round boundary and filter obvious 1-frame low raw glitches
    # (real HP never increases, so a raw value strictly lower than a later raw value is a misread).
    raw_by_round: dict[int, int] = {}
    for rnd, st in starts.items():
        if not isinstance(rnd, int):
            continue
        rv = _int_hp(st.get("hp_raw"))
        if rv is not None and rv > 0:
            raw_by_round[rnd] = rv

    reliable_raw: dict[int, int] = {}
    if raw_by_round:
        rounds_sorted = sorted(raw_by_round)
        for rnd in rounds_sorted:
            # If a strictly later round read a higher hp_raw, this earlier lower read was a glitch
            # (e.g. R1 "10" truncated to "1" while R2 reads "10").
            later_max = max(
                (raw_by_round[k] for k in rounds_sorted if k > rnd),
                default=-1,
            )
            if later_max > raw_by_round[rnd]:
                continue
            reliable_raw[rnd] = raw_by_round[rnd]

    # Build chronological list of transitions with raw hp_before/hp_after.
    transitions: list[dict[str, Any]] = []
    for e in sorted_outcomes:
        pr = e.get("prev_round")
        if type(pr) is not int or pr < 1:
            continue
        transitions.append(
            {
                "prev_round": pr,
                "round": e.get("round"),
                "hb": _int_hp(e.get("hp_before")),
                "ha": _int_hp(e.get("hp_after")),
                "orig_hb": e.get("hp_before"),
                "orig_ha": e.get("hp_after"),
                "cleaned": False,
                "clean_reason": None,
                "rejection": None,
            }
        )

    def _max_loss_for(pr: int) -> int:
        n_en = troop_counts.get(pr)
        if n_en is not None:
            cap = 1 + n_en
            if strict_r1_max_loss is not None and pr == 1:
                cap = min(cap, strict_r1_max_loss)
            return cap
        if pr == 1:
            return strict_r1_max_loss if strict_r1_max_loss is not None else 4
        return pr + 3

    # Apply visual evidence overrides up front so look-ahead sees authoritative HP values.
    for tr in transitions:
        pr = tr["prev_round"]
        if pr in overrides:
            ev_hb, ev_ha = overrides[pr]
            tr["hb"], tr["ha"] = ev_hb, ev_ha
            if ev_hb != tr["orig_hb"] or ev_ha != tr["orig_ha"]:
                tr["cleaned"] = True
                tr["clean_reason"] = "label_evidence_override"

    # Pass 1: Detect rebound glitches (e.g. 10 -> 3 -> 10) and tracker-latching vs reliable hp_raw.
    n = len(transitions)
    for idx, tr in enumerate(transitions):
        if tr["rejection"] is not None:
            continue
        pr = tr["prev_round"]
        nr = tr["round"]
        if type(nr) is not int or nr != pr + 1:
            tr["rejection"] = "round_gap"
            continue

        if pr in overrides:
            continue

        hb, ha = tr["hb"], tr["ha"]
        if hb is None or ha is None or hb == 0:
            tr["rejection"] = "invalid_hp"
            continue

        # Look ahead at next transition and round_start readings to detect A -> B -> A rebound.
        nxt = transitions[idx + 1] if idx + 1 < n and transitions[idx + 1]["prev_round"] == nr else None
        raw_b = reliable_raw.get(pr)
        raw_a = reliable_raw.get(nr)
        next_start_hp = _int_hp((starts.get(nr) or {}).get("hp"))

        # Form A: Dip & rebound on round pr: hb=A, ha=B<A, followed by A (via next hb, next ha, or raw_a).
        if ha < hb:
            rebounds_to_hb = (
                (nxt is not None and nxt["hb"] == hb)
                or (nxt is not None and nxt["hb"] == ha and nxt["ha"] == hb)
                or (raw_a == hb)
            )
            if rebounds_to_hb:
                raw_contradicts_hb = raw_a is not None and raw_a != hb
                if raw_contradicts_hb:
                    tr["rejection"] = "hp_raw_mismatch"
                elif repair_sandwiches:
                    # Mathematically pinned sandwich: HP cannot increase from B back to A,
                    # so A >= H_mid >= A => H_mid == A.
                    tr["ha"] = hb
                    tr["cleaned"] = True
                    tr["clean_reason"] = "repaired_rebound_sandwich"
                    if nxt is not None and nxt["prev_round"] not in overrides and nxt["hb"] == ha and nxt["ha"] == hb:
                        nxt["hb"] = hb
                        nxt["cleaned"] = True
                        nxt["clean_reason"] = "repaired_rebound_sandwich"
                else:
                    tr["rejection"] = "hp_rebound_glitch"
                continue

            # Non-equal upward rebound (e.g., 10 -> 3 -> 8): ambiguous which round lost HP.
            if (
                (nxt is not None and nxt["hb"] is not None and nxt["hb"] > ha)
                or (nxt is not None and nxt["ha"] is not None and nxt["ha"] > ha)
                or (next_start_hp is not None and next_start_hp > ha)
            ):
                tr["rejection"] = "hp_sequence_inconsistent"
                if nxt is not None and nxt["prev_round"] not in overrides and nxt["rejection"] is None:
                    nxt["rejection"] = "hp_sequence_inconsistent"
                continue

        # Upward jump directly inside this transition (not already repaired by prior sandwich).
        if tr["ha"] > tr["hb"]:
            tr["rejection"] = "invalid_hp"
            continue

        # Cross-check against reliable round_start hp_raw.
        if (raw_b is not None and raw_b != tr["hb"]) or (raw_a is not None and raw_a != tr["ha"]):
            tr["rejection"] = "hp_raw_mismatch"
            continue

    # Pass 2: Validate physical bounds and build final map.
    result: dict[int, dict[str, Any]] = {}
    for tr in transitions:
        pr = tr["prev_round"]
        nr = tr["round"]
        hb, ha = tr["hb"], tr["ha"]
        rej = tr["rejection"]

        if rej is None:
            if hb is None or ha is None or hb <= 0 or ha < 0 or ha > hb:
                rej = "invalid_hp"
            else:
                loss = hb - ha
                if loss > _max_loss_for(pr):
                    rej = "impossible_hp_loss"

        hp_delta = (ha - hb) if (hb is not None and ha is not None) else None
        hp_loss = max(0, -hp_delta) if hp_delta is not None else None
        lost_hp = (1 if hp_delta < 0 else 0) if hp_delta is not None else None

        result[pr] = {
            "hp_before": hb,
            "hp_after": ha,
            "hp_delta": hp_delta,
            "hp_loss": hp_loss,
            "lost_hp": lost_hp,
            "hp_cleaned": tr["cleaned"],
            "hp_clean_reason": tr["clean_reason"],
            "hp_raw_before": raw_by_round.get(pr),
            "hp_raw_after": raw_by_round.get(nr) if isinstance(nr, int) else None,
            "rejection": rej,
        }
    return result


def _compute_file_sha256(session_dir: Path, rel_file: str | None) -> str | None:
    if not rel_file:
        return None
    try:
        path = (session_dir / rel_file).resolve()
        if path.is_relative_to(session_dir.resolve()) and path.is_file():
            return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None
    return None


def evidence_error(session_dir: Path, label: Mapping[str, Any], starts: list[str]) -> str | None:
    """Check the visual review manifest before it can override *any* HP in a match."""
    ev = label.get("evidence") or {}
    if "frame_hashes" not in ev and not str(label.get("source", "")).endswith("duchess_late_88.json"):
        return None  # legacy annotations predate visual manifests
    frame = label.get("frame")
    checks = ev.get("frame_hashes")
    if (not frame or frame not in starts or ev.get("frame") != frame
            or not isinstance(checks, Mapping) or not checks.get(frame)
            or checks[frame] != label.get("frame_sha256")):
        return "invalid_evidence_start"
    if ev.get("method") == "surviving_allies_and_no_enemy_troops" and not ev.get("last"):
        return "missing_end_frame"
    expected = {ev.get(k) for k in ("frame", "pre", "scout", "after", "last") if ev.get(k)}
    if set(checks) != expected or any(
        not isinstance(f, str) or not digest or _compute_file_sha256(session_dir, f) != digest
        for f, digest in checks.items()
    ):
        return "evidence_hash_mismatch"
    return None


def _resolve_outcome(
    hp_delta: int,
    label_outcome: str | None,
    telemetry_outcome: str | None,
) -> tuple[str, float | None, str | None]:
    """Resolve canonical outcome ('win'|'loss'|'draw'|'unknown') and check HP conflict."""
    raw = label_outcome or telemetry_outcome
    if raw is not None:
        raw = str(raw).strip().lower()
        if raw not in ("win", "loss", "draw", "unknown"):
            raw = None

    if hp_delta < 0:
        if raw in ("win", "draw"):
            return raw, None, "outcome_hp_conflict"
        return "loss", 0.0, None

    # hp_delta == 0: win or draw (never a loss).
    if raw == "loss":
        return "loss", None, "outcome_hp_conflict"
    if raw == "win":
        return "win", 1.0, None
    if raw == "draw":
        return "draw", 0.5, None
    return "unknown", None, None


def _apply_label_to_own_board(
    raw_own_board: Mapping[str, Any] | None,
    label: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]] | None, str | None]:
    """Merge label's own_board / our_items patch onto recorded own board."""
    base_raw = label.get("own_board") if label.get("own_board") else raw_own_board
    if not isinstance(base_raw, Mapping) or not base_raw:
        return None, "empty_board"
    patched = {str(c): dict(u) for c, u in base_raw.items() if isinstance(u, Mapping)}
    our_items = label.get("our_items")
    if isinstance(our_items, Mapping):
        for cell, item in our_items.items():
            if cell not in patched:
                return None, "our_items_cell_missing"
            patched[cell]["item_id"] = item
    return validate_board(patched)


def _build_verified_row(
    *,
    sample_id: str,
    session: str,
    match_generation: int,
    prev_round: int,
    next_round: int,
    ev: Mapping[str, Any],
    label: Mapping[str, Any],
    own_board: dict[str, dict[str, Any]],
    enemy_board: dict[str, dict[str, Any]],
    hp_info: Mapping[str, Any],
    outcome: str,
    real_win: float | None,
    assisted: bool,
    frame_path: str | None,
    frame_sha256: str | None,
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "session": session,
        "match_generation": match_generation,
        "prev_round": prev_round,
        "round": next_round,
        "ruler": ev.get("ruler") or "",
        "enemy_ruler": label.get("enemy_ruler") or ev.get("enemy_ruler") or "",
        "arena_modifier": ev.get("arena_modifier"),
        "special_tiles": ev.get("special_tiles") or {},
        "dummy_traits": ev.get("dummy_traits") or [],
        "rules_version": ev.get("rules_version"),
        "prev_round_board": own_board,
        "battle_enemy_board": enemy_board,
        "battle_frame": frame_path,
        "frame_sha256": frame_sha256,
        "hp_before": hp_info["hp_before"],
        "hp_after": hp_info["hp_after"],
        "hp_delta": hp_info["hp_delta"],
        "hp_loss": hp_info["hp_loss"],
        "lost_hp": hp_info["lost_hp"],
        "outcome": outcome,
        "real_win": real_win,
        "assisted": bool(assisted),
        "hp_cleaned": bool(hp_info["hp_cleaned"]),
        "hp_clean_reason": hp_info["hp_clean_reason"],
        "hp_raw_before": hp_info["hp_raw_before"],
        "hp_raw_after": hp_info["hp_raw_after"],
        "label_source": label.get("source"),
        "outcome_evidence": label.get("evidence") or ev.get("outcome_evidence"),
    }


def collect_dataset(
    root: Path = ROOT / "runs/flight_recorder",
    label_paths: Sequence[Path] | None = None,
    *,
    include_sealed_holdout_only: bool = False,
    strict_r1_max_loss: int | None = None,
    repair_sandwiches: bool = True,
    outcomes_path: Path | None = OUTCOMES_EVIDENCE_PATH,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build clean verified combat rows in memory without side effects."""
    paths = list(label_paths) if label_paths is not None else list(DEFAULT_LABEL_PATHS)
    labels, self_contained, label_stats = load_merged_labels(paths, outcomes_path=outcomes_path)

    accepted: list[dict[str, Any]] = []
    review: list[dict[str, Any]] = []
    reasons: Counter[str] = Counter()
    seen_keys: set[tuple[str, int, int]] = set()
    seen_sha256: set[str] = set()
    sessions_scanned: list[str] = []
    sessions_skipped_holdout: list[str] = []

    def _reject(sample_id: str, session: str, reason: str, extra: Mapping[str, Any] | None = None) -> None:
        reasons[reason] += 1
        rec: dict[str, Any] = {"sample_id": sample_id, "session": session, "rejection": reason}
        if extra:
            rec.update(extra)
        review.append(rec)

    # 1. Scan all matching flight_recorder sessions.
    if root.is_dir():
        for log in sorted(root.glob("session_*/telemetry.jsonl")):
            session = log.parent.name
            if not _session_allowed(session, include_sealed_holdout_only=include_sealed_holdout_only):
                if is_sealed_holdout(session):
                    sessions_skipped_holdout.append(session)
                continue
            sessions_scanned.append(session)

            events: list[dict[str, Any]] = []
            frames_by_round: dict[tuple[Any, Any], list[str]] = defaultdict(list)
            starts_by_match: dict[Any, dict[int, dict[str, Any]]] = defaultdict(dict)
            outcomes_by_match: dict[Any, list[dict[str, Any]]] = defaultdict(list)
            match_ends_by_match: dict[Any, list[dict[str, Any]]] = defaultdict(list)

            for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    reasons["malformed_line"] += 1
                    continue
                events.append(e)
                mg = e.get("match_generation")
                ev_type = e.get("event")
                if ev_type == "keyframe" and e.get("category") == "battle_start":
                    frames_by_round[(mg, e.get("round"))].append(e.get("file"))
                elif ev_type == "round_start" and isinstance(e.get("round"), int):
                    starts_by_match[mg][e["round"]] = e
                elif ev_type == "round_outcome":
                    outcomes_by_match[mg].append(e)
                elif ev_type == "match_end" and isinstance(e.get("terminal_combat"), Mapping):
                    match_ends_by_match[mg].append(e)

            # Synthesize terminal-round combat rows from match_end.terminal_combat when explicitly labeled
            # (final elimination / 1st-place rounds do not emit a subsequent round_outcome event).
            for mg, me_list in match_ends_by_match.items():
                existing_pr = {o.get("prev_round") for o in outcomes_by_match.get(mg, [])}
                for me in me_list:
                    pr = me.get("round")
                    if type(pr) is not int or pr < 1 or pr in existing_pr:
                        continue
                    sid = f"{session}/{mg}/{pr}"
                    if sid not in labels:
                        continue
                    tc = me.get("terminal_combat") or {}
                    hb = _int_hp(me.get("hp"))
                    place = me.get("place")
                    ha = hb if place == 1 else (0 if place in (2, 3, 4) else None)
                    outcomes_by_match[mg].append(
                        {
                            "event": "round_outcome",
                            "match_generation": mg,
                            "prev_round": pr,
                            "round": pr + 1,
                            "mono_ts": me.get("mono_ts"),
                            "hp_before": hb,
                            "hp_after": ha,
                            "ruler": me.get("ruler") or "",
                            "arena_modifier": me.get("arena_modifier"),
                            "special_tiles": tc.get("special_tiles") or me.get("special_tiles") or {},
                            "dummy_traits": tc.get("dummy_traits") or me.get("dummy_traits") or [],
                            "rules_version": me.get("rules_version"),
                            "prev_round_board": tc.get("prev_round_board") or me.get("board"),
                            "manual": bool(tc.get("manual") or me.get("manual")),
                            "mixed": bool(tc.get("mixed") or me.get("mixed")),
                            "outcome": "win" if place == 1 else ("loss" if place in (2, 3, 4) else None),
                        }
                    )
                    existing_pr.add(pr)

            assisted_set = assisted_matches(events, session)
            from tools import hp_frames
            # Our HP re-read from the keyframes (tools/hp_frames): fixes tracker latches and
            # boundaries logged before the bar settled. Visually audited label HP still wins.
            frame_hp = hp_frames.verified_transitions(log.parent, allow_read=False)

            for mg, match_outcomes in sorted(
                outcomes_by_match.items(),
                key=lambda kv: (kv[0] is None, kv[0] if isinstance(kv[0], int) else -1),
            ):
                # Gather label visual-evidence HP overrides and enemy troop counts for this match.
                invalid_evidence = set()
                hp_overrides: dict[int, tuple[int, int]] = {}
                enemy_troop_counts: dict[int, int] = {}
                for e in match_outcomes:
                    pr = e.get("prev_round")
                    if type(pr) is not int or pr < 1:
                        continue
                    sid = f"{session}/{mg}/{pr}"
                    lab = labels.get(sid)
                    if lab is not None:
                        problem = evidence_error(log.parent, lab, frames_by_round.get((mg, pr), []))
                        if problem:
                            _reject(sid, session, problem)
                            invalid_evidence.add(sid)
                            continue
                        ev_dict = lab.get("evidence")
                        if isinstance(ev_dict, Mapping):
                            ehb = _int_hp(ev_dict.get("hp_before"))
                            eha = _int_hp(ev_dict.get("hp_after"))
                            if ehb is not None and eha is not None:
                                hp_overrides[pr] = (ehb, eha)
                        elif _int_hp(lab.get("hp_before")) is not None and _int_hp(lab.get("hp_after")) is not None:
                            hp_overrides[pr] = (lab["hp_before"], lab["hp_after"])
                        enemy_troop_counts[pr] = count_real_troops(lab.get("board"))
                    if pr not in hp_overrides and isinstance(mg, int) and (mg, pr) in frame_hp:
                        hp_overrides[pr] = frame_hp[(mg, pr)]
                    if lab is None and e.get("scouted_is_next_opponent") is True and e.get("scouted_enemy_board"):
                        enemy_troop_counts[pr] = count_real_troops(e.get("scouted_enemy_board"))

                cleaned_hp = clean_match_hp(
                    match_outcomes,
                    starts_by_match.get(mg, {}),
                    label_hp_overrides=hp_overrides,
                    enemy_troop_counts=enemy_troop_counts,
                    strict_r1_max_loss=strict_r1_max_loss,
                    repair_sandwiches=repair_sandwiches,
                )

                for e in match_outcomes:
                    pr = e.get("prev_round")
                    nr = e.get("round")
                    if type(pr) is not int or pr < 1 or type(mg) is not int:
                        continue
                    sid = f"{session}/{mg}/{pr}"
                    lab = labels.get(sid)
                    if lab is None or sid in invalid_evidence:
                        continue  # Only verified battle-start labels enter the v3 calibration dataset.

                    dedup_key = (session, mg, pr)
                    if dedup_key in seen_keys:
                        _reject(sid, session, "duplicate_round")
                        continue

                    if e.get("rules_version") and e["rules_version"] != RULES_VERSION:
                        _reject(sid, session, "rules_mismatch")
                        continue

                    # Verify battle frame association if telemetry recorded battle_start frames.
                    rec_frames = frames_by_round.get((mg, pr), [])
                    frame_path = lab.get("frame") or (rec_frames[0] if len(rec_frames) == 1 else None)
                    if rec_frames and frame_path and frame_path not in rec_frames:
                        _reject(sid, session, "frame_mismatch", {"label_frame": frame_path, "recorded_frames": rec_frames})
                        continue

                    frame_sha = lab.get("frame_sha256") or _compute_file_sha256(log.parent, frame_path)
                    if frame_sha and frame_sha in seen_sha256:
                        _reject(sid, session, "duplicate_frame_sha256", {"frame_sha256": frame_sha})
                        continue

                    own_board, own_err = _apply_label_to_own_board(e.get("prev_round_board"), lab)
                    if own_err or own_board is None:
                        _reject(sid, session, f"own_{own_err}")
                        continue

                    enemy_board, en_err = validate_board(lab.get("board"))
                    if en_err or enemy_board is None:
                        _reject(sid, session, f"enemy_{en_err}")
                        continue

                    hp_info = cleaned_hp.get(pr)
                    if hp_info is None or hp_info.get("rejection"):
                        _reject(
                            sid,
                            session,
                            (hp_info or {}).get("rejection", "invalid_hp"),
                            {
                                "hp_before": e.get("hp_before"),
                                "hp_after": e.get("hp_after"),
                                "hp_raw_before": (hp_info or {}).get("hp_raw_before"),
                                "hp_raw_after": (hp_info or {}).get("hp_raw_after"),
                            },
                        )
                        continue

                    outcome, real_win, out_err = _resolve_outcome(
                        hp_info["hp_delta"], lab.get("outcome"), e.get("outcome")
                    )
                    if out_err:
                        _reject(
                            sid,
                            session,
                            out_err,
                            {"hp_delta": hp_info["hp_delta"], "label_outcome": lab.get("outcome")},
                        )
                        continue

                    is_assisted = (
                        (session, mg) in assisted_set
                        or bool(e.get("manual"))
                        or bool(e.get("mixed"))
                    )
                    row = _build_verified_row(
                        sample_id=sid,
                        session=session,
                        match_generation=mg,
                        prev_round=pr,
                        next_round=nr,
                        ev=e,
                        label=lab,
                        own_board=own_board,
                        enemy_board=enemy_board,
                        hp_info=hp_info,
                        outcome=outcome,
                        real_win=real_win,
                        assisted=is_assisted,
                        frame_path=frame_path,
                        frame_sha256=frame_sha,
                    )
                    accepted.append(row)
                    seen_keys.add(dedup_key)
                    if frame_sha:
                        seen_sha256.add(frame_sha)

    # 2. Fallback for self-contained JSONL records whose session was not present in flight_recorder
    #    (still strictly obeying the sealed holdout exclusion rule!).
    for sid, sc in sorted(self_contained.items()):
        session = str(sc.get("session") or sid.split("/")[0])
        if not _session_allowed(session, include_sealed_holdout_only=include_sealed_holdout_only):
            continue
        mg = sc.get("match_generation")
        pr = sc.get("prev_round")
        nr = sc.get("round")
        if type(mg) is not int or type(pr) is not int or type(nr) is not int:
            continue
        dedup_key = (session, mg, pr)
        if dedup_key in seen_keys:
            continue
        if sc.get("rules_version") and sc["rules_version"] != RULES_VERSION:
            _reject(sid, session, "rules_mismatch")
            continue
        lab = labels.get(sid)
        if lab is None:
            continue
        frame_path, frame_sha = _extract_frame_ref(sc)
        if frame_sha and frame_sha in seen_sha256:
            _reject(sid, session, "duplicate_frame_sha256", {"frame_sha256": frame_sha})
            continue
        own_board, own_err = _apply_label_to_own_board(sc.get("prev_round_board"), lab)
        if own_err or own_board is None:
            _reject(sid, session, f"own_{own_err}")
            continue
        enemy_board, en_err = validate_board(lab.get("board"))
        if en_err or enemy_board is None:
            _reject(sid, session, f"enemy_{en_err}")
            continue
        hp_map = clean_match_hp(
            [sc],
            {},
            enemy_troop_counts={pr: count_real_troops(enemy_board)},
            strict_r1_max_loss=strict_r1_max_loss,
            repair_sandwiches=repair_sandwiches,
        )
        hp_info = hp_map.get(pr)
        if hp_info is None or hp_info.get("rejection"):
            _reject(sid, session, (hp_info or {}).get("rejection", "invalid_hp"))
            continue
        outcome, real_win, out_err = _resolve_outcome(
            hp_info["hp_delta"], lab.get("outcome"), sc.get("outcome")
        )
        if out_err:
            _reject(sid, session, out_err)
            continue
        row = _build_verified_row(
            sample_id=sid,
            session=session,
            match_generation=mg,
            prev_round=pr,
            next_round=nr,
            ev=sc,
            label=lab,
            own_board=own_board,
            enemy_board=enemy_board,
            hp_info=hp_info,
            outcome=outcome,
            real_win=real_win,
            assisted=bool(sc.get("manual") or sc.get("mixed")),
            frame_path=frame_path,
            frame_sha256=frame_sha,
        )
        accepted.append(row)
        seen_keys.add(dedup_key)
        if frame_sha:
            seen_sha256.add(frame_sha)

    accepted.sort(key=lambda r: (r["session"], r["match_generation"], r["prev_round"]))

    report: dict[str, Any] = {
        "mode": "sealed_holdout_only" if include_sealed_holdout_only else "dev_excluding_holdout",
        "sealed_holdout_session": SEALED_HOLDOUT_SESSION,
        "holdout_excluded": not include_sealed_holdout_only,
        "sessions_scanned": len(sessions_scanned),
        "sessions_skipped_holdout": sessions_skipped_holdout,
        "labels": label_stats,
        "accepted": len(accepted),
        "review": len(review),
        "reasons": dict(reasons),
        "accepted_by_session": dict(Counter(r["session"] for r in accepted)),
        "accepted_by_outcome": dict(Counter(r["outcome"] for r in accepted)),
        "lost_hp_count": sum(r["lost_hp"] for r in accepted),
        "lost_hp_rate": round(sum(r["lost_hp"] for r in accepted) / len(accepted), 4) if accepted else None,
        "assisted_count": sum(1 for r in accepted if r["assisted"]),
        "hp_cleaned_count": sum(1 for r in accepted if r["hp_cleaned"]),
    }
    return accepted, review, report


def build_dataset(
    root: Path = ROOT / "runs/flight_recorder",
    out: Path | None = None,
    label_paths: Sequence[Path] | None = None,
    *,
    include_sealed_holdout_only: bool = False,
    strict_r1_max_loss: int | None = None,
    repair_sandwiches: bool = True,
    outcomes_path: Path | None = OUTCOMES_EVIDENCE_PATH,
) -> dict[str, Any]:
    """Build dataset, optionally writing JSONL + report JSON to *out*, and return report."""
    accepted, review, report = collect_dataset(
        root=root,
        label_paths=label_paths,
        include_sealed_holdout_only=include_sealed_holdout_only,
        strict_r1_max_loss=strict_r1_max_loss,
        repair_sandwiches=repair_sandwiches,
        outcomes_path=outcomes_path,
    )
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        for name, rows in (("verified", accepted), ("review", review)):
            (out / f"{name}.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                encoding="utf-8",
            )
        (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT / "runs/flight_recorder")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/combat_dataset_v3")
    ap.add_argument(
        "--labels",
        type=Path,
        action="append",
        default=None,
        help="Label JSON/JSONL file(s) to merge (repeatable). Defaults to dd2_battles + replay v1/v2 + L1/L2.",
    )
    ap.add_argument(
        "--include-sealed-holdout-only",
        action="store_true",
        help="ONLY evaluate the sealed holdout session (session_rec23) for one-shot frozen post-fit scoring.",
    )
    ap.add_argument(
        "--strict-r1-max-loss",
        type=int,
        default=None,
        help="Optional hard upper bound on Round 1 HP loss (default: physical bound 1 + enemy_troops).",
    )
    ap.add_argument(
        "--no-repair-sandwiches",
        action="store_true",
        help="Reject instead of repairing unambiguous A->B->A OCR rebound glitches.",
    )
    args = ap.parse_args(argv)
    report = build_dataset(
        root=args.root,
        out=args.out,
        label_paths=args.labels,
        include_sealed_holdout_only=args.include_sealed_holdout_only,
        strict_r1_max_loss=args.strict_r1_max_loss,
        repair_sandwiches=not args.no_repair_sandwiches,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
