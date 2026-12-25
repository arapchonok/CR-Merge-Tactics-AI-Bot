"""Collect the enemy boards the bot really met, one row per fought round.

    python -B -m tools.field_boards --out runs/field/boards.jsonl

Verified manual labels win over the reader. Other rows re-read the recorded `battle_start`
frame with the current reader and fuse it with a scout of the same opponent and round.
The sealed session is never opened. Only --out is written, plus
assets/field_s12.json when --asset is given.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "runs" / "flight_recorder"
VERIFIED = ROOT / "runs" / "combat_dataset_v3" / "verified.jsonl"
ASSET = ROOT / "assets" / "field_s12.json"
UNITS = ("troop_id", "stars", "item_id", "has_item", "card_level")


def _events(path):
    for line in open(path, encoding="utf8"):
        try:
            yield json.loads(line)
        except ValueError:
            continue


def _slim(board):
    return {k: {f: u.get(f) for f in UNITS if u.get(f) is not None}
            for k, u in (board or {}).items() if isinstance(u, dict)}


def _hp(panel):
    """Opponent HP multiset. Slots are re-sorted by HP, so positions carry no identity."""
    return sorted((int(o["hp"]) for o in (panel or {}).values()
                   if not o.get("is_self") and o.get("hp") is not None), reverse=True)


def collect_session(name):
    from tools.combat_data_v3 import is_sealed_holdout
    if is_sealed_holdout(name):
        return []
    import cv2
    from mt_battle_board import fuse_enemy_battle_with_scout, read_enemy_battle_board
    log = LOGS / name / "telemetry.jsonl"
    if not log.exists():
        return []
    starts, scouts, outcomes, places, manual, last = {}, {}, {}, {}, set(), {}
    for e in _events(log):
        key = (e.get("match_generation"), e.get("round"))
        kind = e.get("event")
        if kind == "keyframe" and e.get("category") == "battle_start":
            starts.setdefault(key, e)
        elif kind == "keyframe" and e.get("category") == "scout_enemy_item":
            scouts[(*key, e.get("opponent_slot"))] = e.get("scouted_board")
        elif kind == "round_outcome":
            outcomes[key[0], e.get("prev_round")] = e
        elif kind == "match_end":
            places[key[0]] = e
        elif kind == "manual_input":
            manual.add(key)
        if e.get("board") and kind in ("action", "wait", "round_start"):
            last[key] = e
    rows = []
    for key, e in starts.items():
        gen, rnd = key
        if not rnd:
            continue
        out = outcomes.get(key, {})
        slot = e.get("next_opponent_slot")
        frame = cv2.imread(str(LOGS / name / e["file"])) if e.get("file") else None
        board = read_enemy_battle_board(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) if frame is not None else {}
        scout = scouts.get((gen, rnd, slot))
        if scout is None and out.get("scouted_is_next_opponent"):
            scout = out.get("scouted_enemy_board")
        if scout:
            board = fuse_enemy_battle_with_scout(board, scout)
        panel = e.get("opponents_hp") or out.get("opponents_hp_before")
        nxt = next((o for o in (panel or {}).values() if o.get("is_next_opponent")), {})
        end = places.get(gen, {})
        rows.append(dict(
            session=name, match_generation=gen, round=rnd, source="battle_start",
            modifier=out.get("arena_modifier") or (last.get(key) or {}).get("arena_modifier"),
            enemy_ruler=nxt.get("ruler"), enemy_hp=nxt.get("hp"),
            enemy_board=_slim(board), scouted=bool(scout), scout_board=_slim(scout),
            our_board=_slim(out.get("prev_round_board") or (last.get(key) or {}).get("board")),
            hp_before=out.get("hp_before"), hp_after=out.get("hp_after"), result=out.get("result"),
            opponents_before=_hp(out.get("opponents_hp_before") or panel), opponents_after=_hp(out.get("opponents_hp")),
            manual=bool(out.get("manual")) or key in manual, place=end.get("place"), last_round=end.get("round"),
        ))
    return rows


def apply_verified(rows, path=VERIFIED):
    index = {(r["session"], r["match_generation"], r["round"]): r for r in rows}
    checked = collections.Counter()
    for v in _events(path):
        key = v["session"], v["match_generation"], v["prev_round"]
        truth, row = _slim(v["battle_enemy_board"]), index.get(key)
        if row is None:
            row = dict(session=key[0], match_generation=key[1], round=key[2], modifier=v["arena_modifier"],
                       enemy_hp=None, scouted=False, opponents_before=[], opponents_after=[],
                       manual=bool(v["assisted"]), place=None, last_round=None, result=v["outcome"])
            rows.append(row)
        else:
            a = collections.Counter((u.get("troop_id"), u.get("stars")) for u in row["enemy_board"].values())
            b = collections.Counter((u.get("troop_id"), u.get("stars")) for u in truth.values())
            checked.update(fights=1, exact=a == b, read=sum(a.values()), hit=sum((a & b).values()), true=sum(b.values()))
        row.update(source="verified", enemy_board=truth, our_board=_slim(v["prev_round_board"]),
                   enemy_ruler=v.get("enemy_ruler") or row.get("enemy_ruler"),
                   hp_before=v["hp_before"], hp_after=v["hp_after"])
    return dict(checked)


def _role(tid):
    from mt_data import TROOPS
    return TROOPS[tid].position_role in ("front_tank", "front_bruiser")


def _fight(task):
    from mt_combat import Side
    from mt_sim import SimUnit, simulate_round
    ours, theirs, seed = task
    sides = [[SimUnit(t, s, (r, c), items=(i,) if i else ()) for r, c, t, s, i in b] for b in (ours, theirs)]
    return simulate_round(*sides, seed=seed, context=(Side(), Side())).hp_delta


def compact(rows, fights=60, workers=6, seed=20261222):
    """Freeze usable enemy boards as opponents for the league.

    A row keeps the final board, what our own scout showed before it (misreads included) and
    `power`, the board's strength percentile among enemy boards of the same round.
    Unread units are replaced by a troop of the same role seen in that round.
    """
    import random
    from mt_data import ITEMS, TROOPS, is_board_modifier
    rng = random.Random(seed)
    seen = collections.defaultdict(list)
    for r in rows:
        for cell, u in r["enemy_board"].items():
            if u.get("troop_id") in TROOPS:
                seen[min(r["round"], 8), _role(u["troop_id"])].append(u["troop_id"])
    out = []
    for r in rows:
        board = r["enemy_board"]
        troops = [u for u in board.values() if not is_board_modifier(u.get("troop_id") or "")]
        unread = sum(u.get("troop_id") not in TROOPS for u in troops)
        if len(troops) < min(6, r["round"] + 1) - 1 or unread * 3 > len(troops):
            continue
        final, used = [], {u.get("troop_id") for u in troops}
        for cell, u in sorted(board.items()):
            row, col = map(int, cell.split(","))
            tid, item = u.get("troop_id"), u.get("item_id")
            if tid not in TROOPS and not is_board_modifier(tid or ""):
                pool = seen[min(r["round"], 8), row < 2]
                tid = next((t for t in rng.choices(pool, k=20) if t not in used), rng.choice(pool))
                used.add(tid)
            item = item if item in ITEMS else "unknown_item" if u.get("has_item") else None
            final.append([row, col, tid, int(u.get("stars") or 1), item])
        scout = [[*map(int, c.split(",")), u.get("troop_id"), u.get("stars"), bool(u.get("has_item"))]
                 for c, u in sorted((r.get("scout_board") or {}).items())]
        out.append(dict(session=r["session"], match=r["match_generation"], round=r["round"], ruler=r.get("enemy_ruler"),
                        modifier=r["modifier"], verified=r["source"] == "verified", board=final, scout=scout))
    tasks, owner = [], []
    for i, r in enumerate(out):
        peers = [x["board"] for x in out if min(x["round"], 8) == min(r["round"], 8) and x is not r]
        for _ in range(fights):
            tasks.append((r["board"], rng.choice(peers), rng.randrange(1 << 30)))
            owner.append(i)
    score = [0.0] * len(out)
    with cf.ProcessPoolExecutor(workers) as pool:
        for i, d in zip(owner, pool.map(_fight, tasks, chunksize=200)):
            score[i] += (d > 0) + .5 * (d == 0) + .02 * d
    for r, s in zip(out, score):
        r["_s"] = s
    for rnd in {min(r["round"], 8) for r in out}:
        group = sorted((r for r in out if min(r["round"], 8) == rnd), key=lambda r: r["_s"])
        for k, r in enumerate(group):
            r["power"] = round((k + .5) / len(group), 4)
    for r in out:
        del r["_s"]
    levels = collections.defaultdict(list)
    for r in rows:
        for u in (r.get("scout_board") or {}).values():
            if u.get("card_level"):
                levels[r["session"], r["match_generation"], r["round"]].append(u["card_level"])
    teams = sorted(round(sum(v) / len(v), 2) for v in levels.values() if len(v) >= 3)
    return dict(rules="s12-2026-12-08.1", built="tools.field_boards", card_levels=teams, rows=out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "field" / "boards.jsonl")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--asset", action="store_true", help="also freeze assets/field_s12.json for the league")
    a = ap.parse_args(argv)
    names = sorted(p.name for p in LOGS.iterdir() if p.is_dir())
    with cf.ProcessPoolExecutor(a.workers) as pool:
        rows = [r for part in pool.map(collect_session, names) for r in part]
    reader = apply_verified(rows)
    rows.sort(key=lambda r: (r["session"], r["match_generation"] or 0, r["round"]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")
    if a.asset:
        field = compact(rows, workers=a.workers)
        ASSET.write_text(json.dumps(field, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
        print(json.dumps(dict(asset=len(field["rows"]), card_levels=len(field["card_levels"]),
              rounds=dict(sorted(collections.Counter(r["round"] for r in field["rows"]).items())))))
    print(json.dumps(dict(rows=len(rows), verified=sum(r["source"] == "verified" for r in rows),
                          reader_vs_labels=reader,
                          rounds=dict(sorted(collections.Counter(r["round"] for r in rows).items())))))


if __name__ == "__main__":
    main()
