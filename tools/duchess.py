"""Local-only audit, frame replay and paired policy benchmark. Never opens a game window."""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from mt_rules import VERSION

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "runs/flight_recorder"


def records(session):
    for line in (session / "telemetry.jsonl").read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            yield json.loads(line)


def _sold_identity_known(event):
    """The reserve and the desired shop card can be different identities."""
    slot = event.get("bench_slot")
    if slot is None:
        match = re.match(r"sell_bench B(\d+)\b", event.get("action_detail", ""))
        if match is None:
            return None
        slot = int(match[1])
    bench = (event.get("before") or {}).get("bench") or []
    if not 0 <= slot < len(bench):
        return None
    return bool(bench[slot] and bench[slot][0] not in ("unknown", None, ""))


def _waits_until_battle(events):
    """Review candidates, not proof of deadlock. Scouting alone does not spend elixir."""
    waiting = {}
    for e in events:
        key = (e.get("match_generation"), e.get("round"))
        event = e.get("event")
        if event == "manual_input" or e.get("manual") or (
            event == "action" and e.get("action") not in ("scout_opponent", "return_from_scout")
        ):
            waiting.pop(key, None)
        elif event == "wait":
            flags = e.get("screen_flags") or {}
            if (e.get("elixir") or 0) >= 5 and (flags.get("time_left") or 0) >= 8:
                waiting[key] = e
            else:
                waiting.pop(key, None)
        elif event == "keyframe" and e.get("category") == "battle_start":
            start = waiting.pop(key, None)
            if not start or start.get("mono_ts") is None or e.get("mono_ts") is None:
                continue
            seconds = round(e["mono_ts"] - start["mono_ts"], 2)
            if seconds >= 8:
                yield dict(match_generation=key[0], round=key[1], elixir=start["elixir"],
                           shop=start["screen_flags"].get("raw_shop"), seconds=seconds,
                           battle_frame=e.get("file"))


def audit(session):
    events = list(records(session))
    counts = Counter(e.get("event") for e in events)
    actions = [e for e in events if e.get("event")=="action"]
    sales = [e for e in actions if e.get("action")=="sell_bench"]
    identity = Counter(_sold_identity_known(e) for e in sales)
    from tools.combat_data import assisted_matches, recorded_place
    from collections import defaultdict
    posts = defaultdict(list)
    for e in events:
        if e.get("event") == "keyframe" and e.get("category") == "post_match":
            posts[e.get("match_generation"), e.get("round")].append(e)
    results, recovered = {}, {}
    for e in events:
        if e.get("event") != "match_end" or e.get("placement_signal") == "play_again_after_leave":
            continue
        gen = e.get("match_generation")
        place, source = recorded_place(session, e, posts[gen, e.get("round")])
        if place:
            results[gen] = place
            if source:
                recovered[gen] = source
    manual = {gen for _, gen in assisted_matches(events, session.name)}
    clean = [v for k, v in results.items() if k not in manual]
    started = {e["match_generation"] for e in actions if e.get("match_generation") is not None}
    ended = {e.get("match_generation") for e in events if e.get("event") == "match_end"}
    resynced = {e.get("match_generation") for e in events if e.get("event") == "manual_input"}
    scout = {}
    ages = []
    scouts = cells = missing = complete = 0
    for e in events:
        if e.get("event") != "keyframe":
            continue
        key = (e.get("match_generation"), e.get("round"))
        if e.get("category") == "scout_enemy_item":
            scouts += 1
            board = e.get("scouted_board") or {}
            unknown = sum(not unit.get("troop_id") or unit["troop_id"] == "unknown"
                          for unit in board.values())
            cells += len(board)
            missing += unknown
            complete += int(bool(board) and not unknown)
            if board and e.get("opponent_slot") is not None and e.get("mono_ts") is not None:
                scout[key+(e["opponent_slot"],)] = e["mono_ts"]
        elif e.get("category") == "battle_start":
            last = scout.get(key+(e.get("next_opponent_slot"),))
            if last is not None and e.get("mono_ts") is not None and e["mono_ts"] >= last:
                ages.append(round(e["mono_ts"]-last, 2))
    return dict(session=session.name, mixed=bool(manual),
                assisted_generations=sorted(results.keys() & manual), recovered=recovered, frames=counts["keyframe"],
                actions=len(actions), sells=len(sales), unknown_sells=identity[False],
                unverifiable_sells=identity[None],
                unknown_sale_targets=sum("to afford unknown" in e.get("reason", "") for e in sales),
                places=list(results.values()), unassisted_candidates=clean,
                generations_without_end=sorted(started - ended),
                resync_only_generations=sorted((results.keys() & resynced) - manual),
                waits_until_battle=list(_waits_until_battle(events)),
                unconfirmed_drags=counts["unconfirmed_drag"], uncertain_drags=counts["uncertain_drag"],
                bench_conflicts=counts["bench_conflict"],
                scouts=dict(frames=scouts, cells=cells, missing_ids=missing,
                            frames_without_missing_ids=complete),
                statuses=dict(Counter(e.get("status") for e in events if e.get("event")=="action_result")),
                hp_reversals=sum((e.get("hp_delta") or 0)>0 for e in events if e.get("event")=="round_outcome"),
                scout_ages_s=ages)


def replay(session, number):
    import cv2
    from contracts import HexCoord, OwnedUnit, MatchShadowState, ScreenMode
    from mt_vision import ScreenReader
    from mt_brain import RoyaleKingBrain
    from mt_actions import visible
    reader = ScreenReader()
    brain = RoyaleKingBrain(load_default_nnue=False, duchess_search=True, search_budget_ms=0)
    events = list(records(session))
    ev = next(e for e in events if e.get("event")=="keyframe" and e.get("file","").startswith(f"frames/f{number:04d}_"))
    def read(e):
        frame = cv2.imread(str(session / e["file"]))
        if frame is None:
            raise FileNotFoundError(e["file"])
        return reader.read(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    state = MatchShadowState(ruler="dagger_duchess", round_number=ev["round"])
    last = None
    age = None
    for e in events:
        if e is ev:
            break
        if e.get("match_generation") != ev["match_generation"] or e.get("round") != ev["round"]:
            continue
        if e.get("board") and e.get("mono_ts", 0) < ev["mono_ts"]:
            last = e
        if e.get("category") == "scout_enemy_item" and e.get("opponent_slot") is not None:
            from dataclasses import replace
            age = ev["mono_ts"]-e["mono_ts"]
            brain.remember_scout(replace(read(e), scout_age=age), state, e["opponent_slot"])
            state.scouted_slots_this_round.add(e["opponent_slot"])
    obs = read(ev)
    state.player_hp = obs.player_hp or (last or {}).get("hp",10)
    state.team_cap = obs.team_cap or (last or {}).get("team_cap",2)
    state.arena_modifier = obs.arena_modifier or (last or {}).get("arena_modifier")
    purchased = any(e.get("event") == "action" and e.get("action") == "buy_shop"
                    and e.get("match_generation") == ev["match_generation"] and e.get("round") == ev["round"]
                    and e["mono_ts"] < ev["mono_ts"] for e in events)
    state.first_choice_available = state.arena_modifier == "first_choice" and not purchased
    state.first_free_available = state.arena_modifier == "first_free" and not purchased
    state.card_levels = {s.troop_id: s.card_level for s in (*obs.board_slots.values(), *obs.bench_slots)
                         if s.occupied and s.troop_id and s.card_level}
    state.special_tiles = obs.special_tiles
    state.inventory_item_id = obs.inventory_item_id
    if obs.mode == ScreenMode.DEPLOY:
        for c, sr in obs.board_slots.items():
            if sr.occupied:
                old = (last or {}).get("board",{}).get(f"{c.row},{c.col}",{})
                item = old.get("item_id") if old.get("troop_id")==sr.troop_id and sr.has_item else None
                state.board[c] = OwnedUnit(sr.troop_id or "unknown", sr.stars or 1, item)
        for i,sr in enumerate(obs.bench_slots):
            if sr.occupied:
                state.bench[i] = OwnedUnit(sr.troop_id or "unknown", sr.stars or 1)
    action = brain.choose_action(obs, state)
    return dict(frame=ev["file"], original=ev.get("action_detail"), visible=visible(obs),
                bench_full=obs.bench_full_banner, new=asdict(action), search=brain.last_search,
                reconstruction="frame plus prior same-round item and scout evidence")


def play_pair(task):
    from mt_brain import RoyaleKingBrain, BrainTuningConfig
    from mt_league_env import FourPlayerLobbyEnv, TRAINING_ARENA_MODIFIERS
    from tools.train_selfplay import lobby_rulers, seat_for_game
    idx, seed, *rest = task
    candidate = "search"
    previous = None
    if len(rest) == 1:
        if isinstance(rest[0], str):
            candidate = rest[0]
        else:
            previous = rest[0]
    elif len(rest) >= 2:
        candidate, previous = rest[0], rest[1]
    s = idx % 4 if previous is not None and previous.get("seat") == idx % 4 else seat_for_game(idx)
    rulers_list = list(lobby_rulers(idx))
    rulers_list[0], rulers_list[s] = rulers_list[s], rulers_list[0]
    rulers = tuple(rulers_list)
    arena = TRAINING_ARENA_MODIFIERS[idx%20]
    row = dict(seed=seed, seat=s, arena=arena, rulers=rulers)
    if previous is not None:
        if any(previous[key] != value for key, value in dict(row, rulers=list(rulers)).items()):
            raise ValueError(f"Different historical matchup at index {idx}")
        row["baseline"] = previous["candidate"]
    for name in (("candidate",) if previous is not None else ("baseline", "candidate")):
        if candidate == "merge_v2":
            brains = [RoyaleKingBrain(tuning=BrainTuningConfig(), load_default_nnue=False,
                                      duchess_search=(i==s),
                                      merge_v2=(name=="candidate" and i==s),
                                      search_budget_ms=0)
                      for i in range(4)]
        else:
            brains = [RoyaleKingBrain(tuning=BrainTuningConfig(), load_default_nnue=False,
                                      duchess_search=(name=="candidate" and i==s),
                                      merge_v2=False,
                                      search_budget_ms=0)
                      for i in range(4)]
        match = FourPlayerLobbyEnv(brains, rulers=rulers, arena_modifier=arena, seed=seed)
        t = time.perf_counter()
        stats = match.run_match().seat_stats[s]
        row[name] = dict(place=stats.placement, fast=stats.fast_rounds_won, quests=stats.quests_completed,
                         first_3star_round=stats.first_3star_round,
                         seconds=round(time.perf_counter()-t, 3))
    return row


def benchmark(n, seed, workers, reference=None, candidate="search"):
    from tools.train_selfplay import placement_gate
    tasks = [(i, seed+i*131, candidate) for i in range(n)]
    if reference:
        archive = json.loads(reference.read_text(encoding="utf-8-sig"))
        if archive.get("rules") != VERSION or len(archive["pairs"]) < n:
            raise ValueError("Reference must cover this ruleset and all requested games")
        tasks = [(*t, archive["pairs"][i]) for i, t in enumerate(tasks)]
    if workers == 1:
        rows = list(map(play_pair, tasks))
    else:
        with ProcessPoolExecutor(workers) as pool:
            rows = []
            for row in pool.map(play_pair, tasks):
                rows.append(row)
                if len(rows) % 50 == 0:
                    import sys
                    print(f"{len(rows)}/{n} pairs", file=sys.stderr, flush=True)
    a, b = [{r["seed"]:r[arm]["place"] for r in rows} for arm in ("candidate","baseline")]
    metrics = {}
    for k in (1, 2):
        changes = [int(a[s]<=k)-int(b[s]<=k) for s in a]
        mean = statistics.mean(changes)
        se = statistics.stdev(changes)/math.sqrt(n) if n>1 else None
        metrics[f"top{k}"] = dict(candidate=statistics.mean(p<=k for p in a.values()),
                                    baseline=statistics.mean(p<=k for p in b.values()), delta=mean,
                                    paired_lower95=mean-1.645*se if se is not None else None)
    cand_3s = [r["candidate"].get("first_3star_round") for r in rows
               if r["candidate"].get("first_3star_round") is not None]
    base_3s = [r["baseline"].get("first_3star_round") for r in rows
               if r["baseline"].get("first_3star_round") is not None]
    metrics["first_3star_round"] = dict(
        candidate=round(statistics.mean(cand_3s), 3) if cand_3s else None,
        baseline=round(statistics.mean(base_3s), 3) if base_3s else None,
        candidate_rate=round(len(cand_3s) / n, 4),
        baseline_rate=round(len(base_3s) / n, 4),
    )
    # A previous archive can share the season tag but use another simulator,
    # calibration, or opposing policy. Only side-by-side runs qualify for release.
    return dict(candidate=candidate, games_per_arm=n, comparison="historical" if reference else "paired",
                pass_gate=not reference and placement_gate({"places":a}, {"places":b}),
                metrics=metrics, pairs=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["audit-session", "replay-decision", "benchmark-duchess"])
    parser.add_argument("--session", help="Session name or glob. Audit defaults to the latest recorded day.")
    parser.add_argument("--frame", type=int, default=741)
    parser.add_argument("--games", type=int, default=1200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=122026)
    parser.add_argument("--candidate", choices=["search", "merge_v2"], default="search",
                        help="Candidate policy arm for benchmark-duchess.")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--reference", type=Path, help="Compare against the saved candidate on identical seeds, seats and arenas")
    args = parser.parse_args()
    if args.command=="benchmark-duchess":
        report = benchmark(max(1, args.games), args.seed, max(1,args.workers), args.reference, args.candidate)
        if args.reference:
            report["historical_candidate"] = str(args.reference)
    else:
        pattern = args.session or ("session_????????_??????" if args.command=="audit-session"
                                   else "session_*")
        sessions = sorted(p for p in LOGS.glob(pattern) if (p/"telemetry.jsonl").is_file())
        if not sessions:
            parser.error("No recording matches --session")
        if args.command=="audit-session" and not args.session:
            sessions = [s for s in sessions if s.name[:17] == sessions[-1].name[:17]]
        if args.command=="replay-decision":
            report = replay(sessions[-1], args.frame)
        else:
            reports = [audit(p) for p in sessions]
            ages = [t for row in reports for t in row["scout_ages_s"]]
            report = dict(sessions=reports, median_scout_age_s=statistics.median(ages) if ages else None,
                          places=dict(Counter(v for r in reports for v in r["places"])),
                          unassisted_places=dict(Counter(v for r in reports for v in r["unassisted_candidates"])),
                          **{k:sum(r[k] for r in reports) for k in ("actions","frames","sells","unknown_sells","unverifiable_sells","unknown_sale_targets","unconfirmed_drags")})
    report["rules"] = VERSION
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != "pairs"},indent=2))


if __name__ == "__main__":
    main()
