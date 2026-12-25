"""Replay labelled late fights, compare forced quest branches and distil a formation shortlist.
Run with python -m tools.late_lab. All outputs are experimental and isolated from live weights.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import combinations
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import mean

from contracts import HexCoord, OwnedUnit, MatchShadowState
from copy import deepcopy
from mt_brain import RoyaleKingBrain
from mt_combat import Side, fight
from mt_data import TROOPS
from mt_late import FEATURES, carry_of, features, move
from mt_league_env import FourPlayerLobbyEnv
from tools.fit_combat import rows_to_examples

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/late_lab"


def alternatives(team, tiles):
    yield "keep", team
    carry = carry_of(team)
    if carry is None:
        return
    row, col = carry.coord
    fixed = {u.coord for u in team if u.is_building}
    for c in range(5):
        if col != c and (row, c) not in fixed:
            yield f"{row},{col}->{row},{c}", move(team, carry.coord, (row, c), tiles)


def quest_branches(ex, seed, hp):
    """Stress cases with zero cash, constant enemy and no shop refresh. No implied natural offers."""
    troops = [u for u in ex.ours if not u.is_building]
    if len(troops) != 6:
        return
    env = FourPlayerLobbyEnv([RoyaleKingBrain(load_default_nnue=False, duchess_search=False)
                               for _ in range(4)], seed=seed, rulers=("dagger_duchess",)*4,
                              arena_modifier=ex.modifier)
    env.special_tiles = {HexCoord(*k): v for k, v in ex.our_tiles}
    ready = next(t for t, spec in TROOPS.items() if not spec.quest_unlock and t not in ex.our_troops)
    match = next((u.troop_id for u in troops if u.stars == 3), None)
    for name, reward, reserve in (("empty", "hidden_recruit", False),
                                  ("ready", "hidden_recruit", True),
                                  ("copy", f"{match}_3star" if match else None, False),
                                  ("copy_ready", f"{match}_3star" if match else None, True)):
        if not reward:
            continue
        for arm in ("team_size", reward):
            # Reset all lobby/brain state between arms, including the shared pool and RNG.
            branch = deepcopy(env)
            seat = branch.seats[0]
            seat.state = st = MatchShadowState(ruler=ex.ruler, round_number=ex.prev_round,
                                               player_hp=hp, team_cap=6, arena_modifier=ex.modifier,
                                               special_tiles=dict(branch.special_tiles),
                                               board={HexCoord(*u.coord): OwnedUnit(u.troop_id, u.stars,
                                                        u.items[0] if u.items else None) for u in ex.ours})
            st.unlocked_quest_troops.update(t for t in ex.our_troops if TROOPS[t].quest_unlock)
            if reserve:
                st.bench[0] = OwnedUnit(ready, 2)
            seat.elixir = 0
            seat.shop_tids = [None] * 3
            seat.quests_claimed = 2
            seat.pending_quests = [("team_size", reward)]
            obs = branch._build_observation(seat, round_number=ex.prev_round, next_opp_seat=1,
                                            time_left=15, scouted_seat=None)
            chosen = seat.brain.choose_action(obs, st).quest_index
            seat.pending_quests.clear()
            branch._apply_quest_reward(seat, arm)
            branch._execute_deploy_turn(seat, ex.prev_round, 1)
            yield name, arm, chosen, tuple(branch._to_sim_units(seat)), st.team_cap


def evaluate(task):
    row, seed, n = task
    ex, = rows_to_examples([row])
    hp = row["hp_before"]
    tiles = dict(ex.our_tiles)
    ours = tuple(replace(u, tile=tiles.get(u.coord)) for u in ex.ours)
    # Preserve unidentified equipment as a sampled item in both branches.
    enemy = ex.enemy
    ctx = (Side(ex.ruler), Side(ex.enemy_ruler))
    def score(board):
        combats = [fight(board, enemy, seed=seed+j, context=ctx, modifier=ex.modifier,
                         traits=(dict(ex.our_traits), None), tiles=(tiles, None)) for j in range(n)]
        win = mean(.5 if f.hp_delta == 0 else float(f.win) for f in combats)
        lethal = mean(float(f.hp_delta <= -hp) for f in combats)
        margin = mean(f.hp_delta for f in combats)
        return dict(win=win, lethal=lethal, margin=margin, value=win - .5*lethal + .03*margin)

    options = [dict(move=k, x=features(b, enemy), **score(b)) for k, b in alternatives(ours, tiles)]
    quests = [dict(case=k, reward=arm, chosen=chosen, cap=cap,
                   deployed=sum(not u.is_building for u in b), **score(b))
              for k, arm, chosen, b, cap in quest_branches(ex, seed, hp)]
    return dict(sample_id=ex.sample_id, session=ex.session, hp=hp, seed=seed,
                real=ex.real_win, options=options, quests=quests)


def train(rows):
    import numpy as np
    pairs = [(r["session"], np.subtract(a["x"], b["x"]), a["value"] - b["value"])
             for r in rows for a, b in combinations(r["options"], 2)]
    if not pairs or len({s for s, _, _ in pairs}) < 2:
        raise ValueError("Need alternatives from multiple sessions")
    def fit(sub):
        x = np.asarray([a for _, a, _ in sub])
        y = np.asarray([v for _, _, v in sub])
        return np.linalg.solve(x.T @ x + 20*np.eye(x.shape[1]), x.T @ y)

    correct, gaps, changes = [], [], []
    for session in sorted({s for s, _, _ in pairs}):
        w = fit([p for p in pairs if p[0] != session])
        for s, dx, dy in pairs:
            if s == session and abs(dy) >= .10:
                correct.append(float((dx @ w)*dy > 0))
        for r in rows:
            if r["session"] == session:
                opts = r["options"]
                choice = max(opts, key=lambda a: np.dot(a["x"], w))
                changes.append(choice["value"] - opts[0]["value"])
                gaps.append(max(a["value"] for a in opts)-choice["value"])
    return dict(features=FEATURES, weights=fit(pairs).tolist(), pairs=len(pairs), decisive=len(correct),
                loso_agreement=mean(correct) if correct else None, loso_gain=mean(changes),
                loso_regret=mean(gaps))


def report(rows):
    quests = {}
    for case in ("empty", "ready", "copy", "copy_ready"):
        paired = [[q for q in r["quests"] if q["case"] == case] for r in rows]
        paired = [p for p in paired if p]
        if paired:
            quests[case] = dict(n=len(paired),
                                adaptive_win=mean((b if a["chosen"] else a)["win"] for a,b in paired),
                                adaptive_lethal=mean((b if a["chosen"] else a)["lethal"] for a,b in paired),
                                chose_recruit=sum(a["chosen"] == 1 for a,b in paired),
                                filled=sum(a["deployed"] == a["cap"] for a,b in paired),
                                plus_win=mean(a["win"] for a,b in paired),
                                recruit_win=mean(b["win"] for a,b in paired),
                                plus_lethal=mean(a["lethal"] for a,b in paired),
                                recruit_lethal=mean(b["lethal"] for a,b in paired))
    return dict(quests=quests, positions=len(rows), sessions=len({r["session"] for r in rows}),
                formations=sum(len(r["options"]) for r in rows),
                brier=mean((r["options"][0]["win"]-r["real"])**2 for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "runs/combat_dataset_v3/verified.jsonl")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.workers, args.samples) < 1:
        parser.error("workers and samples must be positive")
    data = [json.loads(l) for l in args.dataset.read_text(encoding="utf-8").splitlines() if l.strip()]
    from tools.combat_data_v3 import is_sealed_holdout
    if any(is_sealed_holdout(r["sample_id"].split("/")[0]) for r in data):
        raise ValueError("Sealed sample id in training data")
    rows_to_examples(data)  # reject sealed sessions before filtering
    jobs = [(r, 8300000 + i*args.samples, args.samples) for i,r in enumerate(data)
            if r["prev_round"] >= 5 and r["ruler"] == "dagger_duchess" and r["real_win"] is not None]
    with get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(evaluate, jobs)
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "positions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
    ranker = train(rows)
    summary = dict(samples=args.samples, **report(rows), ranker=ranker)
    for name, obj in (("report", summary), ("ranker.candidate", ranker)):
        (args.out / (name+".json")).write_text(json.dumps(obj, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
