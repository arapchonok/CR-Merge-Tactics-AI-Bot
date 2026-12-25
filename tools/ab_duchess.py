"""Paired A/B for Dagger Duchess: seat 0 plays Duchess with the new Duchess logic vs the legacy logic.

Same seeds, same opponents (3 default brains: Empress, Empress, rotating 4th ruler).
Usage: python -m tools.ab_duchess --games 200 --workers 8
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mt_brain import BrainTuningConfig, RoyaleKingBrain  # noqa: E402
from mt_league_env import FourPlayerLobbyEnv  # noqa: E402
from mt_rules import SIM_TO_REAL_TIME, fast_win  # noqa: E402
from mt_sim import TICKS_PER_SECOND  # noqa: E402
from tools.train_selfplay import scenario_for_game, seat_for_game, _score_seat_fitness  # noqa: E402


class _AuditedLobby(FourPlayerLobbyEnv):
    """Observe actual combat, quest rolls and choices without re-simulating the match."""

    def __init__(self, *args, audited_seat=0, **kwargs):
        self.events = []
        self.audited_seat = audited_seat
        super().__init__(*args, **kwargs)

    def _apply_combat_start_and_combat_elixir(self, rt, **kwargs):
        if rt is self.seats[self.audited_seat]:
            # Keep raw engine seconds for older reports. The quest uses estimated real time.
            raw, ticks = kwargs.get("elapsed_seconds"), kwargs["ticks"]
            seconds = raw if raw is not None else ticks / TICKS_PER_SECOND
            self.events.append(dict(event="combat", round=rt.state.round_number, won=kwargs["won"],
                                    seconds=raw, ticks=ticks,
                                    seconds_real_estimate=seconds * SIM_TO_REAL_TIME,
                                    fast_win=fast_win(kwargs["won"], seconds)))
        super()._apply_combat_start_and_combat_elixir(rt, **kwargs)

    def _sample_quest_pair(self, rt, tier_idx):
        pair = super()._sample_quest_pair(rt, tier_idx)
        if rt is self.seats[self.audited_seat]:
            self.events.append(dict(event="offer", round=rt.state.round_number, tier=tier_idx + 1,
                                    options=pair, fast_wins=rt.fast_rounds_won))
        return pair

    def _apply_quest_reward(self, rt, reward_id):
        super()._apply_quest_reward(rt, reward_id)
        if rt is self.seats[self.audited_seat]:
            self.events.append(dict(event="claim", round=rt.state.round_number, tier=rt.quests_claimed,
                                    reward=rt.state.chosen_quests[-1]))


def _play(task: tuple[int, int, str, bool]):
    g_i, seed, ruler, logic = task
    mod, r4 = scenario_for_game(g_i)
    cfg = BrainTuningConfig()
    seat = seat_for_game(g_i)
    brains = [RoyaleKingBrain(tuning=cfg, duchess_logic=logic, search_budget_ms=0)] + [
        RoyaleKingBrain(tuning=cfg, search_budget_ms=0) for _ in range(3)
    ]
    rulers = [ruler, "spirit_empress", "spirit_empress", r4]
    brains[0], brains[seat] = brains[seat], brains[0]
    rulers[0], rulers[seat] = rulers[seat], rulers[0]
    env = _AuditedLobby(
        brains, audited_seat=seat,
        rulers=tuple(rulers),
        arena_modifier=mod,
        seed=int(seed),
    )
    t0 = time.perf_counter()
    s0 = env.run_match().seat_stats[seat]
    return (seed, ruler, logic, _score_seat_fitness(s0), s0.placement, time.perf_counter() - t0,
            s0.fast_rounds_won, s0.quests_offered, s0.quests_completed, env.events)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--audit", type=Path, help="Write combat times, quest offers and claimed rewards per match (JSONL)")
    ap.add_argument("--seed0", type=int, default=7_000_000)
    ap.add_argument(
        "--arms",
        default="duchess_new,duchess_legacy,empress",
        help="Comma list of arms: duchess_new, duchess_legacy, empress.",
    )
    args = ap.parse_args()
    arm_defs = {
        "duchess_new": ("dagger_duchess", True),
        "duchess_legacy": ("dagger_duchess", False),
        "empress": ("spirit_empress", True),
    }
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not arms or args.games < 1 or any(a not in arm_defs for a in arms):
        ap.error("Select at least one valid arm and one game")
    seeds = [args.seed0 + 7919 * i for i in range(args.games)]
    tasks = [(i, s, *arm_defs[a]) for a in arms for i, s in enumerate(seeds)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(_play, tasks, chunksize=2)
    by: dict[str, dict[int, tuple[float, int, float, int, int, int]]] = {a: {} for a in arms}
    if args.audit:
        args.audit.parent.mkdir(parents=True, exist_ok=True)
        with args.audit.open("w", encoding="utf-8") as out:
            for task, row in zip(tasks, rows):
                i, seed, ruler, logic = task
                mod, opponent = scenario_for_game(i)
                print(json.dumps(dict(seed=seed, seat=seat_for_game(i), ruler=ruler, duchess_logic=logic, modifier=mod,
                                      opponent=opponent, placement=row[4], fast_wins=row[6],
                                      offered=row[7], claimed=row[8], events=row[9])), file=out)
    for seed, ruler, logic, fit, place, dt, fast, offered, claimed, events in rows:
        for a in arms:
            if arm_defs[a] == (ruler, logic):
                by[a][seed] = (fit, place, dt, fast, offered, claimed)
    for a in arms:
        v = list(by[a].values())
        n = len(v)
        print(
            f"{a:15s}: fit={sum(x[0] for x in v)/n:+.3f} 1st={sum(x[1]==1 for x in v)/n:.1%} "
            f"top2={sum(x[1]<=2 for x in v)/n:.1%} avg_place={sum(x[1] for x in v)/n:.2f} "
            f"sec/match={sum(x[2] for x in v)/n:.1f} fast_wins={sum(x[3] for x in v)} "
            f"offered={sum(x[4] for x in v)} claimed={sum(x[5] for x in v)} "
            f"matches_by_rewards={[sum(x[5] == k for x in v) for k in range(4)]}"
        )
    base = "duchess_legacy" if "duchess_legacy" in arms else arms[-1]
    for a in arms:
        if a == base:
            continue
        d = [by[a][s][0] - by[base][s][0] for s in seeds]
        m = sum(d) / len(d)
        sd = math.sqrt(sum((x - m) ** 2 for x in d) / max(1, len(d) - 1))
        se = sd / math.sqrt(len(d))
        print(f"paired diff ({a} - {base}) = {m:+.3f} +/- {se:.3f}  (n={len(d)}, z={m/se if se else 0:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
