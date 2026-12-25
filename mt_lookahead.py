"""Plays the best purchases on to the end of the shopping phase before one of them is made.

At a glance the network of mt_planner cannot tell good purchases apart: its errors are as large as the gaps
between them. A Go program (``tools/planner serve``) therefore shops on from each of them hundreds of times,
with random cards and the network's own choices, and returns the mean value of the teams the round ends with.
In the league of recorded rivals that is worth about one trophy a match (docs/MATCH_PLANNER.md), as long as
the bot can carry out the sales it counts on: see ``Planner.sale_seconds``.

    go build -C tools/planner -ldflags "-s -w" -o ../../assets/planner.exe .

``Lookahead.open`` returns None when it cannot be used: no program, ``MT_LOOKAHEAD=0``, or values that differ
from mt_planner. The network then chooses alone, as before.
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import numpy as np

from contracts import BENCH_SIZE
from mt_data import TROOPS
from mt_fast_fight import Helper
from mt_rules import POOL_COPIES_BY_COST

PROGRAM = Path(__file__).resolve().parent / "assets/planner.exe"
THREADS = 4
KEEP, MARGIN = 6, .1            # Purchases compared, and the largest gap to the network's favourite (x30 trophies).
SAMPLES, DROP = 256, 2.         # Rounds played for each; one that is this many standard errors behind is dropped.
ENOUGH = 128                    # With fewer rounds the choice is worse than the network's own.
SECONDS, WAIT_S = .15, 2.       # Time for a decision, and how much later the program counts as broken.
FAILURES = 5                    # It is started again after a failure, but not for ever.
SAME_SECONDS = 2.               # A purchase that is still open is not judged anew for each frame.
LONGEST = 45.                   # Seconds of shopping when the clock cannot be read; the network knows no more.
SEED = 20261224                 # The same cards for every question: equal questions get equal answers.
_ENGINES: dict = {}             # The program of every planner, None when it cannot be used.
_FAILED: dict = {}              # How often it has failed.


class Lookahead(Helper):
    def __init__(self, planner, program: Path = PROGRAM, threads: int = THREADS):
        from mt_planner import BUY_SECONDS, ITEM_SECONDS, SELL_SECONDS
        super().__init__(program, "serve")
        self.keep, self.margin, self.samples = KEEP, MARGIN, SAMPLES
        self.seconds = float(os.environ.get("MT_LOOKAHEAD_SECONDS", SECONDS))
        self._last = None
        game = dict(names=list(planner.names), cost=list(planner.cost),
                    locked=[TROOPS[t].quest_unlock for t in planner.names],
                    traits=[np.flatnonzero(m).tolist() for m in planner.member], unit=planner.unit.tolist(),
                    front=(planner.front > 0).tolist(), trait=planner.trait.tolist(), front_bonus=planner.front_bonus)
        net = dict(A=planner.A.tolist(), B=planner.B.tolist(), C=planner.C.tolist(), D=planner.D)
        if "ready" not in self._ask(dict(game=game, net=net, threads=threads, buy=BUY_SECONDS, sell=SELL_SECONDS,
                                         item=ITEM_SECONDS)):
            raise RuntimeError("planner did not start")

    @classmethod
    def open(cls, planner, threads: int = THREADS) -> "Lookahead | None":
        if os.environ.get("MT_LOOKAHEAD", "1") == "0" or not PROGRAM.is_file():
            return None
        look = None
        try:
            look = cls(planner, threads=threads)
            if look.agrees(planner):
                return look
        except (OSError, RuntimeError, ValueError):
            pass
        if look is not None:
            look.close()
        return None

    def choose(self, planner, state, s: dict, cap: int, modifier: str, held: dict, stop: float, branches):
        """The number of the best purchase, -1 to stop, or None when the network has to choose.

        ``held`` tells the seconds that the sale of each unit takes, None when the bot keeps it: a purchase
        that counts on a sale the bot never makes is worth less than it seems. ``branches`` holds
        (troops sold, what the purchase leaves), see Planner.decide."""
        mine, keep, worn = ([0] * planner.nt for _ in range(3))
        for (t, level), (unit, seconds) in held.items():
            mine[t] += 1 << level if unit.pool_copies is None else unit.pool_copies
            keep[t] |= (seconds is None) << level
            worn[t] |= (seconds is not None and unit.item_id is not None) << level
        options = [[self._leaves(x, sold, mine, keep, worn, s["opaque"]) for x in afters] for sold, afters in branches]
        question = dict(
            round=s["round"], hp=s["hp"], rivals=s["rivals"], fast=s["fast"], extra=max(0, s["extra"]),
            steady=s["steady"], bonus=s["bonus"], cap=s["cap"], room=cap + BENCH_SIZE, rule=modifier or "",
            pool=[POOL_COPIES_BY_COST[c] - int(state.opponent_pool_taken.get(t, 0))
                  for t, c in zip(planner.names, planner.cost)],
            open=[t for t, name in enumerate(planner.names)
                  if not TROOPS[name].quest_unlock or name in state.unlocked_quest_troops],
            stop=stop, options=options, samples=self.samples, drop=DROP, seconds=self.seconds, seed=SEED)
        time = options[0][0]["time"]
        same = repr([v for k, v in question.items() if k not in ("options", "stop")]
                    + [dict(x, time=0) for o in options for x in o])
        if self._last and self._last[0] == same and (
                self._last[2]["best"] < 0 or abs(self._last[1] - time) < SAME_SECONDS):
            return self._last[2]
        try:
            answer = self._ask(question, self.seconds + WAIT_S)
        except RuntimeError as exc:
            self.close()
            _FAILED[planner] = _FAILED.get(planner, 0) + 1
            again = _FAILED[planner] < FAILURES
            if again:
                _ENGINES.pop(planner, None)
            else:
                _ENGINES[planner] = None
            print(f"Lookahead: {exc}, the network chooses alone{' until it runs again' if again else ' from now on'}",
                  file=sys.stderr, flush=True)
            return None
        if answer["late"] and max(answer["samples"]) < ENOUGH:
            return None
        self._last = same, time, answer
        return answer

    @staticmethod
    def _leaves(x, sold, mine, keep, worn, opaque) -> dict:
        mine, keep, worn = list(mine), list(keep), list(worn)
        for sale in sold:
            mine[sale.troop] = max(0, mine[sale.troop] - (1 << sale.level))
            worn[sale.troop] &= ~(1 << sale.level)
        mine[x.troop] += 1
        for level in range(x.level, 3):     # An item stays on the unit that merges.
            if x.roster[x.troop] >> level & 1:
                break
            for has in (keep, worn):
                if has[x.troop] >> level & 1:
                    has[x.troop] = has[x.troop] & ~(1 << level) | 2 << level
        return dict(m=list(x.roster), mine=mine, keep=keep, worn=worn,
                    units=sum(m.bit_count() for m in x.roster) + opaque,
                    elixir=x.elixir, charges=x.charges, merged=x.merged, time=min(x.time, LONGEST))

    def agrees(self, planner) -> bool:
        """The values of some hands, the same as in mt_planner."""
        r = random.Random(7)
        for _ in range(12):
            s = dict(round=r.randint(1, 11), hp=r.randint(1, 10), rivals=sorted((r.randint(0, 10) for _ in range(3)), reverse=True),
                     fast=r.randint(0, 4), extra=r.randint(0, 1), steady=r.randint(0, 5), bonus=r.choice((0, .38, 1.2)),
                     charges=r.choice((0, 0, 7)), cap=r.randint(2, 7), opaque=r.randint(0, 1))
            roster = [0] * planner.nt
            for t in r.sample(range(planner.nt), r.randint(1, 9)):
                roster[t] = r.randint(1, 15)
            elixir, left = r.randint(0, 25), r.uniform(0, 40)
            row = np.zeros((1, planner.A.shape[0]), np.float32)
            planner._row(row[0], tuple(roster), s, elixir=elixir, time=left)
            nothing = [0] * planner.nt
            answer = self._ask(dict(s, room=9, rule="", pool=nothing, open=[], samples=0, stop=0, options=[[dict(
                m=roster, mine=nothing, keep=nothing, worn=nothing,
                units=sum(m.bit_count() for m in roster) + s["opaque"],
                elixir=elixir, charges=s["charges"], merged=0, time=left)]]))
            if abs(answer["net"][0] - float(planner.values(row)[0])) > 1e-4:
                return False
        return True


def engine(planner) -> Lookahead | None:
    """The program for this planner, started at the first call, or None."""
    if planner not in _ENGINES:
        _ENGINES[planner] = Lookahead.open(planner, threads=int(os.environ.get("MT_LOOKAHEAD_THREADS", THREADS)))
    return _ENGINES[planner]
