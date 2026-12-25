"""League against recorded opponents.

`FourPlayerLobbyEnv` seats four copies of our own logic. Its late boards are weaker than the
boards met in real matches, so a policy can look strong there and still lose live.
`FieldLobbyEnv` keeps one policy seat and fills the other three from `assets/field_s12.json`
(built by `tools.field_boards`). Every round a rival fields a board that a real player fielded
in that round. Its strength follows a persistent hidden skill, matched to repeated encounters.

The policy seat pays recorded time costs and loses some inputs. Its scouts show what the reader
showed live, misreads included. Card levels of both sides follow the recorded ones.
"""
from __future__ import annotations

import bisect
import json
import math
import random
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist
from typing import Any, Collection

from contracts import ActionKind as K, HexCoord, OwnedUnit, SlotReading
from mt_actions import is_board_sale
from mt_data import TROOPS, is_board_modifier
from mt_league_env import FourPlayerLobbyEnv, TRAINING_ARENA_MODIFIERS, _unit_copies
from mt_rules import QUESTS

ASSET = Path(__file__).with_name("assets") / "field_s12.json"
LAST_ROUND = 8                 # Rounds 8 and later share one group of boards.
# 156 pairs of boards of one opponent, Dec 14-22: correlation 0.5 / 0.47 / 0.48 at a distance of
# 1 / 2 / 3 rounds, 0.17 later.
PERSISTENCE = .5
# Rivals grow with our trophies. Boards of Dec 21-22 stand at the 61st percentile of their rounds
# on average (109 boards; 44th for Dec 12-13). The shift, in standard deviations, reproduces it.
RIVAL_SHIFT = .4
# From recordings, the median over our 21 troops.
OUR_CARD_LEVEL = 12

# Live execution, 414 rounds of Dec 15-22 without manual input.
DEPLOY_SECONDS = {1: 13, 2: 20, 3: 25, 4: 30, 5: 35, 6: 40}     # 45 later
ACTION_SECONDS = {
    K.BUY_SHOP: .67, K.SELL_BENCH: .82, K.BENCH_TO_BOARD: 1.4, K.BOARD_TO_BENCH: 1.4,
    K.MOVE_ON_BOARD: 1.0, K.SCOUT_OPPONENT: .43, K.EQUIP_ITEM: .78, K.UNEQUIP_ITEM: .79,
    K.CHOOSE_QUEST: 0.,        # Quests are answered during the fight.
}
ACTION_FAILURE = {
    K.BUY_SHOP: .02, K.SELL_BENCH: .005, K.BENCH_TO_BOARD: .03, K.BOARD_TO_BENCH: .03,
    K.MOVE_ON_BOARD: .01, K.SCOUT_OPPONENT: .003, K.EQUIP_ITEM: .015, K.UNEQUIP_ITEM: .005,
}
# The bot idles after its shopping and looks again when this much time is left.
SECOND_LOOK_AT = 8.0
# A rival adds 2.2 copies between our first and last scout of a round (196 pairs, 20 s apart).
EARLY_SCOUT_DEFICIT = 2.2

_N = NormalDist()


@lru_cache(maxsize=2)
def load_field(path: str = str(ASSET)) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf8"))


def field_sessions(path: str = str(ASSET)) -> tuple[str, ...]:
    return tuple(sorted({r["session"] for r in load_field(path)["rows"]}))


def split_sessions(path: str = str(ASSET)) -> tuple[frozenset[str], frozenset[str]]:
    """Development and check opponents share no session. Every third session is for checks."""
    names = field_sessions(path)
    check = frozenset(names[2::3])
    return frozenset(names) - check, check


@lru_cache(maxsize=16)
def _groups(path: str, sessions: frozenset[str] | None):
    rounds: dict[int, list] = {r: [] for r in range(1, LAST_ROUND + 1)}
    for row in load_field(path)["rows"]:
        if sessions is None or row["session"] in sessions:
            rounds[min(LAST_ROUND, row["round"])].append(row)
    for r, rows in rounds.items():
        rows.sort(key=lambda x: (x["power"], x["session"], x["match"]))
        if len(rows) < 5:
            raise ValueError(f"Only {len(rows)} recorded boards for round {r}")
    return {r: (tuple(x["power"] for x in rows), tuple(rows)) for r, rows in rounds.items()}


class FieldLobbyEnv(FourPlayerLobbyEnv):
    """One policy seat against three rivals with recorded boards."""

    def __init__(self, brain: Any, *, seat: int = 0, ruler: str = "dagger_duchess",
                 arena_modifier: str | None = None, seed: int = 42, max_rounds: int = 11,
                 sessions: Collection[str] | None = None, execution: bool = True,
                 card_level: int | None = OUR_CARD_LEVEL, rival_shift: float = RIVAL_SHIFT,
                 path: str = str(ASSET), **options) -> None:
        # Separate streams: our purchases must not change who we meet or which boards they bring.
        self.field_seed = seed
        self.field_rng = random.Random(f"field:{seed}")
        self.turn_rng = random.Random(f"turn:{seed}")
        self.hero, self.execution, self.rival_shift = seat, execution, rival_shift
        self.groups = _groups(path, None if sessions is None else frozenset(sessions))
        rulers = [self.field_rng.choice(sorted(QUESTS)) for _ in range(4)]
        rulers[seat] = ruler
        brains: list[Any] = [None] * 4
        brains[seat] = brain
        super().__init__(brains, rulers=tuple(rulers), arena_modifier=arena_modifier, seed=seed,
                         max_rounds=max_rounds, **options)
        levels = load_field(path)["card_levels"]
        self.skill = {}
        for rt in self.seats:
            if rt.seat == seat:
                if card_level is not None:
                    rt.state.card_levels = {t: card_level for t in TROOPS}
                continue
            self.skill[rt.seat] = self.field_rng.gauss(0, 1)
            team = self.field_rng.choice(levels) if levels else 16
            rt.state.card_levels = {
                t: max(1, min(16, round(team + self.field_rng.uniform(-1, 1)))) for t in TROOPS}
            rt.state.board.clear()
            rt.state.inventory_item_id = None
        self._scouts: dict[int, list] = {}
        self._early: dict[int, list] = {}
        self._seen: dict[int, list | None] = {}
        self._held: dict[int, dict[str, int]] = {}
        self._clock = 0.

    # -- rivals ---------------------------------------------------------------------------
    def _draw_board(self, rt, rnd: int):
        powers, rows = self.groups[min(LAST_ROUND, rnd)]
        z = self.rival_shift + math.sqrt(PERSISTENCE) * self.skill[rt.seat] + math.sqrt(1 - PERSISTENCE) * self.field_rng.gauss(0, 1)
        # A few neighbours keep the draw varied where few boards were recorded.
        i = bisect.bisect_left(powers, _N.cdf(z)) + self.field_rng.randint(-2, 2)
        return rows[max(0, min(len(rows) - 1, i))]

    def _unfinished(self, scout: list) -> list:
        """The same board some purchases earlier."""
        units = [list(u) for u in scout]
        left = self.field_rng.expovariate(1 / EARLY_SCOUT_DEFICIT)
        while left >= .5 and len(units) > 1:
            u = self.field_rng.choice(units)
            if u[2] is not None and is_board_modifier(u[2]):
                if all(x[2] is not None and is_board_modifier(x[2]) for x in units):
                    break
                continue
            stars = u[3] or 1
            if stars > 1:
                u[3] = stars - 1
            else:
                units.remove(u)
            left -= max(1, _unit_copies(stars) // 2)
        return units

    def _hold_copies(self, rt, troops) -> None:
        """Take a rival's visible copies out of the shared pool."""
        for tid, n in self._held.pop(rt.seat, {}).items():
            self.pool[tid] += n
        held: dict[str, int] = {}
        for tid, stars in troops:
            n = min(_unit_copies(stars), self.pool.get(tid, 0))
            if n > 0:
                self.pool[tid] -= n
                held[tid] = held.get(tid, 0) + n
        self._held[rt.seat] = held

    def run_match(self):
        # Rivals finish before we look at them. A recorded scout already shows an unfinished board.
        self._prepared = 0
        return super().run_match()

    def _prepare_round(self, rnd: int) -> None:
        if self._prepared == rnd:
            return
        self._prepared = rnd
        self._seen.clear()
        for rt in self.seats:
            if rt.seat == self.hero or not rt.alive:
                continue
            self.field_rng = random.Random(f"field:{self.field_seed}:{rt.seat}:{rnd}")
            row = self._draw_board(rt, rnd)
            rt.state.board = {HexCoord(r, c): OwnedUnit(t, s, i, 0) for r, c, t, s, i in row["board"]}
            rt.state.bench = [None] * len(rt.state.bench)
            rt.pending_quests.clear()
            self._scouts[rt.seat] = row["scout"]
            self._early[rt.seat] = self._unfinished(row["scout"] or
                                                    [[r, c, t, s, bool(i)] for r, c, t, s, i in row["board"]])
            self._hold_copies(rt, [(t, s) for _, _, t, s, _ in row["board"] if not is_board_modifier(t)])

    def _release_eliminated_player_pool(self, rt) -> None:
        if rt.seat != self.hero:
            self._hold_copies(rt, ())
        super()._release_eliminated_player_pool(rt)

    def _roll_shop(self, rt) -> None:
        if rt.seat == self.hero:
            super()._roll_shop(rt)

    def _apply_combat_start_and_combat_elixir(self, rt, **result) -> None:
        if rt.seat == self.hero:
            super()._apply_combat_start_and_combat_elixir(rt, **result)
        elif rt.lost_prev_round:
            rt.losses += 1

    def _sync_scout_intel(self, rt, target_seat: int, round_number: int) -> None:
        # Freeze what this look showed. Later rival purchases need another look.
        rival = self.seats[target_seat]
        source = self._scouts if self._clock <= SECOND_LOOK_AT + 1 else self._early
        recorded = source.get(target_seat) if rival.alive and self.execution else None
        self._seen[target_seat] = recorded
        if not recorded:
            return super()._sync_scout_intel(rt, target_seat, round_number)
        final = rival.state.board
        rival.state.board = {HexCoord(r, c): OwnedUnit(t, s or 1, None, 0) for r, c, t, s, _ in recorded if t}
        try:
            super()._sync_scout_intel(rt, target_seat, round_number)
        finally:
            rival.state.board = final

    def _scout_view(self, opponent, board):
        recorded = self._seen.get(opponent.seat)
        if not recorded:
            return board
        # The recorded scout is what the reader returned some seconds before the fight.
        return {HexCoord(r, c): SlotReading(occupied=True, stars=s, troop_id=t, has_item=item,
                                            card_level=opponent.state.card_levels.get(t))
                for r, c, t, s, item in recorded}

    # -- our own execution ----------------------------------------------------------------
    @staticmethod
    def _fielded(rt) -> int:
        return sum(not is_board_modifier(u.troop_id) for u in rt.state.board.values())

    def _add_unit_with_cascade(self, rt, tid, *args, **options) -> bool:
        """The game fields a purchase at once while the team is below its cap."""
        had = [u is not None for u in rt.state.bench]
        ok = super()._add_unit_with_cascade(rt, tid, *args, **options)
        bought = options.get("from_pool") or options.get("shop_copies")
        if (ok and bought and self.execution and rt.seat == self.hero
                and self._fielded(rt) < rt.state.team_cap):
            new = next((i for i, u in enumerate(rt.state.bench) if u is not None and not had[i]), None)
            if new is not None:
                ranged = TROOPS[rt.state.bench[new].troop_id].position_role == "back_carry"
                cell = next((HexCoord(r, c) for r in ((3, 2, 1, 0) if ranged else (0, 1, 2, 3))
                             for c in (2, 1, 3, 0, 4) if HexCoord(r, c) not in rt.state.board), None)
                if cell is not None:
                    rt.state.board[cell], rt.state.bench[new] = rt.state.bench[new], None
        return ok

    def _execute_deploy_turn(self, rt, round_number: int, next_opp_seat: int) -> None:
        self._prepare_round(round_number)
        if rt.seat != self.hero:
            return
        self._clock = float(DEPLOY_SECONDS.get(round_number, 45))
        shared, self.rng = self.rng, self.turn_rng
        try:
            super()._execute_deploy_turn(rt, round_number, next_opp_seat)
        finally:
            self.rng = shared

    def _deploy_time_left(self, rt, step_idx: int) -> int:
        return math.ceil(self._clock) if self.execution else super()._deploy_time_left(rt, step_idx)

    def _wait_continues(self, rt) -> bool:
        if not self.execution or self._clock <= SECOND_LOOK_AT:
            return False
        self._clock = SECOND_LOOK_AT
        return True

    def _action_lands(self, rt, action) -> bool:
        if not self.execution:
            return True
        if action.kind == K.BOARD_TO_BENCH and self._fielded(rt) <= rt.state.team_cap:
            # mt_bot only takes a surplus unit off the board. Until Dec 22 the league allowed the
            # gesture and hid that live rounds stopped there.
            self._clock -= 1.0
            return False
        if is_board_sale(action):
            self._clock -= .1          # The same tap, popup and Sell, and a longer refund check.
        self._clock -= ACTION_SECONDS.get(action.kind, 1.0) * self.turn_rng.uniform(.75, 1.3)
        return self._clock > 0 and self.turn_rng.random() >= ACTION_FAILURE.get(action.kind, 0.)
