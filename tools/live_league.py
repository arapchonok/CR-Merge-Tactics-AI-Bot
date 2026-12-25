"""The real `MergeTacticsBot` playing league matches through a fake screen.

    python -B -m tools.live_league --games 60 --split dev
    python -B -m tools.ab_field --arm loop:values=170,purchase_planner=1,planner_quests=1,live=1 ...

`FieldLobbyEnv` alone asks the brain and applies its answer. Everything between the brain and the
game stays untested there: the tracker, the guards, cooldowns, confirmations and gestures. On
Dec 22 a guard in that layer refused one gesture of the planner and 47 of 72 live rounds stood
still, while the league showed no trouble.

Here the bot sees `ScreenObservation`s of the simulated table and can only tap and drag. A gesture
changes the table after the delay seen live. Time runs on a virtual clock.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import math
import random
import threading
from dataclasses import replace
from typing import Any

import numpy as np

import mt_bot
from contracts import ActionKind as K, BENCH_SIZE, BotAction, HexCoord, ScreenMode, ShopOffer, SlotReading
from mt_actions import (EMERGENCY_HIGH_STAR_SALE, board_sale_evidence, emergency_sale_evidence, is_board_sale,
                        sell_evidence)
from mt_data import is_board_modifier
from mt_field_env import ACTION_FAILURE, DEPLOY_SECONDS, FieldLobbyEnv
from mt_layout import DEFAULT_LAYOUT as LAYOUT
from mt_state import ShadowStateTracker

BOUNDS = (0, 0, 608, 1094)
FRAME = np.full((1094, 608, 3), 90, np.uint8)
CAPTURE_S, READ_S, IDLE_S = .03, .05, .25
# Time from the end of a gesture to its result on screen.
SHOWN_AFTER = {K.BUY_SHOP: (.2, .4), K.SELL_BENCH: (.1, .3), K.BENCH_TO_BOARD: (.3, .7), K.BOARD_TO_BENCH: (.3, .7),
               K.MOVE_ON_BOARD: (.3, .7), K.EQUIP_ITEM: (.1, .3), K.UNEQUIP_ITEM: (.1, .3)}
SHOP_FLIP_S = .45              # A tap on a card that is still turning is lost.
SHOP_READ_S = (.6, .85)        # Until then the cards after a purchase cannot be read (live, Dec 22-23).
BATTLE_LOOKS = 6
SELL, UNEQUIP = LAYOUT.unit_sell_button, LAYOUT.unit_unequip_button
HEXES = {LAYOUT.hex_center(HexCoord(r, c)): HexCoord(r, c) for r in range(4) for c in range(5)}


class _Stop(BaseException):
    pass


def _spot(point, places) -> int | None:
    near = [i for i, p in enumerate(places) if abs(p[0] - point[0]) < 1e-6 and abs(p[1] - point[1]) < 1e-6]
    return near[0] if near else None


def _bench_spot(point) -> int | None:
    i = _spot(point, LAYOUT.bench_slot_centers)
    return _spot(point, LAYOUT.bench_press_beside_item) if i is None else i


class _Reader:
    """Stands for mt_vision.ScreenReader, so that the bot takes its live paths."""

    def __init__(self, table):
        self.table = table

    def read(self, frame):
        self.table.clock += READ_S
        return self.table.view()

    def reset_match_cache(self):
        pass


_Reader.__module__, _Reader.__name__ = "mt_vision", "ScreenReader"


class _Bot(mt_bot.MergeTacticsBot):
    """Pixel searches answer from the table. Everything else is the live class."""

    def _detect_unit_popup_stars(self, popup_frame):
        u = self.window.popup_unit()
        return u.stars if u else None

    def _select_unit_sell_button(self, *args, **kwargs):
        return SELL if self.window.popup_unit() else None

    def _find_scouting_back_centroid(self, frame):
        return LAYOUT.scouting_back_button if self.window.scouting is not None else None


class Table:
    """The window of the bot and, for the league, the brain of its seat."""

    def __init__(self, brain, seed: int = 0, misread: float = 0.):
        self.rng = random.Random(f"table:{seed}")
        self.brain, self.misread = brain, misread
        self.clock = 1000.0
        self.truth = self.state = self.shown = None
        self.visible_at = self.deadline = self.shop_ready_at = self.shop_read_at = 0.0
        self.popup: tuple[str, Any] | None = None
        self.scouting: int | None = None
        self.scout_view = None
        self.round = 0
        self.over = True                          # the deploy phase
        self.stop_keys = ()
        self.log: list[dict] = []
        self.stats = collections.Counter()
        self._table_turn, self._bot_turn = threading.Semaphore(0), threading.Semaphore(0)
        self._answer: BotAction | None = None
        self._error: BaseException | None = None
        self._closing = False
        tracker = ShadowStateTracker(ruler="dagger_duchess")
        self.bot = _Bot(self, _Reader(self), brain, tracker, LAYOUT, rng=random.Random(f"bot:{seed}"),
                        sleep_fn=self.sleep, time_fn=lambda: self.clock, log_fn=self.note)
        self._thread = threading.Thread(target=self._live, daemon=True)

    # -- the league side ------------------------------------------------------------------
    def reset_match_state(self):
        pass

    def choose_action(self, obs, state):
        """Called by the league for the next input. Runs the bot until it makes one."""
        if obs.round_number != self.round:
            if not self.over:
                self.stats["league ended the turn early"] += 1
            self.round, self.over = obs.round_number, False
            self.deadline = self.clock + DEPLOY_SECONDS.get(self.round, 45)
            self.popup = self.scouting = self.shown = None
            self.visible_at = 0.0
            self.log.append(dict(round=self.round, start=self.clock, buys=0, sales=0, board_sales=0, drags=0,
                                 scouts=0, last_shop=0.0, elixir=obs.elixir))
        self.truth, self.state = obs, state
        if not self._thread.is_alive():
            self._thread.start()
        else:
            self._bot_turn.release()
        self._table_turn.acquire()
        if self._error is not None:
            raise self._error
        return self._answer

    def close(self):
        self._closing = True
        self._bot_turn.release()
        if self._thread.is_alive():
            self._thread.join(5)

    def _emit(self, action: BotAction) -> None:
        self._answer = action
        self._table_turn.release()
        self._bot_turn.acquire()
        if self._closing:
            raise _Stop

    # -- the bot side ---------------------------------------------------------------------
    def _live(self):
        unequip, mt_bot.find_unequip_button = mt_bot.find_unequip_button, self._unequip_button
        try:
            while True:
                while self.clock < self.deadline or self.truth.mode == ScreenMode.QUEST_CHOICE:
                    self._step()
                for _ in range(BATTLE_LOOKS):
                    self._step()
                    self.clock += 2.0
                self._close_round()
                self.over = True
                self._emit(BotAction(K.WAIT))
        except _Stop:
            pass
        except BaseException as exc:             # noqa: BLE001 - handed to the league thread
            self._error = exc
            self._table_turn.release()
        finally:
            mt_bot.find_unequip_button = unequip

    def _step(self):
        t, rnd = self.clock, self.round
        obs, action, executed = self.bot.step()
        if action.kind == K.WAIT:
            self.clock += IDLE_S
        if obs.mode == ScreenMode.DEPLOY and self.round == rnd:
            key = action.reason if action.kind == K.WAIT else f"{action.kind}{'' if executed else ' refused'}"
            self.stats["s:" + "".join("#" if c.isdigit() else c for c in key or "")[:60]] += self.clock - t
        return obs, action, executed

    def _close_round(self):
        row, state, own = self.log[-1], self.state, self.bot.tracker.state
        # The tracker leaves arena buildings out of the team.
        put = lambda board: sorted((h.row, h.col, u.troop_id, u.stars) for h, u in board.items()
                                   if not is_board_modifier(u.troop_id))
        row.update(left=self.truth.elixir, frozen=self.bot._shuffle_frozen,
                   board_known=put(state.board) == put(own.board),
                   bench_known=[(u.troop_id, u.stars) if u else None for u in state.bench]
                   == [(u.troop_id, u.stars) if u else None for u in own.bench])
        if not (row["board_known"] and row["bench_known"]):
            row["differs"] = dict(real=[put(state.board), [str(u and (u.troop_id, u.stars)) for u in state.bench]],
                                  bot=[put(own.board), [str(u and (u.troop_id, u.stars)) for u in own.bench]])

    def note(self, line):
        self.stats["log:" + "".join("#" if c.isdigit() else c for c in str(line))[:70]] += 1

    def sleep(self, seconds):
        self.clock += max(0.0, seconds)

    # -- the window -----------------------------------------------------------------------
    def capture(self):
        self.clock += CAPTURE_S
        return FRAME, BOUNDS

    def focused(self):
        return True

    def key_down(self, *_):
        return False

    def manual_input(self, *_):
        return False

    def popup_unit(self):
        if self.popup is None:
            return None
        where, i = self.popup
        return self.state.bench[i] if where == "bench" else self.state.board.get(i)

    def _unequip_button(self, frame):
        u = self.popup_unit()
        return UNEQUIP if u and u.item_id else None

    def _clean(self, obs):
        return replace(obs, scouted_board_slots={}, scouted_active_traits=(), scouted_special_tiles={},
                       scouted_opponent_slot=None, scout_age=None)

    def view(self):
        left = max(0, math.ceil(self.deadline - self.clock))
        if self.truth.mode == ScreenMode.QUEST_CHOICE:
            return replace(self.truth, time_left=left)
        if self.clock >= self.deadline:
            self.popup = self.scouting = None
            return replace(self._clean(self.truth), mode=ScreenMode.BATTLE, time_left=30, board_slots={})
        if self.scouting is not None:
            t = self.scout_view
            return replace(t, mode=ScreenMode.SCOUTING, scouting_back_visible=True, elixir=None, time_left=left,
                           board_slots={}, bench_slots=(), scouted_opponent_slot=None, scout_age=None)
        obs = self.shown if self.shown is not None and self.clock < self.visible_at else self.truth
        obs = replace(self._clean(obs), time_left=left, unit_popup_open=self.popup_unit() is not None)
        if self.clock < self.shop_read_at:
            obs = replace(obs, shop=tuple(ShopOffer(i) for i in range(len(obs.shop))))
        elif any(o.troop_id is None and o.cost for o in obs.shop):      # The face-down card, as the reader names it.
            obs = replace(obs, shop=tuple(replace(o, troop_id="unknown") if o.troop_id is None and o.cost else o
                                          for o in obs.shop))
        # The number on a unit's badge: without it the bot takes our cards for level 16.
        level = lambda slot: replace(slot, card_level=self.state.card_levels.get(slot.troop_id)) if slot.occupied else slot
        obs = replace(obs, board_slots={h: level(x) for h, x in obs.board_slots.items()},
                      bench_slots=tuple(map(level, obs.bench_slots)))
        if self.misread:
            obs = replace(obs, board_slots={h: self._blur(s) for h, s in obs.board_slots.items()},
                          bench_slots=tuple(map(self._blur, obs.bench_slots)))
            if self.rng.random() < self.misread:
                obs = replace(obs, elixir=None)
        return obs

    def _blur(self, slot: SlotReading) -> SlotReading:
        """One misread frame: mostly a lost name, sometimes lost or wrong stars, or a lost unit."""
        x = self.rng.random() / self.misread
        if not slot.occupied or x >= 1:
            return slot
        if x < .6:
            return replace(slot, troop_id="unknown")
        if x < .8:
            return replace(slot, stars=None)
        return replace(slot, stars=1 + slot.stars % 3) if x < .9 else SlotReading()

    def _act(self, action: BotAction) -> None:
        """Send an input to the league unless the game would ignore it."""
        kind = action.kind
        if self.clock >= self.deadline and kind != K.CHOOSE_QUEST:
            self.stats["late " + str(kind)] += 1
            return
        if self.rng.random() < ACTION_FAILURE.get(kind, 0.):
            self.stats["lost " + str(kind)] += 1
            return
        if not self._legal(action):
            self.stats["ignored " + str(kind)] += 1
            return
        row, before, asked = self.log[-1], self._clean(self.truth), self.clock
        name = {K.BUY_SHOP: "buys", K.SELL_BENCH: "board_sales" if is_board_sale(action) else "sales",
                K.SCOUT_OPPONENT: "scouts"}.get(kind, "drags")
        row[name] += 1
        if kind in (K.BUY_SHOP, K.SELL_BENCH):
            row["last_shop"] = self.clock - row["start"]
        self._emit(action)
        if kind == K.CHOOSE_QUEST:               # Live quests are answered during the fight.
            self.deadline += asked - row["start"] if row["buys"] == 0 else 0.0
            row["start"] = asked
        elif kind in SHOWN_AFTER:
            self.shown, self.visible_at = before, self.clock + self.rng.uniform(*SHOWN_AFTER[kind])

    def _legal(self, a: BotAction) -> bool:
        obs, st = self.truth, self.state
        fielded = sum(not is_board_modifier(u.troop_id) for u in st.board.values())
        if a.kind == K.BUY_SHOP:
            o = obs.shop[a.shop_slot]
            return bool(self.clock >= self.shop_ready_at and o.cost is not None and o.affordable
                        and (None in st.bench or o.has_upgrade_arrow))
        if a.kind == K.SELL_BENCH:
            if is_board_sale(a):
                return board_sale_evidence(st, obs, a.source_hex, a.reason)
            return bool(sell_evidence(st, obs, a.bench_slot)
                        or emergency_sale_evidence(st, obs, a.bench_slot, a.reason))
        if a.kind == K.BENCH_TO_BOARD:
            u = st.board.get(a.target_hex)
            return bool(st.bench[a.bench_slot] and (not is_board_modifier(u.troop_id) if u else fielded < st.team_cap))
        if a.kind == K.BOARD_TO_BENCH:
            u = st.board.get(a.source_hex)
            return bool(u and not is_board_modifier(u.troop_id) and fielded > st.team_cap)
        if a.kind == K.MOVE_ON_BOARD:
            u, v = st.board.get(a.source_hex), st.board.get(a.target_hex)
            return bool(u and not is_board_modifier(u.troop_id) and not (v and is_board_modifier(v.troop_id)))
        if a.kind == K.EQUIP_ITEM:
            u = st.board.get(a.target_hex)
            return bool(st.inventory_item_id and u and u.item_id is None and not is_board_modifier(u.troop_id))
        if a.kind == K.UNEQUIP_ITEM:
            u = st.board.get(a.source_hex)
            return bool(u and u.item_id and st.inventory_item_id is None)
        if a.kind == K.SCOUT_OPPONENT:
            return any(o.slot == a.opponent_slot and not o.is_self for o in obs.opponents)
        return a.kind == K.CHOOSE_QUEST

    def tap(self, bounds, point):
        if self.truth.mode == ScreenMode.QUEST_CHOICE:
            i = _spot(point, LAYOUT.quest_option_points)
            if i is not None:
                self._act(BotAction(K.CHOOSE_QUEST, quest_index=i))
            return
        if self.clock >= self.deadline:
            self.stats["tap in battle"] += 1
            return
        if self.scouting is not None:            # Only Back or our own portrait leaves the view.
            i = _spot(point, LAYOUT.top_player_slot_points)
            if _spot(point, [LAYOUT.scouting_back_button]) is not None or (
                    i is not None and any(o.is_self and o.slot == i for o in self.truth.opponents)):
                self.scouting = None
            return
        if self.popup is not None:
            (where, i), u = self.popup, self.popup_unit()
            self.popup = None
            if u is not None and _spot(point, [SELL]) is not None:
                reason = EMERGENCY_HIGH_STAR_SALE if u.stars >= 3 else ""
                self._act(BotAction(K.SELL_BENCH, reason, bench_slot=i) if where == "bench" else
                          BotAction(K.SELL_BENCH, reason, source_hex=i))
                return
            if u is not None and u.item_id and where == "board" and _spot(point, [UNEQUIP]) is not None:
                self._act(BotAction(K.UNEQUIP_ITEM, source_hex=i))
                return
        i = _spot(point, LAYOUT.shop_slot_centers)
        if i is not None:
            before = self.log[-1]["buys"]
            self._act(BotAction(K.BUY_SHOP, shop_slot=i))
            if self.log[-1]["buys"] > before:
                self.shop_ready_at = self.clock + SHOP_FLIP_S
                self.shop_read_at = self.clock + self.rng.uniform(*SHOP_READ_S)
            return
        i = _spot(point, LAYOUT.top_player_slot_points)
        if i is not None:
            before = self.log[-1]["scouts"]
            self._act(BotAction(K.SCOUT_OPPONENT, opponent_slot=i))
            if self.log[-1]["scouts"] > before:
                self.scouting, self.scout_view = i, self.truth
            return
        i = _bench_spot(point)
        if i is not None:
            self.popup = ("bench", i) if self.state.bench[i] else None
            return
        cell = HEXES.get(point)
        if cell is not None:
            u = self.state.board.get(cell)
            self.popup = ("board", cell) if u and not is_board_modifier(u.troop_id) else None

    def drag(self, bounds, start, end):
        self.clock += .25
        self.popup = None
        if self.truth.mode != ScreenMode.DEPLOY or self.scouting is not None:
            self.stats["drag on another screen"] += 1
            return
        src, dst = HEXES.get(start), HEXES.get(end)
        b0, b1 = _bench_spot(start), _bench_spot(end)
        if _spot(start, [LAYOUT.inventory_item_slot]) is not None and dst is not None:
            self._act(BotAction(K.EQUIP_ITEM, target_hex=dst))
        elif b0 is not None and b1 is not None:
            if self.clock < self.deadline and self.state.bench[b0] and b0 != b1:
                before, bench = self._clean(self.truth), self.state.bench
                bench[b0], bench[b1] = bench[b1], bench[b0]
                self.log[-1]["drags"] += 1
                self._emit(BotAction(K.RETURN_FROM_SCOUT))      # The league only looks again.
                self.shown, self.visible_at = before, self.clock + self.rng.uniform(.3, .7)
        elif b0 is not None and dst is not None:
            self._act(BotAction(K.BENCH_TO_BOARD, bench_slot=b0, target_hex=dst))
        elif src is not None and b1 is not None:
            self._act(BotAction(K.BOARD_TO_BENCH, source_hex=src, bench_slot=b1))
        elif src is not None and dst is not None and src != dst:
            self._act(BotAction(K.MOVE_ON_BOARD, source_hex=src, target_hex=dst))
        else:
            self.stats["drag to nowhere"] += 1


class LiveLobbyEnv(FieldLobbyEnv):
    """`FieldLobbyEnv` whose policy seat is the live bot."""

    rescout_seconds = math.inf      # The bot limits its scouts itself, and one step may last for 15 seconds.

    def __init__(self, brain, *, seed: int = 42, misread: float = 0., **options) -> None:
        self.table = Table(brain, seed, misread)
        super().__init__(self.table, seed=seed, max_actions_per_round=600, **options)

    def run_match(self):
        try:
            return super().run_match()
        finally:
            self.table.close()

    def _deploy_time_left(self, rt, step_idx: int) -> int:
        self._clock = max(1.0, self.table.deadline - self.table.clock) if self.table.round == rt.state.round_number \
            else float(DEPLOY_SECONDS.get(rt.state.round_number, 45))
        return math.ceil(self._clock)

    def _wait_continues(self, rt) -> bool:
        return False

    def _action_lands(self, rt, action) -> bool:
        return True


def watch(task):
    """One match: its place, a row per round and the counters."""
    from mt_brain import use_board_values
    from mt_league_env import TRAINING_ARENA_MODIFIERS
    from tools.ab_field import calm_lookahead, make_brain
    from mt_field_env import split_sessions
    seed, split, misread, options = task
    calm_lookahead()
    dev, check = split_sessions()
    use_board_values(True, options.get("values", 170))
    env = LiveLobbyEnv(make_brain(dict(options)), seat=seed // 20 % 4, seed=seed, misread=misread,
                       sessions={"dev": dev, "check": check}.get(split),
                       arena_modifier=TRAINING_ARENA_MODIFIERS[seed % len(TRAINING_ARENA_MODIFIERS)])
    me = env.run_match().seat_stats[env.hero]
    return seed, env.arena_modifier, me.placement, env.table.log, dict(env.table.stats)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=60)
    ap.add_argument("--seed", type=int, default=91_000_000)
    ap.add_argument("--split", choices=("all", "dev", "check"), default="dev")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--misread", type=float, default=0., help="chance that a unit on one frame is misread")
    ap.add_argument("--show", type=int, default=30, help="counters to print")
    a = ap.parse_args(argv)
    options = dict(values=170, purchase_planner=1, planner_quests=1, last_look=1, wide_sales=1, lookahead=1)
    tasks = [(s, a.split, a.misread, options) for s in range(a.seed, a.seed + a.games)]
    with cf.ProcessPoolExecutor(a.workers) as pool:
        games = list(pool.map(watch, tasks, chunksize=1))
    places = collections.Counter(g[2] for g in games)
    print("places", [round(100 * places[k] / len(games), 1) for k in (1, 2, 3, 4)],
          "mean", round(sum(g[2] for g in games) / len(games), 2))
    rounds = collections.defaultdict(list)
    for g in games:
        for r in g[3]:
            rounds[min(r["round"], 9)].append(r)
    print("round     n  buys sales board drags scouts last_shop_s left frozen% board_known% bench_known%")
    for k, rows in sorted(rounds.items()):
        mean = lambda f: sum(float(r.get(f) or 0) for r in rows) / len(rows)
        print(f"{k:5d} {len(rows):5d} {mean('buys'):5.1f} {mean('sales'):5.1f} {mean('board_sales'):5.1f} "
              f"{mean('drags'):5.1f} {mean('scouts'):6.1f} {mean('last_shop'):11.1f} {mean('left'):4.1f} "
              f"{100 * mean('frozen'):7.0f} {100 * mean('board_known'):12.0f} {100 * mean('bench_known'):12.0f}")
    total = collections.Counter()
    for g in games:
        total.update(g[4])
    for k, v in total.most_common(a.show):
        print(f"{v:9.1f}  {k}")
    return games


if __name__ == "__main__":
    main()
