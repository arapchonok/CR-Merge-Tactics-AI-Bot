"""The full combat engine (mt_combat.py) as a small Go program: the same fights, many times faster.

``FastFight.open()`` starts ``assets/fastfight.exe`` and returns None when it cannot be used: no file,
``MT_FAST_FIGHT=0``, or fights that differ from ``mt_combat``. The caller then keeps the Python engine.

    go build -C tools/fastfight -ldflags "-s -w" -o ../../assets/fastfight.exe .

Every number (health, damage, map, parameters) is sent from the Python tables at the start, only the
rules are written twice. A change of the rules in mt_combat.py must be repeated in
tools/fastfight/main.go; tests/test_fast_fight.py and the check at the start notice when it was not.
"""
from __future__ import annotations

import atexit
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

import mt_combat
from mt_combat import (ABILITY_TIME, FIXED, HIT, LASTING, OTHER_ABILITY_TIME, SPECIAL, TIMED, Side, default_combat_params,
                       fight, parse_combat_params)
from mt_data import ITEMS, TROOPS
from mt_rules import BUILDING_POOL_IDS, REFERENCE, card_level_scale
from mt_sim import (DIST, HEX_X, HEX_Y, NEIGHBORS, TICKS_PER_SECOND, SimUnit, opp_to_global, opponent_jump_order,
                    player_jump_order, player_to_global)
from mt_sim_data import get_troop_sim_spec, normalize_modifier_id, normalize_tile_id

PROGRAM = Path(__file__).resolve().parent / "assets/fastfight.exe"
THREADS = 4
WAIT_S = 6.


def _tables(params=None) -> dict:
    p = default_combat_params() if params is None else parse_combat_params(params)
    units = {}
    for tid in (*TROOPS, *SPECIAL):
        if tid in REFERENCE:
            r = REFERENCE[tid]
            hp, dmg, interval, reach = r["hp"], r["damage"], (r["hit_speed"],) * 4, r["range"]
            move = get_troop_sim_spec(tid).move_speed
        elif tid in SPECIAL:
            (hp, dmg, interval, reach), move = SPECIAL[tid], .5
        else:
            continue
        troop = TROOPS.get(tid)
        role = getattr(troop, "position_role", "flex")
        pool = [k for k in mt_combat._PROXY_ITEMS if role in ITEMS[k].preferred_roles] or list(mt_combat._PROXY_ITEMS)
        units[tid] = dict(
            hp=hp[:4], dmg=dmg[:4], interval=interval[:4], reach=reach, move=move,
            hpM=p.hp_mult * p.troop_hp_mult.get(tid, 1.), dmgM=p.damage_mult * p.troop_damage_mult.get(tid, 1.),
            hsM=p.hit_speed_mult * p.troop_hit_speed_mult.get(tid, 1.),
            msM=p.move_speed_mult * p.troop_move_speed_mult.get(tid, 1.),
            traits=list(troop.traits) if troop else ["undead"] if tid in ("tombstone", "queen", "skeleton") else [],
            cost=troop.cost if troop else 0, troop=troop is not None, mobile=troop is not None or tid in ("queen", "skeleton"),
            pool=tid in BUILDING_POOL_IDS, fixed=FIXED.get(tid), hit=HIT.get(tid),
            abilityTime=p.ability_time * ABILITY_TIME.get(tid, OTHER_ABILITY_TIME), timed=tid in TIMED, lasting=tid in LASTING,
            proxy=pool, proxyW=[.4 if k.startswith("legendary_") else 1. for k in pool])
    return dict(units=units, dist=[list(r) for r in DIST], neighbors=[list(n) for n in NEIGHBORS],
                x=list(HEX_X), y=list(HEX_Y), pow14=[1.4 ** k for k in range(400)], tps=TICKS_PER_SECOND,
                jump=[[list(order(c)) for c in range(5)] for order in (player_jump_order, opponent_jump_order)],
                p=p.to_dict())


def _roster(units, to_global) -> list[dict]:
    return [dict(t=u.troop_id, i=min(3, max(0, u.stars - 1)), p=to_global(*u.coord), g=list(u.items),
                 l=normalize_tile_id(u.tile) or "", s=card_level_scale(u.card_level) if u.troop_id in TROOPS else 1.)
            for u in units if u.troop_id in TROOPS or u.troop_id in SPECIAL]


def _side(side: Side, to_global) -> dict:
    return dict(ruler=side.ruler or "", losses=side.losses, undead=side.undead, shield=(side.shield or "rage").lower(),
                ronin=to_global(*side.ronin_tile))


class Helper:
    """A program that runs beside the bot and answers every JSON line with one JSON line."""

    def __init__(self, program: Path, *arguments: str):
        quiet = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
        self.name = Path(program).stem
        self._lock = threading.Lock()
        self._answers: queue.Queue = queue.Queue()
        self._process = subprocess.Popen([str(program), *arguments], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, **quiet)
        threading.Thread(target=self._listen, args=(self._process.stdout,), daemon=True).start()
        atexit.register(self.close)

    def _listen(self, stream) -> None:
        for text in stream:
            self._answers.put(text)
        self._answers.put(None)

    def _ask(self, message: dict, wait: float = WAIT_S) -> dict:
        with self._lock:
            try:
                self._process.stdin.write(json.dumps(message).encode() + b"\n")
                self._process.stdin.flush()
                text = self._answers.get(timeout=wait)
            except (OSError, ValueError, queue.Empty) as exc:
                self.close()        # A late answer must never be taken for the next one.
                raise RuntimeError(f"{self.name} does not answer") from exc
        if text is None:
            raise RuntimeError(f"{self.name} stopped")
        answer = json.loads(text)
        if answer.get("error"):
            raise RuntimeError(f"{self.name}: {answer['error']}")
        return answer

    def close(self) -> None:
        if self._process.poll() is None:
            self._process.kill()
        try:
            self._process.stdin.close()
        except OSError:
            pass


class FastFight(Helper):
    def __init__(self, program: Path = PROGRAM, threads: int = THREADS, params=None):
        super().__init__(program, str(threads))
        if "ready" not in self._ask(_tables(params)):
            raise RuntimeError("fastfight did not start")

    @classmethod
    def open(cls, threads: int = THREADS) -> "FastFight | None":
        if os.environ.get("MT_FAST_FIGHT", "1") == "0" or not PROGRAM.is_file():
            return None
        engine = None
        try:
            engine = cls(threads=threads)
            if engine.agrees():
                return engine
        except (OSError, RuntimeError, ValueError):
            pass
        if engine is not None:
            engine.close()
        return None

    def _request(self, teams, enemies, modifier, sides, seed, n, full=False) -> dict:
        ours, theirs = sides or (Side(), Side())
        return self._ask(dict(ours=[_roster(t, player_to_global) for t in teams],
                              theirs=[_roster(e, opp_to_global) for e in enemies],
                              ctx=[_side(ours, player_to_global), _side(theirs, opp_to_global)],
                              mod=normalize_modifier_id(modifier) or "", seed=seed, n=n, full=full))

    def results(self, teams, enemy, modifier=None, sides=None, seed=0, n=1) -> tuple[list[float], list[float]]:
        """(win chances, mean health swings) of every team against ``enemy`` on the fights seed..seed+n-1."""
        teams = list(teams)
        if not teams:
            return [], []
        answer = self._request(teams, [enemy], modifier, sides, seed, n)
        return answer["win"], answer["delta"]

    def fights(self, ours, theirs, modifier=None, sides=None, seed=0, n=1) -> list[list]:
        """Every fight in full, for the comparison with mt_combat."""
        return self._request([ours], [theirs], modifier, sides, seed, n, full=True)["full"]

    def agrees(self) -> bool:
        ours = [SimUnit("mega_knight", 2, (0, 1)), SimUnit("archer", 3, (3, 3), items=("dagger",)),
                SimUnit("royal_ghost", 2, (1, 2)), SimUnit("bomber", 2, (3, 0)), SimUnit("knight", 1, (0, 3))]
        theirs = [SimUnit("pekka", 2, (0, 2), card_level=13), SimUnit("witch", 2, (3, 2), items=("unknown_item",)),
                  SimUnit("dart_goblin", 2, (3, 4)), SimUnit("executioner", 2, (2, 1)), SimUnit("goblin_machine", 1, (2, 3))]
        sides = Side("dagger_duchess"), Side("grand_warden")
        return all(same(a, fight(ours, theirs, seed=k, context=sides))
                   for k, a in enumerate(self.fights(ours, theirs, None, sides, 0, 6)))


def same(row, result) -> bool:
    """One full row of the Go engine against a SimResult."""
    delta, ticks, a, b, t, first, elixir, progress, gain, defeated = row
    return ((delta, ticks, a, b) == (result.hp_delta, result.ticks, result.remaining_allies, result.remaining_enemies)
            and abs(t - result.elapsed_seconds) < 1e-9 and [f or None for f in first] == list(result.first_kills)
            and elixir == list(result.combat_elixir) and progress == list(result.ruler_progress)
            and defeated == list(result.defeated)
            and all(abs(x - y) < 1e-9 for x, y in zip(gain, result.undead_gain)))
