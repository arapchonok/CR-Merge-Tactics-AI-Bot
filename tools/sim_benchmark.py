"""Benchmark the combat simulator against real FlightRecorder rounds.

Every ``round_outcome`` with our board, the opponent's board and a known result becomes one
fight. The opponent's board comes from a frame label (``tools.combat_data_v3``) when there is
one, else from this round's scout of the same opponent. The real HP margin is what we lost
(a loss) or what the opponent lost (a win; only sessions that record the opponent's HP, and
not when the opponent died, which caps the drop).

Damage rule (checked on battle frames): the loser loses 1 + the winner's surviving troops.

    python -m tools.sim_benchmark                          # current simulator
    python -m tools.sim_benchmark --set damage_mult=1.1    # what-if on combat params
    python -m tools.sim_benchmark --json runs/sim_benchmark/report.json
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mt_combat import Side, default_combat_params, fight, parse_combat_params  # noqa: E402
from mt_data import TROOPS  # noqa: E402
from mt_search import _resolve_enemy_proxies, sim_units_from_fr  # noqa: E402
from tools import hp_frames  # noqa: E402


@dataclass
class Round:
    key: str
    session: str
    round_number: int
    source: str  # "label" | "scout"
    ours: tuple
    enemy: tuple
    rulers: tuple[str, str]
    modifier: str | None
    real_win: float  # 1 win, 0.5 draw, 0 loss
    lost: int | None = None  # our HP lost (losses)
    dealt: int | None = None  # opponent HP lost (wins, uncensored)
    unknown: int = 0
    scout_age: float | None = None
    impossible: bool = False
    sim: dict[str, float] = field(default_factory=dict)

    @property
    def margin(self) -> int | None:
        if self.real_win == 0.0:
            return None if self.lost is None else -self.lost
        if self.real_win == 0.5:
            return 0
        return self.dealt


def _int(v: Any) -> int | None:
    try:
        return None if v is None else int(v)
    except (TypeError, ValueError):
        return None


def _board(raw: Any) -> dict:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return {}
    return raw if isinstance(raw, dict) else {}


def _labels() -> dict[str, dict]:
    try:
        from tools.combat_data_v3 import collect_dataset

        rows, _, _ = collect_dataset()
    except Exception:  # labels are optional
        return {}
    return {f"{r['session']}/{r['match_generation']}/{r['prev_round']}": r for r in rows}


FRAME_HP_CACHE = ROOT / "runs/sim_benchmark/frame_opponent_hp.json"
_READER = None


def _panel(path: Path) -> list[dict] | None:
    """Opponents panel of one saved frame: [{hp, alive, next, self, name}] by slot."""
    global _READER
    import cv2

    from mt_vision import ScreenReader

    if _READER is None:
        _READER = ScreenReader()
    img = cv2.imread(str(path))
    if img is None:
        return None
    obs = _READER.read(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not obs.opponents:
        return None
    return [{"hp": o.hp, "alive": o.alive, "next": o.is_next_opponent, "self": o.is_self, "name": o.name_sig}
            for o in obs.opponents]


def frame_opponent_hp(session_dir: Path, mg: int, rnd: int, cache: dict) -> dict | None:
    """The opponent we fought in round ``rnd``: HP before (deploy of rnd) and after (deploy of rnd+1),
    followed by nameplate because the panel re-sorts by HP. ``players`` counts who was alive."""
    from mt_vision import match_nameplate

    key = f"{session_dir.name}/{mg}/{rnd}"
    if key in cache:
        return cache[key]
    frames = session_dir / "frames"
    before = sorted(frames.glob(f"f*_m{mg}_r{rnd}_deploy.jpg"))[-3:]
    after = sorted(frames.glob(f"f*_m{mg}_r{rnd + 1}_deploy.jpg"))[:3]
    out = None
    target = None
    hp_b: list[int] = []
    players = None
    for f in reversed(before):
        panel = _panel(f)
        nxt = [o for o in panel or () if o["next"] and not o["self"] and o["name"]]
        if len(nxt) == 1:
            target = nxt[0]["name"]
            players = sum(1 for o in panel if o["alive"])
            if nxt[0]["hp"] is not None:
                hp_b.append(nxt[0]["hp"])
            break
    if target is not None:
        hp_a: list[int] = []
        for f in after:
            panel = _panel(f)
            if not panel:
                continue
            k = match_nameplate(target, {i: o for i, o in enumerate(panel) if not o["self"]})
            if k is not None and panel[k]["hp"] is not None:
                hp_a.append(0 if not panel[k]["alive"] else panel[k]["hp"])
        if hp_b and hp_a:
            out = {"before": hp_b[0], "after": min(hp_a), "players": players}
    cache[key] = out
    return out


def load_rounds(pattern: str = "runs/flight_recorder/*/telemetry.jsonl", *, scout: bool = True,
                labels: bool = True, frames: bool = True) -> list[Round]:
    by_label = _labels() if labels else {}
    cache: dict = {}
    if frames and FRAME_HP_CACHE.is_file():
        cache = json.loads(FRAME_HP_CACHE.read_text(encoding="utf-8"))
    n_cache = len(cache)
    out: list[Round] = []
    for path in sorted(glob.glob(str(ROOT / pattern))):
        session = Path(path).parent.name
        our_hp = hp_frames.verified_transitions(Path(path).parent, allow_read=frames) if frames else {}
        for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
            if '"round_outcome"' not in line:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if ev.get("event") != "round_outcome" or str(ev.get("manual")) == "True":
                continue
            hb, ha = _int(ev.get("hp_before")), _int(ev.get("hp_after"))
            rnd = _int(ev.get("prev_round"))
            if hb is None or ha is None or not rnd:
                continue
            hb, ha, _ = hp_frames.corrected(our_hp, ev.get("match_generation"), rnd, hb, ha)
            key = f"{session}/{ev.get('match_generation')}/{rnd}"
            label = by_label.get(key)
            if label is not None:
                enemy_raw, source = label.get("battle_enemy_board"), "label"
                ours_raw = label.get("prev_round_board") or ev.get("prev_round_board")
            elif scout and str(ev.get("scouted_is_next_opponent")) == "True":
                enemy_raw, source = ev.get("scouted_enemy_board"), "scout"
                ours_raw = ev.get("prev_round_board")
            else:
                continue
            ours = tuple(u for u in sim_units_from_fr(_board(ours_raw)) if u.is_building or u.troop_id in TROOPS)
            enemy_units = sim_units_from_fr(_board(enemy_raw), rnd if source == "scout" else None)
            if not any(not u.is_building for u in ours) or not any(not u.is_building for u in enemy_units):
                continue
            unknown = sum(1 for u in enemy_units if not u.is_building and u.troop_id not in TROOPS)
            enemy = _resolve_enemy_proxies(enemy_units, argparse.Namespace(round_number=rnd))
            ob = oa = None
            players = None
            if frames:
                fh = frame_opponent_hp(Path(path).parent, int(ev.get("match_generation") or 0), rnd, cache)
                if fh:
                    ob, oa, players = fh["before"], fh["after"], fh["players"]
            if ob is None or oa is None:
                ob, oa = _int(ev.get("next_opponent_hp_before")), _int(ev.get("next_opponent_hp_after"))
                players = sum(1 for o in _board(ev.get("opponents_hp_before")).values()
                              if isinstance(o, dict) and o.get("alive")) or None
            if players is not None and players % 2 == 1:
                ob = oa = None  # someone fights a ghost: the opponent's HP may come from another fight
            lost = hb - ha if ha < hb else None
            if lost is not None:
                real = 0.0
                dealt = None
            elif ob is not None and oa is not None and oa < ob:
                real, dealt = 1.0, (ob - oa if oa > 0 else None)
            elif ob is not None and oa is not None and oa > 0:
                real, dealt = 0.5, 0  # neither lost HP (a draw, or a ghost opponent that takes none)
            else:
                real, dealt = 1.0, None  # win_or_draw without the opponent's HP: draws are rare
            opp_ruler = (label or {}).get("enemy_ruler") or ""
            if not opp_ruler:
                for o in _board(ev.get("opponents_hp")).values():
                    if isinstance(o, dict) and o.get("is_next_opponent"):
                        opp_ruler = o.get("ruler") or ""
            enemy_troops = sum(1 for u in enemy if not u.is_building)
            n_ours = sum(1 for u in ours if not u.is_building)
            impossible = (lost is not None and lost > 1 + enemy_troops + (source == "scout")) or (
                dealt is not None and dealt > 1 + n_ours)
            out.append(Round(key, session, rnd, source, ours, enemy, (ev.get("ruler") or "", opp_ruler),
                             ev.get("arena_modifier"), real, lost, dealt, unknown,
                             _float(ev.get("scout_age")), impossible))
    if frames and len(cache) != n_cache:
        FRAME_HP_CACHE.parent.mkdir(parents=True, exist_ok=True)
        FRAME_HP_CACHE.write_text(json.dumps(cache), encoding="utf-8")
    return out


def _float(v: Any) -> float | None:
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def simulate(rounds: list[Round], *, rollouts: int = 32, params: Any = None) -> None:
    for r in rounds:
        ctx = (Side(r.rulers[0]), Side(r.rulers[1]))
        res = [fight(r.ours, r.enemy, seed=1000 + i, context=ctx, modifier=r.modifier, params=params)
               for i in range(rollouts)]
        wins = [x for x in res if x.hp_delta > 0]
        losses = [x for x in res if x.hp_delta < 0]
        r.sim = {
            "p": sum(1.0 if x.hp_delta > 0 else 0.5 if x.hp_delta == 0 else 0.0 for x in res) / len(res),
            "margin": sum(x.hp_delta for x in res) / len(res),
            "dealt_if_win": sum(x.hp_delta for x in wins) / len(wins) if wins else math.nan,
            "lost_if_loss": sum(-x.hp_delta for x in losses) / len(losses) if losses else math.nan,
            "duration": sum(x.elapsed for x in res) / len(res) if hasattr(res[0], "elapsed") else math.nan,
        }


def _auc(ps: list[float], ys: list[float]) -> float | None:
    pos = [p for p, y in zip(ps, ys) if y == 1.0]
    neg = [p for p, y in zip(ps, ys) if y == 0.0]
    if not pos or not neg:
        return None
    s = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in pos for b in neg)
    return s / (len(pos) * len(neg))


def metrics(rounds: list[Round]) -> dict[str, Any]:
    if not rounds:
        return {"n": 0}
    ys = [r.real_win for r in rounds]
    ps = [r.sim["p"] for r in rounds]
    base = sum(ys) / len(ys)
    eps = 1e-3
    out: dict[str, Any] = {
        "n": len(rounds),
        "win_rate": round(base, 3),
        "brier": round(sum((p - y) ** 2 for p, y in zip(ps, ys)) / len(ys), 4),
        "brier_const": round(sum((base - y) ** 2 for y in ys) / len(ys), 4),
        "logloss": round(-sum(y * math.log(max(eps, p)) + (1 - y) * math.log(max(eps, 1 - p))
                              for p, y in zip(ps, ys)) / len(ys), 4),
        "auc": None if (a := _auc(ps, ys)) is None else round(a, 3),
    }
    hp = [r for r in rounds if r.margin is not None and not r.impossible]
    if hp:
        err = [r.sim["margin"] - r.margin for r in hp]
        out["hp_n"] = len(hp)
        out["hp_mae"] = round(sum(abs(e) for e in err) / len(err), 2)
        out["hp_bias"] = round(sum(err) / len(err), 2)
    w = [r for r in rounds if r.real_win == 1.0 and r.dealt is not None and not r.impossible
         and not math.isnan(r.sim["dealt_if_win"])]
    if w:
        out["wins_n"] = len(w)
        out["dealt_real"] = round(statistics.mean(r.dealt for r in w), 2)
        out["dealt_sim"] = round(statistics.mean(r.sim["dealt_if_win"] for r in w), 2)
    lo = [r for r in rounds if r.real_win == 0.0 and r.lost is not None and not r.impossible
          and not math.isnan(r.sim["lost_if_loss"])]
    if lo:
        out["losses_n"] = len(lo)
        out["lost_real"] = round(statistics.mean(r.lost for r in lo), 2)
        out["lost_sim"] = round(statistics.mean(r.sim["lost_if_loss"] for r in lo), 2)
    return out


def report(rounds: list[Round]) -> dict[str, Any]:
    groups: dict[str, list[Round]] = defaultdict(list)
    for r in rounds:
        groups["all"].append(r)
        groups[f"source={r.source}"].append(r)
        groups[f"round={min(r.round_number, 7)}{'+' if r.round_number >= 7 else ''}"].append(r)
        groups["unknown=0" if r.unknown == 0 else "unknown>0"].append(r)
        n = sum(1 for u in r.ours if not u.is_building) - sum(1 for u in r.enemy if not u.is_building)
        groups[f"size_diff={max(-2, min(2, n)):+d}"].append(r)
    return {k: metrics(v) for k, v in sorted(groups.items(), key=lambda kv: (kv[0] != "all", kv[0]))}


def worst(rounds: list[Round], n: int = 12) -> list[dict[str, Any]]:
    rows = sorted(rounds, key=lambda r: -abs(r.real_win - r.sim["p"]))[:n]
    return [{"key": r.key, "source": r.source, "real": r.real_win, "margin": r.margin,
             "p": round(r.sim["p"], 2), "sim_margin": round(r.sim["margin"], 2),
             "ours": [f"{u.troop_id}{u.stars}{'+' + u.items[0] if u.items else ''}" for u in r.ours],
             "enemy": [f"{u.troop_id}{u.stars}" for u in r.enemy]} for r in rows]


def _params(sets: list[str], base: str | None) -> Any:
    if base == "identity":
        params: dict[str, Any] = {}
    elif base:
        params = json.loads(Path(base).read_text(encoding="utf-8"))
        params = dict(params.get("params", params))
    else:
        params = default_combat_params().to_dict()
    for item in sets:
        k, v = item.split("=", 1)
        params[k.strip()] = float(v)
    return parse_combat_params(params)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pattern", default="runs/flight_recorder/*/telemetry.jsonl")
    ap.add_argument("--rollouts", type=int, default=32)
    ap.add_argument("--params", help="combat params JSON, or 'identity' (default: the live calibrated params)")
    ap.add_argument("--set", action="append", default=[], help="override one param, e.g. damage_mult=1.1")
    ap.add_argument("--labels-only", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    rounds = load_rounds(a.pattern, scout=not a.labels_only)
    simulate(rounds, rollouts=a.rollouts, params=_params(a.set, a.params))
    rep = report(rounds)
    for k, m in rep.items():
        print(f"{k:14s} {m}")
    if a.json:
        out = ROOT / a.json
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"groups": rep, "worst": worst(rounds)}, indent=1, ensure_ascii=False),
                       encoding="utf-8")
        print("->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
