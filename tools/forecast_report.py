"""Round win-forecast report: calibration and miss analysis from FlightRecorder sessions.

For every finished round it pairs the forecast (the live ``win_forecast`` event, or a
replayed one from the recorded boards for older sessions) with the real outcome
(HP dropped = loss, HP unchanged = win or draw; the match's last round comes from the place).

Each miss (forecast off by >= 0.5) gets a cause:
  scout_unknown   - the scout had unread sprites (proxies were simulated)
  enemy_changed   - the battle-start enemy board differs from the scout
  our_changed     - our board changed after the scout forecast
  sim_error       - the battle-start boards still predict the wrong winner
  no_battle_read  - no battle-start enemy board to check against

Usage:
    python -m tools.forecast_report runs/flight_recorder/session_rec29
    python -m tools.forecast_report --all            # every session, replayed
    python -m tools.forecast_report --all --fit      # also refit assets/forecast_calibration.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mt_data import TROOPS  # noqa: E402
from mt_search import (  # noqa: E402
    FORECAST_CALIBRATION_PATH, calibrated_damage, calibrated_win, sim_units_from_fr, win_forecast,
)

from tools.combat_data_v3 import SEALED_HOLDOUT_SESSION as SEALED_HOLDOUT, is_sealed_holdout
MISS = 0.5
FEATURES = ("hp", "p_win", "unknown", "size_diff", "late")
# Linear maps from the simulated HP the loser loses to the real one (see calibrated_damage).
DAMAGE_FEATURES = {"dealt": ("win_hp", "enemy_n"), "lost": ("loss_hp", "enemy_n")}
_FRAME_HP: dict | None = None


def _opponent_drop(session: Path, match: Any, rnd: Any) -> int | None:
    """HP the opponent lost in a round we won, read from the saved frames by nameplate
    (the panel re-sorts every round). None when unknown, capped by death, or a ghost round."""
    global _FRAME_HP
    from tools.sim_benchmark import FRAME_HP_CACHE, frame_opponent_hp

    if _FRAME_HP is None:
        _FRAME_HP = json.loads(FRAME_HP_CACHE.read_text(encoding="utf-8")) if FRAME_HP_CACHE.is_file() else {}
    try:
        fh = frame_opponent_hp(session, int(match or 0), int(rnd), _FRAME_HP)
    except (TypeError, ValueError):
        return None
    if not fh or fh["players"] is None or fh["players"] % 2 == 1 or fh["after"] <= 0:
        return None
    return fh["before"] - fh["after"] if fh["after"] < fh["before"] else None


def save_frame_cache() -> None:
    from tools.sim_benchmark import FRAME_HP_CACHE

    if _FRAME_HP is not None:
        FRAME_HP_CACHE.parent.mkdir(parents=True, exist_ok=True)
        FRAME_HP_CACHE.write_text(json.dumps(_FRAME_HP), encoding="utf-8")


def _json(v: Any) -> Any:
    if isinstance(v, str):
        try:
            return json.loads(v)
        except ValueError:
            return None
    return v


def _events(session: Path) -> list[dict]:
    out = []
    path = session / "telemetry.jsonl"
    if not path.exists():
        return out
    for line in path.open(encoding="utf-8"):
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def _board_sig(board: dict | None) -> tuple:
    return tuple(sorted((k, (u or {}).get("troop_id"), (u or {}).get("stars")) for k, u in (board or {}).items()
                        if isinstance(u, dict)))


def _enemy_diff(scout: dict | None, battle: dict | None) -> int:
    """Units added / removed / upgraded between the scout and the battle-start board."""
    s = Counter((u.get("troop_id"), u.get("stars")) for u in (scout or {}).values() if isinstance(u, dict))
    b = Counter((u.get("troop_id"), u.get("stars")) for u in (battle or {}).values()
                if isinstance(u, dict) and u.get("troop_id"))
    return sum(((s - b) + (b - s)).values())


def collect_rounds(session: Path) -> list[dict]:
    """One row per finished round with outcome, boards and any live forecasts."""
    ev = _events(session)
    forecasts: dict[tuple, dict[str, dict]] = defaultdict(dict)
    battles: dict[tuple, dict] = {}
    battle_slot: dict[tuple, int] = {}
    for r in ev:
        key = (r.get("match_generation"), r.get("round"))
        if r.get("event") == "win_forecast":
            forecasts[key][r.get("phase", "scout")] = r
        elif r.get("event") == "keyframe" and r.get("category") == "battle_start":
            if r.get("next_opponent_slot") is not None:
                battle_slot[key] = r["next_opponent_slot"]
            board = _json(r.get("enemy_board_battle"))
            if isinstance(board, dict) and board:
                battles[key] = {k: u for k, u in board.items() if isinstance(u, dict)}
    rows = []
    from tools import hp_frames
    our_hp = hp_frames.verified_transitions(session, allow_read=False)
    for r in ev:
        if r.get("event") == "round_outcome":
            rnd = r.get("prev_round", (r.get("round") or 1) - 1)
            hb, ha = r.get("hp_before"), r.get("hp_after")
            hb, ha, _ = hp_frames.corrected(our_hp, r.get("match_generation"), rnd, hb, ha)
            if hb is None or ha is None or ha > hb:
                continue
            y = 0 if ha < hb else 1
            lost = hb - ha if ha < hb else None
            dealt = _opponent_drop(session, r.get("match_generation"), rnd) if y else None
            our = r.get("prev_round_board")
            enemy = r.get("scouted_enemy_board")
            opp = (r.get("opponents_hp_before") or {}).get(str(r.get("next_opponent_slot"))) or {}
            next_ok = r.get("scouted_is_next_opponent")
            # Before 2026-12-16 post-battle frames could wipe the round's opponent slot; the
            # battle_start keyframe kept it.
            b_slot = battle_slot.get((r.get("match_generation"), rnd))
            if r.get("next_opponent_slot") is None and b_slot is not None and r.get("scouted_opponent_slot") is not None:
                next_ok = r.get("scouted_opponent_slot") == b_slot
                opp = (r.get("opponents_hp_before") or {}).get(str(b_slot)) or {}
        elif r.get("event") == "match_end" and r.get("place") in (1, 2, 3, 4):
            rnd = r.get("round")
            y = 1 if r["place"] == 1 else 0
            lost = dealt = None
            term = r.get("terminal_combat") or {}
            our = r.get("board") or term.get("prev_round_board")
            enemy = term.get("scouted_enemy_board")
            opp = {}
            next_ok = term.get("scouted_is_next_opponent")
        else:
            continue
        key = (r.get("match_generation"), rnd)
        source = term if r["event"] == "match_end" else r
        target = source.get("next_opponent_slot")
        if target is None:
            target = battle_slot.get(key)
        scout_slot = source.get("scouted_opponent_slot")
        if target is not None and scout_slot is not None:
            next_ok = scout_slot == target
        rows.append(dict(
            target_slot=target, ghost=bool(opp.get("alive") is False or opp.get("hp") == 0),
            session=session.name, match=key[0], round=rnd, y=y, lost=lost, dealt=dealt,
            ruler=r.get("ruler") or "", modifier=r.get("arena_modifier"),
            our=our or {}, enemy=enemy or {}, battle=battles.get(key),
            scout_age=r.get("scout_age") if r.get("event") == "round_outcome" else (r.get("terminal_combat") or {}).get("scout_age"),
            opp_ruler=opp.get("ruler") or "", manual=bool(r.get("manual")), next_ok=next_ok,
            live=forecasts.get(key, {}),
        ))
    return rows


def _forecast(our: dict, enemy: dict, row: dict, samples: int) -> dict | None:
    if not our or not enemy:
        return None
    try:
        return win_forecast(sim_units_from_fr(our), sim_units_from_fr(enemy, row["round"] or 1), round_number=row["round"] or 1,
                            scout_age=row.get("scout_age"), rulers=(row["ruler"], row["opp_ruler"]),
                            modifier=row.get("modifier"), samples=samples, ghost=row.get("ghost", False))
    except Exception as exc:  # unknown ids in very old sessions
        return {"error": f"{type(exc).__name__}: {exc}"[:120]}


def evaluate(rows: list[dict], samples: int = 24, replay: bool = False) -> list[dict]:
    for row in rows:
        live = row["live"].get("final") or row["live"].get("scout")
        row["source"] = "live" if live and not replay else "replay"
        # A later scout of a different player can overwrite the saved board.
        # A logged forecast identifies its own opponent, so prefer that evidence.
        correct = row.get("next_ok")
        if row["source"] == "live" and row.get("target_slot") is not None and live.get("opponent_slot") is not None:
            correct = live["opponent_slot"] == row["target_slot"]
        row["opponent_verified"] = correct
        fc = None
        if correct is not False:
            fc = live if row["source"] == "live" else _forecast(row["our"], row["enemy"], row, samples)
        if fc and "error" not in fc and "size_diff" not in fc:
            fc = dict(fc, size_diff=(fc.get("team_n") or 0) - (fc.get("enemy_n") or 0))
        if fc and "error" not in fc and "late" not in fc:
            fc = dict(fc, late=max(0, int(row["round"] or 1) - 4))
        row["fc"] = dict(fc, _session=row["session"]) if fc and "error" not in fc else None
        row["error"] = None if not fc else fc.get("error")
        if row["battle"]:
            row["fc_battle"] = _forecast(row["our"], row["battle"], dict(row, scout_age=0.0), samples)
        else:
            row["fc_battle"] = None
        row["cause"] = _cause(row) if row["fc"] else None
    return rows


def _p(fc: dict | None, key: str = "p_win") -> float | None:
    if not fc or "error" in fc:
        return None
    v = fc.get(key)
    return None if v is None else float(v)


def _cause(row: dict) -> str | None:
    p = _p(row["fc"])
    if p is None or abs(p - row["y"]) < MISS:
        return None
    scout = row["live"].get("scout")
    final = row["live"].get("final")
    if scout and final and scout.get("our_sig") and scout.get("our_sig") != final.get("our_sig") \
            and abs(float(final["p_win"]) - row["y"]) < MISS:
        return "our_changed"
    pb = _p(row["fc_battle"], "p_seen")
    if pb is None:
        return "scout_unknown" if (row["fc"].get("unknown") or 0) else "no_battle_read"
    if abs(pb - row["y"]) < MISS:
        if (row["fc"].get("unknown") or 0) and _enemy_diff(row["enemy"], row["battle"]) <= row["fc"]["unknown"]:
            return "scout_unknown"
        return "enemy_changed"
    return "sim_error"


def brier(ps: Iterable[float], ys: Iterable[int]) -> float:
    ps, ys = list(ps), list(ys)
    return sum((p - y) ** 2 for p, y in zip(ps, ys)) / max(1, len(ps))


def auc(ps: list[float], ys: list[int]) -> float | None:
    pos = [p for p, y in zip(ps, ys) if y]
    neg = [p for p, y in zip(ps, ys) if not y]
    if not pos or not neg:
        return None
    wins = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


def fit_logistic(xs: list[tuple[float, ...]], ys: list[int], l2: float = 0.5, iters: int = 60) -> list[float]:
    """Newton-Raphson logistic regression with an intercept and a small ridge penalty."""
    import numpy as np

    X = np.column_stack([np.ones(len(xs)), np.asarray(xs, dtype=float)])
    y = np.asarray(ys, dtype=float)
    w = np.zeros(X.shape[1])
    reg = np.eye(X.shape[1]) * l2
    reg[0, 0] = 0.0
    for _ in range(iters):
        z = np.clip(X @ w, -30, 30)
        p = 1 / (1 + np.exp(-z))
        g = X.T @ (p - y) + reg @ w
        h = (X.T * (p * (1 - p))) @ X + reg
        step = np.linalg.solve(h, g)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return [float(v) for v in w]


def _feats(fc: dict) -> tuple[float, ...]:
    return tuple(float(fc.get(n) or 0.0) for n in FEATURES)


def _cal_dict(w: list[float], n: int, sessions: int) -> dict:
    return {"features": list(FEATURES), "w": [round(v, 4) for v in w], "n": n, "sessions": sessions,
            "holdout_excluded": SEALED_HOLDOUT}


def fit_and_validate(rows: list[dict]) -> tuple[dict, dict]:
    """Leave-one-session-out check of the calibration, then a fit on all non-holdout rows."""
    data = [r for r in rows if r["fc"] and r.get("opponent_verified") is True
            and not is_sealed_holdout(r["session"])]
    if not data or len({r["y"] for r in data}) < 2:
        raise ValueError("Calibration requires verified opponents and both outcomes outside the holdout.")
    by_session = defaultdict(list)
    for r in data:
        by_session[r["session"]].append(r)
    cv_p, cv_y, cv_raw = [], [], []
    for s, test in by_session.items():
        train = [r for r in data if r["session"] != s]
        if len(train) < 30:
            continue
        cal = _cal_dict(fit_logistic([_feats(r["fc"]) for r in train], [r["y"] for r in train]), len(train), 0)
        for r in test:
            cv_p.append(calibrated_win(r["fc"], cal))
            cv_raw.append(r["fc"]["p_win"])
            cv_y.append(r["y"])
    cal = _cal_dict(fit_logistic([_feats(r["fc"]) for r in data], [r["y"] for r in data]), len(data), len(by_session))
    stats = {"cv_n": len(cv_p), "cv_brier": round(brier(cv_p, cv_y), 4) if cv_p else None,
             "cv_brier_raw": round(brier(cv_raw, cv_y), 4) if cv_p else None,
             "cv_auc": None if not cv_p else round(auc(cv_p, cv_y) or 0, 3)}
    return cal, stats


def fit_linear(xs: list[tuple[float, ...]], ys: list[float], l2: float = 1.0) -> list[float]:
    import numpy as np

    X = np.column_stack([np.ones(len(xs)), np.asarray(xs, dtype=float)])
    reg = np.eye(X.shape[1]) * l2
    reg[0, 0] = 0.0
    return [float(v) for v in np.linalg.solve(X.T @ X + reg, X.T @ np.asarray(ys, dtype=float))]


def _damage_rows(rows: list[dict], key: str) -> list[tuple[dict, float]]:
    raw_key = DAMAGE_FEATURES[key][0]
    want_y = 1 if key == "dealt" else 0
    out = []
    for r in rows:
        if r["fc"] and r.get("opponent_verified") is True and not is_sealed_holdout(r["session"]) \
                and r["y"] == want_y and r.get(key) is not None \
                and r["fc"].get(raw_key):
            out.append((r["fc"], float(r[key])))
    return out


def fit_damage(rows: list[dict]) -> tuple[dict, dict]:
    """Per direction: linear map sim -> real HP, with a leave-one-session-out MAE check."""
    cal: dict = {}
    stats: dict = {}
    for key, names in DAMAGE_FEATURES.items():
        data = _damage_rows(rows, key)
        if len(data) < 20:
            continue

        def spec(train):
            w = fit_linear([tuple(float(fc.get(n) or 0) for n in names) for fc, _ in train], [y for _, y in train])
            return {"features": list(names), "w": [round(v, 4) for v in w],
                    "raw_mean": round(sum(fc[names[0]] for fc, _ in train) / len(train), 3), "n": len(train)}

        errs_raw, errs_cal = [], []
        for sess in {r["session"] for r in rows}:
            test = [(fc, y) for fc, y in data if fc.get("_session") == sess]
            train = [(fc, y) for fc, y in data if fc.get("_session") != sess]
            if not test or len(train) < 20:
                continue
            c = {key: spec(train)}
            for fc, y in test:
                pred = calibrated_damage(fc, c)[0 if key == "dealt" else 1]
                errs_cal.append(abs(pred - y))
                errs_raw.append(abs(float(fc[names[0]]) - y))
        cal[key] = spec(data)
        stats[key] = {"n": len(data), "real_mean": round(sum(y for _, y in data) / len(data), 2),
                      "sim_mean": round(sum(float(fc[names[0]]) for fc, _ in data) / len(data), 2),
                      "cv_mae_raw": round(sum(errs_raw) / len(errs_raw), 3) if errs_raw else None,
                      "cv_mae_cal": round(sum(errs_cal) / len(errs_cal), 3) if errs_cal else None}
    return cal, stats


def apply_calibration(rows: list[dict], cal: dict) -> None:
    for r in rows:
        if r["fc"]:
            r["fc"]["p_cal"] = calibrated_win(r["fc"], cal)


def summarize(rows: list[dict], title: str) -> str:
    scored = [r for r in rows if r["fc"]]
    lines = [f"== {title}: {len(rows)} rounds, {len(scored)} with a forecast =="]
    if not scored:
        return "\n".join(lines)
    ys = [r["y"] for r in scored]
    base = sum(ys) / len(ys)
    skipped = sum(1 for r in rows if r.get("opponent_verified") is False)
    lines.append(f"non-loss rate {base:.0%}; always-{base:.2f} Brier {brier([base] * len(ys), ys):.3f}"
                 + (f"; {skipped} rounds skipped (scout of another player)" if skipped else ""))
    for key in ("p_win", "p_seen", "p_cal"):
        ps = [_p(r["fc"], key) for r in scored]
        if any(p is None for p in ps):
            continue
        a = auc(ps, ys)
        lines.append(f"{key:7s} Brier {brier(ps, ys):.3f}  AUC {a if a is None else round(a, 3)}")
    lines.append("bins (p_win): " + "  ".join(
        f"{lo:.1f}-{lo + .2:.1f}: {sum(r['y'] for r in b)}/{len(b)}"
        for lo in (0, .2, .4, .6, .8)
        if (b := [r for r in scored if lo <= r["fc"]["p_win"] < lo + .2 or (lo == .8 and r["fc"]["p_win"] == 1)])
    ))
    causes = Counter(r["cause"] for r in scored if r["cause"])
    lines.append(f"misses (|p-y|>={MISS}): {sum(causes.values())}  " + ", ".join(f"{k} {v}" for k, v in causes.most_common()))
    return "\n".join(lines)


def miss_table(rows: list[dict]) -> str:
    out = []
    for r in rows:
        if not r.get("cause"):
            continue
        fc = r["fc"]
        pb = _p(r["fc_battle"], "p_seen")
        out.append(
            f"M{r['match']} R{r['round']}: {'WIN/DRAW' if r['y'] else 'LOSS'} forecast {fc['p_win']:.0%} "
            f"(seen {fc.get('p_seen', 0):.0%}, hp {fc.get('hp', 0):+.1f}, unknown {fc.get('unknown', 0)}, "
            f"scout {fc.get('enemy_n', '?')}u)"
            + (f" | battle board {pb:.0%}, diff {_enemy_diff(r['enemy'], r['battle'])}" if pb is not None else "")
            + f" -> {r['cause']}"
        )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sessions", nargs="*", type=Path)
    ap.add_argument("--all", action="store_true", help="every session under runs/flight_recorder")
    ap.add_argument("--replay", action="store_true", help="recompute forecasts even where live ones exist")
    ap.add_argument("--fit", action="store_true", help="refit and write assets/forecast_calibration.json")
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--json", type=Path, help="write per-round rows here")
    args = ap.parse_args(argv)
    sessions = list(args.sessions)
    if args.all:
        sessions = sorted(p for p in (ROOT / "runs" / "flight_recorder").glob("session_*") if p.is_dir())
    if not sessions:
        ap.error("give a session directory or --all")
    rows: list[dict] = []
    for s in sessions:
        rows.extend(evaluate(collect_rounds(s), args.samples, replay=args.replay or args.all))
    print(summarize(rows, "all" if len(sessions) > 1 else sessions[0].name))
    if len(sessions) == 1:
        print(miss_table(rows))
    holdout = [r for r in rows if r["session"] == SEALED_HOLDOUT]
    if holdout and len(sessions) > 1:
        print(summarize(holdout, f"sealed holdout {SEALED_HOLDOUT}"))
    dmg_cal, dmg_stats = fit_damage(rows)
    for k, v in dmg_stats.items():
        print(f"HP {k}: {v}")
    save_frame_cache()
    if args.fit:
        cal, stats = fit_and_validate(rows)
        if not stats["cv_n"]:
            ap.error("No independent validation sessions. Existing calibration left unchanged.")
        cal.update(dmg_cal)
        stats["damage"] = dmg_stats
        print(f"calibration {cal} | leave-one-session-out {stats}")
        FORECAST_CALIBRATION_PATH.write_text(json.dumps({**cal, **stats}, indent=2), encoding="utf-8")
        print(f"wrote {FORECAST_CALIBRATION_PATH.relative_to(ROOT)}")
        apply_calibration(rows, cal)
        if holdout:
            print(summarize(holdout, f"sealed holdout {SEALED_HOLDOUT} (calibrated)"))
    if args.json:
        slim = [{k: v for k, v in r.items() if k not in ("our", "enemy", "battle", "live")} for r in rows]
        args.json.write_text(json.dumps(slim, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
