"""Our HP per round re-read from flight-recorder keyframes (Dec 15).

Telemetry ``round_outcome.hp_before/hp_after`` come from the live tracker, which can latch a
one-frame misread (8 read as 4) for a whole round or log the boundary before the HP bar settles,
so ~7% of rounds carried the wrong loss and ~5% the wrong win/loss label (benchmark audit,
Dec 15). Our HP is constant for a whole round on screen, so the mode of the reads across the
round's deploy and battle keyframes is a robust value; the drop between two consecutive rounds is
the real HP loss. Reads are cached per session in ``hp_frames.json``.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

CACHE_NAME = "hp_frames.json"
CACHE_VERSION = 1
_FRAME = re.compile(r"f(\d+)_m(\d+)_r(\d+)_(.+)\.jpg$")
_PHASES = ("deploy", "round_deploy_end", "battle", "battle_mid", "battle_start")
MIN_READS = 2
MIN_SHARE = 0.6

_READER: Any = None


def _reader():
    global _READER
    if _READER is None:
        from mt_vision import ScreenReader
        _READER = ScreenReader()
    return _READER


def frame_reads(session_dir: Path | str, *, refresh: bool = False, allow_read: bool = True) -> list[list]:
    """[(frame_no, match, round, category, hp|None)] for the session's deploy and battle keyframes."""
    session_dir = Path(session_dir)
    cache = session_dir / CACHE_NAME
    if cache.exists() and not refresh:
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
            if data.get("version") == CACHE_VERSION:
                return data["reads"]
        except (OSError, ValueError, KeyError):
            pass
    frames = session_dir / "frames"
    if not allow_read or not frames.is_dir():
        return []
    import cv2

    reads = []
    for f in sorted(frames.iterdir()):
        m = _FRAME.match(f.name)
        if not m or m.group(4) not in _PHASES:
            continue
        img = cv2.imread(str(f))
        if img is None:
            continue
        hp = _reader().read(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).player_hp
        reads.append([int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4), hp])
    reads.sort()
    try:
        cache.write_text(json.dumps({"version": CACHE_VERSION, "reads": reads}), encoding="utf-8")
    except OSError:
        pass
    return reads


def settled_hp(reads: Iterable[list]) -> dict[tuple[int, int], int]:
    """(match, round) -> HP shown through that round: the dominant read over the later half of
    its deploy frames and its battle frames bar the last (which may already show the drop)."""
    by_round: dict[tuple[int, int], dict[str, list]] = defaultdict(lambda: {"deploy": [], "battle": []})
    for _, match, rnd, cat, hp in sorted(reads):
        by_round[(match, rnd)]["battle" if cat.startswith("battle") else "deploy"].append(hp)
    out = {}
    for key, ph in by_round.items():
        dep, bat = ph["deploy"], ph["battle"]
        vals = dep[len(dep) // 2:] + (bat[:-1] if len(bat) > 1 else bat)
        vals = [v for v in vals if isinstance(v, int) and v >= 0]
        if len(vals) < MIN_READS:
            continue
        hp, n = Counter(vals).most_common(1)[0]
        if n / len(vals) >= MIN_SHARE:
            out[key] = hp
    return out


def verified_transitions(session_dir: Path | str, *, allow_read: bool = True) -> dict[tuple[int, int], tuple[int, int]]:
    """(match, prev_round) -> (hp_before, hp_after) wherever both rounds settled and HP did not rise."""
    hp = settled_hp(frame_reads(session_dir, allow_read=allow_read))
    out = {}
    for (match, rnd), before in hp.items():
        after = hp.get((match, rnd + 1))
        if after is not None and 0 <= after <= before:
            out[(match, rnd)] = (before, after)
    return out


def corrected(fix: dict, match: Any, prev_round: Any, hb: Any, ha: Any) -> tuple[Any, Any, bool]:
    """Telemetry (hb, ha) replaced by the frame-verified pair when one exists and differs."""
    try:
        key = (int(match), int(prev_round))
    except (TypeError, ValueError):
        return hb, ha, False
    v = fix.get(key)
    if v is None or (hb, ha) == v:
        return hb, ha, False
    return v[0], v[1], True


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sessions", nargs="*", help="session dirs (default: all under runs/flight_recorder)")
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[1] / "runs" / "flight_recorder"
    dirs = [Path(s) for s in args.sessions] or sorted(p for p in root.glob("session_*") if p.is_dir())
    for d in dirs:
        reads = frame_reads(d, refresh=args.refresh)
        print(f"{d.name}: {len(reads)} reads, {len(verified_transitions(d))} verified rounds", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
