"""Balanced offline DD2 audit. History by default; new trials never promote."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import json
import math
import secrets

from dd2.league import pair, revision
from dd2.release import load, signature
from mt_league_env import TRAINING_ARENA_MODIFIERS as arenas
from mt_rules import VERSION
from tools.train_selfplay import lobby_rulers


def seat(i):
    return (i + i // len(arenas)) % 4


def audit(rows, seeds, fresh, confirmatory=False):
    n = len(seeds)
    if n < 2 or len(rows) != n or len(set(seeds)) != n:
        raise ValueError("Missing or repeated trials")
    for i, (row, seed) in enumerate(zip(rows, seeds)):
        s = seat(i) if fresh else i % 4
        rulers = list(lobby_rulers(i))
        rulers[0], rulers[s] = rulers[s], rulers[0]
        if (row["seed"] != seed or row["seat"] != s or row["rulers"] != rulers
                or row["arena"] != arenas[i % len(arenas)]
                or type(row["decisions"]) is not int or row["decisions"] < 0
                or any(type(row[a]) is not int or not 1 <= row[a] <= 4
                       for a in ("candidate", "baseline"))):
            raise ValueError(f"Bad pair {i}")
    counts = Counter((r["arena"], r["seat"]) for r in rows)
    cells = 4 * len(arenas)
    out = dict(n=n, cells=len(counts), total_cells=cells,
               decisions=sum(r["decisions"] for r in rows))
    for k in (1, 2):
        c = sum(r["candidate"] <= k for r in rows)
        b = sum(r["baseline"] <= k for r in rows)
        gain = sum(r["candidate"] <= k < r["baseline"] for r in rows)
        loss = gain - c + b
        discordant = gain + loss
        delta = (c-b)/n
        se = math.sqrt(max(0., (discordant/n - delta*delta)/(n-1)))
        p = sum(math.comb(discordant, t) for t in range(gain, discordant+1)) / (1<<discordant)
        out[f"top{k}"] = dict(base=b, candidate=c, gain=gain, loss=loss, delta=delta,
                              lower95=delta-1.645*se, exact_p=p)
    out["advantage"] = bool(fresh and confirmatory and n == 1200
        and len(counts) == cells and set(counts.values()) == {n//cells}
        and out["decisions"] and out["top1"]["exact_p"] < .05
        and out["top1"]["lower95"] > 0 and out["top2"]["lower95"] > -.02)
    return out


def main(args):
    manifest = load("baseline/manifest.json")
    if args.stage == "history":
        old = load("holdout.json")
        result = audit(old["rows"], manifest["holdout"], False)
        result["stale"] = old["rev"] != revision() or old["rules"] != VERSION
        print(json.dumps(result))
        return
    sig = signature()
    n = 4*len(arenas) if args.stage == "screen" else 1200
    banned = set(manifest["screen"] + manifest["holdout"]) | set(range(743000,743200))
    banned.update(r["seed"] for r in load("baseline/runs/dd11_history.json")["pairs"])
    rng = secrets.SystemRandom()
    seeds = []
    while len(seeds) < n:
        seed = rng.randrange(1,2**31)
        if seed not in banned:
            seeds.append(seed)
            banned.add(seed)
    spec = [sig, args.variant, args.stage, seeds]
    commitment = hashlib.sha256(json.dumps(spec).encode()).hexdigest()
    print(json.dumps(dict(commitment=commitment,signature=sig,n=n,variant=args.variant,stage=args.stage)),flush=True)
    jobs = ((i,seed,seat(i),args.variant) for i,seed in enumerate(seeds))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = []
        for row in pool.map(pair, jobs, chunksize=1):
            rows.append(row)
            if len(rows) % 10 == 0:
                print(json.dumps(dict(done=len(rows),total=n)),flush=True)
    if signature() != sig:
        raise RuntimeError("Revision changed. Invalid trial.")
    print(json.dumps(dict(commitment=commitment, spec=spec,
        metrics=audit(rows,seeds,True,args.stage=="confirm"),rows=rows)),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("history","screen","confirm"), default="history")
    parser.add_argument("--variant", choices=("dd2","projection"), default="dd2")
    parser.add_argument("--workers", type=int, choices=range(1,5), default=3)
    main(parser.parse_args())
