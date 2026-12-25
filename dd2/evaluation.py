"""Batched terminal forecasts, shared by search and offline checks."""
import hashlib
import json
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"runs/dd2"
MASK = (1<<32)-1


def rollout(hp, edge, seed):
    hp = list(hp)
    def draw():
        nonlocal seed
        seed = (seed*1664525 + 1013904223) & MASK
        return seed >> 8
    for turn in range(30):
        alive = [j for j,h in enumerate(hp) if h > 0]
        if hp[0] <= 0:
            return min(len(hp),1+len(alive))
        if len(alive) < 2:
            return 1
        for j in range(len(alive)-1,0,-1):
            k = draw()%(j+1)
            alive[j],alive[k] = alive[k],alive[j]
        advantage = int(edge*5/(5+turn))
        for a,b in zip(alive[::2],alive[1::2]):
            loser = b if draw()%10000 < 5000+advantage*((a==0)-(b==0)) else a
            hp[loser] -= 2+draw()%4
    return 1+sum(h>hp[0] for h in hp[1:])


def portable(batch, samples):
    if not 1<=samples<=4096:
        raise ValueError("samples")
    rows = []
    for hp,edge,seed in batch:
        if not 2<=len(hp)<=4 or abs(edge)>3500:
            raise ValueError("invalid lobby")
        counts = [0]*4
        for i in range(samples):
            counts[rollout(hp,edge,seed+i*2654435761)-1] += 1
        rows.append(counts)
    return rows


def signature(mod):
    return hashlib.sha256(Path(mod.__file__).read_bytes()+Path(__file__).read_bytes()).hexdigest()


def backend():
    try:
        import dd2_native as mod
        bench = json.loads((ROOT/"native.json").read_text())
        if (bench["sha256"] == signature(mod) and bench["cases"] >= 10000 and
                bench["exact"] and bench["speedup"] >= 5):
            return mod.ranks
    except (ImportError, OSError, ValueError, KeyError):
        pass
    return portable


def benchmark(n=10000):
    import dd2_native as mod
    rng = random.Random(127)
    scenarios = [([rng.randint(0,10) for j in range(2+i%3)],rng.randint(-3500,3500),
                  rng.getrandbits(32)) for i in range(n)]
    def test(fn):
        t = time.perf_counter()
        out = fn(scenarios,16)
        return out,time.perf_counter()-t
    p,a = test(portable)
    r,b = test(mod.ranks)
    report = dict(cases=n,exact=p==r,python_s=a,native_s=b,speedup=a/b,sha256=signature(mod))
    ROOT.mkdir(exist_ok=True,parents=True)
    (ROOT/"native.json").write_text(json.dumps(report,indent=2))
    print(report)
    if p!=r:
        raise AssertionError("Native parity")


if __name__ == "__main__":
    benchmark()
