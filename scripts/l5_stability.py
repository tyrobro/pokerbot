import argparse, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pokerbot_core


def read_strategies(path):
    """info-set key -> (mass, {action: probability}), from a saved blueprint."""
    out = {}
    with open(path, encoding="utf-8") as f:
        next(f)  # header
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) != 9:
                continue
            sums = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in p[7].split(",") if kv}
            mass = sum(sums.values())
            if mass > 0:
                out[tuple(p[:7])] = (mass, {a: v / mass for a, v in sums.items()})
    return out


def distance(a, b, min_mass):
    """Visit-weighted mean total variation between two snapshots, over info sets
    trained (mass >= min_mass) in the LATER snapshot b and present in both."""
    num = den = 0.0
    shared = 0
    for k, (mb, sb) in b.items():
        if mb < min_mass or k not in a:
            continue
        sa = a[k][1]
        acts = set(sa) | set(sb)
        tv = 0.5 * sum(abs(sa.get(x, 0.0) - sb.get(x, 0.0)) for x in acts)
        num += mb * tv
        den += mb
        shared += 1
    return (num / den if den else float("nan")), shared


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=50_000)
    ap.add_argument("--doublings", type=int, default=4)
    ap.add_argument("--min-mass", type=float, default=1.0)
    args = ap.parse_args()

    s = pokerbot_core.PyDeepSolver(num_buckets=10, bucketing_trials=50, max_raises_per_street=2,
                                   seed=1, train_iterations=0)
    tmp = Path(tempfile.mkdtemp())
    snaps, done = {}, 0
    t = args.start
    for _ in range(args.doublings + 1):
        s.train_more(t - done)
        done = t
        path = tmp / f"bp_{t}.txt"
        s.save(str(path))
        snaps[t] = read_strategies(path)
        print(f"saved snapshot at {t} iterations ({len(snaps[t])} trained info sets)", flush=True)
        t *= 2

    print("\nT -> 2T: visit-weighted mean TV distance between average strategies (0 = identical)")
    ts = sorted(snaps)
    for a, b in zip(ts, ts[1:]):
        d, n = distance(snaps[a], snaps[b], args.min_mass)
        print(f"  {a:7d} -> {b:7d}: {d:.4f}  over {n} shared info sets")