import argparse, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pokerbot_core

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=1_000_000)
    ap.add_argument("--out", default="ml/blueprints/l5_deep.bin")
    ap.add_argument("--checkpoint-every", type=int, default=100_000)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        s = pokerbot_core.PyDeepSolver.load(str(out))
        print(f"resuming from {out} at {s.iterations_done()} iterations", flush=True)
    else:
        s = pokerbot_core.PyDeepSolver(num_buckets=10, bucketing_trials=50, max_raises_per_street=2,
                                       seed=1, train_iterations=0)
    while s.iterations_done() < args.iters:
        step = min(args.checkpoint_every, args.iters - s.iterations_done())
        t0 = time.perf_counter()
        s.train_more(step)
        s.save(str(out))
        print(f"{s.iterations_done():8d} iterations, {s.info_set_count()} info sets "
              f"(+{time.perf_counter() - t0:.0f}s), saved", flush=True)
    print("done")