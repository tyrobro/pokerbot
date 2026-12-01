import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pokerbot_core

s = pokerbot_core.PyDeepSolver(train_iterations=500)
done = 500
for target in (5000, 10000, 20000, 40000, 80000, 160000, 320000, 640000):
    if target > done:
        t0 = time.perf_counter()
        s.train_more(target - done)
        done = target
        print(f"  (trained to {done} in {time.perf_counter() - t0:.0f}s)")
    row = {d: s.evaluate_vs("threshold", 3000, d) for d in (30, 100, 300)}
    print(f"{done:6d} iters: " + "  ".join(f"{d}BB {v:+.2f}" for d, v in row.items()), flush=True)