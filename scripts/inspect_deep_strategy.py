import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pokerbot_core

for iters in [50, 150, 500]:
    t0 = time.perf_counter()
    s = pokerbot_core.PyDeepSolver(train_iterations=iters)
    print(f"\n=== {iters} iterations ({time.perf_counter() - t0:.0f}s, {s.info_set_count()} info sets) ===")
    print(f"{'street':8s} {'infosets':>9s} {'trained':>8s} {'mass-wtd TV':>12s}")
    for street, n, trained, tv in s.strategy_summary():
        print(f"{street:8s} {n:9d} {trained:8d} {tv:12.3f}")