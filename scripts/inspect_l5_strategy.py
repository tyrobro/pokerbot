import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pokerbot_core

ORDER = ["PREFLOP", "FLOP", "TURN", "RIVER"]

if __name__ == "__main__":
    for iters in [10, 150, 500]:
        solver = pokerbot_core.PyCFRSolver(
            num_buckets=10, bucketing_trials=50, max_raises_per_street=2, seed=1, train_iterations=iters
        )
        rows = {r[0]: r for r in solver.strategy_summary()}
        print(f"\n=== {iters} iterations ===")
        print(f"{'street':8s} {'infosets':>9s} {'thin(<1)':>9s} {'median mass':>12s} {'mean TV':>8s} {'mass-wtd TV':>12s}")
        for s in ORDER:
            if s in rows:
                _, n, thin, med, tv, wtv = rows[s]
                print(f"{s:8s} {n:9d} {thin:9d} {med:12.3f} {tv:8.3f} {wtv:12.3f}")