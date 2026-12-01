import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pokerbot_core

for iters in (500, 5000):
    s = pokerbot_core.PyDeepSolver(train_iterations=iters)
    print(f"\n{iters} iterations: BB per hand won by the trained strategy, inside its own game")
    for depth in (4, 10, 30, 100, 300, 1000):
        u = s.evaluate_vs("uniform", 4000, depth)
        c = s.evaluate_vs("call", 4000, depth)
        print(f"  {depth:5d} BB:  vs uniform {u:+.2f}   vs always-call {c:+.2f}", flush=True)