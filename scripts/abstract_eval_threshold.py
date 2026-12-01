import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pokerbot_core

s = pokerbot_core.PyDeepSolver(train_iterations=5000)
for depth in (10, 30, 100, 300, 1000):
    vals = [s.evaluate_vs("threshold", 4000, depth) for _ in range(3)]  # 3 repeats: crude noise check
    print(f"{depth:5d} BB vs threshold opponent: " + "  ".join(f"{v:+.2f}" for v in vals), flush=True)