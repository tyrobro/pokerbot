import cProfile, pstats, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pokerbot_core

s = pokerbot_core.PyDeepSolver(train_iterations=0)
t0 = time.perf_counter()
s.train_more(1000)
total = time.perf_counter() - t0
print(f"1000 iterations: {total:.1f}s ({1000 * 1e3 / 1000 * total / 1000:.1f} ms/iter)")
dealms, travms = s.timing_ms()
print(f"deal sampling (bucketing): {dealms:.0f} ms   tree traversal: {travms:.0f} ms")