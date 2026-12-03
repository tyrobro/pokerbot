import argparse, math, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pokerbot_core
from agents.math_agents import MathLevel2Agent, MathLevel3Agent, MathLevel4Agent
from agents.pd_archetypes import AlwaysCooperateAgent
from orchestrator.match_runner import run_match

try:
    import psutil
    def rss_gb():
        return psutil.Process().memory_info().rss / 1e9
except ImportError:
    def rss_gb():
        return float("nan")

START = 100_000
OPPS = {"L2": lambda t: MathLevel2Agent(), "L3": lambda t: MathLevel3Agent(seed=t),
        "L4": lambda t: MathLevel4Agent(seed=t)}


def real_scores(solver, n, max_hands=200):
    xs = []
    for mk in OPPS.values():
        for t in range(n):
            for l5_is_a in (True, False):
                l5, opp = AlwaysCooperateAgent(shared_l5_solver=solver, seed=t), mk(t)
                a, b = (l5, opp) if l5_is_a else (opp, l5)
                r = run_match(a, b, starting_stack=START, initial_small_blind=50, initial_big_blind=100,
                              blind_escalation_interval_hands=20, max_hands=max_hands,
                              seed=t * 2 + int(not l5_is_a))
                xs.append(((r["final_stack_a"] if l5_is_a else r["final_stack_b"]) - START) / START)
    return statistics.mean(xs), statistics.stdev(xs) / math.sqrt(len(xs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", default="20000,80000,200000")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--mem-limit-gb", type=float, default=14.0)
    args = ap.parse_args()
    cps = [int(x) for x in args.checkpoints.split(",")]

    for raises in (2, 3):
        print(f"\n=== max_raises_per_street={raises}, 10 buckets ===", flush=True)
        s = pokerbot_core.PyDeepSolver(num_buckets=10, bucketing_trials=50, max_raises_per_street=raises,
                                       seed=1, train_iterations=0)
        done = 0
        try:
            for cp in cps:
                t0 = time.perf_counter()
                s.train_more(cp - done)
                done = cp
                secs = time.perf_counter() - t0
                mem = rss_gb()
                abstract = s.evaluate_vs("threshold", 3000, 100)
                m, se = real_scores(s, args.n)
                print(f"  {cp:7d} iters (+{secs:.0f}s, {s.info_set_count()} info sets, RSS {mem:.1f} GB): "
                      f"abstract vs threshold {abstract:+.2f} | real vs L2/L3/L4 {m:+.3f} (SE {se:.3f})",
                      flush=True)
                if mem == mem and mem > args.mem_limit_gb:
                    print(f"  stopping: memory {mem:.1f} GB above the {args.mem_limit_gb} GB guard")
                    break
        except BaseException as e:  # includes the Rust PanicException on the node budget
            print(f"  FAILED at {done} iterations: {type(e).__name__}: {e}")