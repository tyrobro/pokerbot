import argparse, math, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pokerbot_core
from agents.math_agents import MathLevel2Agent, MathLevel3Agent, MathLevel4Agent
from agents.pd_archetypes import AlwaysCooperateAgent
from orchestrator.match_runner import run_match

START, MAX_HANDS = 100_000, 200
OPPS = {"L2": lambda t: MathLevel2Agent(), "L3": lambda t: MathLevel3Agent(seed=t),
        "L4": lambda t: MathLevel4Agent(seed=t)}


def real_scores(solver, n):
    """Same seeds at every checkpoint, so differences are paired."""
    xs = []
    for mk in OPPS.values():
        for t in range(n):
            for l5_is_a in (True, False):
                l5, opp = AlwaysCooperateAgent(shared_l5_solver=solver, seed=t), mk(t)
                a, b = (l5, opp) if l5_is_a else (opp, l5)
                r = run_match(a, b, starting_stack=START, initial_small_blind=50, initial_big_blind=100,
                              blind_escalation_interval_hands=20, max_hands=MAX_HANDS,
                              seed=t * 2 + int(not l5_is_a))
                xs.append(((r["final_stack_a"] if l5_is_a else r["final_stack_b"]) - START) / START)
    return xs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--buckets", default="10,30")
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--checkpoints", default="20000,40000,80000,160000")
    ap.add_argument("--n", type=int, default=15, help="match pairs per opponent per checkpoint")
    args = ap.parse_args()
    cps = [int(x) for x in args.checkpoints.split(",")]

    for nb in [int(x) for x in args.buckets.split(",")]:
        s = pokerbot_core.PyDeepSolver(num_buckets=nb, bucketing_trials=args.trials, max_raises_per_street=2,
                                       seed=1, train_iterations=0)
        done, rows = 0, []
        print(f"\n=== {nb} buckets, {args.trials} bucketing trials ===", flush=True)
        for cp in cps:
            t0 = time.perf_counter()
            s.train_more(cp - done)
            done = cp
            tr = time.perf_counter() - t0
            abstract = s.evaluate_vs("threshold", 3000, 100)
            xs = real_scores(s, args.n)
            m, se = statistics.mean(xs), statistics.stdev(xs) / math.sqrt(len(xs))
            rows.append((cp, m, se))
            print(f"  {cp:7d} iters (+{tr:.0f}s, {s.info_set_count()} info sets): "
                  f"abstract vs threshold {abstract:+.2f} | real mean vs L2/L3/L4 {m:+.3f} (SE {se:.3f})", flush=True)
        best = max(rows, key=lambda r: r[1])
        pick = min((r for r in rows if r[1] >= best[1] - best[2]), key=lambda r: r[0])
        print(f"  best checkpoint {best[0]}; cheapest within 1 SE of it: {pick[0]}")