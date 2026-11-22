import math, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pokerbot_core
from agents.math_agents import MathLevel4Agent
from agents.pd_archetypes import AlwaysCooperateAgent
from orchestrator.match_runner import run_match

BB = 100
DEPTHS = [4, 10, 30, 100, 330, 1000]
N = 30            # matches per seat; lower this if it runs too long
MAX_HANDS = 200


def series(make_subject, depth_bb, base_seed, escalate=False):
    start = depth_bb * BB
    scores = []
    for i in range(N):
        for subj_is_a in (True, False):
            subj, opp = make_subject(base_seed + i), MathLevel4Agent(seed=base_seed + 1000 + i)
            a, b = (subj, opp) if subj_is_a else (opp, subj)
            r = run_match(
                a, b, starting_stack=start, initial_small_blind=50, initial_big_blind=100,
                blind_escalation_interval_hands=20 if escalate else 0, max_hands=MAX_HANDS,
                seed=base_seed + i * 2 + (0 if subj_is_a else 1),
            )
            final = r["final_stack_a"] if subj_is_a else r["final_stack_b"]
            scores.append((final - start) / start)
    return scores


def report(label, scores):
    se = statistics.stdev(scores) / math.sqrt(len(scores))
    print(f"  {label}: mean {statistics.mean(scores):+.3f}  (SE {se:.3f}, n={len(scores)})", flush=True)


if __name__ == "__main__":
    t0 = time.perf_counter()
    deep = pokerbot_core.PyDeepSolver(train_iterations=500)
    print(f"deep blueprint built in {time.perf_counter() - t0:.0f}s")
    old = pokerbot_core.PyCFRSolver(
        num_buckets=10, bucketing_trials=50, max_raises_per_street=2, seed=1, train_iterations=500
    )
    mk = lambda solver: (lambda seed: AlwaysCooperateAgent(shared_l5_solver=solver, seed=seed))

    for depth in DEPTHS:
        print(f"\n{depth} BB, no blind escalation (score for the L5 variant vs L4)")
        report("deep solver", series(mk(deep), depth, base_seed=100 * depth))
        report("old solver ", series(mk(old), depth, base_seed=100 * depth))

    print("\n1000 BB with blind escalation (tournament-like)")
    report("deep solver", series(mk(deep), 1000, base_seed=777, escalate=True))
    report("old solver ", series(mk(old), 1000, base_seed=777, escalate=True))

    ex, ne, l4 = deep.lookup_counts()
    total = max(ex + ne + l4, 1)
    print(f"\ndeep solver lookups: exact {ex} ({100*ex/total:.0f}%), nearest {ne} ({100*ne/total:.0f}%), L4 fallback {l4} ({100*l4/total:.0f}%)")