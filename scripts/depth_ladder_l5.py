"""Does L5's gap to L4 depend on stack depth? The solver's abstract game
is ~1 pot deep; the tournament is ~330 pots deep. If the stake model is
the main problem, L5 should do much better (relative to L4) in a short-
stacked game, where the abstraction is closer to reality, and worse as
stacks deepen. Blinds do not escalate here, to hold depth constant."""

import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pokerbot_core
from agents.math_agents import MathLevel4Agent
from agents.pd_archetypes import AlwaysCooperateAgent
from orchestrator.match_runner import run_match

BIG_BLIND = 100
DEPTHS_BB = [4, 10, 30, 100, 330]   # starting stack in big blinds; 330 ~ tournament start
MATCHES_PER_SEAT = 30
MAX_HANDS = 200


def play(solver, depth_bb, base_seed):
    start = depth_bb * BIG_BLIND
    scores = []
    for i in range(MATCHES_PER_SEAT):
        for l5_is_a in (True, False):
            l5 = AlwaysCooperateAgent(shared_l5_solver=solver, seed=base_seed + i)
            l4 = MathLevel4Agent(seed=base_seed + 1000 + i)
            a, b = (l5, l4) if l5_is_a else (l4, l5)
            r = run_match(
                a, b, starting_stack=start, initial_small_blind=BIG_BLIND // 2,
                initial_big_blind=BIG_BLIND, blind_escalation_interval_hands=0,
                max_hands=MAX_HANDS, seed=base_seed + i * 2 + (0 if l5_is_a else 1),
            )
            final = r["final_stack_a"] if l5_is_a else r["final_stack_b"]
            scores.append((final - start) / start)
    return scores


if __name__ == "__main__":
    solver = pokerbot_core.PyCFRSolver(
        num_buckets=10, bucketing_trials=50, max_raises_per_street=2, seed=1, train_iterations=500
    )
    print("L5@500 vs L4 by effective depth (score for L5, per match; no blind escalation)")
    for d in DEPTHS_BB:
        s = play(solver, d, base_seed=100 * d)
        mean = statistics.mean(s)
        se = statistics.stdev(s) / math.sqrt(len(s))
        print(f"  {d:4d} BB: mean {mean:+.3f}  (SE {se:.3f}, n={len(s)})", flush=True)