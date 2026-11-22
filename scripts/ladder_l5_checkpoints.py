"""Item #1 (revised): does more CFR training make the L5 blueprint
stronger in REAL play? Replaces the LBR-based check, which turned out to
be degenerate (pinned at its ceiling of 1.0 regardless of training).

Measures strength with actual matches through the real engine and real
chip math, not the normalized abstraction:
  (a) each checkpoint vs. each less-trained checkpoint
  (b) each checkpoint vs. MathLevel4Agent (the agent that beat L5 in
      the final tournament)
Scores are per-match (final_stack - 100000) / 100000 from the
checkpoint's own perspective, averaged over both seat orders.
"""

import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pokerbot_core
from agents.math_agents import MathLevel4Agent
from agents.pd_archetypes import AlwaysCooperateAgent
from orchestrator.match_runner import run_match

CHECKPOINTS = [10, 50, 150, 500]
MATCHES_PER_SEAT = 30      # raise for tighter error bars
MAX_HANDS = 300
START = 100_000


def build_solver(iterations):
    t0 = time.perf_counter()
    solver = pokerbot_core.PyCFRSolver(
        num_buckets=10, bucketing_trials=50, max_raises_per_street=2,
        seed=1, train_iterations=iterations,
    )
    print(f"  built {iterations}-iteration blueprint in {time.perf_counter() - t0:.0f}s", flush=True)
    return solver


def play_series(make_subject, make_opponent, n_per_seat, base_seed):
    """Returns the SUBJECT's per-match scores over both seat orders."""
    scores = []
    for i in range(n_per_seat):
        r = run_match(
            make_subject(base_seed + i), make_opponent(base_seed + 1000 + i),
            seed=base_seed + i, max_hands=MAX_HANDS, blind_escalation_interval_hands=20,
        )
        scores.append((r["final_stack_a"] - START) / START)
        r = run_match(
            make_opponent(base_seed + 2000 + i), make_subject(base_seed + 3000 + i),
            seed=base_seed + 5000 + i, max_hands=MAX_HANDS, blind_escalation_interval_hands=20,
        )
        scores.append((r["final_stack_b"] - START) / START)
    return scores


def summarize(scores):
    mean = statistics.mean(scores)
    se = statistics.stdev(scores) / math.sqrt(len(scores)) if len(scores) > 1 else float("nan")
    return mean, se


if __name__ == "__main__":
    print("Building blueprints (this is the slow part)...", flush=True)
    solvers = {n: build_solver(n) for n in CHECKPOINTS}

    def l5(n):
        return lambda seed: AlwaysCooperateAgent(shared_l5_solver=solvers[n], seed=seed)

    print("\n(a) More-trained vs. less-trained checkpoint (score is for the MORE-trained one)")
    for i, weak in enumerate(CHECKPOINTS):
        for strong in CHECKPOINTS[i + 1:]:
            scores = play_series(l5(strong), l5(weak), MATCHES_PER_SEAT, base_seed=100 * strong + weak)
            mean, se = summarize(scores)
            print(f"  {strong:4d} vs {weak:4d}: mean {mean:+.3f}  (SE {se:.3f}, n={len(scores)})", flush=True)

    print("\n(b) Each checkpoint vs. MathLevel4Agent (score is for the L5 checkpoint)")
    for n in CHECKPOINTS:
        scores = play_series(l5(n), lambda seed: MathLevel4Agent(seed=seed), MATCHES_PER_SEAT, base_seed=900 + n)
        mean, se = summarize(scores)
        print(f"  L5@{n:4d} vs L4: mean {mean:+.3f}  (SE {se:.3f}, n={len(scores)})", flush=True)