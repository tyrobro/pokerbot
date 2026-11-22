"""Does equity-bucket granularity or bucketing noise explain L5's gap to L4?
Sweeps the deep solver over (num_buckets, bucketing_trials), with training
iterations scaled by bucket count. Each config plays the same decks and
opponent seeds so differences can be paired. Scores are the L5 agent's
(final_stack - start) / start per match, over both seat orders."""

import argparse
import csv
import itertools
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pokerbot_core
from agents.math_agents import MathLevel2Agent, MathLevel3Agent, MathLevel4Agent
from agents.pd_archetypes import AlwaysCooperateAgent
from orchestrator.match_runner import run_match

OPPONENTS = {
    "l2": lambda seed: MathLevel2Agent(),
    "l3": lambda seed: MathLevel3Agent(seed=seed),
    "l4": lambda seed: MathLevel4Agent(seed=seed),
}
# (label, starting stack in big blinds, escalating blinds?)
SETTINGS = [("100BB-flat", 100, False), ("1000BB-escalating", 1000, True)]
BUCKETS = [10, 30, 60]
TRIALS = [50, 300]


def mean_se(xs):
    m = statistics.mean(xs)
    se = statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else float("nan")
    return m, se


def play_series(solver, opponent, depth_bb, escalate, n, max_hands, base_seed):
    start = depth_bb * 100
    scores = []
    for i in range(n):
        for subj_is_a in (True, False):
            subj = AlwaysCooperateAgent(shared_l5_solver=solver, seed=base_seed + i)
            opp = OPPONENTS[opponent](base_seed + 1000 + i)
            a, b = (subj, opp) if subj_is_a else (opp, subj)
            r = run_match(
                a, b, starting_stack=start, initial_small_blind=50, initial_big_blind=100,
                blind_escalation_interval_hands=20 if escalate else 0, max_hands=max_hands,
                seed=base_seed + i * 2 + (0 if subj_is_a else 1),
            )
            final = r["final_stack_a"] if subj_is_a else r["final_stack_b"]
            scores.append((final - start) / start)
    return scores


def lookup_delta(solver, before):
    if not hasattr(solver, "lookup_counts"):
        return None
    after = solver.lookup_counts()
    d = [a - b for a, b in zip(after, before)]
    total = max(sum(d), 1)
    return tuple(100.0 * x / total for x in d)  # exact %, nearest %, L4 %


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="matches per seat order, per cell")
    ap.add_argument("--max-hands", type=int, default=200)
    ap.add_argument("--iters-per-bucket", type=int, default=50)
    ap.add_argument("--opponent", choices=sorted(OPPONENTS), default="l4")
    ap.add_argument("--include-old", action="store_true", help="also run the old compressed-key solver")
    args = ap.parse_args()

    solvers = {}  # label -> (solver, info_sets or None)
    for nb, tr in itertools.product(BUCKETS, TRIALS):
        iters = args.iters_per_bucket * nb
        t0 = time.perf_counter()
        s = pokerbot_core.PyDeepSolver(
            num_buckets=nb, bucketing_trials=tr, max_raises_per_street=2, seed=1, train_iterations=iters
        )
        label = f"deep b={nb:<2d} t={tr:<3d}"
        solvers[label] = (s, s.info_set_count())
        print(f"built {label} ({iters} iters) in {time.perf_counter() - t0:.0f}s, {s.info_set_count()} info sets", flush=True)
    if args.include_old:
        t0 = time.perf_counter()
        old = pokerbot_core.PyCFRSolver(
            num_buckets=10, bucketing_trials=50, max_raises_per_street=2, seed=1, train_iterations=500
        )
        solvers["old  b=10 t=50 "] = (old, None)
        print(f"built old solver in {time.perf_counter() - t0:.0f}s", flush=True)

    control = "deep b=10 t=50 "
    results = {}  # (setting, label) -> (scores, lookup mix)
    for setting, depth, escalate in SETTINGS:
        print(f"\n=== {setting} vs {args.opponent.upper()} (n={2 * args.n} per row) ===", flush=True)
        for label, (solver, _) in solvers.items():
            before = solver.lookup_counts() if hasattr(solver, "lookup_counts") else None
            scores = play_series(solver, args.opponent, depth, escalate, args.n, args.max_hands, 1000 + depth)
            mix = lookup_delta(solver, before) if before is not None else None
            results[(setting, label)] = (scores, mix)
            m, se = mean_se(scores)
            mixs = f"  lookups exact/nearest/L4 = {mix[0]:.0f}/{mix[1]:.0f}/{mix[2]:.0f}%" if mix else ""
            print(f"  {label}: mean {m:+.3f} (SE {se:.3f}){mixs}", flush=True)

    print("\n=== Difference from control (deep b=10 t=50), paired by seed ===")
    rows = []
    for setting, _, _ in SETTINGS:
        base = results[(setting, control)][0]
        print(f"\n{setting}:")
        for label in solvers:
            scores, _ = results[(setting, label)]
            diffs = [x - y for x, y in zip(scores, base)]
            dm, dse = mean_se(diffs)
            flag = "  <- beyond 2 SE" if label != control and abs(dm) > 2 * dse else ""
            info = solvers[label][1]
            print(f"  {label}: {dm:+.3f} (SE {dse:.3f}){flag}")
            m, se = mean_se(scores)
            rows.append([setting, label.strip(), info, f"{m:.4f}", f"{se:.4f}", f"{dm:.4f}", f"{dse:.4f}"])

    out = Path("analysis/output")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "bucket_sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "config", "info_sets", "mean", "se", "diff_vs_control", "diff_se"])
        w.writerows(rows)
    print("\nwrote analysis/output/bucket_sweep.csv")