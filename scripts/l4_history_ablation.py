"""Item #2: does cross-hand history change how L4 performs? Plays L4 with
and without history on identical seeds vs. the same opponents, using the
real per-hand orchestrator (play_leg) so the memory hooks fire. Memory
persists across both legs of a pairing, as in the tournament."""

import argparse, contextlib, io, math, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.math_agents import MathLevel2Agent, MathLevel3Agent, MathLevel4Agent
from agents.pd_archetypes import AlwaysDefectAgent, TitForTatAgent
from orchestrator.round_robin import play_leg

START = 100_000
OPPONENTS = {
    "L2": lambda s: MathLevel2Agent(),
    "L3": lambda s: MathLevel3Agent(seed=s),
    "L4-nohist": lambda s: MathLevel4Agent(seed=s, use_history=False),
    "AlwaysDefect": lambda s: AlwaysDefectAgent(),
    "TitForTat": lambda s: TitForTatAgent(),
}


def pairing(use_history, make_opp, trial, max_hands):
    subject = MathLevel4Agent(seed=10_000 + trial, use_history=use_history)
    opp = make_opp(20_000 + trial)
    config = {"starting_stack": START, "initial_small_blind": 50, "initial_big_blind": 100,
              "blind_escalation_interval_hands": 20, "max_hands": max_hands, "seed": 5_000 + trial}
    total = 0.0
    with contextlib.redirect_stdout(io.StringIO()):  # play_leg prints progress
        for leg in (1, 2):
            r = play_leg(subject, opp, leg, config)
            total += (r["final_stack_a"] - START) / START
    return total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12, help="pairings (2 legs each) per opponent")
    ap.add_argument("--max-hands", type=int, default=150)
    args = ap.parse_args()

    print(f"L4 with history minus L4 without, paired by seed (n={args.n} pairings per row)")
    for name, make_opp in OPPONENTS.items():
        diffs = []
        for t in range(args.n):
            diffs.append(pairing(True, make_opp, t, args.max_hands) - pairing(False, make_opp, t, args.max_hands))
        se = statistics.stdev(diffs) / math.sqrt(len(diffs))
        flag = "  <- beyond 2 SE" if abs(statistics.mean(diffs)) > 2 * se else ""
        print(f"  vs {name:12s}: {statistics.mean(diffs):+.3f} (SE {se:.3f}){flag}", flush=True)