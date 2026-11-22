"""Sprint 15 follow-up, item #1: does the ACTUAL production blueprint
config (10 buckets, max_raises_per_street=2, train_iterations=500 --
the Sprint 14-fixed shared-blueprint config) actually converge to
something reasonable, or is 500 iterations still nowhere near enough
for a 4-street extensive-form game at this scale?

This was NEVER checked -- Sprint 7 validated convergence trend on tiny
test configs only; Sprint 14 profiled WALL-CLOCK COST at production
scale but never convergence QUALITY at that same scale.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pokerbot_core

if __name__ == "__main__":
    print("Training at the ACTUAL production blueprint config used in Sprints 14/15...")
    print("(10 buckets, bucketing_trials=50, max_raises_per_street=2, train_iterations=500)")
    print()

    # Construct via the NORMAL, already-tested PyCFRSolver.__init__ path
    # with train_iterations=0 so NO training happens yet (we want the
    # trace from a controlled, observable train_and_trace call, not
    # folded invisibly into construction).
    solver = pokerbot_core.PyCFRSolver(
        num_buckets=10,
        bucketing_trials=50,
        max_raises_per_street=2,
        seed=1,
        train_iterations=0,
    )
    regret_trace, lbr_trace = solver.train_and_trace(
        more_iterations=500,
        checkpoint_every=25,
        lbr_sample_deals=50,
    )

    print(f"Regret trace: {len(regret_trace)} points")
    print(f"  first 5: {regret_trace[:5]}")
    print(f"  last 5:  {regret_trace[-5:]}")
    print()
    print(f"LBR (sampled exploitability) trace: {len(lbr_trace)} checkpoints")
    for i, val in enumerate(lbr_trace):
        iteration = (i + 1) * 25
        print(f"  iter {iteration:4d}: LBR = {val:.4f}")

    print()
    if len(lbr_trace) >= 4:
        first_quarter = lbr_trace[: len(lbr_trace) // 4]
        last_quarter = lbr_trace[-(len(lbr_trace) // 4):]
        avg_first = sum(first_quarter) / len(first_quarter)
        avg_last = sum(last_quarter) / len(last_quarter)
        print(f"LBR avg (first quarter of training): {avg_first:.4f}")
        print(f"LBR avg (last quarter of training):  {avg_last:.4f}")
        if avg_last < avg_first * 0.7:
            print("-> Still improving meaningfully at iteration 500. Likely UNDERTRAINED.")
        elif avg_last < avg_first * 0.95:
            print("-> Modest continued improvement. Possibly near a plateau, possibly not -- inconclusive from this alone.")
        else:
            print("-> Flat/plateaued. 500 iterations may be enough at THIS config size -- or stuck, not converged (can't distinguish from this alone; compare absolute LBR magnitude too).")