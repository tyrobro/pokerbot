"""Item 3B (part 1): tune L1/L2 percentile thresholds with a held-out check.
Tuning field: L2, L3, TitForTat. Held-out: L4, Pavlov, Grudger (+ AlwaysDefect
as a stress test, not part of the adoption decision). Score per pairing =
sum over two legs of (final - start) / start, as in the tournament."""

import argparse, contextlib, csv, io, itertools, math, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pokerbot_core
from agents.base import Agent
from agents.math_agents import MathLevel2Agent, MathLevel3Agent, MathLevel4Agent, _translate
from agents.pd_archetypes import AlwaysDefectAgent, GrudgerAgent, PavlovAgent, TitForTatAgent
from orchestrator.round_robin import play_leg

START = 100_000
RAISE_ABOVE = [0.75, 0.85, 0.92]
FOLD_BELOW = [0.30, 0.50, 0.70]
DEFAULT = (0.85, 0.50)
TUNING = {"L2": lambda s: MathLevel2Agent(), "L3": lambda s: MathLevel3Agent(seed=s),
          "TitForTat": lambda s: TitForTatAgent()}
HELD_OUT = {"L4": lambda s: MathLevel4Agent(seed=s), "Pavlov": lambda s: PavlovAgent(),
            "Grudger": lambda s: GrudgerAgent()}
STRESS = {"AlwaysDefect": lambda s: AlwaysDefectAgent()}


class ThresholdAgent(Agent):
    def __init__(self, level, raise_above, fold_below, raise_size="HALF"):
        self.fn = pokerbot_core.l1_recommend_cfg_py if level == 1 else pokerbot_core.l2_recommend_cfg_py
        self.cfg = (raise_above, fold_below, raise_size)

    def decide_action(self, state):
        kind, size = self.fn(state, *self.cfg)
        return _translate(kind, size, state.bet_to_call)


def pairing(level, cell, make_opp, trial, max_hands):
    subject = ThresholdAgent(level, *cell)
    opp = make_opp(20_000 + trial)
    config = {"starting_stack": START, "initial_small_blind": 50, "initial_big_blind": 100,
              "blind_escalation_interval_hands": 20, "max_hands": max_hands, "seed": 5_000 + trial}
    score, hands = 0.0, 0
    with contextlib.redirect_stdout(io.StringIO()):  # play_leg prints progress
        for leg in (1, 2):
            r = play_leg(subject, opp, leg, config)
            score += (r["final_stack_a"] - START) / START
            hands += r["hands_played"]
    return score, hands


def mean_se(xs):
    se = statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else float("nan")
    return statistics.mean(xs), se


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="pairings per cell per opponent")
    ap.add_argument("--max-hands", type=int, default=1000)
    args = ap.parse_args()
    rows = []

    for level in (1, 2):
        print(f"\n===== L{level}: tuning field {list(TUNING)} (n={args.n} pairings each) =====", flush=True)
        results = {}
        for ra, fb in itertools.product(RAISE_ABOVE, FOLD_BELOW):
            per_opp, hands = [], []
            for name, make_opp in TUNING.items():
                out = [pairing(level, (ra, fb, "HALF"), make_opp, t, args.max_hands) for t in range(args.n)]
                per_opp.append(statistics.mean(s for s, _ in out))
                hands.append(statistics.mean(h for _, h in out))
                rows.append([level, ra, fb, "tuning", name, f"{per_opp[-1]:.4f}", f"{hands[-1]:.1f}"])
            overall = statistics.mean(per_opp)
            results[(ra, fb)] = overall
            tag = "  <- default" if (ra, fb) == DEFAULT else ""
            print(f"  raise>={ra:.2f} fold<{fb:.2f}: overall {overall:+.3f}  "
                  f"[{' '.join(f'{n}={v:+.2f}' for n, v in zip(TUNING, per_opp))}]  "
                  f"mean hands/pairing {statistics.mean(hands):.0f}{tag}", flush=True)

        best = max(results, key=results.get)
        print(f"  best cell on tuning field: raise>={best[0]:.2f} fold<{best[1]:.2f} ({results[best]:+.3f})")
        if best == DEFAULT:
            print("  best is the default: nothing to adopt for this level.")
            continue

        print(f"  held-out check: best minus default, paired by seed")
        pooled = []
        for field, label in ((HELD_OUT, "held-out"), (STRESS, "stress")):
            for name, makmate_opp in field.items():
                diffs = []
                for t in range(args.n):
                    b, _ = pairing(level, (*best, "HALF"), make_opp, t, args.max_hands)
                    d, _ = pairing(level, (*DEFAULT, "HALF"), make_opp, t, args.max_hands)
                    diffs.append(b - d)
                m, se = mean_se(diffs)
                if label == "held-out":
                    pooled.extend(diffs)
                rows.append([level, *best, label, name, f"{m:.4f}", f"{se:.4f}"])
                print(f"    {label:8s} vs {name:12s}: {m:+.3f} (SE {se:.3f})", flush=True)
        pm, pse = mean_se(pooled)
        verdict = "ADOPT" if pm > 2 * pse else "DO NOT ADOPT"
        print(f"  pooled held-out gain: {pm:+.3f} (SE {pse:.3f}) -> {verdict}")

    out = Path("analysis/output")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "tune_l1_l2.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["level", "raise_above", "fold_below", "phase", "opponent", "value", "extra"])
        w.writerows(rows)
    print("\nwrote analysis/output/tune_l1_l2.csv")