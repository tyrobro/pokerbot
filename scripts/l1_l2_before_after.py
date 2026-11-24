"""Item 3A: what did the real-percentile fix do to L1/L2 in play?
New agents play with tournament settings (1000 hands, blinds x1.2 every
20 hands), both seat orders. Score = per-PAIRING sum over two legs, same
units as the tournament. 'Before' = the one tournament pairing each of
grid_m1_k1 / grid_m2_k1 played against the matching opponent (their ML
weight is 0, so they are the old L1/L2 plus a scalar round trip)."""

import argparse, math, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from agents.math_agents import MathLevel1Agent, MathLevel2Agent, MathLevel3Agent, MathLevel4Agent
from agents.pd_archetypes import AlwaysDefectAgent
from orchestrator.match_runner import run_match

START = 100_000
OPPS = {
    "L3": ("grid_m3_k1", lambda s: MathLevel3Agent(seed=s)),
    "L4": ("grid_m4_k1", lambda s: MathLevel4Agent(seed=s)),
    "AlwaysDefect": ("pd_always_defect", lambda s: AlwaysDefectAgent()),
}
SUBJECTS = {"L1": ("grid_m1_k1", lambda s: MathLevel1Agent()), "L2": ("grid_m2_k1", lambda s: MathLevel2Agent())}


def pairing_score(make_subj, make_opp, trial, max_hands):
    total = 0.0
    for subj_is_a in (True, False):
        subj, opp = make_subj(trial), make_opp(5000 + trial)
        a, b = (subj, opp) if subj_is_a else (opp, subj)
        r = run_match(a, b, seed=trial * 2 + (0 if subj_is_a else 1), max_hands=max_hands,
                      blind_escalation_interval_hands=20)
        final = r["final_stack_a"] if subj_is_a else r["final_stack_b"]
        total += (final - START) / START
    return total


def old_score(df, a, b):
    row = df[((df.agent_a_id == a) & (df.agent_b_id == b)) | ((df.agent_a_id == b) & (df.agent_b_id == a))]
    if row.empty:
        return float("nan")
    r = row.iloc[0]
    return r.pairing_score_a if r.agent_a_id == a else r.pairing_score_b


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--max-hands", type=int, default=1000)
    args = ap.parse_args()
    df = pd.read_parquet("logs/final/pairings_summary.parquet")
    for sname, (sid, make_subj) in SUBJECTS.items():
        for oname, (oid, make_opp) in OPPS.items():
            s = [pairing_score(make_subj, make_opp, t, args.max_hands) for t in range(args.n)]
            se = statistics.stdev(s) / math.sqrt(len(s))
            print(f"{sname} vs {oname:12s}: new {statistics.mean(s):+.2f} (SE {se:.2f}, n={len(s)})"
                  f"   | old tournament pairing ({sid}): {old_score(df, sid, oid):+.2f}", flush=True)