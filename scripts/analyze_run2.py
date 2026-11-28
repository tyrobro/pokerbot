import glob, sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml.features import parse_action_sequence

LOGS = sys.argv[1] if len(sys.argv) > 1 else "logs/final_run1"

# 1) fold / raise rate per agent, and which agents appear in very short legs
stats = defaultdict(lambda: [0, 0, 0])  # decisions, folds, raises
short = defaultdict(int)
for d in sorted(glob.glob(f"{LOGS}/*_vs_*")):
    name = Path(d).name
    a, b = name.split("__vs__") if "__vs__" in name else name.split("_vs_")
    for leg in (1, 2):
        df = pd.read_parquet(Path(d) / f"leg_{leg}.parquet")
        if len(df) <= 10:
            short[a] += 1
            short[b] += 1
        for _, row in df.iterrows():
            for e in parse_action_sequence(row["action_sequence"], row["button_position"]):
                who = a if e["player"] == "A" else b
                s = stats[who]
                s[0] += 1
                s[1] += e["action_type"] == "FOLD"
                s[2] += e["action_type"] in ("RAISE", "ALL_IN")

print(f"{'agent':22s} {'decisions':>9s} {'fold%':>6s} {'raise%':>7s} {'short legs':>10s}")
for agent in sorted(stats):
    n, f, r = stats[agent]
    print(f"{agent:22s} {n:9d} {100*f/n:6.1f} {100*r/n:7.1f} {short.get(agent, 0):10d}")

# 2) are grid_m4_k2 and grid_m4_k3 really identical?
sm = pd.read_parquet(f"{LOGS}/pairings_summary.parquet")


def scores(agent):
    out = {}
    for _, r in sm.iterrows():
        if r.agent_a_id == agent:
            out[r.agent_b_id] = r.pairing_score_a
        elif r.agent_b_id == agent:
            out[r.agent_a_id] = r.pairing_score_b
    return out


s2, s3 = scores("grid_m4_k2"), scores("grid_m4_k3")
diff = {o: (s2[o], s3[o]) for o in s2 if o in s3 and s2[o] != s3[o]}
print(f"\nm4_k2 vs m4_k3: {len(diff)} of {len(set(s2) & set(s3))} shared opponents differ")
for o, v in list(diff.items())[:10]:
    print(f"   {o}: k2={v[0]:+.2f} k3={v[1]:+.2f}")