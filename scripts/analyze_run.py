import glob, sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.metrics import build_leaderboard

LOGS = sys.argv[1] if len(sys.argv) > 1 else "logs/final_run1"
MAX_HANDS = 1000

df = pd.read_parquet(f"{LOGS}/pairings_summary.parquet")
print(f"summary rows: {len(df)}, unique pairings: {df.groupby(['agent_a_id', 'agent_b_id']).ngroups}")

lb = build_leaderboard(df).sort_values("sum_pairing_score", ascending=False)
print("\n=== Leaderboard (sorted by sum score) ===")
print(lb.round(3).to_string(index=False))

# Item 7: does more ML influence still hurt within a math level?
grid = lb[lb.agent_id.str.startswith("grid_m")].copy()
grid["m"] = grid.agent_id.str.extract(r"grid_m(\d)")[0].astype(int)
grid["k"] = grid.agent_id.str.extract(r"_k(\d)")[0].astype(int)
print("\n=== Item 7: mean pairing score by math level (rows) x ML level (cols) ===")
print(grid.pivot(index="m", columns="k", values="mean_pairing_score").round(3).to_string())
print("\n=== variance by math level x ML level ===")
print(grid.pivot(index="m", columns="k", values="variance_pairing_score").round(3).to_string())

# Items 4/5: bust timing and leg length
hands, busts = [], 0
for f in glob.glob(f"{LOGS}/*/leg_*.parquet"):
    leg = pd.read_parquet(f)
    n = len(leg)
    hands.append(n)
    if n < MAX_HANDS:
        busts += 1
hs = pd.Series(hands)
print(f"\n=== Leg length (n={len(hs)}) ===")
print(f"busted before cap: {busts} ({busts / len(hs):.0%})")
print(f"hands: mean {hs.mean():.0f}, median {hs.median():.0f}")
print(f"share of legs ending before 40% of cap: {(hs < 0.4 * MAX_HANDS).mean():.0%}")
print(f"share of legs ending within 10 hands:   {(hs <= 10).mean():.1%}")

# Free correctness check
chk = lb.set_index("agent_id").loc[["grid_m5_k1", "pd_always_cooperate"]]
print("\n=== grid_m5_k1 vs pd_always_cooperate ===")
print(chk[["sum_pairing_score", "mean_pairing_score"]].round(3).to_string())