import glob, sys
from pathlib import Path

import pandas as pd

LOGS = sys.argv[1] if len(sys.argv) > 1 else "logs/final"
MAX_HANDS, TOTAL = 1000, 200_000
REQUIRED = ["hand_number", "button_position", "action_sequence", "pot_size_progression",
            "stack_agent_a_after", "stack_agent_b_after"]
problems = {}


def flag(kind, path, detail):
    problems.setdefault(kind, []).append(f"{Path(path).parent.name}/{Path(path).name}: {detail}")


files = sorted(glob.glob(f"{LOGS}/*/leg_*.parquet"))
for f in files:
    df = pd.read_parquet(f)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        sys.exit(f"{f} lacks columns {missing}; columns are {list(df.columns)}")
    a, b = df["stack_agent_a_after"].astype(int), df["stack_agent_b_after"].astype(int)
    if ((a + b) != TOTAL).any():
        flag("chips not conserved", f, f"first bad hand {int((a + b != TOTAL).idxmax())}")
    if ((a < 0) | (b < 0)).any():
        flag("negative stack", f, "")
    if list(df["hand_number"]) != list(range(len(df))):
        flag("hand numbers not contiguous", f, "")
    if (df["button_position"].iloc[1:].values == df["button_position"].iloc[:-1].values).any():
        flag("button did not alternate", f, "")
    busted = (a.iloc[-1] == 0) or (b.iloc[-1] == 0)
    if len(df) < MAX_HANDS and not busted:
        flag("ended early without a bust", f, f"{len(df)} hands")
    if len(df) == MAX_HANDS and busted:
        flag("bust on the last hand (fine, just noting)", f, "")
    for i, row in df.iterrows():
        n_actions = len(row["action_sequence"].split(";")) if row["action_sequence"] else 0
        pots = [int(p) for p in row["pot_size_progression"].split(";")] if row["pot_size_progression"] else []
        if len(pots) != n_actions:
            flag("pot/action count mismatch", f, f"hand {i}")
            break
        if any(y < x for x, y in zip(pots, pots[1:])):
            flag("pot decreased within a hand", f, f"hand {i}")
            break

print(f"audited {len(files)} legs in {LOGS}")
if not problems:
    print("no invariant violations")
for kind, items in problems.items():
    print(f"\n{kind}: {len(items)}")
    for line in items[:5]:
        print("   ", line)