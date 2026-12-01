import glob, sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml.features import parse_action_sequence

LOGS = sys.argv[1] if len(sys.argv) > 1 else "logs/final_run2"
WATCH = {"grid_m1_k1", "grid_m1_k3", "grid_m1_k4", "grid_m1_k5", "grid_m3_k1", "grid_m3_k4", "grid_m3_k5"}
stats = defaultdict(lambda: defaultdict(int))
for d in sorted(glob.glob(f"{LOGS}/*_vs_*")):
    name = Path(d).name
    a, b = name.split("__vs__") if "__vs__" in name else name.split("_vs_")
    if not ({a, b} & WATCH):
        continue
    for leg in (1, 2):
        df = pd.read_parquet(Path(d) / f"leg_{leg}.parquet")
        for _, row in df.iterrows():
            for e in parse_action_sequence(row["action_sequence"], row["button_position"]):
                who = a if e["player"] == "A" else b
                if who in WATCH:
                    s = stats[who]
                    s["n"] += 1
                    s[e["action_type"]] += 1

print(f"{'agent':14s} {'n':>7s} {'fold%':>6s} {'check%':>7s} {'call%':>6s} {'raise%':>7s} {'allin%':>7s}")
for ag in sorted(stats):
    s = stats[ag]
    n = s["n"]
    print(f"{ag:14s} {n:7d} " + " ".join(f"{100*s[k]/n:6.1f}" for k in ("FOLD", "CHECK", "CALL", "RAISE", "ALL_IN")))