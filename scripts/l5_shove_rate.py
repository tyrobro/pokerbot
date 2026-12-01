import glob
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml.features import parse_action_sequence

hands = shoves = 0
for f in glob.glob("logs/corpus/shards/l[123]_vs_l5__*.parquet"):
    for _, r in pd.read_parquet(f).iterrows():
        pre = [e for e in parse_action_sequence(r["action_sequence"], r["button_position"])
               if e["street"] == "PREFLOP" and e["player"] == "B"]
        if pre:
            hands += 1
            shoves += pre[0]["action_type"] == "ALL_IN"
print(f"L5 first preflop action is ALL_IN in {shoves}/{hands} hands ({100 * shoves / max(hands, 1):.0f}%)")