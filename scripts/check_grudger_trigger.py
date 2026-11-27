import glob, sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml.features import parse_action_sequence

LOGS = sys.argv[1] if len(sys.argv) > 1 else "logs/final"
RATIO = 0.75
GRUDGER = "pd_grudger"


def first_triggers(pair_dir, side):
    """(hand index of first old trigger, first corrected trigger, action type that fired corrected)."""
    hand_no, old_first, new_first, new_kind = 0, None, None, None
    for leg in (1, 2):
        df = pd.read_parquet(Path(pair_dir) / f"leg_{leg}.parquet")
        for _, row in df.iterrows():
            hand_no += 1
            if row["hand_ended_by"] != "SHOWDOWN" or row["winner"] != side:
                continue
            pots = [int(p) for p in row["pot_size_progression"].split(";")] if row["pot_size_progression"] else []
            entries = parse_action_sequence(row["action_sequence"], row["button_position"])
            for e, pot_after in zip(entries, pots):
                if e["player"] == side:
                    continue  # Grudger only looks at the opponent's actions
                amount = e["amount"]
                if old_first is None and pot_after > 0 and amount / pot_after >= RATIO:
                    old_first = hand_no
                pot_before = max(pot_after - amount, 0)
                if new_first is None and pot_before > 0 and amount / pot_before >= RATIO:
                    new_first, new_kind = hand_no, e["action_type"]
    return old_first, new_first, new_kind


rows = []
for d in sorted(glob.glob(f"{LOGS}/*_vs_*")):
    name = Path(d).name
    a, b = name.split("__vs__") if "__vs__" in name else name.split("_vs_")
    if GRUDGER not in (a, b):
        continue
    side = "A" if a == GRUDGER else "B"
    opp = b if side == "A" else a
    rows.append((opp, *first_triggers(d, side)))

print(f"Grudger pairings found: {len(rows)}")
print(f"{'opponent':22s} {'old trigger':>12s} {'corrected':>10s}  fired by")
for opp, old, new, kind in rows:
    print(f"{opp:22s} {str(old or '-'):>12s} {str(new or '-'):>10s}  {kind or ''}")

old_n = sum(1 for r in rows if r[1] is not None)
new_n = sum(1 for r in rows if r[2] is not None)
print(f"\ntriggered with old (pot-after) values: {old_n}/{len(rows)}")
print(f"triggered with corrected (pot-before) values: {new_n}/{len(rows)}")
print("action type that fires the corrected trigger:", dict(Counter(r[3] for r in rows if r[3])))