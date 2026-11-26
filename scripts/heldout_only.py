import statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune_l1_l2 import HELD_OUT, STRESS, DEFAULT, pairing, mean_se

BEST, N, MAX_HANDS = (0.75, 0.50), 20, 300

for level in (1, 2):
    print(f"\n===== L{level}: best {BEST} minus default {DEFAULT}, paired by seed =====", flush=True)
    pooled = []
    for label, field in (("held-out", HELD_OUT), ("stress", STRESS)):
        for name, make_opp in field.items():
            diffs = []
            for t in range(N):
                b, _, _ = pairing(level, (*BEST, "HALF"), make_opp, t, MAX_HANDS)
                d, _, _ = pairing(level, (*DEFAULT, "HALF"), make_opp, t, MAX_HANDS)
                diffs.append(b - d)
            m, se = mean_se(diffs)
            if label == "held-out":
                pooled.extend(diffs)
            print(f"  {label:8s} vs {name:12s}: {m:+.3f} (SE {se:.3f})", flush=True)
    pm, pse = mean_se(pooled)
    print(f"  pooled held-out: {pm:+.3f} (SE {pse:.3f}) -> {'ADOPT' if pm > 2 * pse else 'DO NOT ADOPT'}")