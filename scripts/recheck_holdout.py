import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune_l1_l2 import HELD_OUT, STRESS, DEFAULT, pairing

BEST, N, MAX_HANDS = (0.75, 0.50), 5, 300
for name, make_opp in {**HELD_OUT, **STRESS}.items():
    print(name, flush=True)
    for t in range(N):
        b = pairing(1, (*BEST, "HALF"), make_opp, t, MAX_HANDS)
        d = pairing(1, (*DEFAULT, "HALF"), make_opp, t, MAX_HANDS)
        print(f"   trial {t}: best {b[0]:+.3f} ({b[1]} hands)  default {d[0]:+.3f} ({d[1]} hands)", flush=True)