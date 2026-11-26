import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune_l1_l2 import pairing, mean_se
from agents.math_agents import MathLevel3Agent, MathLevel4Agent
from agents.pd_archetypes import PavlovAgent

N, MAX_HANDS, BASE = 50, 300, 0.85
OPPS = {"L3": lambda s: MathLevel3Agent(seed=s), "L4": lambda s: MathLevel4Agent(seed=s),
        "Pavlov": lambda s: PavlovAgent()}
for ra in (0.60, 0.65, 0.75):
    print(f"\nL2 raise>={ra:.2f} minus raise>={BASE:.2f}", flush=True)
    pooled = []
    for name, make_opp in OPPS.items():
        diffs = [pairing(2, (ra, 0.50, "HALF"), make_opp, t, MAX_HANDS)[0]
                 - pairing(2, (BASE, 0.50, "HALF"), make_opp, t, MAX_HANDS)[0] for t in range(N)]
        m, se = mean_se(diffs)
        pooled.extend(diffs)
        print(f"   vs {name:7s}: {m:+.3f} (SE {se:.3f})", flush=True)
    pm, pse = mean_se(pooled)
    print(f"   pooled: {pm:+.3f} (SE {pse:.3f})", flush=True)