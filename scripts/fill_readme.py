import re
import sys
from pathlib import Path

import pandas as pd

RUN = sys.argv[1] if len(sys.argv) > 1 else "logs/final_run4"
df = pd.read_parquet(f"{RUN}/pairings_summary.parquet")


def m4(a): return a.startswith("grid_m4_")
def l5(a): return a.startswith("grid_m5_") or a == "pd_always_cooperate"


rows = []
for _, r in df.iterrows():
    if m4(r.agent_a_id) and l5(r.agent_b_id):
        rows.append(r.pairing_score_a)
    elif m4(r.agent_b_id) and l5(r.agent_a_id):
        rows.append(r.pairing_score_b)
s = pd.Series(rows)
mean, se = s.mean(), s.std() / len(s) ** 0.5
print(f"L4-family vs L5-family: n={len(s)}, mean {mean:+.2f}, SE {se:.2f}")

# Opponent-class breakdown (to check the 'L4 exploits weak opponents' claim)
def cls(a):
    if a.startswith("pd_"): return "PD archetype"
    return {"1": "L1", "2": "L2", "3": "L3", "4": "L4", "5": "L5"}[a[len("grid_m")]]

per = {"L4 family": {}, "L5 family": {}}
for _, r in df.iterrows():
    for me, opp, score in ((r.agent_a_id, r.agent_b_id, r.pairing_score_a),
                           (r.agent_b_id, r.agent_a_id, r.pairing_score_b)):
        fam = "L4 family" if m4(me) else "L5 family" if l5(me) else None
        if fam:
            per[fam].setdefault(cls(opp), []).append(score)
print("\nMean pairing score by opponent class:")
print(pd.DataFrame({f: {k: sum(v) / len(v) for k, v in d.items()} for f, d in per.items()}).round(2))

if abs(mean) < 2 * se:
    verdict = (f"L4-family agents scored **{mean:+.2f}** (SE {se:.2f}, n={len(s)} pairings) against L5-family "
               f"agents in {Path(RUN).name}. That is within about 2 standard errors of zero, so the two families "
               f"are at parity head to head. L4's lead in the leaderboard therefore comes from how it scores "
               f"against the rest of the field, not from beating L5 directly.")
elif mean > 0:
    verdict = (f"L4-family agents scored **{mean:+.2f}** (SE {se:.2f}, n={len(s)} pairings) against L5-family "
               f"agents in {Path(RUN).name}, more than 2 standard errors above zero. **L4 beats L5 head to head "
               f"in the tournament**, so part of L4's lead is a direct win over L5. The 'parity' result from the "
               f"short 200-hand matches should be read as a limited-sample result.")
else:
    verdict = (f"L4-family agents scored **{mean:+.2f}** (SE {se:.2f}, n={len(s)} pairings) against L5-family "
               f"agents in {Path(RUN).name}, more than 2 standard errors below zero. **L5 beats L4 head to "
               f"head in the tournament**, yet L4 still ranks higher overall, so L4's lead comes from the "
               f"rest of the field.")

readme = Path("README.md")
text = readme.read_text(encoding="utf-8")
new = re.sub(r"<!--L4L5-->.*?<!--/L4L5-->", f"<!--L4L5-->\n{verdict}\n<!--/L4L5-->", text, flags=re.S)
readme.write_text(new, encoding="utf-8")
print("\nREADME.md updated.")