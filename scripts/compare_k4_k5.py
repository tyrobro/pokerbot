import glob, statistics, sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents.confidence_weight import confidence_weight
from ml.exploit_signal import ml_distribution_to_exploit_signal
from ml.features import encode_action, parse_action_sequence

LOGS = sys.argv[1] if len(sys.argv) > 1 else "logs/final_run2"
MAX_HANDS_PER_GROUP = 400
sess = {k: ort.InferenceSession(f"ml/onnx/level{k}.onnx") for k in (4, 5)}


def read(k, seq):
    vecs = [encode_action(e, e["pot_before"]) for e in seq[-20:]]
    x = np.array([vecs], dtype=np.float32)
    logits = sess[k].run(None, {"opponent_action_sequence": x})[0][0]
    p = np.exp(logits - logits.max())
    return ml_distribution_to_exploit_signal((p / p.sum()).tolist())


def level(agent):
    return int(agent.split("_m")[1][0]) if agent.startswith("grid_m") else None


groups = {"both m1-m3": [], "involves m4/m5": []}
for d in sorted(glob.glob(f"{LOGS}/*_vs_*")):
    name = Path(d).name
    a, b = name.split("__vs__") if "__vs__" in name else name.split("_vs_")
    la, lb = level(a), level(b)
    if la is None or lb is None:
        continue
    key = "both m1-m3" if max(la, lb) <= 3 else "involves m4/m5"
    if len(groups[key]) < MAX_HANDS_PER_GROUP:
        df = pd.read_parquet(Path(d) / "leg_1.parquet").head(25)
        groups[key].extend(df.to_dict("records"))

print(f"{'group':16s} {'k':>2s} {'mean delta':>10s} {'mean conf':>9s} {'mean w*conf':>11s} {'frac delta<-0.2':>16s}")
for key, rows in groups.items():
    for k in (4, 5):
        deltas, confs = [], []
        for r in rows[:MAX_HANDS_PER_GROUP]:
            pots = [int(p) for p in r["pot_size_progression"].split(";")] if r["pot_size_progression"] else []
            ents = parse_action_sequence(r["action_sequence"], r["button_position"])
            for i, e in enumerate(ents):
                e["pot_before"] = max(pots[i] - e["amount"], 0) if i < len(pots) else 1
            for i in range(1, len(ents)):
                d_, c_ = read(k, ents[:i])
                deltas.append(d_)
                confs.append(c_)
        w = confidence_weight(k)
        print(f"{key:16s} {k:2d} {statistics.mean(deltas):+10.3f} {statistics.mean(confs):9.3f} "
              f"{w * statistics.mean(confs):11.3f} {sum(d < -0.2 for d in deltas) / len(deltas):16.2f}")