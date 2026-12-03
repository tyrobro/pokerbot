import glob, json, statistics, sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml.exploit_signal import ml_distribution_to_exploit_signal
from ml.features import encode_action, parse_action_sequence

shards = sorted(glob.glob("logs/corpus/shards/*.parquet"))[::4]  # every 4th shard
rows = []
for f in shards:
    rows.extend(pd.read_parquet(f).head(20).to_dict("records"))
print(f"{len(shards)} shards, {len(rows)} hands")

offsets = {}
for k in (3, 4, 5):
    sess = ort.InferenceSession(f"ml/onnx/level{k}.onnx")
    deltas = []
    for r in rows:
        pots = [int(p) for p in r["pot_size_progression"].split(";")] if r["pot_size_progression"] else []
        ents = parse_action_sequence(r["action_sequence"], r["button_position"])
        for i, e in enumerate(ents):
            e["pot_before"] = max(pots[i] - e["amount"], 0) if i < len(pots) else 1
        for i in range(1, len(ents)):
            x = np.array([[encode_action(e, e["pot_before"]) for e in ents[:i][-20:]]], dtype=np.float32)
            lg = sess.run(None, {"opponent_action_sequence": x})[0][0]
            p = np.exp(lg - lg.max())
            deltas.append(ml_distribution_to_exploit_signal((p / p.sum()).tolist())[0])
    offsets[str(k)] = statistics.mean(deltas)
    print(f"level {k}: mean delta {offsets[str(k)]:+.3f} over {len(deltas)} predictions")

Path("ml/onnx/delta_offsets.json").write_text(json.dumps(offsets))