"""ML engine levels 1-5 (Section 4.1): one interface,
read_opponent(opponent_actions) -> (exploit_signal, confidence), so
GridAgent doesn't need per-level branching."""

import numpy as np
import onnxruntime as ort
import json, re
from pathlib import Path
from ml.exploit_signal import ml_distribution_to_exploit_signal
from ml.features import encode_action
from ml.rule_based import MLLevel1, MLLevel2


class MLLevelLSTM:
    """ML levels 3-5: wraps an exported ONNX model. Takes the FULL current-hand
    action sequence (both players, in order) with each entry's own pot_before,
    matching how the model was trained (ml/features.py)."""

    uses_full_hand = True

    def __init__(self, onnx_path: str):
        self.session = ort.InferenceSession(onnx_path)
        level = re.search(r"level(\d)", onnx_path).group(1)
        offsets_file = Path(onnx_path).parent / "delta_offsets.json"
        self.offset = json.loads(offsets_file.read_text()).get(level, 0.0) if offsets_file.exists() else 0.0

    def read_opponent(self, sequence: list) -> tuple:
        if not sequence:
            return 0.0, 0.0  # no history yet -> no signal, no confidence
        vecs = [encode_action(a, a.get("pot_before", 1.0)) for a in sequence]
        x = np.array([vecs], dtype=np.float32)  # (1, seq_len, FEATURE_DIM)
        logits = self.session.run(None, {"opponent_action_sequence": x})[0][0]
        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()
        signal, conf = ml_distribution_to_exploit_signal(probs.tolist())
        return signal - self.offset, conf

def build_ml_engine(level: int, onnx_dir: str = "ml/onnx"):
    if level == 1:
        return MLLevel1()
    if level == 2:
        return MLLevel2()
    if level in (3, 4, 5):
        return MLLevelLSTM(f"{onnx_dir}/level{level}.onnx")
    raise ValueError(f"unknown ML level {level}")