from ml.ml_engine import MLLevelLSTM


def test_offset_is_loaded_and_close_to_measured_value():
    m = MLLevelLSTM("ml/onnx/level4.onnx")
    assert -0.5 < m.offset < -0.1


def test_recentered_signal_is_the_raw_signal_minus_offset():
    m = MLLevelLSTM("ml/onnx/level4.onnx")
    seq = [{"street": "PREFLOP", "player": "A", "action_type": "RAISE", "amount": 300, "pot_before": 150},
           {"street": "PREFLOP", "player": "B", "action_type": "CALL", "amount": 200, "pot_before": 450}]
    centred, _ = m.read_opponent(seq)
    m.offset = 0.0
    raw, _ = m.read_opponent(seq)
    assert abs((raw - (-0.316)) - centred) < 0.05