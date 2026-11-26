from types import SimpleNamespace

from agents.grid_agent import GridAgent, MAX_SEQ_LEN


def _state(actions):
    return SimpleNamespace(actions_so_far=actions, own_player="A")


ACTIONS = [
    ("PREFLOP", "A", "RAISE", 250, 400),   # pot after 400 -> pot before 150
    ("PREFLOP", "B", "CALL", 200, 600),    # pot before 400
    ("FLOP", "B", "CHECK", 0, 600),
]


def test_sequence_is_rebuilt_each_call_without_duplicates():
    agent = GridAgent(math_level=1, ml_level=3, seed=1)
    first = agent._ml_sequence(_state(ACTIONS))
    second = agent._ml_sequence(_state(ACTIONS))
    assert len(first) == len(second) == 3


def test_pot_before_is_pot_after_minus_amount():
    agent = GridAgent(math_level=1, ml_level=3, seed=1)
    seq = agent._ml_sequence(_state(ACTIONS))
    assert [e["pot_before"] for e in seq] == [150, 400, 600]


def test_lstm_levels_get_both_players_and_rule_based_get_opponent_only():
    lstm = GridAgent(math_level=1, ml_level=3, seed=1)
    rules = GridAgent(math_level=1, ml_level=2, seed=1)
    assert len(lstm._ml_sequence(_state(ACTIONS))) == 3
    assert [e["player"] for e in rules._ml_sequence(_state(ACTIONS))] == ["B", "B"]


def test_sequence_is_truncated_like_training():
    agent = GridAgent(math_level=1, ml_level=3, seed=1)
    long_actions = [("FLOP", "A" if i % 2 == 0 else "B", "CHECK", 0, 100) for i in range(50)]
    assert len(agent._ml_sequence(_state(long_actions))) == MAX_SEQ_LEN