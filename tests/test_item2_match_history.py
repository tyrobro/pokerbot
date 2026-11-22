import pokerbot_core
import pytest

from agents.base import Action, ActionType, Agent
from agents.grid_agent import GridAgent
from agents.math_agents import MathLevel4Agent
from agents.pd_archetypes import HandHistoryEntry, ActionRecord
from agents.stub_agents import AlwaysCallAgent
from orchestrator.match_runner import run_match
from orchestrator.opponent_memory import build_hand_history_entries


def _a_real_state():
    captured = []

    class Spy(Agent):
        def decide_action(self, state):
            captured.append(state)
            if state.bet_to_call == 0:
                return Action(action_type=ActionType.CHECK)
            return Action(action_type=ActionType.CALL)

    run_match(Spy(), AlwaysCallAgent(), seed=3, max_hands=2, blind_escalation_interval_hands=0)
    return captured[0]


# payload shape: (actions [(street, type, amount, pot_before)], showdown, self_won, self_stack_delta)
PASSIVE = ([("PREFLOP", "CALL", 100, 150)] * 4, False, None, 0)
AGGRESSIVE = ([("PREFLOP", "RAISE", 300, 150)] * 8 + [("PREFLOP", "CALL", 100, 150)] * 2, True, True, 500)


def test_history_reaches_the_range_estimate():
    state = _a_real_state()
    none_ = pokerbot_core.l4_exclude_percentile_py(state, None)
    empty = pokerbot_core.l4_exclude_percentile_py(state, [])
    passive = pokerbot_core.l4_exclude_percentile_py(state, [PASSIVE] * 5)
    aggressive = pokerbot_core.l4_exclude_percentile_py(state, [AGGRESSIVE] * 5)

    assert none_ == pytest.approx(0.0) and empty == pytest.approx(0.0)  # no data -> no narrowing
    assert passive == pytest.approx(0.2)    # RangeConfig.passive_exclude_percentile
    assert aggressive == pytest.approx(0.0)  # loose opponent -> range already wide


def test_malformed_history_is_rejected_not_ignored():
    state = _a_real_state()
    bad = ([("PREFLOP", "NOT_AN_ACTION", 1, 1)], False, None, 0)
    with pytest.raises(ValueError):
        pokerbot_core.l4_exclude_percentile_py(state, [bad])


def test_l4_agent_accumulates_windows_and_flushes():
    agent = MathLevel4Agent(seed=1)
    entry = HandHistoryEntry(actions=[ActionRecord("PREFLOP", "CALL", 100, 150)], self_won=None)
    for _ in range(150):
        agent.observe_hand_result(entry)
    assert len(agent._history_payload) == 100  # window cap
    agent.flush()
    assert agent._history_payload == []


def test_l4_agent_with_history_completes_a_match_through_the_orchestrator():
    from orchestrator.round_robin import play_leg

    config = {"starting_stack": 100_000, "initial_small_blind": 50, "initial_big_blind": 100,
              "blind_escalation_interval_hands": 0, "max_hands": 15, "seed": 4}
    agent = MathLevel4Agent(seed=2)
    result = play_leg(agent, AlwaysCallAgent(), 1, config)
    assert result["final_stack_a"] + result["final_stack_b"] == 200_000
    assert len(agent._history_payload) == result["hands_played"]  # the hook really fired


def test_grid_agent_forwards_history_to_its_l4_agent_but_not_l5(monkeypatch):
    grid4 = GridAgent(math_level=4, ml_level=1, seed=1)
    entry = HandHistoryEntry(actions=[ActionRecord("PREFLOP", "CALL", 100, 150)])
    grid4.observe_hand_result(entry)
    assert len(grid4._math_agent._history_payload) == 1
    grid4.flush()
    assert grid4._math_agent._history_payload == []

    solver = pokerbot_core.PyCFRSolver(num_buckets=4, bucketing_trials=20, max_raises_per_street=1,
                                       seed=1, train_iterations=5)
    grid5 = GridAgent(math_level=5, ml_level=1, seed=1, shared_l5_solver=solver)
    grid5.observe_hand_result(entry)  # must not raise
    assert not hasattr(grid5, "_math_agent")


def test_history_entries_carry_the_pot_before_each_action():
    hand_result = {
        "actions": [
            {"street": "PREFLOP", "player": "A", "action_type": "RAISE", "amount": 250},
            {"street": "PREFLOP", "player": "B", "action_type": "CALL", "amount": 200},
        ],
        "pot_progression": [400, 600],  # pot AFTER each action
        "winner": "A",
        "ended_by_fold": False,
    }
    entry_a, entry_b = build_hand_history_entries(hand_result)
    assert entry_b.actions[0].pot_size_at_time == 150   # A's raise, pot before = blinds
    assert entry_a.actions[0].pot_size_at_time == 400   # B's call, pot before = 400