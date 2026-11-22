import pokerbot_core
from agents.pd_archetypes import AlwaysCooperateAgent
from agents.stub_agents import AlwaysCallAgent
from orchestrator.match_runner import run_match


def _tiny():
    return pokerbot_core.PyDeepSolver(
        num_buckets=4, bucketing_trials=20, max_raises_per_street=1, seed=1,
        train_iterations=10, min_depth_bb=4.0, max_depth_bb=50.0,
    )


def test_deep_solver_plays_a_match_and_conserves_chips():
    deep = _tiny()
    agent = AlwaysCooperateAgent(shared_l5_solver=deep, seed=3)
    r = run_match(agent, AlwaysCallAgent(), seed=9, max_hands=15, blind_escalation_interval_hands=0)
    assert r["final_stack_a"] + r["final_stack_b"] == 200_000
    assert sum(deep.lookup_counts()) > 0  # it was actually consulted