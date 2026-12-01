import pokerbot_core

from agents.pd_archetypes import AlwaysCooperateAgent
from agents.stub_agents import AlwaysCallAgent
from orchestrator.match_runner import run_match


def _tiny():
    return pokerbot_core.PyDeepSolver(num_buckets=4, bucketing_trials=20, max_raises_per_street=1,
                                      seed=1, train_iterations=40, min_depth_bb=4.0, max_depth_bb=50.0)


def test_saved_blueprint_loads_and_plays_identically(tmp_path):
    a = _tiny()
    path = str(tmp_path / "bp.bin")
    a.save(path)
    b = pokerbot_core.PyDeepSolver.load(path)
    assert b.iterations_done() == a.iterations_done()
    assert b.info_set_count() == a.info_set_count()
    results = []
    for solver in (a, b):
        agent = AlwaysCooperateAgent(shared_l5_solver=solver, seed=3)
        r = run_match(agent, AlwaysCallAgent(), seed=9, max_hands=15, blind_escalation_interval_hands=0)
        results.append((r["final_stack_a"], r["hands_played"]))
    assert results[0] == results[1]