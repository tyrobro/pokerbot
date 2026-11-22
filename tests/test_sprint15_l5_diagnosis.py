"""Plumbing test for the train_and_trace diagnostic binding."""

import pokerbot_core


def test_train_and_trace_returns_well_formed_traces():
    solver = pokerbot_core.PyCFRSolver(
        num_buckets=4, bucketing_trials=20, max_raises_per_street=1, seed=1, train_iterations=0
    )
    regret_trace, lbr_trace = solver.train_and_trace(
        more_iterations=20, checkpoint_every=5, lbr_sample_deals=3
    )
    assert len(regret_trace) == 20
    assert len(lbr_trace) == 4  # 20 / 5
    assert all(r >= 0 for r in regret_trace)
    assert all(e >= 0 for e in lbr_trace)