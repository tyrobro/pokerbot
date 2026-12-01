"""Shared L5 blueprint: loaded from disk if a trained one exists (trained once by
scripts/train_l5_blueprint.py), otherwise a small fallback is trained with a warning."""

import warnings
from pathlib import Path

import pokerbot_core

BLUEPRINT_PATH = Path(__file__).resolve().parent / "blueprints" / "l5_deep.bin"
_shared_solver = None


def get_shared_l5_blueprint(num_buckets=10, bucketing_trials=50, max_raises_per_street=2, seed=1,
                            train_iterations=2000):
    global _shared_solver
    if _shared_solver is None:
        if BLUEPRINT_PATH.exists():
            _shared_solver = pokerbot_core.PyDeepSolver.load(str(BLUEPRINT_PATH))
        else:
            warnings.warn(f"{BLUEPRINT_PATH} not found; training a small fallback L5 blueprint "
                          f"({train_iterations} iterations). Results will not reflect the full L5.")
            _shared_solver = pokerbot_core.PyDeepSolver(
                num_buckets=num_buckets, bucketing_trials=bucketing_trials,
                max_raises_per_street=max_raises_per_street, seed=seed,
                train_iterations=train_iterations, min_depth_bb=4.0, max_depth_bb=1000.0)
    return _shared_solver