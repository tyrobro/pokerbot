import pokerbot_core

from agents.math_agents import MathLevel1Agent, MathLevel2Agent, MathLevel3Agent
from orchestrator.logging import build_hand_rows

START = 100_000


def _max_raises_per_street(action_sequence):
    counts = {}
    for part in action_sequence.split(";"):
        street, kind = part.split(":")[:2]
        if kind in ("RAISE", "ALL_IN"):
            counts[street] = counts.get(street, 0) + 1
    return max(counts.values(), default=0)


def test_l1_to_l3_never_re_raise_each_other():
    worst = 0
    for seed in range(8):
        for a, b in [(MathLevel1Agent(), MathLevel3Agent(seed=seed)),
                     (MathLevel2Agent(), MathLevel3Agent(seed=seed + 50))]:
            res = pokerbot_core.play_match_py(a, b, starting_stack=START, seed=seed, max_hands=80)
            for row in build_hand_rows(res, START):
                worst = max(worst, _max_raises_per_street(row["action_sequence"]))
    assert worst <= 1, f"found {worst} raises on one street between L1-L3 agents"