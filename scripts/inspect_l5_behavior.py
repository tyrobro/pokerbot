"""Does L5's real-play behavior look like a shallow-stack shove game?
Records (a) stack/pot at the first preflop decision of each hand and
(b) L5's action distribution by street, over real engine matches."""

import collections
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pokerbot_core
from agents.math_agents import MathLevel4Agent
from agents.pd_archetypes import AlwaysCooperateAgent
from agents.stub_agents import AlwaysCallAgent
from orchestrator.match_runner import run_match


class Recorder:
    def __init__(self, inner):
        self.inner = inner
        self.tally = collections.Counter()
        self.depth_ratios = []

    def decide_action(self, state):
        action = self.inner.decide_action(state)
        if state.street == "PREFLOP" and len(state.actions_so_far) == 0:
            self.depth_ratios.append(state.own_stack / max(state.pot_size, 1))
        size = action.size.value if action.size else "-"
        self.tally[(state.street, action.action_type.value, size)] += 1
        return action


if __name__ == "__main__":
    solver = pokerbot_core.PyCFRSolver(
        num_buckets=10, bucketing_trials=50, max_raises_per_street=2, seed=1, train_iterations=150
    )
    for opp_name, make_opp in [("AlwaysCall", lambda s: AlwaysCallAgent()), ("MathLevel4", lambda s: MathLevel4Agent(seed=s))]:
        rec = Recorder(AlwaysCooperateAgent(shared_l5_solver=solver, seed=7))
        for i in range(10):
            run_match(rec, make_opp(i), seed=i, max_hands=300, blind_escalation_interval_hands=20)
        print(f"\n=== L5@150 vs {opp_name} ===")
        print(f"median stack/pot at hand start: {statistics.median(rec.depth_ratios):.0f}")
        by_street = collections.defaultdict(collections.Counter)
        for (street, atype, size), n in rec.tally.items():
            by_street[street][f"{atype}:{size}"] += n
        for street in ["PREFLOP", "FLOP", "TURN", "RIVER"]:
            total = sum(by_street[street].values())
            if total:
                dist = ", ".join(f"{k} {100 * v / total:.0f}%" for k, v in by_street[street].most_common())
                print(f"  {street:8s} (n={total}): {dist}")