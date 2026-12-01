import random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pokerbot_core
from agents.base import Action, ActionType, Agent, PotFraction
from agents.pd_archetypes import AlwaysCooperateAgent
from agents.stub_agents import AlwaysCallAgent
from orchestrator.match_runner import run_match

BB = 100


class UniformAgent(Agent):
    """Mirrors the abstract uniform opponent: uniform over fold (if facing a bet),
    check/call, the four raise sizes and all-in."""

    def __init__(self, seed):
        self.rng = random.Random(seed)

    def decide_action(self, state):
        opts = [Action(action_type=ActionType.CHECK if state.bet_to_call == 0 else ActionType.CALL)]
        if state.bet_to_call > 0:
            opts.append(Action(action_type=ActionType.FOLD))
        opts += [Action(action_type=ActionType.RAISE, size=f)
                 for f in (PotFraction.QUARTER, PotFraction.HALF, PotFraction.THREE_QUARTER, PotFraction.FULL)]
        opts.append(Action(action_type=ActionType.ALL_IN))
        return self.rng.choice(opts)


def bb_per_hand(solver, make_opp, depth_bb, n, max_hands=40):
    start, won, hands = depth_bb * BB, 0, 0
    for t in range(n):
        for l5_is_a in (True, False):
            l5 = AlwaysCooperateAgent(shared_l5_solver=solver, seed=t)
            opp = make_opp(t)
            a, b = (l5, opp) if l5_is_a else (opp, l5)
            r = run_match(a, b, starting_stack=start, initial_small_blind=BB // 2, initial_big_blind=BB,
                          blind_escalation_interval_hands=0, max_hands=max_hands,
                          seed=t * 2 + int(not l5_is_a))
            final = r["final_stack_a"] if l5_is_a else r["final_stack_b"]
            won += final - start
            hands += r["hands_played"]
    return won / BB / max(hands, 1)


if __name__ == "__main__":
    s = pokerbot_core.PyDeepSolver(train_iterations=5000)
    print("L5@5000, REAL engine, BB per hand (compare with the abstract table)")
    for depth in (4, 10, 30, 100, 300, 1000):
        u = bb_per_hand(s, lambda t: UniformAgent(t), depth, 60)
        c = bb_per_hand(s, lambda t: AlwaysCallAgent(), depth, 60)
        print(f"  {depth:5d} BB:  vs uniform {u:+.2f}   vs always-call {c:+.2f}", flush=True)