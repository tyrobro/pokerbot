import math, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pokerbot_core
from agents.math_agents import MathLevel2Agent, MathLevel3Agent, MathLevel4Agent
from agents.pd_archetypes import AlwaysCooperateAgent
from orchestrator.match_runner import run_match

START, N, MAX_HANDS = 100_000, 20, 200
OPPS = {"L2": lambda t: MathLevel2Agent(), "L3": lambda t: MathLevel3Agent(seed=t),
        "L4": lambda t: MathLevel4Agent(seed=t)}


def series(solver, make_opp, start, escalate):
    xs = []
    for t in range(N):
        for l5_is_a in (True, False):
            l5, opp = AlwaysCooperateAgent(shared_l5_solver=solver, seed=t), make_opp(t)
            a, b = (l5, opp) if l5_is_a else (opp, l5)
            r = run_match(a, b, starting_stack=start, initial_small_blind=50, initial_big_blind=100,
                          blind_escalation_interval_hands=20 if escalate else 0, max_hands=MAX_HANDS,
                          seed=t * 2 + int(not l5_is_a))
            xs.append(((r["final_stack_a"] if l5_is_a else r["final_stack_b"]) - start) / start)
    return statistics.mean(xs), statistics.stdev(xs) / math.sqrt(len(xs))


t0 = time.perf_counter()
s = pokerbot_core.PyDeepSolver.load("ml/blueprints/l5_deep.bin")
print(f"built 80k blueprint in {time.perf_counter() - t0:.0f}s")
for label, start, esc in (("100BB flat", 100 * 100, False), ("1000BB escalating", START, True)):
    for name, mk in OPPS.items():
        m, se = series(s, mk, start, esc)
        print(f"  {label:18s} vs {name}: {m:+.2f} (SE {se:.2f})", flush=True)
print("lookups exact/nearest/L4:", s.lookup_counts())