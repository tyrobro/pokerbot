import contextlib, io, math, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agents.math_agents import MathLevel1Agent, MathLevel3Agent
from orchestrator.match_runner import run_match
from orchestrator.round_robin import play_leg
from tune_l1_l2 import ThresholdAgent

START, N, MAX_HANDS = 100_000, 10, 1000
OLD = lambda: MathLevel1Agent()
NEW = lambda: ThresholdAgent(1, 0.85, 0.50, "HALF")


def via_run_match(make_subj, t):
    total = 0.0
    for subj_is_a in (True, False):
        s, o = make_subj(), MathLevel3Agent(seed=5000 + t)
        a, b = (s, o) if subj_is_a else (o, s)
        r = run_match(a, b, seed=t * 2 + (0 if subj_is_a else 1), max_hands=MAX_HANDS,
                      blind_escalation_interval_hands=20)
        total += ((r["final_stack_a"] if subj_is_a else r["final_stack_b"]) - START) / START
    return total, None


def via_play_leg(make_subj, t):
    s, o = make_subj(), MathLevel3Agent(seed=5000 + t)
    config = {"starting_stack": START, "initial_small_blind": 50, "initial_big_blind": 100,
              "blind_escalation_interval_hands": 20, "max_hands": MAX_HANDS, "seed": 5000 + t}
    total, stacks = 0.0, []
    with contextlib.redirect_stdout(io.StringIO()):
        for leg in (1, 2):
            r = play_leg(s, o, leg, config)
            total += (r["final_stack_a"] - START) / START
            stacks.append((r["final_stack_a"], r["final_stack_b"], r["hands_played"]))
    return total, stacks


for label, make, fn in [("A old agent, run_match", OLD, via_run_match),
                        ("B new agent, run_match", NEW, via_run_match),
                        ("C old agent, play_leg ", OLD, via_play_leg),
                        ("D new agent, play_leg ", NEW, via_play_leg)]:
    out = [fn(make, t) for t in range(N)]
    xs = [x for x, _ in out]
    se = statistics.stdev(xs) / math.sqrt(N)
    print(f"{label}: {statistics.mean(xs):+.2f} (SE {se:.2f})", flush=True)
    if out[0][1]:
        for t in range(3):
            print(f"    trial {t} per-leg (stack_a, stack_b, hands): {out[t][1]}")