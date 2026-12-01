import argparse, math, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pokerbot_core
from agents.math_agents import MathLevel2Agent, MathLevel4Agent
from agents.pd_archetypes import AlwaysCooperateAgent
from ml.features import parse_action_sequence
from orchestrator.logging import build_hand_rows
from orchestrator.match_runner import run_match

START = 100_000


def shove_rate(solver, n):
    hands = shoves = 0
    for t in range(n):
        l5 = AlwaysCooperateAgent(shared_l5_solver=solver, seed=t)
        res = pokerbot_core.play_match_py(MathLevel2Agent(), l5, starting_stack=START, seed=t, max_hands=30)
        for r in build_hand_rows(res, START):
            pre = [e for e in parse_action_sequence(r["action_sequence"], r["button_position"])
                   if e["street"] == "PREFLOP" and e["player"] == "B"]
            if pre:
                hands += 1
                shoves += pre[0]["action_type"] == "ALL_IN"
    return shoves, hands


def score(solver, make_opp, n, max_hands):
    xs = []
    for t in range(n):
        for l5_is_a in (True, False):
            l5, opp = AlwaysCooperateAgent(shared_l5_solver=solver, seed=t), make_opp(t)
            a, b = (l5, opp) if l5_is_a else (opp, l5)
            r = run_match(a, b, starting_stack=START, seed=t * 2 + int(not l5_is_a), max_hands=max_hands,
                          blind_escalation_interval_hands=20)
            xs.append(((r["final_stack_a"] if l5_is_a else r["final_stack_b"]) - START) / START)
    return statistics.mean(xs), statistics.stdev(xs) / math.sqrt(len(xs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", default="500,5000,30000")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--max-hands", type=int, default=200)
    args = ap.parse_args()
    for iters in [int(x) for x in args.iters.split(",")]:
        t0 = time.perf_counter()
        s = pokerbot_core.PyDeepSolver(train_iterations=iters)
        build = time.perf_counter() - t0
        summ = {st: (n, tr) for st, n, tr, _ in s.strategy_summary()}
        sh, h = shove_rate(s, 40)
        ex, ne, l4 = s.lookup_counts()
        tot = max(ex + ne + l4, 1)
        l2m, l2se = score(s, lambda t: MathLevel2Agent(), args.n, args.max_hands)
        l4m, l4se = score(s, lambda t: MathLevel4Agent(seed=t), args.n, args.max_hands)
        print(f"\n{iters} iters (built in {build:.0f}s, {s.info_set_count()} info sets)")
        print("  trained/total by street:", {k: f"{v[1]}/{v[0]}" for k, v in summ.items()})
        print(f"  preflop shove rate: {sh}/{h} ({100 * sh / max(h, 1):.0f}%)")
        print(f"  lookups exact/nearest/L4: {100*ex/tot:.0f}/{100*ne/tot:.0f}/{100*l4/tot:.0f}%")
        print(f"  vs L2: {l2m:+.2f} (SE {l2se:.2f})   vs L4: {l4m:+.2f} (SE {l4se:.2f})", flush=True)