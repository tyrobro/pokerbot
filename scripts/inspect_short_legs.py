"""Does a 1-hand bust at 1000 BB come from an unbounded re-raise chain?
Plays L1 vs L3 (both seat orders) via the same play_match_py call the corpus
generator uses, then prints every hand of any leg that ends within SHORT hands.
Blind escalation uses play_match_py's default here (the corpus path)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pokerbot_core
from agents.math_agents import MathLevel1Agent, MathLevel3Agent
from orchestrator.logging import build_hand_rows

START, SHORT, TRIALS, MAX_HANDS = 100_000, 10, 30, 40


def raises(seq):
    return sum(1 for a in seq.split(";") if a.split(":")[1] in ("RAISE", "ALL_IN")) if seq else 0


shown, short_legs, total_legs, chain_hands = 0, 0, 0, []
for t in range(TRIALS):
    for l1_is_a in (True, False):
        l1, l3 = MathLevel1Agent(), MathLevel3Agent(seed=5000 + t)
        a, b = (l1, l3) if l1_is_a else (l3, l1)
        res = pokerbot_core.play_match_py(a, b, starting_stack=START, seed=t * 2 + int(not l1_is_a),
                                          max_hands=MAX_HANDS)
        rows = build_hand_rows(res, START)
        total_legs += 1
        print(f"trial {t} L1={'A' if l1_is_a else 'B'}: {len(rows)} hands", flush=True)
        if len(rows) > SHORT:
            continue
        short_legs += 1
        chain_hands.append(raises(rows[-1]["action_sequence"]))
        if shown < 4:
            shown += 1
            print(f"\n=== trial {t}, L1 is {'A' if l1_is_a else 'B'}, {len(rows)} hands ===")
            for r in rows:
                print(f"hand {r['hand_number']}: button={r['button_position']} "
                      f"A={r['hole_cards_agent_a']} B={r['hole_cards_agent_b']} "
                      f"ended_by={r['hand_ended_by']} winner={r['winner']}")
                print(f"   actions: {r['action_sequence']}")
                print(f"   pots:    {r['pot_size_progression']}")

print(f"\nlegs ending within {SHORT} hands: {short_legs}/{total_legs}")
if chain_hands:
    print(f"raises in the final hand of those legs: min {min(chain_hands)}, "
          f"mean {sum(chain_hands)/len(chain_hands):.1f}, max {max(chain_hands)}")