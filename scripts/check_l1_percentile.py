import itertools

def cp(r):
    return {14: 10.0, 13: 8.0, 12: 7.0, 11: 6.0}.get(r, r / 2)

def chen(c1, c2):
    (r1, s1), (r2, s2) = c1, c2
    lo, hi = sorted((r1, r2))
    score = cp(hi)
    pair, suited = lo == hi, s1 == s2
    gap = max(hi - lo - 1, 0)
    if pair:
        score = max(cp(hi) * 2, 5.0)
    if suited:
        score += 2.0
    if not pair:
        score -= {0: 0, 1: 1, 2: 2, 3: 4}.get(gap, 5)
        if gap <= 1 and hi < 12:
            score += 1.0
    return max(score, 0.0)

deck = [(r, s) for r in range(2, 15) for s in range(4)]
combos = list(itertools.combinations(deck, 2))
scores = sorted(chen(a, b) for a, b in combos)
n = len(combos)

def pct_current(sc):
    return min(max(sc / 20.0, 0.0), 1.0)

def true_percentile(sc):  # fraction of combos strictly weaker
    return sum(1 for x in scores if x < sc) / n

print(f"combos: {n}")
print(f"raise (current pct >= 0.85): {sum(1 for x in scores if pct_current(x) >= 0.85) / n:.1%} of hands")
print(f"fold when facing a bet (current pct < 0.50): {sum(1 for x in scores if pct_current(x) < 0.50) / n:.1%} of hands")
for name, a, b in [("AA", (14, 0), (14, 1)), ("AKo", (14, 0), (13, 1)), ("AKs", (14, 0), (13, 0)),
                   ("22", (2, 0), (2, 1)), ("T9s", (10, 0), (9, 0)), ("72o", (7, 0), (2, 1))]:
    sc = chen(a, b)
    print(f"{name:4s} chen {sc:5.1f}  current pct {pct_current(sc):.2f}  true pct {true_percentile(sc):.2f}")