# Hold'em Tournament Engine

A heads-up No-Limit Texas Hold'em simulation engine in which **30 agents** compete in a full round-robin tournament. The engine and the hand-evaluation and CFR code are written in Rust, exposed to Python through PyO3, and orchestrated, logged and analysed in Python. Every hand of every match is logged, scored on a normalised scale and summarised in an interactive dashboard.

The project is as much a **verification case study** as a poker engine. Most of its value is in the defects found and fixed along the way and in the discipline of measuring before explaining. See [Verification findings](#verification-findings) and [Lessons learned](#lessons-learned).

---

## Contents

1. [Headline results](#headline-results)
2. [Who won, and why L4 dominated](#who-won-and-why-l4-dominated)
3. [What was built](#what-was-built)
4. [Architecture and tech stack](#architecture-and-tech-stack)
5. [Game rules (locked)](#game-rules-locked)
6. [The 30 agents](#the-30-agents)
7. [How the agents differ](#how-the-agents-differ)
8. [Machine-learning pipeline](#machine-learning-pipeline)
9. [Scoring and logging](#scoring-and-logging)
10. [Verification findings](#verification-findings)
11. [Design decisions](#design-decisions)
12. [Limitations](#limitations)
13. [Lessons learned](#lessons-learned)
14. [Getting started](#getting-started)
15. [Repository layout](#repository-layout)
16. [Testing](#testing)
17. [Reproducing the tournament](#reproducing-the-tournament)
18. [License and acknowledgements](#license-and-acknowledgements)

---

## Headline results

The reported result is **Run 4**: every correction applied, the recentred ML blend, retrained LSTMs, and the final 3M-iteration L5 blueprint. All runs use fully random seeds. Runs 1 to 3 are kept as documented baselines. Every run passed the invariant audit (870 legs each, no violations).

**Run 4 leaderboard (mean pairing score over 29 opponents, range ±2):**

| Rank | Agent | Mean | Notes |
|---|---|---|---|
| 1 | `grid_m4_k3` | +1.52 | L4 math engine |
| 2-3 | `grid_m4_k1`, `grid_m4_k2` | +1.17 | |
| 4 | `grid_m4_k5` | +1.10 | |
| 5 | `grid_m4_k4` | +1.03 | |
| 6 | `grid_m3_k2` | +0.90 | |
| 7 | `grid_m5_k1` | +0.76 | best L5-based agent |
| ... | | | |
| 27-28 | `grid_m1_k4`, `grid_m1_k5` | -0.97 | |
| 29 | `pd_tit_for_tat` | -1.10 | |
| 30 | `pd_always_defect` | -1.31 | |

**Mean pairing score by math level (rows) x ML level (columns), Run 4:**

| | k1 | k2 | k3 | k4 | k5 |
|---|---|---|---|---|---|
| **m1** | -0.48 | -0.48 | -0.48 | -0.97 | -0.97 |
| **m2** | -0.35 | +0.07 | -0.48 | -0.76 | -0.76 |
| **m3** | +0.48 | +0.90 | 0.00 | -0.69 | -0.14 |
| **m4** | +1.17 | +1.17 | +1.52 | +1.03 | +1.10 |
| **m5** | +0.76 | +0.41 | +0.35 | +0.48 | +0.28 |

**Key findings**

- **Range-aware play wins.** The L4 agents (range-vs-range equity with opponent-range narrowing) hold five of the top six places.
- **The CFR agent (L5) is competitive, not the strongest.** After fixing several defects and training a 3M-iteration blueprint, it is at parity with L2, L3 and L4 head to head (pooled scores within about 1 standard error of zero) and sits mid-table in the tournament.
- **The ML opponent-modelling layer adds little.** The next-action classifier's mean output barely varies by opponent strength (-0.29 to -0.32). Recentring removes its constant bias, but ML blending does not reliably improve any baseline, and it meaningfully lowers weak ones (m1 falls from -0.48 at k1 to -0.97 at k4 in Run 4).
- **Matches end by aggression, not blind pressure.** The median leg ends at hand 243 and 100% of legs end in a bust. The 1000-hand cap is arithmetically unreachable under the blind schedule (the big blind first reaches the 100,000 starting stack at hand 760, confirmed with the engine's own blind function).

**How to read these numbers.** A cell mean (one agent over 29 pairings) has a standard error of roughly 0.26. Differences smaller than about 0.4 between cells or between runs should be treated as noise. For example, `grid_m5_k1` and `pd_always_cooperate` are designed to behave identically and differ by 0.41 in Run 4. That gap is the visible noise floor.

---

## Who won, and why L4 dominated

### The winner

**`grid_m4_k3`** finished first in Run 4 (mean pairing score +1.52, 23 wins / 1 loss / 5 draws, the lowest variance among the leaders at 1.01). But the honest answer is **the L4 family won, not one agent**:

| Run | Top agent | m4 agents in the top 5 |
|---|---|---|
| 1 | `grid_m4_k1` (+1.66) | 3 |
| 2 | `grid_m4_k3` (+1.17) | 5 |
| 3 | `grid_m4_k4` / `grid_m4_k3` (+1.38) | 5 |
| 4 | `grid_m4_k3` (+1.52) | 5 (of the top 6) |

Within the m4 row, the ML level makes no measurable difference (Run 4: +1.17, +1.17, +1.52, +1.03, +1.10, against a cell SE of about 0.26). So which m4 agent ranks first is noise. **What wins is the L4 math engine. The ML layer contributes nothing visible.**

### Why L4 won (measured vs. inferred)

**Measured**

- L4 is the only level that **adapts within a hand**. After the opponent raises, it narrows the opponent's range and recomputes equity against that narrower range (covered by unit tests: tight narrowing lowers a mediocre hand's equity, and a huge overbet makes a weak hand fold). L1 to L3 compute strength against a random hand or a fixed table and ignore what the opponent just did.
- It converts pairings into wins more often than any other family. Run 4 win/loss/draw: m4 agents 17 to 23 wins and 1 to 4 losses; m5 (L5-based) agents 10 to 15 wins and 4 to 8 losses.
- It was never hurt by the ML layer the way weak baselines were (the m4 row is flat in k, while m1 to m3 fall as k rises).
- **L1 to L3 stayed behind L4 even after we repaired them** (percentile fix, re-raise rule): L1 vs L4 scored -0.93 and L2 vs L4 scored -1.20 per pairing after the fixes.
- Cross-hand history is **not** the reason. Its ablation effect was about -0.07 per pairing, within noise.

**Inferred (not tested directly)**

- L4 **exploits** weak or predictable opponents. Most of the field is exploitable: crude threshold agents, ML-blended agents weakened by the blend, and prisoner's-dilemma archetypes. A tournament score averages over all 29 opponents, so a style that extracts maximum value from weak opponents scores well.

### Why L5 did not dominate

The names suggest a ladder ("level 5 > level 4"). It is not one. The levels are different *kinds* of strategy:

- **L5 approximates an equilibrium; L4 exploits.** An equilibrium-style strategy aims not to lose to anyone. It does not maximise profit against a weak opponent. This matches the data: L5 agents have **many draws** (`grid_m5_k2`: 15, `grid_m5_k3`: 14) where L4 agents win outright. This is an interpretation. We saw the pattern but did not test the mechanism.
- **L5 was not beaten head to head by L4.** With the final 3M blueprint (200-hand matches, SE about 0.14 per cell), L5 vs L4 scored **+0.11 at 100 BB** and **-0.06 at 1000 BB with escalating blinds**: parity. Early runs showed L5 losing badly to L4, but that was a defective blueprint (see [Verification findings](#verification-findings)), not a property of CFR.
- **L5 is a heavily approximated CFR.** It uses 10 coarse equity buckets (equity against a random hand), imperfect recall and batched updates, and its average strategy was still shifting at 800k iterations (stability distance 0.13, falling about 0.02 per doubling). Finer buckets (30) and a third raise per street did not help beyond noise, so the abstraction is a plausible limit, though we did not isolate it.
- **L5 needed an enormous amount of work to reach parity.** Its early blueprint was untrained postflop. What fixed it was scale (strength against L2/L3/L4 rose from -0.38 at 20k iterations to about 0 by 640k). L4 needs no training.

### Direct L4-vs-L5 result in the tournament

<!--L4L5-->
L4-family agents scored **+0.33** (SE 0.26, n=30 pairings) against L5-family agents in final_run4. That is within about 2 standard errors of zero, so the two families are at parity head to head. L4's lead in the leaderboard therefore comes from how it scores against the rest of the field, not from beating L5 directly.
<!--/L4L5-->

### What this does *not* show

- It does not show L4 is a better poker strategy in general. It shows L4 scored best **in this field** under this scoring rule. An equilibrium strategy would look relatively better in a field of strong opponents.
- The ladder-ordering assumption in the spec ("higher level = stronger") did not hold, and we report that as a finding.

---

## What was built

- A **Rust game engine**: deck, hand evaluation, raise resolution with chip denominations, a single-hand loop, and a match loop with blind escalation and button rotation.
- **PyO3 bindings** exposing the engine and every math-engine level to Python.
- **Five math-engine levels** (heuristics, pot odds, Monte Carlo equity, range-vs-range equity, and a CFR blueprint).
- **Five ML levels** (no model, running statistics, and three LSTMs trained by curriculum).
- **25 hybrid grid agents** (5 math x 5 ML) and **5 hand-built prisoner's-dilemma archetypes**.
- A **resumable, process-parallel round-robin orchestrator** (435 pairings x 2 legs = 870 legs per run), Parquet and CSV logging, and an invariant auditor.
- A **self-contained interactive Plotly dashboard** with leaderboard, head-to-head matrix, Elo, Sharpe-style risk adjustment, factor decomposition, score per hand, opponent-class split, bust/survival rates and win speed.
- A **corpus-generation and curriculum-training pipeline** for the LSTMs, with ONNX export and parity checks.

---

## Architecture and tech stack

| Layer | Technology | Why |
|---|---|---|
| Game engine, hand evaluator, betting legality, CFR solver | **Rust** | The simulation is run millions of times. No GC pauses, memory safety. |
| Python bindings | **PyO3 0.23 + maturin** | Native module without per-call FFI overhead. |
| Orchestration, scoring, logging | **Python 3.11** | Fast iteration and a rich analysis ecosystem. |
| ML engines | **PyTorch** (training), **ONNX Runtime** (inference) | PyTorch for iterative curriculum training. ONNX keeps the PyTorch runtime out of the tournament hot loop. |
| Hand-log storage | **Parquet (pyarrow)** plus a **CSV** companion per leg | Columnar for analysis. CSV for human inspection. Both written from the same in-memory result. |
| Analysis and visualisation | **pandas, Plotly** | Single self-contained HTML dashboard (no server). |
| Testing | **cargo test**, **proptest**, **pytest** | Unit, property-based and integration tests. |

**Data flow**

```
Rust engine --PyO3--> Python agents --> orchestrator (process pool, resumable manifest)
     ^                    |                        |
 CFR blueprint        ONNX LSTMs               Parquet/CSV logs --> audit --> dashboard
 (loaded from disk)
```

---

## Game rules (locked)

- Heads-up No-Limit Hold'em, 52-card deck reshuffled every hand, 100,000 starting stack per leg.
- A leg ends after **1000 hands** or when a stack reaches 0.
- Blinds start at 50/100 and escalate **x1.2 every 20 hands** (integer arithmetic, rounded per tier).
- Chip denominations {1, 2, 5, 10}. Raise sizes are multiples that depend on pot size.
- Legal actions: fold, check/call, raise at 1/4, 1/2, 3/4 or full pot, or all-in. Every chosen action passes through one pure raise-resolution function (round up to the denomination, enforce the minimum raise, override to all-in if it exceeds the stack).
- The pot fraction sizes the raise **increment** on top of the call: `total = amount_to_call + fraction x (pot + amount_to_call)`.
- Uncalled excess is returned to the larger committer before the pot is awarded.
- Small blind acts first preflop, big blind acts first on every later street. The button is random on hand 1 and alternates afterwards. Each leg of a pairing starts with the button flipped.
- Single run-out when all-in before the river. No side pots (asserted).
- No engine-level raise cap. This is standard no-limit.

---

## The 30 agents

### Grid agents: `GridAgent(math_level m, ml_level k)` (25 agents)

Each combines a **math engine** (the baseline action) with an **ML engine** (an opponent read that nudges it):

```
baseline        = math_engine(m).recommend(state)
delta, conf     = ml_engine(k).read_opponent(hand_action_sequence)   # delta = P(fold) - P(continue)
final_action    = baseline + confidence_weight(k) x conf x clip(delta - offset_k, -1, 1)
```

computed on a one-dimensional aggression scale (fold -1, check/call 0, quarter/half/three-quarter/full pot 0.25/0.5/0.75/1.0, all-in 1.5) and then snapped to the nearest legal tier. `confidence_weight(k) = k/5`, so ML level 1 never deviates from the baseline.

### Hand-built prisoner's-dilemma archetypes (5 agents)

| Agent | Behaviour |
|---|---|
| `pd_tit_for_tat` | Mirrors the opponent's recent aggression with a decaying window. |
| `pd_always_defect` | Fixed near-maximum aggression, no opponent read. |
| `pd_always_cooperate` | Pure L5 blueprint, never adapts. Shares the exact blueprint used by `grid_m5_*`. |
| `pd_pavlov` | Win-stay/lose-shift across discrete strategy modes. |
| `pd_grudger` | Plays like L2 until it wins a showdown against an overbet *raise* (>= 0.75 x pot-before), then plays maximum aggression permanently for the pairing. |

`grid_m5_k1` and `pd_always_cooperate` are **behaviourally identical by construction** (ML level 1 has zero weight). This is used as a built-in correctness check, and it caught two real bugs.

---

## How the agents differ

### Math engine levels

| Level | Strategy | Key parameters |
|---|---|---|
| **L1** | Hand-strength **percentile** thresholds only. Preflop: Chen score ranked among all 1,326 combos. Postflop: made-hand category ranked by simulation, on every street. No pot odds. | Raise >= 0.85 percentile (half pot), fold < 0.50. |
| **L2** | L1 plus pot odds. The percentile acts as an equity proxy and only ever converts a fold into a call. | Own config (raise cutoff, size). Fold/call boundary comes from pot odds. |
| **L3** | Monte Carlo equity against a uniformly random opponent hand (2,000 trials), with a real-equity raise threshold. | Raise >= 0.65 equity (half pot). |
| **L4** | Range-vs-range equity. The opponent's range is narrowed from observed actions (current hand plus a 100-hand cross-hand history), with margin-based and button-aware sizing. | Narrowing: tight 0.50, passive 0.20. Raise >= 0.60 equity. |
| **L5** | A **depth-aware CFR blueprint** (see below), 10 equity buckets, trained offline and loaded from disk. | 3M iterations, <= 2 raises per street. |

**L1-L3 raising rule.** They may open the betting. When the street already contains a raise, the raise branch becomes a call/fold decision using the level's own logic. Without this, threshold agents re-raised each other into ten-raise all-in chains.

### The L5 depth-aware solver

- **Game model in big-blind units**: blinds are posted, the small blind can fold preflop, raises use the engine's sizing and minimum-raise rule, and a raise that covers the stack becomes an all-in.
- **Depth sampled per training deal**, log-uniform between 4 and 1000 BB, so a single blueprint covers every stack depth.
- **Information set**: equity bucket, street, raises this street, facing-bet flag, current-street actions, a capped count of earlier raises, and a 7-level stack-to-pot bucket measured at the start of the street. This is an **imperfect-recall abstraction**, so CFR's formal convergence guarantee does not strictly apply.
- **Training**: Discounted CFR (alpha 1.5, beta 0.5, gamma 2) with external sampling, run in parallel batches of 8 deals against a frozen snapshot and merged in a fixed order. Bucketing is parallelised across cores.
- **Inference**: samples from the *average* strategy, never the current regret-matching strategy. Untrained entries (strategy mass < 0.5) are skipped in favour of the nearest trained bucket, then L4. Fallbacks are counted (about 0.4% reach L4 with the final blueprint).
- **Persistence**: trained once and saved to `ml/blueprints/l5_deep.bin`. Every tournament worker loads it in seconds.

### ML engine levels

| Level | Model |
|---|---|
| **k1** | No model. Ignores history. |
| **k2** | Running statistics (fold-to-bet %, aggression factor). Rule-based, not learned. |
| **k3-k5** | One LSTM architecture family of increasing capacity (hidden sizes 16 / 32 / 64), trained by curriculum and exported to ONNX. |

All three LSTMs predict the opponent's **next action** (five-way classification) from the current hand's action sequence. A bounded directional signal is derived from that distribution: `P(fold) - P(call, raise, all-in)`, so positive means "the opponent is likely to fold, bet more". Each model's measured mean output on the corpus (-0.293, -0.316, -0.304 for levels 3, 4, 5) is subtracted at inference.

---

## Machine-learning pipeline

1. **Stage 0 corpus**: math-engine-only self-play, generated in parallel and resumable by a manifest of completed units. The 80/20 train/validation split is **by match**, not by hand, to avoid leakage.
2. **Curriculum**: level 3 trains on hands between levels 1 and 2. Level 4 warm-starts from level 3 and trains on levels 3 and 4. Level 5 warm-starts from level 4 and trains on the full corpus.
3. **Net2Net widening**: levels differ in hidden size *and* warm-start from the previous level. Naive weight copying cannot do both, so each stage widens the previous one with the function-preserving Net2Net recipe (duplicate units, rescale incoming weights, add small symmetry-breaking noise). A test checks that the widened network's output stays close to the original.
4. **Corpus rebalancing**: equal match counts per pairing gave a roughly 55x imbalance in hand volume, because stronger agents bust each other quickly. A targeted top-up was generated for the thin pairings.
5. **ONNX export** with a parity check against the PyTorch model and a latency profile (about 0.02 to 0.08 ms per decision, never a bottleneck).

---

## Scoring and logging

- **Per leg**: `(final_stack - 100,000) / 100,000`, in [-1, +1].
- **Per pairing**: the **sum** of the two legs, in [-2, +2]. Legs are not averaged.
- **Aggregates per agent**: sum and mean over 29 opponents, variance, and win/loss/draw counts (win = pairing score > 0).
- **Logs**: one Parquet file and one CSV file per leg (one row per hand, with cards, board, a street-tagged action sequence, pot progression, winner and stacks), plus a `pairings_summary.parquet`.
- **Dashboard additions** because many pairings saturate at +-2: score per hand, Elo, a Sharpe-style ratio, a math-level x ML-level factor decomposition, performance by opponent class, bust/survival rates, and win speed (hands to bust).

---

## Verification findings

The first full run was not trustworthy. A sequence of audits, ablations and diagnostics found real defects. Each was measured before it was fixed.

| Defect | Evidence | Effect |
|---|---|---|
| **L1/L2 "percentile" was a rescaled Chen score**, not a percentile | Raised 0.5% of hands, folded 95.6% facing a bet (intended about 15% / 50%) | L1/L2 at the bottom of the table. After the fix: 17.2% / 50.4%. |
| **L1-L3 unbounded re-raising** | 14 of 60 L1-vs-L3 legs ended within 10 hands through chains of about 10 half-pot re-raises | Coin-flip outcomes. After the rule: 0 of 60. |
| **`ALL_IN` was not a shove** in the engine (resolved as a full-pot raise) | Code review, then a test | Hid L5's shoving. |
| **Pot recorded after the action** instead of before | Grudger's trigger fired in 0 of 29 pairings | The Grudger strategy was never actually played. Now 28 of 29. |
| **ML input malformed** (duplicated history, opponent-only actions, wrong pot values) | Code review | The LSTM read garbage. |
| **Interpolative ML blend** | Raise rate collapsed at k4/k5 (13.1% to 4.6% for m1) | Replaced by an additive delta. |
| **L5 information-set key explosion** (whole-hand history in the key) | 12M river info sets after 500 iterations, strategy uniform | Blueprint effectively untrained postflop. |
| **Untrained entries returned uniform play** | Shove rate about 15% (about 1/7, uniform over seven actions) | Skipped at inference. |
| **L5 training starved** | Loss to a threshold opponent inside its own game fell from -21 BB/hand at 500 iterations to about 0 at 50k+ | Training sped up about 2.5x and scaled to millions of iterations. |
| **Concurrent write race** | `pairings_summary.parquet` corrupted mid-run | Cross-process lock, and the five lost rows were backfilled from intact leg logs. |
| **Unseeded fallback RNG** in L5's L4 fallback | `GridAgent(5,1)` vs `AlwaysCooperate` mismatch changed between identical runs | Seeded. |

The invariant audit checks chip conservation, contiguous hand numbers, button alternation, pot monotonicity and legitimate leg endings. It found no violations in any run.

---

## Design decisions

| Decision | Choice | Rationale |
|---|---|---|
| Raise-size convention | Fraction of the pot **after calling** | Matches standard solver terminology. Opening bets collapse to a plain pot fraction. |
| Whole-street CFR | Single connected 4-street game, sampled | Independent per-street solves break CFR's continuation-value logic. |
| Exploitability metric | Not reported | An early best-response estimate was pinned at its ceiling (1.0) and was retracted. The deployed measures are real-engine strength and a clearly labelled *stability* distance. |
| L1-L3 raise rule | Open, but never re-raise | The engine stays standard no-limit. Only the crude agents are changed. |
| ML blend | Additive, recentred, `weight x confidence x clip(delta)` | An interpolation toward an absolute target dragged every baseline toward neutral. |
| L5 canonical solver | Depth-aware (real blinds, 4 to 1000 BB) | It represents the game agents actually play. |
| `max_raises_per_street` | 2 | The original value of 3 ran out of memory under the old key. Under the fixed key a retest at 3 tied 2. |
| Blind schedule | Keep x1.2 / 20 hands | Busts are driven by aggression, not blind pressure. |
| L5 and match history | L4 receives cross-hand history, L5 does not | "Never adapts" for Always-Cooperate, and it preserves the `grid_m5_k1` = `pd_always_cooperate` check. |
| Opponent memory | Fresh per pairing, models shared | Memory resets between pairings. The trained blueprint is a fixed skill and is *not* retrained per pairing. |
| Scoring | +-2 pairing score unchanged | Calibration depended on it. Non-saturating metrics are added alongside it. |

---

## Limitations

- **Statistical resolution is modest.** Cell means have an SE of about 0.26. Differences below about 0.4 are noise. Runs differ in seeds every time, so attributing one cell's movement to one change is not possible.
- **The ML layer provides almost no opponent-specific signal**, and recentring does not make it helpful.
- The ML corpus's L4 matches have **no cross-hand history** (the corpus generator plays through the Rust loop), whereas tournament L4 has it. The measured effect of history was about -0.07 per pairing, within noise.
- The LSTMs were trained against 1M-iteration L5 play and **not retrained** for the final 3M blueprint.
- **No exhaustive ONNX parity sweep.** Spot checks passed on every retrain.
- The LSTMs were **not validated** beyond held-out corpus hands.
- L5 uses **batched, approximated updates and imperfect recall**, so no convergence guarantee applies. The average-strategy stability distance was still falling (0.13 at 800k iterations). This is a stability measure, **not** an exploitability or near-equilibrium claim. Real-time subgame refinement (optional in the spec) was not built.
- The 1000-hand cap is unreachable under the blind schedule (the big blind first exceeds the stack at hand 760).
- Many pairings saturate at +-2, where a single all-in decides a leg. 4.1% of legs end within 10 hands.
- Some unused code remains in `core_engine/src/math_engine/level5/deep.rs` (the earlier sequential trainer) and causes compiler dead-code warnings.

---

## Lessons learned

**What worked**

- **Built-in consistency checks.** `grid_m5_k1` = `pd_always_cooperate` exposed two reproducibility bugs.
- **Measuring the strategy inside its own training game.** A converged strategy cannot lose to a fixed opponent on average, so losing to a simple threshold player showed the solver was undertrained, and the loss shrank as training scaled.
- **Read-only log analysis.** Many findings (Grudger trigger rate, ML signal invariance, leg length) came from files, not new matches.

**What we would do differently**

1. **Validate the solver in its own game on day one.** The first CFR metric looked healthy because it was pinned at its ceiling, and we loosened the tests around it instead of investigating. A test that passes on a degenerate input does not test anything.
2. **Assert that learned strategies differ from uniform.** The original CFR tests passed on an untrained blueprint.
3. **Enforce the build order after every Rust change** (`cargo test`, `maturin develop --release`, then Python). A stale compiled extension misled one whole analysis.
4. **Calibrate before building on top.** The L1 percentile bug sat under every higher-level result.
5. **Plan statistical power up front.** Several experiments were run at a sample size too small to resolve the effect they were looking for.
6. **Do not offer an explanation before measuring.** Several early explanations for L5's weakness (stack model, bucket granularity) were refuted by the next experiment.
7. **Make log schemas and agent factories testable earlier.** Several truncated or misapplied edits were caught only by downstream failures.

**Directions not taken** (scope decisions): a finer card abstraction, real-time subgame solving, a neural value function (Deep CFR / ReBeL-style), a better opponent-modelling task than next-action prediction, more seeds for the Elo analysis, and an exhaustive ONNX parity sweep.

---

## Getting started

### Prerequisites

- Rust (stable) with the MSVC toolchain on Windows
- Python 3.11 and `maturin`
- Git

### Setup (Windows PowerShell)

```powershell
git clone https://github.com/tyrobro/pokerbot.git
cd pokerbot
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install numpy pandas pyarrow plotly torch onnx onnxruntime onnxscript pytest psutil maturin
cd bindings
maturin develop --release
cd ..
```

> **Build order after any Rust change:** `cargo test --workspace`, then `maturin develop --release`, then Python scripts.

---

## Repository layout

```
core_engine/     Rust: deck, hand evaluator, betting, game loop, math levels 1-5, CFR solvers
bindings/        PyO3 crate exposing the engine to Python
agents/          Agent interface, math agents, grid agent, PD archetypes, roster
ml/              LSTM model, features, training, ONNX export, blueprint store, trained models
orchestrator/    Match runner, blinds, round-robin, parallel integration run, logging, scoring
analysis/        Metrics, advanced metrics, dashboard
scripts/         Corpus generation, training, tournament, audits, diagnostics
tests/           pytest suite (agents, orchestration, ML, analysis)
logs/            Run output (gitignored): corpus shards, per-leg Parquet/CSV, summaries
```

---

## Testing

```powershell
cargo test --workspace        # Rust unit, integration and property tests
pytest -v                     # Python tests
```

At the time of writing: 152 Rust library tests, 10 Rust integration tests, and 130 Python tests, all passing. Test highlights include evaluator correctness, a property test that raise resolution is always legal, byte-identical fixed-seed match replay, the Net2Net function-preservation test, ONNX parity, blueprint save/load equivalence, the raise-cap rule between L1-L3 agents, and the `grid_m5_k1` = `pd_always_cooperate` equivalence.

---

## Reproducing the tournament

```powershell
# 1. (once) train and save the L5 blueprint; resumable, checkpoints every 100k iterations
python .\scripts\train_l5_blueprint.py --iters 3000000

# 2. (optional) regenerate the ML corpus and retrain the LSTMs
python .\scripts\generate_corpus.py --confirm-release-build --matches-per-pairing 50 --max-hands 1000 --processes 8
python .\scripts\topup_corpus.py --confirm-release-build --processes 8
python .\scripts\train_ml_curriculum.py

# 3. run the full 435-pairing tournament with fully random seeds (resumable)
python .\scripts\run_sprint15_final.py --confirm-release-build --randomize-seeds --output-dir logs/final_run --processes 8

# 4. audit and analyse
python .\scripts\audit_logs.py logs/final_run
python .\scripts\analyze_run.py logs/final_run
```

A full tournament took roughly 40 minutes at 8 processes with a pre-trained blueprint. Blueprint training at 3M iterations took several hours on the development machine (Core Ultra 9 285H, 32 GB RAM). The final tournament requires the release build. Debug-build Monte Carlo is far too slow.

Build the dashboard:

```python
from analysis.dashboard import build_dashboard_html
build_dashboard_html(
    pairings_summary_path="logs/final_run/pairings_summary.parquet",
    output_path="analysis/output/dashboard.html",
    leaderboard_csv_path="analysis/output/leaderboard.csv",
    logs_dir="logs/final_run",
)
```

---

## License and acknowledgements

Released under the **MIT License** (see `LICENSE`).

Author: **tyrobro** ([github.com/tyrobro](https://github.com/tyrobro)).

Techniques referenced: Discounted CFR (Brown and Sandholm), Local Best Response (Lisy and Bowling), Net2Net (Chen, Goodfellow and Shlens), the Chen starting-hand formula. A PRD author gave design rulings and approvals throughout the project.