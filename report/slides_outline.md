# Slide outline: 10-minute final presentation

10 main slides (about 10:00 total) plus backup slides for Q&A.

Markers:
- `[RESULT: …]` = fill in after the runs, from the named file in `results/`
- `[TEAM: Dn]` = depends on open decision Dn in [HANDOFF.md](../HANDOFF.md)

Rules:
- Each slide's **headline** is the one claim it makes. For result slides, write the headline after seeing the numbers, and make it the answer.
- One visual per slide. If a slide needs two charts, it's two slides or one goes to backup.

## Timing

| # | Slide | Time | Running total |
|---|---|---|---|
| 1 | Title | 0:15 | 0:15 |
| 2 | The question | 0:45 | 1:00 |
| 3 | Experimental design and data | 1:00 | 2:00 |
| 4 | Benchmark and action grid | 1:15 | 3:15 |
| 5 | The agent | 1:00 | 4:15 |
| 6 | Why learning is hard | 1:00 | 5:15 |
| 7 | Results: how close it got | 1:30 | 6:45 |
| 8 | Results: convergence speed | 1:00 | 7:45 |
| 9 | Robustness | 1:00 | 8:45 |
| 10 | Answer: what stopped exact recovery | 1:15 | 10:00 |

---

## 1. Title (0:15)
**Can a model-free learner find the optimal portfolio?**
- Q-learning vs mean-variance theory with nine ETFs
- FNCE 7370 · Fall 2026 · [TEAM: names]

## 2. The question (0:45)
**Headline:** Can an agent that sees only realized rewards recover the portfolio theory says is optimal?
- Theory needs μ and Σ. The agent gets neither.
- We know the true optimum, so we can measure the shortfall exactly and split it in two:
  - **Discretization gap:** continuous optimum vs the best portfolio on the agent's grid
  - **Learning gap:** best grid portfolio vs what the agent learned
- **Visual:** number line from continuous optimum → best grid → learned, with the two gaps labeled
- **Say:** "Everything that follows measures these two gaps."

## 3. Experimental design and data (1:00)
**Headline:** Real ETF history sets the rules of a simulated market; the agent learns inside it and is graded on fresh draws.
- 9 ETFs: equity (SPY, EFA, EEM), fixed income (IEF, LQD, TIP), real assets (GLD, VNQ, DBC). Daily excess returns, Feb 2006 – [TEAM: D1]
- Sample μ and Σ are treated as the truth. The simulator draws i.i.d. N(μ, Σ) returns
- The agent never sees μ, Σ, or optimal weights (a code test enforces this)
- **Visual:** pipeline: history → μ, Σ → simulator → agent (rewards only) → evaluation on a fresh sample
- **Backup:** B1 summary statistics and correlations

## 4. Benchmark and action grid (1:15)
**Headline:** The long-only optimum holds [RESULT: n] of nine ETFs, and the 20% grid gets within [RESULT: x] bps/yr of it.
- Objective: max μ'w − (γ/2) w'Σw, weights ≥ 0, summing to 1. Same constraints for theory and agent. γ = [TEAM: D6]
- Grid sizes: 495 (25% steps) · 1,287 (20%) · 43,758 (10%) · 3.1M (5%). The optimum is never added to the grid
- **Visual:** [RESULT: discretization gap vs step size] next to [RESULT: optimal weights bar]
- **Say:** "This is the discretization gap. It's the floor no grid-based learner can beat."
- **Backup:** B2 closed form and active assets by γ

## 5. The agent (1:00)
**Headline:** With no state and no discounting, Q-learning becomes a 1,287-armed bandit.
- Reward = realized mean − (γ/2) × sample variance over K = [TEAM: D7] simulated days. Its expected value equals the theoretical objective exactly
- Q(a) is the running average reward of portfolio a. ε-greedy exploration, decaying to a 1% floor
- Convergence was defined before looking: stable greedy portfolio **and** within [TEAM: D12b] bps/yr of the best grid portfolio
- **Visual:** the update equation + the ε decay curve
- **Backup:** B3 hyperparameters and convergence rules

## 6. Why learning is hard (1:00)
**Headline:** The reward is mostly noise: telling the top portfolios apart takes about 10⁵ tries each.
- Noise per episode ≈ 0.12%/day; gap between the top two portfolios ≈ 0.001%/day
- So about 10⁸ episodes are needed on the 20% grid, and 10% is out of reach
- **Visual:** one big number (10⁵) with the three inputs underneath
- **Say:** "This predicts the learning gap before we run anything." [RESULT: replace the estimate with the actual gap from benchmarks]

## 7. Results: how close it got (1:30)
**Headline:** [RESULT: e.g., "Learning costs X bps/yr, discretization Y; the agent picks the right assets but misweights substitutes"]
- **Visual:** grouped bars of the 9 weights (continuous optimum, best grid, learned) + a small table:

  | Portfolio | Mean | Vol | Objective (CE) |
  |---|---|---|---|
  | Continuous optimum | | | |
  | Best grid | | | |
  | Learned (median seed) | | | |
  | Equal weight | | | |

- Discretization gap = [RESULT]; learning gap = [RESULT] (median and range across seeds)
- **Source:** `results/figures/weights_grouped`, `results/tables/performance`

## 8. Results: convergence speed (1:00)
**Headline:** [RESULT: e.g., "The finer grid needs N× more episodes to reach the same threshold"]
- **Visual:** cumulative regret, 20% grid vs [25% or 10%] grid, shaded across seeds
- Episodes to reach the threshold; share of seeds that converge
- **Source:** `results/figures/regret`, `results/tables/convergence`

## 9. Robustness (1:00)
**Headline:** [RESULT: which conclusions survive changing the grid, γ, and calibration window]

| Check | What changes | Result |
|---|---|---|
| Grid | 25% / 20% / 10% | [RESULT] |
| Risk aversion | γ = 2 / 5 / 10 | [RESULT] |
| Calibration window | 2006–15 vs 2016–end | [RESULT] |

- **Say:** the window check shows how much the "true" optimum moves with estimation error

## 10. Answer: what stopped exact recovery (1:15)
**Headline:** [RESULT: a direct yes / partly / no to the central question]
- Rank the causes using the results:
  - Discretization: the optimum sits between grid points
  - Noise: the reward signal is small relative to its variance
  - Exploration budget: learning stops once ε hits its floor
  - Flat objective: near-substitutes (IEF/TIP/LQD) make portfolios nearly tie, so weights can differ a lot while utility barely does
- Close with one limitation: a stationary Gaussian world is generous to the agent

---

## Backup slides (Q&A only)
| ID | Slide | Content |
|---|---|---|
| B1 | Data | Annualized mean / vol / Sharpe, correlation heatmap, N, condition number of Σ |
| B2 | Theory | Budget-only closed form w = Σ⁻¹(μ − λ1)/γ (verifies the solver); active assets by γ ∈ {1, 2, 3, 5, 7, 10, 20}; γ is unit-free |
| B3 | Agent settings | β, K, Q start, tie-break, seeds, episode budget; both convergence rules; how non-converged seeds are treated |
| B4 | Grid nesting | 10% contains 20%; 25% doesn't, so "coarser" isn't always worse |
| B5 | Limitations and extensions | Non-stationary, fat-tailed markets; estimation error; tabular scaling; bonus [TEAM: D16] |
