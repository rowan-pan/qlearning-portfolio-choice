# Design Decisions: Q-Learning Portfolio Choice
Status: DRAFT. The convergence rule and optimality threshold were frozen on
2026-11-28, before any training run. Log every change at the bottom with a reason.
`[TEAM: …]` marks an open team decision; "suggest" gives a technical default only.

## Question
Can model-free Q-learning recover a near-optimal long-only portfolio of 9 ETFs
from realized returns alone? How big are the discretization and learning gaps?

## Data
- SPY, EFA, EEM, IEF, LQD, TIP, GLD, VNQ, DBC (Yahoo adjusted close, daily)
- Sample: first common price 2006-02-06 (DBC), first return 2006-02-07, last
  return 2025-12-31; N = 5,007 daily returns. Download date: 2026-11-28 (yfinance 1.8.0)
- Prices: yfinance `auto_adjust=True`. Verified: on ex-dividend dates, adjusted
  returns match Yahoo's multiplicative factor P_t / (P_{t−1} − D_t) − 1 to ~1e-6.
- Raw snapshot (adjusted and unadjusted closes, dividends, RF, meta.json) is
  committed in data/raw, because Yahoo restates adjusted history.
- Alignment: drop any date missing any ticker or the RF rate, before computing
  returns (0 dates dropped in this sample)
- Simple daily excess returns (Ken French daily risk-free rate, percent → decimal)
- Reporting: annualize with 252 days. Calibration period, N, annualized
  mean/vol/Sharpe, correlation matrix, condition number of Sigma.

## Environment
- Ground truth: sample mean (mu) and covariance (Sigma), held fixed
- Simulated returns: i.i.d. Normal(mu, Sigma)
- The agent never sees mu, Sigma, or optimal weights

## Investor problem
- max mu'w − (γ/2) w'Σw, long-only, weights sum to 1
- Budget-only closed form, w = Σ⁻¹(mu − λ1)/γ with λ set so that 1'w = 1;
  derived in the report and checked against the numerical solver
- Long-only optimum via scaled SLSQP; KKT residual reported
- γ is frequency-invariant here (scaling mu and Sigma together leaves w* unchanged)
- γ = 5 (robustness: 2, 10). Kept from the original plan after the active-asset
  table (γ = 5 holds SPY/GLD/IEF; γ = 2 is a 2-asset corner; γ = 10 is bond-heavy).
- Benchmarks: continuous optimum and best grid portfolio (per grid)

## Agent
- Grid: 25% (495, prototype), 20% (1,287, baseline), 10% (43,758, robustness).
  All three are trained, with the same episode budget, so convergence speed is
  compared at equal compute.
- Reward: realized mean − (γ/2) × sample variance (ddof = 1) over K simulated days,
  so E[reward] = mu'w − (γ/2) w'Σw exactly
- K = 20 (about one trading month per episode)
- Stateless, discount 0, learning rate 1/visits
- ε_t = max(ε₀·exp(−βt), 0.01), ε₀ = 1, β = 2·ln(100)/N, so ε reaches the floor
  exactly halfway through training (a fixed rule, not tuned)
- Q init: 0. Tie-breaking: a random priority order drawn once per seed (`random_fixed`)
- Seeds 0–9. Each seed spawns separate env and agent streams (SeedSequence). The
  same seeds are used in every spec (common random numbers).
- Episodes: N = 2×10⁷ per run, every grid and spec

## Run matrix (10 seeds each, 70 runs)
baseline (20%, γ = 5, full window); 25% grid; 10% grid; γ = 2; γ = 10;
early window (2006–15); late window (2016–25). The window specs are benchmarked
against their own window's optimum.

## Convergence (frozen 2026-11-28, before any training run)
- Statistical: greedy action unchanged for 1% of the budget (200,000 consecutive episodes)
- Economic: the first episode after which the greedy action's exact CE stays within
  25 bps/yr of the best grid action through the end of training. This defines
  "near-optimal" for the episodes-to-optimality metric.
- Non-converged seeds: reported as not converged and kept in every distribution
- Always train the full budget (no early stopping)

## Evaluation
- Fresh simulated sample of T = 100,000 days (eval master seed 20261128, not a
  training seed), shared across portfolios within a spec (common random numbers)
- Policy: greedy, so w̄ is the final greedy portfolio of each seed
- Compare learned, continuous optimum, best grid, equal-weight
- Report exact objective values (from mu, Sigma) alongside simulated ones
- Report gaps, weight distances, learning curves, regret (pseudo-regret from exact
  action values), results across seeds

## Robustness
Grid size; γ; calibration window (2006–15 vs 2016–end).
Note: the 25% grid does not nest the 20% grid; the 10% grid does. Report the
discretization gap for 25/20/10/5% analytically, including grids not trained.

## Deliverables
- README: run instructions, requirements, seeds, expected output files
- run_all.py reproduces every table, figure, and robustness check
- RESULTS_LOG.md entry for every run
- Bonus extension: [TEAM]

## Owners and deadlines
| Task | Owner | Due |
|---|---|---|

## Change log
| Date | Change | Reason |
|---|---|---|
| 2026-11-28 | Status LOCKED → DRAFT | Placeholders still open; lock only the convergence rule before results |
| 2026-11-28 | Added data alignment, adjustment, snapshot, reporting rules | Required by instructions Part I |
| 2026-11-28 | Added budget-only closed form and solver check | Required by instructions Part II |
| 2026-11-28 | Reward uses ddof = 1 | ddof = 0 silently optimizes γ(K−1)/K, breaking reward/objective consistency |
| 2026-11-28 | Added ε₀, β, tie-break, Q-init, seed-stream slots | Required to report by instructions Part III |
| 2026-11-28 | Added economic convergence criterion and non-convergence rule | Instructions Part IV–V: optimality threshold; statistical vs economic convergence |
| 2026-11-28 | Added evaluation T, policy, exact objective | Instructions Part V steady-state sample |
| 2026-11-28 | Added grid-nesting note and Deliverables section | Interpretation of grid comparison; README required |
| 2026-11-28 | D1: end date 2025-12-31 | Clean calendar-year cut, safely inside the French RF file (which runs to 2026-09-30) |
| 2026-11-28 | D2–D4: drop dates missing any series; auto_adjust=True; excess returns | Standard defaults; excess vs raw barely moves w* under full investment |
| 2026-11-28 | D5: commit raw data snapshot | Exact replication without re-downloading |
| 2026-11-28 | D6: γ = 5, robustness 2 and 10 | Kept after the active-asset table; spans a corner solution and a bond-heavy mix |
| 2026-11-28 | D7, D9–D11, D13: K = 20; β = 2·ln(100)/N; Q₀ = 0; random_fixed ties; greedy evaluation, T = 100,000 | Fixed rules chosen before results; `random_fixed` avoids spurious greedy flips on ties |
| 2026-11-28 | D8, D14, D15: N = 2×10⁷ for all grids; train 10% grid; 7-spec × 10-seed matrix | Equal compute across grids; covers grid, γ, and window robustness |
| 2026-11-28 | D12: window = 1% of N; economic threshold 25 bps/yr; full budget | Frozen before any training run |
