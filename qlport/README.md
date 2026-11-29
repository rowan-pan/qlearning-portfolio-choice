# `qlport` package guide

How the modules fit together and what each public function does. Signatures shown here are the current ones. Modules marked *(planned)* aren't written yet; their sketched interfaces may change.

## Dependency graph

```
config ─────────────────────────────────────────────► (used by run_all / experiments)

data ──► calibrate ──► Moments(mu, Sigma)
                           │
            ┌──────────────┼────────────────┐
            ▼              ▼                ▼
       environment     benchmarks        evaluate ──► plots
            │              ▲                ▲
            │ reward_fn    │ grid           │ TrainResult
            ▼              │                │
actions ──► qlearning ─────┴────────────────┘
```

**The leakage boundary.** `qlearning.py` imports only numpy and the standard library. It never imports `environment`, `benchmarks`, `calibrate`, or `evaluate`, and it receives no μ, Σ, or optimal weights. Its only links to the outside are the action grid (built from the step size alone) and a `reward_fn` closure. `tests/test_qlearning.py` scans its code to enforce this.

## Modules

### `actions.py` (implemented)
Builds long-only weight grids from `(n_assets, step)` only. They never depend on the moments, so the theoretical optimum can't get into the action set.

| Function | Returns |
|---|---|
| `n_grid_points(n_assets, step)` | Grid size, C(n + m − 1, m − 1). 9 assets: 495 / 1,287 / 43,758 / 3,108,105 for steps of 25 / 20 / 10 / 5% |
| `simplex_grid_units(n_assets, step)` | Integer grid (rows sum exactly to 1/step), built with stars and bars |
| `simplex_grid(n_assets, step)` | Float weights, shape `(n_actions, n_assets)` |

Grid nesting: the 20% grid sits inside the 10% grid; the 25% grid does **not** sit inside the 20% grid.

### `benchmarks.py` (implemented)
The theoretical side. Allowed to use μ and Σ.

| Function | Purpose |
|---|---|
| `mv_objective(w, mu, sigma, gamma)` | μ'w − (γ/2) w'Σw. Vectorized over grid rows |
| `closed_form_budget_only(mu, sigma, gamma)` | w = Σ⁻¹(μ − λ1)/γ, with λ chosen so 1'w = 1 |
| `solve_mv(mu, sigma, gamma, lower=0, upper=1)` | Numerical optimum (SLSQP) under the same constraints as the agent. `lower=-inf` gives the budget-only problem. It rescales μ and Σ internally (w* doesn't change under scaling), so daily-sized numbers don't trip the solver's tolerances |
| `kkt_residual(w, mu, sigma, gamma, lower, upper)` | Largest optimality-condition violation, without units |
| `efficient_frontier(mu, sigma, gammas=None, lower=0, upper=1)` | Long-only efficient frontier, traced by solving the problem over a range of γ |
| `best_grid_action(actions, mu, sigma, gamma)` | `(index, weights, value)` of the best grid portfolio |
| `active_assets_by_gamma(mu, sigma, gammas, tickers)` | Table of long-only optimal weights and the count of nonzero weights for each γ |

### `environment.py` (implemented)
Simulator. It holds μ and Σ and hands out only a reward closure.

| Item | Purpose |
|---|---|
| `GaussianEnv(mu, sigma)` | `sample_returns(n_days, rng)` gives i.i.d. N(μ, Σ) draws (via Cholesky) |
| `realized_mv_reward(port_returns, gamma, ddof=1)` | Realized mean − (γ/2) × sample variance along the last axis. `ddof=1` makes it unbiased for the objective |
| `make_reward_fn(env, gamma, K, rng)` | Returns `reward_fn(weights) -> float`, which simulates K days per call. This is all the agent sees |

### `qlearning.py` (implemented)
Stateless ε-greedy Q-learning. With discount 0 and learning rate 1/visits, Q(a) is the sample-average reward of action a.

| Item | Purpose |
|---|---|
| `AgentConfig(n_episodes, beta, tie_break, eps0=1, eps_floor=0.01, q_init=0, discount=0, conv_window=5000, stop_at_convergence=False, snapshot_every=0)` | Frozen hyperparameters. `snapshot_every > 0` saves a copy of Q every that many episodes (diagnostics only; uses no randomness, so results are identical) |
| `epsilon_at(t, eps0, beta, floor)` | max(ε₀·e^(−βt), floor) |
| `greedy_action(q, rng, tie_break, priority=None)` | argmax Q with an explicit tie rule: `random` (fresh draw each call), `random_fixed` (one random priority order per run, so the greedy action stays stable), or `first` (lowest index) |
| `first_convergence(greedy_history, window)` | First episode where the greedy action has been the same for `window` episodes |
| `train(actions, reward_fn, cfg, rng)` | Runs the agent and returns a `TrainResult` |
| `TrainResult` | `q`, `visits`, `chosen`, `rewards`, `greedy_history`, `converged_at`, `q_snapshots` (None unless requested) |

### `config.py` (implemented)
| Function | Purpose |
|---|---|
| `load_config(path)` | Reads `config.yaml` |
| `validate_config(cfg, require_complete=True)` | Checks that sections exist, that the evaluation seed isn't a training seed, and that `ddof == 1`. With `require_complete=True` it also rejects any remaining `null` (open decision) |

### `data.py` (implemented)
| Function | Purpose |
|---|---|
| `download_snapshot(cfg)` | Downloads adjusted and unadjusted closes and dividends (yfinance) plus the French daily risk-free rate. Saves them to `data/raw` with `meta.json` |
| `load_snapshot(dir)` / `save_snapshot(...)` / `snapshot_exists(dir)` | Snapshot input and output |
| `parse_french_daily(text)` | French CSV text → daily risk-free rate in decimals |
| `simple_returns(prices, missing)` | Drops dates missing any price *before* differencing, so every return spans the same interval. Returns `(returns, n_dropped)` |
| `excess_returns(returns, rf)` | Inner join on dates, then subtracts rf. Returns `(excess, n_dropped)` |
| `check_adjustment(adj, raw, div)` | On ex-dividend dates, checks adjusted returns against Yahoo's factor P_t/(P_{t−1} − D) (should be ≈0) and against (P_t + D)/P_{t−1} (a few bps apart by convention) |
| `build_returns(cfg)` | Snapshot (downloaded if missing) → aligned daily excess returns plus a cleaning report |

### `calibrate.py` (implemented)
| Function | Purpose |
|---|---|
| `Moments` | Frozen dataclass: `mu`, `sigma`, `tickers`, `start`, `end`, `n_obs` |
| `resolve_window(cfg, name, returns)` | Maps a named window in config.yaml (`data_start` and `data_end` placeholders allowed) to dates |
| `estimate_moments(returns, start, end)` | Sample mean and covariance (`ddof=1`) over a window |
| `summary_table(returns, annualization)` | Annualized mean, volatility, Sharpe ratio, skewness, excess kurtosis |
| `correlation_matrix(returns)`, `condition_number(sigma)` | Diagnostics for the report |

### `diagnostics.py` (implemented)
Run with `python -m qlport.diagnostics`. Writes to `results/tables/`: summary stats per calibration window, active assets by γ per window, the correlation matrix, `grid_gaps_full.csv` (discretization gap, gaps to grid ranks 2/5/10/20, portfolio counts within 5/10/25 bps/yr of the best, visits needed to separate #1 from #2), and `calibration_meta.json` (N, condition numbers, cleaning report).

### `evaluate.py` (implemented)
Allowed to use μ and Σ.

| Function | Purpose |
|---|---|
| `to_bps_yr(v)` | Daily certainty equivalent → bps per year |
| `weight_distances(a, b)` | L1, L2, and largest per-asset difference |
| `exact_performance(w, mu, sigma, gamma)` | Annualized mean, volatility, CE (bps/yr) |
| `simulated_performance(W, returns, gamma)` | Realized stats of several portfolios on one fresh sample, with standard errors |
| `action_rank(values, idx)` | Rank of an action on the grid (1 = best) |
| `econ_convergence(greedy_history, gaps, threshold)` | First episode after which the greedy action stays within the threshold to the end |
| `cumulative_regret`, `moving_average_at`, `thin_points` | Curves stored at every `thin_every` episodes |
| `epsilon_schedule`, `menu_average_bps`, `expected_reward_curve` | Epsilon-greedy expected reward (1 − ε) × favorite's score + ε × menu average, smoothed exactly like `ma_reward_bps` |

### `experiments.py` (implemented)
Run with `python -m qlport.experiments [--reuse-runs]`.

| Function | Purpose |
|---|---|
| `agent_config(cfg)` | Builds `AgentConfig`: β = ln(ε₀/floor)/(0.5·N); convergence window = 1% of N |
| `spec_benchmarks(spec, cfg, mu, sigma)` | Grid, exact values, best grid action, continuous optimum |
| `run_one(job)` | Trains one (spec, seed) in a worker process, evaluates it, and saves `results/runs/<spec>_seed<k>.npz` |
| `run_matrix(cfg, returns, results_dir, reuse)` | All specs × seeds across `n_workers` processes. Writes `runs_summary`, `spec_summary`, `performance`, `weights` tables |
| `evaluate_specs(cfg, returns, runs)` | Exact + fresh-sample performance of benchmarks and learned portfolios (common random numbers within a spec) |
| `trace_beliefs(cfg, returns, results_dir, reuse)` | Re-runs the seeds in `evaluation.belief_trace` with Q snapshots and saves `runs/trace_<spec>_seed<k>.npz`: the agent's estimates of the top portfolios and its final pick over training, next to their true values. Checks that the re-run reproduces the saved run |
| `formula_check(cfg, returns, runs, runs_dir, tables_dir)` | Realized moving-average reward vs the epsilon-greedy formula (mean of seeds) → `formula_check.json`; figure `ma_reward_vs_formula_<spec>.png` |
| `weight_differences(weights, tickers)` | Absolute weight differences by asset (learned mean vs continuous and best grid) plus L1/L2 rows → `weight_differences.csv` |
| `lockin_table(cfg, returns, runs, runs_dir)` | Post-hoc diagnostic → `lockin.csv`: Q-value error and visits for the true best and the final portfolio, and the share of late checkpoints within threshold |

Seeds: `SeedSequence(seed).spawn(2)` gives the environment and agent streams, and every spec uses the same seeds. The evaluation sample uses `seeds.eval_master`.

### `plots.py` and `report.py` (implemented)
`plots.make_all(cfg, returns, results_dir)` writes 15 PNGs to `results/figures/`: the earnings-vs-formula check, the decide-vs-earn summary (exploration rate over the true value of the favorite and the moving-average reward, with counts of near-optimal seeds), the flat-top slice (banded shortfall over SPY/GLD weights with the rest in IEF, IEF guide lines, the near-optimal zone, the best menu portfolio, and every distinct final pick as a colored ring), weights (with absolute differences by asset), correlation matrix, moving-average reward learning curve, gap decomposition, learning curves, regret, convergence, discretization gap, optimal weights by γ, the mean–volatility view of every grid portfolio (with the long-only efficient frontier and the indifference curve through the optimum), the agent's beliefs vs the truth at the end of training, and the same over training (`belief_trace`). Colors come from a validated colorblind-safe palette. `report.write_summary(cfg, results_dir)` writes `results/SUMMARY.md`, generated from the tables.

### `animate.py` (implemented)
`make_belief_gif(cfg, results_dir, runs)` writes `results/figures/belief_trace_seed<k>.gif`, a 16:9 slide animation for each seed in `evaluation.belief_trace.animation.seeds`: the agent's guesses for the true best portfolio and its final pick (or, if the final pick is the true best, the portfolio it held longest before that) drawing in against their true values, the favorite strip filling in, and a counter for episode and exploration rate. Frames advance evenly in log(episode). Settings: `evaluation.belief_trace.animation` in config.yaml. `make_favorite_gif(cfg, results_dir, returns, runs)` writes `favorite_path_seed<k>.gif`: the agent's current favorite moving over the SPY/GLD flat-top chart (filled dot = SPY/GLD/IEF only; hollow = holds other assets), with a fading trail, its full composition, true score and rank, and how often the favorite changed between frames. Both use matplotlib's Pillow writer (no extra packages).

### `run_all.py` (repo root)
`python run_all.py` runs diagnostics → training → tables → figures → SUMMARY.md. `--reuse-runs` skips training when run files exist.

## A typical call sequence

```python
import numpy as np
from qlport.actions import simplex_grid
from qlport.benchmarks import solve_mv, best_grid_action, mv_objective
from qlport.environment import GaussianEnv, make_reward_fn
from qlport.qlearning import AgentConfig, train

mu, sigma = ...                                   # from calibrate (planned)
grid = simplex_grid(9, 0.20)                      # 1,287 portfolios

w_cont = solve_mv(mu, sigma, gamma=5)             # continuous benchmark
i_best, w_grid, v_grid = best_grid_action(grid, mu, sigma, 5)

env_ss, agent_ss = np.random.SeedSequence(0).spawn(2)
reward_fn = make_reward_fn(GaussianEnv(mu, sigma), gamma=5, K=20,
                           rng=np.random.default_rng(env_ss))
cfg = AgentConfig(n_episodes=1_000_000, beta=1e-5, tie_break="random_fixed")
res = train(grid, reward_fn, cfg, np.random.default_rng(agent_ss))   # no mu/Sigma here

w_learned = grid[res.greedy_history[-1]]
gap_disc = mv_objective(w_cont, mu, sigma, 5) - v_grid                # discretization gap
gap_learn = v_grid - mv_objective(w_learned, mu, sigma, 5)            # learning gap
```

The hyperparameter values above are placeholders. The real values are team decisions recorded in `config.yaml`.
