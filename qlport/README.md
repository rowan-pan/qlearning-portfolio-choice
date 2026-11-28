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
| `AgentConfig(n_episodes, beta, tie_break, eps0=1, eps_floor=0.01, q_init=0, discount=0, conv_window=5000, stop_at_convergence=False)` | Frozen hyperparameters |
| `epsilon_at(t, eps0, beta, floor)` | max(ε₀·e^(−βt), floor) |
| `greedy_action(q, rng, tie_break, priority=None)` | argmax Q with an explicit tie rule: `random` (fresh draw each call), `random_fixed` (one random priority order per run, so the greedy action stays stable), or `first` (lowest index) |
| `first_convergence(greedy_history, window)` | First episode where the greedy action has been the same for `window` episodes |
| `train(actions, reward_fn, cfg, rng)` | Runs the agent and returns a `TrainResult` |
| `TrainResult` | `q`, `visits`, `chosen`, `rewards`, `greedy_history`, `converged_at` |

### `config.py` (implemented)
| Function | Purpose |
|---|---|
| `load_config(path)` | Reads `config.yaml` |
| `validate_config(cfg, require_complete=True)` | Checks that sections exist, that the evaluation seed isn't a training seed, and that `ddof == 1`. With `require_complete=True` it also rejects any remaining `null` (open decision) |

### `data.py` (planned)
Downloads adjusted prices with yfinance and the Ken French daily risk-free rate, saves and loads raw snapshots, builds aligned simple (excess) returns, and checks the price-adjustment convention.

### `calibrate.py` (planned)
`estimate_moments(returns, start, end) -> Moments`, the annualized summary table, the correlation matrix, the condition number of Σ, and optionally a Ledoit–Wolf shrinkage estimate.

### `evaluate.py` (planned)
Allowed to use μ and Σ. Computes average learned weights on a fresh sample, exact and simulated performance, weight distances (L1, L2, per asset), discretization and learning gaps, pseudo-regret, and episodes needed to reach the optimality threshold.

### `plots.py`, `experiments.py` (planned)
Figures for the report, and the run matrix (grid × γ × calibration window × seed) that `run_all.py` drives.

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
