# Q-Learning Portfolio Choice with Nine ETFs

Term project for FNCE 7370 (Fall 2026). The question: can a model-free Q-learning agent find a near-optimal long-only portfolio of nine ETFs using only simulated realized rewards, without ever seeing the expected returns or covariances? And how much of the remaining shortfall comes from the coarse weight grid (the **discretization gap**) versus incomplete learning (the **learning gap**)?

> **Results at a glance: [report/highlights.md](report/highlights.md)** (five takeaways, four charts). Full interpretation: [report/findings.md](report/findings.md). Every table and figure: [results/SUMMARY.md](results/SUMMARY.md).

## How it works

```
 Yahoo + French RF          historical returns            mu, Sigma (ground truth)
 ──────────────────► data ─────────────────► calibrate ──────────────┬──────────────┐
                                                                      │              │
                                                                      ▼              ▼
                     actions ──► weight grid ──┐                environment     benchmarks
                     (step only)               │             (hides mu, Sigma)  (continuous
                                               ▼                     │          optimum, best
                                          qlearning ◄── reward_fn ───┘          grid action)
                                       (sees grid + rewards only)                    │
                                               │                                     │
                                               ▼                                     ▼
                                           evaluate ◄────────────────────────────────┘
                                   (fresh simulated sample, gaps, regret)
                                               │
                                               ▼
                                     plots ──► results/
```

1. **Calibrate.** Daily excess returns for SPY, EFA, EEM, IEF, LQD, TIP, GLD, VNQ, and DBC (Feb 2006 onward) give a sample mean μ and covariance Σ. Inside the experiment these are treated as the true moments.
2. **Benchmarks.** Solve max μ'w − (γ/2) w'Σw with long-only weights that sum to 1, both continuously and over the agent's discrete grid.
3. **Simulate.** Returns are drawn i.i.d. from N(μ, Σ). Each episode the agent picks a portfolio, gets K simulated days, and earns reward = realized mean − (γ/2) × sample variance. That reward is unbiased for the objective.
4. **Learn.** Stateless ε-greedy Q-learning with learning rate 1/visits, across seeds 0–9.
5. **Evaluate.** On a fresh simulated sample, compare the learned portfolio with the continuous optimum, the best grid portfolio, and equal weight.

**Hard rule:** `qlearning.py` never receives μ, Σ, or the optimal weights. The agent gets only the action grid and a `reward_fn(weights) -> float` callable. A test enforces this (see [tests/README.md](tests/README.md)).

## Repository layout

| Path | What it holds |
|---|---|
| [HANDOFF.md](HANDOFF.md) | **Start here if you're joining:** status, open decisions (D1–D17), next steps, team workflow. |
| [DESIGN.md](DESIGN.md) | Design decisions and change log. The source of truth. |
| [config.yaml](config.yaml) | Every parameter. `null` means an open team decision. |
| [qlport/](qlport/) | The Python package. Module guide in [qlport/README.md](qlport/README.md). |
| [tests/](tests/) | pytest suite. Guide in [tests/README.md](tests/README.md). |
| [data/](data/) | Raw data snapshots and processed returns. See [data/README.md](data/README.md). |
| [results/](results/) | Generated tables, figures, and run outputs. Never edited by hand. See [results/README.md](results/README.md). |
| `report/` | Research report drafts. |
| [RESULTS_LOG.md](RESULTS_LOG.md) | One line per run: date, change, key numbers. |
| `run_all.py` | Reproduces every output from `config.yaml`. |

## Setup

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

Packages: numpy, pandas, scipy, matplotlib, yfinance, pyyaml, pytest.

## Running

```bash
pytest -q                       # test suite (all tests run offline)
python run_all.py               # data -> calibration -> benchmarks -> training -> results/  (~2.5 h with 6 workers)
python run_all.py --reuse-runs  # regenerate tables, figures, SUMMARY.md from saved runs (~1 min)
```

`run_all.py` will refuse to run while `config.yaml` still has `null` entries, so every reported number traces to a recorded decision.

## Reproducibility

- **Seeds.** Training seeds are 0–9 (`config.yaml: seeds.train`). Each seed splits through `numpy.random.SeedSequence` into separate environment and agent streams. The evaluation sample uses its own seed (`seeds.eval_master`), which is never one of the training seeds.
- **Data.** Yahoo restates adjusted prices over time, so the raw download is saved as a snapshot along with its download date (see [data/README.md](data/README.md)).
- **Outputs.** Everything in `results/` is regenerated by `run_all.py`, and each run is logged in [RESULTS_LOG.md](RESULTS_LOG.md).

## Outputs

- `results/tables/`: calibration summary (annualized mean, volatility, Sharpe ratio), correlation matrix, active assets by γ, benchmark weights, gaps by grid and seed, convergence statistics.
- `results/figures/`: grouped weight bars, learning curves, cumulative regret, distributions of gaps across seeds, convergence by grid resolution.
- `results/runs/`: raw per-seed training output.
