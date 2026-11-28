# Tests

Run from the repository root:

```bash
pytest -q
```

All tests run offline on synthetic daily-scale moments from [`_fixtures.py`](_fixtures.py). No real data and no network are needed.

## What each file checks

| File | Checks |
|---|---|
| `test_actions.py` | Grid sizes (495 / 1,287 / 43,758, and 3,108,105 from the formula). Weights ≥ 0 and summing to 1. Rows unique. 20% grid inside 10% grid, 25% grid not inside 20% grid. Grid built from `(n_assets, step)` only |
| `test_benchmarks.py` | Closed form matches the solver on the budget-only problem. First-order conditions hold. Long-only solutions are feasible and pass the KKT check. The solver recovers a known interior optimum. The continuous optimum scores ≥ every grid, and the 10% grid scores ≥ the 20% grid. w* doesn't change when μ and Σ are scaled together |
| `test_environment.py` | Simulated mean and covariance match μ and Σ within standard-error bounds. The reward is unbiased with `ddof=1` and measurably biased with `ddof=0`. Same seed gives the same draws |
| `test_qlearning.py` | **Leakage:** a scan of `qlearning.py`'s code finds no forbidden names (`mu`, `sigma`, `cov`, `optimal`, …) and no imports beyond numpy and the standard library. Q equals the sample-mean reward. ε schedule. Tie-break rules. Finds the best arm in an easy bandit. Convergence detector. Same seed gives identical results, and different seeds differ |
| `test_config.py` | `config.yaml` loads. Open decisions (`null`) block a full run. Evaluation seed can't be a training seed. `ddof` must be 1 |

## CLAUDE.md "before saying done" checklist → tests

| Requirement | Test |
|---|---|
| Portfolio counts | `test_actions.py::test_grid_counts` |
| Weights sum to 1 | `test_actions.py::test_weights_valid` |
| Closed form matches solver | `test_benchmarks.py::test_closed_form_matches_solver` |
| No leakage into qlearning.py | `test_qlearning.py::test_no_forbidden_identifiers_or_imports` |
| Same seed gives same results | `test_qlearning.py::test_same_seed_same_results` |

Planned additions: `test_data.py` (offline fixture CSV), `test_evaluate.py`, and a small end-to-end reproducibility test of `run_all.py`.
