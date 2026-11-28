# Handoff

Current state of the project, what's undecided, and what to do next. **Keep this file short:** when a decision is made, record it in DESIGN.md (with a change-log row) and delete it from here.

Last updated: 2026-11-28

## 1. Status

| Part | State |
|---|---|
| DESIGN.md | Draft. Open items marked `[TEAM]` (listed in section 2) |
| config.yaml | Complete except `null` values (= open decisions). Full runs are blocked until they're filled |
| `qlport/actions.py`, `benchmarks.py`, `environment.py`, `qlearning.py`, `config.py` | Written and tested |
| `qlport/data.py`, `calibrate.py`, `evaluate.py`, `plots.py`, `experiments.py`, `run_all.py` | Not started |
| Tests | 60 checks pass. pytest itself still needs installing (`pip install -r requirements.txt`) |

Measured speed (synthetic data): about 23 µs per episode on the 20% grid and 57 µs on the 10% grid. That's about 4 minutes per seed per 10 million episodes on the 20% grid.

## 2. Open decisions

Each ID matches a `[TEAM]` slot in DESIGN.md and a `null` in config.yaml. "Blocks" says which next step waits on it.

| ID | Decision | Why it matters | Blocks |
|---|---|---|---|
| D1 | Data end date | Can't be later than the last date in Ken French's daily risk-free file | Data |
| D2 | Missing-data rule | Suggested: drop any date missing any ETF or the risk-free rate, and report how many were dropped | Data |
| D3 | `auto_adjust` setting in yfinance | Suggested: `True`. Must be stated explicitly because the instructions ask us to verify the price-adjustment convention | Data |
| D4 | Excess or raw returns | Low stakes: weights sum to 1, so the risk-free rate shifts every portfolio's mean by the same amount and barely changes the optimum | Data |
| D5 | Commit raw data files to the repo? | The repo is public | Data |
| D6 | γ baseline (currently 5) and robustness values (2, 10) | A low γ may put the long-only optimum in only 1–2 assets, which makes the grid look artificially good. Run the active-asset table first. If γ is picked from that table, write the selection rule down before looking | Benchmarks |
| D7 | K, simulated days per episode (currently 20) | Sets reward noise (about σ_p/√K). This matters more than daily vs monthly: 20 monthly draws carry the same information as 420 daily ones | Agent runs |
| D8 | Training budget per grid | A rough estimate says about 10⁸ episodes on the 20% grid are needed to tell the top portfolios apart. Training the 10% grid at that level is likely infeasible | Agent runs |
| D9 | β (exploration decay) | Total exploration is about 1/β episodes. Once ε reaches its 0.01 floor, non-greedy portfolios almost never get tried, so β is the effective learning budget. Should β scale with the number of actions? | Agent runs |
| D10 | Q starting value (currently 0) | Daily rewards are about ±5e-5, so 0 is an arbitrary start. Options: 0, optimistic, or try each portfolio once first | Agent runs |
| D11 | Tie-breaking | `random` (fresh draw each time) makes the greedy action flip whenever there are ties, which resets the convergence counter. `random_fixed` (one random order per seed) is stable and unbiased. `first` is biased toward low indices | Agent runs |
| D12 | Convergence rule | (a) window: fixed 5,000 or scaled to grid size; (b) economic threshold: within how many bps/yr of the best grid portfolio; (c) stop at convergence or train the full budget. **Must be fixed before seeing results** | Agent runs |
| D13 | Evaluation setup | Sample length T; greedy or ε-greedy policy when averaging learned weights; evaluation seed (must not be a training seed) | Evaluation |
| D14 | 10% grid | Train on it, or report only its discretization gap (cheap to compute exactly) | Run matrix |
| D15 | Run matrix | Which combinations of grid × γ × calibration window × seed | Run matrix |
| D16 | Bonus extension | Cheapest: 3-asset vs 9-asset comparison (same code). Most interesting: a quadratic Q-function, since the true expected reward is exactly quadratic in the weights | Optional |
| D17 | Owners and deadlines | DESIGN.md table is empty | — |

## 3. Next steps (in order)

1. Install packages: `pip install -r requirements.txt` (Python 3.10+).
2. Decide D1–D5, then write `qlport/data.py` and `tests/test_data.py` (offline test data, no network).
3. Write `qlport/calibrate.py`. Produce the summary statistics, correlation matrix, and condition number of Σ.
4. Run `active_assets_by_gamma` for γ ∈ {1, 2, 3, 5, 7, 10, 20}, then decide D6.
5. Decide D7–D12, then run the 25% prototype grid to measure runtime and settle D8.
6. Write `qlport/evaluate.py`, `plots.py`, `experiments.py`, and `run_all.py`.
7. Decide D13–D15. Run everything and log it in RESULTS_LOG.md.

## 4. How we work

- Branch and open a pull request. Don't push straight to `main`.
- `pytest -q` must pass before merging.
- All parameters go in `config.yaml`. No hard-coded values.
- Change a decision → edit DESIGN.md, add a change-log row, delete the item here.
- Every run gets a row in RESULTS_LOG.md (date, change, key numbers).
- Never edit `results/` by hand. Rerun instead.
- `instructions.md` (the assignment) isn't in the repo because it's course material. Get it from the course site.

## 5. Gotchas

- `qlearning.py` must never receive μ, Σ, or optimal weights. A test scans its code for this.
- The reward's sample variance uses `ddof=1`. With `ddof=0` the agent effectively optimizes γ·(K−1)/K instead of γ.
- The 25% grid is not a subset of the 20% grid (the 10% grid does contain the 20% grid), so the best 25% portfolio can beat the best 20% one.
- Never add the theoretical optimum to the action set. Grids are built from the step size alone.

## 6. Notes for AI agents

- Read in this order: `CLAUDE.md` → `DESIGN.md` → this file → `qlport/README.md`.
- Don't fill `[TEAM]` slots or `null` config values yourself. Ask the team, and propose options if that helps.
- When a decision is made, update DESIGN.md (with a change-log row), config.yaml, and this file in the same change.
- Refer to decisions by ID (D1–D17) in commits and pull requests.
