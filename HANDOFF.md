# Handoff

Current state of the project, what's undecided, and what to do next. **Keep this file short:** when a decision is made, record it in DESIGN.md (with a change-log row) and delete it from here.

Last updated: 2026-11-28

## 1. Status

| Part | State |
|---|---|
| Design | All core decisions D1–D15 made and logged in the DESIGN.md change log. Convergence rule frozen 2026-11-28, before any training run |
| Code | Complete pipeline: `data` → `calibrate` → `diagnostics` → `experiments` (train + evaluate) → `plots` → `report`. One command: `python run_all.py` |
| Data | Snapshot committed in `data/raw` (downloaded 2026-11-28): 5,007 daily excess returns, 2006-02-07 to 2025-12-31 |
| Results | Done (2026-11-28): 7 specs × 10 seeds × 2×10⁷ episodes. 64/70 runs end within 25 bps/yr; baseline learning gap median 12.8 vs discretization gap 5.4 bps/yr. Misses come from early under-estimates of the best portfolio that exploration never revisits. Numbers: [results/SUMMARY.md](results/SUMMARY.md). Interpretation: [report/findings.md](report/findings.md) |
| Tests | 92 pass (`pytest -q`), including an end-to-end pipeline test |

Speed: about 16 µs per episode on the 20% grid and 43 µs on the 10% grid. The full run took about 2.5 hours with 6 workers on an 8-core (4P + 4E) Mac; parallel runs are about 2× slower each than solo runs.

## 2. Open decisions

| ID | Decision | Notes |
|---|---|---|
| D16 | Bonus extension | Cheapest: 3-asset vs 9-asset comparison (same code). Most interesting: a quadratic Q-function, since the true expected reward is exactly quadratic in the weights. The results favor the quadratic Q-function: it pools information across portfolios, which is exactly what the lock-in failure lacks (findings §3, §9) |
| D17 | Owners and deadlines | DESIGN.md table is empty |

## 3. Next steps

1. Read report/highlights.md (one page), then report/findings.md; fill the `[RESULT]` slots in report/slides_outline.md.
2. Write the report (10–15 pages) from findings.md and the figures.
3. Decide D16. Optional ablations from findings §9: directed exploration (UCB or optimistic Q₀) and a budget curve (2×10⁵, 2×10⁶ episodes).

## 4. How we work

- Commit to `main` in small, logged steps. Use a branch for experimental changes.
- `pytest -q` must pass before committing.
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
- Don't change a logged decision without asking. Propose options if that helps.
- When a decision is made, update DESIGN.md (with a change-log row), config.yaml, and this file in the same change.
- Refer to decisions by ID (D1–D17) in commits and pull requests.
- `python run_all.py --reuse-runs` regenerates every table, figure, and SUMMARY.md from saved runs in about a minute.
