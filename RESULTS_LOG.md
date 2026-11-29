# Results log
One entry per run: date, change, key numbers. Newest at the bottom.

| Date | Change | Key numbers |
|---|---|---|
| 2026-11-28 | Data snapshot downloaded (D1–D5) | N = 5,007 daily returns, 2006-02-07 to 2025-12-31; 0 dates dropped. Ann. excess mean / vol: SPY 10.6% / 19.4%, GLD 9.7% / 17.9%, DBC 1.0% / 19.2%. Highest Sharpe ratios: SPY 0.54, GLD 0.54 |
| 2026-11-28 | Pre-decision diagnostics (calibration, active assets by γ, grid gaps). Reproduce: `python -m qlport.diagnostics` → results/tables/ | cond(Σ) = 266. Long-only w*: γ ≤ 3 holds only SPY + GLD; γ = 5: SPY 44%, GLD 45%, IEF 11%; γ = 10: SPY 31%, IEF 46%, GLD 24%. Six of nine ETFs get zero weight for every γ ≤ 10. Early window (2006–15) at γ = 5: IEF 64%, SPY 16%, GLD 11%, VNQ 9%. Late window: SPY + GLD only. γ = 5, 20% grid: best = 40/20/40 SPY/IEF/GLD, discretization gap 5.4 bps/yr, next-best portfolio 12 bps/yr worse, 5 portfolios within 25 bps/yr. γ = 10: 20% grid gap 21.4 bps/yr vs 25% grid 7.8 (grids not nested) |
