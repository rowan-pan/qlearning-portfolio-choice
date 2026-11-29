# Findings

Interpretation of the 70-run matrix (7 specs × 10 seeds × 2×10⁷ episodes), run 2026-11-28. Every number comes from [results/SUMMARY.md](../results/SUMMARY.md) and the CSVs in `results/tables/`. All gaps are certainty-equivalent (CE) shortfalls in bps/yr, computed exactly from μ and Σ. "Near-optimal" means within 25 bps/yr of the best grid portfolio. That threshold was frozen before any training run.

## 1. Answer to the central question

**Mostly yes, at a price.** With no access to μ or Σ, the agent ends within 25 bps/yr of the best grid portfolio in **64 of 70 runs**. In the baseline (20% grid, γ = 5), the average of the 10 learned portfolios has a CE of 553 bps/yr. The continuous optimum's is 563 and equal weight's is 200, so the agent captures **97% of the CE gain** available over equal weight.

The price is data. Each run uses 2×10⁷ episodes × 20 days = **4×10⁸ simulated daily returns**, about 1.6 million years of market data. The calibration sample has 5,007 days. Model-free learning works here only because the simulator is free. Trained on the historical sample alone, the same agent would get about 250 episodes, fewer than one per five portfolios on the 20% grid.

## 2. Where the shortfall comes from

| Spec | Discretization gap | Learning gap, median (mean) | Total, median / worst seed |
|---|---|---|---|
| Baseline: 20% grid, γ = 5 | 5.4 | 12.8 (8.9) | 18.2 / 29.5 |
| 25% grid | 7.0 | 0.0 (10.6) | 7.0 / 49.8 |
| 10% grid | 3.5 | 11.2 (12.0) | 14.7 / 30.1 |
| γ = 2 | 4.2 | 2.6 (2.6) | 6.8 / 9.5 |
| γ = 10 | 21.4 | 12.8 (9.6) | 34.2 / 43.5 |
| Window 2006–15 | 21.8 | 3.3 (6.2) | 25.1 / 42.3 |
| Window 2016–25 | 0.7 | 0.0 (14.3) | 0.7 / 63.9 |

- **Baseline:** learning is the larger component (median 12.8 vs 5.4).
- **γ = 10 and the early window:** discretization dominates (above 21 bps/yr). At γ = 10 the optimum is 31/46/24 SPY/IEF/GLD, which falls between 20% grid points. The 25% grid's gap there is only 7.8 because 25/50/25 happens to fit, and the 25% grid isn't a subset of the 20% grid. A finer grid is not automatically a better grid ([discretization figure](../results/figures/discretization_gap.png)).
- **Both gaps are small next to the stakes:** equal weight is 357 bps/yr behind the best grid portfolio. On a 5,007-day historical sample, the paired standard error of a gap would be roughly 20–130 bps/yr, as large as or larger than either gap.

## 3. Why the learning gap exists: lock-in from early exploration

The exponential ε schedule spends about 1/β ≈ 2.2 million episodes exploring (ε reaches its 0.01 floor at the halfway point). On the 20% grid that is roughly **1,600–1,700 visits per portfolio**. One visit's reward has a standard deviation of about σ_p/√K, so after 1,700 visits each Q-value still has a standard error of roughly **90 bps/yr**. The top five baseline portfolios lie within 25 bps/yr of each other. Telling #1 from #2 (12 bps/yr apart) would take about 820,000 visits each.

So exploration reliably finds the **top group** but can't rank within it. The post-hoc diagnostic ("Why seeds miss" in SUMMARY.md) shows how the final pick gets made:

- **Every missed seed underestimated the true best portfolio.** The mean Q error was −74 bps/yr in the baseline and −294 on the 10% grid. The best portfolio got only about 2,000 visits (94 on the 10% grid), almost all of them from the exploration phase.
- **Every final pick's Q-value is accurate** to within 3 bps/yr, because the final pick gets 15–17 million visits.
- **No seed ended on an overestimated portfolio.** An arm with a lucky estimate becomes greedy, gets exploited, and its estimate falls back to the truth. An arm with an unlucky estimate is never revisited, because after exploration ends the 0.01 floor gives each portfolio only about 80 more visits.

[belief_trace.png](../results/figures/belief_trace.png) shows this over time for baseline seeds 0 and 1. Those runs were repeated with Q snapshots, and each repeat reproduced its saved run exactly. On seed 0, the true best portfolio's estimate dropped from about 550 to about 300 bps/yr around episode 500,000, while ε was still about 0.8. It ended near 460 against a true 557. Meanwhile, the agent's estimate of its current favorite starts far above every true value (the winner's curse) and falls onto the truth as the favorite is exploited. The strip under each panel records every change of favorite. Seed 0 settled on its final pick at about 600,000 episodes. Seed 1 held the #3 portfolio (SPY 40 / LQD 20 / GLD 40) from about 600,000 to 2.5 million episodes, until the true best, still being sampled at ε ≈ 0.3, overtook it. After ε reached its floor, the favorite changed only 20 and 14 times, and every change was a brief takeover. Correction happens only while exploration is still running.

This asymmetry explains two things:
1. **The 10% grid did far better than a uniform-exploration estimate predicted.** With 43,758 portfolios and about 50 exploration visits each, Q-values are nearly pure noise. But greedy self-correction filters out lucky portfolios, and the grid has 22 portfolios within 25 bps/yr of the best. So the agent ends on a truly good portfolio (median rank 10, all seeds within 30 bps/yr) without ever being able to find the best one (0 of 10 seeds).
2. **In the baseline, misses are near-misses.** The 10 seeds ended on only 4 distinct portfolios, all in the top 5. How costly a miss is depends on the gap between #1 and #2. That gap is 12 bps/yr in the baseline, 24 on the 25% grid, and 40 in the late window, which is why those two specs account for 5 of the 6 seeds outside the threshold. The sixth is on the 10% grid.

**Implication:** the learning gap is set by how exploration is allocated, not by the total budget. More episodes at the ε floor barely help. Directed exploration would target exactly this failure: UCB, optimistic initial values, or extra visits to arms whose estimates are close to the leader's.

## 4. Grid resolution: a bias–variance trade-off at a fixed budget

Every grid got the same 2×10⁷ episodes.

| Grid | Portfolios | Discretization | Total gap, median / mean / worst | Found best | Episodes to econ. convergence (median) |
|---|---|---|---|---|---|
| 25% | 495 | 7.0 | 7.0 / 17.5 / 49.8 | 7/10 | 4.0M |
| 20% | 1,287 | 5.4 | 18.2 / 14.3 / 29.5 | 4/10 | 16.9M |
| 10% | 43,758 | 3.5 | 14.7 / 15.5 / 30.1 | 0/10 | 20.0M (see §5) |

No grid dominates:
- **25% grid:** best median, worst tail. It has fewer arms and about 4,300 exploration visits each, but its #1 and #2 portfolios are 24 bps/yr apart, so a miss is a big miss.
- **10% grid:** smallest discretization gap, but the learning gap uses up the gain.
- **20% grid:** best mean and best worst case.

Mean regret per training episode runs 62 / 71 / 89 bps/yr from coarse to fine. The finer grid pays more during learning, too.

## 5. Convergence: statistical vs economic

- **Statistical rule** (greedy pick unchanged for 1% of the budget, 200,000 episodes): met by 10/10 seeds on the 25% and 20% grids and by **0/10 on the 10% grid**. On the fine grid, rarely visited challengers keep briefly taking the lead. Each takes over, gets exploited, and drops back.
- **Economic rule** (greedy pick stays within 25 bps/yr through the end), as frozen: 10/10 baseline seeds, median 16.9M episodes (3.4×10⁸ simulated days). A single-episode excursion resets the rule, so its medians are upper bounds on when the agent actually settled. The learning curves show the baseline median reaching the threshold band near 4×10⁵ episodes and staying there.
- **Moving-average reward** ([ma_reward.png](../results/figures/ma_reward.png)) is the literal learning curve the assignment asks for, and it converges much more slowly than the agent's pick. On the 20% grid it rises from about 40 bps/yr (random play) to 208 at 1 million episodes and about 544 over the last 10% of training, while the pick is within threshold by about 400,000 episodes. The difference is the cost of exploration: the reward includes every random portfolio played, and ε is still 0.63 at 1 million episodes. The plateau sits about 13 bps/yr below the best grid portfolio, the combined cost of 1% floor exploration and seeds that missed. The 10% grid starts higher (about 75) because its random portfolios are more diversified on average.
- **10% grid caveat:** the frozen economic rule marks 9/10 seeds "converged" at about 19.99M episodes. That's an artifact of the fixed budget ending, not convergence. At the 10,000-episode checkpoints, only 6/10 seeds were within threshold at every checkpoint in the last 10% of training. **The 10% grid has not converged in any robust sense at 2×10⁷ episodes.**

## 6. Robustness: what survives

| Conclusion | 25/20/10% grid | γ = 2 / 5 / 10 | Window early / late |
|---|---|---|---|
| Agent ends near-optimal in most seeds | Yes (8, 10, 9 of 10) | Yes (10, 10, 10) | Yes (10, 7) |
| Misses come from underestimating the best arm | Yes | Yes | Yes |
| Learning gap (median) > discretization gap | 20% and 10% only | γ = 5 only | No / no |
| Agent picks the right *assets* | Yes: only SPY, IEF, TIP, LQD, GLD appear in baseline picks | Yes | Yes |

- **Which component dominates depends on the spec.** Report both gaps. No single statement like "learning costs more than discretization" survives the robustness checks.
- **Risk aversion:** γ = 2 is easiest. The top two portfolios (SPY/GLD 60/40 and 40/60, bracketing the 52/48 optimum) are 5.3 bps/yr apart and the rest are at least 70 behind, so even a miss is cheap (worst learning gap 5.3).
- **Late window (2016–25):** the most dispersed. It has the highest CEs (938 bps/yr), and portfolio #2 is 40 bps/yr behind #1, so the 3 seeds that missed land outside the threshold.
- **Early window (2006–15):** a completely different optimum (IEF-heavy, with VNQ), and the agent tracks it. The agent isn't memorizing an SPY/GLD answer.
- **Calibration matters most:** the windows' optimal portfolios differ far more than any learning gap. Estimation error in μ is the dominant real-world risk, and it is invisible inside this experiment because the simulator treats μ̂ as the truth.

## 7. Evaluation noise

On the fresh 100,000-day simulated sample, each portfolio's CE has a standard error of about 55–60 bps/yr. The paired gap versus the best grid portfolio has a standard error of 4–30 bps/yr. The simulated gaps agree with the exact ones (learned mean: 7.2 ± 3.9 simulated vs 4.0 exact), but they can't resolve differences of a few bps/yr. **Exact values are the primary metric**, and simulated values are a consistency check.

## 8. Limitations

- The truth is the sample estimate. All conclusions hold only *given* μ̂ and Σ̂, and they say nothing about out-of-sample performance on real returns.
- Returns are i.i.d. Gaussian, but the data are far from it: daily excess kurtosis ranges from 2.7 (IEF) to 58.6 (LQD), with SPY at 15.0 (SUMMARY.md, data section). Fat tails would add reward noise and widen the learning gap, and a fat-tailed simulator is one of the assignment's listed robustness options.
- There is one budget (2×10⁷) and one exploration schedule. The lock-in finding suggests results depend on the schedule. That's untested here.
- The §3 lock-in table and the §5 checkpoint measure are post-hoc diagnostics, not pre-registered metrics. They explain the frozen metrics without replacing them.

## 9. Suggested next steps

1. **Bonus (D16): quadratic Q-function.** The true expected reward is exactly quadratic in w, so a 54-parameter regression on (w, reward) pairs pools information across all portfolios. That removes the lock-in problem and should beat every tabular grid. It's the strongest bonus option.
2. **Directed exploration ablation:** UCB1 or optimistic Q₀ on the 20% grid with the same budget, to test the §3 mechanism directly. Prediction: the found-best rate rises and the learning gap shrinks.
3. **Budget curve:** rerun the baseline at 2×10⁶ and 2×10⁵ episodes to find where near-optimality breaks down. That turns the "price in data" from §1 into a curve.
