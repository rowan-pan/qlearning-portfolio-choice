# Results at a glance

**Question:** can a Q-learning agent that never sees expected returns or covariances learn a near-optimal long-only portfolio of nine ETFs from simulated rewards alone? And is the remaining shortfall due to the coarse weight grid or to incomplete learning?

**Setup:** daily data 2006–2025; investor with risk aversion γ = 5; portfolios on a grid of 20% weight steps (1,287 choices); 20 million training episodes per run, 10 random seeds per setting, 7 settings. Gaps are certainty-equivalent shortfalls in bps per year. "Near-optimal" means within 25 bps/yr of the best grid portfolio, a threshold fixed before any run.

More detail: [findings.md](findings.md) (interpretation) · [SUMMARY.md](../results/SUMMARY.md) (every table and figure)

---

## 1. The agent gets close: 64 of 70 runs end near-optimal

| Baseline portfolio | Certainty equivalent (bps/yr) |
|---|---|
| Continuous optimum (SPY 44 / GLD 45 / IEF 11) | 563 |
| Best grid portfolio (SPY 40 / IEF 20 / GLD 40) | 557 |
| **Agent, average of 10 seeds** | **553** |
| Equal weight | 200 |

The agent captures **97% of the gain over equal weight**. It picks the right assets: every seed holds 40% SPY or more plus 40% GLD, and none hold EFA, EEM, VNQ, or DBC. The misses swap IEF for its near-substitutes TIP or LQD.

![All grid portfolios with the frontier and the agent's picks](../results/figures/mean_vol_baseline.png)

*How to read:* each dot is a grid portfolio at its true mean and volatility. Darker means closer to the best. The gray line is the long-only efficient frontier. The dashed line is the γ = 5 indifference curve through the optimum (★), and it touches the frontier exactly there. Orange rings are where the 10 seeds ended up. The top ring (60/40 SPY/GLD) has the highest return of any pick and is still 24 bps/yr worse, because its extra volatility costs more than the extra return earns.

## 2. Whether the grid or the learning costs more depends on the setting

![Gap decomposition by setting](../results/figures/gap_decomposition.png)

- **Baseline:** learning costs more (median 12.8 bps/yr) than discretization (5.4).
- **Higher risk aversion (γ = 10) and the 2006–15 window:** the grid costs more (above 21 bps/yr), because the optimum falls between grid points.
- **Scale:** both gaps are tiny next to equal weight's 357 bps/yr shortfall.

## 3. Why it misses: early bad luck that exploration never corrects

![Agent's guesses vs the truth over training](../results/figures/belief_trace.png)

*How to read:* dashed lines are the true values of the true best portfolio (blue), the true runner-up (green), and the agent's final pick on seed 0 (orange). The agent never sees these values. Solid lines in the same colors are the agent's running guesses: each portfolio's average reward so far. The thin black line is the agent's guess for whichever portfolio is its current favorite. The strip under each panel shows *which* portfolio is the favorite at every moment, in the same colors, with gray for any other portfolio.

- **Early on, the agent's favorite is always overrated.** The black line starts far above every dashed line, because among hundreds of noisy averages the highest one is usually high by luck. Playing that favorite repeatedly averages the luck out, and the black line falls onto the truth.
- **Seed 0 (left):** around 500,000 episodes, while the agent was still exploring heavily, the true best portfolio (blue) had a run of bad draws. Its guess fell to about 300 against a true 557 and never recovered: once exploration winds down, the agent almost never tries it again. The final pick (orange) is played 17.7 million times, and its guess lands exactly on its dashed line, 24 bps/yr below the best.
- **Seed 1 (right):** same mechanism, opposite luck. From about 600,000 to 2.5 million episodes the favorite was the #3 portfolio, SPY 40 / LQD 20 / GLD 40 (gray in the strip), a near-copy of the best with LQD in place of IEF. Exploration was still active then (ε ≈ 0.3), so the true best kept getting sampled; its guess overtook, and it stayed the favorite. Here the runner-up (green) is the one left underrated.
- **The strip shows when the agent commits:** about 600,000 episodes on seed 0 and 2.5 million on seed 1, then essentially no further change. After ε reaches its floor, the favorite changed only 20 and 14 times, each a takeover too brief to see.

The same picture across all seeds, at the end of training: [beliefs_baseline.png](../results/figures/beliefs_baseline.png).

- After exploring, the agent has tried each portfolio about 1,700 times. That still leaves roughly ±90 bps/yr of noise in each estimate, while the top five portfolios lie within 25 bps/yr of each other.
- **Every seed that missed had underestimated the true best portfolio** (right panel, ◆ above the line) and never went back to it.
- **The final pick's estimate is always accurate** (within 3 bps/yr), because the pick gets played about 17 million times.
- Lucky estimates get exploited and corrected. Unlucky ones are never revisited. So misses are near-misses: the 10 baseline seeds ended on only 4 portfolios, all in the top 5.

## 4. A finer grid isn't free

![Learning curves by grid](../results/figures/learning_curves.png)

| Grid | Choices | Grid gap | Total gap, median / worst seed | Found the exact best |
|---|---|---|---|---|
| 25% | 495 | 7.0 | 7.0 / 49.8 | 7 of 10 |
| 20% | 1,287 | 5.4 | 18.2 / 29.5 | 4 of 10 |
| 10% | 43,758 | 3.5 | 14.7 / 30.1 | 0 of 10 |

All grids got the same budget. The finer grid shrinks the grid gap but spreads exploration thinner. The 10% grid gets every seed within about 30 bps/yr, but it never settles: its pick was still changing at the end of training.

## 5. The price is data, and the inputs matter more than the learning

- **Data:** each run consumes 400 million simulated trading days, about 1.6 million years. The real sample is 5,007 days. Model-free learning works here only because the simulator is free.
- **Inputs:** the 2006–15 window's optimum is IEF-heavy, while 2016–25's is SPY and GLD only. The difference between windows dwarfs any learning gap, and none of it shows up inside the experiment, because the simulator treats the estimated μ and Σ as the truth.

## What's next

1. **Bonus extension:** a quadratic Q-function. The true expected reward is exactly quadratic in the weights, so the agent can pool information across portfolios. That directly fixes the failure in §3.
2. **Ablation:** directed exploration (UCB) with the same budget, to test the §3 mechanism. Prediction: the agent finds the exact best portfolio more often.
