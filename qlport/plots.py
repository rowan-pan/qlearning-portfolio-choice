"""Report figures -> results/figures/ (static PNG, 200 dpi).

Palette: validated categorical slots blue/orange/aqua (all-pairs CVD-safe; orange and
aqua are below 3:1 contrast, so every chart has a legend and the numbers are in the
tables). Sequential encodings use a single blue ramp.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STRIP_OTHER = "#d4d4d4"
DIV = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])  # red-gray-blue
SEQ = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
GRID_COLORS = {"grid_25pct": BLUE, "baseline": ORANGE, "grid_10pct": AQUA}
GRID_LABELS = {"grid_25pct": "25% grid (495)", "baseline": "20% grid (1,287)", "grid_10pct": "10% grid (43,758)"}
SPEC_LABELS = {"baseline": "Baseline: 20% grid, γ=5", "grid_25pct": "25% grid", "grid_10pct": "10% grid",
               "gamma_2": "γ = 2", "gamma_10": "γ = 10", "window_early": "Window 2006–15",
               "window_late": "Window 2016–25"}


def _style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "sans-serif", "font.size": 10, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
        "lines.linewidth": 2,
    })


def _save(fig, out_dir, name):
    fig.savefig(Path(out_dir) / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _curves(runs_dir, spec, key):
    files = sorted(Path(runs_dir).glob(f"{spec}_seed*.npz"))
    data = []
    for f in files:
        with np.load(f) as z:
            ep, y = z["episode"], z[key]
        data.append(y)
    return ep, np.vstack(data)


# ---------------------------------------------------------------- figures
def fig_weights(weights: pd.DataFrame, runs: pd.DataFrame, spec: str, tickers, out_dir):
    w = weights[weights["spec"] == spec].set_index("portfolio")
    seeds = runs[runs["spec"] == spec][[f"w_{t}" for t in tickers]].to_numpy()
    x = np.arange(len(tickers))
    bw = 0.26
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True,
                                  gridspec_kw={"height_ratios": [1, 0.55], "hspace": 0.35})
    series = [("continuous", "Continuous optimum", BLUE), ("best_grid", "Best grid portfolio", ORANGE),
              ("learned_mean", f"Learned (mean of {len(seeds)} seeds)", AQUA)]
    for i, (key, label, c) in enumerate(series):
        ax.bar(x + (i - 1) * bw, w.loc[key, list(tickers)].to_numpy(float), bw - 0.03, color=c, label=label)
    ax.vlines(x + bw, seeds.min(0), seeds.max(0), color=INK, lw=1.2, label="Learned: seed range")
    ax.set_ylabel("Portfolio weight")
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    h, lab = ax.get_legend_handles_labels()
    order = [lab.index(s_[1]) for s_ in series] + [lab.index("Learned: seed range")]
    ax.legend([h[i] for i in order], [lab[i] for i in order], ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, 1.13), fontsize=9)
    ax.set_title(f"Portfolio weights: {SPEC_LABELS.get(spec, spec)}", pad=34)
    # absolute weight differences by asset (learned mean vs each benchmark)
    lm = w.loc["learned_mean", list(tickers)].to_numpy(float)
    for i, (key, label, c) in enumerate(series[:2]):
        ref = w.loc[key, list(tickers)].to_numpy(float)
        d = np.abs(lm - ref)
        ax2.bar(x + (i - 0.5) * bw, d, bw - 0.03, color=c,
                label=f"vs {label.lower()}  (L1 {d.sum():.2f}, L2 {np.sqrt((d ** 2).sum()):.2f})")
    ax2.set_xticks(x, tickers)
    ax2.set_ylabel("|learned − benchmark|")
    ax2.grid(axis="x", visible=False)
    ax2.legend(fontsize=9, loc="upper right")
    ax2.set_title("Absolute weight difference by asset (learned mean vs each benchmark)", fontsize=11)
    _save(fig, out_dir, f"weights_{spec}")


def fig_correlation(tables_dir, out_dir):
    c = pd.read_csv(Path(tables_dir) / "correlation_full.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = ax.imshow(c.to_numpy(), cmap=DIV, vmin=-1, vmax=1)
    for (i, j), v in np.ndenumerate(c.to_numpy()):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(v) > 0.6 else INK)
    ax.set_xticks(range(len(c)), c.columns)
    ax.set_yticks(range(len(c)), c.index)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.85)
    cb.set_label("Correlation of daily excess returns", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title("Correlation matrix (full sample)")
    _save(fig, out_dir, "correlation")


def fig_gap_decomposition(runs: pd.DataFrame, specs, out_dir):
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(specs) + 1.6))
    y = np.arange(len(specs))[::-1]
    for yi, s in zip(y, specs):
        r = runs[runs["spec"] == s]
        disc = r["disc_gap_bps"].iloc[0]
        learn_med = r["learning_gap_bps"].median()
        ax.barh(yi, disc, 0.5, color=BLUE, label="Discretization gap" if yi == y[0] else None)
        ax.barh(yi, learn_med, 0.5, left=disc + 0.6, color=ORANGE,
                label="Learning gap (median seed)" if yi == y[0] else None)
        ax.scatter(disc + r["learning_gap_bps"], np.full(len(r), yi), s=14, color=INK, zorder=3,
                   label="Total gap, each seed" if yi == y[0] else None)
    ax.set_yticks(y, [SPEC_LABELS.get(s, s) for s in specs])
    ax.set_xlabel("Certainty-equivalent shortfall vs continuous optimum (bps/yr)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Where the shortfall comes from")
    _save(fig, out_dir, "gap_decomposition")


def _grid_specs(runs_dir):
    return {s: c for s, c in GRID_COLORS.items() if any(Path(runs_dir).glob(f"{s}_seed*.npz"))}


def fig_learning_curves(runs_dir, threshold, out_dir):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ep = np.array([1])
    for spec, c in _grid_specs(runs_dir).items():
        ep, y = _curves(runs_dir, spec, "greedy_gap_bps")
        ax.fill_between(ep, y.min(0), y.max(0), color=c, alpha=0.15, lw=0)
        ax.plot(ep, np.median(y, 0), color=c, label=GRID_LABELS[spec] + ": median, seed range shaded")
    ax.axhline(threshold, color=INK2, lw=1)
    ax.text(ep[0], threshold * 1.15, f"{threshold:g} bps/yr threshold", color=INK2, fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Training episode (log scale)")
    ax.set_ylabel("Gap to best grid portfolio (bps/yr, symlog)")
    ax.legend(fontsize=9, loc="lower left")
    ax.set_title("Learning curves: gap of the agent's current pick")
    _save(fig, out_dir, "learning_curves")


def fig_ma_reward(cfg, runs_dir, runs: pd.DataFrame, out_dir):
    """Moving-average realized reward (what the agent experiences) vs the true CE benchmarks."""
    specs = _grid_specs(runs_dir)
    if not specs:
        return
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for spec, c in specs.items():
        ep, y = _curves(runs_dir, spec, "ma_reward_bps")
        ax.fill_between(ep, y.min(0), y.max(0), color=c, alpha=0.15, lw=0)
        ax.plot(ep, np.median(y, 0), color=c, lw=1.6, label=GRID_LABELS[spec] + ": median, seed range shaded")
        r = runs[runs["spec"] == spec]
        ax.axhline(r["best_grid_ce_bps"].iloc[0], color=c, lw=1, ls=":")
    cont = runs.loc[runs["spec"].isin(specs), "cont_ce_bps"].iloc[0]
    ax.axhline(cont, color=INK, lw=1, ls="--", label=f"Continuous optimum CE ({cont:.0f})")
    ax.plot([], [], color=INK2, lw=1, ls=":", label="Best grid portfolio CE (dotted, grid color)")
    floor_at = cfg["agent"]["eps_floor_at_fraction"] * cfg["agent"]["n_episodes"]
    ax.axvline(floor_at, color=AXIS, lw=1)
    ax.text(floor_at, cont * 1.12, " ε hits 1% floor", fontsize=8.5, color=INK2)
    ax.set_xscale("log")
    ax.set_ylim(min(0, np.nanmin(y)) - 20, cont * 1.18)
    ax.set_xlabel("Training episode (log scale)")
    ax.set_ylabel("Moving-average realized reward (bps/yr)")
    ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(0.0, 0.76))
    ax.set_title(f"Learning curve: moving-average reward ({cfg['evaluation']['ma_window']:,}-episode window)")
    _save(fig, out_dir, "ma_reward")


def fig_regret(runs_dir, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for spec, c in _grid_specs(runs_dir).items():
        ep, cum = _curves(runs_dir, spec, "cum_regret_bps")
        axes[0].plot(ep / 1e6, np.median(cum, 0) / 1e9, color=c, label=GRID_LABELS[spec])
        axes[0].fill_between(ep / 1e6, cum.min(0) / 1e9, cum.max(0) / 1e9, color=c, alpha=0.15, lw=0)
        avg = cum / ep
        axes[1].plot(ep, np.median(avg, 0), color=c, label=GRID_LABELS[spec])
    axes[0].set_xlabel("Training episode (millions)")
    axes[0].set_ylabel("Cumulative regret (billion bps/yr × episodes)")
    axes[0].set_title("Cumulative regret vs best grid portfolio")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].yaxis.set_major_locator(FixedLocator([50, 100, 200, 500, 1000]))
    axes[1].yaxis.set_major_formatter(ScalarFormatter())
    axes[1].yaxis.set_minor_formatter(NullFormatter())
    axes[1].set_xlabel("Training episode (log scale)")
    axes[1].set_ylabel("Average regret per episode so far (bps/yr)")
    axes[1].set_title("Average regret per episode")
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    _save(fig, out_dir, "regret")


def fig_convergence(runs: pd.DataFrame, specs, n_episodes, out_dir):
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(specs) + 1.6))
    y = np.arange(len(specs))[::-1]
    never_x = n_episodes * 1.6
    labeled = False
    for yi, s in zip(y, specs):
        r = runs[runs["spec"] == s]
        conv = r["econ_conv_episode"].dropna().to_numpy()
        if len(conv):
            jitter = np.linspace(-0.15, 0.15, len(conv)) if len(conv) > 1 else np.zeros(1)
            ax.scatter(conv, yi + jitter, s=22, color=BLUE, zorder=3,
                       label=None if labeled else "Seed reaches threshold for good")
            labeled = True
        n_never = int(r["econ_conv_episode"].isna().sum())
        if n_never:
            ax.text(never_x, yi, f"{n_never} never", va="center", color=INK2, fontsize=9)
    ax.axvline(n_episodes, color=AXIS, lw=1)
    ax.text(n_episodes, y[0] + 0.55, "end of training", color=INK2, fontsize=8, ha="right")
    ax.set_xscale("log")
    ax.set_xlim(left=max(1, n_episodes / 1e4), right=n_episodes * 4)
    ax.set_ylim(-0.6, len(specs) - 0.2)
    ax.set_yticks(y, [SPEC_LABELS.get(s, s) for s in specs])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Episodes until the greedy portfolio stays within the threshold (log scale)")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Economic convergence by spec (each dot is a seed)")
    _save(fig, out_dir, "convergence")


def fig_discretization(grid_gaps: pd.DataFrame, out_dir):
    fig, ax = plt.subplots(figsize=(7, 4))
    for gamma, c in zip(sorted(grid_gaps["gamma"].unique()), [BLUE, ORANGE, AQUA]):
        g = grid_gaps[grid_gaps["gamma"] == gamma].sort_values("step", ascending=False)
        ax.plot(g["step"] * 100, g["disc_gap_bps"], marker="o", ms=7, color=c, label=f"γ = {gamma:g}")
    ax.invert_xaxis()
    ax.set_xticks([25, 20, 10], ["25%\n(495)", "20%\n(1,287)", "10%\n(43,758)"])
    ax.set_xlabel("Grid step (number of portfolios)")
    ax.set_ylabel("Discretization gap (bps/yr)")
    ax.legend(fontsize=9)
    ax.set_title("Discretization gap: a finer grid is not always better")
    _save(fig, out_dir, "discretization_gap")


def fig_optimal_weights(tables_dir, windows, tickers, out_dir):
    fig, axes = plt.subplots(1, len(windows), figsize=(4.2 * len(windows), 3.8), sharey=True)
    for ax, wname in zip(np.atleast_1d(axes), windows):
        t = pd.read_csv(Path(tables_dir) / f"active_assets_{wname}.csv", index_col=0)[list(tickers)]
        cmap = SEQ.copy()
        cmap.set_bad("white")
        ax.imshow(np.ma.masked_less(t.T.to_numpy(), 0.005), cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for (i, j), v in np.ndenumerate(t.T.to_numpy()):
            if v >= 0.005:
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.45 else INK)
        ax.set_xticks(range(len(t.index)), [f"{g:g}" for g in t.index])
        ax.set_yticks(range(len(tickers)), tickers)
        ax.set_xlabel("Risk aversion γ")
        ax.set_title(f"{wname} window", fontsize=11)
        ax.grid(False)
    fig.suptitle("Long-only optimal weights by γ (blank = 0%)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    _save(fig, out_dir, "optimal_weights_by_gamma")


def fig_mean_vol(cfg, returns, runs, spec, out_dir):
    from qlport.benchmarks import efficient_frontier
    from qlport.experiments import spec_benchmarks, spec_moments
    from qlport.evaluate import to_bps_yr
    s = next(x for x in cfg["experiments"]["run_matrix"] if x["name"] == spec)
    m = spec_moments(s, cfg, returns)
    b = spec_benchmarks(s, cfg, m.mu, m.sigma)
    grid, ann = b["grid"], cfg["calibration"]["annualization"]
    mean = grid @ m.mu * ann * 100
    vol = np.sqrt(np.sum((grid @ m.sigma) * grid, 1) * ann) * 100
    gap = to_bps_yr(b["values"][b["best"]] - b["values"], ann)
    order = np.argsort(-gap)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sc = ax.scatter(vol[order], mean[order], c=np.minimum(gap[order], 300), cmap=SEQ.reversed(),
                    s=9, lw=0)
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("Gap to best grid portfolio (bps/yr, capped at 300)", color=INK2)
    cb.outline.set_visible(False)
    # efficient frontier (same long-only constraints as the agent)
    front = efficient_frontier(m.mu, m.sigma, lower=cfg["investor"]["lower_bound"],
                               upper=cfg["investor"]["upper_bound"])
    f_mean = front @ m.mu * ann * 100
    f_vol = np.sqrt(np.sum((front @ m.sigma) * front, 1) * ann) * 100
    ax.plot(f_vol, f_mean, color=INK2, lw=1.2, zorder=3, label="Efficient frontier (long-only)")
    # indifference curve through the optimum: mean% = CE*% + (gamma/2) * vol%^2 / 100.
    # (The best grid portfolio's curve is only the discretization gap lower: invisible at this scale.)
    vv = np.linspace(vol.min(), vol.max(), 200)
    mm = b["v_star"] * ann * 100 + b["gamma"] / 2 * vv ** 2 / 100
    keep = mm <= mean.max() * 1.05
    ax.plot(vv[keep], mm[keep], color=INK, lw=1, ls="--", zorder=3,
            label=f"Indifference curve through optimum (γ = {b['gamma']:g})")
    ws = b["w_star"]
    ax.scatter(np.sqrt(ws @ m.sigma @ ws * ann) * 100, ws @ m.mu * ann * 100, marker="*", s=220,
               color=INK, edgecolor="white", lw=1, zorder=4, label="Continuous optimum")
    learned = runs[runs["spec"] == spec]["final_action"].to_numpy()
    ax.scatter(vol[learned], mean[learned], s=90, facecolor="none", edgecolor=ORANGE, lw=2, zorder=5,
               label="Learned portfolio (each seed)")
    ax.scatter(vol[b["best"]], mean[b["best"]], s=60, marker="D", color=AQUA, edgecolor="white",
               lw=1, zorder=6, label="Best grid portfolio")
    ax.set_xlabel("Annualized volatility (%)")
    ax.set_ylabel("Annualized mean excess return (%)")
    ax.set_ylim(min(mean.min(), 0) - 0.3, mean.max() * 1.08)
    ax.legend(fontsize=8.5, loc="lower right")
    ax.set_title(f"All {len(grid):,} grid portfolios: {SPEC_LABELS.get(spec, spec)}")
    _save(fig, out_dir, f"mean_vol_{spec}")


def fig_beliefs(cfg, returns, runs, spec, runs_dir, out_dir):
    """Truth vs the agent's beliefs for one seed that found the best portfolio and one that missed."""
    from qlport.experiments import run_file, spec_benchmarks, spec_moments
    from qlport.evaluate import to_bps_yr
    s = next(x for x in cfg["experiments"]["run_matrix"] if x["name"] == spec)
    m = spec_moments(s, cfg, returns)
    b = spec_benchmarks(s, cfg, m.mu, m.sigma)
    ann, v, ib = cfg["calibration"]["annualization"], b["values"], b["best"]
    true_gap = to_bps_yr(v[ib] - v, ann)
    r = runs[runs["spec"] == spec].sort_values("seed")
    picks = [("found the best portfolio", r[r["final_rank"] == 1]),
             ("missed it", r[r["final_rank"] > 1])]
    picks = [(t, d.iloc[0]) for t, d in picks if len(d)]
    if not picks:
        return
    fig, axes = plt.subplots(1, len(picks), figsize=(5.2 * len(picks) + 1, 4.6), sharey=True, squeeze=False)
    lim = 250
    for ax, (title, row) in zip(axes[0], picks):
        with np.load(run_file(runs_dir, spec, int(row["seed"]))) as z:
            q, n = z["q"].astype(float), z["visits"]
        fa = int(row["final_action"])
        est_gap = to_bps_yr(q[fa] - q, ann)          # agent's view: how much worse than its pick
        others = np.setdiff1d(np.arange(len(q)), [fa, ib])
        ax.scatter(true_gap[others], est_gap[others], s=9, lw=0, color=INK2, alpha=0.45,
                   label=f"Other portfolios (median {int(np.median(n[others])):,} visits)")
        ax.plot([0, lim], [0, lim], color=INK, lw=1, ls="--", label="Agent's estimate = truth")
        ax.scatter(true_gap[ib], est_gap[ib], marker="D", s=70, color=AQUA, edgecolor=INK, lw=0.8,
                   zorder=5, label="True best grid portfolio")
        ax.scatter(true_gap[fa], est_gap[fa], s=110, facecolor="none", edgecolor=ORANGE, lw=2.2,
                   zorder=6, label="Agent's final pick")
        if fa != ib:
            ax.annotate(f"True best: {int(n[ib]):,} visits,\nestimated {est_gap[ib]:.0f} bps/yr worse than the pick\n"
                        f"(truly {true_gap[fa]:.0f} bps/yr better)",
                        xy=(true_gap[ib], est_gap[ib]), xytext=(25, est_gap[ib] + 110), fontsize=8.5,
                        color=INK, arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
            ax.annotate(f"Pick: {int(n[fa]):,} visits,\nestimate accurate",
                        xy=(true_gap[fa], est_gap[fa]), xytext=(true_gap[fa] + 40, 45), fontsize=8.5,
                        color=INK, arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
        ax.set_xlim(-5, lim)
        ax.set_ylim(-5, lim * 1.4)
        ax.set_xlabel("True gap to best grid portfolio (bps/yr)")
        ax.set_title(f"Seed {int(row['seed'])}: {title}", fontsize=11)
    axes[0][0].set_ylabel("Agent's estimated gap to its own pick (bps/yr)")
    axes[0][0].legend(fontsize=8.5, loc="upper left")
    fig.suptitle(f"What the agent believes vs the truth: {SPEC_LABELS.get(spec, spec)} "
                 f"(portfolios with true gap > {lim} off-chart)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    _save(fig, out_dir, f"beliefs_{spec}")


def fig_belief_trace(cfg, runs_dir, out_dir, runs: pd.DataFrame | None = None):
    """Agent's running estimates (Q) of a few portfolios vs their true values, per traced seed."""
    tr = cfg["evaluation"].get("belief_trace")
    if not tr:
        return
    files = [Path(runs_dir) / f"trace_{tr['spec']}_seed{s}.npz" for s in tr["seeds"]]
    files = [f for f in files if f.exists()]
    if not files:
        return
    n = len(files)
    fig = plt.figure(figsize=(6.2 * n, 5.9))
    gs = fig.add_gridspec(2, n, height_ratios=[1, 0.075], hspace=0.2)
    floor_at = cfg["agent"]["eps_floor_at_fraction"] * cfg["agent"]["n_episodes"]
    ax0 = None
    for col, f in enumerate(files):
        ax = fig.add_subplot(gs[0, col], sharey=ax0)
        strip = fig.add_subplot(gs[1, col], sharex=ax)
        ax0 = ax0 or ax
        with np.load(f) as z:
            d = {k: z[k] for k in z.files}
        ep, arms, best, final = d["episode"], list(d["arms"]), int(d["best"]), int(d["final"])
        top = d["true_arms_bps"].max()
        ranks = {a: i + 1 for i, a in enumerate(sorted(arms, key=lambda a: -d["true_arms_bps"][arms.index(a)]))}
        seed = int(f.stem.split("seed")[-1])
        if runs is not None:                       # true rank among all grid portfolios
            row = runs[(runs["spec"] == tr["spec"]) & (runs["seed"] == seed)]
            if len(row):
                ranks[final] = int(row["final_rank"].iloc[0])
        series = [(best, BLUE, "True best portfolio" + (" (= agent's final pick)" if final == best else ""))]
        if final != best:
            series.append((final, ORANGE, f"Agent's final pick (true rank {ranks[final]})"))
        second = next(a for a in arms if ranks[a] == 2)
        if second != final:
            series.append((second, AQUA, "True 2nd-best portfolio"))
        # step lines: an estimate holds its value until the portfolio is played again
        ax.plot(ep, d["greedy_q_bps"], color=INK, lw=0.8, alpha=0.7, drawstyle="steps-post",
                label="Agent's estimate of its current favorite")
        for a, c, lab in series:
            i = arms.index(a)
            ax.plot(ep, d["q_arms_bps"][:, i], color=c, lw=1.8, drawstyle="steps-post",
                    label=f"{lab}: estimate ({int(d['visits_arms'][i]):,} visits)")
            ax.axhline(d["true_arms_bps"][i], color=c, lw=1.2, ls="--")
        for a_ in (ax, strip):
            a_.axvline(floor_at, color=AXIS, lw=1)
        ax.text(floor_at, top + 280, " ε hits 1% floor", fontsize=8.5, color=INK2, va="top")
        ax.set_xscale("log")
        ax.set_xlim(3e4, ep.max() * 1.3)
        ax.set_ylim(top - 250, top + 300)
        ax.tick_params(labelbottom=False)
        if col == 0:
            ax.set_ylabel("Certainty equivalent (bps/yr)\nsolid = agent's estimate, dashed = truth")
        else:
            ax.tick_params(labelleft=False)
        ax.set_title(f"Seed {seed}: " + ("found the best portfolio" if final == best else "missed it"),
                     fontsize=11)
        # favorite strip: who is the favorite at every moment
        if "change_ep" in d:
            ce, ca = d["change_ep"], d["change_arm"]
            ends = np.append(ce[1:], int(d["n_episodes"]) + 1)
            colors = {a: c for a, c, _ in series}
            for c in set(colors.values()) | {STRIP_OTHER}:
                m = np.array([colors.get(int(a), STRIP_OTHER) == c for a in ca])
                if m.any():
                    strip.broken_barh(list(zip(ce[m], ends[m] - ce[m])), (0, 1), color=c, lw=0)
            late = int((ce > floor_at).sum())
            strip.text(1.0, 1.2, f"favorite changed {len(ce) - 1:,} times; {late:,} after the ε floor",
                       transform=strip.transAxes, ha="right", fontsize=8, color=INK2)
        strip.set_ylim(0, 1)
        strip.set_yticks([])
        strip.grid(False)
        strip.set_ylabel("favorite", rotation=0, ha="right", va="center", fontsize=8.5)
        strip.set_xlabel("Training episode (log scale)")
        h, lab = ax.get_legend_handles_labels()
        h.append(Patch(color=STRIP_OTHER))
        lab.append("Strip: current favorite (line colors; gray = any other portfolio)")
        strip.legend(h, lab, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -1.9), ncol=1)
    fig.suptitle("What the agent is guessing vs the truth over training "
                 f"({SPEC_LABELS.get(tr['spec'], tr['spec'])})", x=0.01, ha="left", fontweight="bold")
    fig.text(0.01, 0.925, "Step lines: an estimate holds until that portfolio is played again "
             f"(sampled every {cfg['evaluation']['thin_every']:,} episodes). Log x-axis: the right third of each panel covers ~85% of training.",
             ha="left", fontsize=9, color=INK2)
    _save(fig, out_dir, "belief_trace")


def make_all(cfg: dict, returns: pd.DataFrame, results_dir) -> list[str]:
    _style()
    results_dir = Path(results_dir)
    tables, runs_dir = results_dir / "tables", results_dir / "runs"
    out = results_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(tables / "runs_summary.csv")
    weights = pd.read_csv(tables / "weights.csv")
    tickers = cfg["data"]["tickers"]
    specs = [s["name"] for s in cfg["experiments"]["run_matrix"]]
    main = "baseline" if "baseline" in specs else specs[0]
    fig_weights(weights, runs, main, tickers, out)
    fig_gap_decomposition(runs, specs, out)
    fig_correlation(tables, out)
    fig_ma_reward(cfg, runs_dir, runs, out)
    fig_learning_curves(runs_dir, cfg["convergence"]["economic_threshold_bps_yr"], out)
    fig_regret(runs_dir, out)
    fig_convergence(runs, specs, cfg["agent"]["n_episodes"], out)
    fig_discretization(pd.read_csv(tables / "grid_gaps_full.csv"), out)
    fig_optimal_weights(tables, list(cfg["calibration"]["windows"]), tickers, out)
    fig_mean_vol(cfg, returns, runs, main, out)
    fig_beliefs(cfg, returns, runs, main, runs_dir, out)
    fig_belief_trace(cfg, runs_dir, out, runs)
    return sorted(p.name for p in out.glob("*.png"))
