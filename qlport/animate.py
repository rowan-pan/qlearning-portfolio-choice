"""Slide animation: the agent's guesses vs the truth over training, for one traced seed.

Built from results/runs/trace_<spec>_seed<k>.npz (see experiments.trace_beliefs). Output is a
16:9 GIF sized for slides; its last frame matches the static belief_trace figure for that seed.
Frames advance evenly in log(episode), because most of the action happens early.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from qlport.plots import AQUA, AXIS, BLUE, INK, INK2, ORANGE, STRIP_OTHER, _style  # noqa: E402


def _phase(eps: float, floor: float) -> str:
    if eps > 0.5:
        return "Exploring: mostly trying portfolios at random"
    if eps > floor * 1.01:
        return "Exploration fading: mostly replaying its current favorite"
    return "Exploiting: replays its favorite 99% of the time, rarely checks others"


def make_belief_gif(cfg: dict, results_dir, runs: pd.DataFrame | None = None) -> list[Path]:
    """One GIF per seed in evaluation.belief_trace.animation.seeds."""
    tr = cfg["evaluation"].get("belief_trace") or {}
    an = tr.get("animation")
    if not an:
        return []
    seeds = an.get("seeds", [an.get("seed")])
    out = [_one_gif(cfg, tr, an, int(sd), results_dir, runs) for sd in seeds if sd is not None]
    return [p for p in out if p is not None]


def _one_gif(cfg: dict, tr: dict, an: dict, seed: int, results_dir, runs) -> Path | None:
    f = Path(results_dir) / "runs" / f"trace_{tr['spec']}_seed{seed}.npz"
    if not f.exists():
        return None
    with np.load(f) as z:
        d = {k: z[k] for k in z.files}
    if "change_ep" not in d:
        return None

    a = cfg["agent"]
    beta = np.log(a["eps0"] / a["eps_floor"]) / (a["eps_floor_at_fraction"] * a["n_episodes"])
    floor = a["eps_floor"]
    ep, arms = d["episode"], list(d["arms"])
    best, final = int(d["best"]), int(d["final"])
    ib, ifn = arms.index(best), arms.index(final)
    top = d["true_arms_bps"].max()
    rank = None
    if runs is not None:
        row = runs[(runs["spec"] == tr["spec"]) & (runs["seed"] == seed)]
        rank = int(row["final_rank"].iloc[0]) if len(row) else None

    _style()
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 19})
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 0.07], hspace=0.12,
                          left=0.09, right=0.97, top=0.78, bottom=0.11)
    ax = fig.add_subplot(gs[0])
    strip = fig.add_subplot(gs[1], sharex=ax)
    x0, x1 = (3e4 if ep.max() > 3e5 else float(ep[0])), ep.max() * 1.15  # skip the noisy start on long runs

    # truth lines (static) and estimate lines (animated)
    ce, ca = d["change_ep"], d["change_arm"]
    ends = np.append(ce[1:], int(d["n_episodes"]) + 1)
    true_rank = {arm: r + 1 for r, arm in enumerate(sorted(arms, key=lambda x: -d["true_arms_bps"][arms.index(x)]))}
    other = None
    if final == best:                       # the interesting rival: tracked arm held longest as favorite
        held = {arm: int((ends - ce)[ca == arm].sum()) for arm in arms if arm != best}
        if held and max(held.values()) > 0:
            other = max(held, key=held.get)
    series = [(ib, BLUE, "True best portfolio" + (" (= final pick)" if final == best else ""))]
    if final != best:
        series.append((ifn, ORANGE, "Agent's final pick" + (f" (true rank {rank})" if rank else "")))
    if other is not None:
        series.append((arms.index(other), AQUA, f"Earlier favorite (true rank {true_rank[other]})"))
    lines = []
    for i, c, lab in series:
        ax.axhline(d["true_arms_bps"][i], color=c, lw=1.6, ls="--")
        ln, = ax.plot([], [], color=c, lw=2.6, drawstyle="steps-post", label=f"{lab}: agent's guess")
        lines.append((ln, i))
    fav, = ax.plot([], [], color=INK, lw=1.0, alpha=0.7, drawstyle="steps-post",
                   label="Guess for its current favorite")
    ax.plot([], [], color=INK2, lw=1.6, ls="--", label="True value (dashed)")
    ax.set_xscale("log")
    ax.set_xlim(x0, x1)
    ax.set_ylim(top - 250, top + 300)
    ax.set_ylabel("Certainty equivalent (bps/yr)")
    ax.tick_params(labelbottom=False)
    ax.legend(loc="upper right", fontsize=12.5)
    floor_at = a["eps_floor_at_fraction"] * a["n_episodes"]
    for a_ in (ax, strip):
        a_.axvline(floor_at, color=AXIS, lw=1)

    # favorite strip: full history drawn once, then hidden to the right of "now"
    colors = {best: BLUE, final: ORANGE} if final != best else {best: BLUE}
    if other is not None:
        colors[other] = AQUA
    for c in set(colors.values()) | {STRIP_OTHER}:
        m = np.array([colors.get(int(v), STRIP_OTHER) == c for v in ca])
        if m.any():
            strip.broken_barh(list(zip(ce[m], ends[m] - ce[m])), (0, 1), color=c, lw=0)
    cover = Rectangle((x0, 0), x1, 1, color="white", zorder=5, lw=0)
    strip.add_patch(cover)
    strip.set_ylim(0, 1)
    strip.set_yticks([])
    strip.grid(False)
    strip.set_ylabel("favorite", rotation=0, ha="right", va="center", fontsize=12)
    strip.set_xlabel("Training episode (log scale)")

    fig.text(0.09, 0.935, "What the agent guesses vs the truth, as it learns",
             fontsize=21, fontweight="bold", color=INK)
    fig.text(0.97, 0.94, f"Seed {seed} · {tr['spec']}", fontsize=12, color=INK2, ha="right")
    clock = fig.text(0.09, 0.875, "", fontsize=15, color=INK)
    phase = fig.text(0.09, 0.83, "", fontsize=14, color=INK2)
    notes = []

    lo = min(int(np.searchsorted(ep, x0)), len(ep) - 1)
    n_anim = int(an["seconds"] * an["fps"])
    # even steps in log time; repeated indices are kept so early frames linger (the GIF writer
    # merges identical consecutive frames into one longer frame)
    idx = np.round(np.geomspace(lo + 1, len(ep), n_anim)).astype(int)
    hold = int(an.get("hold_seconds", 3) * an["fps"])
    frames = list(idx) + [len(ep)] * hold

    def draw(k):
        e = ep[k - 1]
        for ln, i in lines:
            ln.set_data(ep[:k], d["q_arms_bps"][:k, i])
        fav.set_data(ep[:k], d["greedy_q_bps"][:k])
        cover.set_x(e)
        eps = max(np.exp(-beta * e), floor)
        clock.set_text(f"Episode {int(e):>12,}   ·   exploring {eps:.0%} of the time")
        phase.set_text(_phase(eps, floor))
        if k == len(ep) and not notes:
            vb, vf = d["visits_arms"][ib], d["visits_arms"][ifn]
            yb = d["q_arms_bps"][-1, ib]
            if final == best:
                notes.append(ax.annotate(
                    f"True best = final pick: tried {int(vb):,} times\nguess = truth ({d['true_arms_bps'][ib]:.0f})",
                    xy=(ep[-1], yb), xytext=(1.0e6, top + 60), fontsize=13, color=INK,
                    arrowprops=dict(arrowstyle="->", color=INK, lw=1)))
            else:
                notes.append(ax.annotate(
                    f"True best: tried {int(vb):,} times\nguess {yb:.0f} vs truth {d['true_arms_bps'][ib]:.0f}",
                    xy=(ep[-1], yb), xytext=(2.2e6, yb - 105), fontsize=13, color=INK,
                    arrowprops=dict(arrowstyle="->", color=INK, lw=1)))
            if other is not None:
                io = arms.index(other)
                held_for = int((ends - ce)[ca == other].sum())
                notes.append(ax.annotate(
                    f"Earlier favorite: held {held_for / 1e6:.1f}M episodes, then overtaken\n"
                    f"guess {d['q_arms_bps'][-1, io]:.0f} vs truth {d['true_arms_bps'][io]:.0f}",
                    xy=(ep[-1], d["q_arms_bps"][-1, io]), xytext=(9e5, top - 175), fontsize=13,
                    color=INK, arrowprops=dict(arrowstyle="->", color=INK, lw=1)))
            if final != best:
                notes.append(ax.annotate(
                    f"Final pick: tried {int(vf):,} times\nguess = truth ({d['true_arms_bps'][ifn]:.0f})",
                    xy=(ep[-1], d["q_arms_bps"][-1, ifn]), xytext=(1.0e6, top + 60), fontsize=13,
                    color=INK, arrowprops=dict(arrowstyle="->", color=INK, lw=1)))
        return []

    out = Path(results_dir) / "figures" / f"belief_trace_seed{seed}.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, draw, frames=frames, blit=False).save(out, writer=PillowWriter(fps=an["fps"]))
    plt.close(fig)
    plt.rcParams.update(plt.rcParamsDefault)
    _style()
    return out
