"""Run matrix: train each (spec, seed), evaluate, and write results/runs + results/tables.

Run:  python -m qlport.experiments [--reuse-runs]
The agent (qlearning.train) only ever receives the grid and a reward closure; mu/Sigma
are used here on the evaluation side.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from math import log
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from qlport.actions import simplex_grid
from qlport.benchmarks import mv_objective, solve_mv
from qlport.calibrate import estimate_moments, resolve_window
from qlport.environment import GaussianEnv, make_reward_fn
from qlport.evaluate import (action_rank, cumulative_regret, econ_convergence, epsilon_schedule,
                             exact_performance, expected_reward_curve, menu_average_bps,
                             moving_average_at, simulated_performance, thin_points, to_bps_yr,
                             weight_distances)
from qlport.qlearning import AgentConfig, train


def agent_config(cfg: dict) -> AgentConfig:
    a = cfg["agent"]
    n = int(a["n_episodes"])
    beta = log(a["eps0"] / a["eps_floor"]) / (a["eps_floor_at_fraction"] * n)
    window = max(1, int(round(cfg["convergence"]["greedy_unchanged_fraction"] * n)))
    return AgentConfig(n_episodes=n, beta=beta, tie_break=a["tie_break"], eps0=a["eps0"],
                       eps_floor=a["eps_floor"], q_init=a["q_init"], discount=a["discount"],
                       conv_window=window, stop_at_convergence=a["stop_at_convergence"])


def spec_moments(spec: dict, cfg: dict, returns: pd.DataFrame):
    return estimate_moments(returns, *resolve_window(cfg, spec["window"], returns))


def spec_benchmarks(spec: dict, cfg: dict, mu, sigma) -> dict:
    gamma = float(spec["gamma"])
    grid = simplex_grid(len(mu), cfg["actions"]["steps"][spec["grid"]])
    values = mv_objective(grid, mu, sigma, gamma)
    best = int(np.argmax(values))
    w_star = solve_mv(mu, sigma, gamma, cfg["investor"]["lower_bound"], cfg["investor"]["upper_bound"])
    return {"gamma": gamma, "grid": grid, "values": values, "best": best, "w_star": w_star,
            "v_star": mv_objective(w_star, mu, sigma, gamma)}


def run_file(runs_dir, spec_name: str, seed: int) -> Path:
    return Path(runs_dir) / f"{spec_name}_seed{seed}.npz"


def _train_spec(spec: dict, seed: int, cfg: dict, mu, sigma, snapshot_every: int = 0):
    """Benchmarks + one training run. The agent gets only the grid and a reward closure."""
    b = spec_benchmarks(spec, cfg, mu, sigma)
    acfg = replace(agent_config(cfg), snapshot_every=snapshot_every)
    env_ss, agent_ss = np.random.SeedSequence(seed).spawn(2)
    reward_fn = make_reward_fn(GaussianEnv(mu, sigma), b["gamma"], cfg["agent"]["K"],
                               np.random.default_rng(env_ss), ddof=cfg["agent"]["variance_ddof"])
    res = train(b["grid"], reward_fn, acfg, np.random.default_rng(agent_ss))
    return b, acfg, res


def run_one(job: tuple) -> dict:
    """Train one (spec, seed) and evaluate it. Top-level so worker processes can import it."""
    spec, seed, cfg, mu, sigma, tickers, runs_dir = job
    t0 = time.time()
    ann = cfg["calibration"]["annualization"]
    b, acfg, res = _train_spec(spec, seed, cfg, mu, sigma)
    grid, values, best = b["grid"], b["values"], b["best"]
    train_s = time.time() - t0

    gaps_daily = values[best] - values
    gaps_bps = to_bps_yr(gaps_daily, ann)
    final = int(res.greedy_history[-1])
    thr_daily = cfg["convergence"]["economic_threshold_bps_yr"] / (ann * 1e4)
    econ = econ_convergence(res.greedy_history, gaps_daily, thr_daily)
    pts = thin_points(len(res.chosen), cfg["evaluation"]["thin_every"])
    eps = np.maximum(acfg.eps0 * np.exp(-acfg.beta * pts), acfg.eps_floor)
    K = cfg["agent"]["K"]

    summary = {
        "spec": spec["name"], "seed": seed, "grid": spec["grid"],
        "step": cfg["actions"]["steps"][spec["grid"]], "gamma": b["gamma"], "window": spec["window"],
        "n_actions": len(grid), "n_episodes": acfg.n_episodes, "final_action": final,
        "final_rank": action_rank(values, final),
        "learned_ce_bps": float(to_bps_yr(values[final], ann)),
        "best_grid_ce_bps": float(to_bps_yr(values[best], ann)),
        "cont_ce_bps": float(to_bps_yr(b["v_star"], ann)),
        "disc_gap_bps": float(to_bps_yr(b["v_star"] - values[best], ann)),
        "learning_gap_bps": float(gaps_bps[final]),
        "within_threshold": bool(gaps_bps[final] <= cfg["convergence"]["economic_threshold_bps_yr"]),
        "stat_conv_episode": None if res.converged_at is None else int(res.converged_at + 1),
        "econ_conv_episode": None if econ is None else int(econ + 1),
        "econ_conv_obs": None if econ is None else int((econ + 1) * K),
        "total_regret_bps": float(cumulative_regret(res.chosen, gaps_bps, pts)[-1]),
        "n_greedy_changes": int(np.count_nonzero(np.diff(res.greedy_history))),
        "visits_best": int(res.visits[best]), "visits_final": int(res.visits[final]),
        "share_episodes_best": float(res.visits[best] / acfg.n_episodes),
        "l1_to_wstar": weight_distances(grid[final], b["w_star"])["l1"],
        "l2_to_wstar": weight_distances(grid[final], b["w_star"])["l2"],
        "l1_to_best_grid": weight_distances(grid[final], grid[best])["l1"],
        "train_seconds": round(train_s, 1),
        **{f"w_{t}": float(w) for t, w in zip(tickers, grid[final])},
    }
    np.savez_compressed(
        run_file(runs_dir, spec["name"], seed),
        episode=pts + 1, eps=eps,
        greedy_gap_bps=gaps_bps[res.greedy_history[pts]],
        cum_regret_bps=cumulative_regret(res.chosen, gaps_bps, pts),
        ma_reward_bps=to_bps_yr(moving_average_at(res.rewards, cfg["evaluation"]["ma_window"], pts), ann),
        q=res.q.astype(np.float32), visits=res.visits.astype(np.int32),
        summary=json.dumps(summary))
    return summary


def load_summary(path) -> dict:
    with np.load(path) as z:
        return json.loads(str(z["summary"]))


def build_jobs(cfg: dict, returns: pd.DataFrame, runs_dir) -> list:
    jobs = []
    for spec in cfg["experiments"]["run_matrix"]:
        m = spec_moments(spec, cfg, returns)
        for seed in cfg["seeds"]["train"]:
            jobs.append((spec, int(seed), cfg, m.mu, m.sigma, m.tickers, str(runs_dir)))
    # biggest grids first, for load balancing across workers
    jobs.sort(key=lambda j: -cfg["actions"]["steps"][j[0]["grid"]] ** -1)
    return jobs


def evaluate_specs(cfg: dict, returns: pd.DataFrame, runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fresh-sample + exact performance of benchmark and learned portfolios, per spec."""
    ann = cfg["calibration"]["annualization"]
    perf_rows, weight_rows = [], []
    for spec in cfg["experiments"]["run_matrix"]:
        m = spec_moments(spec, cfg, returns)
        b = spec_benchmarks(spec, cfg, m.mu, m.sigma)
        r = runs[runs["spec"] == spec["name"]].sort_values("seed")
        wcols = [f"w_{t}" for t in m.tickers]
        learned = r[wcols].to_numpy()
        ports = {"continuous": b["w_star"], "best_grid": b["grid"][b["best"]],
                 "equal_weight": np.full(len(m.mu), 1 / len(m.mu)),
                 "learned_mean": learned.mean(0),
                 **{f"learned_seed{s}": w for s, w in zip(r["seed"], learned)}}
        names, W = list(ports), np.array(list(ports.values()))
        sample = GaussianEnv(m.mu, m.sigma).sample_returns(
            cfg["evaluation"]["n_eval_days"], np.random.default_rng(cfg["seeds"]["eval_master"]))
        sim = simulated_performance(W, sample, b["gamma"], ann)
        diff = sample @ (W[1] - W).T                                  # paired vs best grid
        sim["sim_gap_vs_best_grid_bps"] = sim.loc[1, "sim_obj_bps"] - sim["sim_obj_bps"]
        sim["sim_gap_se_bps"] = to_bps_yr(diff.std(0, ddof=1) / np.sqrt(len(sample)), ann)
        for i, name in enumerate(names):
            ex = exact_performance(W[i], m.mu, m.sigma, b["gamma"], ann)
            perf_rows.append({"spec": spec["name"], "portfolio": name, **ex,
                              "gap_vs_best_grid_bps": float(to_bps_yr(b["values"][b["best"]], ann) - ex["ce_bps"]),
                              **sim.iloc[i].to_dict()})
            if not name.startswith("learned_seed"):
                weight_rows.append({"spec": spec["name"], "portfolio": name,
                                    **dict(zip(m.tickers, W[i]))})
    return pd.DataFrame(perf_rows), pd.DataFrame(weight_rows)


def lockin_table(cfg: dict, returns: pd.DataFrame, runs: pd.DataFrame, runs_dir) -> pd.DataFrame:
    """Post-hoc diagnostic (not part of the frozen convergence rule): why seeds miss.

    For each run, the Q-value error on the true best grid portfolio and on the final pick
    (bps/yr), their visit counts, how many portfolios beat the final pick, and the share of
    checkpoints in the last 10% of training at which the greedy pick was within threshold.
    """
    ann = cfg["calibration"]["annualization"]
    thr = cfg["convergence"]["economic_threshold_bps_yr"]
    rows = []
    for spec in cfg["experiments"]["run_matrix"]:
        m = spec_moments(spec, cfg, returns)
        b = spec_benchmarks(spec, cfg, m.mu, m.sigma)
        v, ib = b["values"], b["best"]
        for _, r in runs[runs["spec"] == spec["name"]].sort_values("seed").iterrows():
            with np.load(run_file(runs_dir, spec["name"], int(r["seed"]))) as z:
                q, n, ep, gap = z["q"].astype(float), z["visits"], z["episode"], z["greedy_gap_bps"]
            fa = int(r["final_action"])
            late = gap[ep > 0.9 * ep.max()]
            rows.append({
                "spec": spec["name"], "seed": int(r["seed"]), "final_rank": int(r["final_rank"]),
                "found_best": fa == ib,
                "visits_best": int(n[ib]), "visits_final": int(n[fa]), "visits_min": int(n.min()),
                "q_err_best_bps": float(to_bps_yr(q[ib] - v[ib], ann)),
                "q_err_final_bps": float(to_bps_yr(q[fa] - v[fa], ann)),
                "n_better_than_final": int((v > v[fa]).sum()),
                "share_last10pct_within": float((late <= thr).mean()),
            })
    return pd.DataFrame(rows)


def formula_check(cfg: dict, returns: pd.DataFrame, runs: pd.DataFrame, runs_dir, tables_dir=None) -> dict | None:
    """Realized moving-average reward vs the epsilon-greedy formula, from saved runs (no retraining).

    E[r_t] = (1 - eps_t) * score(favorite) + eps_t * menu average, smoothed with the same
    moving_average_at window as ma_reward_bps; seeds aggregated with the mean (the formula is linear).
    Writes tables/formula_check.json when tables_dir is given.
    """
    fc = cfg["evaluation"].get("formula_check")
    if not fc:
        return None
    spec = next((s for s in cfg["experiments"]["run_matrix"] if s["name"] == fc["spec"]), None)
    if spec is None:
        return None
    seeds = [s for s in cfg["seeds"]["train"] if run_file(runs_dir, spec["name"], s).exists()]
    if not seeds:
        return None
    m = spec_moments(spec, cfg, returns)
    b = spec_benchmarks(spec, cfg, m.mu, m.sigma)
    ann, window = cfg["calibration"]["annualization"], cfg["evaluation"]["ma_window"]
    ac = agent_config(cfg)
    eps = epsilon_schedule(ac.n_episodes, ac.eps0, ac.beta, ac.eps_floor)
    menu = menu_average_bps(b["values"], ann)
    best = float(to_bps_yr(b["values"][b["best"]], ann))
    fav, formula, realized = [], [], []
    for s in seeds:
        with np.load(run_file(runs_dir, spec["name"], s)) as z:
            pts = z["episode"] - 1
            score = best - z["greedy_gap_bps"]
            realized.append(z["ma_reward_bps"])
        fav.append(score)
        formula.append(expected_reward_curve(pts, score, eps, menu, window))
    fav, formula, realized = np.array(fav), np.array(formula), np.array(realized)   # (n_seeds, n_points)
    realized_min, realized_max = realized.min(0), realized.max(0)
    fav, formula, realized = fav.mean(0), formula.mean(0), realized.mean(0)
    ep = pts + 1
    after = ep >= fc["gap_from_episode"]
    gap = realized - formula
    out = {"spec": spec["name"], "n_seeds": len(seeds), "menu_average_bps": menu, "best_menu_bps": best,
           "gap_from_episode": int(fc["gap_from_episode"]),
           "max_abs_gap_bps": float(np.abs(gap[after]).max()), "mean_abs_gap_bps": float(np.abs(gap[after]).mean()),
           "mean_signed_gap_bps": float(gap[after].mean())}
    if tables_dir is not None:
        Path(tables_dir).mkdir(parents=True, exist_ok=True)
        (Path(tables_dir) / "formula_check.json").write_text(json.dumps(out, indent=2))
    out.update({"episode": ep, "favorite_mean": fav, "formula_mean": formula, "realized_mean": realized,
                "realized_min": realized_min, "realized_max": realized_max})
    return out


def weight_differences(weights: pd.DataFrame, tickers) -> pd.DataFrame:
    """Per spec and asset: benchmark and learned weights, absolute differences, plus L1/L2 rows.

    The learned weight is the mean of the seeds' final greedy portfolios. Under the greedy
    evaluation policy this equals the steady-state average weight w_bar of each seed, averaged.
    """
    rows = []
    for spec, g in weights.groupby("spec", sort=False):
        w = g.set_index("portfolio")[list(tickers)].astype(float)
        lm, wc, wg = w.loc["learned_mean"], w.loc["continuous"], w.loc["best_grid"]
        for t in tickers:
            rows.append({"spec": spec, "asset": t, "continuous": wc[t], "best_grid": wg[t],
                         "learned_mean": lm[t], "abs_diff_vs_continuous": abs(lm[t] - wc[t]),
                         "abs_diff_vs_best_grid": abs(lm[t] - wg[t])})
        for name, f in (("L1 distance", lambda d: d.abs().sum()),
                        ("L2 distance", lambda d: float(np.sqrt((d ** 2).sum())))):
            rows.append({"spec": spec, "asset": name, "abs_diff_vs_continuous": f(lm - wc),
                         "abs_diff_vs_best_grid": f(lm - wg)})
    return pd.DataFrame(rows)


def spec_summary(runs: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    order = [s["name"] for s in cfg["experiments"]["run_matrix"]]
    g = runs.groupby("spec")
    out = pd.DataFrame({
        "grid": g["grid"].first(), "gamma": g["gamma"].first(), "window": g["window"].first(),
        "n_actions": g["n_actions"].first(), "n_seeds": g["seed"].count(),
        "disc_gap_bps": g["disc_gap_bps"].first(),
        "learning_gap_median_bps": g["learning_gap_bps"].median(),
        "learning_gap_min_bps": g["learning_gap_bps"].min(),
        "learning_gap_max_bps": g["learning_gap_bps"].max(),
        "share_found_best": g["final_rank"].apply(lambda x: float((x == 1).mean())),
        "share_within_threshold": g["within_threshold"].mean(),
        "n_stat_converged": g["stat_conv_episode"].count(),
        "n_econ_converged": g["econ_conv_episode"].count(),
        "econ_conv_episode_median": g["econ_conv_episode"].median(),
        "final_rank_median": g["final_rank"].median(),
        "l1_to_wstar_mean": g["l1_to_wstar"].mean(),
        "total_regret_median_bps": g["total_regret_bps"].median(),
        "mean_regret_per_episode_bps": (runs["total_regret_bps"] / runs["n_episodes"]).groupby(runs["spec"]).median(),
        "train_minutes_median": g["train_seconds"].median() / 60,
    })
    return out.loc[[s for s in order if s in out.index]]


def trace_file(runs_dir, spec_name: str, seed: int) -> Path:
    return Path(runs_dir) / f"trace_{spec_name}_seed{seed}.npz"


def trace_one(job: tuple) -> str:
    """Re-run one (spec, seed) with Q snapshots every `thin_every` episodes and save the
    agent's estimates for a few portfolios next to their true values. Same seed -> same run."""
    spec, seed, cfg, mu, sigma, runs_dir = job
    ann = cfg["calibration"]["annualization"]
    every = cfg["evaluation"]["thin_every"]
    b, acfg, res = _train_spec(spec, seed, cfg, mu, sigma, snapshot_every=every)
    final, v = int(res.greedy_history[-1]), b["values"]
    saved = run_file(runs_dir, spec["name"], seed)
    if saved.exists() and load_summary(saved)["final_action"] != final:
        raise RuntimeError(f"trace of {spec['name']} seed {seed} does not reproduce the saved run")
    k = int(cfg["evaluation"]["belief_trace"]["n_top"])
    arms = list(np.argsort(-v)[:k])
    arms += [final] if final not in arms else []
    snaps = res.q_snapshots
    greedy_idx = res.greedy_history[np.arange(1, len(snaps) + 1) * every - 1]
    np.savez_compressed(
        trace_file(runs_dir, spec["name"], seed),
        episode=np.arange(1, len(snaps) + 1) * every,
        arms=np.array(arms), q_arms_bps=to_bps_yr(snaps[:, arms].astype(float), ann),
        true_arms_bps=to_bps_yr(v[arms], ann),
        visits_arms=res.visits[arms],
        greedy_q_bps=to_bps_yr(snaps[np.arange(len(snaps)), greedy_idx].astype(float), ann),
        greedy_true_bps=to_bps_yr(v[greedy_idx], ann),
        best=b["best"], final=final, cont_bps=to_bps_yr(b["v_star"], ann),
        # every change of favorite: favorite after episode change_ep[i] (1-based) is change_arm[i]
        change_ep=np.concatenate([[1], np.flatnonzero(np.diff(res.greedy_history)) + 2]),
        change_arm=res.greedy_history[np.concatenate([[0], np.flatnonzero(np.diff(res.greedy_history)) + 1])],
        n_episodes=len(res.greedy_history))
    return f"{spec['name']} seed {seed}"


def _trace_current(path: Path) -> bool:
    """Reusable only if the trace exists and has the current fields."""
    if not path.exists():
        return False
    with np.load(path) as z:
        return "change_ep" in z.files


def trace_beliefs(cfg: dict, returns: pd.DataFrame, results_dir, reuse: bool = False, log=print) -> None:
    tr = cfg["evaluation"].get("belief_trace")
    if not tr:
        return
    runs_dir = Path(results_dir) / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    spec = next(s for s in cfg["experiments"]["run_matrix"] if s["name"] == tr["spec"])
    m = spec_moments(spec, cfg, returns)
    jobs = [(spec, int(sd), cfg, m.mu, m.sigma, str(runs_dir)) for sd in tr["seeds"]
            if not (reuse and _trace_current(trace_file(runs_dir, spec["name"], int(sd))))]
    log(f"belief traces: {len(tr['seeds']) - len(jobs)} reused, {len(jobs)} to run")
    if len(jobs) > 1 and int(cfg["experiments"].get("n_workers", 1)) > 1:
        with get_context("spawn").Pool(min(len(jobs), int(cfg["experiments"]["n_workers"]))) as pool:
            for name in pool.imap_unordered(trace_one, jobs):
                log(f"traced {name}")
    else:
        for j in jobs:
            log(f"traced {trace_one(j)}")


def run_matrix(cfg: dict, returns: pd.DataFrame, results_dir, reuse: bool = False, log=print):
    results_dir = Path(results_dir)
    runs_dir, tables_dir = results_dir / "runs", results_dir / "tables"
    runs_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(cfg, returns, runs_dir)
    summaries, pending = [], []
    for j in jobs:
        f = run_file(runs_dir, j[0]["name"], j[1])
        (summaries.append(load_summary(f)) if reuse and f.exists() else pending.append(j))
    log(f"{len(jobs)} runs: {len(jobs) - len(pending)} reused, {len(pending)} to train")
    t0 = time.time()
    n_workers = int(cfg["experiments"].get("n_workers", 1))
    if n_workers > 1 and len(pending) > 1:
        with get_context("spawn").Pool(n_workers) as pool:
            for i, s in enumerate(pool.imap_unordered(run_one, pending), 1):
                summaries.append(s)
                log(f"[{i}/{len(pending)}] {s['spec']} seed {s['seed']}: rank {s['final_rank']}, "
                    f"learning gap {s['learning_gap_bps']:.1f} bps/yr, {s['train_seconds'] / 60:.1f} min "
                    f"(elapsed {(time.time() - t0) / 60:.0f} min)")
    else:
        for i, j in enumerate(pending, 1):
            summaries.append(run_one(j))
            log(f"[{i}/{len(pending)}] {j[0]['name']} seed {j[1]}")

    order = {s["name"]: i for i, s in enumerate(cfg["experiments"]["run_matrix"])}
    runs = pd.DataFrame(summaries)
    runs = runs.assign(_o=runs["spec"].map(order)).sort_values(["_o", "seed"]).drop(columns="_o")
    perf, weights = evaluate_specs(cfg, returns, runs)
    runs.to_csv(tables_dir / "runs_summary.csv", index=False, float_format="%.6g")
    spec_summary(runs, cfg).to_csv(tables_dir / "spec_summary.csv", float_format="%.6g")
    perf.to_csv(tables_dir / "performance.csv", index=False, float_format="%.6g")
    weights.to_csv(tables_dir / "weights.csv", index=False, float_format="%.6g")
    tickers = [c for c in weights.columns if c not in ("spec", "portfolio")]
    weight_differences(weights, tickers).to_csv(tables_dir / "weight_differences.csv", index=False,
                                                float_format="%.6g")
    lockin_table(cfg, returns, runs, runs_dir).to_csv(tables_dir / "lockin.csv", index=False,
                                                       float_format="%.6g")
    return runs


def main(argv=None) -> None:
    from qlport.config import load_config, validate_config
    from qlport.data import build_returns
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--reuse-runs", action="store_true", help="skip runs already in results/runs")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    validate_config(cfg, require_complete=True)
    returns, _ = build_returns(cfg)
    run_matrix(cfg, returns, cfg["output"]["results_dir"], reuse=args.reuse_runs,
               log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
