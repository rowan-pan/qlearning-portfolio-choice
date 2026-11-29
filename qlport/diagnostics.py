"""Calibration and pre-decision diagnostics -> results/tables/.

Run:  python -m qlport.diagnostics
Uses mu/Sigma (benchmark side). Never imported by qlearning.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from qlport.actions import simplex_grid
from qlport.benchmarks import active_assets_by_gamma, mv_objective, solve_mv
from qlport.calibrate import (condition_number, correlation_matrix, estimate_moments,
                              resolve_window, summary_table)

TOP_RANKS = (2, 5, 10, 20)
WITHIN_BPS = (5, 10, 25)


def grid_gap_table(mu, sigma, tickers, gammas, steps: dict, K: int, annualization: int = 252):
    """Per (gamma, grid): discretization gap, gaps from the best grid portfolio to lower
    ranks, how many portfolios are near the best, and the visits needed to separate #1
    from #2 at 2 SE with K-day episodes. Gaps are in bps/yr of certainty equivalent."""
    bps = annualization * 1e4
    rows = []
    for gamma in gammas:
        v_star = mv_objective(solve_mv(mu, sigma, gamma), mu, sigma, gamma)
        for name, step in steps.items():
            grid = simplex_grid(len(mu), step)
            v = mv_objective(grid, mu, sigma, gamma)
            order = np.argsort(-v)
            best = grid[order[0]]
            row = {"gamma": gamma, "grid": name, "step": step, "n_actions": len(grid),
                   "disc_gap_bps": (v_star - v[order[0]]) * bps}
            for k in TOP_RANKS:
                row[f"gap_to_rank{k}_bps"] = (v[order[0]] - v[order[k - 1]]) * bps
            for x in WITHIN_BPS:
                row[f"n_within_{x}bps"] = int(np.sum(v[order[0]] - v <= x / bps))
            delta = v[order[0]] - v[order[1]]
            noise = np.sqrt(best @ sigma @ best) / np.sqrt(K)
            row["visits_split_1v2"] = 2 * (2 * noise / delta) ** 2 if delta > 0 else np.inf
            row.update({f"best_{t}": w for t, w in zip(tickers, best)})
            rows.append(row)
    return pd.DataFrame(rows)


def diagnostics_tables(returns: pd.DataFrame, cfg: dict) -> tuple[dict, dict]:
    """Returns ({name: DataFrame}, meta). Pure: no file I/O."""
    ann = cfg["calibration"]["annualization"]
    inv = cfg["investor"]
    tables, meta = {}, {"windows": {}}
    for wname in cfg["calibration"]["windows"]:
        start, end = resolve_window(cfg, wname, returns)
        m = estimate_moments(returns, start, end)
        tables[f"summary_{wname}"] = summary_table(returns.loc[start:end], ann)
        tables[f"active_assets_{wname}"] = active_assets_by_gamma(
            m.mu, m.sigma, inv["gamma_diagnostic"], list(m.tickers))
        meta["windows"][wname] = {"start": m.start, "end": m.end, "n_obs": m.n_obs,
                                  "cond_sigma": condition_number(m.sigma)}
    base = cfg["calibration"]["baseline_window"]
    m = estimate_moments(returns, *resolve_window(cfg, base, returns))
    tables[f"correlation_{base}"] = correlation_matrix(returns.loc[m.start:m.end])
    gammas = sorted({inv["gamma"], *inv["gamma_robustness"]})
    tables[f"grid_gaps_{base}"] = grid_gap_table(m.mu, m.sigma, m.tickers, gammas,
                                                 cfg["actions"]["steps"], cfg["agent"]["K"], ann)
    return tables, meta


def write_tables(tables: dict, meta: dict, out_dir) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", float_format="%.6g")
    (out / "calibration_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def main(config_path: str = "config.yaml") -> None:
    from qlport.config import load_config
    from qlport.data import build_returns
    cfg = load_config(config_path)
    returns, report = build_returns(cfg)
    tables, meta = diagnostics_tables(returns, cfg)
    meta["data_report"] = report
    out_dir = Path(cfg["output"]["results_dir"]) / "tables"
    write_tables(tables, meta, out_dir)
    print(f"wrote {len(tables)} tables + calibration_meta.json to {out_dir}/")


if __name__ == "__main__":
    main()
