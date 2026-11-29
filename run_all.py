"""Reproduce every output in results/ from config.yaml.

    python run_all.py               # diagnostics -> train all runs -> tables -> figures -> SUMMARY.md
    python run_all.py --reuse-runs  # reuse results/runs/*.npz (regenerate tables/figures only)
"""
import argparse

import pandas as pd

from qlport import diagnostics, plots, report
from qlport.animate import make_belief_gif, make_favorite_gif
from qlport.config import load_config, validate_config
from qlport.data import build_returns
from qlport.experiments import run_matrix, trace_beliefs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--reuse-runs", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    validate_config(cfg, require_complete=True)
    results = cfg["output"]["results_dir"]

    print("1/4 diagnostics", flush=True)
    diagnostics.main(args.config)
    returns, _ = build_returns(cfg)
    print("2/4 training + evaluation", flush=True)
    run_matrix(cfg, returns, results, reuse=args.reuse_runs, log=lambda s: print(s, flush=True))
    trace_beliefs(cfg, returns, results, reuse=args.reuse_runs, log=lambda s: print(s, flush=True))
    print("3/4 figures", flush=True)
    print(plots.make_all(cfg, returns, results))
    runs = pd.read_csv(f"{results}/tables/runs_summary.csv")
    for gif in make_belief_gif(cfg, results, runs) + make_favorite_gif(cfg, results, returns, runs):
        print("animation ->", gif)
    print("4/4 summary ->", report.write_summary(cfg, results))


if __name__ == "__main__":
    main()
