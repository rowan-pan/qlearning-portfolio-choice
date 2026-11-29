import json

import numpy as np
import pandas as pd

from qlport.diagnostics import diagnostics_tables, grid_gap_table, write_tables
from tests._fixtures import random_moments

TICKERS = [f"a{i}" for i in range(9)]
CFG = {
    "calibration": {"annualization": 252, "baseline_window": "full",
                    "windows": {"full": ["data_start", "data_end"],
                                "late": ["2012-01-01", "data_end"]}},
    "investor": {"gamma": 5, "gamma_robustness": [2, 10], "gamma_diagnostic": [2, 5, 10]},
    "actions": {"steps": {"prototype": 0.25, "baseline": 0.20}},
    "agent": {"K": 20},
}


def _returns(n=800):
    mu, sigma = random_moments(0)
    r = np.random.default_rng(0).multivariate_normal(mu, sigma, n)
    return pd.DataFrame(r, index=pd.bdate_range("2010-01-01", periods=n), columns=TICKERS)


def test_grid_gap_table_sane():
    mu, sigma = random_moments(0)
    t = grid_gap_table(mu, sigma, TICKERS, [5], {"baseline": 0.20}, K=20)
    row = t.iloc[0]
    assert row["disc_gap_bps"] >= -1e-6
    gaps = [row[f"gap_to_rank{k}_bps"] for k in (2, 5, 10, 20)]
    assert all(a <= b for a, b in zip(gaps, gaps[1:]))          # monotone in rank
    assert row["n_within_5bps"] <= row["n_within_10bps"] <= row["n_within_25bps"]
    assert np.isclose(sum(row[f"best_{x}"] for x in TICKERS), 1.0)


def test_tables_written(tmp_path):
    tables, meta = diagnostics_tables(_returns(), CFG)
    assert {"summary_full", "summary_late", "active_assets_full", "correlation_full",
            "grid_gaps_full"} <= set(tables)
    write_tables(tables, meta, tmp_path)
    assert (tmp_path / "grid_gaps_full.csv").exists()
    assert json.loads((tmp_path / "calibration_meta.json").read_text())["windows"]["full"]["n_obs"] == 800
