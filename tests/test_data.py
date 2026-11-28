"""Offline tests for qlport/data.py (synthetic inputs, no network)."""
import numpy as np
import pandas as pd

from qlport.data import (check_adjustment, excess_returns, load_snapshot, parse_french_daily,
                         save_snapshot, simple_returns)

DATES = pd.bdate_range("2020-01-01", periods=6)


def _prices():
    return pd.DataFrame({"A": [100, 101, 102, 101, 103, 104.0],
                         "B": [50, 50.5, np.nan, 51, 51.5, 52.0]}, index=DATES)


def test_simple_not_log_returns():
    p = _prices().drop(columns="B")
    r, _ = simple_returns(p)
    assert np.isclose(r["A"].iloc[0], 101 / 100 - 1)
    assert not np.isclose(r["A"].iloc[0], np.log(101 / 100))


def test_missing_date_dropped_before_differencing():
    r, n_dropped = simple_returns(_prices())
    assert n_dropped == 1
    assert DATES[2] not in r.index
    assert not r.isna().any().any()
    # Return on DATES[3] spans DATES[1] -> DATES[3] for both assets
    assert np.isclose(r.loc[DATES[3], "A"], 101 / 101 - 1)
    assert np.isclose(r.loc[DATES[3], "B"], 51 / 50.5 - 1)


def test_sample_starts_at_first_common_date():
    p = _prices()
    p.loc[DATES[0], "B"] = np.nan          # B starts late (like DBC)
    r, _ = simple_returns(p)
    assert r.index.min() > DATES[1]


def test_excess_returns_inner_join():
    r, _ = simple_returns(_prices())
    rf = pd.Series(0.0001, index=r.index[:-1])           # rf missing on the last date
    ex, n_dropped = excess_returns(r, rf)
    assert n_dropped == 1
    assert np.allclose(ex.values, r.iloc[:-1].values - 0.0001)


def test_parse_french_daily():
    text = ("This file was created by ...\n\n"
            ",Mkt-RF,SMB,HML,RF\n"
            "20251230,   0.10,  -0.20,   0.05,   0.017\n"
            "20251231,  -0.30,   0.10,   0.00,   0.018\n\n"
            "Copyright 2026 Eugene F. Fama and Kenneth R. French\n")
    rf = parse_french_daily(text)
    assert list(rf.index) == [pd.Timestamp("2025-12-30"), pd.Timestamp("2025-12-31")]
    assert np.allclose(rf.values, [0.00017, 0.00018])      # percent -> decimal


def test_check_adjustment_detects_total_return():
    raw = pd.DataFrame({"A": [100, 101, 100, 100.5]}, index=DATES[:4])
    div = pd.DataFrame({"A": [0, 0, 2.0, 0]}, index=DATES[:4])
    factor_r = raw["A"] / (raw["A"].shift(1) - div["A"]) - 1      # Yahoo/CRSP convention
    adj_good = pd.DataFrame({"A": 100 * (1 + factor_r.fillna(0)).cumprod()})
    good = check_adjustment(adj_good, raw, div).loc["A"]
    assert good["max_abs_err"] < 1e-12
    assert 0 < good["max_abs_diff_simple_tr"] < 0.002              # convention gap, small
    assert check_adjustment(raw, raw, div).loc["A", "max_abs_err"] > 0.01   # price-only fails


def test_snapshot_roundtrip(tmp_path):
    p = _prices()
    rf = pd.Series(0.0001, index=DATES, name="RF")
    save_snapshot(tmp_path, p, p, p * 0, rf, {"download_date": "2026-11-28"})
    p2, raw2, div2, rf2, meta = load_snapshot(tmp_path)
    pd.testing.assert_frame_equal(p, p2, check_freq=False, check_names=False)
    assert np.allclose(rf2.values, rf.values)
    assert meta["download_date"] == "2026-11-28"
