import numpy as np
import pandas as pd
import pytest

from qlport.calibrate import (condition_number, estimate_moments, resolve_window,
                              summary_table)


def _returns(n=500, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=n)
    return pd.DataFrame(rng.normal(0.0004, 0.01, (n, 3)), index=idx, columns=["A", "B", "C"])


def test_moments_match_numpy():
    r = _returns()
    m = estimate_moments(r)
    assert np.allclose(m.mu, r.values.mean(0))
    assert np.allclose(m.sigma, np.cov(r.values.T, ddof=1))
    assert m.n_obs == len(r) and m.tickers == ("A", "B", "C")


def test_window_slicing():
    r = _returns()
    m = estimate_moments(r, "2010-03-01", "2010-06-30")
    assert m.start >= "2010-03-01" and m.end <= "2010-06-30"
    assert m.n_obs == len(r.loc["2010-03-01":"2010-06-30"])


def test_resolve_window_placeholders():
    r = _returns()
    cfg = {"calibration": {"windows": {"full": ["data_start", "data_end"],
                                       "late": ["2010-06-01", "data_end"]}}}
    assert resolve_window(cfg, "full", r) == (r.index.min().strftime("%Y-%m-%d"),
                                              r.index.max().strftime("%Y-%m-%d"))
    assert resolve_window(cfg, "late", r)[0] == "2010-06-01"


def test_summary_annualization():
    r = _returns()
    s = summary_table(r, 252)
    assert np.isclose(s.loc["A", "ann_mean"], r["A"].mean() * 252)
    assert np.isclose(s.loc["A", "ann_vol"], r["A"].std() * np.sqrt(252))


def test_condition_number_identity():
    assert condition_number(np.eye(4)) == pytest.approx(1.0)


def test_nan_rejected():
    r = _returns()
    r.iloc[3, 0] = np.nan
    with pytest.raises(ValueError):
        estimate_moments(r)
