"""Estimate the ground-truth moments (mu, Sigma) and calibration diagnostics."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Moments:
    mu: np.ndarray          # daily mean excess returns, shape (n,)
    sigma: np.ndarray       # daily covariance, shape (n, n)
    tickers: tuple
    start: str
    end: str
    n_obs: int


def resolve_window(cfg: dict, name: str, returns: pd.DataFrame) -> tuple[str, str]:
    """Named window from config -> (start, end) strings; data_start/data_end map to the sample."""
    start, end = cfg["calibration"]["windows"][name]
    fmt = lambda ts: ts.strftime("%Y-%m-%d")
    start = fmt(returns.index.min()) if start == "data_start" else start
    end = fmt(returns.index.max()) if end == "data_end" else end
    return start, end


def estimate_moments(returns: pd.DataFrame, start: str | None = None,
                     end: str | None = None) -> Moments:
    r = returns.loc[start:end]
    if r.isna().any().any():
        raise ValueError("returns contain NaN")
    return Moments(mu=r.mean().to_numpy(), sigma=r.cov(ddof=1).to_numpy(),
                   tickers=tuple(r.columns), start=r.index.min().strftime("%Y-%m-%d"),
                   end=r.index.max().strftime("%Y-%m-%d"), n_obs=len(r))


def summary_table(returns: pd.DataFrame, annualization: int = 252) -> pd.DataFrame:
    mean = returns.mean() * annualization
    vol = returns.std(ddof=1) * np.sqrt(annualization)
    return pd.DataFrame({"ann_mean": mean, "ann_vol": vol, "sharpe": mean / vol,
                         "skew": returns.skew(), "excess_kurt": returns.kurt()})


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    return returns.corr()


def condition_number(sigma: np.ndarray) -> float:
    return float(np.linalg.cond(sigma))
