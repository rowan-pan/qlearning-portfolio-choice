"""Download, snapshot, and clean the nine ETF return series and the daily risk-free rate."""
from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

FRENCH_DAILY_URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
                    "F-F_Research_Data_Factors_daily_CSV.zip")

SNAPSHOT_FILES = {
    "prices": "prices_adjusted.csv",     # yfinance auto_adjust=True Close (used for returns)
    "raw_close": "prices_raw_close.csv",  # auto_adjust=False Close (split- but not dividend-adjusted)
    "dividends": "dividends.csv",
    "rf": "rf_daily.csv",                 # decimal daily risk-free rate
    "meta": "meta.json",
}


# ---------------------------------------------------------------- downloads (network)
def _yf_end(end: str) -> str:
    """yfinance's `end` is exclusive; shift by one day so `end` is included."""
    return (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def download_prices(tickers, start: str, end: str, auto_adjust: bool = True) -> pd.DataFrame:
    import yfinance as yf
    df = yf.download(list(tickers), start=start, end=_yf_end(end), auto_adjust=auto_adjust,
                     progress=False, actions=False)
    return df["Close"][list(tickers)].sort_index()


def download_raw_closes_and_dividends(tickers, start: str, end: str):
    """Unadjusted (split-adjusted only) closes and cash dividends, for verifying the adjustment."""
    import yfinance as yf
    df = yf.download(list(tickers), start=start, end=_yf_end(end), auto_adjust=False,
                     progress=False, actions=True)
    return df["Close"][list(tickers)].sort_index(), df["Dividends"][list(tickers)].sort_index().fillna(0.0)


def parse_french_daily(text: str) -> pd.Series:
    """Parse the Fama-French daily factors CSV text; return RF as a decimal daily rate."""
    rows = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5 and len(parts[0]) == 8 and parts[0].isdigit():
            rows.append((parts[0], float(parts[4])))
    if not rows:
        raise ValueError("no daily rows found in French file")
    s = pd.Series({pd.Timestamp(d): v / 100.0 for d, v in rows}, name="RF").sort_index()
    s.index.name = "Date"
    return s


def download_french_rf() -> pd.Series:
    with urllib.request.urlopen(FRENCH_DAILY_URL, timeout=60) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        text = zf.read(zf.namelist()[0]).decode("latin-1")
    return parse_french_daily(text)


# ---------------------------------------------------------------- snapshot
def save_snapshot(out_dir, prices, raw_close, dividends, rf, meta: dict) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prices.to_csv(out / SNAPSHOT_FILES["prices"])
    raw_close.to_csv(out / SNAPSHOT_FILES["raw_close"])
    dividends.to_csv(out / SNAPSHOT_FILES["dividends"])
    rf.to_frame("RF").to_csv(out / SNAPSHOT_FILES["rf"])
    (out / SNAPSHOT_FILES["meta"]).write_text(json.dumps(meta, indent=2) + "\n")


def load_snapshot(in_dir):
    d = Path(in_dir)
    read = lambda key: pd.read_csv(d / SNAPSHOT_FILES[key], index_col=0, parse_dates=True)
    prices, raw_close, dividends = read("prices"), read("raw_close"), read("dividends")
    rf = read("rf")["RF"]
    meta = json.loads((d / SNAPSHOT_FILES["meta"]).read_text())
    return prices, raw_close, dividends, rf, meta


def snapshot_exists(in_dir) -> bool:
    return all((Path(in_dir) / f).exists() for f in SNAPSHOT_FILES.values())


def download_snapshot(cfg: dict) -> None:
    """Download everything named in cfg['data'] and save it to the snapshot folder."""
    import yfinance as yf
    dc = cfg["data"]
    prices = download_prices(dc["tickers"], dc["start"], dc["end"], dc["auto_adjust"])
    raw_close, dividends = download_raw_closes_and_dividends(dc["tickers"], dc["start"], dc["end"])
    rf = download_french_rf()
    meta = {"download_date": date.today().isoformat(), "yfinance_version": yf.__version__,
            "auto_adjust": dc["auto_adjust"], "start": dc["start"], "end": dc["end"],
            "tickers": dc["tickers"], "rf_source": FRENCH_DAILY_URL,
            "rf_last_date": rf.index.max().strftime("%Y-%m-%d")}
    save_snapshot(dc["snapshot_dir"], prices, raw_close, dividends, rf, meta)


# ---------------------------------------------------------------- cleaning
def simple_returns(prices: pd.DataFrame, missing: str = "drop_any_date"):
    """Simple returns on dates where every ticker has a price.

    Dates missing any price are dropped *before* differencing, so every return spans
    the same interval for all assets. Returns (returns, n_dropped_dates).
    """
    if missing != "drop_any_date":
        raise ValueError(f"unknown missing-data rule: {missing}")
    first_common = prices.dropna().index.min()
    p = prices.loc[first_common:]
    complete = p.dropna()
    n_dropped = len(p) - len(complete)
    return complete.pct_change().iloc[1:], n_dropped


def excess_returns(returns: pd.DataFrame, rf: pd.Series):
    """returns - rf on dates present in both (inner join). Returns (excess, n_dropped_dates)."""
    common = returns.index.intersection(rf.index)
    n_dropped = len(returns) - len(common)
    return returns.loc[common].sub(rf.loc[common], axis=0), n_dropped


def check_adjustment(adj_prices: pd.DataFrame, raw_close: pd.DataFrame,
                     dividends: pd.DataFrame) -> pd.DataFrame:
    """Verify adjusted prices are dividend-reinvested total returns, on ex-dividend dates.

    max_abs_err: vs Yahoo/CRSP's multiplicative factor, P_t / (P_{t-1} - D_t) - 1.
        Should be ~0 (rounding only).
    max_abs_diff_simple_tr: vs (P_t + D_t) / P_{t-1} - 1. Differs by a few bps
        because the two formulas reinvest the dividend at different prices
        (a convention difference, not an error).
    """
    rows = []
    for t in adj_prices.columns:
        adj_r = adj_prices[t].pct_change()
        factor_r = raw_close[t] / (raw_close[t].shift(1) - dividends[t]) - 1
        simple_tr = (raw_close[t] + dividends[t]) / raw_close[t].shift(1) - 1
        ex = dividends.index[dividends[t] > 0]
        ex = ex[ex.isin(adj_r.dropna().index)]
        err = (adj_r.loc[ex] - factor_r.loc[ex]).abs()
        diff = (adj_r.loc[ex] - simple_tr.loc[ex]).abs()
        rows.append({"ticker": t, "n_ex_dates": len(ex),
                     "max_abs_err": float(err.max()) if len(ex) else np.nan,
                     "max_abs_diff_simple_tr": float(diff.max()) if len(ex) else np.nan})
    return pd.DataFrame(rows).set_index("ticker")


def build_returns(cfg: dict):
    """Snapshot -> aligned daily (excess) returns over [start, end], plus a cleaning report."""
    dc = cfg["data"]
    if dc.get("refresh_download") or not snapshot_exists(dc["snapshot_dir"]):
        download_snapshot(cfg)
    prices, raw_close, dividends, rf, meta = load_snapshot(dc["snapshot_dir"])
    prices = prices.loc[dc["start"]:dc["end"], dc["tickers"]]
    rets, n_drop_px = simple_returns(prices, dc["missing"])
    n_drop_rf = 0
    if dc["use_excess"]:
        if rf.index.max() < rets.index.max():
            raise ValueError(f"risk-free data ends {rf.index.max().date()}, before {rets.index.max().date()}")
        rets, n_drop_rf = excess_returns(rets, rf)
    report = {"first_return": rets.index.min().strftime("%Y-%m-%d"),
              "last_return": rets.index.max().strftime("%Y-%m-%d"),
              "n_obs": len(rets), "dropped_dates_missing_price": n_drop_px,
              "dropped_dates_missing_rf": n_drop_rf, "download_date": meta["download_date"]}
    return rets, report
