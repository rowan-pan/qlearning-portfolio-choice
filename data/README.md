# Data

| Folder | Contents |
|---|---|
| `raw/` | Snapshot of the downloaded inputs: adjusted ETF prices (Yahoo Finance via yfinance), the Ken French daily risk-free rate, and a `meta.json` with the download date, yfinance version, and adjustment setting |
| `processed/` | Aligned daily simple (excess) returns built from `raw/` by `qlport/data.py` |

**Why a snapshot?** Yahoo restates adjusted-price history as new distributions are paid, so downloading again later won't exactly reproduce past results. `run_all.py` reads the snapshot unless `config.yaml: data.refresh_download` is `true`.

**Sample rules** (see [DESIGN.md](../DESIGN.md)): common sample starting no earlier than February 2006 (DBC inception). Dates are aligned across all nine ETFs and the risk-free rate. The number of dropped dates is reported.

**Committed (decision D5).** The snapshot in `raw/` is committed so results replicate exactly without re-downloading. Current snapshot: downloaded 2026-11-28 with yfinance 1.8.0. Returns run 2006-02-07 to 2025-12-31 (5,007 days); no dates were dropped. To refresh, set `data.refresh_download: true` in `config.yaml`. Doing so changes the numbers, so log it in RESULTS_LOG.md.

| File | Contents |
|---|---|
| `raw/prices_adjusted.csv` | yfinance `auto_adjust=True` closes (used for returns) |
| `raw/prices_raw_close.csv` | Unadjusted closes (split-adjusted only), for checking the adjustment |
| `raw/dividends.csv` | Cash dividends per share |
| `raw/rf_daily.csv` | Ken French daily risk-free rate, in decimals |
| `raw/meta.json` | Download date, yfinance version, settings, risk-free source and last date |
