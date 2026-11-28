# Data

| Folder | Contents |
|---|---|
| `raw/` | Snapshot of the downloaded inputs: adjusted ETF prices (Yahoo Finance via yfinance), the Ken French daily risk-free rate, and a `meta.json` with the download date, yfinance version, and adjustment setting |
| `processed/` | Aligned daily simple (excess) returns built from `raw/` by `qlport/data.py` |

**Why a snapshot?** Yahoo restates adjusted-price history as new distributions are paid, so downloading again later won't exactly reproduce past results. `run_all.py` reads the snapshot unless `config.yaml: data.refresh_download` is `true`.

**Sample rules** (see [DESIGN.md](../DESIGN.md)): common sample starting no earlier than February 2006 (DBC inception). Dates are aligned across all nine ETFs and the risk-free rate. The number of dropped dates is reported.

**Not committed (pending a team decision).** Yahoo Finance's terms restrict redistributing its data, so raw price files probably shouldn't go in a public repository. If they're kept out, anyone replicating the results runs the download step themselves.
