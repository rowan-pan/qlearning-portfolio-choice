"""Small end-to-end test of the run matrix (synthetic returns, tiny budget, offline)."""
import copy
from pathlib import Path

import numpy as np
import pandas as pd

from qlport.config import load_config
from qlport.experiments import agent_config, run_matrix
from tests._fixtures import random_moments

ROOT = Path(__file__).resolve().parents[1]
TICKERS = ["SPY", "EFA", "EEM", "IEF", "LQD", "TIP", "GLD", "VNQ", "DBC"]


def _tiny_cfg():
    cfg = copy.deepcopy(load_config(ROOT / "config.yaml"))
    cfg["agent"]["n_episodes"] = 3000
    cfg["evaluation"].update({"n_eval_days": 2000, "thin_every": 500, "ma_window": 1000})
    cfg["seeds"]["train"] = [0, 1]
    cfg["experiments"] = {"n_workers": 1, "run_matrix": [
        {"name": "tiny", "grid": "prototype", "gamma": 5, "window": "full"}]}
    return cfg


def _returns():
    mu, sigma = random_moments(0)
    r = np.random.default_rng(0).multivariate_normal(mu, sigma, 1500)
    return pd.DataFrame(r, index=pd.bdate_range("2010-01-01", periods=1500), columns=TICKERS)


def test_full_pipeline_writes_figures_and_summary(tmp_path):
    from qlport.diagnostics import diagnostics_tables, write_tables
    from qlport.plots import make_all
    from qlport.report import write_summary
    cfg, r = _tiny_cfg(), _returns()
    cfg["calibration"]["windows"] = {"full": ["data_start", "data_end"]}
    cfg["investor"]["gamma_diagnostic"] = [2, 5]
    tables, meta = diagnostics_tables(r, cfg)
    meta["data_report"] = {"n_obs": len(r), "first_return": "2010-01-01", "last_return": "2015-10-01"}
    write_tables(tables, meta, tmp_path / "tables")
    run_matrix(cfg, r, tmp_path, log=lambda s: None)
    figs = make_all(cfg, r, tmp_path)
    assert {"gap_decomposition.png", "weights_tiny.png", "mean_vol_tiny.png", "correlation.png",
            "flat_top_tiny.png"} <= set(figs)
    text = write_summary(cfg, tmp_path).read_text()
    assert "## Headline" in text and "figures/weights_tiny.png" in text
    assert "Absolute weight differences by asset" in text and "figures/correlation.png" in text
    assert "excess kurtosis" in text
    wd = pd.read_csv(tmp_path / "tables" / "weight_differences.csv")
    one = wd[(wd["spec"] == "tiny") & ~wd["asset"].str.contains("distance")]
    l1 = wd[(wd["spec"] == "tiny") & (wd["asset"] == "L1 distance")]["abs_diff_vs_continuous"].iloc[0]
    assert np.isclose(one["abs_diff_vs_continuous"].sum(), l1)


def test_beta_rule_puts_floor_at_half():
    cfg = _tiny_cfg()
    a = agent_config(cfg)
    assert np.isclose(np.exp(-a.beta * 1500), 0.01)
    assert a.conv_window == 30


def test_run_matrix_reproducible_and_reusable(tmp_path):
    cfg, r = _tiny_cfg(), _returns()
    runs1 = run_matrix(cfg, r, tmp_path / "a", log=lambda s: None)
    runs2 = run_matrix(cfg, r, tmp_path / "b", log=lambda s: None)
    drop = ["train_seconds"]
    pd.testing.assert_frame_equal(runs1.drop(columns=drop), runs2.drop(columns=drop))
    for f in ("runs_summary", "spec_summary", "performance", "weights"):
        assert (tmp_path / "a" / "tables" / f"{f}.csv").exists()
    assert (runs1["learning_gap_bps"] >= 0).all() and (runs1["disc_gap_bps"] >= -1e-6).all()
    runs3 = run_matrix(cfg, r, tmp_path / "a", reuse=True, log=lambda s: None)
    pd.testing.assert_frame_equal(runs1.drop(columns=drop), runs3.drop(columns=drop))
    perf = pd.read_csv(tmp_path / "a" / "tables" / "performance.csv")
    assert set(perf["portfolio"]) >= {"continuous", "best_grid", "equal_weight", "learned_mean"}
    lk = pd.read_csv(tmp_path / "a" / "tables" / "lockin.csv")
    assert len(lk) == len(runs1)
    assert (lk["found_best"] == (lk["final_rank"] == 1)).all()
    assert (lk["n_better_than_final"] == lk["final_rank"] - 1).all()
    assert lk["share_last10pct_within"].between(0, 1).all()


def test_belief_trace_reproduces_saved_run(tmp_path):
    from qlport.experiments import trace_beliefs, trace_file
    from qlport.plots import _style, fig_belief_trace
    cfg, r = _tiny_cfg(), _returns()
    cfg["evaluation"]["belief_trace"] = {"spec": "tiny", "seeds": [0], "n_top": 3}
    runs = run_matrix(cfg, r, tmp_path, log=lambda s: None)
    trace_beliefs(cfg, r, tmp_path, log=lambda s: None)        # raises if it doesn't reproduce
    with np.load(trace_file(tmp_path / "runs", "tiny", 0)) as z:
        assert int(z["final"]) == int(runs.loc[runs["seed"] == 0, "final_action"].iloc[0])
        assert z["q_arms_bps"].shape == (len(z["episode"]), len(z["arms"]))
        assert np.allclose(z["true_arms_bps"][0], z["true_arms_bps"].max())
        # change points rebuild the favorite at every checkpoint
        ce, ca, ep = z["change_ep"], z["change_arm"], z["episode"]
        assert ce[0] == 1 and (np.diff(ce) > 0).all() and int(ca[-1]) == int(z["final"])
        fav = ca[np.searchsorted(ce, ep, side="right") - 1]
        from qlport.experiments import spec_benchmarks, spec_moments
        from qlport.evaluate import to_bps_yr
        m = spec_moments(cfg["experiments"]["run_matrix"][0], cfg, r)
        b = spec_benchmarks(cfg["experiments"]["run_matrix"][0], cfg, m.mu, m.sigma)
        assert np.allclose(to_bps_yr(b["values"][fav]), z["greedy_true_bps"])
    _style()
    (tmp_path / "figures").mkdir()
    fig_belief_trace(cfg, tmp_path / "runs", tmp_path / "figures")
    assert (tmp_path / "figures" / "belief_trace.png").exists()


def test_belief_animation_writes_gif(tmp_path):
    from PIL import Image
    from qlport.animate import make_belief_gif
    from qlport.experiments import trace_beliefs
    cfg, r = _tiny_cfg(), _returns()
    cfg["evaluation"]["belief_trace"] = {"spec": "tiny", "seeds": [1], "n_top": 3,
                                         "animation": {"seeds": [1], "seconds": 0.4, "fps": 5,
                                                       "hold_seconds": 0.2}}
    cfg["evaluation"]["thin_every"] = 100
    runs = run_matrix(cfg, r, tmp_path, log=lambda s: None)
    trace_beliefs(cfg, r, tmp_path, log=lambda s: None)
    out = make_belief_gif(cfg, tmp_path, runs)
    assert len(out) == 1 and out[0].exists()
    assert Image.open(out[0]).n_frames >= 2
    from qlport.animate import make_favorite_gif
    fav = make_favorite_gif(cfg, tmp_path, r, runs)
    assert len(fav) == 1 and fav[0].name == "favorite_path_seed1.gif" and Image.open(fav[0]).n_frames >= 2


def test_formula_check_deterministic_and_written(tmp_path):
    import json
    from qlport.experiments import formula_check
    from qlport.plots import _style, fig_ma_reward_vs_formula
    cfg, r = _tiny_cfg(), _returns()
    cfg["evaluation"]["formula_check"] = {"spec": "tiny", "gap_from_episode": 500}
    runs = run_matrix(cfg, r, tmp_path, log=lambda s: None)
    a = formula_check(cfg, r, runs, tmp_path / "runs", tmp_path / "tables")
    b = formula_check(cfg, r, runs, tmp_path / "runs")
    for k in ("formula_mean", "realized_mean", "favorite_mean"):
        assert np.array_equal(a[k], b[k])
    meta = json.loads((tmp_path / "tables" / "formula_check.json").read_text())
    assert meta["n_seeds"] == 2 and np.isclose(meta["max_abs_gap_bps"], a["max_abs_gap_bps"])
    _style()
    (tmp_path / "figures").mkdir()
    fig_ma_reward_vs_formula(cfg, r, runs, tmp_path / "runs", tmp_path / "tables", tmp_path / "figures")
    assert (tmp_path / "figures" / "ma_reward_vs_formula_tiny.png").exists()
