import numpy as np

from qlport.benchmarks import mv_objective
from qlport.evaluate import (action_rank, cumulative_regret, econ_convergence, exact_performance,
                             moving_average_at, simulated_performance, thin_points, to_bps_yr,
                             weight_distances)
from tests._fixtures import random_moments


def test_weight_distances_hand_computed():
    d = weight_distances([0.5, 0.5, 0.0], [0.2, 0.4, 0.4])
    assert np.isclose(d["l1"], 0.8)
    assert np.isclose(d["l2"], np.sqrt(0.09 + 0.01 + 0.16))
    assert np.isclose(d["max_abs"], 0.4)


def test_exact_performance_matches_objective():
    mu, sigma = random_moments(0)
    w = np.full(9, 1 / 9)
    p = exact_performance(w, mu, sigma, 5.0)
    assert np.isclose(p["ce_bps"], to_bps_yr(mv_objective(w, mu, sigma, 5.0)))
    assert np.isclose(p["vol_ann"], np.sqrt(w @ sigma @ w * 252))


def test_simulated_performance_close_to_exact():
    mu, sigma = random_moments(0)
    w = np.full(9, 1 / 9)
    r = np.random.default_rng(0).multivariate_normal(mu, sigma, 400_000)
    sim = simulated_performance(w, r, 5.0).iloc[0]
    exact = exact_performance(w, mu, sigma, 5.0)
    assert abs(sim["sim_obj_bps"] - exact["ce_bps"]) < 4 * sim["sim_obj_se_bps"]


def test_rank_and_econ_convergence():
    values = np.array([0.3, 0.1, 0.2])
    assert action_rank(values, 0) == 1 and action_rank(values, 1) == 3
    gaps = values.max() - values                      # [0, .2, .1]
    hist = np.array([1, 2, 0, 1, 0, 0, 2, 0])
    assert econ_convergence(hist, gaps, 0.15) == 4    # after last visit to action 1
    assert econ_convergence(hist, gaps, 0.05) == 7
    assert econ_convergence(np.array([0, 1]), gaps, 0.05) is None
    assert econ_convergence(np.array([0, 0]), gaps, 0.05) == 0


def test_regret_nondecreasing_and_curves():
    gaps = np.array([0.0, 5.0, 10.0])
    chosen = np.array([2, 1, 0, 0, 1, 0, 0, 0, 0, 0])
    pts = thin_points(len(chosen), 3)
    assert list(pts) == [2, 5, 8, 9]
    reg = cumulative_regret(chosen, gaps, pts)
    assert np.all(np.diff(reg) >= 0) and reg[-1] == 20.0
    ma = moving_average_at(np.arange(10.0), 4, pts)
    assert np.allclose(ma, [1.0, 3.5, 6.5, 7.5])
