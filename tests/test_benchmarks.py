import numpy as np
import pytest

from qlport.actions import simplex_grid
from qlport.benchmarks import (best_grid_action, closed_form_budget_only, efficient_frontier,
                               kkt_residual, mv_objective, solve_mv)
from tests._fixtures import interior_case, random_moments

SEEDS = [0, 1, 2, 3]


def test_closed_form_recovers_known_optimum():
    mu, sigma, gamma, w0 = interior_case()
    assert np.allclose(closed_form_budget_only(mu, sigma, gamma), w0, atol=1e-10)


@pytest.mark.parametrize("seed", SEEDS)
def test_closed_form_matches_solver(seed):
    mu, sigma = random_moments(seed)
    w_cf = closed_form_budget_only(mu, sigma, 5.0)
    w_num = solve_mv(mu, sigma, 5.0, lower=-np.inf, upper=np.inf)
    assert np.allclose(w_cf, w_num, atol=1e-6)
    assert np.isclose(w_cf.sum(), 1.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_closed_form_first_order_conditions(seed):
    mu, sigma = random_moments(seed)
    w = closed_form_budget_only(mu, sigma, 5.0)
    g = mu - 5.0 * sigma @ w
    assert np.ptp(g) < 1e-12           # gradient equal across assets = budget multiplier


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("gamma", [1.0, 2.0, 5.0, 10.0, 20.0])
def test_long_only_feasible_and_kkt(seed, gamma):
    mu, sigma = random_moments(seed)
    w = solve_mv(mu, sigma, gamma)
    assert w.min() >= -1e-10
    assert np.isclose(w.sum(), 1.0, atol=1e-12)
    assert kkt_residual(w, mu, sigma, gamma) < 1e-6


def test_long_only_equals_closed_form_when_interior():
    mu, sigma, gamma, w0 = interior_case()
    assert np.allclose(solve_mv(mu, sigma, gamma), w0, atol=1e-6)


@pytest.mark.parametrize("seed", SEEDS)
def test_continuous_beats_every_grid(seed):
    mu, sigma = random_moments(seed)
    v_cont = mv_objective(solve_mv(mu, sigma, 5.0), mu, sigma, 5.0)
    best = {}
    for step in (0.25, 0.20, 0.10):
        _, _, best[step] = best_grid_action(simplex_grid(9, step), mu, sigma, 5.0)
        assert v_cont >= best[step] - 1e-12
    assert best[0.10] >= best[0.20]     # 20% grid nested in 10% grid


@pytest.mark.parametrize("seed", SEEDS)
def test_scale_invariance(seed):
    mu, sigma = random_moments(seed)
    assert np.allclose(solve_mv(mu, sigma, 5.0), solve_mv(252 * mu, 252 * sigma, 5.0), atol=1e-6)


def test_vectorized_objective_matches_scalar():
    mu, sigma = random_moments(0)
    grid = simplex_grid(9, 0.25)
    vec = mv_objective(grid, mu, sigma, 5.0)
    assert np.allclose(vec[:20], [mv_objective(w, mu, sigma, 5.0) for w in grid[:20]])


@pytest.mark.parametrize("seed", SEEDS)
def test_no_grid_portfolio_dominates_the_frontier(seed):
    mu, sigma = random_moments(seed)
    front = efficient_frontier(mu, sigma, np.logspace(-1, 3, 40))
    assert np.allclose(front.sum(1), 1) and (front >= -1e-9).all()
    f_mean, f_var = front @ mu, np.sum((front @ sigma) * front, 1)
    grid = simplex_grid(len(mu), 0.25)
    g_mean, g_var = grid @ mu, np.sum((grid @ sigma) * grid, 1)
    # no grid point has (weakly) higher mean AND strictly lower variance than a frontier point
    dominated = (g_mean[None, :] >= f_mean[:, None] - 1e-12) & (g_var[None, :] < f_var[:, None] * (1 - 1e-6))
    assert not dominated.any()
