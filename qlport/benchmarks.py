"""Theoretical mean-variance benchmarks. Uses mu and Sigma; never imported by qlearning.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar


def mv_objective(w, mu, sigma, gamma):
    """mu'w - (gamma/2) w'Sigma w. `w` is (n,) or (n_actions, n); returns scalar or (n_actions,)."""
    w = np.asarray(w, dtype=float)
    if w.ndim == 1:
        return float(w @ mu - 0.5 * gamma * w @ sigma @ w)
    return w @ mu - 0.5 * gamma * np.sum((w @ sigma) * w, axis=1)


def closed_form_budget_only(mu, sigma, gamma) -> np.ndarray:
    """Budget-only optimum: w = Sigma^-1 (mu - lam 1) / gamma, lam set so 1'w = 1."""
    ones = np.ones(len(mu))
    s_inv_mu = np.linalg.solve(sigma, mu)
    s_inv_1 = np.linalg.solve(sigma, ones)
    lam = (ones @ s_inv_mu - gamma) / (ones @ s_inv_1)
    return (s_inv_mu - lam * s_inv_1) / gamma


def solve_mv(mu, sigma, gamma, lower: float = 0.0, upper: float = 1.0) -> np.ndarray:
    """Numerical optimum with 1'w = 1 and lower <= w <= upper (lower=-inf: budget-only).

    mu and Sigma are rescaled by a common factor before solving. w* is invariant to
    that (time-scaling invariance), and it puts daily-scale objectives at O(1) so
    SLSQP's tolerances bite.
    """
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    n = len(mu)
    scale = 1.0 / np.mean(np.diag(sigma))
    m, s = mu * scale, sigma * scale

    def neg_obj(w):
        return -(w @ m - 0.5 * gamma * w @ s @ w)

    def neg_grad(w):
        return -(m - gamma * s @ w)

    lo = None if np.isneginf(lower) else lower
    hi = None if np.isposinf(upper) else upper
    res = minimize(
        neg_obj, np.full(n, 1.0 / n), jac=neg_grad, method="SLSQP",
        bounds=[(lo, hi)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0,
                      "jac": lambda w: np.ones_like(w)}],
        options={"ftol": 1e-15, "maxiter": 1000},
    )
    w = res.x
    if lo is not None or hi is not None:
        w = np.clip(w, -np.inf if lo is None else lo, np.inf if hi is None else hi)
    w = w / w.sum()
    # Judge by optimality conditions, not SLSQP's flag: at ftol=1e-15 it can report
    # "Positive directional derivative" while already at the optimum (seen at gamma=1).
    resid = kkt_residual(w, mu, sigma, gamma, lower, upper)
    if resid > 1e-7:
        raise RuntimeError(f"solve_mv failed (KKT residual {resid:.1e}): {res.message}")
    return w


def kkt_residual(w, mu, sigma, gamma, lower: float = 0.0, upper: float = 1.0,
                 tol: float = 1e-8) -> float:
    """Largest KKT violation, in units of the gradient's scale (dimensionless).

    With g = mu - gamma Sigma w and budget multiplier nu: interior assets need g_i = nu,
    assets at the lower bound need g_i <= nu, at the upper bound g_i >= nu.
    """
    w = np.asarray(w, dtype=float)
    g = mu - gamma * sigma @ w
    g_scale = np.max(np.abs(mu)) + gamma * np.max(np.abs(sigma))
    at_lo = w <= lower + tol
    at_hi = w >= upper - tol
    inner = ~(at_lo | at_hi)

    def violation(nu):
        parts = [0.0]
        if inner.any():
            parts.append(np.max(np.abs(g[inner] - nu)))
        if at_lo.any():
            parts.append(np.max(g[at_lo] - nu))
        if at_hi.any():
            parts.append(np.max(nu - g[at_hi]))
        return max(parts)

    nu = minimize_scalar(violation, bounds=(g.min(), g.max()), method="bounded",
                         options={"xatol": 1e-14 * g_scale}).x if g.max() > g.min() else g[0]
    feas = max(abs(w.sum() - 1.0), max(0.0, lower - w.min()), max(0.0, w.max() - upper))
    return max(violation(nu) / g_scale, feas)


def efficient_frontier(mu, sigma, gammas=None, lower: float = 0.0, upper: float = 1.0) -> np.ndarray:
    """Efficient (upper) frontier under the agent's constraints, traced by solving the
    mean-variance problem over a range of gamma: small gamma -> max-mean corner, large
    gamma -> minimum-variance portfolio. Returns weights, shape (len(gammas), n_assets)."""
    if gammas is None:
        gammas = np.logspace(-1.5, 3, 120)
    return np.array([solve_mv(mu, sigma, g, lower, upper) for g in gammas])


def best_grid_action(actions, mu, sigma, gamma) -> tuple[int, np.ndarray, float]:
    values = mv_objective(actions, mu, sigma, gamma)
    i = int(np.argmax(values))
    return i, actions[i], float(values[i])


def active_assets_by_gamma(mu, sigma, gammas, tickers=None, tol: float = 1e-4,
                           lower: float = 0.0, upper: float = 1.0) -> pd.DataFrame:
    """Long-only optimum for each gamma, with the count of weights above `tol`."""
    tickers = tickers if tickers is not None else [f"a{i}" for i in range(len(mu))]
    rows = []
    for gam in gammas:
        w = solve_mv(mu, sigma, gam, lower, upper)
        rows.append({"gamma": gam, "n_active": int(np.sum(w > tol)),
                     **dict(zip(tickers, np.round(w, 4)))})
    return pd.DataFrame(rows).set_index("gamma")
