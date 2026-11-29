"""Evaluation: gaps, distances, regret, convergence, fresh-sample performance.

Allowed to use mu/Sigma (benchmark side). Never imported by qlearning.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from qlport.environment import realized_mv_reward


def to_bps_yr(v_daily, annualization: int = 252):
    """Daily objective (certainty equivalent) -> bps per year."""
    return np.asarray(v_daily) * annualization * 1e4


def weight_distances(w_a, w_b) -> dict:
    d = np.asarray(w_a, float) - np.asarray(w_b, float)
    return {"l1": float(np.abs(d).sum()), "l2": float(np.sqrt(d @ d)),
            "max_abs": float(np.abs(d).max())}


def exact_performance(w, mu, sigma, gamma, annualization: int = 252) -> dict:
    w = np.asarray(w, float)
    m, v = float(w @ mu), float(w @ sigma @ w)
    return {"mean_ann": m * annualization, "vol_ann": np.sqrt(v * annualization),
            "ce_bps": float(to_bps_yr(m - 0.5 * gamma * v, annualization))}


def simulated_performance(weights: np.ndarray, returns: np.ndarray, gamma: float,
                          annualization: int = 252) -> pd.DataFrame:
    """Realized stats of each row of `weights` on one fresh return sample (T x n)."""
    port = returns @ np.atleast_2d(weights).T                     # T x k
    T = len(port)
    mean, var = port.mean(0), port.var(0, ddof=1)
    obj = realized_mv_reward(port.T, gamma, ddof=1)
    return pd.DataFrame({"sim_mean_ann": mean * annualization,
                         "sim_vol_ann": np.sqrt(var * annualization),
                         "sim_obj_bps": to_bps_yr(obj, annualization),
                         "sim_obj_se_bps": to_bps_yr(np.sqrt(var / T), annualization)})


def action_rank(values: np.ndarray, idx: int) -> int:
    """1 = best action on the grid (by exact objective)."""
    return int(np.sum(values > values[idx]) + 1)


def econ_convergence(greedy_history: np.ndarray, gaps_daily: np.ndarray,
                     threshold_daily: float) -> int | None:
    """First episode after which the greedy action's gap stays <= threshold to the end.

    gaps_daily[a] = v_best_grid - v[a] >= 0. Returns None if the final greedy action
    is outside the threshold.
    """
    bad = gaps_daily[greedy_history] > threshold_daily
    if bad[-1]:
        return None
    idx = np.flatnonzero(bad)
    return 0 if len(idx) == 0 else int(idx[-1] + 1)


def thin_points(n: int, every: int) -> np.ndarray:
    """Episode indices sampled for curves: every `every`-th episode plus the last."""
    pts = np.arange(every - 1, n, every)
    return pts if len(pts) and pts[-1] == n - 1 else np.append(pts, n - 1)


def cumulative_regret(chosen: np.ndarray, gaps_bps: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Cumulative pseudo-regret (sum of exact CE gaps of chosen actions, bps/yr) at points."""
    return np.cumsum(gaps_bps[chosen])[points]


def moving_average_at(x: np.ndarray, window: int, points: np.ndarray) -> np.ndarray:
    """Trailing moving average of x evaluated at `points` (shorter window at the start)."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    hi = points + 1
    lo = np.maximum(0, hi - window)
    return (c[hi] - c[lo]) / (hi - lo)


def epsilon_schedule(n_episodes: int, eps0: float, beta: float, floor: float) -> np.ndarray:
    """Vectorized epsilon for episodes 0..n-1; identical to qlearning.epsilon_at (tested)."""
    return np.maximum(eps0 * np.exp(-beta * np.arange(n_episodes, dtype=float)), floor)


def menu_average_bps(values_daily, annualization: int = 252) -> float:
    """Plain mean of the exact CE of every menu portfolio, in bps/yr."""
    return float(np.mean(to_bps_yr(values_daily, annualization)))


def expected_reward_curve(points: np.ndarray, fav_score_bps: np.ndarray, eps: np.ndarray,
                          menu_avg_bps: float, window: int) -> np.ndarray:
    """Epsilon-greedy expected reward, smoothed exactly like ma_reward_bps.

    E[r_t] = (1 - eps_t) * score(favorite before episode t) + eps_t * menu average.
    The favorite is known at checkpoint episode indices `points` (greedy after that episode's
    update), so episode t uses the checkpoint favorite with the largest point < t; episodes up to
    the first checkpoint use the first checkpoint's favorite. Returns the trailing moving average
    (moving_average_at, same window) evaluated at `points`.
    """
    n = len(eps)
    t = np.arange(n)
    k = np.clip(np.searchsorted(points, t - 1, side="right") - 1, 0, len(points) - 1)
    formula = fav_score_bps[k] * (1.0 - eps)
    formula += eps * menu_avg_bps
    return moving_average_at(formula, window, points)
