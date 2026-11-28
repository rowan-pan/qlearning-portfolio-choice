"""Simulated Gaussian return environment. Holds mu/Sigma; exposes only a reward closure."""
from __future__ import annotations

from typing import Callable

import numpy as np


class GaussianEnv:
    """i.i.d. r_t ~ N(mu, Sigma)."""

    def __init__(self, mu, sigma):
        self._mu = np.asarray(mu, dtype=float)
        self._chol = np.linalg.cholesky(np.asarray(sigma, dtype=float))

    @property
    def n_assets(self) -> int:
        return len(self._mu)

    def sample_returns(self, n_days: int, rng: np.random.Generator) -> np.ndarray:
        z = rng.standard_normal((n_days, self.n_assets))
        return self._mu + z @ self._chol.T


def realized_mv_reward(port_returns, gamma: float, ddof: int = 1):
    """Realized mean - (gamma/2) * sample variance along the last axis.

    ddof=1 makes E[reward] = mu'w - (gamma/2) w'Sigma w exactly.
    """
    port_returns = np.asarray(port_returns, dtype=float)
    return port_returns.mean(axis=-1) - 0.5 * gamma * port_returns.var(axis=-1, ddof=ddof)


def make_reward_fn(env: GaussianEnv, gamma: float, K: int, rng: np.random.Generator,
                   ddof: int = 1) -> Callable[[np.ndarray], float]:
    """Return reward_fn(weights) -> float. The agent sees only this callable."""
    def reward_fn(weights: np.ndarray) -> float:
        return float(realized_mv_reward(env.sample_returns(K, rng) @ weights, gamma, ddof))
    return reward_fn
