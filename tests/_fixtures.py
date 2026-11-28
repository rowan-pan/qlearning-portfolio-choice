"""Synthetic daily-scale moments for tests (no network, no real data)."""
import numpy as np


def random_moments(seed: int = 0, n: int = 9):
    """Daily-scale mu (~7%/yr) and a well-conditioned SPD Sigma (~10-30%/yr vol)."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    corr_like = a @ a.T / n + 0.5 * np.eye(n)
    d = 1.0 / np.sqrt(np.diag(corr_like))
    corr = corr_like * np.outer(d, d)
    vol = rng.uniform(0.10, 0.30, n) / np.sqrt(252)
    sigma = corr * np.outer(vol, vol)
    mu = rng.uniform(0.0, 0.12, n) / 252
    return mu, sigma


def interior_case(seed: int = 1, n: int = 9, gamma: float = 5.0):
    """Moments whose budget-only optimum is a known strictly positive w0."""
    rng = np.random.default_rng(seed)
    _, sigma = random_moments(seed, n)
    w0 = rng.uniform(0.5, 1.5, n)
    w0 /= w0.sum()
    mu = gamma * sigma @ w0 + 1e-4          # any constant shift keeps w0 optimal
    return mu, sigma, gamma, w0
