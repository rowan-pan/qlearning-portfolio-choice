import numpy as np

from qlport.benchmarks import mv_objective
from qlport.environment import GaussianEnv, make_reward_fn, realized_mv_reward
from tests._fixtures import random_moments


def test_sample_moments_match():
    mu, sigma = random_moments(0)
    r = GaussianEnv(mu, sigma).sample_returns(200_000, np.random.default_rng(0))
    se = np.sqrt(np.diag(sigma) / len(r))
    assert np.all(np.abs(r.mean(0) - mu) < 4 * se)
    # Gaussian SE of a sample covariance: sqrt((s_ii s_jj + s_ij^2) / n)
    cov_se = np.sqrt((np.outer(np.diag(sigma), np.diag(sigma)) + sigma**2) / len(r))
    assert np.all(np.abs(np.cov(r.T) - sigma) < 5 * cov_se)


def _reward_draws(ddof, n=100_000, K=5, gamma=5.0):
    # Large-variance test moments so the ddof=0 bias is many SEs (bias/SE ~ gamma*sigma*sqrt(n)/(2 sqrt(K))).
    mu, sigma = random_moments(3)
    mu, sigma = mu * 100, sigma * 100
    w = np.full(9, 1 / 9)
    env = GaussianEnv(mu, sigma)
    port = env.sample_returns(n * K, np.random.default_rng(1)).reshape(n, K, 9) @ w
    rewards = realized_mv_reward(port, gamma, ddof=ddof)
    target = mv_objective(w, mu, sigma, gamma)
    return rewards.mean() - target, rewards.std(ddof=1) / np.sqrt(n)


def test_reward_unbiased_with_ddof1():
    bias, se = _reward_draws(ddof=1)
    assert abs(bias) < 4 * se


def test_reward_biased_with_ddof0():
    bias, se = _reward_draws(ddof=0)
    assert bias > 4 * se          # documents why DESIGN.md fixes ddof = 1


def test_same_seed_same_draws():
    mu, sigma = random_moments(0)
    env = GaussianEnv(mu, sigma)
    w = np.full(9, 1 / 9)
    f1 = make_reward_fn(env, 5.0, 20, np.random.default_rng(7))
    f2 = make_reward_fn(env, 5.0, 20, np.random.default_rng(7))
    assert [f1(w) for _ in range(50)] == [f2(w) for _ in range(50)]
