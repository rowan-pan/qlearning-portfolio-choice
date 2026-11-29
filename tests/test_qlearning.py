import ast
import inspect
from pathlib import Path

import numpy as np
import pytest

from qlport import qlearning
from qlport.actions import simplex_grid
from qlport.environment import GaussianEnv, make_reward_fn
from qlport.qlearning import (AgentConfig, epsilon_at, first_convergence, greedy_action,
                              train)
from tests._fixtures import random_moments

SRC = Path(qlearning.__file__)
FORBIDDEN_NAMES = {"mu", "sigma", "Sigma", "cov", "covariance", "w_star", "wstar",
                   "optimal", "optimum", "benchmark", "benchmarks", "moments", "chol",
                   "GaussianEnv", "mv_objective", "solve_mv"}
ALLOWED_IMPORTS = {"numpy", "math", "dataclasses", "typing", "collections", "__future__"}


# ---------- leakage ----------
def test_no_forbidden_identifiers_or_imports():
    tree = ast.parse(SRC.read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Import):
            for a in node.names:
                assert a.name.split(".")[0] in ALLOWED_IMPORTS, a.name
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module.split(".")[0] in ALLOWED_IMPORTS, node.module
    assert not names & FORBIDDEN_NAMES, names & FORBIDDEN_NAMES


def test_train_signature():
    assert list(inspect.signature(train).parameters) == ["actions", "reward_fn", "cfg", "rng"]


# ---------- mechanics ----------
def _toy(values, noise=0.0):
    """Bandit with action i -> reward values[i] + noise. Actions are one-hot rows."""
    actions = np.eye(len(values))
    rng_env = np.random.default_rng(123)
    return actions, lambda w: float(values[int(np.argmax(w))] + noise * rng_env.standard_normal())


def test_q_equals_sample_mean():
    actions, fn = _toy([0.1, 0.2, 0.3, 0.0], noise=1.0)
    res = train(actions, fn, AgentConfig(n_episodes=2000, beta=1e-3, tie_break="random"),
                np.random.default_rng(0))
    for a in range(len(actions)):
        mask = res.chosen == a
        if mask.any():
            assert np.isclose(res.q[a], res.rewards[mask].mean(), rtol=1e-12, atol=1e-15)
            assert res.visits[a] == mask.sum()


def test_epsilon_schedule():
    eps = [epsilon_at(t, 1.0, 1e-3, 0.01) for t in range(0, 20000, 100)]
    assert eps[0] == 1.0
    assert all(a >= b for a, b in zip(eps, eps[1:]))
    assert min(eps) == 0.01


def test_tie_breaking_rules():
    q = np.zeros(50)
    rng = np.random.default_rng(0)
    assert len({greedy_action(q, rng, "random") for _ in range(200)}) > 10
    assert greedy_action(q, rng, "first") == 0
    prio = rng.permutation(50)
    picks = {greedy_action(q, rng, "random_fixed", prio) for _ in range(50)}
    assert picks == {int(np.argmax(prio))}


def test_finds_best_arm_low_noise():
    actions, fn = _toy([0.1, 0.5, 0.3, 0.2, 0.0], noise=0.01)
    res = train(actions, fn, AgentConfig(n_episodes=3000, beta=2e-3, tie_break="random"),
                np.random.default_rng(1))
    assert res.greedy_history[-1] == 1


def test_first_convergence():
    hist = np.array([0, 1, 1, 2, 2, 2, 2, 3])
    assert first_convergence(hist, 4) == 6
    assert first_convergence(hist, 5) is None


def test_train_convergence_matches_detector_and_stops():
    actions, fn = _toy([0.1, 0.5, 0.3], noise=0.01)
    cfg = AgentConfig(n_episodes=5000, beta=1e-2, tie_break="random_fixed", conv_window=200)
    res = train(actions, fn, cfg, np.random.default_rng(2))
    assert res.converged_at == first_convergence(res.greedy_history, 200)
    assert res.converged_at is not None
    cfg_stop = AgentConfig(**{**cfg.__dict__, "stop_at_convergence": True})
    _, fn_fresh = _toy([0.1, 0.5, 0.3], noise=0.01)
    res_stop = train(actions, fn_fresh, cfg_stop, np.random.default_rng(2))
    assert res_stop.converged_at == res.converged_at
    assert len(res_stop.chosen) == res_stop.converged_at + 1


def test_bad_tie_break_rejected():
    with pytest.raises(ValueError):
        AgentConfig(n_episodes=10, beta=1e-3, tie_break="argmax")


# ---------- reproducibility ----------
def _run(seed, snapshot_every=0):
    mu, sigma = random_moments(0)
    env_ss, agent_ss = np.random.SeedSequence(seed).spawn(2)
    fn = make_reward_fn(GaussianEnv(mu, sigma), 5.0, 20, np.random.default_rng(env_ss))
    cfg = AgentConfig(n_episodes=3000, beta=1e-3, tie_break="random", snapshot_every=snapshot_every)
    return train(simplex_grid(9, 0.25), fn, cfg, np.random.default_rng(agent_ss))


def test_same_seed_same_results():
    a, b = _run(0), _run(0)
    for field in ("q", "visits", "chosen", "rewards", "greedy_history"):
        assert np.array_equal(getattr(a, field), getattr(b, field))
    assert a.converged_at == b.converged_at


def test_different_seed_different_results():
    assert not np.array_equal(_run(0).chosen, _run(1).chosen)


def test_snapshots_do_not_change_training():
    a, b = _run(0), _run(0, snapshot_every=500)
    for field in ("q", "visits", "chosen", "rewards", "greedy_history"):
        assert np.array_equal(getattr(a, field), getattr(b, field))
    assert a.q_snapshots is None and b.q_snapshots.shape == (6, len(b.q))
    assert np.allclose(b.q_snapshots[-1], b.q.astype(np.float32))
