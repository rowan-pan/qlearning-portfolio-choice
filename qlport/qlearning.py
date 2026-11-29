"""Stateless epsilon-greedy Q-learning over a fixed action set.

The agent sees only the action set and a reward callable. It receives no return
moments and no benchmark portfolios (enforced by tests/test_qlearning.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp
from typing import Callable

import numpy as np

TIE_BREAKS = ("random", "random_fixed", "first")


@dataclass(frozen=True)
class AgentConfig:
    n_episodes: int
    beta: float
    tie_break: str               # "random" | "random_fixed" | "first"
    eps0: float = 1.0
    eps_floor: float = 0.01
    q_init: float = 0.0
    discount: float = 0.0
    conv_window: int = 5000
    stop_at_convergence: bool = False
    snapshot_every: int = 0      # >0: copy Q every this many episodes (diagnostics only; no RNG use)

    def __post_init__(self):
        if self.tie_break not in TIE_BREAKS:
            raise ValueError(f"tie_break must be one of {TIE_BREAKS}")


@dataclass
class TrainResult:
    q: np.ndarray
    visits: np.ndarray
    chosen: np.ndarray           # action index per episode
    rewards: np.ndarray          # realized reward per episode
    greedy_history: np.ndarray   # greedy action after each episode's update
    converged_at: int | None     # episode index where the convergence rule first held
    q_snapshots: np.ndarray | None = None   # (n_snapshots, n_actions) float32, after episodes k*snapshot_every


def epsilon_at(t: int, eps0: float, beta: float, floor: float) -> float:
    return max(eps0 * exp(-beta * t), floor)


def greedy_action(q: np.ndarray, rng: np.random.Generator, tie_break: str,
                  priority: np.ndarray | None = None) -> int:
    """argmax Q with an explicit tie-breaking rule.

    random: uniform over tied actions, drawn fresh each call.
    random_fixed: ties broken by a random priority drawn once per run (stable).
    first: lowest index (np.argmax behaviour).
    """
    if tie_break == "first":
        return int(np.argmax(q))
    ties = np.flatnonzero(q == q.max())
    if len(ties) == 1:
        return int(ties[0])
    if tie_break == "random":
        return int(rng.choice(ties))
    return int(ties[np.argmax(priority[ties])])


def first_convergence(greedy_history: np.ndarray, window: int) -> int | None:
    """First episode index at which the greedy action has been the same for `window` episodes."""
    run, prev = 0, None
    for t, g in enumerate(greedy_history):
        run = run + 1 if g == prev else 1
        prev = g
        if run >= window:
            return t
    return None


def train(actions: np.ndarray, reward_fn: Callable[[np.ndarray], float],
          cfg: AgentConfig, rng: np.random.Generator) -> TrainResult:
    """Q(a) <- Q(a) + (1/visits(a)) [R + discount * max Q - Q(a)], epsilon-greedy."""
    n_actions = len(actions)
    n_ep = cfg.n_episodes
    q = np.full(n_actions, cfg.q_init, dtype=float)
    visits = np.zeros(n_actions, dtype=np.int64)
    chosen = np.empty(n_ep, dtype=np.int32)
    rewards = np.empty(n_ep, dtype=float)
    greedy_hist = np.empty(n_ep, dtype=np.int32)
    priority = rng.permutation(n_actions) if cfg.tie_break == "random_fixed" else None
    snap_every = int(cfg.snapshot_every)
    snaps = np.empty((n_ep // snap_every if snap_every > 0 else 0, n_actions), dtype=np.float32)

    greedy = greedy_action(q, rng, cfg.tie_break, priority)
    run, prev, converged_at = 0, None, None
    t_end = n_ep
    for t in range(n_ep):
        if rng.random() < epsilon_at(t, cfg.eps0, cfg.beta, cfg.eps_floor):
            a = int(rng.integers(n_actions))
        else:
            a = greedy
        r = reward_fn(actions[a])
        target = r + cfg.discount * q.max()
        visits[a] += 1
        q[a] += (target - q[a]) / visits[a]

        greedy = greedy_action(q, rng, cfg.tie_break, priority)
        chosen[t], rewards[t], greedy_hist[t] = a, r, greedy
        if snap_every > 0 and (t + 1) % snap_every == 0:
            snaps[(t + 1) // snap_every - 1] = q

        run = run + 1 if greedy == prev else 1
        prev = greedy
        if converged_at is None and run >= cfg.conv_window:
            converged_at = t
            if cfg.stop_at_convergence:
                t_end = t + 1
                break

    return TrainResult(q=q, visits=visits, chosen=chosen[:t_end], rewards=rewards[:t_end],
                       greedy_history=greedy_hist[:t_end], converged_at=converged_at,
                       q_snapshots=snaps[:t_end // snap_every] if snap_every > 0 else None)
