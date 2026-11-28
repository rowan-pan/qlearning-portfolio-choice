"""Discrete long-only action sets. Built from (n_assets, step) only: never from moments."""
from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np


def _n_units(step: float) -> int:
    n = round(1.0 / step)
    if n < 1 or not np.isclose(n * step, 1.0):
        raise ValueError(f"step {step} must divide 1 exactly")
    return n


def n_grid_points(n_assets: int, step: float) -> int:
    """Number of weight vectors on the simplex with increment `step`: C(n + m - 1, m - 1)."""
    n = _n_units(step)
    return comb(n + n_assets - 1, n_assets - 1)


def simplex_grid_units(n_assets: int, step: float) -> np.ndarray:
    """Integer grid: rows of nonnegative ints summing to 1/step (stars and bars)."""
    n = _n_units(step)
    slots = n + n_assets - 1
    rows = []
    for bars in combinations(range(slots), n_assets - 1):
        edges = (-1,) + bars + (slots,)
        rows.append([edges[i + 1] - edges[i] - 1 for i in range(n_assets)])
    return np.asarray(rows, dtype=np.int64)


def simplex_grid(n_assets: int, step: float) -> np.ndarray:
    """Float grid of portfolio weights, shape (n_actions, n_assets); rows sum to 1."""
    return simplex_grid_units(n_assets, step) / _n_units(step)
