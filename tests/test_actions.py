import inspect

import numpy as np
import pytest

from qlport.actions import n_grid_points, simplex_grid, simplex_grid_units

EXPECTED = {0.25: 495, 0.20: 1287, 0.10: 43758}


@pytest.mark.parametrize("step,count", EXPECTED.items())
def test_grid_counts(step, count):
    assert n_grid_points(9, step) == count
    assert len(simplex_grid(9, step)) == count


def test_five_percent_count_formula():
    assert n_grid_points(9, 0.05) == 3_108_105


@pytest.mark.parametrize("step", EXPECTED)
def test_weights_valid(step):
    units = simplex_grid_units(9, step)
    assert (units >= 0).all()
    assert (units.sum(axis=1) == round(1 / step)).all()          # exact
    w = simplex_grid(9, step)
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-12)
    assert len(np.unique(units, axis=0)) == len(units)


def test_nesting():
    as_set = lambda step: {tuple(np.round(r, 10)) for r in simplex_grid(9, step)}
    g10, g20, g25 = as_set(0.10), as_set(0.20), as_set(0.25)
    assert g20 <= g10
    assert not g25 <= g20        # 25% grid is not nested in 20% grid


def test_grid_built_without_moments():
    for fn in (simplex_grid, simplex_grid_units, n_grid_points):
        assert set(inspect.signature(fn).parameters) == {"n_assets", "step"}
    assert np.array_equal(simplex_grid(9, 0.2), simplex_grid(9, 0.2))


def test_bad_step_rejected():
    with pytest.raises(ValueError):
        simplex_grid(9, 0.3)
