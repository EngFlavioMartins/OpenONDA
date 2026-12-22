"""Stencil windows of the slab image field from the extreme corners of the points."""

import numpy as np
import pytest

from openonda.vpm.physics.induction.gaussian_mesh.fields import (
    _extreme_corners,
    _logical_stencils_fit,
    _retained_stencils_fit,
    _target_stencil_window,
)

ORDER = 10
SHAPE = (80, 60, 50)
FFT_SHAPE = (160, 120, 100)


@pytest.mark.parametrize("seed", range(20))
def test_extreme_corners_give_the_windows_of_all_points(seed):
    rng = np.random.default_rng(seed)
    lower = rng.uniform(4.0, 12.0, size=3)
    upper = np.asarray(SHAPE) - rng.uniform(4.0, 12.0, size=3)
    origin = np.floor(rng.uniform(-40.0, 40.0, size=3))
    points = origin + rng.uniform(lower, upper, size=(3000, 3))
    points[::7] = np.round(points[::7])
    corners = _extreme_corners(points)
    fits = _logical_stencils_fit(points, origin, ORDER, SHAPE, FFT_SHAPE)
    assert _logical_stencils_fit(corners, origin, ORDER, SHAPE, FFT_SHAPE) == fits
    if not fits:
        return
    window = _target_stencil_window(points, origin, ORDER, SHAPE)
    assert _target_stencil_window(corners, origin, ORDER, SHAPE) == window
    start, retained = window
    moved = points + rng.uniform(-1.0, 1.0, size=3)
    arguments = (origin, ORDER, SHAPE, FFT_SHAPE, start, retained)
    assert _retained_stencils_fit(_extreme_corners(moved), *arguments) == _retained_stencils_fit(
        moved, *arguments
    )


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_a_single_nonfinite_coordinate_is_refused(value):
    points = np.full((100, 3), 20.0)
    points[41, 1] = value
    with pytest.raises(ValueError, match="finite"):
        _logical_stencils_fit(_extreme_corners(points), np.zeros(3), ORDER, SHAPE, None)
