"""The grouped sheet velocity equals the double sum of its elements."""

from __future__ import annotations

import numpy as np
import pytest

from openonda.coupler import sheet_velocity as module


def _sheet(count: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Elements on an ellipsoid of semi-axes 0.5, 0.3 and 0.1 m with random strengths."""
    generator = np.random.default_rng(seed)
    direction = generator.normal(size=(count, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    centre = direction * np.array([0.5, 0.3, 0.1])
    return centre, generator.normal(size=count) * 1.0e-3, generator.normal(size=(count, 3)) * 1.0e-3


def _targets(count: int, seed: int) -> np.ndarray:
    """Points on a box of half-edges 2, 1.5 and 1 m around the sheet."""
    generator = np.random.default_rng(seed)
    points = generator.uniform(-1.0, 1.0, size=(count, 3))
    axis = generator.integers(0, 3, size=count)
    points[np.arange(count), axis] = np.sign(points[np.arange(count), axis])
    return points * np.array([2.0, 1.5, 1.0])


@pytest.mark.parametrize("planar", [False, True])
def test_grouped_velocity_matches_the_double_sum(monkeypatch, planar):
    monkeypatch.setattr(module, "DIRECT_PAIR_LIMIT", 0)
    centre, source, vortex = _sheet(3000, 1)
    if planar:
        vortex[:, :2] = 0.0
    targets = _targets(400, 2)
    expected = module.direct_sheet_velocity(targets, centre, source, vortex, planar)
    grouped = module.sheet_velocity(targets, centre, source, vortex, planar)
    assert np.max(np.abs(grouped - expected)) < 2.0e-3 * np.max(np.abs(expected))


def test_small_sums_are_exact():
    centre, source, vortex = _sheet(50, 3)
    targets = _targets(20, 4)
    expected = module.direct_sheet_velocity(targets, centre, source, vortex, False)
    assert np.array_equal(module.sheet_velocity(targets, centre, source, vortex, False), expected)


def test_a_target_among_the_elements_stays_accurate(monkeypatch):
    monkeypatch.setattr(module, "DIRECT_PAIR_LIMIT", 0)
    centre, source, vortex = _sheet(500, 5)
    targets = np.array([[0.05, 0.02, 0.0], [1.0, 1.0, 1.0]])
    expected = module.direct_sheet_velocity(targets, centre, source, vortex, False)
    grouped = module.sheet_velocity(targets, centre, source, vortex, False)
    assert np.max(np.abs(grouped - expected)) < 5.0e-3 * np.max(np.abs(expected))


def test_empty_input_gives_zero_velocity():
    centre, source, vortex = _sheet(10, 6)
    assert module.sheet_velocity(np.empty((0, 3)), centre, source, vortex, False).shape == (0, 3)
    result = module.sheet_velocity(_targets(5, 7), centre[:0], source[:0], vortex[:0], False)
    assert not np.any(result)
