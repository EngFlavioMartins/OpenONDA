"""Stencils of the FVM velocity interpolation: ties, walls, plane meshes and affine fields."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import cKDTree

from openonda.coupler.interpolation import FVMVelocityInterpolator

GRID = np.linspace(-1.0, 1.0, 9)
LATTICE = np.stack(np.meshgrid(GRID, GRID, GRID, indexing="ij"), axis=-1).reshape(-1, 3)
# d(u_j)/d(x_i) of a linear velocity field in 1/s
GRADIENT = np.array([[0.4, -1.0, 0.3], [2.0, 0.1, 0.7], [-0.6, 0.5, -0.5]])


class _PlaneWall:
    """A thin wall in the plane x = 0.1 with solid at x in (0.05, 0.1)."""

    def contains(self, points):
        return (points[:, 0] > 0.05) & (points[:, 0] < 0.1)

    def clear_of_solid(self, points, distance):
        return np.maximum(0.05 - points[:, 0], points[:, 0] - 0.1) > distance

    def segments_cross_wall(self, starts, ends):
        return (starts[:, 0] < 0.1) != (ends[:, 0] < 0.1)


class _ClosedWall(_PlaneWall):
    """A wall that hides every cell from every point."""

    def clear_of_solid(self, points, distance):
        return np.zeros(len(points), dtype=bool)

    def segments_cross_wall(self, starts, ends):
        return np.ones(len(starts), dtype=bool)


def _interpolator(cells, **options):
    return FVMVelocityInterpolator(cells, cKDTree(cells), **options)


def _affine(points):
    return np.array([1.0, -2.0, 0.5]) + points @ GRADIENT


@pytest.mark.parametrize("wall", [None, _PlaneWall()])
def test_affine_velocity_is_reproduced(wall):
    points = np.random.default_rng(1).uniform(-0.9, 0.9, size=(300, 3))
    stencil = _interpolator(LATTICE, solid_boundary=wall).prepare(points)
    gradient = np.broadcast_to(GRADIENT, (len(LATTICE), 3, 3))
    np.testing.assert_allclose(
        stencil.sample(_affine(LATTICE), gradient), _affine(points), atol=1.0e-13
    )
    np.testing.assert_allclose(stencil.weights.sum(axis=1), 1.0, atol=1.0e-14)


def test_uniform_velocity_is_kept_exactly():
    points = np.random.default_rng(2).uniform(-0.9, 0.9, size=(100, 3))
    velocity = np.tile([0.1, 0.2, 0.3], (len(LATTICE), 1))
    sampled = (
        _interpolator(LATTICE).prepare(points).sample(velocity, np.zeros((len(LATTICE), 3, 3)))
    )
    assert np.array_equal(sampled, velocity[: len(points)])


def test_all_tied_cells_belong_to_the_stencil():
    # The middle of a lattice cube is equally far from its eight corners
    middle = np.array([[0.125, 0.125, 0.125]])
    stencil = _interpolator(LATTICE, neighbour_count=4).prepare(middle)
    assert np.count_nonzero(stencil.weights[0]) == 8
    np.testing.assert_allclose(stencil.weights[0], 0.125, rtol=1.0e-12)


def test_a_point_on_a_cell_centre_takes_its_value():
    stencil = _interpolator(LATTICE).prepare(LATTICE[40:41])
    assert stencil.indices[0, 0] == 40
    assert stencil.weights[0, 0] == 1.0
    assert not np.any(stencil.weights[0, 1:])


def test_offset_from_a_plane_of_cells_does_not_change_the_weights():
    plane = LATTICE[LATTICE[:, 2] == 0.0]
    points = np.array([[0.3, 0.1, 0.0], [0.3, 0.1, 0.4]])
    stencil = _interpolator(plane).prepare(points)
    np.testing.assert_allclose(stencil.weights[0], stencil.weights[1], rtol=1.0e-12)
    # The gradient normal to the plane still counts
    gradient = np.zeros((len(plane), 3, 3))
    gradient[:, 2, 0] = 2.0
    sampled = stencil.sample(np.zeros((len(plane), 3)), gradient)
    np.testing.assert_allclose(sampled[:, 0], [0.0, 0.8], atol=1.0e-14)


def test_cells_behind_a_wall_stay_out_of_the_stencil():
    points = np.array([[0.02, 0.1, 0.1], [0.12, 0.1, 0.1]])
    stencil = _interpolator(LATTICE, solid_boundary=_PlaneWall()).prepare(points)
    for point, cells, weights in zip(points, stencil.indices, stencil.weights, strict=True):
        side = LATTICE[cells[weights > 0.0], 0] < 0.1
        assert np.all(side == (point[0] < 0.1))
        assert np.count_nonzero(weights) >= 4


def test_a_point_without_reachable_cell_is_an_error():
    interpolator = _interpolator(LATTICE, solid_boundary=_ClosedWall())
    with pytest.raises(RuntimeError, match="without crossing the wall"):
        interpolator.prepare(np.zeros((1, 3)))


def test_fields_must_match_the_cells():
    stencil = _interpolator(LATTICE).prepare(np.zeros((1, 3)))
    with pytest.raises(ValueError, match="one row per FVM cell"):
        stencil.sample(np.zeros((3, 3)), np.zeros((3, 3, 3)))
