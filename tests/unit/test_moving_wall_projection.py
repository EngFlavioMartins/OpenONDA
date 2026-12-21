"""Particles that a thin moving wall overtakes within one coupling interval."""

import numpy as np
import pytest

from openonda.coupler.geometry import SolidBoundary, TriangulatedWall
from openonda.coupler.solid import PlacedSolidBoundary, SolidBoundaryUnion, WallProjection
from openonda.vpm.wall_errors import WallCorrectionTooLargeError

HALF_THICKNESS = 0.015
SPACING = 0.06
QUADS = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 4, 7, 3))


class _TranslatingFrame:
    """A mesh frame whose pose is the displacement of the body along z."""

    def to_body(self, points, pose=None):
        return np.asarray(points, dtype=np.float64) - [0.0, 0.0, pose]

    def from_body(self, points, pose=None):
        return np.asarray(points, dtype=np.float64) + [0.0, 0.0, pose]


class _Physics:
    """The two transfers of particle fields that the projection uses."""

    def download_vector_field(self, field, count):
        return field[:count].copy()

    def upload_vector_array(self, values, field, count):
        field[:count] = values[:count]


class _State:
    def __init__(self, position, stage_index):
        self.position = position
        self.vortex_strength = np.ones_like(position)
        self.count = len(position)
        self.stage_index = stage_index


class _Logger:
    def warning(self, *_):
        pass


def _plate(offset=0.0):
    """A closed plate one metre wide, normal to z, wound with normals into the solid."""
    z = (offset - HALF_THICKNESS, offset + HALF_THICKNESS)
    corners = np.array([[x, y, h] for h in z for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))], float)
    triangles = [corners[list(part)] for a, b, c, d in QUADS for part in ((a, b, c), (a, c, d))]
    return SolidBoundary(
        (TriangulatedWall(np.array(triangles)[:, ::-1], np.array([-2.0, 3.0] * 3)),)
    )


def _beside_plate():
    """Particles ahead of the plate, moving towards +z, and behind it, next to its faces."""
    across = np.array([[0.3, 0.4], [0.5, 0.5], [0.7, 0.6]])
    ahead = np.column_stack([across, np.full(3, HALF_THICKNESS + 1.0e-3)])
    behind = np.column_stack([across, np.full(3, -HALF_THICKNESS - 1.0e-3)])
    return np.concatenate([ahead, behind]).astype(np.float32)


def _moving(travel):
    return PlacedSolidBoundary(_plate(), _TranslatingFrame(), travel, 1.0, start_pose=0.0)


def _deforming(travel):
    return PlacedSolidBoundary(
        _plate(offset=travel),
        _TranslatingFrame(),
        0.0,
        1.0,
        start_pose=0.0,
        advance=lambda points: points + [0.0, 0.0, travel],
        travel=travel,
    )


@pytest.mark.parametrize("wall", [_moving, _deforming])
@pytest.mark.parametrize("travel", [0.010, 0.022, 0.045])
def test_overtaken_particles_stay_ahead_of_the_wall(wall, travel):
    """Travels below half the thickness, above it, and beyond the whole plate."""
    start = _beside_plate()
    boundary = wall(travel)
    end, changed, _, largest = boundary.constrain_motion(start, SPACING, overtaken=True)
    np.testing.assert_array_equal(changed, [True] * 3 + [False] * 3)
    np.testing.assert_allclose(end[:3, 2], travel + HALF_THICKNESS, atol=1.0e-4)
    np.testing.assert_array_equal(end[3:], start[3:])
    assert largest == pytest.approx(travel - 1.0e-3, abs=1.0e-4)
    assert not np.any(boundary.contains(end))


def test_union_carries_the_particles_of_its_moving_domain():
    fixed = _plate(offset=1.0)
    start = _beside_plate()
    end, changed, _, _ = SolidBoundaryUnion((fixed, _moving(0.022))).constrain_motion(
        start, SPACING, overtaken=True
    )
    np.testing.assert_array_equal(changed, [True] * 3 + [False] * 3)
    np.testing.assert_allclose(end[:3, 2], 0.022 + HALF_THICKNESS, atol=1.0e-4)


def test_only_the_first_accepted_step_meets_the_walls_where_they_were():
    """A rejected step starts again from the old positions; an accepted one leaves the new ones."""
    projection = WallProjection(_moving(0.022), _Physics(), SPACING, _Logger())
    for _ in range(2):
        position = _beside_plate()
        projection.begin_trial()
        projection.stage(_State(position, 0))
        np.testing.assert_allclose(position[:3, 2], 0.022 + HALF_THICKNESS, atol=1.0e-4)
        projection.end_trial(accepted=False)
    projection.begin_trial()
    projection.stage(_State(position, 0))
    projection.end_trial(accepted=True)
    settled = position.copy()
    projection.begin_trial()
    assert not projection.stage(_State(position, 0))
    np.testing.assert_array_equal(position, settled)


@pytest.mark.parametrize("wall", [_moving, _deforming])
def test_a_wall_that_overtakes_no_particle_changes_no_bit(wall):
    """Particles near the plate and out of its way, with and without the start of the interval."""
    travel = 0.022
    start = np.random.default_rng(0).uniform(-0.2, 1.2, (4000, 3)).astype(np.float32)
    start[:, 2] = 0.3 * (start[:, 2] - 0.5)
    swept = np.all((start[:, :2] >= 0.0) & (start[:, :2] <= 1.0), axis=1) & (
        np.abs(start[:, 2] - 0.5 * travel) <= HALF_THICKNESS + 0.5 * travel
    )
    start = start[~swept]
    boundary = wall(travel)
    for overtaken in (True, False):
        end, changed, _, _ = boundary.constrain_motion(start, SPACING, overtaken=overtaken)
        assert not np.any(changed)
        np.testing.assert_array_equal(end, start)


def test_a_wall_that_travels_little_still_rejects_a_large_correction():
    """The correction may exceed a quarter spacing by the travel of the wall only."""
    boundary = _moving(0.001)
    deep = np.array([[0.5, 0.5, 0.05]], dtype=np.float32)
    end = deep - np.array([[0.0, 0.0, 0.055]], dtype=np.float32)
    with pytest.raises(WallCorrectionTooLargeError):
        boundary.constrain_motion(end, SPACING, starts=deep)
