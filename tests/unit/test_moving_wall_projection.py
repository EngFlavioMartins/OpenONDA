"""Projection of particles off walls: thin moving walls, and walls with a concave fold."""

from types import SimpleNamespace

import numpy as np
import pytest

from openonda.coupler.domain import CoupledDomain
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

    last_solid_projection = None

    @property
    def transfers(self):
        return self

    def download(self, field, count):
        return field[:count].copy()

    def upload(self, values, field):
        field[: len(values)] = values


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


def _folded_block(top, slope):
    """A closed block whose upper face lies at ``top`` and rises with ``slope`` from x = 0 on."""
    profile = ((-1.0, top), (-1.0, -1.0), (1.0, -1.0), (1.0, top + slope), (0.0, top))
    front, back = (np.array([[x, y, z] for x, z in profile]) for y in (-1.0, 1.0))
    triangles = []
    for i in range(5):
        j = (i + 1) % 5
        triangles += [(front[i], front[j], back[j]), (front[i], back[j], back[i])]
    # The caps are fans from the fold, which sees the whole profile
    for i in range(3):
        triangles += [(front[4], front[i + 1], front[i]), (back[4], back[i], back[i + 1])]
    return SolidBoundary((TriangulatedWall(np.array(triangles), np.array([-2.0, 2.0] * 3)),))


@pytest.mark.parametrize("pose", [None, 0.25])
def test_a_particle_beside_a_concave_fold_leaves_the_wall_in_storage_precision(pose):
    """Pushed off the facet that it crossed, it ends closer to the next one than the rounding."""
    # Clearance of a corrected particle at a coordinate scale of 1 m
    margin = 32.0 * float(np.finfo(np.float32).eps)
    # The corrected height rounds down by 1.2e-8 m, and the next facet passes 6e-9 m below it
    top = float(np.float32(0.3)) + 1.2e-8 - margin
    boundary = _folded_block(top, slope=(margin - 6.0e-9) / 0.03)
    if pose is not None:
        boundary = PlacedSolidBoundary(boundary, _TranslatingFrame(), pose, 1.0)
    start = np.array([[-0.03, 0.1, 0.301], [-0.5, 0.1, 0.301], [0.5, 0.2, 0.4]], dtype=np.float32)
    end = np.array([[0.03, 0.1, 0.298], [-0.4, 0.1, 0.299], [0.5, 0.2, 0.41]], dtype=np.float32)
    start[:, 2] += pose or 0.0
    end[:, 2] += pose or 0.0
    result, changed, _, largest = boundary.constrain_motion(
        end, SPACING, starts=start, coordinate_scale=1.0
    )
    np.testing.assert_array_equal(changed, [True, True, False])
    np.testing.assert_array_equal(result[2], end[2])
    assert not np.any(boundary.contains(result))
    assert largest == pytest.approx(2.0e-3, abs=1.0e-5)
    # The others get the same position as without that particle
    alone, *_ = boundary.constrain_motion(end[1:], SPACING, starts=start[1:], coordinate_scale=1.0)
    np.testing.assert_array_equal(result[1:], alone)


def test_wall_points_shared_by_triangles_move_once():
    """The moved walls equal those of a motion of every corner, at a second time too."""
    corners = np.array([[x, y, z] for z in (0, 1) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))])
    parts = [part for a, b, c, d in QUADS for part in ((a, b, c), (a, c, d))]
    calls = []

    def advance(points, time, later):
        calls.append(len(points))
        return points + (later - time) * points[:, [1, 2, 0]] ** 2

    domain = SimpleNamespace(
        fvm_solver=SimpleNamespace(
            mesh_motion=SimpleNamespace(advance_wall_points=advance), time=0.0
        ),
        fvm_domain_bounds=np.array([-2.0, 3.0] * 3),
        _corners=None,
    )
    domain._shared_corners = lambda points: CoupledDomain._shared_corners(domain, points)
    for scale in (1.0, 0.7):
        triangles = scale * corners[np.array(parts)].astype(float)
        domain.vorticity_transfer = SimpleNamespace(wall_triangles=triangles)
        kept = domain._corners
        walls, _, travel = CoupledDomain._deformed_walls_at(domain, 0.1)
        assert kept is None or domain._corners is kept
        moved = advance(triangles.reshape(-1, 3), 0.0, 0.1)
        assert travel == pytest.approx(
            np.linalg.norm(moved - triangles.reshape(-1, 3), axis=1).max()
        )
        np.testing.assert_allclose(
            walls.bounds.reshape(3, 2), np.column_stack((moved.min(axis=0), moved.max(axis=0)))
        )
    assert calls == [8, 36, 8, 36]
