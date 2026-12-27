"""Queries of triangulated walls against exact distances, and the wall projection of particles."""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest

from openonda.coupler.clearance_grid import points_along_edges
from openonda.coupler.geometry import SolidBoundary, TriangulatedWall
from openonda.coupler.triangle_grid import TriangleGrid
from openonda.vpm.wall_errors import WallCorrectionTooLargeError

BOUNDS = np.array([-2.0, 2.0] * 3)
QUADS = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 4, 7, 3))


def _box_triangles(half_size, centre=(0.0, 0.0, 0.0)):
    """Triangles of a solid box, with normals into the solid."""
    signs = np.array([[x, y, z] for z in (-1, 1) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    corners = signs * np.asarray(half_size) + centre
    parts = [part for a, b, c, d in QUADS for part in ((a, b, c), (a, c, d))]
    triangles = np.array([corners[list(part)] for part in parts])
    return triangles[:, ::-1]


def _box(half_size, centre=(0.0, 0.0, 0.0)):
    return TriangulatedWall(_box_triangles(half_size, centre), BOUNDS)


def _box_distance(points, half_size, centre=(0.0, 0.0, 0.0)):
    """Exact signed distance to a box."""
    excess = np.abs(points - centre) - half_size
    outside = np.linalg.norm(np.maximum(excess, 0.0), axis=1)
    return outside + np.minimum(excess.max(axis=1), 0.0)


@pytest.fixture
def two_boxes():
    return SolidBoundary((_box((0.5, 0.4, 0.3)), _box((0.2, 0.2, 0.2), (1.2, 0.0, 0.0))))


def test_queries_of_two_boxes_equal_the_exact_distance(two_boxes):
    points = np.random.default_rng(1).uniform(-1.9, 1.9, size=(5000, 3))
    exact = np.minimum(
        _box_distance(points, (0.5, 0.4, 0.3)),
        _box_distance(points, (0.2, 0.2, 0.2), (1.2, 0.0, 0.0)),
    )
    np.testing.assert_allclose(two_boxes.signed_distance(points), exact, atol=1.0e-12)
    assert np.array_equal(two_boxes.contains(points), exact < 0.0)
    near = two_boxes.signed_distance_near(points, 0.1)
    assert np.array_equal(np.isfinite(near), exact < 0.1)
    np.testing.assert_allclose(two_boxes.bounds, [-0.5, 1.4, -0.4, 0.4, -0.3, 0.3])


def test_closest_surface_points_lie_on_the_nearest_body(two_boxes):
    points = np.array([[0.9, 0.0, 0.0], [0.6, 0.0, 0.0], [0.0, 0.0, 0.29], [0.5, 0.1, 0.05]])
    closest, normals = two_boxes.closest_surface(points)
    np.testing.assert_allclose(
        closest, [[1.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.3], [0.5, 0.1, 0.05]], atol=1e-12
    )
    # The last point lies on the wall; all normals point into the fluid
    np.testing.assert_allclose(normals, [[-1, 0, 0], [1, 0, 0], [0, 0, 1], [1, 0, 0]], atol=1e-12)


def test_wall_points_count_as_solid_only_on_request(two_boxes):
    on_wall = np.array([[0.5, 0.1, 0.05]])
    assert two_boxes.contains(on_wall, include_boundary=True)[0]
    assert not two_boxes.contains(on_wall)[0]


def test_points_outside_the_domain_are_fluid(two_boxes):
    outside = np.array([[3.0, 0.0, 0.0]])
    assert np.isinf(two_boxes.signed_distance(outside)[0])
    assert not two_boxes.contains(outside)[0]


def test_segments_enter_a_thin_plate_and_leave_it_without_an_entry():
    plate = SolidBoundary((_box((0.5, 0.5, 0.001)),))
    starts = np.array([[0.0, 0.1, 0.5], [0.0, 0.1, 0.0], [0.0, 0.1, 0.5], [0.8, 0.0, 0.5]])
    ends = np.array([[0.0, 0.1, -0.5], [0.0, 0.1, 0.5], [0.2, 0.1, 0.5], [0.8, 0.0, -0.5]])
    fraction, normals = plate.first_intersections(starts, ends)
    np.testing.assert_allclose(fraction, [0.499, np.inf, np.inf, np.inf])
    np.testing.assert_allclose(normals[0], [0.0, 0.0, 1.0])
    assert plate.segments_cross_wall(starts, ends).tolist() == [True, False, False, False]
    with pytest.raises(ValueError, match="matching"):
        plate.first_intersections(starts, ends[:2])


@pytest.mark.parametrize("shared_edge", [False, True])
def test_first_entries_find_the_nearest_of_all_triangles(shared_edge):
    rng = np.random.default_rng(3)
    triangles = np.concatenate(
        [_box_triangles((0.1, 0.1, 0.1), centre) for centre in rng.uniform(-0.9, 0.9, (30, 3))]
    )
    normals = np.cross(triangles[:, 2] - triangles[:, 0], triangles[:, 1] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    starts = rng.uniform(-1.2, 1.2, size=(500, 3))
    ends = rng.uniform(-1.2, 1.2, size=(500, 3))
    if shared_edge:
        # Through the middle of the diagonal that two triangles of a face share
        middle = triangles[rng.integers(0, len(triangles) // 2, 500) * 2][:, [0, 2]].mean(axis=1)
        ends = 2.0 * middle - starts
    fraction, entered = TriangleGrid(triangles, normals).first_entries(starts, ends)

    delta = ends - starts
    approach = delta @ normals.T
    reach = np.einsum("nti,ti->nt", triangles[:, 0][None] - starts[:, None], normals)
    with np.errstate(divide="ignore", invalid="ignore"):
        time = np.where(approach < 0.0, reach / approach, np.inf)
    hit = starts[:, None] + np.where(np.isfinite(time), time, 0.0)[..., None] * delta[:, None]
    inside = np.ones(time.shape, dtype=bool)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        side = np.cross((triangles[:, b] - triangles[:, a])[None], hit - triangles[:, a])
        inside &= np.einsum("nti,ti->nt", side, normals) <= 1.0e-10
    time = np.where(inside & (time >= 0.0) & (time <= 1.0), time, np.inf)
    np.testing.assert_allclose(fraction, time.min(axis=1), atol=1.0e-7)
    assert np.array_equal(entered >= 0, np.isfinite(fraction))
    assert np.count_nonzero(entered >= 0) > 100


def test_points_along_edges_include_both_ends():
    edges = np.array([[[0, 0, 0], [1, 0, 0]], [[0, 1, 0], [0, 1, 0.1]]], dtype=float)
    points = points_along_edges(edges, 0.3)
    np.testing.assert_allclose(points[:5, 0], [0.0, 0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(points[5:], [[0, 1, 0], [0, 1, 0.1]])
    assert points_along_edges(np.empty((0, 2, 3)), 0.3).shape == (0, 3)


def test_a_particle_that_passed_through_a_plate_returns_to_its_side():
    plate = SolidBoundary((_box((0.5, 0.5, 0.001)),))
    starts = np.array([[0.0, 0.0, 0.01], [0.1, 0.0, 0.01]], dtype=np.float32)
    positions = np.array([[0.0, 0.0, -0.01], [0.1, 0.0, 0.02]], dtype=np.float32)
    result, changed, displacement, maximum = plate.constrain_motion(positions, 0.1, starts=starts)
    assert changed.tolist() == [True, False]
    assert 0.001 < result[0, 2] < 0.0011
    assert result.dtype == np.float32
    assert np.array_equal(result[1], positions[1])
    np.testing.assert_allclose(displacement, [[0.0, 0.0, 0.011]], atol=1.0e-5)
    assert maximum == pytest.approx(0.011, abs=1.0e-5)


def test_too_large_a_wall_correction_is_an_error():
    box = SolidBoundary((_box((0.5, 0.5, 0.5)),))
    inside = np.array([[0.0, 0.0, 0.45]])
    with pytest.raises(WallCorrectionTooLargeError, match="Reduce the time step"):
        box.constrain_motion(inside, 0.1)
    result, _, _, _ = box.constrain_motion(inside, 0.1, allowance=0.05)
    assert not box.contains(result)[0]


@pytest.mark.parametrize(
    ("triangles", "bounds", "message"),
    [
        (np.empty((0, 3, 3)), BOUNDS, "nonempty"),
        (np.full((1, 3, 3), np.nan), BOUNDS, "finite"),
        (np.array([[[0, 0, 0], [1, 0, 0], [2, 0, 0]]], dtype=float), BOUNDS, "area"),
        (_box_triangles((1, 1, 1)), np.array([0.0, 0.0, 0.0, 1.0, 0.0, 1.0]), "increasing"),
    ],
)
def test_impossible_walls_are_refused(triangles, bounds, message):
    with pytest.raises(ValueError, match=message):
        TriangulatedWall(triangles, bounds)


def test_queries_must_be_finite():
    with pytest.raises(ValueError, match="finite"):
        _box((0.5, 0.5, 0.5)).signed_distance(np.array([[np.nan, 0.0, 0.0]]))


def test_results_do_not_change_when_the_caller_writes_into_them():
    wall = _box((0.5, 0.5, 0.5))
    points = np.array([[1.0, 0.0, 0.0]])
    wall.signed_distance(points)[0] = 7.0
    assert wall.signed_distance(points)[0] == pytest.approx(0.5)


def test_a_replaced_wall_is_freed_without_the_garbage_collector():
    # A deforming body gets a new wall in every interval, which holds hundreds of MB.
    points = np.random.default_rng(3).uniform(-1.9, 1.9, size=(200, 3))
    gc.collect()
    gc.disable()
    try:
        earlier = []
        for step in range(4):
            wall = SolidBoundary((_box((0.5, 0.4, 0.3 + 0.01 * step)),))
            wall.signed_distance_near(points, 0.1)
            wall.contains(points)
            wall.closest_surface(points)
            earlier.append(weakref.ref(wall.bodies[0]))
        assert [reference() is not None for reference in earlier] == [False, False, False, True]
    finally:
        gc.enable()
