"""Near-wall distance of a solid boundary and the centroid fan of wall polygons."""

from __future__ import annotations

import numpy as np
import pyvista

from openonda.coupler.geometry import SolidBoundary, TriangulatedWall


def test_near_distance_equals_the_distance_below_the_margin():
    sphere = pyvista.Sphere(radius=0.5, theta_resolution=40, phi_resolution=40).triangulate()
    triangles = sphere.points[sphere.faces.reshape(-1, 4)[:, 1:]]
    bounds = np.array([-2.0, 2.0, -2.0, 2.0, -2.0, 2.0])
    boundary = SolidBoundary((TriangulatedWall(triangles, bounds),))
    points = np.random.default_rng(1).uniform(-1.0, 1.0, size=(4000, 3))
    margin = 0.1
    exact = boundary.signed_distance(points)
    near = boundary.signed_distance_near(points, margin)
    below = exact < margin
    assert np.array_equal(near < np.inf, below)
    # Deeper than the margin in the solid only the side is promised.
    given = below & (near > -np.inf)
    assert np.all(given[np.abs(exact) < margin])
    assert np.allclose(near[given], exact[given], rtol=0.0, atol=1.0e-12)


def _wavy_body(points):
    """Radius of a closed body with ridges, valleys and saddles."""
    x, y, z = points.T
    return 0.5 + 0.08 * np.sin(7.0 * x) * np.cos(6.0 * y) * np.sin(5.0 * z + 1.0)


def test_nearest_triangles_settle_the_side_of_edges_and_corners():
    sphere = pyvista.Sphere(radius=1.0, theta_resolution=24, phi_resolution=24).triangulate()
    corners = np.asarray(sphere.points, dtype=np.float64)
    corners *= _wavy_body(corners)[:, None]
    # The normals of the wall faces point into the solid.
    triangles = corners[sphere.faces.reshape(-1, 4)[:, [1, 3, 2]]]
    wall = TriangulatedWall(triangles, np.array([-2.0, 2.0] * 3))
    direction = np.random.default_rng(4).normal(size=(6000, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    points = direction * (_wavy_body(direction) + np.linspace(-0.05, 0.05, 6000))[:, None]
    exact = wall.signed_distance(points)

    distance, decided = wall._face_side(points)
    assert np.mean(decided) > 0.95
    np.testing.assert_allclose(distance[decided], exact[decided], rtol=0.0, atol=1.0e-13)


def test_clearance_grid_never_exceeds_the_wall_distance():
    sphere = pyvista.Sphere(radius=0.3, theta_resolution=40, phi_resolution=40).triangulate()
    triangles = np.asarray(sphere.points, dtype=np.float64)[sphere.faces.reshape(-1, 4)[:, 1:]]
    wall = TriangulatedWall(triangles[:, ::-1], np.array([-1.0, 1.0] * 3))
    points = np.random.default_rng(5).uniform(-1.0, 1.0, size=(4000, 3))
    grid = wall._clearance
    distance, same_side = grid.lookup(points)
    cell = np.floor((points - grid._lower) / grid._size)
    exact = wall.signed_distance(grid._lower + (cell + 0.5) * grid._size)

    assert np.all(same_side)
    assert np.array_equal(np.sign(distance), np.sign(exact))
    assert np.all(np.abs(distance) <= np.abs(exact) + 1.0e-13)
    assert np.mean(np.abs(distance) > 0.7 * np.abs(exact)) > 0.9


def test_wall_corners_that_differ_by_round_off_are_one_point():
    cube = pyvista.Box(bounds=(-0.5, 0.5, -0.5, 0.5, -0.5, 0.5), level=4).triangulate()
    triangles = cube.points[cube.faces.reshape(-1, 4)[:, 1:]].astype(np.float64)
    # Split the edge between the first two triangles that share the point: one of them gets a
    # corner a few round-off units away, and a triangle without area fills the gap.
    point = triangles[0, 0].copy()
    shifted = point + np.array([2.0e-16, 0.0, 1.0e-16])
    cracked = triangles.copy()
    cracked[0, 0] = shifted
    sliver = np.array([[triangles[0, 1], shifted, point]])
    bounds = np.array([-2.0, 2.0, -2.0, 2.0, -2.0, 2.0])
    wall = TriangulatedWall(np.concatenate((cracked, sliver)), bounds)
    plain = TriangulatedWall(triangles, bounds)
    rng = np.random.default_rng(3)
    starts = point + rng.normal(scale=0.1, size=(2000, 3))
    ends = point + rng.normal(scale=0.1, size=(2000, 3))

    assert wall.solid_in_surface_bounds == plain.solid_in_surface_bounds
    assert np.allclose(
        wall.first_intersections(starts, ends)[0], plain.first_intersections(starts, ends)[0]
    )
    assert np.allclose(wall.signed_distance(starts), plain.signed_distance(starts), atol=1.0e-12)
