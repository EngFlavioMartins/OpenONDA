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
    assert np.array_equal(np.isfinite(near), below)
    assert np.allclose(near[below], exact[below], rtol=0.0, atol=1.0e-12)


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
