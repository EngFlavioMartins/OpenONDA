"""Near-wall distance of a solid boundary and the centroid fan of wall polygons."""

from __future__ import annotations

import numpy as np
import pyvista

from openonda.coupler.geometry import SolidBoundary, TriangulatedWall
from openonda.fvm.coupling.coupler_interface import _face_rows, _fan_triangles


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


def _reference_fan(vertices, faces):
    triangles = []
    for nodes in faces:
        polygon = vertices[nodes[nodes >= 0]]
        centre = polygon.mean(axis=0)
        for index in range(len(polygon)):
            triangle = np.array([centre, polygon[index], polygon[(index + 1) % len(polygon)]])
            if np.linalg.norm(np.cross(triangle[1] - centre, triangle[2] - centre)) > 0.0:
                triangles.append(triangle)
    return np.asarray(triangles).reshape(-1, 3, 3)


def test_centroid_fan_follows_the_polygon_order():
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.5, 0.5, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [3.0, 0.0, 0.0],
        ]
    )
    faces = np.array(
        [
            [0, 1, 2, 3, -1, -1],
            [1, 5, 6, 2, 4, -1],
            [1, 4, 2, -1, -1, -1],
            [5, 7, 7, 6, -1, -1],
            [0, -1, -1, -1, -1, -1],
        ]
    )
    result = _fan_triangles(vertices, faces)
    assert result.shape == _reference_fan(vertices, faces).shape
    assert np.allclose(result, _reference_fan(vertices, faces), rtol=0.0, atol=1.0e-14)


def test_centroid_fan_without_polygons_is_empty():
    assert _fan_triangles(np.zeros((3, 3)), np.empty((0, 4), dtype=np.int64)).shape == (0, 3, 3)


def test_face_rows_pad_faces_of_different_length():
    faces = [
        np.array([0, 1, 2, 3]),
        np.array([1, 4, 2]),
        np.array([4, 5, 6, 2, 1]),
        np.array([7, 8, 9]),
    ]
    rows = _face_rows(faces, [(0, 2), (3, 4)])
    assert rows.tolist() == [[0, 1, 2, 3], [1, 4, 2, -1], [7, 8, 9, -1]]
    table = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], dtype=np.int32)
    assert _face_rows(table, [(1, 3)]).tolist() == [[4, 5, 6, 7], [8, 9, 10, 11]]
    assert _face_rows(table, []).shape[0] == 0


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
