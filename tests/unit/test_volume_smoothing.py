"""Smoothing and untangling of the cells of the Cartesian mesher."""

from __future__ import annotations

import numpy as np
import pytest

from openonda.fvm.mesh.cartesian.feasible_region import (
    FeasibleRegion,
    _corners_in_order,
    _runs,
    _sort_again,
    centre_of_feasible_region,
)
from openonda.fvm.mesh.cartesian.vertex_search import best_position, position_inside
from openonda.fvm.mesh.cartesian.volume_smoothing import (
    _BOUNDARY,
    _FIXED,
    _INNER,
    _cells_around,
    _split_cells,
    _VolumeSmoother,
    smooth_volume,
)
from openonda.fvm.mesh.geometry import compute_mesh_geometry
from openonda.fvm.mesh.rectilinear import box_mesh_3d
from openonda.fvm.mesh.topology import build_cell_face_csr

N_CELLS = 4
CENTRE = np.array([0.5, 0.5, 0.5])


def _box():
    """Return a cube of 4 x 4 x 4 unit cells around the origin, as the mesher hands it over."""
    planes = np.linspace(-2.0, 2.0, N_CELLS + 1)
    mesh = box_mesh_3d(planes, planes, planes)
    faces, offsets = build_cell_face_csr(
        mesh["owners"], mesh["neighbours"], mesh["n_cells"], mesh["n_faces"]
    )
    mesh["faces"] = [np.asarray(face) for face in mesh["faces"]]
    mesh["_cfmesh_cell_face_order"] = np.split(faces, offsets[1:-1])
    mesh["mesh_generation"] = {}
    return mesh


def _cube_triangles():
    """Return the sides of the unit cube as triangles with inward normals."""
    triangles = []
    for axis in range(3):
        for side in (0.0, 1.0):
            corners = np.array([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
            face = np.insert(corners, axis, side, axis=1)
            for triangle in (face[[0, 1, 2]], face[[0, 2, 3]]):
                a, b, c = triangle
                is_inward = np.dot(np.cross(b - a, c - a), CENTRE - a) > 0.0
                triangles.append(triangle if is_inward else triangle[::-1])
    return np.array(triangles)


def _volumes(point, triangles):
    a, b, c = triangles.transpose(1, 0, 2)
    return np.einsum("ij,ij->i", np.cross(b - a, c - a), point - a) / 6.0


def _nearest_vertex(mesh, position):
    return int(np.argmin(np.linalg.norm(mesh["vertex_position"] - position, axis=1)))


# Position of one vertex
@pytest.mark.parametrize("start", [(0.5, 0.5, 0.5), (0.1, 0.9, 0.2), (3.0, 0.5, 0.5)])
def test_best_position_in_a_cube_is_its_centre(start):
    np.testing.assert_allclose(best_position(_cube_triangles(), start), CENTRE, atol=1e-3)


def test_best_position_scales_with_the_triangles():
    small = np.array(best_position(1e-3 * _cube_triangles() + 5.0, (5.0, 5.0, 5.0)))
    np.testing.assert_allclose((small - 5.0) / 1e-3, CENTRE, atol=1e-3)


def test_vertex_of_triangles_without_extent_stays():
    assert best_position(np.ones((4, 3, 3)), (1.0, 2.0, 3.0)) == (1.0, 2.0, 3.0)


@pytest.mark.parametrize("start", [(-0.2, 0.5, 0.5), (1.4, 1.4, 1.4), (0.0, 0.0, 0.0)])
def test_vertex_moves_to_the_inner_side_of_all_triangles(start):
    triangles = _cube_triangles()
    assert _volumes(np.array(start), triangles).min() <= 0.0
    assert _volumes(np.array(position_inside(triangles, start)), triangles).min() > 0.0


def test_vertex_inside_stays():
    assert position_inside(_cube_triangles(), (0.3, 0.6, 0.5)) == (0.3, 0.6, 0.5)


# Feasible region
def test_planes_cut_a_box():
    region = FeasibleRegion(np.zeros(3), np.ones(3))
    region.cut(np.array([0.25, 0.0, 0.0]), np.array([2.0, 0.0, 0.0]))
    points = np.array(region.points)
    assert len(points) == 8
    np.testing.assert_allclose(points.min(axis=0), (0.25, 0.0, 0.0))
    np.testing.assert_allclose(points.max(axis=0), 1.0)
    # The corner at (1, 1, 1) is cut off by a triangle.
    region.cut(np.array([1.0, 1.0, 0.5]), -np.ones(3))
    points = np.array(region.points)
    assert len(points) == 10
    assert points.sum(axis=1).max() == pytest.approx(2.5)


def test_plane_through_corners_adds_no_points():
    region = FeasibleRegion(np.zeros(3), np.ones(3))
    region.cut(np.zeros(3), np.array([1.0, -1.0, 0.0]))
    assert len(region.points) == 6
    region.cut(np.zeros(3), np.array([1.0, 0.0, 0.0]))
    assert len(region.points) == 6


def test_region_vanishes_behind_a_plane():
    region = FeasibleRegion(np.zeros(3), np.ones(3))
    region.cut(np.array([2.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    assert region.points == []


def test_centre_of_the_feasible_region():
    triangles, start = _cube_triangles(), np.array([4.0, 4.0, 4.0])
    np.testing.assert_allclose(centre_of_feasible_region(triangles, start), CENTRE, atol=1e-14)


def test_centre_of_an_empty_region_is_the_start():
    x, y, z = np.eye(3)
    start = np.array([7.0, 8.0, 9.0])
    # Two parallel triangles, each on the outer side of the other.
    triangles = np.array([(x * 0, x, y), (z, z + y, z + x)])[:, ::-1]
    np.testing.assert_array_equal(centre_of_feasible_region(triangles, start), start)


def test_corners_follow_the_edges_of_a_polygon():
    assert _corners_in_order([(4, 7), (2, 4), (9, 2), (7, 9)]) == [4, 7, 9, 2]
    assert _corners_in_order([(4, 7), (2, 4), (9, 2)]) is None


def test_runs_join_across_the_end_of_the_ring():
    assert _runs([True, False, True, True, False, True]) == [1, 0, 2, 2, 0, 1]
    assert _runs([True] * 3) == [1] * 3


def test_only_the_run_with_the_farthest_corner_stays_cut():
    side, distance = [0, 1, 0, 1], [-1e-15, 1.0, -0.5, 1.0]
    _sort_again([0, 1, 2, 3], side, distance)
    assert side == [2, 1, 0, 1]
    side = [0, 2, 1, 2, 2]
    _sort_again([0, 1, 2, 3, 4], side, [-1.0, 0.0, 1.0, 0.0, 0.0])
    assert side == [0, 2, 1, 1, 2]


# Split of cells
def test_split_cells_fill_the_volume():
    smoother = _VolumeSmoother(_box())
    is_split = np.ones(N_CELLS**3, dtype=bool)
    tets = _split_cells(smoother.mesh, smoother.geometry, is_split)
    a, b, c, d = tets.points[tets.corners].transpose(1, 0, 2)
    volume = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6.0
    assert len(volume) == 24 * N_CELLS**3
    assert volume.min() > 0.0
    assert volume.sum() == pytest.approx(4.0**3)
    assert np.count_nonzero(tets.kind == _INNER) == 3**3
    assert np.count_nonzero(tets.kind == _BOUNDARY) == 5**3 - 3**3
    assert not np.any(tets.kind == _FIXED)


def test_vertices_on_the_rim_of_the_split_cells_stay():
    mesh = _box()
    smoother = _VolumeSmoother(mesh)
    centre = _nearest_vertex(mesh, (0.0, 0.0, 0.0))
    at_centre = np.array([centre in face for face in mesh["faces"]])
    first = np.zeros(mesh["n_faces"], dtype=bool)
    first[np.flatnonzero(at_centre)[0]] = True
    cells = _cells_around(smoother.mesh, first, 0)
    tets = _split_cells(smoother.mesh, smoother.geometry, cells)
    position = np.abs(tets.points[: len(tets.vertices)])
    is_inner = tets.kind[: len(tets.vertices)] == _INNER
    assert np.all(position[is_inner].max(axis=1) < 2.0)
    assert np.any(tets.kind == _FIXED)
    everything = _cells_around(smoother.mesh, first, 3)
    assert everything.all()
    assert 0 < np.count_nonzero(cells) < len(cells)


# Whole meshes
def test_uniform_mesh_stays():
    mesh = _box()
    before = mesh["vertex_position"].copy()
    smooth_volume(mesh)
    np.testing.assert_allclose(mesh["vertex_position"], before, atol=1e-14)
    assert mesh["mesh_generation"]["volume_smoothing"] == {
        "bad_faces": [0, 0],
        "faces_of_low_quality": [0],
        "final_bad_faces": 0,
        "final_faces_of_low_quality": 0,
    }


def test_inverted_cells_are_repaired_without_moving_the_surface():
    mesh = _box()
    moved = _nearest_vertex(mesh, (0.0, 0.0, 0.0))
    mesh["vertex_position"][moved] = 1.7, 1.6, 1.5
    smoother = _VolumeSmoother(mesh)
    assert np.any(smoother.bad_faces())
    on_side = np.abs(mesh["vertex_position"]).max(axis=1) == 2.0
    before = mesh["vertex_position"][on_side]
    assert smoother.untangle()[-1] == 0
    np.testing.assert_array_equal(mesh["vertex_position"][on_side], before)
    assert compute_mesh_geometry(mesh)["cell_volume"].min() > 0.2


def test_surface_moves_when_the_inside_cannot_repair_a_cell():
    mesh = _box()
    corner = _nearest_vertex(mesh, (2.0, 2.0, 2.0))
    mesh["vertex_position"][corner] = 0.9, 0.9, 0.9
    smooth_volume(mesh)
    trace = mesh["mesh_generation"]["volume_smoothing"]
    assert trace["bad_faces"][0] > 0
    assert trace["final_bad_faces"] == 0
    assert np.all(mesh["vertex_position"][corner] > 1.0)
    assert compute_mesh_geometry(mesh)["cell_volume"].min() > 0.0


def test_oblique_faces_are_of_low_quality():
    mesh = _box()
    mesh["vertex_position"][:, 0] += 2.5 * mesh["vertex_position"][:, 2]
    smoother = _VolumeSmoother(mesh)
    assert not np.any(smoother.bad_faces())
    # The shear tilts the faces between neighbours in x and z by 68 degrees.
    is_normal_to_y = np.abs(smoother.geometry.area_vector[:, 1]) > 0.5
    is_interior = np.arange(mesh["n_faces"]) < mesh["n_interior_faces"]
    np.testing.assert_array_equal(smoother.skewed_faces(), is_interior & ~is_normal_to_y)
