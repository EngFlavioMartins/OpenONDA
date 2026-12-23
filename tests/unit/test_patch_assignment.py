"""Boundary faces of a mesh get the patches of the surface, and their vertices lie on them."""

from __future__ import annotations

import numpy as np
import pytest

from openonda.fvm.mesh.cartesian.boundary_faces import BoundaryFaces, patch_of_faces
from openonda.fvm.mesh.cartesian.octree import FLUID, Octree
from openonda.fvm.mesh.cartesian.patch_assignment import (
    PatchMapper,
    assign_patches,
    map_to_patches,
    project_to_surface,
)
from openonda.fvm.mesh.cartesian.surface import box_triangles
from openonda.fvm.mesh.cartesian.surface_search import PatchSurface
from openonda.fvm.mesh.cartesian.surface_smoothing import (
    SurfaceSmoother,
    inverted_points,
    untangle_projected_surface,
)
from openonda.fvm.mesh.rectilinear import box_mesh_3d
from openonda.fvm.mesh.surface_classification import SurfaceIndex
from openonda.fvm.mesh.topology import pack_rows

N = 8
H = 1.0 / N
SIDES = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")
BOUNDS = (0.0, 1.0) * 3


def _box_mesh():
    """Return a box of 8 x 8 x 8 cells with its boundary faces in random order."""
    axis = np.linspace(0.0, 1.0, N + 1)
    mesh = box_mesh_3d(axis, axis, axis)
    first = mesh["n_interior_faces"]
    order = np.arange(mesh["n_faces"])
    order[first:] = np.random.default_rng(6).permutation(order[first:])
    mesh["faces"], mesh["owners"] = np.asarray(mesh["faces"])[order], mesh["owners"][order]
    mesh["boundary"] = [{"name": "all", "start_face": first, "n_faces": len(order) - first}]
    cells = np.concatenate((mesh["owners"], mesh["neighbours"]))
    faces = np.concatenate((np.arange(len(order)), np.arange(first)))
    mesh["_cell_face_order"] = pack_rows(cells, faces, mesh["n_cells"])
    mesh["mesh_generation"] = {}
    return mesh


@pytest.fixture(scope="module")
def surface():
    octree = Octree(
        np.zeros(3),
        1.0,
        3,
        lambda lower, upper: np.full(len(lower), FLUID),
        lambda lower, upper, level: np.full(len(lower), 3),
    )
    assert len(octree.leaves) == N**3
    return PatchSurface(BOUNDS, SIDES, {}, octree.tree)


def _distance_to_sides(mesh):
    """Return the largest distance of a boundary vertex from the side of its patch."""
    points, distance = mesh["vertex_position"], 0.0
    for patch in mesh["boundary"]:
        faces = mesh["faces"][patch["start_face"] : patch["start_face"] + patch["n_faces"]]
        side = SIDES.index(patch["name"])
        gap = points[np.unique(np.concatenate(faces))][:, side // 2] - side % 2
        distance = max(distance, np.abs(gap).max())
    return distance


def test_faces_are_sorted_by_the_side_they_lie_on(surface):
    mesh = _box_mesh()
    old_faces, old_owners = mesh["faces"].copy(), mesh["owners"].copy()
    noise = np.random.default_rng(7).uniform(-0.2 * H, 0.2 * H, mesh["vertex_position"].shape)
    mesh["vertex_position"] = mesh["vertex_position"] + noise
    project_to_surface(mesh, surface)
    assign_patches(mesh, surface)
    assert [patch["name"] for patch in mesh["boundary"]] == sorted(SIDES)
    assert [patch["n_faces"] for patch in mesh["boundary"]] == 6 * [N**2]
    # The mapping onto an edge ends when a step is 1e-4 of the size of the faces.
    assert _distance_to_sides(mesh) < 1.0e-3 * H
    # The faces of the cells are the same as before.
    old, old_starts = _box_mesh()["_cell_face_order"]
    new, starts = mesh["_cell_face_order"]
    np.testing.assert_array_equal(starts, old_starts)
    np.testing.assert_array_equal(mesh["faces"][new], old_faces[old])
    first = mesh["n_interior_faces"]
    rows = np.lexsort(np.column_stack((mesh["faces"], mesh["owners"]))[first:].T)
    old_rows = np.lexsort(np.column_stack((old_faces, old_owners))[first:].T)
    np.testing.assert_array_equal(mesh["owners"][first:][rows], old_owners[first:][old_rows])


def test_vertices_between_patches_go_to_edges_and_corners(surface):
    mesh = _box_mesh()
    assign_patches(mesh, surface)
    exact = mesh["vertex_position"].copy()
    noise = np.random.default_rng(8).uniform(-0.1 * H, 0.1 * H, exact.shape)
    points = mesh["vertex_position"] = exact + noise
    boundary, patch = BoundaryFaces.of(mesh), patch_of_faces(mesh)
    n_patches = np.diff(boundary.patches_at_points(patch)[0])
    np.testing.assert_array_equal(
        np.bincount(n_patches), [(N - 1) ** 3, 6 * (N - 1) ** 2, 12 * (N - 1), 8]
    )
    only = np.zeros(len(points), dtype=bool)
    only[np.flatnonzero(n_patches == 3)[:3]] = True
    before = points.copy()
    map_to_patches(points, boundary, patch, surface, only)
    np.testing.assert_allclose(points[only], exact[only], atol=1.0e-14)
    np.testing.assert_array_equal(points[~only], before[~only])
    PatchMapper(mesh, surface).map_points()
    is_fixed = (exact == 0.0) | (exact == 1.0)
    np.testing.assert_allclose(points[is_fixed], exact[is_fixed], atol=1.0e-14)
    np.testing.assert_array_equal(points[n_patches == 0], before[n_patches == 0])


def test_smoothing_spaces_the_vertices_evenly(surface):
    mesh = _box_mesh()
    assign_patches(mesh, surface)
    exact = mesh["vertex_position"].copy()
    noise = np.random.default_rng(9).uniform(-0.3 * H, 0.3 * H, exact.shape)
    noise[np.all((exact > 0.0) & (exact < 1.0), axis=1)] = 0.0
    mesh["vertex_position"] = exact + noise
    mapper = PatchMapper(mesh, surface)
    mapper.map_points()
    error = np.abs(mesh["vertex_position"] - exact).max()
    mapper.smooth()
    assert np.abs(mesh["vertex_position"] - exact).max() < 0.6 * error
    assert _distance_to_sides(mesh) < 1.0e-12
    boundary, patch = BoundaryFaces.of(mesh), patch_of_faces(mesh)
    assert not inverted_points(mesh["vertex_position"], boundary, patch).any()


def test_a_mesh_with_other_patches_is_an_error(surface):
    with pytest.raises(ValueError, match="patches"):
        PatchMapper(_box_mesh(), surface)


# Inverted faces
def _middle_vertex(points):
    """Return the vertex in the middle of the side x = 0."""
    return int(np.flatnonzero(np.all(points == [0.0, 0.5, 0.5], axis=1))[0])


def test_a_vertex_beyond_its_neighbours_is_inverted():
    mesh = _box_mesh()
    points, boundary = mesh["vertex_position"], BoundaryFaces.of(mesh)
    assert not inverted_points(points, boundary).any()
    vertex = _middle_vertex(points)
    points[vertex, 1] += 1.5 * H
    inverted = inverted_points(points, boundary)
    assert inverted[vertex]
    assert np.all(np.linalg.norm(points[inverted] - points[vertex], axis=1) < 3.0 * H)
    none = np.zeros(len(points), dtype=bool)
    assert not inverted_points(points, boundary, active=none).any()
    # A face without area is inverted at all of its vertices.
    face = boundary.nodes[: boundary.offsets[1]]
    points[face] = points[face[0]]
    assert inverted_points(points, boundary)[face].all()


def test_untangling_moves_only_the_neighbourhood():
    mesh = _box_mesh()
    points, boundary = mesh["vertex_position"], BoundaryFaces.of(mesh)
    vertex = _middle_vertex(points)
    exact = points.copy()
    points[vertex, 1] += 1.5 * H
    index = SurfaceIndex(box_triangles(BOUNDS).reshape(-1, 3, 3))
    counts = untangle_projected_surface(points, boundary, index)
    assert counts[0] > 0
    assert counts[-1] == 0
    assert not inverted_points(points, boundary).any()
    np.testing.assert_allclose(points[exact[:, 0] == 0.0, 0], 0.0, atol=1.0e-14)
    far = np.linalg.norm(exact - exact[vertex], axis=1) > 6.0 * H
    np.testing.assert_array_equal(points[far], exact[far])


def test_smoothing_stays_in_the_tangent_plane():
    mesh = _box_mesh()
    points, boundary = mesh["vertex_position"], BoundaryFaces.of(mesh)
    vertex, exact = _middle_vertex(points), points.copy()
    points[vertex] += [0.0, 0.4 * H, -0.3 * H]
    SurfaceSmoother(points, boundary).smooth(np.array([vertex]), n_passes=3)
    np.testing.assert_allclose(points, exact, atol=1.0e-3 * H)
    assert points[vertex, 0] == pytest.approx(0.0, abs=1.0e-16)
