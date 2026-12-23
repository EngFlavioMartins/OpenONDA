"""Wall vertices of a Cartesian mesh lie on the body, its rims and the sides of the box."""

from __future__ import annotations

import numpy as np
import pytest
import pyvista as pv
import vtk
from vtk.util.numpy_support import vtk_to_numpy

from openonda.fvm.io.vtk_exporter import build_grid
from openonda.fvm.mesh.cartesian.feature_facets import shared_point, sharp_facets
from openonda.fvm.mesh.rectilinear import box_mesh_3d
from openonda.fvm.mesh.surface_classification import SurfaceIndex
from openonda.fvm.mesh.validation import find_intersecting_cells
import openonda.fvm.mesher as msh

BOUNDS = (-1.2, 1.2, -1.2, 1.2, -1.2, 1.2)
SIDES = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")
RADIUS, HALF_HEIGHT = 0.4, 0.4


def _triangles(surface):
    surface = surface.triangulate()
    return np.asarray(surface.points, dtype=float)[surface.regular_faces]


CUBE = _triangles(pv.Cube())


# Cells with crossing faces
@pytest.mark.parametrize("size", [1.0, 1.0e-4])
def test_crossing_cells_are_those_of_vtk(size):
    axis = np.linspace(0.0, 1.0, 9)
    mesh = box_mesh_3d(axis, axis, 0.1 * axis)
    noise = np.random.default_rng(1).normal(size=mesh["vertex_position"].shape)
    mesh["vertex_position"] = size * (mesh["vertex_position"] + noise * [0.03, 0.03, 0.003])
    grid = build_grid(mesh)
    validator = vtk.vtkCellValidator()
    validator.SetInputData(grid)
    validator.Update()
    state = vtk_to_numpy(validator.GetOutput().GetCellData().GetArray("ValidityState"))
    crossing = np.flatnonzero(np.asarray(state).astype(int) & (2 | 4))
    assert len(crossing) > 0
    np.testing.assert_array_equal(find_intersecting_cells(grid), crossing)


# Flat facets with a sharp rim
def test_flat_faces_with_a_sharp_rim_are_facets():
    assert sharp_facets(_triangles(pv.Icosphere(radius=1.0, nsub=3))) == []
    facets = sharp_facets(_triangles(pv.Cylinder(radius=1.0, height=0.5, resolution=32)))
    caps = [facet for facet in facets if abs(facet.normal[0]) > 0.999999 and facet.offset < 0.5]
    np.testing.assert_allclose(sorted(facet.offset for facet in caps), [0.25, 0.25])
    np.testing.assert_allclose([facet.width for facet in caps], 2.0, rtol=0.01)
    sides = sharp_facets(CUBE, np.zeros(len(CUBE), dtype=int))
    assert len(sides) == 6
    assert all(facet.region == 0 and len(facet.index.triangles) == 2 for facet in sides)


def test_shared_point_is_on_the_edge_or_corner_of_the_facets():
    facets = {tuple(np.round(facet.normal).astype(int)): facet for facet in sharp_facets(CUBE)}
    right, back, top, left = (facets[n] for n in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0)))
    point = np.array([0.4, 0.3, 0.2])
    np.testing.assert_allclose(shared_point(point, [right], 1.0), [0.5, 0.3, 0.2])
    np.testing.assert_allclose(shared_point(point, [right, back], 1.0), [0.5, 0.5, 0.2])
    np.testing.assert_allclose(shared_point(point, [right, back, top], 1.0), [0.5, 0.5, 0.5])
    # Beyond the end of the edge the nearest point is its corner.
    np.testing.assert_allclose(
        shared_point(np.array([0.4, 0.3, 0.9]), [right, back], 1.0), [0.5, 0.5, 0.5]
    )
    assert shared_point(point, [right, left], 1.0) is None


# Complete meshes
@pytest.fixture(scope="module", params=["cylinder", "box"])
def built(request, tmp_path_factory):
    surface = {
        "cylinder": pv.Cylinder(
            radius=RADIUS, height=2 * HALF_HEIGHT, direction=(0, 0, 1), resolution=48
        ),
        "box": pv.Cube(x_length=0.8, y_length=0.8, z_length=0.8),
    }[request.param].triangulate()
    path = tmp_path_factory.mktemp("surface") / "body.stl"
    surface.save(path)
    mesher = msh.CartesianMesher(
        domain=msh.BoxDomain(BOUNDS, msh.BoxPatches(*SIDES)),
        surfaces=(msh.STLSurface(path, patch="body"),),
        max_cell_size=0.4,
        boundary_cell_size=0.1,
    )
    return request.param, _triangles(surface), mesher.build()


def _patch_points(mesh, name):
    patch = next(item for item in mesh["boundary"] if item["name"] == name)
    faces = mesh["faces"][patch["start_face"] : patch["start_face"] + patch["n_faces"]]
    return mesh["vertex_position"][np.unique(np.concatenate(faces))]


def test_wall_vertices_are_on_the_body(built):
    _, triangles, mesh = built
    distance = SurfaceIndex.build(triangles).indexed_nearest_points(_patch_points(mesh, "body"))[1]
    assert distance.max() < 1.0e-12
    record = mesh["mesh_generation"]["surface_constraint"]
    assert record["max_distance_after"] < 1.0e-12 < record["max_distance_before"]
    assert record["column_translation_relaxation"] > 0.0


def test_the_rims_of_the_body_carry_vertices(built):
    body, _, mesh = built
    points = np.abs(_patch_points(mesh, "body"))
    on_cap = points[:, 2] > HALF_HEIGHT - 1.0e-7
    if body == "box":
        on_side = np.isclose(points, HALF_HEIGHT, rtol=0.0, atol=1.0e-7)
        on_edge = on_side.sum(axis=1) >= 2
        assert np.count_nonzero(on_side.all(axis=1)) == 8
    else:
        on_edge = on_cap & (np.hypot(points[:, 0], points[:, 1]) > 0.99 * RADIUS)
    assert on_cap.any() and np.count_nonzero(on_edge) >= 24


def test_the_outer_boundary_is_on_the_sides_of_the_box(built):
    mesh = built[2]
    for side, name in enumerate(SIDES):
        np.testing.assert_array_equal(_patch_points(mesh, name)[:, side // 2], BOUNDS[side])
    assert mesh["mesh_generation"]["surface_constraint"]["outer_domain_planes_constrained"]


def test_no_cell_has_crossing_faces(built):
    assert len(find_intersecting_cells(build_grid(built[2]))) == 0
