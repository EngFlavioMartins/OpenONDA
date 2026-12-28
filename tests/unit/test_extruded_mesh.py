"""Meshes of prisms from a plane section of a volume mesh."""

from __future__ import annotations

import numpy as np
import pytest
import pyvista as pv

from openonda.fvm.mesh.cartesian.extrusion import _Section, extrude_mesh_section
from openonda.fvm.mesh.geometry import compute_mesh_geometry
from openonda.fvm.mesh.rectilinear import box_mesh_3d
import openonda.fvm.mesher as msh

LEVELS = (0.0, 0.5, 2.0)


def _domain(names, x=4.0, y=3.0):
    return msh.BoxDomain((0.0, x, 0.0, y, 0.0, 2.0), msh.BoxPatches(*names))


def _slab():
    """Return 4 x 3 x 2 unit cells with data."""
    mesh = box_mesh_3d(np.arange(5.0), np.arange(4.0), np.arange(3.0))
    for name in ("cell_sizes", "cell_levels", "boundary_layer_index"):
        mesh[name] = np.arange(24)
    return mesh


def _polygons(points, *polygons):
    points = np.column_stack((np.array(points, dtype=float), np.zeros(len(points))))
    offsets = np.cumsum([0, *map(len, polygons)])
    return _Section(points, np.concatenate(polygons), offsets, np.arange(len(polygons)))


SQUARES = ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1))


def test_section_of_a_box_becomes_prisms():
    names = ("in", "out", "side", "side", "ends", "ends")
    mesh = extrude_mesh_section(_slab(), coordinate=1.3, levels=LEVELS, domain=_domain(names))
    geometry = compute_mesh_geometry(mesh)
    assert (mesh["n_cells"], mesh["n_points"]) == (24, 60)
    np.testing.assert_allclose(np.sort(geometry["cell_volume"]), np.repeat((0.5, 1.5), 12))
    patches = {patch["name"]: patch for patch in mesh["boundary"]}
    assert [patch["n_faces"] for patch in patches.values()] == [6, 6, 16, 24]
    for name, normal in (("in", (-1, 0, 0)), ("out", (1, 0, 0))):
        first = patches[name]["start_face"]
        vectors = geometry["face_area_vector"][first : first + 6]
        np.testing.assert_allclose(vectors.sum(axis=0), 6.0 * np.array(normal), atol=1e-12)
    # Each prism has the data of the cell in which its polygon lies, in all layers.
    source = compute_mesh_geometry(_slab())["cell_centre"][mesh["cell_levels"]]
    np.testing.assert_allclose(source[:, :2], geometry["cell_centre"][:, :2])
    np.testing.assert_allclose(source[:, 2], 1.5)


def test_boundary_moves_onto_the_nearest_side_of_its_patch():
    mesh = _slab()
    names = ("far", "far", "far", "far", "low", "high")
    result = extrude_mesh_section(
        mesh, coordinate=0.5, levels=LEVELS, domain=_domain(names, x=4.2, y=2.9)
    )
    x, y, _ = result["vertex_position"].T
    assert (x.min(), x.max(), y.min(), y.max()) == (0.0, 4.2, 0.0, 2.9)
    # The corners lie on both sides, the other points of a side keep their places along it.
    assert np.any((x == 4.2) & (y == 2.9))
    np.testing.assert_allclose(np.unique(x[y == 2.9]), [0.0, 1.0, 2.0, 3.0, 4.2])


@pytest.mark.parametrize(
    ("levels", "message"),
    [
        ((0.0,), "finite increasing"),
        ((0.0, np.nan, 2.0), "finite increasing"),
        ((0.0, 1.0, 1.0, 2.0), "strictly increasing"),
        ((0.0, 1.0), "span the requested domain"),
    ],
)
def test_levels_have_to_increase_over_the_height_of_the_domain(levels, message):
    names = ("a", "b", "c", "d", "e", "f")
    with pytest.raises(ValueError, match=message):
        extrude_mesh_section(_slab(), coordinate=0.5, levels=levels, domain=_domain(names))


def test_section_has_to_cut_the_mesh():
    names = ("a", "b", "c", "d", "e", "f")
    with pytest.raises(ValueError, match="inside the source mesh"):
        extrude_mesh_section(_slab(), coordinate=2.0, levels=LEVELS, domain=_domain(names))


# Polygons
def test_edges_are_numbered_as_they_appear():
    ends, polygons = _polygons(SQUARES, (0, 1, 4, 3), (1, 2, 5, 4)).edges()
    np.testing.assert_array_equal(ends, [(0, 1), (1, 4), (4, 3), (3, 0), (1, 2), (2, 5), (5, 4)])
    np.testing.assert_array_equal(
        polygons, [(0, -1), (0, 1), (0, -1), (0, -1), (1, -1), (1, -1), (1, -1)]
    )


def test_overlapping_polygons_are_refused():
    with pytest.raises(ValueError, match="overlap"):
        _polygons(SQUARES, (0, 1, 4, 3), (4, 5, 2, 1)).edges()
    with pytest.raises(ValueError, match="More than two"):
        _polygons(SQUARES, (0, 1, 4, 3), (1, 2, 5, 4), (4, 1, 0)).edges()


def test_coincident_points_and_collapsed_polygons_are_removed():
    points = (*SQUARES, (1 + 1e-12, 0), (3, 0), (3, 1e-16))
    section = _polygons(points, (0, 1, 6, 4, 3), (4, 5, 2, 1), (2, 7, 8), (7, 8, 2, 2))
    merged = section._merged()
    np.testing.assert_array_equal(merged.cells, [0, 1])
    np.testing.assert_array_equal(np.diff(merged.offsets), [4, 4])
    np.testing.assert_allclose(merged._doubled_areas(), 2.0)
    with pytest.raises(ValueError, match="collapsed the whole section"):
        _polygons(points, (2, 7, 8))._merged()


# Whole mesher
def test_extruded_cylinder(tmp_path):
    shape = pv.Cylinder(radius=0.5, height=8.0, resolution=32, direction=(0, 0, 1))
    shape.triangulate().clean().save(tmp_path / "cylinder.stl")
    surface = msh.STLSurface(tmp_path / "cylinder.stl", patch="cylinder")
    patches = msh.BoxPatches("in", "out", "side", "side", "low", "high")
    options = {
        "domain": msh.BoxDomain((-1.6, 1.6, -1.6, 1.6, -0.8, 0.8), patches),
        "surfaces": (surface,),
        "max_cell_size": 0.4,
        "surface_may_cross_domain_boundary": True,
    }
    domain = msh.BoxDomain((-1.6, 1.6, -1.6, 1.6, 0.0, 1.0), patches)
    levels = (0.0, 0.25, 1.0)
    with pytest.raises(ValueError, match="needs a PatchRefinement"):
        msh.ExtrudedCartesianMesher(msh.CartesianMesher(**options), domain, levels).build()
    source = msh.CartesianMesher(
        **options, patch_refinements=(msh.PatchRefinement("cylinder", 0.2),)
    )
    seen = []
    mesh = msh.ExtrudedCartesianMesher(source, domain, levels).build(on_generated=seen.append)
    assert seen[0] is mesh
    volume = compute_mesh_geometry(mesh)["cell_volume"]
    polygon_area = 0.5 * 32 * 0.5**2 * np.sin(2.0 * np.pi / 32)
    assert volume.sum() == pytest.approx(3.2**2 - polygon_area, rel=0.01)
    wall = next(patch for patch in mesh["boundary"] if patch["name"] == "cylinder")
    assert wall["type"] == "wall"
    record = mesh["mesh_generation"]
    assert record["section_coordinate"] == 0.1
    assert record["section_cells"] * 2 == mesh["n_cells"]
    assert record["source_workflow"]["requested_sizes"][-1]["name"] == "patch:cylinder"
