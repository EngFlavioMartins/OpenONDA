"""Settings, stages and records of the Cartesian mesher."""

from __future__ import annotations

import json

import numpy as np
import pytest
import pyvista as pv

from openonda.fvm.io.mesh_storage import save_native_mesh
from openonda.fvm.mesh.cache import REMESH_VARIABLE, StoredMeshMismatchError
from openonda.fvm.mesh.cartesian.report import GenerationReport
from openonda.fvm.mesh.cartesian.surface_regions import SurfaceRegions, merge_patches
from openonda.fvm.mesh.cartesian.template import validate_first_boundary
from openonda.fvm.mesh.construction import build_or_load_mesh
from openonda.fvm.mesh.rectilinear import box_mesh_3d
from openonda.fvm.mesh.topology import unpack_faces
import openonda.fvm.mesher as msh

SIDES = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")
DOMAIN = msh.BoxDomain((-1.6, 1.6, -1.6, 1.6, -1.6, 1.6), msh.BoxPatches(*SIDES))


def _surface(directory, shape, name):
    shape.triangulate().clean().save(directory / f"{name}.stl")
    return msh.STLSurface(directory / f"{name}.stl", patch=name)


@pytest.fixture(scope="module")
def ball(tmp_path_factory):
    return _surface(tmp_path_factory.mktemp("ball"), pv.Icosphere(radius=0.5, nsub=2), "ball")


@pytest.fixture(scope="module")
def column(tmp_path_factory):
    shape = pv.Cylinder(radius=0.5, height=8.0, resolution=24, direction=(0, 0, 1))
    return _surface(tmp_path_factory.mktemp("column"), shape, "column")


def _mesher(*surfaces, **options):
    settings = {"domain": DOMAIN, "surfaces": surfaces, "max_cell_size": 0.4}
    return msh.CartesianMesher(**(settings | options))


# Settings
@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"max_cell_size": 0.0}, "max_cell_size must be finite and positive"),
        ({"boundary_cell_size": 0.5}, "must not exceed max_cell_size"),
        ({"boundary_cell_size": 0.1, "min_cell_size": 0.2}, "must not exceed boundary_cell_size"),
        ({"inside_centre_tolerance": 0.5}, "inside_centre_tolerance"),
        ({"inside_centre_tolerance": float("nan")}, "inside_centre_tolerance"),
        ({"cell_size_anchor": 0.5}, "must not exceed max_cell_size"),
        ({"cell_size_anchor": 0.15, "boundary_cell_size": 0.2}, "power-of-two multiple"),
        ({"cell_size_anchor": 0.3, "boundary_cell_size": 0.35}, "exceeds the background"),
        ({"patch_refinements": (msh.PatchRefinement("wing", 0.1),)}, r"unknown patches: \['wing"),
        ({"patch_refinements": (msh.PatchRefinement("ball", 0.1),) * 2}, "unique patches"),
        ({"refinements": (msh.BoxRefinement("wake", (0, 2, 0, 1, 0, 1), 0.1),)}, "'wake' must lie"),
        ({"domain": msh.BoxDomain((0, 3, -1, 1, -1, 1), DOMAIN.patches)}, "strictly inside domain"),
        ({"domain": msh.BoxDomain(DOMAIN.bounds, msh.BoxPatches(*["ball"] * 6))}, "distinct"),
    ],
)
def test_wrong_settings_are_refused(ball, options, message):
    with pytest.raises(ValueError, match=message):
        _mesher(ball, **options)


def test_surfaces_are_needed_and_have_their_own_patches(ball):
    with pytest.raises(ValueError, match="at least one"):
        _mesher()
    with pytest.raises(ValueError, match="must be unique"):
        _mesher(ball, ball)
    with pytest.raises(TypeError, match="surfaces must contain only STLSurface"):
        _mesher("ball.stl")
    outside = msh.BoxDomain((2.0, 3.0, 2.0, 3.0, 2.0, 3.0), DOMAIN.patches)
    with pytest.raises(ValueError, match="does not overlap"):
        _mesher(ball, domain=outside, surface_may_cross_domain_boundary=True)


def test_anchor_sets_the_sizes_and_the_lattice_of_the_box(ball):
    domain = msh.BoxDomain((-1.7, 1.6, -1.6, 1.61, -1.6, 1.6), DOMAIN.patches)
    mesher = _mesher(ball, domain=domain, max_cell_size=0.45, cell_size_anchor=0.1)
    assert mesher.background_cell_size == mesher.boundary_cell_size == 0.4
    assert mesher.requested_domain is domain
    np.testing.assert_allclose(mesher.domain.bounds, (-2.0, 1.6, -1.6, 2.0, -1.6, 1.6))


def test_coupled_box_keeps_its_lattice_and_grows_to_whole_cells(ball):
    # With 21 cells along x the middle of the box is the middle of a cell.
    domain = msh.BoxDomain((-5.0, 5.5, -5.0, 5.0, -5.0, 5.0), msh.BoxPatches.coupled())
    mesher = _mesher(ball, domain=domain, max_cell_size=0.5)
    assert mesher.cell_size_anchor == 0.5
    np.testing.assert_allclose(mesher.domain.bounds, (-5.25, 5.75, -5.0, 5.0, -5.0, 5.0))


def test_sizes_in_boxes_are_smaller_than_requested_without_an_anchor(ball):
    requests = {
        "boundary_cell_size": 0.2,
        "min_cell_size": 0.05,
        "refinements": (msh.BoxRefinement("wake", (0, 1, 0, 1, 0, 1), 0.1),),
        "patch_refinements": (msh.PatchRefinement("ball", 0.1),),
    }
    sizes = {size.name: size for size in _mesher(ball, **requests).size_reports()}
    assert list(sizes) == ["background", "boundary", "minimum", "wake", "patch:ball"]
    assert [size.level for size in sizes.values()] == [0, 1, 3, 3, 2]
    assert sizes["wake"].effective == pytest.approx(0.05)
    mesher = _mesher(ball, cell_size_anchor=0.05, **requests)
    assert [size.level for size in mesher.size_reports()] == [0, 1, 3, 2, 2]
    # Round-off of a request does not halve the cells.
    assert mesher.effective_cell_size(0.3 / 3.0) == pytest.approx(0.1)
    assert mesher.effective_cell_size(0.19) == pytest.approx(0.1)


# Regions of a surface
def test_regions_end_at_sharp_edges_and_at_the_box(column):
    regions = SurfaceRegions.of((column,), (-1.0, 1.0, -1.0, 1.0, -5.0, 5.0), set())
    names = ("column", "column region 1", "column region 2")
    assert regions.patches == {"column": names}
    assert sum(len(regions.triangles[name]) for name in names) == len(column.triangles)
    side = max(regions.triangles.values(), key=len)
    assert np.ptp(side[:, :, 2]) == pytest.approx(8.0)
    # The end caps lie outside a shorter box.
    regions = SurfaceRegions.of((column,), (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0), set())
    assert regions.patches == {"column": ("column",)}
    np.testing.assert_array_equal(regions.triangles["column"], column.triangles)
    with pytest.raises(ValueError, match="reserved for a surface region"):
        SurfaceRegions.of((column,), (-1.0, 1.0, -1.0, 1.0, -5.0, 5.0), {names[1]})


def test_merged_regions_have_the_patch_of_their_surface():
    mesh = box_mesh_3d(*(np.arange(3.0) for _ in range(3)))
    for patch, name in zip(
        mesh["boundary"], ("body region 1", "zmax", "body", "a", "body region 2", "b"), strict=True
    ):
        patch["name"] = name
    owners, first = mesh["owners"].copy(), {p["name"]: p["start_face"] for p in mesh["boundary"]}
    mesh["_cell_face_order"] = (np.arange(mesh["n_faces"]), np.zeros(1))
    regions = {"body": ("body", "body region 1", "body region 2"), "other": ("other",)}
    merge_patches(mesh, SurfaceRegions(regions, {}, {}).merged_names)
    patches = [(patch["name"], patch["n_faces"]) for patch in mesh["boundary"]]
    assert patches == [("a", 4), ("b", 4), ("body", 12), ("zmax", 4)]
    start = mesh["boundary"][2]["start_face"]
    for i, name in enumerate(("body region 1", "body", "body region 2")):
        np.testing.assert_array_equal(
            mesh["owners"][start + 4 * i : start + 4 * i + 4], owners[first[name] :][:4]
        )


# Box
def test_edges_between_sides_of_one_patch_are_kept(ball):
    domain = msh.BoxDomain(DOMAIN.bounds, msh.BoxPatches("in", *["far"] * 5))
    mesh = _mesher(ball, domain=domain).build(stop_after="edgeExtraction")
    points = mesh["vertex_position"]
    corners = np.all(np.isclose(np.abs(points), 1.6), axis=1)
    assert np.count_nonzero(corners) == 8
    assert [patch["name"] for patch in mesh["boundary"]] == ["ball", "far", "in"]


# First mesh
def test_first_mesh_must_not_touch_itself_at_an_edge():
    mesh = box_mesh_3d(*(np.arange(3.0) for _ in range(3)))
    validate_first_boundary(mesh)
    # Two unit cubes with a common edge.
    corners = np.array([(0, 4, 6, 2), (1, 3, 7, 5), (0, 1, 5, 4), (2, 6, 7, 3), (0, 2, 3, 1)])
    corners = np.concatenate((corners, [(4, 5, 7, 6)]))
    points = (np.arange(8)[:, np.newaxis] >> np.arange(3) & 1).astype(float)
    points, nodes = np.unique(
        np.concatenate((points, points + [1.0, 1.0, 0.0])), axis=0, return_inverse=True
    )
    faces = nodes.ravel()[np.concatenate((corners, corners + 8))]
    mesh = {
        "vertex_position": points,
        "faces": unpack_faces(faces.ravel(), np.arange(0, 49, 4)),
        "n_interior_faces": 0,
    }
    with pytest.raises(ValueError, match="edge without exactly two faces"):
        validate_first_boundary(mesh)


# Builds
def test_build_records_its_sizes_and_checks(ball):
    mesher = _mesher(ball, boundary_cell_size=0.2, domain=DOMAIN)
    seen = []
    assert mesher.report is None
    mesh = mesher.build(on_generated=lambda raw: seen.append(raw["n_cells"]))
    assert seen == [mesh["n_cells"]]
    assert {patch["name"]: patch["type"] for patch in mesh["boundary"]} == {
        "ball": "wall",
        **dict.fromkeys(SIDES, "patch"),
    }
    assert not [name for name in mesh if name.startswith("_")]
    generation = json.loads(json.dumps(mesh["mesh_generation"]))
    report = generation["cartesian_report"]
    assert isinstance(mesher.report, GenerationReport)
    assert report["sizes"] == generation["requested_sizes"]
    assert report["surface_hashes"] == [mesher.surfaces[0].sha256]
    quality = report["diagnostics"]["quality"]
    assert quality["surface_conformance"]["ball"]["max_vertex_distance"] < 1e-12
    assert quality["patch_areas"]["xmin"] == pytest.approx(3.2**2)
    cells = report["diagnostics"]["cell_types"]
    assert cells["hexahedra"] + cells["polyhedra"] == mesh["n_cells"]
    layer = np.count_nonzero(mesh["boundary_layer_index"] >= 0)
    assert cells["boundary_layer_cells"] == layer > 0


def test_build_can_stop_after_a_stage(ball):
    mesher = _mesher(ball)
    seen = []
    mesh = mesher.build(stop_after="patchAssignment", on_generated=seen.append)
    assert seen[0] is mesh
    assert [patch["name"] for patch in mesh["boundary"]] == sorted(["ball", *SIDES])
    assert "boundary_layer_index" not in mesh
    assert mesher.report is None
    with pytest.raises(ValueError, match="Unknown stage 'smoothing'"):
        mesher.build(stop_after="smoothing")


def test_stored_mesh_is_used_for_the_same_input_only(tmp_path, ball, monkeypatch):
    path = tmp_path / "mesh.npz"
    built, stored = build_or_load_mesh(_mesher(ball), cache_path=path)
    assert not stored
    save_native_mesh(built, path)
    loaded, stored = build_or_load_mesh(_mesher(ball), cache_path=path)
    assert stored
    np.testing.assert_array_equal(loaded["vertex_position"], built["vertex_position"])
    np.testing.assert_array_equal(loaded["owners"], built["owners"])

    finer = _mesher(ball, boundary_cell_size=0.2)
    with pytest.raises(StoredMeshMismatchError, match=REMESH_VARIABLE):
        build_or_load_mesh(finer, cache_path=path)
    monkeypatch.setenv(REMESH_VARIABLE, "1")
    rebuilt, stored = build_or_load_mesh(finer, cache_path=path)
    assert not stored and rebuilt["n_cells"] > built["n_cells"]
    monkeypatch.delenv(REMESH_VARIABLE)

    path.write_bytes(b"not a mesh")
    again, stored = build_or_load_mesh(_mesher(ball), cache_path=path)
    assert not stored and again["n_cells"] == built["n_cells"]
