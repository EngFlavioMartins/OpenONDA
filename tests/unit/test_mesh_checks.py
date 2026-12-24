"""Box meshes, parts of meshes, cyclic pairs and the checks of the FVM mesh."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from openonda.fvm.config import MeshQualityConfig
from openonda.fvm.mesh.coupled import configure_cyclic_boundaries
from openonda.fvm.mesh.geometry import compute_mesh_geometry
from openonda.fvm.mesh.subset import cells_incident_to_points, extract_cells
from openonda.fvm.mesh.topology import packed_entries
from openonda.fvm.mesh.validation import (
    MeshValidationError,
    enforce_quality_thresholds,
    validate_cell_area_closure,
    validate_geometry,
    validate_single_fluid_component,
    validate_topology,
)
from openonda.fvm.mesher import box_mesh_3d, coupling_box_mesh, graded_nodes, plane_mesh

AXIS = np.linspace(0.0, 1.0, 5)  # m
HOLE = (0.25, 0.75, 0.25, 0.75, 0.25, 0.75)  # m


def _box(**options):
    return box_mesh_3d(AXIS, AXIS, AXIS, **options)


def _patch_sizes(mesh):
    return {patch["name"]: patch["n_faces"] for patch in mesh["boundary"]}


# Box meshes
def test_box_with_a_hole_is_closed_and_has_the_fluid_volume():
    mesh = _box(hole_box=HOLE, wall_patch_name="body")
    geometry = compute_mesh_geometry(mesh)
    assert validate_topology(mesh)["n_cells"] == 4**3 - 2**3
    assert validate_single_fluid_component(mesh)["fluid_components"] == 1
    assert validate_cell_area_closure(mesh, geometry)["max_normalized_area_closure_error"] < 1e-14
    assert geometry["cell_volume"].sum() == pytest.approx(1.0 - 0.5**3, rel=1e-14)
    wall = mesh["boundary"][-1]
    assert (wall["name"], wall["type"], wall["n_faces"]) == ("body", "wall", 24)
    # The area vectors of the wall point into the body, towards its centre.
    faces = slice(wall["start_face"], wall["start_face"] + wall["n_faces"])
    inward = 0.5 - geometry["face_centre"][faces]
    assert np.all(np.sum(inward * geometry["face_area_vector"][faces], axis=1) > 0.0)


def test_outer_sides_can_be_merged_separate_or_empty():
    assert _patch_sizes(_box()) == dict.fromkeys(
        ("inlet", "outlet", "ymin", "ymax", "zmin", "zmax"), 16
    )
    mesh = _box(merge_outer_patch="outer", separate_outer=("outlet",), empty_spanwise=True)
    assert _patch_sizes(mesh) == {"outer": 48, "outlet": 16, "zmin": 16, "zmax": 16}
    assert [patch["type"] for patch in mesh["boundary"]] == ["patch", "patch", "empty", "empty"]
    validate_topology(mesh)


def test_box_mesh_rejects_input_without_a_mesh():
    with pytest.raises(ValueError, match="must increase strictly"):
        box_mesh_3d(np.array([0.0, 0.5, 0.5, 1.0]), AXIS, AXIS)
    with pytest.raises(ValueError, match="not outer faces"):
        _box(separate_outer=("top",))
    with pytest.raises(ValueError):
        _box(hole_box=(0.3, 0.75, 0.25, 0.75, 0.25, 0.75))


def _step_patches(x, y):
    return np.select([x == AXIS[0], x == AXIS[-1]], ["inlet", "outlet"], default="walls")


def test_plane_mesh_of_a_step_names_the_patches_of_the_caller():
    patches = {"inlet": "patch", "outlet": "patch", "walls": "wall"}
    mesh = plane_mesh(AXIS, AXIS, 0.1, patches, _step_patches, hole=(0.0, 0.5, 0.0, 0.5))
    assert [(p["name"], p["type"], p["n_faces"]) for p in mesh["boundary"]] == [
        ("inlet", "patch", 2),
        ("outlet", "patch", 4),
        ("walls", "wall", 4 + 4 + 2),
        ("front", "empty", 12),
        ("back", "empty", 12),
    ]
    geometry = compute_mesh_geometry(mesh)
    validate_topology(mesh)
    assert validate_cell_area_closure(mesh, geometry)["max_normalized_area_closure_error"] < 1e-14
    assert geometry["cell_volume"].sum() == pytest.approx(0.75 * 0.1, rel=1e-14)
    # The area vectors of each side point out of the fluid.
    start = mesh["n_interior_faces"]
    area = geometry["face_area_vector"][start:]
    owner = geometry["cell_centre"][mesh["owners"][start:]]
    assert np.all(np.sum((geometry["face_centre"][start:] - owner) * area, axis=1) > 0.0)


def test_plane_mesh_rejects_a_patch_that_is_not_listed():
    with pytest.raises(ValueError, match="patch_of_face must return one of"):
        plane_mesh(AXIS, AXIS, 0.1, {"inlet": "patch", "outlet": "patch"}, _step_patches)


def test_graded_nodes_grow_and_join_a_short_last_cell():
    nodes = graded_nodes(1.0, -1.0, 0.1, 1.5)
    sizes = -np.diff(nodes)
    assert (nodes[0], nodes[-1]) == (1.0, pytest.approx(-1.0, rel=1e-14))
    assert sizes[:-1] == pytest.approx(0.1 * 1.5 ** np.arange(len(sizes) - 1), rel=1e-12)
    # Cells of 0.1 and 0.2 leave 0.05, less than 0.3 times the last one.
    assert graded_nodes(0.0, 0.35, 0.1, 2.0) == pytest.approx([0.0, 0.1, 0.35], rel=1e-14)
    with pytest.raises(ValueError, match="growth of at least 1"):
        graded_nodes(0.0, 1.0, 0.1, 0.5)


def test_coupling_box_fills_the_domain_around_the_body():
    bounds = (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
    body = (-0.25, 0.25, -0.25, 0.25, -0.25, 0.25)
    mesh = coupling_box_mesh(bounds, 0.25, hole_box=body)
    assert validate_topology(mesh)["n_cells"] == 8**3 - 2**3
    points = mesh["vertex_position"]
    np.testing.assert_allclose([points.min(axis=0), points.max(axis=0)], [[-1.0] * 3, [1.0] * 3])


# Topology
def _shorten_face(mesh):
    mesh["faces"] = [np.array(face) for face in mesh["faces"]]
    mesh["faces"][3] = mesh["faces"][3][:2]


def _repeat_node(mesh):
    mesh["faces"][3, 1] = mesh["faces"][3, 0]


def _use_unknown_node(mesh):
    mesh["faces"][3, 1] = len(mesh["vertex_position"])


def _turn_face_into_triangle(mesh):
    mesh["faces"] = [np.array(face) for face in mesh["faces"]]
    mesh["faces"][3] = mesh["faces"][3][:3]


def _leave_a_gap(mesh):
    mesh["boundary"][1]["start_face"] += 1


def _drop_the_last_patch(mesh):
    mesh["boundary"].pop()


def _name_a_patch_twice(mesh):
    mesh["boundary"][1]["name"] = mesh["boundary"][0]["name"]


def _connect_a_cell_to_itself(mesh):
    mesh["neighbours"][0] = mesh["owners"][0]


def _name_an_unknown_cell(mesh):
    mesh["owners"][-1] = mesh["n_cells"]


def _drop_the_owners(mesh):
    del mesh["owners"]


def _lose_a_point_coordinate(mesh):
    mesh["vertex_position"][0, 0] = np.nan


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (_shorten_face, "Face 3 has fewer than three nodes"),
        (_repeat_node, "Face 3 repeats a node"),
        (_use_unknown_node, "Face 3 contains a point index outside"),
        (_turn_face_into_triangle, "non-closed polygon edges: 2 cells"),
        (_leave_a_gap, "expected contiguous start"),
        (_drop_the_last_patch, "Boundary patches cover through face"),
        (_name_a_patch_twice, "duplicate boundary name"),
        (_connect_a_cell_to_itself, "connects a cell to itself"),
        (_name_an_unknown_cell, "Owner index outside cell range"),
        (_drop_the_owners, "missing required keys"),
        (_lose_a_point_coordinate, "non-finite coordinates"),
    ],
)
def test_damaged_topology_is_rejected_with_its_fault(damage, message):
    mesh = copy.deepcopy(_box())
    damage(mesh)
    with pytest.raises(MeshValidationError, match=message):
        validate_topology(mesh)


def test_cells_that_touch_at_an_edge_are_separate_parts():
    # Of the 4 cells of a layer, the two on a diagonal remain.
    mesh, _ = extract_cells(box_mesh_3d(AXIS[:3], AXIS[:3], AXIS[:2]), np.array([0, 3]))
    validate_topology(mesh)
    with pytest.raises(MeshValidationError, match="2 disconnected parts.* cell 0 is 1"):
        validate_single_fluid_component(mesh)


# Quality
def test_quality_of_a_box_mesh_and_its_limits():
    stretched = np.array([0.0, 0.1, 0.4])
    mesh = box_mesh_3d(stretched, AXIS, AXIS)
    report = validate_geometry(mesh, compute_mesh_geometry(mesh))
    assert report["max_non_orthogonality_deg"] == pytest.approx(0.0, abs=1e-5)
    assert report["max_skewness"] == pytest.approx(0.0, abs=1e-12)
    enforce_quality_thresholds(report, MeshQualityConfig())
    tight = MeshQualityConfig(max_aspect_ratio=1.01)
    with pytest.raises(MeshValidationError, match="max_aspect_ratio=.* exceeds configured limit"):
        enforce_quality_thresholds(report, tight)


def test_inverted_cell_is_rejected():
    mesh = _box()
    mesh["vertex_position"][mesh["cell_vertex_indices"][0]] *= -1.0
    with pytest.raises(MeshValidationError):
        validate_geometry(mesh, compute_mesh_geometry(mesh))


# Parts of a mesh
def test_packed_entries_lists_the_entries_of_the_rows():
    entries, offsets = packed_entries(np.array([0, 2, 2, 5]), np.array([2, 0, 1]))
    np.testing.assert_array_equal(entries, [2, 3, 4, 0, 1])
    np.testing.assert_array_equal(offsets, [0, 3, 5, 5])


def test_extracted_cells_keep_their_geometry():
    mesh = _box()
    centre = mesh["n_points"] // 2
    cells = cells_incident_to_points(mesh, np.array([centre]))
    assert len(cells) == 8
    part, points = extract_cells(mesh, cells[::-1])
    validate_topology(part)
    np.testing.assert_array_equal(part["vertex_position"], mesh["vertex_position"][points])
    assert _patch_sizes(part) == {"cut": 24}
    whole, cut = compute_mesh_geometry(mesh), compute_mesh_geometry(part)
    np.testing.assert_allclose(cut["cell_volume"], whole["cell_volume"][cells[::-1]], rtol=1e-14)
    np.testing.assert_allclose(cut["cell_centre"], whole["cell_centre"][cells[::-1]], rtol=1e-14)


def test_parts_of_a_mesh_need_known_cells_and_points():
    mesh = _box()
    with pytest.raises(ValueError, match="at least one cell"):
        extract_cells(mesh, np.array([], dtype=int))
    with pytest.raises(ValueError, match="outside the mesh"):
        extract_cells(mesh, np.array([mesh["n_cells"]]))
    with pytest.raises(ValueError, match="outside the mesh"):
        cells_incident_to_points(mesh, np.array([-1]))


# Cyclic patches
def _periodic_box(second="zmax", back="zmin"):
    mesh = _box()
    for patch in mesh["boundary"]:
        patch["velocity_type"] = patch["pressure_type"] = "zero_gradient"
        if patch["name"] == "zmin":
            patch.update(velocity_type="cyclic", pressure_type="cyclic", neighbour_patch=second)
        if patch["name"] == "zmax":
            patch.update(velocity_type="cyclic", pressure_type="cyclic", neighbour_patch=back)
    return mesh


def test_cyclic_faces_connect_the_cells_across_the_domain():
    mesh = _periodic_box()
    geometry = compute_mesh_geometry(mesh)
    configure_cyclic_boundaries(mesh, geometry)
    paired = np.flatnonzero(mesh["boundary_pair_face"] >= 0)
    assert len(paired) == 32
    np.testing.assert_array_equal(
        mesh["boundary_pair_face"][mesh["boundary_pair_face"][paired]], paired
    )
    connection = geometry["cell_connection_vector"][paired]
    np.testing.assert_allclose(np.abs(connection), [[0.0, 0.0, 0.25]] * 32, atol=1e-14)
    np.testing.assert_allclose(geometry["face_interpolation_weight"][paired], 0.5, rtol=1e-13)


@pytest.mark.parametrize(
    ("second", "back", "message"),
    [
        ("top", "zmin", "unknown neighbour 'top'"),
        (None, "zmin", "names no neighbour patch"),
        ("ymax", "zmin", "must use cyclic"),
        ("zmax", "ymin", "do not name each other"),
    ],
)
def test_cyclic_patch_without_a_valid_partner_is_rejected(second, back, message):
    mesh = _periodic_box(second, back)
    with pytest.raises(MeshValidationError, match=message):
        configure_cyclic_boundaries(mesh, compute_mesh_geometry(mesh))


def test_cyclic_faces_must_match_by_translation():
    mesh = _periodic_box()
    top = mesh["vertex_position"][:, 2] == 1.0
    mesh["vertex_position"][top, 0] **= 2
    with pytest.raises(MeshValidationError, match="do not match by translation"):
        configure_cyclic_boundaries(mesh, compute_mesh_geometry(mesh))
