"""Cells of the Cartesian mesher at the edges between walls and along the whole boundary."""

from __future__ import annotations

import numpy as np
import pytest

from openonda.fvm.mesh.cartesian.boundary_faces import (
    BoundaryFaces,
    corner_mean,
    face_normal,
    patch_of_faces,
)
from openonda.fvm.mesh.cartesian.edge_extraction import extract_edges
from openonda.fvm.mesh.cartesian.wrapper_layer import add_wrapper_layer
from openonda.fvm.mesh.geometry import compute_mesh_geometry
from openonda.fvm.mesh.rectilinear import box_mesh_3d
from openonda.fvm.mesh.topology import build_cell_face_csr, unpack_faces
from openonda.fvm.mesh.validation import validate_topology

SHAPE = (4, 5, 6)
SIDES = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")


def _box(name_of=None):
    """Return a box of 4 x 5 x 6 unit cells, as the mesher hands it over.

    ``name_of`` gives a boundary face at a point with a normal the name of its
    patch; by default every side of the box is one patch.
    """
    mesh = box_mesh_3d(*(np.arange(n + 1.0) for n in SHAPE))
    points = mesh["vertex_position"]
    first = mesh["n_interior_faces"]
    faces = np.asarray(mesh["faces"])
    names = []
    for nodes in faces[first:]:
        axis = int(np.argmax(np.abs(face_normal(points, nodes))))
        centre = corner_mean(points, nodes)
        side = SIDES[2 * axis + int(centre[axis] > 0.0)]
        names.append(side if name_of is None else name_of(side, *centre))
    order = np.argsort(names, kind="stable")
    mesh["faces"][first:] = faces[first:][order]
    mesh["owners"][first:] = mesh["owners"][first:][order]
    unique, starts, counts = np.unique(
        np.array(names)[order], return_index=True, return_counts=True
    )
    mesh["boundary"] = [
        {"name": str(name), "start_face": int(first + start), "n_faces": int(count)}
        for name, start, count in zip(unique, starts, counts, strict=True)
    ]
    mesh["_cell_face_order"] = build_cell_face_csr(
        mesh["owners"], mesh["neighbours"], mesh["n_cells"], mesh["n_faces"]
    )
    for name in ("cell_vertex_indices", "cell_type_code", "cell_face_indices", "cell_face_offset"):
        mesh.pop(name, None)
    mesh["cell_levels"] = np.arange(mesh["n_cells"]) % 3
    mesh["cell_sizes"] = np.ones(mesh["n_cells"])
    mesh["mesh_generation"] = {}
    return mesh


def _half_of_xmin(side, x, y, z):
    return "half" if side == "xmin" and y > 2.0 else side


def _one_face_of_xmin(side, x, y, z):
    return "face" if side == "xmin" and 2.0 < y < 3.0 and 2.0 < z < 3.0 else side


def _check(mesh, volume=np.prod(SHAPE)):
    """Check the topology and the volumes, and that each cell lists its faces."""
    validate_topology(mesh)
    geometry = compute_mesh_geometry(mesh)
    assert geometry["cell_volume"].min() > 0.0
    np.testing.assert_allclose(geometry["cell_volume"].sum(), volume, rtol=1e-12)
    expected, offsets = build_cell_face_csr(
        mesh["owners"], mesh["neighbours"], mesh["n_cells"], mesh["n_faces"]
    )
    listed, starts = mesh["_cell_face_order"]
    np.testing.assert_array_equal(starts, offsets)
    cell = np.repeat(np.arange(mesh["n_cells"]), np.diff(starts))
    np.testing.assert_array_equal(listed[np.lexsort((listed, cell))], expected)
    return geometry


def _patch_points(mesh, name):
    patch = next(patch for patch in mesh["boundary"] if patch["name"] == name)
    faces = mesh["faces"][patch["start_face"] : patch["start_face"] + patch["n_faces"]]
    return np.unique(np.concatenate(faces))


# Layer along the boundary
def test_box_gets_cells_at_its_faces_edges_and_corners():
    mesh, (a, b, c) = _box(), SHAPE
    add_wrapper_layer(mesh)
    record = mesh["mesh_generation"]["wrapper_layer"]
    assert record["cells_at_faces"] == 2 * (a * b + b * c + c * a)
    assert record["cells_at_edges"] == 4 * (a + b + c)
    assert record["cells_at_corners"] == 8
    assert record["joined_patches"] == []
    assert len(set(record["walls"].values())) == 6
    _check(mesh)
    n_new = mesh["n_cells"] - a * b * c
    assert n_new == sum(record[f"cells_at_{place}"] for place in ("faces", "edges", "corners"))
    np.testing.assert_array_equal(mesh["boundary_layer_index"] == 0, np.arange(120 + n_new) >= 120)
    assert len(mesh["cell_levels"]) == len(mesh["cell_sizes"]) == mesh["n_cells"]


def test_inner_vertices_keep_their_numbers_and_move_by_half_a_cell():
    mesh = _box()
    old = mesh["vertex_position"].copy()
    add_wrapper_layer(mesh)
    upper = np.array(SHAPE)
    expected = np.clip(old, 0.5, upper - 0.5)
    np.testing.assert_allclose(mesh["vertex_position"][: len(old)], expected, atol=1e-12)
    # The boundary stays where it was.
    boundary = np.unique(np.concatenate([_patch_points(mesh, name) for name in SIDES]))
    on_side = (mesh["vertex_position"] == 0.0) | (mesh["vertex_position"] == upper)
    assert on_side[boundary].any(axis=1).all()


@pytest.mark.parametrize("name", SIDES)
def test_columns_join_the_points_of_a_patch_with_their_inner_partners(name):
    mesh = _box()
    add_wrapper_layer(mesh)
    outer, inner = mesh["_wrapper_columns"][name]
    np.testing.assert_array_equal(outer, _patch_points(mesh, name))
    axis, is_upper = divmod(SIDES.index(name), 2)
    step = np.zeros(3)
    step[axis] = -0.5 if is_upper else 0.5
    points = mesh["vertex_position"]
    np.testing.assert_allclose(points[inner] - points[outer], np.tile(step, (len(outer), 1)))


@pytest.mark.parametrize("groups", [(), (("xmin", "half"),)])
def test_patches_in_one_plane_form_one_wall(groups):
    mesh, plain = _box(_half_of_xmin), _box()
    add_wrapper_layer(mesh, patch_groups=groups)
    add_wrapper_layer(plain)
    record = mesh["mesh_generation"]["wrapper_layer"]
    assert record["joined_patches"] == ([] if groups else [["half", "xmin"]])
    assert record["walls"]["half"] == record["walls"]["xmin"]
    assert record["cells_at_edges"] == 4 * sum(SHAPE)
    _check(mesh)
    n_old = np.prod(np.array(SHAPE) + 1)
    np.testing.assert_allclose(
        mesh["vertex_position"][:n_old], plain["vertex_position"][:n_old], atol=1e-12
    )


def test_one_wall_has_no_cells_at_edges():
    mesh = _box()
    add_wrapper_layer(mesh, patch_groups=(SIDES,))
    record = mesh["mesh_generation"]["wrapper_layer"]
    assert record["cells_at_edges"] == record["cells_at_corners"] == 0
    assert mesh["n_cells"] == np.prod(SHAPE) + record["cells_at_faces"]
    _check(mesh)


def test_more_than_three_patches_at_a_vertex_form_one_wall():
    def quarters(side, x, y, z):
        return f"{side} {int(y > 2.0)}{int(z > 3.0)}" if side == "xmin" else side

    mesh = _box(quarters)
    add_wrapper_layer(mesh)
    walls = mesh["mesh_generation"]["wrapper_layer"]["walls"]
    assert len({walls[name] for name in walls if name.startswith("xmin")}) == 1
    assert len(set(walls.values())) == 6
    _check(mesh)


@pytest.mark.parametrize("stage", [add_wrapper_layer, extract_edges])
def test_open_boundary_is_an_error(stage):
    mesh = _box()
    mesh["boundary"].pop()
    mesh["faces"] = mesh["faces"][: -np.prod(SHAPE[:2])]
    with pytest.raises(ValueError, match="without exactly two faces"):
        stage(mesh)


# Division of the cells at the edges
def test_box_with_one_patch_per_side_keeps_its_cells():
    mesh = _box()
    old = {tuple(sorted(face)) for face in np.asarray(mesh["faces"]).tolist()}
    extract_edges(mesh)
    assert set(mesh["mesh_generation"]["edge_extraction"].values()) == {0}
    assert {tuple(sorted(face)) for face in np.asarray(mesh["faces"]).tolist()} == old
    assert mesh["n_cells"] == np.prod(SHAPE)
    _check(mesh)


def test_face_between_two_edges_of_a_line_is_divided_with_its_cell():
    mesh = _box(_one_face_of_xmin)
    extract_edges(mesh)
    record = mesh["mesh_generation"]["edge_extraction"]
    # The cell has five quadrilaterals and two triangles as bases of its pyramids.
    assert record == {
        "divided_interior_faces": 0,
        "divided_boundary_faces": 1,
        "divided_cells": 1,
        "pyramids": 7,
    }
    assert mesh["n_cells"] == np.prod(SHAPE) + 6
    assert mesh["n_points"] == np.prod(np.array(SHAPE) + 1) + 1
    np.testing.assert_array_equal(mesh["vertex_position"][-1], (0.5, 2.5, 2.5))
    triangles = next(patch for patch in mesh["boundary"] if patch["name"] == "face")
    assert triangles["n_faces"] == 2
    geometry = _check(mesh)
    np.testing.assert_allclose(geometry["cell_volume"][-7:].sum(), 1.0)
    np.testing.assert_array_equal(mesh["cell_levels"][-7:], mesh["cell_levels"][-7])


def test_interior_face_with_sides_on_two_walls_at_a_flat_edge_is_divided():
    # A row of faces along the edge of xmin and ymin. The faces between the cells of this row
    # touch the line between "row" and xmin and have a side on ymin. At both ends of the row,
    # the face to the next row has one side on that line and one on zmin or zmax.
    def row_of_xmin(side, x, y, z):
        return "row" if side == "xmin" and y < 1.0 else side

    mesh = _box(row_of_xmin)
    n_interior = mesh["n_interior_faces"]
    extract_edges(mesh)
    record = mesh["mesh_generation"]["edge_extraction"]
    assert record["divided_interior_faces"] == SHAPE[2] - 1 + 2
    assert record["divided_boundary_faces"] == 0
    assert record["divided_cells"] == SHAPE[2] + 2
    # Two sides of each cell of the row become four triangles, and one of the cells beside it.
    assert record["pyramids"] == SHAPE[2] * 12 + 2 * 9
    assert mesh["n_interior_faces"] > n_interior
    _check(mesh)


def test_grouped_patches_are_not_divided():
    mesh = _box(_one_face_of_xmin)
    extract_edges(mesh, patch_groups=(("xmin", "face"),))
    assert mesh["n_cells"] == np.prod(SHAPE)


def test_polygon_between_two_edges_is_divided_from_its_centre():
    mesh = _box(_one_face_of_xmin)
    # A fifth corner in the middle of one side of the face, which the face below shares.
    points = np.vstack((mesh["vertex_position"], (0.0, 2.5, 2.0)))
    faces, start, end = [], (0.0, 2.0, 2.0), (0.0, 3.0, 2.0)
    ends = {int(np.flatnonzero((points == corner).all(axis=1))[0]) for corner in (start, end)}
    for face in np.asarray(mesh["faces"]).tolist():
        for i, node in enumerate(face):
            if {node, face[i - 1]} == ends:
                face.insert(i, len(points) - 1)
                break
        faces.append(np.array(face))
    mesh["vertex_position"], mesh["n_points"], mesh["faces"] = points, len(points), faces
    extract_edges(mesh)
    assert mesh["mesh_generation"]["edge_extraction"]["divided_boundary_faces"] == 2
    patch = next(patch for patch in mesh["boundary"] if patch["name"] == "face")
    assert patch["n_faces"] == 5
    centre = mesh["vertex_position"][len(points)]
    np.testing.assert_allclose(centre, (0.0, 2.5, 2.5), atol=1e-12)
    _check(mesh)


def test_both_stages_together_keep_the_box():
    mesh = _box(_one_face_of_xmin)
    # Long cells keep the inner vertices away from the centre of the divided cell.
    mesh["vertex_position"][:, 0] *= 4.0
    extract_edges(mesh)
    add_wrapper_layer(mesh)
    _check(mesh, volume=4.0 * np.prod(SHAPE))


# Topology of the boundary
def test_first_face_beside_an_edge_runs_from_its_lower_to_its_higher_vertex():
    boundary = BoundaryFaces.of(_box())
    first, second = boundary.faces_beside_edges()
    for edge, (low, high) in enumerate(boundary.edge_nodes):
        for face, pair in ((first[edge], (low, high)), (second[edge], (high, low))):
            nodes = boundary.nodes_of(face).tolist()
            assert pair in zip(nodes, nodes[1:] + nodes[:1], strict=True)


def test_edges_are_found_by_their_vertices():
    boundary = BoundaryFaces.of(_box())
    low, high = boundary.edge_nodes.T
    expected = np.arange(len(low))
    np.testing.assert_array_equal(boundary.edge_between(low, high), expected)
    np.testing.assert_array_equal(boundary.edge_between(high, low), expected)
    assert boundary.edge_between(low[:1], low[:1]) == -1


def test_unpacked_faces_are_a_table_only_with_equal_widths():
    nodes = np.arange(12)
    np.testing.assert_array_equal(unpack_faces(nodes, np.arange(0, 13, 4)), nodes.reshape(3, 4))
    mixed = unpack_faces(nodes, np.array([0, 3, 7, 12]))
    assert [face.tolist() for face in mixed] == [[0, 1, 2], [3, 4, 5, 6], [7, 8, 9, 10, 11]]


def test_patches_of_the_faces_follow_the_boundary():
    mesh = _box()
    counts = [patch["n_faces"] for patch in mesh["boundary"]]
    np.testing.assert_array_equal(np.bincount(patch_of_faces(mesh)), counts)
