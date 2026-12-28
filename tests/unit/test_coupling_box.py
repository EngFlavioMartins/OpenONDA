"""Plane sides with rectangular cells around the mesh of a coupled FVM domain."""

from __future__ import annotations

import numpy as np
import pytest

from openonda.fvm.mesh.cartesian.coupling_box import MARGIN_CELLS, CouplingBox
from openonda.fvm.mesh.geometry import compute_mesh_geometry
from openonda.fvm.mesh.rectilinear import box_mesh_3d
from openonda.fvm.mesh.validation import validate_topology

SIZE = 0.5
BODY = (-0.5, 0.5, -0.5, 0.5, -0.5, 0.5)
BOUNDS = (-5.0, 5.0, -5.0, 5.0, -5.0, 5.0)
PATCHES = ("far", "outflow", "far", "far", "far", "far")
CROSSING = (-0.5, 0.5, -0.5, 0.5, -9.0, 9.0)


def _coupling_box(body=BODY, coupling_sides=(0,), patches=PATCHES):
    return CouplingBox.around(BOUNDS, SIZE, patches, coupling_sides, [body])


def _mesh(box):
    """Return a mesh of the enlarged box, as the mesher hands it over."""
    grids = []
    for axis in range(3):
        lower, upper = box.enlarged_bounds[2 * axis : 2 * axis + 2]
        grids.append(np.linspace(lower, upper, round((upper - lower) / SIZE) + 1))
    mesh = box_mesh_3d(*grids, merge_outer_patch="cut")
    mesh["_first_points"] = mesh["vertex_position"].copy()
    mesh["_wrapper_columns"] = {}
    mesh["mesh_generation"] = {}
    for name in ("cell_levels", "cell_sizes", "boundary_layer_index"):
        mesh[name] = np.arange(mesh["n_cells"])
    return mesh


# Sides
def test_sides_are_exact_unless_a_surface_crosses_them():
    box = _coupling_box()
    assert (box.exact_sides, box.crossed_sides) == ((0, 1, 2, 3, 4, 5), ())
    margin = MARGIN_CELLS * SIZE
    np.testing.assert_allclose(
        box.enlarged_bounds, np.array(BOUNDS) + margin * np.tile((-1.0, 1.0), 3)
    )
    box = _coupling_box(CROSSING)
    assert (box.exact_sides, box.crossed_sides) == ((0, 1, 2, 3), (4, 5))
    assert box.enlarged_bounds[4:] == BOUNDS[4:]


def test_surface_must_not_cross_or_approach_an_exact_side():
    with pytest.raises(ValueError, match=r"\['zmin'\] are crossed by a surface"):
        _coupling_box(CROSSING, coupling_sides=(0, 4))
    # Eight background cells away is far enough, whatever the rounding.
    _coupling_box((-1.0, 0.5, -0.5, 0.5, -0.5, 0.5))
    with pytest.raises(ValueError, match="exact box side xmin"):
        _coupling_box((-1.01, 0.5, -0.5, 0.5, -0.5, 0.5))


# Return to the lattice
def test_points_near_exact_sides_return_to_the_first_mesh():
    box = _coupling_box(CROSSING)
    mesh = _mesh(box)
    first = mesh["_first_points"]
    offset = np.array([0.02, 0.03, 0.04])
    mesh["vertex_position"] = first + offset
    record = box.restore(mesh)
    moved = mesh["vertex_position"] - first
    depth = np.min([first[:, 0] + 5.0, 5.0 - first[:, 0], first[:, 1] + 5.0, 5.0 - first[:, 1]], 0)
    height = 5.0 - np.abs(first[:, 2])
    near, far = depth <= 2.0 * SIZE, depth >= 6.0 * SIZE
    np.testing.assert_allclose(moved[near, :2], 0.0, atol=1e-14)
    np.testing.assert_allclose(moved[near & (height >= 3.0 * SIZE)], 0.0, atol=1e-14)
    np.testing.assert_allclose(moved[near & (height <= SIZE), 2], offset[2])
    np.testing.assert_allclose(moved[far], np.broadcast_to(offset, moved[far].shape))
    assert record["restored_points"] == np.count_nonzero(near)
    assert record["blended_points"] == np.count_nonzero(~near & ~far)
    assert record["max_restored_displacement"] == pytest.approx(0.04)


def test_points_of_the_wall_layer_follow_their_inner_partners():
    box = _coupling_box(CROSSING)
    mesh = _mesh(box)
    first = mesh["_first_points"]
    # Two points above the crossed side zmax, near xmin and in the middle.
    inner = [
        int(np.argmin(np.linalg.norm(first - place, axis=1)))
        for place in ((-5.0, 0.0, 4.5), (1.0, 1.0, 4.5))
    ]
    outer = np.arange(len(first), len(first) + 2)
    layer = first[inner] + [0.1, 0.1, 0.5]
    mesh["vertex_position"] = np.concatenate((first, layer))
    mesh["_wrapper_columns"] = {"zmax": (outer, np.array(inner))}
    record = box.restore(mesh)
    assert record["wrapper_column_points"] == 2
    points = mesh["vertex_position"][outer]
    np.testing.assert_allclose(points[0], [*first[inner[0], :2], 5.0])
    np.testing.assert_allclose(points[1], layer[1])


# Clipping
def test_clipped_mesh_is_that_of_the_box():
    box = _coupling_box()
    mesh = _mesh(box)
    # Points a little off the sides move into their planes.
    is_on = np.isclose(mesh["vertex_position"][:, 0], -5.0)
    mesh["vertex_position"][is_on, 0] += 0.05
    result = box.clip(mesh)
    result["boundary_neighbour_cell"] = np.full(result["n_faces"], -1, dtype=np.int32)
    validate_topology(result)
    geometry = compute_mesh_geometry(result)
    assert result["n_cells"] == 20**3
    np.testing.assert_allclose(geometry["cell_volume"], SIZE**3, rtol=1e-12)
    points = result["vertex_position"]
    np.testing.assert_array_equal([points.min(), points.max()], [-5.0, 5.0])
    patches = {patch["name"]: patch["n_faces"] for patch in result["boundary"]}
    assert patches == {"cut": 0, "far": 5 * 400, "outflow": 400}
    # Cells keep their order and their data.
    centre = compute_mesh_geometry(mesh)["cell_centre"]
    kept = np.flatnonzero(np.all(np.abs(centre) < 5.0, axis=1))
    np.testing.assert_array_equal(result["cell_levels"], kept)
    np.testing.assert_allclose(geometry["cell_centre"], centre[kept], atol=0.03)


def test_box_without_cells_and_faces_off_the_planes_are_refused():
    box = _coupling_box()
    mesh = _mesh(box)
    is_on = np.isclose(mesh["vertex_position"][:, 0], -5.0)
    mesh["vertex_position"][is_on, 0] += 0.2
    with pytest.raises(ValueError, match="not on one box plane"):
        box.clip(mesh)
    mesh["vertex_position"] = mesh["_first_points"] + 20.0
    with pytest.raises(ValueError, match="holds no cell"):
        box.clip(mesh)


# Checks
def _clipped(box):
    mesh = box.clip(_mesh(box))
    mesh["boundary_neighbour_cell"] = np.full(mesh["n_faces"], -1, dtype=np.int32)
    return mesh


def test_rectangular_cells_at_plane_sides_pass():
    box = _coupling_box(CROSSING)
    mesh = _clipped(box)
    sides = box.validate(mesh, compute_mesh_geometry(mesh))["sides"]
    assert list(sides) == ["xmin", "xmax", "ymin", "ymax"]
    side = sides["xmax"]
    assert side["faces"] == 400
    assert side["area_fraction"] == pytest.approx(1.0)
    # Four cells at both crossed sides.
    assert side["junction_faces_near_crossed_sides"] == 2 * 4 * 20
    assert side["max_tangential_offset_ratio"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    ("depth", "axis", "message"),
    [
        (0.0, 1, "owner-to-face offset ratio .* distorted first-layer cells"),
        (1.0, 0, "distorted first-layer cells .* distorted second-layer cells"),
        (2.0, 0, r"\('outflow'\) is not coupling-grade: 4 distorted second-layer cells"),
    ],
)
def test_distorted_cells_near_a_side_are_refused(depth, axis, message):
    box = _coupling_box()
    mesh = _clipped(box)
    place = np.array([5.0 - depth * SIZE, 0.0, 0.0])
    point = np.argmin(np.linalg.norm(mesh["vertex_position"] - place, axis=1))
    mesh["vertex_position"][point, axis] += 0.1 * SIZE
    with pytest.raises(ValueError, match=message):
        box.validate(mesh, compute_mesh_geometry(mesh))
    # Three layers away, cells may be distorted.
    mesh = _clipped(box)
    place[0] = 5.0 - 3.0 * SIZE
    point = np.argmin(np.linalg.norm(mesh["vertex_position"] - place, axis=1))
    mesh["vertex_position"][point] += 0.1 * SIZE
    box.validate(mesh, compute_mesh_geometry(mesh))
