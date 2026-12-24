"""The octree of the Cartesian mesher, its refinement rules and the first mesh."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

from openonda.fvm.mesh.cartesian.automatic_refinement import (
    _describe_surface,
    refine_automatically,
)
from openonda.fvm.mesh.cartesian.config import BoxRefinement, PatchRefinement
from openonda.fvm.mesh.cartesian.octree import (
    FLUID,
    OUTSIDE,
    SURFACE,
    Octree,
    halvings_below,
    halvings_in_box,
    halvings_strictly_below,
    leaf_at,
)
from openonda.fvm.mesh.cartesian.surface import box_triangles
from openonda.fvm.mesh.cartesian.template import build_template
from openonda.fvm.mesh.geometry import compute_mesh_geometry
from openonda.fvm.mesh.triangulated_surface import TriangulatedSurface
from openonda.fvm.mesh.validation import validate_topology

LEVEL = 6
SIDES = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")
BOX = (-1.6, 1.6, -1.6, 1.6, -1.6, 1.6)


def _triangles(surface):
    surface = surface.triangulate().clean()
    return np.asarray(surface.points, dtype=float)[surface.regular_faces]


SPHERE = _triangles(pv.Icosphere(radius=0.5, nsub=3))


def _octree(point=(0.3, 0.3, 0.3)):
    """Return a unit cube that is split to the finest level only at one point."""

    def first_level(lower, upper, level):
        holds_point = np.all((lower <= point) & (upper > point), axis=1)
        return np.where(holds_point, LEVEL, 1)

    def classify(lower, upper):
        return np.where(np.all((lower <= point) & (upper > point), axis=1), SURFACE, FLUID)

    return Octree(np.zeros(3), 1.0, LEVEL, classify, first_level)


def _level_steps(octree):
    """Return the largest difference in level between leaves that touch each other."""
    low = octree.leaves[:, :3]
    high = low + octree.leaves[:, 3:4]
    touches = np.all((low[:, None] <= high) & (high[:, None] >= low), axis=2)
    level = octree.leaves[:, 4]
    return int(np.abs(level[:, None] - level)[touches].max())


# Octree
def test_leaves_fill_the_cube_and_are_found():
    octree = _octree()
    assert np.sum(octree.leaves[:, 3] ** 3) == 8**LEVEL
    cells = np.random.default_rng(1).integers(0, 2**LEVEL, (300, 3))
    found = np.array([leaf_at(octree.tree, *cell) for cell in cells])
    low = octree.leaves[found, :3]
    assert np.all((low <= cells) & (cells < low + octree.leaves[found, 3:4]))
    assert leaf_at(octree.tree, -1, 0, 0) == -1
    assert leaf_at(octree.tree, 0, 2**LEVEL, 0) == -1
    lower, upper = octree.corners(octree.leaves)
    np.testing.assert_allclose(upper - lower, 0.5 ** octree.leaves[:, 4:5] * np.ones(3))


def test_balance_leaves_one_level_between_neighbours():
    octree = _octree()
    assert _level_steps(octree) > 1
    n_finest = np.count_nonzero(octree.leaves[:, 4] == LEVEL)
    octree.balance()
    assert _level_steps(octree) == 1
    assert np.count_nonzero(octree.leaves[:, 4] == LEVEL) == n_finest
    assert np.count_nonzero(octree.leaves[:, 5] == SURFACE) == 1


def test_refinement_keeps_the_balance():
    octree = _octree()
    octree.balance()
    selected = np.zeros(len(octree.leaves), dtype=bool)
    selected[np.flatnonzero(octree.leaves[:, 4] == LEVEL - 1)[0]] = True
    assert octree.refine(selected) == 1
    assert _level_steps(octree) == 1
    assert octree.refine(np.zeros(len(octree.leaves), dtype=bool)) == 0


def test_a_layer_with_leaves_of_the_finest_level_is_refused():
    octree = _octree()
    octree.balance()
    is_surface = octree.leaves[:, 5] == SURFACE
    low, high = octree.leaves[:, :3], octree.leaves[:, :3] + octree.leaves[:, 3:4]
    touches = np.all((low <= high[is_surface]) & (high >= low[is_surface]), axis=1)
    coarse = touches & (octree.leaves[:, 4] < LEVEL)
    selected = np.zeros(len(octree.leaves), dtype=bool)
    selected[np.flatnonzero(coarse)[0]] = True
    n_leaves = len(octree.leaves)
    with pytest.raises(ValueError, match="finest level"):
        octree.refine(selected, with_layer=True)
    assert len(octree.leaves) == n_leaves


def test_leaves_beside_a_surface_leaf_get_its_level():
    octree = _octree()
    octree.balance()
    octree.refine_at_surface()
    surface = octree.leaves[octree.leaves[:, 5] == SURFACE][0]
    low, high = octree.leaves[:, :3], octree.leaves[:, :3] + octree.leaves[:, 3:4]
    touches = np.all((low <= surface[:3] + surface[3]) & (high >= surface[:3]), axis=1)
    assert np.all(octree.leaves[touches, 4] == LEVEL)


def test_box_refinement_splits_the_leaves_that_meet_the_box():
    octree = _octree()
    octree.balance()
    box = (0.7, 0.9, 0.6, 0.8, 0.55, 0.6)
    octree.refine_boxes([box], [4])
    lower, upper = octree.corners(octree.leaves)
    meets = np.all((lower <= box[1::2]) & (upper >= box[::2]), axis=1)
    assert np.all(octree.leaves[meets, 4] >= 4)
    assert np.all(octree.leaves[~meets & (lower[:, 0] >= 0.5), 4] <= 4)
    assert _level_steps(octree) == 1


def test_levels_of_requested_sizes():
    assert [halvings_below(0.8, size) for size in (0.8, 0.5, 0.4, 0.1)] == [0, 1, 1, 3]
    assert [halvings_strictly_below(0.8, size) for size in (0.8, 0.5, 0.4, 0.1)] == [1, 1, 2, 4]
    assert halvings_below(0.8, np.nextafter(0.4, 0.0)) == 1
    assert halvings_below(0.8, 0.4 * (1.0 - 1.0e-12)) == 2
    assert halvings_in_box(0.8, 0.4, is_exact=True) == 1
    assert halvings_in_box(0.8, 0.4, is_exact=False) == 2


# First mesh
def _template(**options):
    settings = {
        "domain": BOX,
        "side_names": SIDES,
        "bodies": [TriangulatedSurface(Path("ball.stl"), SPHERE, (-0.5, 0.5) * 3, "", "general")],
        "body_names": ["ball"],
        "max_cell_size": 0.4,
        "boundary_cell_size": 0.1,
    }
    return build_template(**(settings | options))


def test_template_is_a_closed_mesh_of_the_fluid_leaves():
    mesh, tree = _template()
    validate_topology(mesh)
    geometry = compute_mesh_geometry(mesh)
    np.testing.assert_allclose(geometry["cell_volume"], mesh["cell_sizes"] ** 3, rtol=1e-10)
    fluid = tree.leaves[tree.leaves[:, 5] == FLUID]
    centre = tree.origin + tree.size * (fluid[:, :3] + 0.5 * fluid[:, 3:4])
    np.testing.assert_allclose(geometry["cell_centre"], centre, atol=1e-12)
    corners = mesh["vertex_position"][mesh["cell_vertex_indices"]]
    np.testing.assert_allclose(corners.mean(axis=1), centre, atol=1e-12)
    # No cell reaches the sphere or a side of the box.
    gap = np.abs(centre) - 0.5 * mesh["cell_sizes"][:, np.newaxis]
    assert np.linalg.norm(np.maximum(gap, 0.0), axis=1).min() > 0.49
    assert np.abs(corners).max() < 1.6
    assert mesh["cell_sizes"].min() == 0.1


def test_cells_list_all_their_faces():
    mesh, _ = _template()
    n_interior = mesh["n_interior_faces"]
    cells = np.concatenate((mesh["owners"], mesh["neighbours"]))
    faces = np.concatenate((np.arange(mesh["n_faces"]), np.arange(n_interior)))
    order = np.lexsort((faces, cells))
    listed, starts = mesh["_cell_face_order"]
    np.testing.assert_array_equal(np.diff(starts), np.bincount(cells))
    listed = listed[np.lexsort((listed, np.repeat(np.arange(len(starts) - 1), np.diff(starts))))]
    np.testing.assert_array_equal(listed, faces[order])


def test_large_faces_have_the_middle_points_of_small_neighbours():
    mesh, _ = _template()
    n_corners = np.array([len(face) for face in mesh["faces"]])
    assert set(n_corners) > {4, 5}
    used = np.unique(np.concatenate(mesh["faces"]))
    np.testing.assert_array_equal(used, np.arange(mesh["n_points"]))
    assert len(np.unique(np.round(mesh["vertex_position"], 9), axis=0)) == mesh["n_points"]


def test_cells_lie_on_the_requested_lattice():
    origin = (0.013, -0.02, 0.1)
    mesh, _ = _template(lattice_origin=origin)
    offset = (mesh["vertex_position"] - origin) / 0.1
    np.testing.assert_allclose(offset, np.rint(offset), atol=1e-9)


def test_patch_and_box_sizes():
    refinements = {
        "box_refinements": [BoxRefinement("wake", (0.8, 1.2, -0.2, 0.2, -0.2, 0.2), 0.1)],
        "patch_refinements": [PatchRefinement("ball", 0.05, thickness=0.1)],
    }
    exact, _ = _template(exact_cell_sizes=True, **refinements)
    smaller, _ = _template(**refinements)
    for mesh, box_size in ((exact, 0.1), (smaller, 0.05)):
        centre = compute_mesh_geometry(mesh)["cell_centre"]
        is_in_box = np.all(np.abs(centre - [1.0, 0.0, 0.0]) < 0.19, axis=1)
        np.testing.assert_allclose(mesh["cell_sizes"][is_in_box], box_size)
        is_in_layer = np.linalg.norm(centre, axis=1) < 0.58
        np.testing.assert_allclose(mesh["cell_sizes"][is_in_layer], 0.05)


def test_impossible_sizes_are_refused():
    with pytest.raises(ValueError, match="octree levels"):
        _template(boundary_cell_size=1.0e-6)
    with pytest.raises(ValueError, match="lower max_cell_size"):
        _template(max_cell_size=2.0, boundary_cell_size=2.0)


# Automatic refinement
def test_curvature_of_spheres_and_flat_sides():
    ball = 2.0 * _triangles(pv.Icosphere(radius=0.5, nsub=4))
    groups = [*zip(SIDES, box_triangles(BOX), strict=True), ("ball", ball)]
    surface, _, corners = _describe_surface(groups)
    is_ball = surface.patch == 0
    np.testing.assert_allclose(np.abs(surface.curvature[is_ball]), 1.0, rtol=0.02)
    np.testing.assert_allclose(surface.curvature[~is_ball], 0.0, atol=1e-9)
    assert len(corners) == 8
    assert len(surface.lines) == 12
    np.testing.assert_allclose(surface.line_curvature, 0.0)
    # Each side of the box meets four others, the ball meets none.
    np.testing.assert_array_equal(surface.patches_meet.sum(axis=1), [0, 4, 4, 4, 4, 4, 4])
    np.testing.assert_array_equal(surface.groups_meet.sum(axis=1), 5)


def test_narrow_gap_gets_small_cells():
    gap = 0.12
    balls = [SPHERE - [0.5 + 0.5 * gap, 0.0, 0.0], SPHERE + [0.5 + 0.5 * gap, 0.0, 0.0]]
    bodies = [
        TriangulatedSurface(
            Path("ball.stl"),
            ball,
            tuple(np.column_stack((ball.min(axis=(0, 1)), ball.max(axis=(0, 1)))).ravel()),
            "",
            "general",
        )
        for ball in balls
    ]
    options = {"bodies": bodies, "body_names": ["left", "right"], "boundary_cell_size": 0.4}
    mesh, tree = _template(min_cell_size=0.05, **options)
    assert mesh["mesh_generation"]["automatic_refinement"]["partitions"][0] > 0
    centre = compute_mesh_geometry(mesh)["cell_centre"]
    is_in_gap = np.linalg.norm(centre, axis=1) < 0.06
    assert np.any(is_in_gap)
    assert mesh["cell_sizes"][is_in_gap].max() <= 0.05
    leaf = leaf_at(tree, *np.floor(-tree.origin / tree.size).astype(int))
    assert tree.leaves[leaf, 5] == FLUID


def test_close_corners_of_a_thin_box_are_separated():
    def classify(lower, upper):
        is_across = (lower[:, 2] <= 0.52) & (upper[:, 2] >= 0.5)
        return np.where(is_across, SURFACE, OUTSIDE)

    octree = Octree(
        np.zeros(3), 1.0, LEVEL, classify, lambda lower, upper, level: np.full(len(lower), 2)
    )
    groups = [*zip(SIDES, box_triangles((0.1, 0.9, 0.1, 0.9, 0.5, 0.52)), strict=True)]
    history = refine_automatically(octree, groups, LEVEL - 1)
    assert history["corners"][0] == 4
    assert all(counts[-1] == 0 for counts in history.values())
