"""Searches on triangulated surfaces and the edges that their triangles share."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

from openonda.fvm.mesh.cartesian.octree import FLUID, Octree
from openonda.fvm.mesh.cartesian.surface import (
    box_triangles,
    connected_parts,
    feature_regions,
    share_edges,
    validate_surface_orientation,
)
from openonda.fvm.mesh.cartesian.surface_search import (
    PatchSurface,
    nearest_patch_corner,
    nearest_patch_edge,
    walk_memory,
)
from openonda.fvm.mesh.implicit_surface import implicit_surface
from openonda.fvm.mesh.surface_classification import (
    SurfaceIndex,
    search_memory,
    triangles_in_box,
)
from openonda.fvm.mesh.triangulated_surface import (
    TriangulatedSurface,
    write_moved_stl,
    write_stl,
)


def _triangles(surface):
    surface = surface.triangulate().clean()
    return np.asarray(surface.points, dtype=float)[surface.regular_faces]


SPHERE = _triangles(pv.Icosphere(radius=0.5, nsub=3))
TORUS = _triangles(pv.ParametricTorus(ringradius=0.5, crosssectionradius=0.2))
CUBE = _triangles(pv.Cube())


# The whole surface
def test_a_written_stl_file_gives_the_same_triangles(tmp_path):
    path = write_stl(tmp_path / "torus.stl", TORUS, "torus", digits=17)
    np.testing.assert_array_equal(TriangulatedSurface.from_stl(path).triangles, TORUS)
    # VTK reads the outward normals from the order of the corners.
    normals = [
        line.split()[2:] for line in path.read_text().splitlines() if line.startswith("  facet")
    ]
    expected = pv.read(path).face_normals
    np.testing.assert_allclose(np.array(normals, dtype=float), expected, atol=2e-6)
    modified = path.stat().st_mtime_ns
    write_stl(path, TORUS, "torus", digits=17)
    assert path.stat().st_mtime_ns == modified


def test_a_moved_stl_file_is_scaled_and_then_shifted(tmp_path):
    source = write_stl(tmp_path / "cube.stl", CUBE)
    path = write_moved_stl(
        source, tmp_path / "moved.stl", scale=(1.0, 1.0, 3.0), shift=(5.0, -0.25, 0.0)
    )
    np.testing.assert_allclose(
        TriangulatedSurface.from_stl(path).triangles, CUBE * (1.0, 1.0, 3.0) + (5.0, -0.25, 0.0)
    )


def test_an_implicit_sphere_is_closed_and_keeps_its_volume():
    surface = implicit_surface(
        lambda points: np.linalg.norm(points - (0.1, 0.0, 0.0), axis=1) - 0.5,
        (-0.6, -0.7, -0.7),
        (0.8, 0.7, 0.7),
        0.05,
    )
    assert surface.n_open_edges == 0
    assert surface.volume == pytest.approx(np.pi / 6.0, rel=0.01)
    outward = np.einsum("ij,ij->i", surface.points - (0.1, 0.0, 0.0), surface["Normals"])
    assert outward.min() > 0.0


@pytest.mark.parametrize("triangles", [SPHERE, TORUS, CUBE], ids=["sphere", "torus", "cube"])
def test_nearest_points_have_the_distance_of_vtk(triangles):
    points = np.random.default_rng(2).uniform(-1.0, 1.0, (400, 3))
    index = SurfaceIndex(triangles)
    nearest, distance = index.nearest_points(points)
    np.testing.assert_allclose(np.linalg.norm(points - nearest, axis=1), distance, atol=1e-14)
    np.testing.assert_allclose(distance, index.nearest_triangles(points)[1], atol=1e-7)
    np.testing.assert_allclose(index.nearest_points(nearest)[1], 0.0, atol=1e-12)
    assert index.nearest_point(points[0])[1] == distance[0]


def test_points_are_inside_or_outside():
    points = np.random.default_rng(3).uniform(-0.8, 0.8, (2000, 3))
    ring = np.hypot(np.hypot(points[:, 0], points[:, 1]) - 0.5, points[:, 2])
    is_clear = np.abs(ring - 0.2) > 0.01
    contains = SurfaceIndex(TORUS).contains(points)
    np.testing.assert_array_equal(contains[is_clear], ring[is_clear] < 0.2)
    # A ray through the edges and corners of the cube has to be repeated in another direction.
    grid = np.stack(np.meshgrid(*[[-0.5, 0.0, 0.25, 0.75]] * 3), axis=-1).reshape(-1, 3)
    grid[grid == -0.5] = -0.75
    np.testing.assert_array_equal(
        SurfaceIndex(CUBE).contains(grid), np.all(np.abs(grid) < 0.5, axis=1)
    )


def test_a_ray_that_grazes_small_triangles_counts_them():
    """A bar of 1 mm triangles whose top falls by 0.2 mm per m, seen along the bar."""
    bar = _triangles(pv.ImageData(dimensions=(201, 3, 3), spacing=(1e-3,) * 3).extract_geometry())
    bar[..., 2] *= 1.0 - 0.1 * bar[..., 0]
    points = np.array([(-0.01, 0.7e-3, 1.98e-3), (0.01, 0.7e-3, 1.98e-3), (0.19, 0.7e-3, 1.98e-3)])
    np.testing.assert_array_equal(SurfaceIndex(bar).contains(points), [False, True, False])


def test_boxes_that_meet_the_surface():
    index = SurfaceIndex(SPHERE)
    rng = np.random.default_rng(4)
    centre, half = rng.uniform(-0.7, 0.7, (1500, 3)), rng.uniform(0.005, 0.1, (1500, 1))
    meets = index.meets_boxes(centre - half, centre + half)
    weights = rng.dirichlet(np.ones(3), 60)
    samples = np.einsum("sk,tkx->tsx", weights, SPHERE).reshape(-1, 3)
    near = np.linalg.norm(centre, axis=1) - 0.5
    has_sample = np.array(
        [np.any(np.all(np.abs(samples - c) < h, axis=1)) for c, h in zip(centre, half, strict=True)]
    )
    assert np.all(meets[has_sample])
    assert not np.any(meets[np.abs(near) > np.sqrt(3.0) * half[:, 0] + 0.01])
    assert 0 < np.count_nonzero(meets) < len(meets)
    # A box may also only touch the surface.
    cube = SurfaceIndex(CUBE)
    np.testing.assert_array_equal(
        cube.meets_boxes(np.array([[0.5, 0, 0], [0.6, 0, 0]]), np.array([[1.0, 1, 1], [1, 1, 1]])),
        [True, False],
    )


def test_triangles_in_a_box_are_those_with_a_point_in_it():
    index, memory = SurfaceIndex(CUBE), search_memory(len(CUBE))
    lower, upper = (0.4, -0.1, -0.1), (0.6, 0.1, 0.1)
    found = triangles_in_box(index.grid, lower, upper, memory)
    np.testing.assert_array_equal(found, np.flatnonzero(np.all(CUBE[:, :, 0] == 0.5, axis=1)))
    assert len(triangles_in_box(index.grid, (0.0, 0.0, 0.0), (0.1, 0.1, 0.1), memory)) == 0


# Shared edges
def test_edges_of_a_cube():
    shared = share_edges(CUBE)
    assert len(shared.points) == 8
    assert len(shared.edges) == 18
    assert np.all(shared.count == 2)
    np.testing.assert_array_equal(shared.points[shared.corners], CUBE)
    for edge, triangles in enumerate(shared.pairs):
        assert np.all(np.any(shared.sides[triangles] == edge, axis=1))
    # Corners closer than the tolerance are one point.
    noise = np.random.default_rng(5).uniform(-1.0e-10, 1.0e-10, CUBE.shape)
    assert len(share_edges(CUBE + noise).edges) > 18
    assert len(share_edges(CUBE + noise, 1.0e-6).edges) == 18


def test_parts_are_numbered_by_their_first_item():
    parts = connected_parts(6, np.array([[4, 1], [5, 2], [2, 0]]))
    np.testing.assert_array_equal(parts, [0, 1, 0, 2, 1, 0])


def _surface(triangles):
    return TriangulatedSurface(Path("body.stl"), triangles, (0.0, 1.0) * 3, "", "general")


def test_smooth_regions_end_at_sharp_edges():
    cosine = np.cos(np.pi / 4.0)
    assert feature_regions(_surface(SPHERE), cosine).max() == 0
    assert feature_regions(_surface(CUBE), cosine).max() == 5
    cylinder = _triangles(pv.Cylinder(radius=0.5, height=1.0, resolution=24))
    regions = feature_regions(_surface(cylinder), cosine)
    np.testing.assert_array_equal(np.sort(np.bincount(regions)), [22, 22, 48])


def test_triangles_with_opposite_orientation_are_an_error():
    validate_surface_orientation(_surface(CUBE))
    turned = CUBE.copy()
    turned[3] = turned[3, ::-1]
    with pytest.raises(ValueError, match="orient"):
        validate_surface_orientation(_surface(turned))


# Patches
N_STRIPS = 80


def _equal_leaves(size, level):
    """Return the leaves of a cube at the origin that is split to one level."""
    octree = Octree(
        np.zeros(3),
        size,
        level,
        lambda lower, upper: np.full(len(lower), FLUID),
        lambda lower, upper, levels: np.full(len(lower), level),
    )
    return octree.tree


@pytest.fixture(scope="module")
def strips():
    """A box with a row of 80 squares in it, each of which is a patch."""
    bounds = (0.0, 128.0) * 3
    square = np.array([[[0, 0, 0], [1, 0, 0], [1, 1, 0]], [[0, 0, 0], [1, 1, 0], [0, 1, 0]]])
    names = [f"strip{i:02d}" for i in range(N_STRIPS)]
    regions = {name: square + [10.0 + i, 20.0, 30.0] for i, name in enumerate(names)}
    return PatchSurface(bounds, ["side"] * 6, regions, _equal_leaves(128.0, 3))


def test_patches_are_numbered_by_name(strips):
    assert strips.names[0] == "side"
    assert len(strips.names) == N_STRIPS + 1
    np.testing.assert_array_equal(np.bincount(strips.patch), [12] + N_STRIPS * [2])
    np.testing.assert_allclose(
        strips.index.triangles[:12], box_triangles((0.0, 128.0) * 3).reshape(-1, 3, 3)
    )


def test_nearest_point_of_one_patch(strips):
    point = np.array([[15.5, 20.5, 31.0]])
    np.testing.assert_allclose(strips.nearest(point, 6), [[15.5, 20.5, 30.0]])
    np.testing.assert_allclose(strips.nearest(point, N_STRIPS), [[89.0, 20.5, 30.0]])
    np.testing.assert_allclose(strips.nearest(point, 0), [[0.0, 20.5, 31.0]])
    np.testing.assert_allclose(strips.nearest(point), [[15.5, 20.5, 30.0]])


@pytest.mark.parametrize("strip", [3, 70])
def test_nearest_edge_between_two_patches(strips, strip):
    memory = walk_memory(strips.search)
    point = (10.0 + strip + 0.3, 20.4, 31.0)
    patches = np.array([strip + 1, strip + 2])
    nearest, squared = nearest_patch_edge(point, patches, strips.search, memory)
    np.testing.assert_allclose(nearest, (11.0 + strip, 20.4, 30.0))
    np.testing.assert_allclose(squared, 0.7**2 + 1.0)
    # Patches that share no edge
    apart = np.array([strip + 1, strip + 4])
    assert nearest_patch_edge(point, apart, strips.search, memory) == (point, 1.0e300)


def test_nearest_corner_has_all_patches():
    names = ["a", "b", "c", "d", "e", "f"]
    box = PatchSurface((0.0, 1.0) * 3, names, {}, _equal_leaves(1.0, 0)).search
    nearest = nearest_patch_corner((0.9, 0.2, 0.3), np.array([1, 2, 4]), 10.0, box)
    np.testing.assert_allclose(nearest[0], (1.0, 0.0, 0.0))
    np.testing.assert_allclose(nearest[1], 0.14)
    nearest = nearest_patch_corner((0.9, 0.2, 0.3), np.array([0, 3]), 10.0, box)
    np.testing.assert_allclose(nearest[0], (0.0, 1.0, 0.0))
    # Opposite sides share no corner, and no corner lies within the limit.
    assert nearest_patch_corner((0.9, 0.2, 0.3), np.array([0, 1]), 10.0, box)[1] == 10.0
    assert nearest_patch_corner((0.9, 0.2, 0.3), np.array([1, 2, 4]), 0.1, box)[1] == 0.1
