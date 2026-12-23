# SPDX-License-Identifier: GPL-3.0-or-later
"""Nearest points on the patches of a surface, searched in the octree leaves around a point.

The search takes the nearest triangle, patch edge or patch corner of the first
neighbourhood of leaves that holds one, as cfMesh does. That point can differ
from the nearest one of the whole surface.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from typing import NamedTuple

import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..geometry import Vector, along, dot, minus, row
from ..surface_classification import (
    SurfaceIndex,
    TriangleGrid,
    closest_point_on_triangle,
    search_memory,
    triangles_in_box,
)
from ..triangulated_surface import SurfaceBounds
from .boundary_faces import packed_sets
from .surface import box_triangles, share_edges

# Squared distance in m2 that stands for "nothing found".
NOT_FOUND = 1.0e300
_TINY = 1.0e-300
# Half-width of the first search box, in widths of the leaf that holds the point.
_FIRST_REACH = 0.75


class LeafTree(NamedTuple):
    """Leaves of an octree, addressed by the integer lattice of its finest cells.

    Attributes
    ----------
    origin : numpy.ndarray
        Lower corner of the root cube in m.
    size : float
        Edge length of the finest cell in m.
    max_level : int
        Level of the finest cell; the root cube has level 0.
    corner : numpy.ndarray
        Lower corner of each leaf in finest cells, shape ``(n, 3)``.
    width : numpy.ndarray
        Edge length of each leaf in finest cells.
    codes : numpy.ndarray
        Lattice numbers of the leaf corners, ascending in each level.
    leaves : numpy.ndarray
        Leaf of each entry of ``codes``.
    level_starts : numpy.ndarray
        First entry of each level in ``codes``, and the total.
    """

    origin: np.ndarray
    size: float
    max_level: int
    corner: np.ndarray
    width: np.ndarray
    codes: np.ndarray
    leaves: np.ndarray
    level_starts: np.ndarray

    @classmethod
    def of(cls, leaves: np.ndarray, root_box: SurfaceBounds, size: float) -> LeafTree:
        """Index leaves given as rows ``(x, y, z, width, level, ...)`` in finest cells."""
        x, y, z, width, level = leaves[:, :5].astype(np.int64).T
        limit = round((root_box[1] - root_box[0]) / size)
        max_level = limit.bit_length() - 1
        codes = x + limit * (y + limit * z)
        order = np.lexsort((codes, level))
        starts = np.searchsorted(level[order], np.arange(max_level + 2))
        origin = np.array(root_box[::2], dtype=np.float64)
        corner = np.column_stack((x, y, z))
        return cls(origin, size, max_level, corner, width.copy(), codes[order], order, starts)


class PatchTriangles(NamedTuple):
    """Triangles, patch edges and patch corners of a surface, sorted by octree leaf.

    A patch edge separates two patches; at a corner three or more patch edges
    meet. ``edge_patches`` holds the two patches of each edge, and
    ``corner_patches`` those of each corner from entry ``corner_starts`` on.
    """

    tree: LeafTree
    triangles: np.ndarray
    patch: np.ndarray
    triangle_starts: np.ndarray
    leaf_triangles: np.ndarray
    edges: np.ndarray
    edge_patches: np.ndarray
    edge_starts: np.ndarray
    leaf_edges: np.ndarray
    corners: np.ndarray
    corner_starts: np.ndarray
    corner_patches: np.ndarray


class WalkMemory(NamedTuple):
    """Work arrays that consecutive leaf searches share."""

    stack: np.ndarray
    leaves: np.ndarray
    last_walk: np.ndarray
    n_walks: np.ndarray


@njit(cache=True)
def walk_memory(surface: PatchTriangles) -> WalkMemory:
    """Return the work arrays for searches on a surface."""
    return WalkMemory(
        np.empty((8 * (surface.tree.max_level + 1) + 8, 5), dtype=np.int64),
        np.empty(len(surface.tree.width), dtype=np.int64),
        np.zeros(len(surface.triangles), dtype=np.int64),
        np.zeros(1, dtype=np.int64),
    )


# Leaves
@njit(cache=True)
def _leaf_with_corner(tree: LeafTree, level: int, x: int, y: int, z: int) -> int:
    """Return the leaf of a level whose lower corner is ``(x, y, z)``, else -1."""
    limit = 1 << tree.max_level
    code = x + limit * (y + limit * z)
    start, stop = tree.level_starts[level], tree.level_starts[level + 1]
    entry = start + np.searchsorted(tree.codes[start:stop], code)
    return tree.leaves[entry] if entry < stop and tree.codes[entry] == code else -1


@njit(cache=True)
def _lattice_interval(tree: LeafTree, lower: float, upper: float, axis: int) -> tuple[int, int]:
    """Return the first and last finest cell along an axis that an interval meets."""
    limit = 1 << tree.max_level
    first = np.int64(np.floor((lower - tree.origin[axis]) / tree.size))
    last = np.int64(np.ceil((upper - tree.origin[axis]) / tree.size)) - 1
    return min(max(first, 0), limit - 1), min(max(last, 0), limit - 1)


@njit(cache=True)
def _width_at(tree: LeafTree, point: Vector) -> float:
    """Return the edge length in m of the leaf that holds a point, or that is next to it."""
    x = _lattice_interval(tree, point[0], point[0], 0)[0]
    y = _lattice_interval(tree, point[1], point[1], 1)[0]
    z = _lattice_interval(tree, point[2], point[2], 2)[0]
    for level in range(tree.max_level, -1, -1):
        width = 1 << (tree.max_level - level)
        corner = (x // width) * width, (y // width) * width, (z // width) * width
        leaf = _leaf_with_corner(tree, level, *corner)
        if leaf >= 0:
            return tree.width[leaf] * tree.size
    return tree.size


@njit(cache=True)
def _leaves_around(tree: LeafTree, point: Vector, reach: float, memory: WalkMemory) -> int:
    """Put the leaves within ``reach`` of a point into ``memory`` in Morton order; count them."""
    x0, x1 = _lattice_interval(tree, point[0] - reach, point[0] + reach, 0)
    y0, y1 = _lattice_interval(tree, point[1] - reach, point[1] + reach, 1)
    z0, z1 = _lattice_interval(tree, point[2] - reach, point[2] + reach, 2)
    stack, leaves = memory.stack, memory.leaves
    stack[0, 0], stack[0, 1], stack[0, 2] = 0, 0, 0
    stack[0, 3], stack[0, 4] = 1 << tree.max_level, 0
    n_leaves, depth = 0, 1
    while depth > 0:
        depth -= 1
        x, y, z, width, level = stack[depth]
        if x > x1 or y > y1 or z > z1 or x + width <= x0 or y + width <= y0 or z + width <= z0:
            continue
        leaf = _leaf_with_corner(tree, level, x, y, z)
        if leaf >= 0:
            leaves[n_leaves] = leaf
            n_leaves += 1
            continue
        if level == tree.max_level:
            continue
        half = width // 2
        for child in range(7, -1, -1):
            stack[depth, 0] = x + (child & 1) * half
            stack[depth, 1] = y + ((child >> 1) & 1) * half
            stack[depth, 2] = z + ((child >> 2) & 1) * half
            stack[depth, 3] = half
            stack[depth, 4] = level + 1
            depth += 1
    return n_leaves


# What each leaf holds
@njit(cache=True)
def _with_room(values: np.ndarray, n_used: int, n_new: int) -> np.ndarray:
    """Return ``values``, moved to a longer array when ``n_new`` more entries do not fit."""
    if n_used + n_new <= len(values):
        return values
    longer = np.empty(2 * (n_used + n_new), dtype=values.dtype)
    longer[:n_used] = values[:n_used]
    return longer


@njit(cache=True)
def _triangles_by_leaf(
    grid: TriangleGrid, lower: np.ndarray, upper: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the triangles that meet each leaf, packed, ascending in each leaf."""
    memory = search_memory(len(grid.triangles))
    starts = np.zeros(len(lower) + 1, dtype=np.int64)
    packed = np.empty(4 * len(grid.triangles), dtype=np.int64)
    for leaf in range(len(lower)):
        near = triangles_in_box(grid, row(lower, leaf), row(upper, leaf), memory)
        start = starts[leaf]
        packed = _with_room(packed, start, len(near))
        packed[start : start + len(near)] = near
        starts[leaf + 1] = start + len(near)
    return starts, packed[: starts[-1]]


@njit(cache=True)
def _segment_meets_box(
    start: Vector, end: Vector, lower: Vector, upper: Vector, tolerance: float
) -> bool:
    """Whether a segment passes through a side of a box or starts inside it."""
    direction = minus(end, start)
    for axis in range(3):
        if abs(direction[axis]) <= tolerance:
            continue
        i, j = (axis + 1) % 3, (axis + 2) % 3
        for plane in (lower[axis], upper[axis]):
            fraction = (plane - start[axis]) / direction[axis]
            if not -tolerance < fraction < 1.0 + tolerance:
                continue
            u, v = start[i] + fraction * direction[i], start[j] + fraction * direction[j]
            if (
                min(u - lower[i], v - lower[j]) > -tolerance
                and max(u - upper[i], v - upper[j]) < tolerance
            ):
                return True
    return (
        lower[0] <= start[0] <= upper[0]
        and lower[1] <= start[1] <= upper[1]
        and lower[2] <= start[2] <= upper[2]
    )


@njit(cache=True)
def _edges_by_leaf(
    triangle_starts: np.ndarray,
    leaf_triangles: np.ndarray,
    triangle_edges: np.ndarray,
    edges: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the patch edges that cross each leaf, packed, in the order of its triangles.

    ``triangle_edges`` numbers the patch edge at each side of a triangle, else -1.
    """
    n_leaves = len(triangle_starts) - 1
    starts = np.zeros(n_leaves + 1, dtype=np.int64)
    packed = np.empty(max(4 * len(edges), 1), dtype=np.int64)
    last_leaf = np.full(len(edges), -1, dtype=np.int64)
    n_packed = 0
    for leaf in range(n_leaves):
        for triangle in leaf_triangles[triangle_starts[leaf] : triangle_starts[leaf + 1]]:
            for edge in triangle_edges[triangle]:
                if edge < 0 or last_leaf[edge] == leaf:
                    continue
                start, end = row(edges[edge], 0), row(edges[edge], 1)
                if _segment_meets_box(start, end, row(lower, leaf), row(upper, leaf), tolerance):
                    last_leaf[edge] = leaf
                    packed = _with_room(packed, n_packed, 1)
                    packed[n_packed] = edge
                    n_packed += 1
        starts[leaf + 1] = n_packed
    return starts, packed[:n_packed]


# Nearest points
@njit(cache=True)
def _nearest_on_segment(point: Vector, start: Vector, end: Vector) -> Vector:
    """Return the point of a segment that is nearest to ``point``."""
    direction = minus(end, start)
    length_squared = dot(direction, direction)
    fraction = dot(direction, minus(point, start)) / (length_squared + _TINY)
    if fraction < 0.0 or length_squared < _TINY:
        return start
    if fraction > 1.0:
        return end
    return along(start, direction, fraction)


@njit(cache=True)
def nearest_on_triangle(point: Vector, a: Vector, b: Vector, c: Vector) -> Vector:
    """Return the nearest point of a triangle by projection onto its plane, as cfMesh does.

    A projection outside the triangle goes to the first side it lies beyond,
    which is not always the nearest side.
    """
    first, second, offset = minus(b, a), minus(c, a), minus(point, a)
    d00, d01, d02 = dot(first, first), dot(first, second), dot(first, offset)
    d11, d12 = dot(second, second), dot(second, offset)
    determinant = d00 * d11 - d01 * d01
    if abs(determinant) < _TINY:
        return closest_point_on_triangle(point, a, b, c)
    u = (d11 * d02 - d01 * d12) / determinant
    v = (d00 * d12 - d01 * d02) / determinant
    projection = along(along(a, first, u), second, v)
    if u < -1.0e-15:
        return _nearest_on_segment(projection, a, c)
    if v < -1.0e-15:
        return _nearest_on_segment(projection, a, b)
    if u + v > 1.0 + 1.0e-15:
        return _nearest_on_segment(projection, c, b)
    return projection


@njit(cache=True)
def _nearer_triangle(
    point: Vector, triangle: int, surface: PatchTriangles, best: tuple[Vector, float, int]
) -> tuple[Vector, float, int]:
    """Return the nearest point, squared distance and number of the better triangle."""
    corners = surface.triangles[triangle]
    nearest = nearest_on_triangle(point, row(corners, 0), row(corners, 1), row(corners, 2))
    gap = minus(nearest, point)
    distance_squared = dot(gap, gap)
    return (nearest, distance_squared, triangle) if distance_squared < best[1] else best


@njit(cache=True)
def nearest_in_patch(
    point: Vector, patch: int, max_doublings: int, surface: PatchTriangles, memory: WalkMemory
) -> tuple[Vector, float, int]:
    """Return the nearest point of a patch, its squared distance in m2 and its triangle.

    The search box doubles until its leaves hold a triangle of the patch; after
    ``max_doublings`` all triangles count. ``patch`` -1 takes every patch.
    """
    best = (point, np.inf, -1)
    reach = _FIRST_REACH * _width_at(surface.tree, point)
    memory.n_walks[0] += 1
    walk = memory.n_walks[0]
    for _ in range(max_doublings + 1):
        for leaf in memory.leaves[: _leaves_around(surface.tree, point, reach, memory)]:
            start, stop = surface.triangle_starts[leaf], surface.triangle_starts[leaf + 1]
            for triangle in surface.leaf_triangles[start:stop]:
                if patch not in (-1, surface.patch[triangle]) or memory.last_walk[triangle] == walk:
                    continue
                memory.last_walk[triangle] = walk
                best = _nearer_triangle(point, triangle, surface, best)
        if best[2] >= 0:
            return best
        reach *= 2.0
    for triangle in range(len(surface.triangles)):
        if patch in (-1, surface.patch[triangle]):
            best = _nearer_triangle(point, triangle, surface, best)
    return best


@njit(cache=True)
def _is_subset(values: np.ndarray, others: np.ndarray) -> bool:
    """Whether all ``values`` are among ``others``."""
    n_found = 0
    for value in values:
        n_found += value in others
    return n_found == len(values)


@njit(cache=True)
def nearest_patch_edge(
    point: Vector, patches: np.ndarray, surface: PatchTriangles, memory: WalkMemory
) -> tuple[Vector, float]:
    """Return the nearest point on an edge between two of ``patches`` and its squared distance.

    The search box doubles twice; without an edge in it the point itself and
    ``NOT_FOUND`` are returned.
    """
    best, best_squared = point, NOT_FOUND
    reach = _FIRST_REACH * _width_at(surface.tree, point)
    for _ in range(3):
        for leaf in memory.leaves[: _leaves_around(surface.tree, point, reach, memory)]:
            for edge in surface.leaf_edges[
                surface.edge_starts[leaf] : surface.edge_starts[leaf + 1]
            ]:
                if not _is_subset(surface.edge_patches[edge], patches):
                    continue
                ends = surface.edges[edge]
                nearest = _nearest_on_segment(point, row(ends, 0), row(ends, 1))
                gap = minus(nearest, point)
                if dot(gap, gap) < best_squared:
                    best, best_squared = nearest, dot(gap, gap)
        if best_squared < NOT_FOUND:
            break
        reach *= 2.0
    return best, best_squared


@njit(cache=True)
def nearest_patch_corner(
    point: Vector, patches: np.ndarray, limit: float, surface: PatchTriangles
) -> tuple[Vector, float]:
    """Return the nearest corner of all ``patches`` within a squared distance, and that distance.

    Without one, the point itself and ``limit`` are returned.
    """
    best, best_squared = point, limit
    for corner in range(len(surface.corners)):
        gap = minus(row(surface.corners, corner), point)
        around = surface.corner_patches[
            surface.corner_starts[corner] : surface.corner_starts[corner + 1]
        ]
        if dot(gap, gap) < best_squared and _is_subset(patches, around):
            best, best_squared = row(surface.corners, corner), dot(gap, gap)
    return best, best_squared


@njit(cache=True)
def _nearest_of_points(
    points: np.ndarray, patch: int, max_doublings: int, surface: PatchTriangles
) -> tuple[np.ndarray, np.ndarray]:
    """Return the result of :func:`nearest_in_patch` for each point: position and triangle."""
    memory = walk_memory(surface)
    nearest, triangle = np.empty_like(points), np.empty(len(points), dtype=np.int64)
    for i in range(len(points)):
        found = nearest_in_patch(row(points, i), patch, max_doublings, surface, memory)
        nearest[i, 0], nearest[i, 1], nearest[i, 2] = found[0]
        triangle[i] = found[2]
    return nearest, triangle


class PatchSurface:
    """The sides of the box and the bodies as one surface, divided into patches.

    Patches are numbered in the alphabetical order of their names. Surfaces and
    sides with the same name form one patch.

    Parameters
    ----------
    bounds : tuple of float
        Bounds of the box in m.
    side_names : sequence of str
        Patch of each side, in the order xmin, xmax, ymin, ymax, zmin, zmax.
    regions : dict of str to numpy.ndarray
        Triangles in m of each patch of the bodies.
    tree : LeafTree
        Leaves in which the nearest triangles, edges and corners are searched.

    Attributes
    ----------
    names : tuple of str
        Names of the patches.
    patch : numpy.ndarray
        Patch of each triangle.
    index : SurfaceIndex
        Searches on the whole surface.
    """

    def __init__(
        self,
        bounds: SurfaceBounds,
        side_names: Sequence[str],
        regions: dict[str, np.ndarray],
        tree: LeafTree,
    ) -> None:
        if len(side_names) != 6:
            raise ValueError("side_names must follow xmin, xmax, ymin, ymax, zmin, zmax")
        parts = [*zip(side_names, box_triangles(bounds), strict=True), *regions.items()]
        self.names = tuple(sorted({name for name, _ in parts}))
        parts.sort(key=lambda part: part[0])
        self.index = SurfaceIndex(np.concatenate([triangles for _, triangles in parts]))
        numbers = [self.names.index(name) for name, _ in parts]
        self.patch = np.repeat(numbers, [len(triangles) for _, triangles in parts])
        self.tree = tree

    def nearest(self, points: np.ndarray, patch: int = -1, max_doublings: int = 5) -> np.ndarray:
        """Return the point of a patch, or of the whole surface, that is nearest to each point."""
        return _nearest_of_points(points, patch, max_doublings, self.search)[0]

    @cached_property
    def search(self) -> PatchTriangles:
        """The surface as the compiled searches take it."""
        tree, triangles = self.tree, self.index.triangles
        # The leaves reach a rounding error beyond their sides.
        tolerance = 1.0e-15 * tree.size * 2**tree.max_level
        lower = tree.origin + tree.size * tree.corner
        upper = lower + tree.size * tree.width[:, np.newaxis] + tolerance
        lower -= tolerance
        triangle_starts, leaf_triangles = _triangles_by_leaf(self.index.grid, lower, upper)

        shared = share_edges(triangles)
        sides = self.patch[shared.pairs]
        is_feature = (shared.count == 2) & (sides[:, 0] != sides[:, 1])
        number = np.where(is_feature, np.cumsum(is_feature) - 1, -1)
        ends = np.sort(shared.edges[is_feature], axis=1)
        edges = shared.points[ends]
        edge_starts, leaf_edges = _edges_by_leaf(
            triangle_starts, leaf_triangles, number[shared.sides], edges, lower, upper, tolerance
        )
        is_corner = np.bincount(ends.ravel(), minlength=len(shared.points)) >= 3
        at_corner = is_corner[shared.corners.ravel()]
        corner_starts, corner_patches = packed_sets(
            (np.cumsum(is_corner) - 1)[shared.corners.ravel()[at_corner]],
            np.repeat(self.patch, 3)[at_corner],
            np.count_nonzero(is_corner),
        )
        return PatchTriangles(
            tree,
            triangles,
            self.patch,
            triangle_starts,
            leaf_triangles,
            edges,
            sides[is_feature],
            edge_starts,
            leaf_edges,
            shared.points[is_corner],
            corner_starts,
            corner_patches,
        )
