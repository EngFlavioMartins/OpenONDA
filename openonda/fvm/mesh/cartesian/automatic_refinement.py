# SPDX-License-Identifier: GPL-3.0-or-later
"""Automatic refinement of the octree by the curvature and the proximity of surfaces.

The rules and their order are those of cfMesh: curvature, corners, patches that
are close without touching, and surface parts that are close. The curvature
comes from a quadric fitted to the points around each surface point.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

from numba import prange
import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..geometry import Vector, cross, dot, minus, plus, row
from ..surface_classification import (
    SearchMemory,
    SurfaceIndex,
    TriangleGrid,
    search_memory,
    triangles_in_box,
)
from .octree import SURFACE, Octree, leaf_at
from .surface import SharedEdges, connected_parts, share_edges
from .surface_search import nearest_on_triangle

_TINY = 1.0e-300
_SMALL = 1.0e-15

# Rules that leaves are tested against one by one.
_CURVATURE, _PATCHES, _PARTS = 0, 1, 2
# A leaf may be as large as this fraction of the radius of curvature.
_SIZE_PER_RADIUS = 0.2835
# Radius around the centre of a leaf in which surfaces count as close, in units of its size.
_PATCH_REACH, _PART_REACH = 1.733, 1.732


class _Surface(NamedTuple):
    """The box sides and the bodies as the rules see them.

    Attributes
    ----------
    patch : numpy.ndarray
        Patch of each triangle.
    sides : numpy.ndarray
        Edge at each side of the triangles, shape ``(n, 3)``.
    pairs : numpy.ndarray
        The two triangles at each edge.
    edges : numpy.ndarray
        Start and end of each edge in m, shape ``(n_edges, 2, 3)``.
    curvature : numpy.ndarray
        Mean curvature at each triangle in 1/m.
    lines : numpy.ndarray
        Start and end in m of the edges between two patches.
    line_points : numpy.ndarray
        Numbers of these points.
    line_curvature : numpy.ndarray
        Curvature of the patch boundary at each of these edges in 1/m.
    line_group : numpy.ndarray
        Patch boundary, from corner to corner, that each of these edges is part of.
    patches_meet, groups_meet : numpy.ndarray
        Whether two patches have a common edge, and two patch boundaries a corner.
    """

    patch: np.ndarray
    sides: np.ndarray
    pairs: np.ndarray
    edges: np.ndarray
    curvature: np.ndarray
    lines: np.ndarray
    line_points: np.ndarray
    line_curvature: np.ndarray
    line_group: np.ndarray
    patches_meet: np.ndarray
    groups_meet: np.ndarray


# Curvature of the surface
@njit(cache=True)
def _solve_as_openfoam(matrix: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Solve a small linear system with the pivots of OpenFOAM, which replaces zero pivots."""
    size = len(source)
    values, solution = matrix.copy(), source.copy()
    pivots = np.zeros(size, dtype=np.int64)
    scale = np.array([1.0 / np.abs(values[i]).max() for i in range(size)])
    for j in range(size):
        largest = 0.0
        for i in range(size):
            for k in range(min(i, j)):
                values[i, j] -= values[i, k] * values[k, j]
            if i >= j and scale[i] * abs(values[i, j]) >= largest:
                pivots[j], largest = i, scale[i] * abs(values[i, j])
        best = pivots[j]
        if best != j:
            for k in range(size):
                values[j, k], values[best, k] = values[best, k], values[j, k]
            scale[best] = scale[j]
        if values[j, j] == 0.0:
            values[j, j] = _SMALL
        values[j + 1 :, j] *= 1.0 / values[j, j]
    for i in range(size):
        best = pivots[i]
        solution[i], solution[best] = solution[best], solution[i]
        for j in range(i):
            solution[i] -= values[i, j] * solution[j]
    for i in range(size - 1, -1, -1):
        for j in range(i + 1, size):
            solution[i] -= values[i, j] * solution[j]
        solution[i] /= values[i, i]
    return solution


@njit(cache=True)
def _fit_quadric(offsets: np.ndarray, x_axis: Vector, y_axis: Vector, normal: Vector) -> np.ndarray:
    """Fit ``z = a x**2 + b y**2 + c x y + d x + e y`` to points and return the coefficients."""
    matrix, source = np.zeros((5, 5)), np.zeros(5)
    for i in range(len(offsets)):
        offset = row(offsets, i)
        x, y, z = dot(offset, x_axis), dot(offset, y_axis), dot(offset, normal)
        terms = x * x, y * y, x * y, x, y
        for j in range(5):
            source[j] += terms[j] * z
            for k in range(5):
                matrix[j, k] += terms[j] * terms[k]
    for j in range(1, 5):
        if abs(matrix[j, j]) < _SMALL:
            matrix[j, j] = _SMALL
    return _solve_as_openfoam(matrix, source)


@njit(cache=True)
def _curvature_at(offsets: np.ndarray, normal: Vector) -> float:
    """Return the mean curvature in 1/m of a quadric fitted to the points around one.

    Parameters
    ----------
    offsets : numpy.ndarray
        Vectors in m from the point to the points around it.
    normal : tuple of float
        First normal of the surface. Up to ten fits turn it into the normal of the quadric.
    """
    length = np.sqrt(dot(normal, normal))
    if length < _TINY:
        raise ValueError("The triangles around a surface point have no common normal")
    normal = normal[0] / length, normal[1] / length, normal[2] / length
    coefficients = np.zeros(5)
    for _ in range(10):
        length = np.sqrt(dot(normal, normal))
        # At a sharp tip the slopes of the fit grow without limit and the normal vanishes.
        if not length > 0.0:
            return 0.0
        unit = normal[0] / length, normal[1] / length, normal[2] / length
        size_squared = 0.0
        for i in range(len(offsets)):
            offset = row(offsets, i)
            height = dot(offset, unit)
            tangent = minus(offset, (height * unit[0], height * unit[1], height * unit[2]))
            size_squared = dot(tangent, tangent)
            if size_squared >= _TINY:
                break
        if not size_squared >= _TINY:
            return 0.0
        size = np.sqrt(size_squared)
        x_axis = tangent[0] / size, tangent[1] / size, tangent[2] / size
        y_axis = cross(normal, x_axis)
        coefficients = _fit_quadric(offsets, x_axis, y_axis, normal)
        a, b = coefficients[3], coefficients[4]
        if abs(a) <= _SMALL and abs(b) <= _SMALL:
            break
        size = np.sqrt(1.0 + a * a + b * b)
        normal = (
            normal[0] / size - a * x_axis[0] / size - b * y_axis[0] / size,
            normal[1] / size - a * x_axis[1] / size - b * y_axis[1] / size,
            normal[2] / size - a * x_axis[2] / size - b * y_axis[2] / size,
        )
    return coefficients[0] + coefficients[1]


@njit(cache=True)
def _vertices_around(
    vertex: int, corners: np.ndarray, starts: np.ndarray, triangles_at: np.ndarray
) -> np.ndarray:
    """Return the vertices that share a triangle with one, each once."""
    triangles = triangles_at[starts[vertex] : starts[vertex + 1]]
    found = np.empty(2 * len(triangles), dtype=np.int64)
    n_found = 0
    for triangle in triangles:
        for other in corners[triangle]:
            if other != vertex and other not in found[:n_found]:
                found[n_found] = other
                n_found += 1
    return found[:n_found]


@njit(cache=True)
def _vertex_curvatures(
    points: np.ndarray, corners: np.ndarray, starts: np.ndarray, triangles_at: np.ndarray
) -> np.ndarray:
    """Return the mean curvature in 1/m at the vertices of a triangulated surface.

    It is averaged twice with the mean of the vertices around.

    Parameters
    ----------
    points : numpy.ndarray
        Coordinates of the vertices in m.
    corners : numpy.ndarray
        Vertices of each triangle.
    starts, triangles_at : numpy.ndarray
        Triangles at each vertex, packed.
    """
    n_vertices = len(points)
    curvature = np.empty(n_vertices)
    for vertex in range(n_vertices):
        near = _vertices_around(vertex, corners, starts, triangles_at)
        # Up to five points do not determine a quadric, so the next ones join.
        if len(near) <= 5:
            for other in near.copy():
                near = np.append(near, _vertices_around(other, corners, starts, triangles_at))
        near = np.unique(near)
        normal = 0.0, 0.0, 0.0
        for triangle in triangles_at[starts[vertex] : starts[vertex + 1]]:
            a, b, c = corners[triangle]
            origin = row(points, a)
            normal = plus(
                normal, cross(minus(row(points, b), origin), minus(row(points, c), origin))
            )
        curvature[vertex] = _curvature_at(points[near] - points[vertex], normal)
    for _ in range(2):
        previous = curvature.copy()
        for vertex in range(n_vertices):
            near = _vertices_around(vertex, corners, starts, triangles_at)
            total = 0.0
            for other in near:
                total += previous[other]
            curvature[vertex] = 0.5 * (previous[vertex] + total / len(near))
    return curvature


def _triangle_curvatures(shared: SharedEdges, patch: np.ndarray) -> np.ndarray:
    """Return the curvature in 1/m at each triangle. Each patch is a surface of its own."""
    n_patches = int(patch.max()) + 1
    keys, corners = np.unique(shared.corners * n_patches + patch[:, None], return_inverse=True)
    corners = corners.reshape(-1, 3)
    order = np.argsort(corners.ravel(), kind="stable")
    starts = np.searchsorted(corners.ravel()[order], np.arange(len(keys) + 1))
    curvature = _vertex_curvatures(shared.points[keys // n_patches], corners, starts, order // 3)
    return curvature[corners].sum(axis=1) / 3.0


# Boundaries between patches
def _line_curvatures(points: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """Return the curvature in 1/m of the patch boundaries at each of their edges.

    At a point with two edges it is the angle between them per mean length.
    """
    ends = lines.ravel()
    at_point = np.argsort(ends, kind="stable")
    n_lines = np.bincount(ends, minlength=len(points))
    first = at_point[np.cumsum(n_lines)[n_lines == 2] - 2] // 2
    second = at_point[np.cumsum(n_lines)[n_lines == 2] - 1] // 2
    vectors = points[lines[:, 1]] - points[lines[:, 0]]
    length = np.linalg.norm(vectors, axis=1) + _TINY
    direction = vectors / length[:, np.newaxis]
    cosine = np.clip(np.einsum("ij,ij->i", direction[first], direction[second]), -1.0, 1.0)
    curvature = np.zeros(len(points))
    curvature[n_lines == 2] = np.arccos(cosine) / (0.5 * (length[first] + length[second]))
    return curvature[lines].mean(axis=1)


def _group_lines(n_points: int, lines: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Number the patch boundary of each edge, from corner to corner; tell which ones meet.

    Three or more edges between patches meet at a corner.
    """
    ends = lines.ravel()
    line = np.argsort(ends, kind="stable") // 2
    n_lines = np.bincount(ends, minlength=n_points)
    last = np.cumsum(n_lines) - 1
    is_link = n_lines == 2
    group = connected_parts(
        len(lines), np.column_stack((line[last[is_link] - 1], line[last[is_link]]))
    )
    at_corner = np.zeros((n_points, int(group.max()) + 1), dtype=np.int64)
    at_corner[ends, np.repeat(group, 2)] = 1
    at_corner = at_corner[n_lines >= 3]
    return group, at_corner.T @ at_corner > 0


def _describe_surface(
    groups: Sequence[tuple[str, np.ndarray]],
) -> tuple[_Surface, TriangleGrid, np.ndarray]:
    """Return the surface of named groups of triangles, its search grid and its corners in m."""
    names = sorted({name for name, _ in groups})
    groups = sorted(groups, key=lambda group: group[0])
    triangles = np.concatenate([triangles for _, triangles in groups])
    patch = np.repeat(
        [names.index(name) for name, _ in groups], [len(triangles) for _, triangles in groups]
    )
    shared = share_edges(triangles)
    sides = patch[shared.pairs]
    is_line = (shared.count == 2) & (sides[:, 0] != sides[:, 1])
    lines = shared.edges[is_line]
    patches_meet = np.zeros((len(names), len(names)), dtype=bool)
    patches_meet[sides[is_line, 0], sides[is_line, 1]] = True
    n_points = len(shared.points)
    if len(lines):
        group, groups_meet = _group_lines(n_points, lines)
    else:
        group, groups_meet = np.empty(0, dtype=np.int64), np.empty((0, 0), dtype=bool)
    surface = _Surface(
        patch,
        shared.sides,
        shared.pairs,
        shared.points[shared.edges],
        _triangle_curvatures(shared, patch),
        shared.points[lines],
        lines,
        _line_curvatures(shared.points, lines),
        group,
        patches_meet | patches_meet.T,
        groups_meet,
    )
    corners = shared.points[np.bincount(lines.ravel(), minlength=n_points) >= 3]
    return surface, SurfaceIndex(triangles).grid, corners


# Rules
@njit(cache=True)
def _distance_squared(point: Vector, edge: np.ndarray, is_segment: bool) -> float:
    """Return the squared distance in m2 of a point from an edge or from its whole line."""
    start = row(edge, 0)
    direction = minus(row(edge, 1), start)
    fraction = dot(direction, minus(point, start)) / (dot(direction, direction) + _TINY)
    if is_segment:
        fraction = min(max(fraction, 0.0), 1.0)
    gap = minus(
        (
            start[0] + fraction * direction[0],
            start[1] + fraction * direction[1],
            start[2] + fraction * direction[2],
        ),
        point,
    )
    return dot(gap, gap)


@njit(cache=True)
def _crosses_box(line: np.ndarray, lower: Vector, upper: Vector) -> bool:
    """Whether a segment meets or touches a box."""
    enter, leave = 0.0, 1.0
    for axis in range(3):
        start, length = line[0, axis], line[1, axis] - line[0, axis]
        if length == 0.0:
            if not lower[axis] <= start <= upper[axis]:
                return False
            continue
        first, last = (lower[axis] - start) / length, (upper[axis] - start) / length
        enter, leave = max(enter, min(first, last)), min(leave, max(first, last))
    return enter <= leave


@njit(cache=True)
def _largest_curvature(
    lower: Vector, upper: Vector, surface: _Surface, grid: TriangleGrid, memory: SearchMemory
) -> float:
    """Return the largest curvature in 1/m of the triangles and patch boundaries in a box."""
    largest = 0.0
    for triangle in triangles_in_box(grid, lower, upper, memory):
        largest = max(largest, abs(surface.curvature[triangle]))
    for line in range(len(surface.lines)):
        if _crosses_box(surface.lines[line], lower, upper):
            largest = max(largest, surface.line_curvature[line])
    return largest


@njit(cache=True)
def _triangles_near(
    centre: Vector, radius: float, grid: TriangleGrid, memory: SearchMemory
) -> np.ndarray:
    """Return the triangles closer to a point than a radius, ascending."""
    lower = centre[0] - radius, centre[1] - radius, centre[2] - radius
    upper = centre[0] + radius, centre[1] + radius, centre[2] + radius
    near = triangles_in_box(grid, lower, upper, memory)
    n_near = 0
    for triangle in near:
        corners = grid.triangles[triangle]
        nearest = nearest_on_triangle(centre, row(corners, 0), row(corners, 1), row(corners, 2))
        gap = minus(nearest, centre)
        if dot(gap, gap) < radius * radius:
            near[n_near] = triangle
            n_near += 1
    return near[:n_near]


@njit(cache=True)
def _lines_near(centre: Vector, radius: float, surface: _Surface) -> np.ndarray:
    """Return the edges between patches that are closer to a point than a radius."""
    is_near = np.empty(len(surface.lines), dtype=np.bool_)
    for line in range(len(surface.lines)):
        gap_squared = _distance_squared(centre, surface.lines[line], is_segment=True)
        is_near[line] = gap_squared < radius * radius
    return np.flatnonzero(is_near)


@njit(cache=True)
def _has_strangers(members: np.ndarray, meets: np.ndarray) -> bool:
    """Whether two different members do not meet each other."""
    present = np.unique(members)
    for i in range(len(present)):
        for j in range(i):
            if not meets[present[i], present[j]]:
                return True
    return False


@njit(cache=True)
def _triangles_fall_apart(
    near: np.ndarray, centre: Vector, radius: float, surface: _Surface, is_open: np.ndarray
) -> bool:
    """Whether triangles form more than one part around a point.

    Two triangles are linked by a common edge whose line passes the point
    within the radius. ``is_open`` is a work array that is false everywhere.
    """
    if len(near) == 0:
        return False
    is_open[near] = True
    front = [near[0]]
    is_open[near[0]] = False
    n_linked = 1
    while len(front) > 0:
        for edge in surface.sides[front.pop()]:
            gap_squared = _distance_squared(centre, surface.edges[edge], is_segment=False)
            if gap_squared >= radius * radius:
                continue
            for other in surface.pairs[edge]:
                if is_open[other]:
                    is_open[other] = False
                    front.append(other)
                    n_linked += 1
    is_open[near] = False
    return n_linked < len(near)


@njit(cache=True)
def _lines_fall_apart(near: np.ndarray, centre: Vector, radius: float, surface: _Surface) -> bool:
    """Whether edges between patches form more than one part around a point.

    Two edges are linked by a common end closer to the point than the radius.
    """
    if len(near) == 0:
        return False
    is_open = np.ones(len(near), dtype=np.bool_)
    front = [0]
    is_open[0] = False
    while len(front) > 0:
        line = near[front.pop()]
        for end in range(2):
            gap = minus(row(surface.lines[line], end), centre)
            if dot(gap, gap) >= radius * radius:
                continue
            for i in np.flatnonzero(is_open):
                if surface.line_points[line, end] in surface.line_points[near[i]]:
                    is_open[i] = False
                    front.append(i)
    return bool(np.any(is_open))


@njit(cache=True, parallel=True)
def _needs_smaller_cells(
    rule: int,
    lower: np.ndarray,
    size: np.ndarray,
    tolerance: float,
    surface: _Surface,
    grid: TriangleGrid,
) -> np.ndarray:
    """Return which leaves, given by lower corner and size in m, a rule asks to split."""
    is_split = np.zeros(len(lower), dtype=np.bool_)
    n_shares = min(len(lower), 64)
    for share in prange(n_shares):
        memory = search_memory(len(surface.patch))
        is_open = np.zeros(len(surface.patch), dtype=np.bool_)
        for leaf in range(share, len(lower), n_shares):
            low, width = row(lower, leaf), size[leaf]
            high = low[0] + width, low[1] + width, low[2] + width
            if rule == _CURVATURE:
                curvature = _largest_curvature(
                    (low[0] - tolerance, low[1] - tolerance, low[2] - tolerance),
                    (high[0] + tolerance, high[1] + tolerance, high[2] + tolerance),
                    surface,
                    grid,
                    memory,
                )
                is_split[leaf] = width > _SIZE_PER_RADIUS / (curvature + _SMALL)
                continue
            centre = 0.5 * (low[0] + high[0]), 0.5 * (low[1] + high[1]), 0.5 * (low[2] + high[2])
            radius = (_PATCH_REACH if rule == _PATCHES else _PART_REACH) * width
            triangles = _triangles_near(centre, radius, grid, memory)
            lines = _lines_near(centre, radius, surface)
            if rule == _PATCHES:
                is_split[leaf] = _has_strangers(
                    surface.patch[triangles], surface.patches_meet
                ) or _has_strangers(surface.line_group[lines], surface.groups_meet)
            else:
                is_split[leaf] = _triangles_fall_apart(
                    triangles, centre, radius, surface, is_open
                ) or _lines_fall_apart(lines, centre, radius, surface)
    return is_split


def _with_close_corners(octree: Octree, candidates: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Return the mask of the leaves with two corners in or close to them."""
    tree = octree.tree
    selected = np.zeros(len(tree.leaves), dtype=bool)
    corner_in: dict[int, np.ndarray] = {}
    for corner in corners:
        leaf = leaf_at(tree, *np.floor((corner - tree.origin) / tree.size).astype(np.int64))
        if leaf in corner_in:
            selected[leaf] = True
        elif leaf >= 0:
            corner_in[leaf] = corner
    for leaf in np.intersect1d(candidates, list(corner_in)):
        size = tree.size * tree.leaves[leaf, 3]
        centre = tree.origin + tree.size * tree.leaves[leaf, :3] + 0.5 * size
        for other, corner in corner_in.items():
            if other != leaf and np.linalg.norm(corner - centre) < _PART_REACH * size:
                selected[[leaf, other]] = True
                break
    return selected


def refine_automatically(
    octree: Octree, groups: Sequence[tuple[str, np.ndarray]], level: int
) -> dict[str, list[int]]:
    """Split the leaves at the surfaces where these are curved or close to each other.

    Parameters
    ----------
    octree : Octree
        Octree to refine.
    groups : sequence of tuple
        Patch and triangles in m, shape ``(n, 3, 3)``, of the box sides and the bodies.
    level : int
        Level down to which the rules split leaves.

    Returns
    -------
    dict of str to list of int
        Number of leaves that each rule selected in each round. The leaves that
        touch them are split too.
    """
    surface, grid, corners = _describe_surface(groups)
    tolerance = _SMALL * octree.tree.size * 2**octree.tree.max_level
    rules = {"curvature": _CURVATURE, "corners": None, "partitions": _PATCHES, "proximity": _PARTS}
    history: dict[str, list[int]] = {name: [] for name in rules}
    for name, rule in rules.items():
        while not history[name] or history[name][-1]:
            leaves = octree.leaves
            candidates = np.flatnonzero((leaves[:, 4] < level) & (leaves[:, 5] == SURFACE))
            if rule is None:
                selected = _with_close_corners(octree, candidates, corners)
            else:
                lower, _ = octree.corners(leaves[candidates])
                size = octree.tree.size * leaves[candidates, 3]
                selected = np.zeros(len(leaves), dtype=bool)
                selected[candidates] = _needs_smaller_cells(
                    rule, lower, size, tolerance, surface, grid
                )
            history[name].append(octree.refine(selected, with_layer=True))
    return history
