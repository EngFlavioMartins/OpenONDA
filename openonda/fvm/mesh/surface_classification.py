"""Searches on a triangulated surface: overlap with boxes, nearest points, inside or outside."""

from __future__ import annotations

from functools import cached_property
from typing import NamedTuple

import numpy as np
import pyvista as pv

from openonda.core._numba import cacheable_njit as njit

from .geometry import Vector, along, cross, dot, dot_xzy, minus, row

# A triangle that fills more buckets than this is not sorted into them; every search tests it.
_MAX_TRIANGLE_BUCKETS = 4096
# Directions of the rays that decide whether a point is inside, tried in this order.
_RAY_DIRECTIONS = np.array(
    [(1.0, 0.0, 0.0), (0.371390, 0.915670, 0.151340), (-0.591100, 0.283900, 0.755100)]
)
_RAY_DIRECTIONS /= np.linalg.norm(_RAY_DIRECTIONS, axis=1)[:, np.newaxis]
# Rounding margins of a ray hit: of its position and its angle to the triangle, and of its
# distance to a triangle edge.
_HIT_TOLERANCE = 1.0e-9
_EDGE_TOLERANCE = 1.0e-6


class TriangleGrid(NamedTuple):
    """Triangles of a surface sorted into cubic buckets, for compiled searches.

    Attributes
    ----------
    triangles : numpy.ndarray
        Corners in m, shape ``(n, 3, 3)``.
    lower, upper : numpy.ndarray
        Bounds of each triangle in m, shape ``(n, 3)``.
    origin : numpy.ndarray
        Lower corner of the first bucket in m.
    size : float
        Edge length of a bucket in m.
    shape : numpy.ndarray
        Number of buckets along each axis.
    keys : numpy.ndarray
        Numbers ``x + shape[0] * (y + shape[1] * z)`` of the filled buckets, ascending.
    starts : numpy.ndarray
        First entry of each filled bucket in ``members``, and the total.
    members : numpy.ndarray
        Triangles of the filled buckets, ascending in each bucket.
    oversized : numpy.ndarray
        Triangles that are in no bucket, because they would fill too many.
    """

    triangles: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    origin: np.ndarray
    size: float
    shape: np.ndarray
    keys: np.ndarray
    starts: np.ndarray
    members: np.ndarray
    oversized: np.ndarray


class SearchMemory(NamedTuple):
    """Work arrays that consecutive bucket searches share.

    ``found`` holds the triangles of the last search, ``last_search`` the number
    of the search that found each triangle, ``n_searches`` one counter.
    """

    found: np.ndarray
    last_search: np.ndarray
    n_searches: np.ndarray


@njit(cache=True)
def search_memory(n_triangles: int) -> SearchMemory:
    """Return the work arrays for searches among ``n_triangles`` triangles."""
    return SearchMemory(
        np.empty(n_triangles, dtype=np.int64),
        np.zeros(n_triangles, dtype=np.int64),
        np.zeros(1, dtype=np.int64),
    )


@njit(cache=True)
def _bucket_entries(
    first: np.ndarray, last: np.ndarray, shape: np.ndarray, members: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the number of each bucket that each of ``members`` meets, and the member."""
    n_entries = 0
    for triangle in members:
        n_entries += np.prod(last[triangle] - first[triangle] + 1)
    keys = np.empty(n_entries, dtype=np.int64)
    triangles = np.empty(n_entries, dtype=np.int64)
    entry = 0
    for triangle in members:
        for z in range(first[triangle, 2], last[triangle, 2] + 1):
            for y in range(first[triangle, 1], last[triangle, 1] + 1):
                for x in range(first[triangle, 0], last[triangle, 0] + 1):
                    keys[entry] = x + shape[0] * (y + shape[1] * z)
                    triangles[entry] = triangle
                    entry += 1
    return keys, triangles


def _build_grid(triangles: np.ndarray) -> TriangleGrid:
    """Sort triangles into buckets of twice the median of their shortest edges.

    The shortest edge keeps the buckets small on long, thin triangles.
    """
    edges = np.linalg.norm(triangles - np.roll(triangles, -1, axis=1), axis=2)
    lower, upper = triangles.min(axis=1), triangles.max(axis=1)
    origin = lower.min(axis=0)
    size = 2.0 * float(np.median(edges.min(axis=1)))
    if size <= 0.0:
        size = max(float((upper.max(axis=0) - origin).max()) / 8.0, 1.0e-9)
    first = np.floor((lower - origin) / size).astype(np.int64)
    last = np.floor((upper - origin) / size).astype(np.int64)
    is_oversized = np.prod(last - first + 1, axis=1) > _MAX_TRIANGLE_BUCKETS
    shape = last[~is_oversized].max(axis=0, initial=0) + 1
    keys, members = _bucket_entries(first, last, shape, np.flatnonzero(~is_oversized))
    order = np.argsort(keys, kind="stable")
    filled, starts = np.unique(keys[order], return_index=True)
    return TriangleGrid(
        triangles,
        lower,
        upper,
        origin,
        size,
        shape,
        filled,
        np.append(starts, len(keys)),
        members[order],
        np.flatnonzero(is_oversized),
    )


@njit(cache=True)
def _bucket_range(grid: TriangleGrid, lower: float, upper: float, axis: int) -> tuple[int, int]:
    """Return the first and last bucket along an axis that an interval meets."""
    first = np.int64(np.floor((lower - grid.origin[axis]) / grid.size))
    last = np.int64(np.floor((upper - grid.origin[axis]) / grid.size))
    return first, last


@njit(cache=True)
def _collect(grid: TriangleGrid, lower: Vector, upper: Vector, memory: SearchMemory) -> int:
    """Put the triangles of the buckets that a box meets into ``memory``; return their number.

    Every triangle whose bounds meet the box is among them.
    """
    n_triangles = len(grid.triangles)
    x0, x1 = _bucket_range(grid, lower[0], upper[0], 0)
    y0, y1 = _bucket_range(grid, lower[1], upper[1], 1)
    z0, z1 = _bucket_range(grid, lower[2], upper[2], 2)
    # More buckets than this take longer than all triangles.
    if (x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) > max(4096, 4 * n_triangles):
        memory.found[:] = np.arange(n_triangles)
        return n_triangles
    memory.n_searches[0] += 1
    search = memory.n_searches[0]
    n_found = len(grid.oversized)
    memory.found[:n_found] = grid.oversized
    x0, x1 = max(x0, 0), min(x1, grid.shape[0] - 1)
    if x0 > x1:
        return n_found
    for z in range(max(z0, 0), min(z1, grid.shape[2] - 1) + 1):
        for y in range(max(y0, 0), min(y1, grid.shape[1] - 1) + 1):
            line = grid.shape[0] * (y + grid.shape[1] * z)
            bucket = np.searchsorted(grid.keys, line + x0)
            while bucket < len(grid.keys) and grid.keys[bucket] <= line + x1:
                for entry in range(grid.starts[bucket], grid.starts[bucket + 1]):
                    triangle = grid.members[entry]
                    if memory.last_search[triangle] != search:
                        memory.last_search[triangle] = search
                        memory.found[n_found] = triangle
                        n_found += 1
                bucket += 1
    return n_found


@njit(cache=True)
def _triangle_overlaps_box(
    grid: TriangleGrid, triangle: int, lower: Vector, upper: Vector, margin: float
) -> bool:
    """Whether a triangle meets or touches a box, by the separating-axis theorem.

    ``margin`` widens the box, in m2, in the tests across the triangle edges only.
    """
    for axis in range(3):
        if grid.lower[triangle, axis] > upper[axis] or grid.upper[triangle, axis] < lower[axis]:
            return False
    centre = (
        0.5 * (lower[0] + upper[0]),
        0.5 * (lower[1] + upper[1]),
        0.5 * (lower[2] + upper[2]),
    )
    half = (
        0.5 * (upper[0] - lower[0]),
        0.5 * (upper[1] - lower[1]),
        0.5 * (upper[2] - lower[2]),
    )
    a = minus(row(grid.triangles[triangle], 0), centre)
    b = minus(row(grid.triangles[triangle], 1), centre)
    c = minus(row(grid.triangles[triangle], 2), centre)
    for axis in range(3):
        if (
            max(a[axis], b[axis], c[axis]) < -half[axis]
            or min(a[axis], b[axis], c[axis]) > half[axis]
        ):
            return False
    edges = (minus(b, a), minus(c, b), minus(a, c))
    normal = cross(edges[0], edges[1])
    reach = half[0] * abs(normal[0]) + half[1] * abs(normal[1]) + half[2] * abs(normal[2])
    if abs(dot(normal, a)) > reach:
        return False
    for edge in edges:
        for axis in range(3):
            # The separating axis is the cross product of a coordinate axis and the edge.
            i, j = (axis + 1) % 3, (axis + 2) % 3
            u, v = -edge[j], edge[i]
            if u * u + v * v <= 1.0e-28:
                continue
            p, q, r = a[i] * u + a[j] * v, b[i] * u + b[j] * v, c[i] * u + c[j] * v
            reach = half[i] * abs(u) + half[j] * abs(v) + margin
            if max(p, q, r) < -reach or min(p, q, r) > reach:
                return False
    return True


@njit(cache=True)
def triangles_in_box(
    grid: TriangleGrid, lower: Vector, upper: Vector, memory: SearchMemory
) -> np.ndarray:
    """Return the triangles that meet or touch a box, ascending.

    The result is a view of ``memory`` that the next search overwrites.
    """
    n_kept = 0
    for i in range(_collect(grid, lower, upper, memory)):
        triangle = memory.found[i]
        if _triangle_overlaps_box(grid, triangle, lower, upper, 0.0):
            memory.found[n_kept] = triangle
            n_kept += 1
    memory.found[:n_kept].sort()
    return memory.found[:n_kept]


@njit(cache=True)
def _boxes_meet_surface(lower: np.ndarray, upper: np.ndarray, grid: TriangleGrid) -> np.ndarray:
    """Return which boxes a triangle meets or touches."""
    memory = search_memory(len(grid.triangles))
    margin = np.finfo(np.float64).eps
    meets = np.zeros(len(lower), dtype=np.bool_)
    for box in range(len(lower)):
        low, high = row(lower, box), row(upper, box)
        for i in range(_collect(grid, low, high, memory)):
            if _triangle_overlaps_box(grid, memory.found[i], low, high, margin):
                meets[box] = True
                break
    return meets


@njit(cache=True)
def _ray_hit(point: Vector, direction: Vector, triangle: np.ndarray) -> int:
    """Return 1 if a ray hits a triangle, 0 if not, -1 if it hits near an edge or a corner."""
    a = row(triangle, 0)
    first, second = minus(row(triangle, 1), a), minus(row(triangle, 2), a)
    across = cross(direction, second)
    determinant = dot(first, across)
    # Relative to the triangle size: a ray also hits small triangles that it grazes
    if abs(determinant) < _HIT_TOLERANCE * (dot(first, first) + dot(second, second)):
        return 0
    offset = minus(point, a)
    u = dot(offset, across) / determinant
    if not -_HIT_TOLERANCE <= u <= 1.0 + _HIT_TOLERANCE:
        return 0
    turned = cross(offset, first)
    v = dot(direction, turned) / determinant
    if v < -_HIT_TOLERANCE or u + v > 1.0 + _HIT_TOLERANCE:
        return 0
    if dot(second, turned) / determinant <= _HIT_TOLERANCE:
        return 0
    return -1 if min(abs(u), abs(v), abs(u + v - 1.0)) < _EDGE_TOLERANCE else 1


@njit(cache=True)
def _crossings(point: Vector, direction: Vector, grid: TriangleGrid, candidates: np.ndarray) -> int:
    """Return how many of the candidates a ray crosses, -1 if it hits an edge or a corner."""
    n_crossings = 0
    for triangle in candidates:
        hit = _ray_hit(point, direction, grid.triangles[triangle])
        if hit < 0:
            return -1
        n_crossings += hit
    return n_crossings


@njit(cache=True)
def _inside_kernel(points: np.ndarray, grid: TriangleGrid, directions: np.ndarray) -> np.ndarray:
    """Return 1 for points inside a closed surface, 0 outside, -1 where every ray hits an edge."""
    memory = search_memory(len(grid.triangles))
    everything = np.arange(len(grid.triangles))
    lower = np.array([grid.lower[:, axis].min() for axis in range(3)])
    upper = np.array([grid.upper[:, axis].max() for axis in range(3)])
    state = np.zeros(len(points), dtype=np.int64)
    for i in range(len(points)):
        if np.any(points[i] < lower) or np.any(points[i] > upper):
            continue
        point = row(points, i)
        # The first ray runs along x, so it stays in one line of buckets.
        n_found = _collect(grid, point, (upper[0], point[1], point[2]), memory)
        n_crossings = _crossings(point, row(directions, 0), grid, memory.found[:n_found])
        for trial in range(1, len(directions)):
            if n_crossings >= 0:
                break
            n_crossings = _crossings(point, row(directions, trial), grid, everything)
        state[i] = n_crossings % 2 if n_crossings >= 0 else -1
    return state


@njit(cache=True)
def _ratio(part: float, total: float) -> float:
    """Return ``part / total``, or ``part`` when the total is zero, on a degenerate triangle."""
    return part / total if total != 0.0 else part


@njit(cache=True)
def closest_point_on_triangle(point: Vector, a: Vector, b: Vector, c: Vector) -> Vector:
    """Return the point of a triangle that is nearest to ``point``.

    The corners and edges whose Voronoi regions hold the point come first, then
    the face (Ericson 2005, section 5.1.5).
    """
    ab, ac = minus(b, a), minus(c, a)
    from_a = minus(point, a)
    d1, d2 = dot_xzy(ab, from_a), dot_xzy(ac, from_a)
    if d1 <= 0.0 and d2 <= 0.0:
        return a
    from_b = minus(point, b)
    d3, d4 = dot_xzy(ab, from_b), dot_xzy(ac, from_b)
    if d3 >= 0.0 and d4 <= d3:
        return b
    from_c = minus(point, c)
    d5, d6 = dot_xzy(ab, from_c), dot_xzy(ac, from_c)
    if d6 >= 0.0 and d5 <= d6:
        return c
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return along(a, ab, _ratio(d1, d1 - d3))
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return along(a, ac, _ratio(d2, d2 - d6))
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and d4 >= d3 and d5 >= d6:
        return along(b, minus(c, b), _ratio(d4 - d3, (d4 - d3) + (d5 - d6)))
    total = va + vb + vc
    return along(along(a, ab, _ratio(vb, total)), ac, _ratio(vc, total))


@njit(cache=True)
def _is_farther(grid: TriangleGrid, triangle: int, point: Vector, distance: float) -> bool:
    """Whether the bounds of a triangle are clearly farther from a point than ``distance``."""
    gap = 0.0
    for axis in range(3):
        below = grid.lower[triangle, axis] - point[axis]
        above = point[axis] - grid.upper[triangle, axis]
        gap += max(below, above, 0.0) ** 2
    return gap > 1.000001 * distance * distance


@njit(cache=True)
def _nearest_kernel(
    points: np.ndarray, grid: TriangleGrid, first_radius: float, last_radius: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the nearest surface point of each point and its distance.

    The search box doubles until the nearest triangle in it is no farther than
    its half-width; beyond ``last_radius`` it holds all triangles. The first of
    equally near triangles counts.
    """
    n_triangles = len(grid.triangles)
    memory = search_memory(n_triangles)
    nearest, distances = np.empty((len(points), 3)), np.empty(len(points))
    for i in range(len(points)):
        point = row(points, i)
        radius = first_radius
        while True:
            reach = radius if radius <= last_radius else np.inf
            if reach == np.inf:
                candidates = np.arange(n_triangles)
            else:
                n_found = _collect(
                    grid,
                    along(point, (-1.0, -1.0, -1.0), radius),
                    along(point, (1.0, 1.0, 1.0), radius),
                    memory,
                )
                candidates = np.sort(memory.found[:n_found])
            best_distance = np.inf
            for triangle in candidates:
                if _is_farther(grid, triangle, point, best_distance):
                    continue
                corners = grid.triangles[triangle]
                candidate = closest_point_on_triangle(
                    point, row(corners, 0), row(corners, 1), row(corners, 2)
                )
                gap = minus(candidate, point)
                distance = np.sqrt(dot(gap, gap))
                if distance < best_distance:
                    best_distance = distance
                    nearest[i, 0], nearest[i, 1], nearest[i, 2] = candidate
            if best_distance <= reach:
                break
            radius *= 2.0
        distances[i] = best_distance
    return nearest, distances


class SurfaceIndex:
    """Searches on one triangulated surface.

    Parameters
    ----------
    triangles : array_like
        Corners of the triangles in m, shape ``(n, 3, 3)``.

    Raises
    ------
    ValueError
        If there is no triangle or the array has another shape.
    """

    def __init__(self, triangles: np.ndarray) -> None:
        triangles = np.ascontiguousarray(triangles, dtype=np.float64)
        if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not len(triangles):
            raise ValueError("A surface needs triangles of shape (n, 3, 3)")
        self.grid = _build_grid(triangles)
        self.lower = self.grid.lower.min(axis=0)
        self.upper = self.grid.upper.max(axis=0)

    @property
    def triangles(self) -> np.ndarray:
        """Corners of the triangles in m, shape ``(n, 3, 3)``."""
        return self.grid.triangles

    def meets_boxes(self, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        """Return which boxes the surface meets or touches.

        Parameters
        ----------
        lower, upper : numpy.ndarray
            Corners of the boxes in m, shape ``(n, 3)``.
        """
        return _boxes_meet_surface(_as_points(lower), _as_points(upper), self.grid)

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Return which points, shape ``(n, 3)`` in m, lie inside a closed surface.

        Raises
        ------
        RuntimeError
            If all trial rays of a point pass through an edge or a corner.
        """
        state = _inside_kernel(_as_points(points), self.grid, _RAY_DIRECTIONS)
        n_undecided = np.count_nonzero(state < 0)
        if n_undecided:
            raise RuntimeError(
                f"Every trial ray of {n_undecided} point(s) passes through an edge or a corner "
                "of the surface, so inside and outside cannot be told apart there"
            )
        return state == 1

    def nearest_points(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the nearest surface point of each point, and its distance in m."""
        span = float((self.upper - self.lower).max())
        size = self.grid.size
        return _nearest_kernel(_as_points(points), self.grid, size, 4.0 * max(span, size))

    def nearest_point(self, point: np.ndarray) -> tuple[np.ndarray, float]:
        """Return the surface point nearest to one point, and its distance in m."""
        nearest, distance = self.nearest_points(point)
        return nearest[0], float(distance[0])

    def nearest_triangles(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the nearest surface points, their distances in m and their triangles.

        VTK's cell locator finds them. Where triangles are equally near, it may
        take another one than :meth:`nearest_points`.
        """
        points = _as_points(points)
        triangles, nearest = self._vtk_surface.find_closest_cell(points, return_closest_point=True)
        distances = np.linalg.norm(nearest - points, axis=1)
        return nearest, distances, np.asarray(triangles, dtype=np.int64)

    @cached_property
    def _vtk_surface(self) -> pv.PolyData:
        """The triangles as a VTK surface without shared vertices."""
        corners = np.arange(3 * len(self.triangles)).reshape(-1, 3)
        return pv.PolyData.from_regular_faces(self.triangles.reshape(-1, 3), corners)


def _as_points(points: np.ndarray) -> np.ndarray:
    """Return finite coordinates as a contiguous array of shape ``(n, 3)``."""
    points = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
    if not np.all(np.isfinite(points)):
        raise ValueError("The coordinates of the points must be finite")
    return points
