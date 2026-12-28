"""Segment entries and nearest faces of a triangulated surface, with a uniform grid of triangles.

The triangles are sorted into the cells of a uniform grid that their bounding boxes
overlap. A segment is tested against the triangles of the cells it passes through,
found by walking the grid along the segment. Each test is the intersection of the
segment with the plane of the triangle followed by a barycentric test. A point finds
its nearest triangle in the rings of cells around it.

An entry is a crossing against the triangle normal, which points into the fluid.
Tangent segments and crossings along the normal (exits from the solid) do not count.
"""

from __future__ import annotations

from numba import prange
import numpy as np
from scipy.spatial import cKDTree

from openonda.core._numba import cacheable_njit as njit

__all__ = ["TriangleGrid"]

# A hit may lie this far outside a triangle, in barycentric coordinates, so that a
# segment through an edge shared by two triangles is found in at least one of them.
_BARYCENTRIC_SLACK = 1.0e-9
# Largest normal component of the direction, in units of the segment length, of a
# segment taken as tangent to a triangle.
_TANGENT_SLACK = 1.0e-12
# Relative difference below which two triangles are equally near to a point: far above the
# round-off of the distances to an edge or a vertex that they share.
_EQUAL_DISTANCE = 1.0e-6
# Smallest height over the plane of a triangle, relative to its distance, that gives a side.
_CLEAR_HEIGHT = 1.0e-6
# Rings of grid cells searched around a point, at least and at most.
_RINGS = (4, 16)
# Largest number of grid cells; the cells grow beyond the triangle size to respect it.
_MAX_CELLS = 4_000_000


@njit(cache=True)
def _cell_index(position: float, origin: float, inverse_size: float, count: int) -> int:
    """Return the cell of a coordinate along one axis, the nearest one if outside the grid."""
    index = np.floor((position - origin) * inverse_size)
    return int(min(max(index, 0.0), count - 1.0))


@njit(cache=True)
def _cell_ranges(
    triangles: np.ndarray,
    origin: np.ndarray,
    inverse_size: np.ndarray,
    shape: np.ndarray,
    margin: float,
) -> np.ndarray:
    """Return the first and last cell on each axis of the bounding box of each triangle."""
    ranges = np.empty((triangles.shape[0], 3, 2), dtype=np.int64)
    for triangle in range(triangles.shape[0]):
        for axis in range(3):
            a = triangles[triangle, 0, axis]
            b = triangles[triangle, 1, axis]
            c = triangles[triangle, 2, axis]
            for side, position in enumerate((min(a, b, c) - margin, max(a, b, c) + margin)):
                ranges[triangle, axis, side] = _cell_index(
                    position, origin[axis], inverse_size[axis], shape[axis]
                )
    return ranges


@njit(cache=True)
def _sort_into_cells(ranges: np.ndarray, shape: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the start of the triangle list of each cell and the lists one after another."""
    start = np.zeros(shape[0] * shape[1] * shape[2] + 1, dtype=np.int64)
    for i_range, j_range, k_range in ranges:
        for i in range(i_range[0], i_range[1] + 1):
            for j in range(j_range[0], j_range[1] + 1):
                for k in range(k_range[0], k_range[1] + 1):
                    start[(i * shape[1] + j) * shape[2] + k + 1] += 1
    start = np.cumsum(start)
    write = start.copy()
    members = np.empty(start[-1], dtype=np.int64)
    for triangle in range(ranges.shape[0]):
        i_range, j_range, k_range = ranges[triangle]
        for i in range(i_range[0], i_range[1] + 1):
            for j in range(j_range[0], j_range[1] + 1):
                for k in range(k_range[0], k_range[1] + 1):
                    cell = (i * shape[1] + j) * shape[2] + k
                    members[write[cell]] = triangle
                    write[cell] += 1
    return start, members


@njit(cache=True)
def _clip_to_grid(
    begin: np.ndarray, delta: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> tuple[float, float]:
    """Return the parameters at which a segment enters and leaves a box; it misses if they swap."""
    enter = 0.0
    leave = 1.0
    for axis in range(3):
        if delta[axis] == 0.0:
            if begin[axis] < lower[axis] or begin[axis] > upper[axis]:
                return 1.0, 0.0
        else:
            first = (lower[axis] - begin[axis]) / delta[axis]
            second = (upper[axis] - begin[axis]) / delta[axis]
            enter = max(enter, min(first, second))
            leave = min(leave, max(first, second))
    return enter, leave


@njit(cache=True)
def _dot(a: np.ndarray | tuple[float, float, float], b: tuple[float, float, float]) -> float:
    """Return the scalar product of two vectors."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True)
def _offset(
    points: np.ndarray, row: int, column: int, origin: np.ndarray
) -> tuple[float, float, float]:
    """Return the vector from ``origin`` to the vertex ``column`` of triangle ``row``."""
    return (
        points[row, column, 0] - origin[0],
        points[row, column, 1] - origin[1],
        points[row, column, 2] - origin[2],
    )


@njit(cache=True)
def _entry_parameter(
    begin: np.ndarray,
    delta: np.ndarray,
    length: float,
    triangle: int,
    triangles: np.ndarray,
    normals: np.ndarray,
    limit: float,
) -> float:
    """Return where a segment enters the solid through a triangle, or ``limit`` if not before it."""
    normal = (normals[triangle, 0], normals[triangle, 1], normals[triangle, 2])
    approach = _dot(delta, normal)
    if approach >= -_TANGENT_SLACK * length:
        return limit
    corner = (
        triangles[triangle, 0, 0],
        triangles[triangle, 0, 1],
        triangles[triangle, 0, 2],
    )
    to_corner = (corner[0] - begin[0], corner[1] - begin[1], corner[2] - begin[2])
    time = _dot(to_corner, normal) / approach
    if time < 0.0 or time > 1.0 or time >= limit:
        return limit
    hit = (
        begin[0] + time * delta[0] - corner[0],
        begin[1] + time * delta[1] - corner[1],
        begin[2] + time * delta[2] - corner[2],
    )
    u = _offset(triangles, triangle, 1, corner)
    v = _offset(triangles, triangle, 2, corner)
    uu, uv, vv = _dot(u, u), _dot(u, v), _dot(v, v)
    hit_u, hit_v = _dot(hit, u), _dot(hit, v)
    determinant = uu * vv - uv * uv
    along_u = (vv * hit_u - uv * hit_v) / determinant
    along_v = (uu * hit_v - uv * hit_u) / determinant
    if (
        along_u < -_BARYCENTRIC_SLACK
        or along_v < -_BARYCENTRIC_SLACK
        or along_u + along_v > 1.0 + _BARYCENTRIC_SLACK
    ):
        return limit
    return time


@njit(cache=True)
def _first_entry(
    begin: tuple[float, float, float],
    delta: tuple[float, float, float],
    triangles: np.ndarray,
    normals: np.ndarray,
    origin: np.ndarray,
    inverse_size: np.ndarray,
    shape: np.ndarray,
    start: np.ndarray,
    members: np.ndarray,
) -> tuple[float, int]:
    """Return the parameter of the first entry of a segment and its triangle, or inf and -1."""
    entered = -1
    length = np.sqrt(_dot(delta, delta))
    if length == 0.0:
        return np.inf, entered
    enter, leave = _clip_to_grid(begin, delta, origin, origin + shape / inverse_size)
    if enter > leave:
        return np.inf, entered
    cell = np.zeros(3, dtype=np.int64)
    step = np.zeros(3, dtype=np.int64)
    # Parameters of the next cell boundary on each axis and between two boundaries.
    crossing = np.zeros(3)
    interval = np.zeros(3)
    for axis in range(3):
        position = begin[axis] + enter * delta[axis]
        index = _cell_index(position, origin[axis], inverse_size[axis], shape[axis])
        cell[axis] = index
        if delta[axis] == 0.0:
            crossing[axis] = interval[axis] = np.inf
            continue
        step[axis] = 1 if delta[axis] > 0.0 else -1
        boundary = origin[axis] + (index + max(step[axis], 0)) / inverse_size[axis]
        crossing[axis] = (boundary - begin[axis]) / delta[axis]
        interval[axis] = step[axis] / (inverse_size[axis] * delta[axis])

    best = np.inf
    while True:
        index = (cell[0] * shape[1] + cell[1]) * shape[2] + cell[2]
        for item in range(start[index], start[index + 1]):
            triangle = members[item]
            time = _entry_parameter(begin, delta, length, triangle, triangles, normals, best)
            if time < best:
                best = time
                entered = triangle
        axis = 0
        if crossing[1] < crossing[axis]:
            axis = 1
        if crossing[2] < crossing[axis]:
            axis = 2
        # A hit before the next cell boundary is the first: later cells lie beyond it.
        if crossing[axis] > leave or best <= crossing[axis]:
            return best, entered
        cell[axis] += step[axis]
        if cell[axis] < 0 or cell[axis] >= shape[axis]:
            return best, entered
        crossing[axis] += interval[axis]


@njit(cache=True, parallel=True)
def _first_entries(
    starts: np.ndarray,
    ends: np.ndarray,
    triangles: np.ndarray,
    normals: np.ndarray,
    origin: np.ndarray,
    inverse_size: np.ndarray,
    shape: np.ndarray,
    start: np.ndarray,
    members: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the parameter of the first entry of each segment and its triangle, or inf and -1."""
    fraction = np.empty(starts.shape[0])
    entered = np.empty(starts.shape[0], dtype=np.int64)
    for segment in prange(starts.shape[0]):
        begin = (starts[segment, 0], starts[segment, 1], starts[segment, 2])
        delta = (
            ends[segment, 0] - begin[0],
            ends[segment, 1] - begin[1],
            ends[segment, 2] - begin[2],
        )
        fraction[segment], entered[segment] = _first_entry(
            begin, delta, triangles, normals, origin, inverse_size, shape, start, members
        )
    return fraction, entered


@njit(cache=True)
def _distance_to_triangle(
    point: tuple[float, float, float], triangle: int, triangles: np.ndarray, normals: np.ndarray
) -> tuple[float, float]:
    """Return the distance of a point to a triangle and its height over the plane."""
    corner = (
        triangles[triangle, 0, 0],
        triangles[triangle, 0, 1],
        triangles[triangle, 0, 2],
    )
    u = _offset(triangles, triangle, 1, corner)
    v = _offset(triangles, triangle, 2, corner)
    w = (point[0] - corner[0], point[1] - corner[1], point[2] - corner[2])
    height = _dot(w, (normals[triangle, 0], normals[triangle, 1], normals[triangle, 2]))
    uu, uv, vv = _dot(u, u), _dot(u, v), _dot(v, v)
    wu, wv = _dot(w, u), _dot(w, v)
    # Barycentric coordinates times the positive determinant.
    determinant = uu * vv - uv * uv
    along_u = vv * wu - uv * wv
    along_v = uu * wv - uv * wu
    slack = _BARYCENTRIC_SLACK * determinant
    if along_u > slack and along_v > slack and along_u + along_v < determinant - slack:
        return abs(height), height
    nearest = np.inf
    for edge in range(3):
        begin = (
            triangles[triangle, edge, 0],
            triangles[triangle, edge, 1],
            triangles[triangle, edge, 2],
        )
        side = _offset(triangles, triangle, (edge + 1) % 3, begin)
        offset = (point[0] - begin[0], point[1] - begin[1], point[2] - begin[2])
        along = min(max(_dot(offset, side) / _dot(side, side), 0.0), 1.0)
        gap = (
            offset[0] - along * side[0],
            offset[1] - along * side[1],
            offset[2] - along * side[2],
        )
        nearest = min(nearest, _dot(gap, gap))
    return np.sqrt(nearest), height


@njit(cache=True)
def _face_distance(
    point: tuple[float, float, float],
    triangles: np.ndarray,
    normals: np.ndarray,
    centres: np.ndarray,
    radii: np.ndarray,
    origin: np.ndarray,
    inverse_size: np.ndarray,
    shape: np.ndarray,
    start: np.ndarray,
    members: np.ndarray,
    rings: int,
) -> float:
    """Return the signed distance of a point on one side of all triangles nearest to it, or inf.

    The cells around the point are searched ring by ring, up to ``rings`` rings. Several
    triangles are equally near to a point nearest to an edge or a vertex. If the point lies on
    the same side of all their planes, that is its side of the surface: the normal that decides
    there is a mean of theirs with positive weights. Any other point gets inf.
    """
    # A point outside the grid starts from the nearest cell: the cells not yet
    # seen are then farther from it than from that cell.
    cell = np.empty(3, dtype=np.int64)
    for axis in range(3):
        cell[axis] = _cell_index(point[axis], origin[axis], inverse_size[axis], shape[axis])
    best = np.inf
    nearest = -1
    # Whether one of the nearest triangles has the point on its fluid or its solid side.
    in_fluid = False
    in_solid = False
    for ring in range(rings + 1):
        for i in range(max(cell[0] - ring, 0), min(cell[0] + ring, shape[0] - 1) + 1):
            on_i = abs(i - cell[0]) == ring
            for j in range(max(cell[1] - ring, 0), min(cell[1] + ring, shape[1] - 1) + 1):
                on_ij = on_i or abs(j - cell[1]) == ring
                for k in range(max(cell[2] - ring, 0), min(cell[2] + ring, shape[2] - 1) + 1):
                    if not (on_ij or abs(k - cell[2]) == ring):
                        continue
                    index = (i * shape[1] + j) * shape[2] + k
                    for item in range(start[index], start[index + 1]):
                        triangle = members[item]
                        if triangle == nearest:
                            continue
                        # A triangle whose bounding sphere is farther than the nearest
                        # ones is not one of them.
                        to_centre = (
                            point[0] - centres[triangle, 0],
                            point[1] - centres[triangle, 1],
                            point[2] - centres[triangle, 2],
                        )
                        limit = best * (1.0 + _EQUAL_DISTANCE)
                        if np.sqrt(_dot(to_centre, to_centre)) - radii[triangle] > limit:
                            continue
                        separation, height = _distance_to_triangle(
                            point, triangle, triangles, normals
                        )
                        if separation > limit:
                            continue
                        if separation < best * (1.0 - _EQUAL_DISTANCE):
                            in_fluid = in_solid = False
                        if separation < best:
                            best = separation
                            nearest = triangle
                        in_fluid |= height > -_CLEAR_HEIGHT * separation
                        in_solid |= height < _CLEAR_HEIGHT * separation
        # Triangles not seen yet lie beyond this ring of cells, along the axes
        # on which the ring has not reached both ends of the grid.
        reach = np.inf
        for axis in range(3):
            if cell[axis] - ring > 0 or cell[axis] + ring < shape[axis] - 1:
                reach = min(reach, ring / inverse_size[axis])
        if best * (1.0 + _EQUAL_DISTANCE) <= reach:
            if in_fluid != in_solid:
                return best if in_fluid else -best
            return np.inf
    return np.inf


@njit(cache=True, parallel=True)
def _face_distances(
    points: np.ndarray,
    triangles: np.ndarray,
    normals: np.ndarray,
    centres: np.ndarray,
    radii: np.ndarray,
    origin: np.ndarray,
    inverse_size: np.ndarray,
    shape: np.ndarray,
    start: np.ndarray,
    members: np.ndarray,
    rings: int,
) -> np.ndarray:
    """Return the result of :func:`_face_distance` for each point."""
    distance = np.empty(points.shape[0])
    for row in prange(points.shape[0]):
        distance[row] = _face_distance(
            (points[row, 0], points[row, 1], points[row, 2]),
            triangles,
            normals,
            centres,
            radii,
            origin,
            inverse_size,
            shape,
            start,
            members,
            rings,
        )
    return distance


class TriangleGrid:
    """Triangles of a surface sorted into a uniform grid, for segment and nearest-face queries.

    Parameters
    ----------
    triangles : numpy.ndarray
        Vertex coordinates of shape ``(T, 3, 3)`` in m.
    normals : numpy.ndarray
        Unit normals of shape ``(T, 3)`` pointing into the fluid.
    """

    def __init__(self, triangles: np.ndarray, normals: np.ndarray) -> None:
        # The copies are private because the cell lists below describe them.
        self._triangles = np.array(triangles, dtype=np.float64).reshape(-1, 3, 3)
        self._normals = np.array(normals, dtype=np.float64).reshape(-1, 3)
        # Bounding sphere of each triangle about its centroid.
        self._centres = self._triangles.mean(axis=1)
        self._radii = np.linalg.norm(self._triangles - self._centres[:, None], axis=2).max(axis=1)
        lower = self._triangles.min(axis=(0, 1))
        extent = self._triangles.max(axis=(0, 1)) - lower
        scale = float(max(extent.max(), np.abs(self._triangles).max(), 1.0e-300))
        margin = 1.0e-9 * scale
        # Cells about as large as a typical triangle keep both the lists and the
        # number of cells a short segment visits small.
        edges = self._triangles - np.roll(self._triangles, 1, axis=1)
        size = max(2.0 * float(np.median(np.linalg.norm(edges, axis=2))), margin)
        lower = lower - 2.0 * margin
        extent = extent + 4.0 * margin
        shape = np.maximum(np.ceil(extent / size), 1).astype(np.int64)
        while int(np.prod(shape)) > _MAX_CELLS:
            size *= 1.26
            shape = np.maximum(np.ceil(extent / size), 1).astype(np.int64)
        inverse_size = shape / extent
        ranges = _cell_ranges(self._triangles, lower, inverse_size, shape, margin)
        self._grid = (lower, inverse_size, shape, *_sort_into_cells(ranges, shape))
        self._occupied: cKDTree | None = None

    def approach(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return a lower bound of the distance to the surface and the points moved that far.

        The bound in m is the distance to the nearest cell with a triangle less half the cell
        diagonal. The points move towards that cell: they cross no triangle and end next to it.
        """
        lower, inverse_size, shape, start, _ = self._grid
        if self._occupied is None:
            cells = np.unravel_index(np.flatnonzero(np.diff(start)), tuple(shape))
            self._occupied = cKDTree(lower + (np.column_stack(cells) + 0.5) / inverse_size)
        distance, cell = self._occupied.query(points, workers=-1)
        bound = distance - 0.5 * float(np.linalg.norm(1.0 / inverse_size))
        fraction = np.maximum(bound, 0.0) / np.maximum(distance, np.finfo(float).tiny)
        return bound, points + fraction[:, None] * (self._occupied.data[cell] - points)

    def face_distances(
        self, points: np.ndarray, reach: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the signed distance of the points on one side of all triangles nearest to them.

        Parameters
        ----------
        points : numpy.ndarray
            Points of shape ``(N, 3)`` in m.
        reach : float, default=0
            Distance in m from the surface up to which points are looked for. The search
            covers at least four and at most sixteen rings of grid cells around a point; one
            farther from the surface is not found.

        Returns
        -------
        distance : numpy.ndarray
            Distance in m to the surface, positive in the fluid, for the found points.
        found : numpy.ndarray
            Flags of the points on the same side of the planes of all triangles nearest to
            them. The side of the others, next to a saddle of the surface, is not decided here.
        """
        points = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
        rings = int(np.clip(np.ceil(reach * self._grid[1].max()), *_RINGS))
        distance = _face_distances(
            points,
            self._triangles,
            self._normals,
            self._centres,
            self._radii,
            *self._grid,
            rings,
        )
        return distance, np.isfinite(distance)

    def first_entries(self, starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the first entry of each segment into the solid.

        Parameters
        ----------
        starts, ends : numpy.ndarray
            Segment end points of shape ``(N, 3)`` in m.

        Returns
        -------
        fraction : numpy.ndarray
            Parameter in [0, 1] of the first entry along each segment, ``inf`` without one.
        triangle : numpy.ndarray
            Index of the triangle entered, -1 without one.
        """
        starts = np.ascontiguousarray(starts, dtype=np.float64).reshape(-1, 3)
        ends = np.ascontiguousarray(ends, dtype=np.float64).reshape(-1, 3)
        return _first_entries(starts, ends, self._triangles, self._normals, *self._grid)
