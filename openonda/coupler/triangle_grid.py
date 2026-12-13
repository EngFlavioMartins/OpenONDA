"""Segment entries and nearest faces of a triangulated surface, with a uniform grid of triangles.

The triangles are sorted into the cells of a uniform grid that their bounding boxes
overlap. A segment is tested against the triangles of the cells it passes through,
found by walking the grid along the segment (Amanatides and Woo, 1987). Each test is
the intersection of the segment with the plane of the triangle followed by a
barycentric test, in float64. A point finds its nearest triangle in the rings of
cells around it.

An entry is a crossing against the triangle normal, which points into the fluid.
Tangent segments and crossings along the normal (exits from the solid) do not count.
"""

from __future__ import annotations

import numpy as np

from openonda.core._numba import cacheable_njit as njit

__all__ = ["TriangleGrid"]

# A hit may lie this far outside a triangle, in barycentric coordinates, so that a
# segment through an edge shared by two triangles is found in at least one of them.
_BARYCENTRIC_SLACK = 1.0e-9
# A crossing counts from the start to the end of the segment, both included, as in the
# cell locator this module replaces. Whether a segment that only touches the surface at
# an end point counts is decided by the rounding of the crossing parameter.
_PARAMETER_SLACK = 0.0
# Largest normal component of the direction, in units of the segment length, of a
# segment taken as tangent to a triangle.
_TANGENT_SLACK = 1.0e-12
# Largest number of grid cells; the cells grow beyond the triangle size to respect it.
_MAX_CELLS = 4_000_000


@njit(cache=True)
def _cell_range(lower, upper, origin, inverse_size, shape, first, last):  # pragma: no cover
    for axis in range(3):
        low = int(np.floor((lower[axis] - origin[axis]) * inverse_size[axis]))
        high = int(np.floor((upper[axis] - origin[axis]) * inverse_size[axis]))
        first[axis] = min(max(low, 0), shape[axis] - 1)
        last[axis] = min(max(high, 0), shape[axis] - 1)


@njit(cache=True)
def _build(triangles, origin, inverse_size, shape, margin):  # pragma: no cover - compiled
    """Return the start of each cell's triangle list and the concatenated lists."""
    cell_count = shape[0] * shape[1] * shape[2]
    start = np.zeros(cell_count + 1, dtype=np.int64)
    first = np.zeros(3, dtype=np.int64)
    last = np.zeros(3, dtype=np.int64)
    lower = np.zeros(3)
    upper = np.zeros(3)
    members = np.zeros(0, dtype=np.int64)
    for sweep in range(2):
        if sweep == 1:
            total = 0
            for cell in range(cell_count):
                count = start[cell + 1]
                start[cell + 1] = total
                total += count
            # start[c + 1] is now the write position of cell c.
            members = np.empty(total, dtype=np.int64)
        for triangle in range(triangles.shape[0]):
            for axis in range(3):
                lower[axis] = (
                    min(
                        triangles[triangle, 0, axis],
                        triangles[triangle, 1, axis],
                        triangles[triangle, 2, axis],
                    )
                    - margin
                )
                upper[axis] = (
                    max(
                        triangles[triangle, 0, axis],
                        triangles[triangle, 1, axis],
                        triangles[triangle, 2, axis],
                    )
                    + margin
                )
            _cell_range(lower, upper, origin, inverse_size, shape, first, last)
            for i in range(first[0], last[0] + 1):
                for j in range(first[1], last[1] + 1):
                    for k in range(first[2], last[2] + 1):
                        cell = (i * shape[1] + j) * shape[2] + k
                        if sweep == 0:
                            start[cell + 1] += 1
                        else:
                            members[start[cell + 1]] = triangle
                            start[cell + 1] += 1
    return start, members


@njit(cache=True)
def _first_entries(  # pragma: no cover - compiled
    starts, ends, triangles, normals, origin, inverse_size, shape, start, members, fraction, hit
):
    """Write the parameter of the first entry of each segment and its triangle, or inf and -1."""
    cell = np.zeros(3, dtype=np.int64)
    step = np.zeros(3, dtype=np.int64)
    next_crossing = np.zeros(3)
    crossing_interval = np.zeros(3)
    delta = np.zeros(3)
    grid_upper = np.zeros(3)
    for axis in range(3):
        grid_upper[axis] = origin[axis] + shape[axis] / inverse_size[axis]
    for segment in range(starts.shape[0]):
        fraction[segment] = np.inf
        hit[segment] = -1
        length_squared = 0.0
        for axis in range(3):
            delta[axis] = ends[segment, axis] - starts[segment, axis]
            length_squared += delta[axis] * delta[axis]
        if length_squared == 0.0:
            continue
        length = np.sqrt(length_squared)

        # Clip the segment to the grid box.
        enter = 0.0
        leave = 1.0
        outside = False
        for axis in range(3):
            position = starts[segment, axis]
            if delta[axis] == 0.0:
                if position < origin[axis] or position > grid_upper[axis]:
                    outside = True
                    break
            else:
                first_plane = (origin[axis] - position) / delta[axis]
                second_plane = (grid_upper[axis] - position) / delta[axis]
                if first_plane > second_plane:
                    first_plane, second_plane = second_plane, first_plane
                enter = max(enter, first_plane)
                leave = min(leave, second_plane)
        if outside or enter > leave:
            continue

        for axis in range(3):
            position = starts[segment, axis] + enter * delta[axis]
            index = int(np.floor((position - origin[axis]) * inverse_size[axis]))
            index = min(max(index, 0), shape[axis] - 1)
            cell[axis] = index
            if delta[axis] > 0.0:
                step[axis] = 1
                boundary = origin[axis] + (index + 1) / inverse_size[axis]
                next_crossing[axis] = (boundary - starts[segment, axis]) / delta[axis]
                crossing_interval[axis] = 1.0 / (inverse_size[axis] * delta[axis])
            elif delta[axis] < 0.0:
                step[axis] = -1
                boundary = origin[axis] + index / inverse_size[axis]
                next_crossing[axis] = (boundary - starts[segment, axis]) / delta[axis]
                crossing_interval[axis] = -1.0 / (inverse_size[axis] * delta[axis])
            else:
                step[axis] = 0
                next_crossing[axis] = np.inf
                crossing_interval[axis] = np.inf

        best = np.inf
        best_triangle = -1
        while True:
            index = (cell[0] * shape[1] + cell[1]) * shape[2] + cell[2]
            for item in range(start[index], start[index + 1]):
                triangle = members[item]
                nx = normals[triangle, 0]
                ny = normals[triangle, 1]
                nz = normals[triangle, 2]
                approach = delta[0] * nx + delta[1] * ny + delta[2] * nz
                if approach >= -_TANGENT_SLACK * length:
                    continue
                ax = triangles[triangle, 0, 0]
                ay = triangles[triangle, 0, 1]
                az = triangles[triangle, 0, 2]
                time = (
                    (ax - starts[segment, 0]) * nx
                    + (ay - starts[segment, 1]) * ny
                    + (az - starts[segment, 2]) * nz
                ) / approach
                if time < -_PARAMETER_SLACK or time > 1.0 + _PARAMETER_SLACK or time >= best:
                    continue
                # Barycentric coordinates of the crossing point.
                px = starts[segment, 0] + time * delta[0] - ax
                py = starts[segment, 1] + time * delta[1] - ay
                pz = starts[segment, 2] + time * delta[2] - az
                ux = triangles[triangle, 1, 0] - ax
                uy = triangles[triangle, 1, 1] - ay
                uz = triangles[triangle, 1, 2] - az
                vx = triangles[triangle, 2, 0] - ax
                vy = triangles[triangle, 2, 1] - ay
                vz = triangles[triangle, 2, 2] - az
                uu = ux * ux + uy * uy + uz * uz
                uv = ux * vx + uy * vy + uz * vz
                vv = vx * vx + vy * vy + vz * vz
                pu = px * ux + py * uy + pz * uz
                pv = px * vx + py * vy + pz * vz
                determinant = uu * vv - uv * uv
                first_coordinate = (vv * pu - uv * pv) / determinant
                second_coordinate = (uu * pv - uv * pu) / determinant
                if (
                    first_coordinate < -_BARYCENTRIC_SLACK
                    or second_coordinate < -_BARYCENTRIC_SLACK
                    or first_coordinate + second_coordinate > 1.0 + _BARYCENTRIC_SLACK
                ):
                    continue
                best = time
                best_triangle = triangle

            # Step to the next cell along the segment.
            axis = 0
            if next_crossing[1] < next_crossing[axis]:
                axis = 1
            if next_crossing[2] < next_crossing[axis]:
                axis = 2
            # A hit before the next cell boundary is the first: later cells lie beyond it.
            if next_crossing[axis] > leave or best <= next_crossing[axis]:
                break
            cell[axis] += step[axis]
            if cell[axis] < 0 or cell[axis] >= shape[axis]:
                break
            next_crossing[axis] += crossing_interval[axis]

        if best_triangle >= 0:
            fraction[segment] = min(max(best, 0.0), 1.0)
            hit[segment] = best_triangle


@njit(cache=True)
def _face_distances(  # pragma: no cover - compiled
    points,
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
    distance,
    found,
):
    """Signed distance of the points whose nearest surface point lies inside one triangle.

    The cells around a point are searched ring by ring, up to ``rings`` rings. A point
    is found when the nearest triangle holds its orthogonal projection strictly inside
    and no other triangle comes as close; its distance is then the plane distance,
    positive on the fluid side. Points nearest to an edge or a vertex, where the side
    needs the neighbouring triangles, are left to the caller.
    """
    cell = np.zeros(3, dtype=np.int64)
    for point in range(points.shape[0]):
        found[point] = False
        distance[point] = np.inf
        px = points[point, 0]
        py = points[point, 1]
        pz = points[point, 2]
        # A point outside the grid starts from the nearest cell: the cells not yet
        # seen are then farther from it than from that cell.
        for axis in range(3):
            index = np.floor((points[point, axis] - origin[axis]) * inverse_size[axis])
            cell[axis] = int(min(max(index, 0.0), shape[axis] - 1.0))
        best = np.inf
        second = np.inf
        best_signed = 0.0
        best_inside = False
        best_triangle = -1
        finished = False
        for ring in range(rings + 1):
            for i in range(max(cell[0] - ring, 0), min(cell[0] + ring, shape[0] - 1) + 1):
                on_i = abs(i - cell[0]) == ring
                for j in range(max(cell[1] - ring, 0), min(cell[1] + ring, shape[1] - 1) + 1):
                    on_j = abs(j - cell[1]) == ring
                    for k in range(max(cell[2] - ring, 0), min(cell[2] + ring, shape[2] - 1) + 1):
                        if not (on_i or on_j or abs(k - cell[2]) == ring):
                            continue
                        index = (i * shape[1] + j) * shape[2] + k
                        for item in range(start[index], start[index + 1]):
                            triangle = members[item]
                            if triangle == best_triangle:
                                continue
                            # A triangle whose bounding sphere is farther than the two
                            # nearest triangles changes neither of them.
                            cx = px - centres[triangle, 0]
                            cy = py - centres[triangle, 1]
                            cz = pz - centres[triangle, 2]
                            if np.sqrt(cx * cx + cy * cy + cz * cz) - radii[triangle] >= second:
                                continue
                            ax = triangles[triangle, 0, 0]
                            ay = triangles[triangle, 0, 1]
                            az = triangles[triangle, 0, 2]
                            ux = triangles[triangle, 1, 0] - ax
                            uy = triangles[triangle, 1, 1] - ay
                            uz = triangles[triangle, 1, 2] - az
                            vx = triangles[triangle, 2, 0] - ax
                            vy = triangles[triangle, 2, 1] - ay
                            vz = triangles[triangle, 2, 2] - az
                            wx = px - ax
                            wy = py - ay
                            wz = pz - az
                            height = (
                                wx * normals[triangle, 0]
                                + wy * normals[triangle, 1]
                                + wz * normals[triangle, 2]
                            )
                            uu = ux * ux + uy * uy + uz * uz
                            uv = ux * vx + uy * vy + uz * vz
                            vv = vx * vx + vy * vy + vz * vz
                            wu = wx * ux + wy * uy + wz * uz
                            wv = wx * vx + wy * vy + wz * vz
                            # Barycentric coordinates times the positive determinant.
                            determinant = uu * vv - uv * uv
                            first = vv * wu - uv * wv
                            second_coordinate = uu * wv - uv * wu
                            slack = _BARYCENTRIC_SLACK * determinant
                            inside = (
                                first > slack
                                and second_coordinate > slack
                                and first + second_coordinate < determinant - slack
                            )
                            if inside:
                                separation = abs(height)
                            else:
                                # Nearest point of the three edges.
                                separation_squared = np.inf
                                for edge in range(3):
                                    bx = triangles[triangle, edge, 0]
                                    by = triangles[triangle, edge, 1]
                                    bz = triangles[triangle, edge, 2]
                                    ex = triangles[triangle, (edge + 1) % 3, 0] - bx
                                    ey = triangles[triangle, (edge + 1) % 3, 1] - by
                                    ez = triangles[triangle, (edge + 1) % 3, 2] - bz
                                    along = ((px - bx) * ex + (py - by) * ey + (pz - bz) * ez) / (
                                        ex * ex + ey * ey + ez * ez
                                    )
                                    along = min(max(along, 0.0), 1.0)
                                    dx = px - bx - along * ex
                                    dy = py - by - along * ey
                                    dz = pz - bz - along * ez
                                    separation_squared = min(
                                        separation_squared, dx * dx + dy * dy + dz * dz
                                    )
                                separation = np.sqrt(separation_squared)
                            if separation < best:
                                second = best
                                best = separation
                                best_signed = height
                                best_inside = inside
                                best_triangle = triangle
                            elif separation < second:
                                second = separation
            # Triangles not seen yet lie beyond this ring of cells, along the axes
            # on which the ring has not reached both ends of the grid.
            reach = np.inf
            for axis in range(3):
                if cell[axis] - ring > 0 or cell[axis] + ring < shape[axis] - 1:
                    reach = min(reach, ring / inverse_size[axis])
            if best <= reach:
                finished = True
                break
        if finished and best_inside and second > best * (1.0 + 1.0e-9):
            found[point] = True
            distance[point] = best_signed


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
        # The copies are private and read-only because the cell lists below describe them.
        self.triangles = np.array(triangles, dtype=np.float64).reshape(-1, 3, 3)
        self.normals = np.array(normals, dtype=np.float64).reshape(-1, 3)
        self.triangles.flags.writeable = False
        self.normals.flags.writeable = False
        # Bounding sphere of each triangle about its centroid.
        self._centres = self.triangles.mean(axis=1)
        self._radii = np.linalg.norm(self.triangles - self._centres[:, None, :], axis=2).max(axis=1)
        lower = self.triangles.min(axis=(0, 1))
        upper = self.triangles.max(axis=(0, 1))
        extent = upper - lower
        scale = float(max(extent.max(), np.abs(self.triangles).max(), 1.0e-300))
        margin = 1.0e-9 * scale
        # Cells about as large as a typical triangle keep both the lists and the
        # number of cells a short segment visits small.
        edge = self.triangles - np.roll(self.triangles, 1, axis=1)
        size = max(2.0 * float(np.median(np.linalg.norm(edge, axis=2))), margin)
        lower = lower - 2.0 * margin
        extent = extent + 4.0 * margin
        shape = np.maximum(np.ceil(extent / size), 1).astype(np.int64)
        while int(np.prod(shape)) > _MAX_CELLS:
            size *= 1.26
            shape = np.maximum(np.ceil(extent / size), 1).astype(np.int64)
        self._origin = lower
        self._inverse_size = shape / extent
        self._shape = shape
        self._start, self._members = _build(
            self.triangles, self._origin, self._inverse_size, self._shape, margin
        )

    def face_distances(self, points: np.ndarray, rings: int = 4) -> tuple[np.ndarray, np.ndarray]:
        """Return the signed distance of the points nearest to the inside of one triangle.

        Parameters
        ----------
        points : numpy.ndarray
            Points of shape ``(N, 3)`` in m.
        rings : int, default=4
            Rings of grid cells searched around each point; a point farther from the
            surface is not found.

        Returns
        -------
        distance : numpy.ndarray
            Distance in m to the surface, positive in the fluid, for the found points.
        found : numpy.ndarray
            Flags of the points whose nearest surface point lies strictly inside a
            triangle, nearer than any other triangle. The side of the other points
            depends on the triangles around an edge or a vertex and is not decided here.
        """
        points = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
        distance = np.empty(len(points), dtype=np.float64)
        found = np.empty(len(points), dtype=np.bool_)
        _face_distances(
            points,
            self.triangles,
            self.normals,
            self._centres,
            self._radii,
            self._origin,
            self._inverse_size,
            self._shape,
            self._start,
            self._members,
            int(rings),
            distance,
            found,
        )
        return distance, found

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
        fraction = np.empty(len(starts), dtype=np.float64)
        triangle = np.empty(len(starts), dtype=np.int64)
        _first_entries(
            starts,
            ends,
            self.triangles,
            self.normals,
            self._origin,
            self._inverse_size,
            self._shape,
            self._start,
            self._members,
            fraction,
            triangle,
        )
        return fraction, triangle
