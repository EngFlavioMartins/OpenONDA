# SPDX-License-Identifier: GPL-3.0-or-later
"""Smoothing and untangling of the boundary faces of a mesh, after cfMesh.

Vertices inside a patch first move to the mean centre of the faces around them,
within their tangent plane, and then to the minimum of a triangle quality. The
arithmetic keeps the operation order of cfMesh: on symmetric bodies the search
for the minimum has mirrored solutions, and the last digit chooses one.
"""

from __future__ import annotations

from numba import prange
import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..geometry import Vector, along, cross, dot, dot_xzy, minus, plus, row
from ..surface_classification import SurfaceIndex
from .boundary_faces import (
    BoundaryFaces,
    corner_mean,
    face_area_vector,
    face_centre,
    face_normal,
    unit,
    weighted_centre,
)

_SMALL = 1.0e-15
_TINY = 1.0e-300
_ROOT_TINY = 1.0e-150

_UNTANGLING_PASSES = 20
# Largest change of the triangle quality, relative to its value, at which the search ends.
_QUALITY_TOLERANCE = 1.0e-3
_SEARCH_STEPS = 100


# Best position of a vertex in its tangent plane. The triangles have one corner
# at the vertex; ``corners`` holds the other two, shape ``(n_triangles, 2, 2)``.
@njit(cache=True)
def _triangle_shape(x: float, y: float, corners: np.ndarray) -> tuple[float, float]:
    """Return the signed area and the summed squared length of the two sides at ``(x, y)``."""
    (x1, y1), (x2, y2) = corners[0], corners[1]
    area = 0.5 * ((x1 - x) * (y2 - y) - (x2 - x) * (y1 - y))
    first = (x - x1) * (x - x1) + (y - y1) * (y - y1)
    second = (x2 - x) * (x2 - x) + (y2 - y) * (y2 - y)
    return area, first + second


@njit(cache=True)
def _stabilisation(x: float, y: float, corners: np.ndarray) -> float:
    """Return the squared area that keeps the quality finite when a triangle is inverted."""
    smallest_area, largest_length = 1.0e300, 0.0
    for i in range(len(corners)):
        area, length = _triangle_shape(x, y, corners[i])
        smallest_area = min(smallest_area, area)
        largest_length = max(largest_length, length)
    return _SMALL * largest_length if smallest_area < _SMALL * largest_length else 0.0


@njit(cache=True)
def _quality(x: float, y: float, corners: np.ndarray, stabilisation: float) -> float:
    """Return the sum of squared side length over area; small for regular triangles."""
    quality = 0.0
    for i in range(len(corners)):
        area, length = _triangle_shape(x, y, corners[i])
        stable = np.sqrt(area * area + stabilisation)
        quality += length / max(_TINY, 0.5 * (area + stable))
    return quality


@njit(cache=True)
def _quality_step(
    x: float, y: float, corners: np.ndarray, stabilisation: float
) -> tuple[float, float]:
    """Return the Newton step of the quality: its gradient divided by its second derivatives."""
    gradient_x = gradient_y = 0.0
    xx = xy = yy = 0.0
    for i in range(len(corners)):
        (x1, y1), (x2, y2) = corners[i, 0], corners[i, 1]
        if (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) < _TINY:
            continue
        area, length = _triangle_shape(x, y, corners[i])
        stable = np.sqrt(area * area + stabilisation)
        cubed = stable**3.0
        half = max(_ROOT_TINY, 0.5 * (area + stable))
        squared = half * half
        area_x, area_y = 0.5 * (y1 - y2), 0.5 * (x2 - x1)
        half_x = 0.5 * (area_x + area * area_x / stable)
        half_y = 0.5 * (area_y + area * area_y / stable)
        length_x = 4.0 * x - 2.0 * x1 - 2.0 * x2
        length_y = 4.0 * y - 2.0 * y1 - 2.0 * y2
        gradient_x += length_x / half - length * half_x / squared
        gradient_y += length_y / half - length * half_y / squared

        half_xx = 0.5 * (area_x * area_x / stable - area * area * (area_x * area_x) / cubed)
        half_xy = 0.5 * (area_x * area_y / stable - area * area * (area_x * area_y) / cubed)
        half_yy = 0.5 * (area_y * area_y / stable - area * area * (area_y * area_y) / cubed)
        xx += (
            4.0 / half
            - (length_x * half_x + half_x * length_x) / squared
            - half_xx * length / squared
            + 2.0 * length * (half_x * half_x) / (squared * half)
        )
        xy += (
            -(length_x * half_y + half_x * length_y) / squared
            - half_xy * length / squared
            + 2.0 * length * (half_x * half_y) / (squared * half)
        )
        yy += (
            4.0 / half
            - (length_y * half_y + half_y * length_y) / squared
            - half_yy * length / squared
            + 2.0 * length * (half_y * half_y) / (squared * half)
        )
    xx = _TINY if abs(xx) < _TINY else xx
    yy = _TINY if abs(yy) < _TINY else yy
    determinant = xx * yy - xy * xy
    if abs(determinant) < _TINY:
        return 0.0, 0.0
    return (
        (yy * gradient_x - xy * gradient_y) / determinant,
        (-xy * gradient_x + xx * gradient_y) / determinant,
    )


@njit(cache=True)
def _best_position(corners: np.ndarray) -> tuple[float, float]:
    """Return the position in the plane with the best triangles; ``corners`` is overwritten.

    A search over ever smaller quarters of the box around the corners gives the
    start of a Newton iteration. The better of the two results is returned.
    """
    lower_x, upper_x = corners[:, :, 0].min(), corners[:, :, 0].max()
    lower_y, upper_y = corners[:, :, 1].min(), corners[:, :, 1].max()
    width, height = upper_x - lower_x, upper_y - lower_y
    scale = np.sqrt(width * width + height * height)
    if scale <= _TINY:
        return 0.0, 0.0
    corners /= scale
    lower_x, upper_x, lower_y, upper_y = (
        lower_x / scale,
        upper_x / scale,
        lower_y / scale,
        upper_y / scale,
    )
    width, height = upper_x - lower_x, upper_y - lower_y
    diagonal = np.sqrt(width * width + height * height)

    x, y = 0.5 * (upper_x + lower_x), 0.5 * (upper_y + lower_y)
    width, height = 0.5 * width, 0.5 * height
    quality = _quality(x, y, corners, _stabilisation(x, y, corners))
    for _ in range(_SEARCH_STEPS):
        before = quality
        quality = 1.0e300
        centre_x, centre_y = x, y
        x = y = 0.0
        for side_y in (-1.0, 1.0):
            for side_x in (-1.0, 1.0):
                trial_x = centre_x + 0.5 * side_x * width
                trial_y = centre_y + 0.5 * side_y * height
                stabilisation = _stabilisation(trial_x, trial_y, corners)
                trial = _quality(trial_x, trial_y, corners, stabilisation)
                if trial < quality:
                    x, y, quality = trial_x, trial_y, trial
        width, height = 0.5 * width, 0.5 * height
        if abs(quality - before) / quality < _QUALITY_TOLERANCE:
            break
    searched_x, searched_y, searched = x, y, quality

    stabilisation = _stabilisation(x, y, corners)
    quality = _quality(x, y, corners, stabilisation)
    for _ in range(_SEARCH_STEPS):
        before = quality
        step_x, step_y = _quality_step(x, y, corners, stabilisation)
        step = np.sqrt(step_x * step_x + step_y * step_y)
        if step > 0.2 * diagonal:
            step_x, step_y = step_x / step * 0.2 * diagonal, step_y / step * 0.2 * diagonal
        x, y = x - step_x, y - step_y
        stabilisation = _stabilisation(x, y, corners)
        quality = _quality(x, y, corners, stabilisation)
        if abs(quality - before) / before < _QUALITY_TOLERANCE:
            break
    if quality > searched:
        x, y = searched_x, searched_y
    return x * scale, y * scale


# Boundary faces
@njit(cache=True)
def face_shapes(points: np.ndarray, boundary: BoundaryFaces) -> tuple[np.ndarray, np.ndarray]:
    """Return the area-weighted centres and the area vectors of the boundary faces."""
    centres = np.empty((len(boundary.offsets) - 1, 3))
    normals = np.empty_like(centres)
    for face in range(len(centres)):
        nodes = boundary.nodes[boundary.offsets[face] : boundary.offsets[face + 1]]
        centre, normal = face_centre(points, nodes), face_normal(points, nodes)
        for axis in range(3):
            centres[face, axis], normals[face, axis] = centre[axis], normal[axis]
    return centres, normals


@njit(cache=True)
def _point_normal(point: int, boundary: BoundaryFaces, normals: np.ndarray) -> Vector:
    """Return the unit normal at a vertex, zero when the area vectors of its faces cancel."""
    normal = (0.0, 0.0, 0.0)
    for entry in boundary.point_entries[
        boundary.point_starts[point] : boundary.point_starts[point + 1]
    ]:
        normal = plus(normal, row(normals, boundary.face[entry]))
    length = np.sqrt(dot(normal, normal))
    if length <= _TINY:
        return 0.0, 0.0, 0.0
    # The second division removes the round-off of the first.
    for _ in range(2):
        length = np.sqrt(dot(normal, normal))
        normal = normal[0] / length, normal[1] / length, normal[2] / length
    return normal


@njit(cache=True)
def _move_to_face_centres(
    points: np.ndarray, selected: np.ndarray, boundary: BoundaryFaces
) -> None:
    """Move vertices within their tangent plane to the mean centre of their faces."""
    centres, normals = face_shapes(points, boundary)
    moved = np.empty((len(selected), 3))
    for i in range(len(selected)):
        point = row(points, selected[i])
        normal = _point_normal(selected[i], boundary, normals)
        first, last = boundary.point_starts[selected[i]], boundary.point_starts[selected[i] + 1]
        total = (0.0, 0.0, 0.0)
        for entry in boundary.point_entries[first:last]:
            centre = row(centres, boundary.face[entry])
            total = plus(total, along(centre, normal, -dot(minus(centre, point), normal)))
        if normal == (0.0, 0.0, 0.0):
            moved[i] = point
        else:
            for axis in range(3):
                moved[i, axis] = total[axis] / (last - first)
    points[selected] = moved


@njit(cache=True)
def _move_centres(
    centres: np.ndarray, points: np.ndarray, is_selected: np.ndarray, boundary: BoundaryFaces
) -> None:
    """Move the inner points of the faces at selected vertices to the area-weighted mean.

    The mean runs over the triangles between the edges of the face and the old
    inner point.
    """
    for face in range(len(centres)):
        nodes = boundary.nodes[boundary.offsets[face] : boundary.offsets[face + 1]]
        if not np.any(is_selected[nodes]):
            continue
        inner = row(centres, face)
        total_area, total = 0.0, (0.0, 0.0, 0.0)
        for i in range(len(nodes)):
            a, b = row(points, nodes[i]), row(points, nodes[(i + 1) % len(nodes)])
            normal = cross(minus(b, a), minus(inner, a))
            normal = 0.5 * normal[0], 0.5 * normal[1], 0.5 * normal[2]
            area = np.sqrt(dot(normal, normal)) + _TINY
            corners = plus(plus(a, b), inner)
            total = along(total, (corners[0] / 3.0, corners[1] / 3.0, corners[2] / 3.0), area)
            total_area += area
        for axis in range(3):
            centres[face, axis] = total[axis] / total_area


@njit(cache=True)
def _neighbours_in_face(entry: int, boundary: BoundaryFaces) -> tuple[int, int, int, int]:
    """Return the next and the previous vertex of an entry, its position and the face size."""
    first = boundary.offsets[boundary.face[entry]]
    n_nodes = boundary.offsets[boundary.face[entry] + 1] - first
    position = entry - first
    following = boundary.nodes[first + (position + 1) % n_nodes]
    previous = boundary.nodes[first + (position - 1) % n_nodes]
    return following, previous, position, n_nodes


@njit(cache=True)
def _triangles_at(
    entries: np.ndarray, points: np.ndarray, centres: np.ndarray, boundary: BoundaryFaces
) -> np.ndarray:
    """Return the second and third corners of the triangles at a vertex, shape ``(n, 2, 3)``.

    A face contributes the triangle of the vertex with its two neighbours and
    the two triangles between the neighbours and the inner point of the face. A
    triangular face has no inner point; it counts twice for its first vertex.
    """
    corners = np.empty((3 * len(entries), 2, 3))
    n_triangles = 0
    for entry in entries:
        following, previous, position, n_nodes = _neighbours_in_face(entry, boundary)
        after, before, inner = points[following], points[previous], centres[boundary.face[entry]]
        if n_nodes == 3:
            for _ in range(2 if position == 0 else 1):
                corners[n_triangles, 0], corners[n_triangles, 1] = after, before
                n_triangles += 1
        else:
            # Triangles in the order in which the edges of the face begin.
            shift = 2 if position == 0 else 0
            for i, (second, third) in enumerate(((inner, before), (after, inner), (after, before))):
                triangle = n_triangles + (i + shift) % 3
                corners[triangle, 0], corners[triangle, 1] = second, third
            n_triangles += 3
    return corners[:n_triangles]


@njit(cache=True)
def _in_plane(point: Vector, normal: Vector, target: Vector) -> Vector:
    """Return the part of the way to a target that lies in the plane through a point."""
    projected = along(target, normal, -dot(minus(target, point), normal))
    return minus(projected, point)


@njit(cache=True, parallel=True)
def _improve_triangles(
    points: np.ndarray,
    selected: np.ndarray,
    fixed: np.ndarray,
    centres: np.ndarray,
    boundary: BoundaryFaces,
) -> np.ndarray:
    """Return the positions of vertices with the best triangles in their tangent planes.

    ``fixed`` and ``centres`` are the positions of the vertices around them and
    of the inner points of the faces.
    """
    normals = face_shapes(points, boundary)[1]
    moved = np.empty((len(selected), 3))
    for i in prange(len(selected)):
        point = row(points, selected[i])
        moved[i] = points[selected[i]]
        normal = _point_normal(selected[i], boundary, normals)
        entries = boundary.point_entries[
            boundary.point_starts[selected[i]] : boundary.point_starts[selected[i] + 1]
        ]
        corners = _triangles_at(entries, fixed, centres, boundary)
        # The x axis points to the neighbour that comes first in the first face.
        following, previous, position, n_nodes = _neighbours_in_face(entries[0], boundary)
        neighbour = previous if 0 < position < n_nodes - 1 else following
        axis_x = _in_plane(point, normal, row(fixed, neighbour))
        for corner in corners.reshape(-1, 3):
            if dot(axis_x, axis_x) > 0.0:
                break
            axis_x = _in_plane(point, normal, (corner[0], corner[1], corner[2]))
        length = np.sqrt(dot(axis_x, axis_x))
        if normal == (0.0, 0.0, 0.0) or length == 0.0:
            continue
        axis_x = axis_x[0] / length, axis_x[1] / length, axis_x[2] / length
        axis_y = cross(normal, axis_x)
        length = np.sqrt(dot(axis_y, axis_y))
        axis_y = axis_y[0] / length, axis_y[1] / length, axis_y[2] / length
        plane = np.empty((len(corners), 2, 2))
        for triangle in range(len(corners)):
            for corner in range(2):
                offset = minus(row(corners[triangle], corner), point)
                plane[triangle, corner, 0] = dot(offset, axis_x)
                plane[triangle, corner, 1] = dot(offset, axis_y)
        x, y = _best_position(plane)
        moved[i] = along(along(point, axis_x, x), axis_y, y)
    return moved


class SurfaceSmoother:
    """Smooths vertices of the boundary faces and keeps the inner points of the faces.

    The inner point of a face starts at its centre and follows its vertices
    from pass to pass. A vertex that something else moves counts with its old
    position in the triangles until it is smoothed itself.

    Parameters
    ----------
    points : numpy.ndarray
        Vertices of the mesh in m, changed in place.
    boundary : BoundaryFaces
        Topology of the boundary faces.
    """

    def __init__(self, points: np.ndarray, boundary: BoundaryFaces) -> None:
        self._points = points
        self._boundary = boundary
        self._fixed: np.ndarray | None = None
        self._centres: np.ndarray | None = None

    def smooth(self, selected: np.ndarray, n_passes: int = 1) -> None:
        """Smooth the vertices with the numbers ``selected``, which are not on a patch edge."""
        points, boundary = self._points, self._boundary
        is_selected = np.zeros(len(points), dtype=bool)
        is_selected[selected] = True
        for _ in range(n_passes):
            _move_to_face_centres(points, selected, boundary)
            if self._fixed is None or self._centres is None:
                self._fixed, self._centres = points.copy(), face_shapes(points, boundary)[0]
            self._fixed[selected] = points[selected]
            _move_centres(self._centres, self._fixed, is_selected, boundary)
            points[selected] = _improve_triangles(
                points, selected, self._fixed, self._centres, boundary
            )


# Inverted faces
@njit(cache=True)
def _is_inverted_at(
    entry: int,
    points: np.ndarray,
    centres: np.ndarray,
    normals: np.ndarray,
    boundary: BoundaryFaces,
    patch: np.ndarray,
) -> bool:
    """Whether a face turns against the surface, or folds, at one of its vertices.

    The two triangles between the vertex, its neighbours and the face centre
    have to point to the side of the mean normal of the faces of the same
    patch. The corner may turn against the face by up to 3 degrees.
    """
    face, node = boundary.face[entry], boundary.nodes[entry]
    following, previous, _, _ = _neighbours_in_face(entry, boundary)
    point, centre = row(points, node), row(centres, face)
    forward = minus(row(points, following), point)
    backward = minus(point, row(points, previous))
    normal = (0.0, 0.0, 0.0)
    for other in boundary.point_entries[
        boundary.point_starts[node] : boundary.point_starts[node + 1]
    ]:
        if patch[boundary.face[other]] == patch[face]:
            normal = plus(normal, row(normals, boundary.face[other]))
    across = minus(centre, point)
    after = cross(forward, across)
    before = cross(across, minus(row(points, previous), point))
    face_vector = row(normals, face)
    for vector in (normal, after, before, face_vector):
        if dot(vector, vector) == 0.0:
            return True
    normal, after, before = unit(normal), unit(after), unit(before)
    turn = cross(unit(backward), unit(forward))
    return (
        dot_xzy(after, normal) < 0.0
        or dot_xzy(before, normal) < 0.0
        or dot_xzy(after, before) < 0.0
        or dot_xzy(turn, unit(face_vector)) < -0.05
    )


@njit(cache=True)
def _inverted_kernel(
    points: np.ndarray, boundary: BoundaryFaces, patch: np.ndarray, active: np.ndarray
) -> np.ndarray:
    """Return a mask of the active vertices at which a face is inverted."""
    centres = np.empty((len(boundary.offsets) - 1, 3))
    normals = np.empty_like(centres)
    for face in range(len(centres)):
        nodes = boundary.nodes[boundary.offsets[face] : boundary.offsets[face + 1]]
        # The last digit decides on a face folded to a line. The sums begin at the
        # second corner, in the order of ``numpy.add.reduceat``.
        mean = corner_mean(points, nodes, 1)
        centre = weighted_centre(points, nodes, mean, 1) if len(nodes) > 3 else mean
        normal = face_area_vector(points, nodes, mean)
        for axis in range(3):
            centres[face, axis], normals[face, axis] = centre[axis], normal[axis]
    inverted = np.zeros(len(points), dtype=np.bool_)
    for entry in range(len(boundary.nodes)):
        node = boundary.nodes[entry]
        if active[node] and not inverted[node]:
            inverted[node] = _is_inverted_at(entry, points, centres, normals, boundary, patch)
    return inverted


def inverted_points(
    points: np.ndarray,
    boundary: BoundaryFaces,
    patch: np.ndarray | None = None,
    active: np.ndarray | None = None,
) -> np.ndarray:
    """Return a mask of the mesh vertices at which a boundary face is inverted.

    Parameters
    ----------
    points : numpy.ndarray
        Vertices of the mesh in m.
    boundary : BoundaryFaces
        Topology of the boundary faces.
    patch : numpy.ndarray, optional
        Patch number of each boundary face; one patch by default. The faces of
        each patch have their own mean normal at a vertex.
    active : numpy.ndarray, optional
        Mask of the vertices to check; all by default.
    """
    if patch is None:
        patch = np.zeros(len(boundary.offsets) - 1, dtype=np.int64)
    if active is None:
        active = np.ones(len(points), dtype=bool)
    return _inverted_kernel(points, boundary, patch, active)


def untangle_projected_surface(
    points: np.ndarray, boundary: BoundaryFaces, index: SurfaceIndex
) -> list[int]:
    """Smooth the inverted vertices and two layers around them until none is left.

    Parameters
    ----------
    points : numpy.ndarray
        Vertices of the mesh in m, changed in place.
    boundary : BoundaryFaces
        Topology of the boundary faces.
    index : SurfaceIndex
        Surface on which the vertices lie.

    Returns
    -------
    list of int
        Number of inverted vertices before each pass.
    """
    counts = []
    for _ in range(_UNTANGLING_PASSES):
        inverted = inverted_points(points, boundary)
        counts.append(int(np.count_nonzero(inverted)))
        if counts[-1] == 0:
            break
        moved = np.flatnonzero(boundary.with_neighbours(inverted, 2))
        SurfaceSmoother(points, boundary).smooth(moved)
        points[moved] = index.nearest_points(points[moved])[0]
    return counts
