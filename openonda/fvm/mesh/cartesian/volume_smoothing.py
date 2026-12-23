# SPDX-License-Identifier: GPL-3.0-or-later
"""Smoothing and untangling of the cells of a mesh, after cfMesh.

The vertices inside the mesh first move to the mean centre of their cells. Then
the cells around each badly shaped face are split into tetrahedra, and their
vertices move until no tetrahedron is inverted and all have a good shape. The
arithmetic keeps the operation order of cfMesh, because the last digit decides
between mirrored solutions and whether a flat cell counts as inverted.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

from numba import prange
import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..data import MeshData
from ..geometry import Vector, along, cross, dot, minus, plus, row
from ..topology import pack_face_nodes
from .boundary_faces import corner_mean, face_normal
from .feasible_region import centre_of_feasible_region
from .vertex_search import best_position, position_inside

_TINY = 1.0e-300

# Passes that move the inner vertices to the mean centre of their cells.
_AVERAGING_PASSES = 5
_UNTANGLING_ROUNDS = 10
_UNTANGLING_PASSES = 50
# Untangling passes without a new lowest number of bad faces before the surface moves.
_PASSES_WITHOUT_PROGRESS = 5
_QUALITY_PASSES = 10
# Passes that move the corners of the split cells between two checks of the faces.
_SHAPE_PASSES = 10
_MEAN_PASSES = 3

# Smallest ratio of the area of a face to the summed area of its triangles.
_SMALLEST_FLATNESS = 0.8
# Largest angle between the normal of a face and the line between its cell centres.
_LOWEST_COSINE = np.cos(np.deg2rad(65.0))
# Largest distance of a face centre from that line, relative to its length.
_LARGEST_SKEWNESS = 2.0

# Kinds of points in the split cells. The first three are vertices of the mesh:
# those that move with the inside, those on the boundary, and those that stay.
_INNER, _BOUNDARY, _FIXED, _FACE_CENTRE, _CELL_CENTRE = 1, 2, 3, 4, 5


class _Mesh(NamedTuple):
    """Vertices of a mesh and its topology as packed rows.

    ``nodes`` are the vertices of the faces, ``cell_faces`` the faces of the
    cells and ``point_cells`` the cells at the vertices, ascending. Row ``i``
    begins at entry ``i`` of the array of starts that follows each of them.
    """

    points: np.ndarray
    owners: np.ndarray
    neighbours: np.ndarray
    nodes: np.ndarray
    node_starts: np.ndarray
    cell_faces: np.ndarray
    cell_starts: np.ndarray
    point_cells: np.ndarray
    point_starts: np.ndarray

    @classmethod
    def of(cls, mesh_data: MeshData) -> _Mesh:
        """Collect the arrays; ``points`` stays the vertex array of ``mesh_data``."""
        points = mesh_data["vertex_position"]
        nodes, node_starts = pack_face_nodes(mesh_data["faces"])
        cell_faces, cell_starts = pack_face_nodes(mesh_data["_cfmesh_cell_face_order"])
        point_cells, point_starts = _cells_at_points(
            len(points), nodes, node_starts, cell_faces, cell_starts
        )
        return cls(
            points,
            np.asarray(mesh_data["owners"], dtype=np.int64),
            np.asarray(mesh_data["neighbours"], dtype=np.int64),
            nodes,
            node_starts,
            cell_faces,
            cell_starts,
            point_cells,
            point_starts,
        )


class _Geometry(NamedTuple):
    """Centres in m and area vectors in m2 of the faces, and centres of the cells."""

    face_centre: np.ndarray
    area_vector: np.ndarray
    cell_centre: np.ndarray


class _Tetrahedra(NamedTuple):
    """Tetrahedra into which some cells are split.

    Attributes
    ----------
    points : numpy.ndarray
        Corners in m: vertices of the mesh, then face centres, then cell centres.
    vertices : numpy.ndarray
        Vertex of the mesh of the first points.
    kind : numpy.ndarray
        Kind of each point.
    corners : numpy.ndarray
        Points of each tetrahedron, shape ``(n, 4)``. A face centre is the third
        corner and a cell centre the last.
    at_point, starts : numpy.ndarray
        Tetrahedra at each point, packed and ascending.
    """

    points: np.ndarray
    vertices: np.ndarray
    kind: np.ndarray
    corners: np.ndarray
    at_point: np.ndarray
    starts: np.ndarray


@njit(cache=True)
def _cells_at_points(
    n_points: int,
    nodes: np.ndarray,
    node_starts: np.ndarray,
    cell_faces: np.ndarray,
    cell_starts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the cells at each vertex, packed and ascending, and the start of each vertex."""
    starts = np.zeros(n_points + 1, dtype=np.int64)
    cells = np.empty(0, dtype=np.int64)
    # The first sweep counts the cells and the second stores them.
    for is_storing in (False, True):
        last_cell = np.full(n_points, -1)
        cursor = starts[:-1].copy()
        for cell in range(len(cell_starts) - 1):
            for face in cell_faces[cell_starts[cell] : cell_starts[cell + 1]]:
                for node in nodes[node_starts[face] : node_starts[face + 1]]:
                    if last_cell[node] == cell:
                        continue
                    last_cell[node] = cell
                    if is_storing:
                        cells[cursor[node]] = cell
                        cursor[node] += 1
                    else:
                        starts[node + 1] += 1
        if not is_storing:
            starts = np.cumsum(starts)
            cells = np.empty(starts[-1], dtype=np.int64)
    return cells, starts


# Geometry
@njit(cache=True)
def _face_shape(points: np.ndarray, nodes: np.ndarray) -> tuple[Vector, Vector]:
    """Return the area-weighted centre and the area vector of a face."""
    if len(nodes) == 3:
        total = plus(plus(row(points, nodes[0]), row(points, nodes[1])), row(points, nodes[2]))
        return (total[0] / 3.0, total[1] / 3.0, total[2] / 3.0), face_normal(points, nodes)
    mean = corner_mean(points, nodes)
    total_area, weighted, normal = 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    for i in range(len(nodes)):
        current, following = row(points, nodes[i]), row(points, nodes[(i + 1) % len(nodes)])
        doubled = cross(minus(following, current), minus(mean, current))
        area = np.sqrt(dot(doubled, doubled))
        normal = plus(normal, doubled)
        weighted = along(weighted, plus(plus(current, following), mean), area)
        total_area += area
    zero = (0.0, 0.0, 0.0)
    centre, weight = along(zero, weighted, 1.0 / 3.0), total_area + _TINY
    return (centre[0] / weight, centre[1] / weight, centre[2] / weight), along(zero, normal, 0.5)


@njit(cache=True)
def _pyramid_centre(
    cell: int, faces: np.ndarray, mesh: _Mesh, face_centre: np.ndarray, area_vector: np.ndarray
) -> Vector:
    """Return the volume-weighted centre of the pyramids between ``faces`` and their mean."""
    mean = corner_mean(face_centre, faces)
    total_volume, weighted = 0.0, (0.0, 0.0, 0.0)
    for face in faces:
        base = row(face_centre, face)
        volume = dot(row(area_vector, face), minus(base, mean))
        volume = max(volume if mesh.owners[face] == cell else -volume, _TINY)
        centre = plus(along((0.0, 0.0, 0.0), base, 0.75), along((0.0, 0.0, 0.0), mean, 0.25))
        weighted = along(weighted, centre, volume)
        total_volume += volume
    return weighted[0] / total_volume, weighted[1] / total_volume, weighted[2] / total_volume


# These kernels take single arrays to write to: numba drops parallel writes to
# an array that is reached through a tuple.
@njit(cache=True, parallel=True)
def _update_faces(
    mesh: _Mesh, face_centre: np.ndarray, area_vector: np.ndarray, is_changed: np.ndarray
) -> None:
    """Compute the centres and area vectors of the changed faces."""
    for face in prange(len(is_changed)):
        if is_changed[face]:
            nodes = mesh.nodes[mesh.node_starts[face] : mesh.node_starts[face + 1]]
            face_centre[face], area_vector[face] = _face_shape(mesh.points, nodes)


@njit(cache=True, parallel=True)
def _update_cells(
    mesh: _Mesh,
    face_centre: np.ndarray,
    area_vector: np.ndarray,
    cell_centre: np.ndarray,
    is_changed: np.ndarray,
) -> None:
    """Compute the centres of the cells with changed faces."""
    for cell in prange(len(cell_centre)):
        faces = mesh.cell_faces[mesh.cell_starts[cell] : mesh.cell_starts[cell + 1]]
        if np.any(is_changed[faces]):
            cell_centre[cell] = _pyramid_centre(cell, faces, mesh, face_centre, area_vector)


@njit(cache=True, parallel=True)
def _mean_cell_centres(mesh: _Mesh, selected: np.ndarray, cell_centre: np.ndarray) -> np.ndarray:
    """Return the mean centre of the cells at each selected vertex."""
    mean = np.empty((len(selected), 3))
    for i in prange(len(selected)):
        first, last = mesh.point_starts[selected[i]], mesh.point_starts[selected[i] + 1]
        mean[i] = corner_mean(cell_centre, mesh.point_cells[first:last])
    return mean


# Checks of the faces
@njit(cache=True)
def _has_inverted_pyramid(face: int, mesh: _Mesh, geometry: _Geometry) -> bool:
    """Return whether a face is folded, or inverted when seen from one of its cells.

    The pyramid between the face and the centre of each cell, and each
    tetrahedron between an edge, the face centre and the cell centre, need a
    positive volume.
    """
    nodes = mesh.nodes[mesh.node_starts[face] : mesh.node_starts[face + 1]]
    centre, area_vector = row(geometry.face_centre, face), row(geometry.area_vector, face)
    is_interior = face < len(mesh.neighbours)
    owner_centre = row(geometry.cell_centre, mesh.owners[face])
    neighbour_centre = (
        row(geometry.cell_centre, mesh.neighbours[face]) if is_interior else (0.0, 0.0, 0.0)
    )
    area = np.sqrt(dot(area_vector, area_vector))
    if (
        area < _TINY
        or dot(area_vector, minus(centre, owner_centre)) <= 0.0
        or (is_interior and dot(area_vector, minus(centre, neighbour_centre)) >= 0.0)
    ):
        return True

    summed_area = 0.0
    for i in range(len(nodes)):
        current = row(mesh.points, nodes[i])
        following = row(mesh.points, nodes[(i + 1) % len(nodes)])
        normal = cross(minus(following, current), minus(centre, current))
        summed_area += 0.5 * np.sqrt(dot(normal, normal))
        normal = cross(minus(following, centre), minus(current, centre))
        if (1.0 / 6.0) * dot(normal, minus(owner_centre, centre)) < _TINY:
            return True
        if is_interior and -(1.0 / 6.0) * dot(normal, minus(neighbour_centre, centre)) < _TINY:
            return True
    return len(nodes) > 3 and area / (summed_area + _TINY) < _SMALLEST_FLATNESS


@njit(cache=True)
def _portion(vector: Vector, part: float, total: float) -> Vector:
    """Return ``part / total`` of a vector."""
    return vector[0] * part / total, vector[1] * part / total, vector[2] * part / total


@njit(cache=True)
def _is_skewed(face: int, mesh: _Mesh, geometry: _Geometry) -> bool:
    """Return whether an interior face is oblique to, or far from, the line between its cells."""
    centre, area_vector = row(geometry.face_centre, face), row(geometry.area_vector, face)
    owner_centre = row(geometry.cell_centre, mesh.owners[face])
    neighbour_centre = row(geometry.cell_centre, mesh.neighbours[face])
    line = minus(neighbour_centre, owner_centre)
    length, area = np.sqrt(dot(line, line)), np.sqrt(dot(area_vector, area_vector))
    if dot(line, area_vector) / (length * area + _TINY) < _LOWEST_COSINE:
        return True
    to_owner, to_neighbour = minus(centre, owner_centre), minus(centre, neighbour_centre)
    owner_distance = np.sqrt(dot(to_owner, to_owner))
    neighbour_distance = np.sqrt(dot(to_neighbour, to_neighbour))
    total = owner_distance + neighbour_distance
    crossing = plus(
        _portion(owner_centre, neighbour_distance, total),
        _portion(neighbour_centre, owner_distance, total),
    )
    offset = minus(centre, crossing)
    return np.sqrt(dot(offset, offset)) / (length + _TINY) > _LARGEST_SKEWNESS


@njit(cache=True, parallel=True)
def _find_bad_faces(mesh: _Mesh, geometry: _Geometry, selected: np.ndarray) -> np.ndarray:
    """Return a mask of the selected faces that are folded or inverted."""
    is_bad = np.zeros(len(selected), dtype=np.bool_)
    for face in prange(len(selected)):
        is_bad[face] = selected[face] and _has_inverted_pyramid(face, mesh, geometry)
    return is_bad


@njit(cache=True, parallel=True)
def _find_skewed_faces(mesh: _Mesh, geometry: _Geometry, selected: np.ndarray) -> np.ndarray:
    """Return a mask of the selected interior faces of low quality."""
    is_bad = np.zeros(len(selected), dtype=np.bool_)
    for face in prange(len(mesh.neighbours)):
        is_bad[face] = selected[face] and _is_skewed(face, mesh, geometry)
    return is_bad


# Split of cells into tetrahedra
@njit(cache=True)
def _cells_around(mesh: _Mesh, is_selected: np.ndarray, n_layers: int) -> np.ndarray:
    """Return a mask of the cells at the vertices of faces, and of further layers of cells."""
    layer = np.zeros(len(mesh.cell_starts) - 1, dtype=np.int64)
    faces = np.flatnonzero(is_selected)
    for present in range(1, n_layers + 2):
        for face in faces:
            for node in mesh.nodes[mesh.node_starts[face] : mesh.node_starts[face + 1]]:
                for cell in mesh.point_cells[mesh.point_starts[node] : mesh.point_starts[node + 1]]:
                    if layer[cell] == 0:
                        layer[cell] = present
        is_at_front = np.zeros(len(is_selected), dtype=np.bool_)
        for cell in np.flatnonzero(layer == present):
            is_at_front[mesh.cell_faces[mesh.cell_starts[cell] : mesh.cell_starts[cell + 1]]] = True
        faces = np.flatnonzero(is_at_front)
    return layer > 0


@njit(cache=True)
def _number_corners(mesh: _Mesh, is_split: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the kind of each vertex, or 0, and the faces and cells that need a centre."""
    kind = np.zeros(len(mesh.points), dtype=np.int64)
    n_nodes = np.diff(mesh.node_starts)
    has_centre = np.zeros(len(mesh.owners), dtype=np.bool_)
    for face in range(len(mesh.owners)):
        n_cells = int(is_split[mesh.owners[face]])
        is_interior = face < len(mesh.neighbours)
        if is_interior:
            n_cells += int(is_split[mesh.neighbours[face]])
        if n_cells == 0:
            continue
        has_centre[face] = n_nodes[face] > 3
        # Vertices on the rim of the split cells stay.
        present = _BOUNDARY if not is_interior else _INNER if n_cells == 2 else _FIXED
        for node in mesh.nodes[mesh.node_starts[face] : mesh.node_starts[face + 1]]:
            kind[node] = max(kind[node], present)
    is_centred = is_split.copy()
    for cell in np.flatnonzero(is_split):
        is_centred[cell] = not _is_tetrahedron(cell, mesh)
    return kind, np.flatnonzero(has_centre), np.flatnonzero(is_centred)


@njit(cache=True)
def _is_tetrahedron(cell: int, mesh: _Mesh) -> bool:
    """Return whether a cell has four triangular faces."""
    faces = mesh.cell_faces[mesh.cell_starts[cell] : mesh.cell_starts[cell + 1]]
    n_nodes = mesh.node_starts[faces + 1] - mesh.node_starts[faces]
    return len(faces) == 4 and bool(np.all(n_nodes == 3))


@njit(cache=True)
def _connect(
    mesh: _Mesh, is_split: np.ndarray, vertex: np.ndarray, face: np.ndarray, cell: np.ndarray
) -> np.ndarray:
    """Return the corners of the tetrahedra of the split cells.

    ``vertex``, ``face`` and ``cell`` hold the point of each vertex, face centre
    and cell centre.
    """
    corners = np.empty((2 * len(mesh.nodes), 4), dtype=np.int64)
    count = 0
    for i in np.flatnonzero(is_split):
        faces = mesh.cell_faces[mesh.cell_starts[i] : mesh.cell_starts[i + 1]]
        apex = cell[i]
        if apex < 0:
            # The cell is a tetrahedron between its first face and the opposite vertex.
            base = mesh.nodes[mesh.node_starts[faces[0]] : mesh.node_starts[faces[0] + 1]]
            for node in mesh.nodes[mesh.node_starts[faces[1]] : mesh.node_starts[faces[1] + 1]]:
                if not np.any(base == node):
                    apex = vertex[node]
            faces = faces[:1]
        for j in faces:
            nodes = mesh.nodes[mesh.node_starts[j] : mesh.node_starts[j + 1]]
            is_owner = mesh.owners[j] == i
            if len(nodes) == 3:
                second, third = (nodes[2], nodes[1]) if is_owner else (nodes[1], nodes[2])
                corners[count] = vertex[nodes[0]], vertex[second], vertex[third], apex
                count += 1
                continue
            for k in range(len(nodes)):
                other = nodes[k - 1] if is_owner else nodes[(k + 1) % len(nodes)]
                corners[count] = vertex[nodes[k]], vertex[other], face[j], apex
                count += 1
    return corners[:count].copy()


def _split_cells(mesh: _Mesh, geometry: _Geometry, is_split: np.ndarray) -> _Tetrahedra:
    """Split cells into the tetrahedra between their edges, face centres and cell centres.

    A triangular face needs no centre, and a tetrahedral cell stays whole.
    """
    vertex_kind, faces, cells = _number_corners(mesh, is_split)
    vertices = np.flatnonzero(vertex_kind)
    first_face, first_cell = len(vertices), len(vertices) + len(faces)
    n_points = first_cell + len(cells)
    vertex = np.full(len(mesh.points), -1)
    face = np.full(len(mesh.owners), -1)
    cell = np.full(len(is_split), -1)
    vertex[vertices] = np.arange(first_face)
    face[faces] = np.arange(first_face, first_cell)
    cell[cells] = np.arange(first_cell, n_points)
    kind = np.full(n_points, _CELL_CENTRE)
    kind[:first_face] = vertex_kind[vertices]
    kind[first_face:first_cell] = _FACE_CENTRE
    corners = _connect(mesh, is_split, vertex, face, cell)
    return _Tetrahedra(
        np.concatenate(
            (mesh.points[vertices], geometry.face_centre[faces], geometry.cell_centre[cells])
        ),
        vertices,
        kind,
        corners,
        np.argsort(corners.ravel(), kind="stable") // 4,
        np.concatenate(([0], np.cumsum(np.bincount(corners.ravel(), minlength=n_points)))),
    )


# Motion of the corners of the tetrahedra
@njit(cache=True)
def _opposite_triangles(tets: _Tetrahedra, point: int) -> np.ndarray:
    """Return the points of the triangles opposite to a point, shape ``(n, 3)``.

    The normals point to the side on which the point gives a positive volume.
    """
    around = tets.at_point[tets.starts[point] : tets.starts[point + 1]]
    triangles = np.empty((len(around), 3), dtype=np.int64)
    for i in range(len(around)):
        a, b, c, d = tets.corners[around[i]]
        if point == a:
            triangles[i] = b, d, c
        elif point == b:
            triangles[i] = a, c, d
        elif point == c:
            triangles[i] = a, d, b
        else:
            triangles[i] = a, b, c
    return triangles


@njit(cache=True)
def _positions(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Return the corners of triangles, shape ``(n, 3, 3)``."""
    return points[triangles.ravel()].reshape(len(triangles), 3, 3)


@njit(cache=True, parallel=True)
def _best_positions(tets: _Tetrahedra, moving: np.ndarray) -> np.ndarray:
    """Return the position of each point with the best tetrahedra while the others stay."""
    moved = np.empty((len(moving), 3))
    for i in prange(len(moving)):
        triangles = _positions(tets.points, _opposite_triangles(tets, moving[i]))
        moved[i] = best_position(triangles, row(tets.points, moving[i]))
    return moved


@njit(cache=True)
def _positions_inside(tets: _Tetrahedra, moving: np.ndarray) -> np.ndarray:
    """Return a position of each point on the inner side of its opposite triangles, if any."""
    moved = np.empty((len(moving), 3))
    for i in range(len(moving)):
        triangles = _positions(tets.points, _opposite_triangles(tets, moving[i]))
        moved[i] = position_inside(triangles, row(tets.points, moving[i]))
    return moved


@njit(cache=True)
def _mean_of_free_triangles(tets: _Tetrahedra, moving: np.ndarray) -> np.ndarray:
    """Return the mean centre of the triangles that bound the tetrahedra at each point.

    These triangles join the point to the edges that only one of its opposite
    triangles has. A point without them stays.
    """
    moved = np.empty((len(moving), 3))
    for i in range(len(moving)):
        point = row(tets.points, moving[i])
        triangles = _opposite_triangles(tets, moving[i])
        following = np.column_stack((triangles[:, 1], triangles[:, 2], triangles[:, 0]))
        starts, ends = triangles.ravel(), following.copy().ravel()
        total, count = (0.0, 0.0, 0.0), 0
        for i_edge in range(len(starts)):
            start, end = starts[i_edge], ends[i_edge]
            is_same = (starts == start) & (ends == end)
            is_reversed = (starts == end) & (ends == start)
            if np.count_nonzero(is_same | is_reversed) == 1:
                corners = plus(plus(row(tets.points, start), row(tets.points, end)), point)
                total = plus(total, (corners[0] / 3.0, corners[1] / 3.0, corners[2] / 3.0))
                count += 1
        moved[i] = (total[0] / count, total[1] / count, total[2] / count) if count > 0 else point
    return moved


@njit(cache=True)
def _weighted_tetrahedron(points: np.ndarray, corners: np.ndarray) -> tuple[Vector, float]:
    """Return the centre and the volume of a tetrahedron, positive also when it is inverted."""
    a, b, c, d = (
        row(points, corners[0]),
        row(points, corners[1]),
        row(points, corners[2]),
        row(points, corners[3]),
    )
    volume = (1.0 / 6.0) * dot(cross(minus(b, a), minus(c, a)), minus(d, a))
    return along((0.0, 0.0, 0.0), plus(plus(plus(a, b), c), d), 0.25), abs(volume) + _TINY


@njit(cache=True)
def _weighted_triangle(points: np.ndarray, corners: np.ndarray) -> tuple[Vector, float]:
    """Return the centre and the area of the triangle of the first three corners."""
    a, b, c = row(points, corners[0]), row(points, corners[1]), row(points, corners[2])
    total = plus(plus(a, b), c)
    normal = along((0.0, 0.0, 0.0), cross(minus(c, a), minus(b, a)), 0.5)
    area = np.sqrt(dot(normal, normal)) + _TINY
    return (total[0] / 3.0, total[1] / 3.0, total[2] / 3.0), area


@njit(cache=True)
def _follow(tets: _Tetrahedra, moved: np.ndarray) -> None:
    """Move the face and cell centres beside moved points to the centre of their tetrahedra.

    A face centre takes the area-weighted mean of its triangles and a cell
    centre the volume-weighted mean of its tetrahedra, both with the old centre
    as a corner. The cell centres follow the new face centres.
    """
    is_touched = np.zeros(len(tets.points), dtype=np.bool_)
    for point in moved:
        for tet in tets.at_point[tets.starts[point] : tets.starts[point + 1]]:
            is_touched[tets.corners[tet, 2]] = True
            is_touched[tets.corners[tet, 3]] = True
    for present in (_FACE_CENTRE, _CELL_CENTRE):
        for point in np.flatnonzero(is_touched & (tets.kind == present)):
            total_weight, total = 0.0, (0.0, 0.0, 0.0)
            for tet in tets.at_point[tets.starts[point] : tets.starts[point + 1]]:
                if present == _FACE_CENTRE:
                    centre, weight = _weighted_triangle(tets.points, tets.corners[tet])
                else:
                    centre, weight = _weighted_tetrahedron(tets.points, tets.corners[tet])
                total = along(total, centre, weight)
                total_weight += weight
            for axis in range(3):
                tets.points[point, axis] = total[axis] / total_weight


@njit(cache=True)
def _inner_corners_of_inverted(tets: _Tetrahedra) -> np.ndarray:
    """Return the inner vertices of the tetrahedra without a positive volume."""
    is_corner = np.zeros(len(tets.points), dtype=np.bool_)
    for tet in range(len(tets.corners)):
        a, b, c, d = tets.corners[tet]
        origin = row(tets.points, a)
        normal = cross(minus(row(tets.points, b), origin), minus(row(tets.points, c), origin))
        if (1.0 / 6.0) * dot(normal, minus(row(tets.points, d), origin)) < _TINY:
            is_corner[tets.corners[tet]] = True
    return np.flatnonzero(is_corner & (tets.kind == _INNER))


def _improve_shapes(tets: _Tetrahedra, kind: int, n_passes: int = _SHAPE_PASSES) -> None:
    """Move the points of one kind to the best shapes of their tetrahedra, all at once."""
    moving = np.flatnonzero(tets.kind == kind)
    for _ in range(n_passes):
        tets.points[moving] = _best_positions(tets, moving)
        _follow(tets, moving)


def _untangle(tets: _Tetrahedra) -> None:
    """Move the inner vertices of inverted tetrahedra, then improve the shapes.

    Vertices that a Newton search does not free move to the centre of the region
    in which none of their tetrahedra is inverted.
    """
    moving = _inner_corners_of_inverted(tets)
    tets.points[moving] = _positions_inside(tets, moving)
    _follow(tets, moving)

    moving = _inner_corners_of_inverted(tets)
    moved = tets.points[moving]
    for i, point in enumerate(moving):
        triangles = _positions(tets.points, _opposite_triangles(tets, point))
        moved[i] = centre_of_feasible_region(triangles, moved[i])
    tets.points[moving] = moved
    _follow(tets, moving)

    _improve_shapes(tets, _INNER)


def _move_surface(tets: _Tetrahedra, n_rounds: int) -> None:
    """Move the boundary vertices of bad cells; the step depends on the rounds before.

    They first take the best position for the tetrahedra, then the mean of the
    surrounding triangles, and stay from the fifth round on.
    """
    if n_rounds == 0:
        _improve_shapes(tets, _BOUNDARY, n_passes=1)
    elif n_rounds < 4:
        moving = np.flatnonzero(tets.kind == _BOUNDARY)
        for _ in range(_MEAN_PASSES):
            tets.points[moving] = _mean_of_free_triangles(tets, moving)
            _follow(tets, moving)


class _VolumeSmoother:
    """Smoothing steps on one mesh, whose vertices move in place."""

    def __init__(self, mesh_data: MeshData) -> None:
        self.mesh = _Mesh.of(mesh_data)
        n_faces, n_cells = len(self.mesh.owners), len(self.mesh.cell_starts) - 1
        self.geometry = _Geometry(
            np.empty((n_faces, 3)), np.empty((n_faces, 3)), np.empty((n_cells, 3))
        )
        # Faces whose shape or cells changed in the last step; only these are checked again.
        self.is_changed = np.ones(n_faces, dtype=bool)
        self._update_geometry()

    def _update_geometry(self) -> None:
        """Compute the geometry of the changed faces and of their cells."""
        faces, areas, cells = self.geometry
        _update_faces(self.mesh, faces, areas, self.is_changed)
        _update_cells(self.mesh, faces, areas, cells, self.is_changed)

    def average(self) -> None:
        """Move the inner vertices to the mean centre of their cells, several times."""
        is_inner = np.ones(len(self.mesh.points), dtype=bool)
        is_inner[self.mesh.nodes[self.mesh.node_starts[len(self.mesh.neighbours)] :]] = False
        inner = np.flatnonzero(is_inner)
        for _ in range(_AVERAGING_PASSES):
            self.mesh.points[inner] = _mean_cell_centres(
                self.mesh, inner, self.geometry.cell_centre
            )
            self._update_geometry()

    def bad_faces(self) -> np.ndarray:
        """Return a mask of the folded and inverted faces among the changed ones."""
        return _find_bad_faces(self.mesh, self.geometry, self.is_changed)

    def skewed_faces(self) -> np.ndarray:
        """Return a mask of the faces of low quality among the changed ones."""
        return _find_skewed_faces(self.mesh, self.geometry, self.is_changed)

    def untangle(self) -> list[int]:
        """Move vertices until no face is folded or inverted; return the numbers of bad faces.

        When the inner vertices make no more progress, the vertices on the
        boundary move and the next round takes one more layer of cells.
        """
        self.is_changed[:] = True
        trace: list[int] = []
        for n_rounds in range(_UNTANGLING_ROUNDS):
            fewest, best_pass = np.inf, 0
            for i in range(_UNTANGLING_PASSES):
                bad = self.bad_faces()
                trace.append(np.count_nonzero(bad))
                if trace[-1] == 0:
                    return trace
                if trace[-1] < fewest:
                    fewest, best_pass = trace[-1], i
                self._move(bad, n_rounds // 2 + 1, _untangle)
                if i >= best_pass + _PASSES_WITHOUT_PROGRESS:
                    break
            if n_rounds == _UNTANGLING_ROUNDS - 1:
                break
            for _ in range(2):
                bad = self.bad_faces()
                trace.append(np.count_nonzero(bad))
                if trace[-1] == 0:
                    return trace
                self._move(bad, 0, lambda tets, n=n_rounds: _move_surface(tets, n))
        return trace

    def improve_skewed_faces(self) -> list[int]:
        """Improve the cells around faces of low quality; return the numbers of these faces."""
        self.is_changed[:] = True
        trace: list[int] = []
        for _ in range(_QUALITY_PASSES):
            skewed = self.skewed_faces()
            trace.append(np.count_nonzero(skewed))
            if trace[-1] == 0:
                break
            self._move(skewed, 2, lambda tets: _improve_shapes(tets, _INNER))
        return trace

    def _move(self, is_bad: np.ndarray, n_layers: int, step: Callable[[_Tetrahedra], None]) -> None:
        """Split the cells around bad faces, move the corners with ``step`` and keep the result."""
        mesh = self.mesh
        tets = _split_cells(mesh, self.geometry, _cells_around(mesh, is_bad, n_layers))
        step(tets)
        mesh.points[tets.vertices] = tets.points[: len(tets.vertices)]
        self.is_changed = _faces_of_cells_at(mesh, tets.vertices)
        self._update_geometry()


@njit(cache=True)
def _faces_of_cells_at(mesh: _Mesh, points: np.ndarray) -> np.ndarray:
    """Return a mask of all faces of the cells at some vertices."""
    is_selected = np.zeros(len(mesh.owners), dtype=np.bool_)
    for point in points:
        for cell in mesh.point_cells[mesh.point_starts[point] : mesh.point_starts[point + 1]]:
            is_selected[mesh.cell_faces[mesh.cell_starts[cell] : mesh.cell_starts[cell + 1]]] = True
    return is_selected


def smooth_volume(mesh_data: MeshData) -> None:
    """Smooth the inner vertices of a mesh whose surface is smooth.

    The vertices move in place. Those on the boundary move only when the inner
    ones cannot free an inverted cell. ``mesh_generation["volume_smoothing"]``
    records the numbers of bad faces and of faces of low quality.

    Parameters
    ----------
    mesh_data : dict
        Mesh with its wall layer, and with the faces of each cell in the order
        of cfMesh.
    """
    smoother = _VolumeSmoother(mesh_data)
    smoother.average()
    first_trace = smoother.untangle()
    quality_trace = smoother.improve_skewed_faces()
    last_trace = smoother.untangle()
    smoother.is_changed[:] = True
    mesh_data["mesh_generation"]["volume_smoothing"] = {
        "bad_faces": first_trace + last_trace,
        "faces_of_low_quality": quality_trace,
        "final_bad_faces": int(np.count_nonzero(smoother.bad_faces())),
        "final_faces_of_low_quality": int(np.count_nonzero(smoother.skewed_faces())),
    }
