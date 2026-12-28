# SPDX-License-Identifier: GPL-3.0-or-later
"""Layer of cells between the boundary and the cells of the first mesh, after cfMesh.

Every boundary face gets one cell, every edge between two walls gets one along
the edge, and every corner between three walls gets one at the corner. For this
the boundary vertices move into the fluid, and copies of them stay behind.
A wall is a group of patches: those of one surface, and those that meet at a
concave or almost flat edge.

A vertex on ``k`` walls has one position for each subset of these walls: the
sum of the displacements away from them. The full subset belongs to the inner
vertex, which keeps its number, and the empty one to the vertex on the boundary.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..data import MeshData
from ..geometry import Vector, along, cross, dot, minus, plus, row
from ..topology import pack_rows
from .boundary_faces import (
    BoundaryFaces,
    corner_mean,
    face_normal,
    packed_sets,
    pair_faces,
    patch_of_faces,
)
from .surface_smoothing import inverted_points

_TINY = 1.0e-300
_ROOT_TINY = 1.0e-150

# Mean angle between two faces above which their edge does not separate two walls.
_LARGEST_ANGLE = 0.75 * np.pi
# Most patches at a corner that keeps its walls apart.
_LARGEST_CORNER = 3

# Proper subsets of up to three walls as bit masks, ordered by their size, and
# the position of each mask in this order.
_SUBSETS = np.array((0, 1, 2, 4, 3, 5, 6))
_RANK = np.argsort(_SUBSETS)


# Walls
@njit(cache=True)
def _next_and_previous(nodes: np.ndarray, point: int) -> tuple[int, int]:
    """Return the vertices after and before a vertex of a polygon."""
    position = int(np.argmax(nodes == point))
    return nodes[(position + 1) % len(nodes)], nodes[position - 1]


@njit(cache=True)
def _is_concave_or_flat(points: np.ndarray, first: np.ndarray, second: np.ndarray) -> bool:
    """Return whether two faces with a common edge belong to one wall.

    They do when the fluid takes more than half of the space around the edge or
    when the mean angle between the faces at their common vertices exceeds 135
    degrees.
    """
    total_angle, count = 0.0, 0
    for point in first:
        if not np.any(second == point):
            continue
        own_next, own_previous = _next_and_previous(first, point)
        other_next, other_previous = _next_and_previous(second, point)
        if own_next not in (other_next, other_previous):
            tip = own_next
        elif own_previous not in (other_next, other_previous):
            tip = own_previous
        else:
            continue
        origin = row(points, point)
        own_normal = cross(
            minus(row(points, own_next), origin), minus(row(points, own_previous), origin)
        )
        other_normal = cross(
            minus(row(points, other_next), origin), minus(row(points, other_previous), origin)
        )
        if dot(other_normal, minus(row(points, tip), origin)) / 6.0 > -_TINY:
            return True
        cosine = dot(_unit(own_normal), _unit(other_normal))
        total_angle += np.arccos(-min(max(cosine, -1.0), 1.0))
        count += 1
    if count == 0:
        raise ValueError("Two boundary faces at one edge have no common corner")
    return total_angle / count > _LARGEST_ANGLE


@njit(cache=True)
def _unit(vector: Vector) -> Vector:
    """Return a vector scaled to length 1."""
    length = np.sqrt(dot(vector, vector))
    if length <= _TINY:
        raise ValueError("The boundary has a vertex without a normal")
    return vector[0] / length, vector[1] / length, vector[2] / length


def _walls_of_patches(
    points: np.ndarray, boundary: BoundaryFaces, patch: np.ndarray, groups: list[list[int]]
) -> tuple[np.ndarray, np.ndarray]:
    """Collect the patches into walls.

    Parameters
    ----------
    points : numpy.ndarray
        Vertices of the mesh in m.
    boundary : BoundaryFaces
        Topology of the boundary faces.
    patch : numpy.ndarray
        Patch number of each boundary face.
    groups : list of list of int
        Patches that belong to one surface, one group for every patch.

    Returns
    -------
    wall : numpy.ndarray
        Wall of each patch, numbered by the first patch.
    joined : numpy.ndarray
        Pairs of patches that meet at a concave or almost flat edge, ascending.
    """
    wall = np.empty(sum(map(len, groups)), dtype=np.int64)
    for group in groups:
        wall[group] = min(group)
    surface = wall.copy()

    def join(patches: Sequence[int]) -> None:
        wall[np.isin(wall, wall[list(patches)])] = wall[list(patches)].min()

    starts, patches = boundary.patches_at_points(patch)
    for point in np.flatnonzero(np.diff(starts) > _LARGEST_CORNER):
        join(patches[starts[point] : starts[point + 1]])

    is_inverted = inverted_points(points, boundary, patch)
    first, second = np.sort(np.column_stack(boundary.faces_beside_edges()), axis=1).T
    is_junction = surface[patch[first]] != surface[patch[second]]
    is_junction &= ~is_inverted[boundary.edge_nodes].any(axis=1)
    joined = [
        sorted((patch[first[edge]], patch[second[edge]]))
        for edge in np.flatnonzero(is_junction)
        if _is_concave_or_flat(
            points, boundary.nodes_of(first[edge]), boundary.nodes_of(second[edge])
        )
    ]
    pairs = np.unique(np.array(joined, dtype=np.int64).reshape(-1, 2), axis=0)
    for pair in pairs:
        join(pair)
    return np.unique(wall, return_inverse=True)[1], pairs


# Displacement of the vertices
class _WallPoints(NamedTuple):
    """Walls and patches at each vertex of the mesh, packed and ascending.

    ``wall`` holds the wall of each patch and ``patch`` the patch of each
    boundary face. ``walls`` and ``patches`` hold the rows, which begin at
    ``wall_starts`` and ``patch_starts``.
    """

    wall: np.ndarray
    patch: np.ndarray
    wall_starts: np.ndarray
    walls: np.ndarray
    patch_starts: np.ndarray
    patches: np.ndarray


@njit(cache=True)
def _distance_to_line(point: Vector, start: Vector, end: Vector) -> float:
    """Return the distance of a point from the line through two others."""
    line = minus(end, start)
    length = np.sqrt(dot(line, line))
    if length >= _ROOT_TINY:
        squared = length * length
        direction = line[0] / squared, line[1] / squared, line[2] / squared
        start = along(start, direction, dot(line, minus(point, start)))
    offset = minus(start, point)
    return np.sqrt(dot(offset, offset))


@njit(cache=True)
def _summed_normal(
    points: np.ndarray, boundary: BoundaryFaces, faces: np.ndarray, selected: np.ndarray
) -> Vector:
    """Return the sum of the area vectors of the selected faces."""
    normal = (0.0, 0.0, 0.0)
    for i in np.flatnonzero(selected):
        first, last = boundary.offsets[faces[i]], boundary.offsets[faces[i] + 1]
        normal = plus(normal, face_normal(points, boundary.nodes[first:last]))
    return normal


@njit(cache=True)
def _along_junction(
    points: np.ndarray, point: Vector, normal: Vector, others: np.ndarray, is_off_wall: np.ndarray
) -> float:
    """Return the distance by which a vertex between two walls moves from one of them.

    It is half the smallest distance along ``normal`` to a neighbour off the
    wall. Where a surface meets a side of the box all neighbours can lie on the
    wall; then all count, or their full distance when none lies across it.
    """
    distances = np.empty(len(others))
    lengths = np.empty(len(others))
    for i in range(len(others)):
        edge = minus(row(points, others[i]), point)
        distances[i] = 0.5 * abs(dot(edge, normal))
        lengths[i] = 0.5 * np.sqrt(dot(edge, edge))
    if np.any(is_off_wall):
        return distances[is_off_wall].min()
    return distances.min() if distances.max() > _TINY else lengths.min()


@njit(cache=True)
def _displace(points: np.ndarray, boundary: BoundaryFaces, at: _WallPoints) -> np.ndarray:
    """Return the position of each vertex after its displacement from each of its walls.

    The rows follow ``at.walls``. On one wall a vertex moves along the normal by
    half its shortest edge. Between two walls it moves within the second one,
    and at a corner along the edge between the other walls. It keeps nine tenths
    of the distance to the far edges of the faces on the other walls.
    """
    displaced = np.empty((len(at.walls), 3))
    for i in np.flatnonzero(np.diff(at.wall_starts)):
        entries = boundary.point_entries[boundary.point_starts[i] : boundary.point_starts[i + 1]]
        faces = boundary.face[entries]
        point = row(points, i)
        around = np.empty((len(entries), 2), dtype=np.int64)
        for j in range(len(entries)):
            first, last = boundary.offsets[faces[j]], boundary.offsets[faces[j] + 1]
            around[j] = _next_and_previous(boundary.nodes[first:last], i)
        neighbours = np.unique(around)
        patches = at.patches[at.patch_starts[i] : at.patch_starts[i + 1]]
        for k in range(at.wall_starts[i], at.wall_starts[i + 1]):
            is_on_wall = at.wall[at.patch[faces]] == at.walls[k]
            others = patches[at.wall[patches] != at.walls[k]]
            is_off_wall = np.empty(len(neighbours), dtype=np.bool_)
            for j, neighbour in enumerate(neighbours):
                first, last = at.wall_starts[neighbour], at.wall_starts[neighbour + 1]
                is_off_wall[j] = not np.any(at.walls[first:last] == at.walls[k])
            if len(others) == 0:
                normal = _unit(_summed_normal(points, boundary, faces, is_on_wall))
                distance = np.inf
                for neighbour in neighbours:
                    edge = minus(row(points, neighbour), point)
                    distance = min(distance, 0.5 * np.sqrt(dot(edge, edge)))
            elif len(others) == 1:
                other = _unit(_summed_normal(points, boundary, faces, ~is_on_wall))
                normal = _summed_normal(points, boundary, faces, is_on_wall)
                normal = _unit(minus(normal, along((0.0, 0.0, 0.0), other, dot(normal, other))))
                distance = _along_junction(points, point, normal, neighbours, is_off_wall)
            else:
                far_end = _end_of_edge(neighbours, is_off_wall, others, at)
                direction = minus(point, row(points, far_end))
                distance = 0.5 * np.sqrt(dot(direction, direction)) + _TINY
                double = 2.0 * distance
                normal = direction[0] / double, direction[1] / double, direction[2] / double
            for j in np.flatnonzero(~is_on_wall):
                following, previous = row(points, around[j, 0]), row(points, around[j, 1])
                limit = _distance_to_line(point, previous, following)
                if limit < distance:
                    distance = 0.9 * limit
            displaced[k] = along(point, normal, -max(distance, _TINY))
    return displaced


@njit(cache=True)
def _end_of_edge(
    neighbours: np.ndarray, is_off_wall: np.ndarray, patches: np.ndarray, at: _WallPoints
) -> int:
    """Return a neighbour of a corner that lies on all given patches, if possible off the wall."""
    found = -1
    for i, neighbour in enumerate(neighbours):
        own = at.patches[at.patch_starts[neighbour] : at.patch_starts[neighbour + 1]]
        is_on_all = True
        for patch in patches:
            is_on_all = is_on_all and np.any(own == patch)
        if is_on_all and is_off_wall[i]:
            return neighbour
        if is_on_all and found < 0:
            found = neighbour
    if found < 0:
        raise ValueError("A corner of the boundary has no edge between two of its patches")
    return found


class _PointLattice:
    """Vertices of the mesh and their copies, one for each proper subset of their walls.

    Parameters
    ----------
    points : numpy.ndarray
        Vertices of the mesh in m.
    at : _WallPoints
        Walls at each vertex.
    displaced : numpy.ndarray
        Position in m of each vertex after its displacement from each wall.
    """

    def __init__(self, points: np.ndarray, at: _WallPoints, displaced: np.ndarray) -> None:
        n_walls = np.diff(at.wall_starts)
        n_points = len(points)
        self._n_wall_numbers = int(at.wall.max()) + 1
        self._codes = np.repeat(np.arange(n_points), n_walls) * self._n_wall_numbers + at.walls
        self._wall_starts = at.wall_starts
        self.all_walls = 2**n_walls - 1
        self._first_copy = n_points + np.concatenate(([0], np.cumsum(self.all_walls)[:-1]))

        # Vertex and subset of each point, first of the inner vertices, then of the copies.
        copy_of = np.repeat(np.arange(n_points), self.all_walls)
        rank = np.arange(len(copy_of)) - (self._first_copy[copy_of] - n_points)
        self.vertex = np.concatenate((np.arange(n_points), copy_of))
        self.subset = np.concatenate((self.all_walls, _SUBSETS[rank]))

        self.points = points[self.vertex]
        for wall in range(int(n_walls.max())):
            chosen = np.flatnonzero(self.subset >> wall & 1)
            entry = at.wall_starts[self.vertex[chosen]] + wall
            vertex = points[self.vertex[chosen]]
            is_single = self.subset[chosen] == 1 << wall
            self.points[chosen] += displaced[entry] - vertex
            self.points[chosen[is_single]] = displaced[entry[is_single]]

    def bit(self, vertices: np.ndarray, walls: np.ndarray) -> np.ndarray:
        """Return the bit of a wall in the subsets of each vertex."""
        entry = np.searchsorted(self._codes, vertices * self._n_wall_numbers + walls)
        return 1 << (entry - self._wall_starts[vertices])

    def number(self, vertices: np.ndarray, subsets: np.ndarray) -> np.ndarray:
        """Return the point of each vertex that is displaced from a subset of its walls."""
        copies = self._first_copy[vertices] + _RANK[np.minimum(subsets, len(_RANK) - 1)]
        return np.where(subsets == self.all_walls[vertices], vertices, copies)


# Cells of the layer
class _Sides(NamedTuple):
    """Quadrilateral faces of new cells, cell after cell.

    Attributes
    ----------
    nodes : numpy.ndarray
        Corners, shape ``(n, 4)``.
    cell : numpy.ndarray
        Number of the new cell.
    patch : numpy.ndarray
        Patch of a face on the boundary, -1 for a face between two new cells.
    core_cell : numpy.ndarray
        Cell of the first mesh beside each new cell.
    """

    nodes: np.ndarray
    cell: np.ndarray
    patch: np.ndarray
    core_cell: np.ndarray


def _edge_cells(
    boundary: BoundaryFaces, lattice: _PointLattice, at: _WallPoints, owners: np.ndarray
) -> _Sides:
    """Return the faces of the cells along the edges between two walls."""
    first, second = boundary.faces_beside_edges()
    is_junction = at.wall[at.patch[first]] != at.wall[at.patch[second]]
    first, second = first[is_junction], second[is_junction]
    ends = []
    for vertex in boundary.edge_nodes[is_junction].T:
        subset = lattice.all_walls[vertex]
        first_bit = lattice.bit(vertex, at.wall[at.patch[first]])
        second_bit = lattice.bit(vertex, at.wall[at.patch[second]])
        on_second = lattice.number(vertex, subset - second_bit)
        on_first = lattice.number(vertex, subset - first_bit)
        outer = lattice.number(vertex, subset - first_bit - second_bit)
        ends.append((vertex, on_second, on_first, outer))
    (a, a_second, a_first, a_outer), (b, b_second, b_first, b_outer) = ends
    interior = np.full(len(first), -1)
    faces = (
        ((b, a, a_first, b_first), interior),
        ((b_second, b_outer, a_outer, a_second), at.patch[second]),
        ((a, b, b_second, a_second), interior),
        ((a_first, a_outer, b_outer, b_first), at.patch[first]),
        ((b, b_first, b_outer, b_second), interior),
        ((a, a_second, a_outer, a_first), interior),
    )
    return _cells_of_six_faces(faces, owners[first])


def _corner_cells(
    boundary: BoundaryFaces, lattice: _PointLattice, at: _WallPoints, owners: np.ndarray
) -> _Sides:
    """Return the faces of the cells at the corners between three walls."""
    corners = np.flatnonzero(np.diff(at.wall_starts) == 3)
    first_face = boundary.face[boundary.point_entries[boundary.point_starts[corners]]]
    patches = np.array(
        [_patches_around(corner, boundary, at.patch) for corner in corners], dtype=np.int64
    ).reshape(-1, 3)
    bits = [lattice.bit(corners, at.wall[patches[:, i]]) for i in range(3)]
    p0, p1, p2 = (lattice.number(corners, bit) for bit in bits)
    p01, p02, p12 = (
        lattice.number(corners, bits[i] + bits[j]) for i, j in ((0, 1), (0, 2), (1, 2))
    )
    outer = lattice.number(corners, np.zeros_like(corners))
    interior = np.full(len(corners), -1)
    faces = (
        ((corners, p02, p0, p01), interior),
        ((p12, p1, outer, p2), patches[:, 0]),
        ((corners, p01, p1, p12), interior),
        ((p02, p2, outer, p0), patches[:, 1]),
        ((corners, p12, p2, p02), interior),
        ((p01, p0, outer, p1), patches[:, 2]),
    )
    return _cells_of_six_faces(faces, owners[first_face])


def _cells_of_six_faces(
    faces: Sequence[tuple[tuple[np.ndarray, ...], np.ndarray]], core_cell: np.ndarray
) -> _Sides:
    """Sort six arrays of faces, each given by its corners and patch, cell by cell."""
    nodes = np.stack([np.column_stack(corners) for corners, _ in faces], axis=1)
    patch = np.column_stack([patch for _, patch in faces])
    cell = np.repeat(np.arange(len(core_cell)), len(faces))
    return _Sides(nodes.reshape(-1, 4), cell, patch.ravel(), core_cell)


def _patches_around(corner: int, boundary: BoundaryFaces, patch: np.ndarray) -> list[int]:
    """Return the patches at a vertex in the order in which its faces follow each other."""
    entries = boundary.point_entries[
        boundary.point_starts[corner] : boundary.point_starts[corner + 1]
    ]
    faces = boundary.face[entries].tolist()
    for i in range(len(faces) - 1):
        following, _ = _next_and_previous(boundary.nodes_of(faces[i]), corner)
        for j in range(i + 1, len(faces)):
            if following in boundary.nodes_of(faces[j]):
                faces[i + 1], faces[j] = faces[j], faces[i + 1]
                break
    return list(dict.fromkeys(patch[faces].tolist()))


# New mesh
@njit(cache=True)
def _mean_points(points: np.ndarray, starts: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Return the mean of each packed row of points."""
    means = np.empty((len(starts) - 1, 3))
    for i in range(len(means)):
        means[i] = corner_mean(points, nodes[starts[i] : starts[i + 1]])
    return means


@njit(cache=True)
def _turn_towards(points: np.ndarray, nodes: np.ndarray, direction: np.ndarray) -> None:
    """Reverse the faces whose normal points against a direction, in place."""
    for i in range(len(nodes)):
        if dot(face_normal(points, nodes[i]), row(direction, i)) < 0.0:
            nodes[i] = nodes[i, ::-1].copy()


def _all_sides(
    boundary: BoundaryFaces,
    lattice: _PointLattice,
    at: _WallPoints,
    outer: np.ndarray,
    owners: np.ndarray,
) -> tuple[_Sides, list[int]]:
    """Return the sides of all new cells, and the numbers of cells at faces, edges and corners.

    ``outer`` holds the point on the boundary of each entry of ``boundary``.
    """
    nodes, following = boundary.nodes, boundary.following
    at_faces = _Sides(
        np.column_stack((nodes, nodes[following], outer[following], outer)),
        boundary.face,
        np.full(len(nodes), -1),
        owners,
    )
    kinds = (
        at_faces,
        _edge_cells(boundary, lattice, at, owners),
        _corner_cells(boundary, lattice, at, owners),
    )
    n_cells = [len(sides.core_cell) for sides in kinds]
    first_cell = np.cumsum([0, *n_cells[:-1]])
    sides = _Sides(
        np.concatenate([sides.nodes for sides in kinds]),
        np.concatenate(
            [sides.cell + first for sides, first in zip(kinds, first_cell, strict=True)]
        ),
        np.concatenate([sides.patch for sides in kinds]),
        np.concatenate([sides.core_cell for sides in kinds]),
    )
    return sides, n_cells


def _new_faces(
    points: np.ndarray, sides: _Sides
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the faces between two new cells and those of edge and corner cells on the boundary.

    Returns
    -------
    first, second : numpy.ndarray
        Both sides that form each face between two new cells.
    shared : numpy.ndarray
        Points of these faces, the normal pointing from the first to the second cell.
    rim : numpy.ndarray
        Points of the sides on the boundary, the normal pointing out of the cell.
    """
    n_cells = len(sides.core_cell)
    corners = packed_sets(np.repeat(sides.cell, 4), sides.nodes.ravel(), n_cells)
    centre = _mean_points(points, *corners)
    inside, outside = np.flatnonzero(sides.patch < 0), np.flatnonzero(sides.patch >= 0)
    first, second = (inside[pair] for pair in pair_faces(sides.nodes[inside]))
    shared, rim = sides.nodes[first], sides.nodes[outside]
    _turn_towards(points, shared, centre[sides.cell[second]] - centre[sides.cell[first]])
    rim_centre = _mean_points(points, np.arange(0, 4 * len(rim) + 1, 4), rim.ravel())
    _turn_towards(points, rim, rim_centre - centre[sides.cell[outside]])
    return first, second, shared, rim


def _store_faces(
    mesh_data: MeshData,
    boundary: BoundaryFaces,
    patch: np.ndarray,
    outer: np.ndarray,
    sides: _Sides,
) -> tuple[np.ndarray, np.ndarray]:
    """Replace the faces, their cells and the patches of a mesh by those with the new cells.

    The old boundary faces become the faces between the old and the new cells.
    ``mesh_data`` already has the new points. Returns the patch and the point of
    each corner of the new boundary faces.
    """
    n_old, n_core, n_columns = mesh_data["n_faces"], mesh_data["n_cells"], len(patch)
    n_cells = len(sides.core_cell)
    first, second, shared, rim = _new_faces(mesh_data["vertex_position"], sides)
    inside, outside = np.flatnonzero(sides.patch < 0), np.flatnonzero(sides.patch >= 0)
    new_patch = np.concatenate((patch, sides.patch[outside]))
    by_patch = np.argsort(new_patch, kind="stable")
    on_boundary = [
        *np.split(outer.astype(np.int32), boundary.offsets[1:-1]),
        *rim.astype(np.int32),
    ]
    faces = [
        *mesh_data["faces"],
        *shared.astype(np.int32),
        *(on_boundary[face] for face in by_patch),
    ]
    columns = np.arange(n_columns)
    boundary_cell = np.concatenate((columns, sides.cell[outside]))
    owners = np.concatenate((n_core + sides.cell[first], n_core + boundary_cell[by_patch]))
    neighbours = np.concatenate((n_core + columns, n_core + sides.cell[second]))
    n_interior = n_old + len(first)

    # Each new cell lists its interior faces first.
    boundary_number = np.empty(len(by_patch), dtype=np.int64)
    boundary_number[by_patch] = n_interior + np.arange(len(by_patch))
    side_number = np.empty(len(sides.nodes), dtype=np.int64)
    side_number[first] = side_number[second] = n_old + np.arange(len(first))
    old_faces, old_starts = mesh_data["_cell_face_order"]
    new_faces, new_starts = pack_rows(
        np.concatenate((columns, sides.cell[inside], boundary_cell)),
        np.concatenate((n_old - n_columns + columns, side_number[inside], boundary_number)),
        n_cells,
    )
    mesh_data["_cell_face_order"] = (
        np.concatenate((old_faces, new_faces)),
        np.concatenate((old_starts, old_starts[-1] + new_starts[1:])),
    )

    n_faces = np.bincount(new_patch, minlength=len(mesh_data["boundary"]))
    starts = n_interior + np.cumsum(n_faces) - n_faces
    for data, start, count in zip(mesh_data["boundary"], starts, n_faces, strict=True):
        data["start_face"], data["n_faces"] = int(start), int(count)
    mesh_data["faces"] = faces
    mesh_data["owners"] = np.concatenate((mesh_data["owners"], owners)).astype(np.int32)
    mesh_data["neighbours"] = np.concatenate((mesh_data["neighbours"], neighbours)).astype(np.int32)
    mesh_data["n_faces"], mesh_data["n_interior_faces"] = len(faces), n_interior
    mesh_data["n_cells"] = n_core + n_cells
    return (
        np.concatenate((patch[boundary.face], np.repeat(sides.patch[outside], 4))),
        np.concatenate((outer, rim.ravel())),
    )


def add_wrapper_layer(mesh_data: MeshData, *, patch_groups: Sequence[Sequence[str]] = ()) -> None:
    """Add one layer of cells along the whole boundary of a mesh, in place.

    ``mesh_generation["wrapper_layer"]`` records the numbers of new cells, the
    wall of each patch and the pairs of patches joined into one wall.
    ``_wrapper_columns`` holds, for each patch, the points of its faces in
    ascending order and the inner partner of each.

    Parameters
    ----------
    mesh_data : dict
        Mesh with a closed boundary, and with the faces of each cell in the
        order of cfMesh.
    patch_groups : sequence of sequence of str, default=()
        Names of patches that belong to one surface.

    Raises
    ------
    ValueError
        If the boundary is not closed, or folded so that a vertex has no normal.
    """
    points = mesh_data["vertex_position"]
    names = [str(patch["name"]) for patch in mesh_data["boundary"]]
    boundary, patch = BoundaryFaces.of(mesh_data), patch_of_faces(mesh_data)

    groups = [[names.index(name) for name in group] for group in patch_groups]
    grouped = {number for group in groups for number in group}
    groups += [[number] for number in range(len(names)) if number not in grouped]
    wall, joined = _walls_of_patches(points, boundary, patch, groups)
    at = _WallPoints(
        wall,
        patch,
        *packed_sets(boundary.nodes, wall[patch[boundary.face]], len(points)),
        *boundary.patches_at_points(patch),
    )
    lattice = _PointLattice(points, at, _displace(points, boundary, at))
    nodes = boundary.nodes
    outer = lattice.number(
        nodes, lattice.all_walls[nodes] - lattice.bit(nodes, wall[patch[boundary.face]])
    )
    owners = mesh_data["owners"][mesh_data["n_interior_faces"] :]
    sides, n_new = _all_sides(boundary, lattice, at, outer, owners)
    n_core = mesh_data["n_cells"]
    mesh_data["vertex_position"], mesh_data["n_points"] = lattice.points, len(lattice.points)
    corner_patch, corner = _store_faces(mesh_data, boundary, patch, outer, sides)

    for name in ("cell_levels", "cell_sizes"):
        mesh_data[name] = np.concatenate((mesh_data[name], mesh_data[name][sides.core_cell]))
    layer = np.repeat(np.array((-1, 0), dtype=np.int16), (n_core, len(sides.core_cell)))
    mesh_data["boundary_layer_index"] = layer
    starts, partner_of = packed_sets(corner_patch, corner, len(names))
    vertex, own_wall = lattice.vertex[partner_of], np.repeat(wall, np.diff(starts))
    inner = lattice.number(vertex, lattice.subset[partner_of] + lattice.bit(vertex, own_wall))
    mesh_data["_wrapper_columns"] = {
        name: (partner_of[start:stop], inner[start:stop])
        for name, start, stop in zip(names, starts[:-1], starts[1:], strict=True)
    }
    mesh_data["mesh_generation"]["wrapper_layer"] = {
        "cells_at_faces": n_new[0],
        "cells_at_edges": n_new[1],
        "cells_at_corners": n_new[2],
        "new_points": len(lattice.points) - len(points),
        "walls": dict(zip(names, wall.tolist(), strict=True)),
        "joined_patches": [[names[first], names[second]] for first, second in joined],
    }
