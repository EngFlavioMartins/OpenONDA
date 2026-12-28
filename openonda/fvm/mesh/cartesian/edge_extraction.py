# SPDX-License-Identifier: GPL-3.0-or-later
"""Division of the cells at the edges between two walls, after cfMesh.

At a concave edge an interior face can touch both walls, and a boundary face can
have two sides on the edges between walls. The points of such a face cannot
follow both walls. The face is divided into triangles, and each cell beside it
into one pyramid per face.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..data import MeshData
from ..geometry import cross, dot, minus, row
from ..topology import pack_face_nodes, pack_rows, packed_entries, unpack_faces
from .boundary_faces import (
    BoundaryFaces,
    corner_mean,
    face_centre,
    next_in_row,
    pair_faces,
    patch_of_faces,
)
from .surface_smoothing import inverted_points

_TINY = 1.0e-300


class _Faces(NamedTuple):
    """Packed faces: their points, and the position of each face among them."""

    nodes: np.ndarray
    offsets: np.ndarray

    def selected(self, faces: np.ndarray) -> _Faces:
        """Return some of the faces, in the given order."""
        entries, offsets = packed_entries(self.offsets, faces)
        return _Faces(self.nodes[entries], offsets)

    def sides(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the start and end points of all sides of the faces."""
        return self.nodes, self.nodes[next_in_row(self.offsets)]


# Faces to divide
@njit(cache=True)
def _face_centres(points: np.ndarray, faces: _Faces) -> np.ndarray:
    """Return the area-weighted centre of each face."""
    centres = np.empty((len(faces.offsets) - 1, 3))
    for i in range(len(centres)):
        centres[i] = face_centre(points, faces.nodes[faces.offsets[i] : faces.offsets[i + 1]])
    return centres


@njit(cache=True)
def _is_concave(
    points: np.ndarray, edges: np.ndarray, first_centre: np.ndarray, second_centre: np.ndarray
) -> np.ndarray:
    """Return whether the fluid takes at least half of the space around each edge.

    ``first_centre`` belongs to the faces that run along the edges, and
    ``second_centre`` to the faces that run against them.
    """
    is_concave = np.empty(len(edges), dtype=np.bool_)
    for i in range(len(edges)):
        origin = row(points, edges[i, 0])
        normal = cross(minus(row(points, edges[i, 1]), origin), minus(row(first_centre, i), origin))
        volume = dot(normal, minus(row(second_centre, i), origin)) / 6.0
        is_concave[i] = volume > -_TINY
    return is_concave


def _faces_to_divide(
    mesh_data: MeshData, faces: _Faces, groups: Sequence[Sequence[str]]
) -> tuple[np.ndarray, np.ndarray]:
    """Return a mask of the interior faces to divide and a corner of each boundary face.

    An interior face is divided when it touches a concave edge between walls and
    its own sides lie on more than one wall; such an edge counts as another wall.
    A boundary face with four corners or more is divided when both sides at a
    corner lie on the same line of edges. The first corner of this kind is
    returned, and -1 for a face that stays.
    """
    points, n_interior = mesh_data["vertex_position"], mesh_data["n_interior_faces"]
    names = [str(patch["name"]) for patch in mesh_data["boundary"]]
    wall_of_patch = np.arange(len(names))
    for group in groups:
        wall_of_patch[[names.index(name) for name in group]] = names.index(group[0])
    boundary, wall = BoundaryFaces.of(mesh_data), wall_of_patch[patch_of_faces(mesh_data)]

    first, second = boundary.faces_beside_edges()
    is_junction = wall[first] != wall[second]
    ends = boundary.edge_nodes[is_junction]
    centres = _face_centres(points, _Faces(boundary.nodes, boundary.offsets))
    is_concave = _is_concave(
        points, ends, centres[first[is_junction]], centres[second[is_junction]]
    )
    is_concave |= inverted_points(points, boundary, wall)[ends].any(axis=1)
    is_concave_point = np.zeros(len(points), dtype=bool)
    is_concave_point[ends[is_concave]] = True

    interior = faces.selected(np.arange(n_interior))
    starts = interior.offsets[:-1]
    edge = boundary.edge_between(*interior.sides())
    wall_of_edge = np.where(is_junction, len(names), wall[first])[edge]
    lowest = np.minimum.reduceat(np.where(edge < 0, len(names), wall_of_edge), starts)
    highest = np.maximum.reduceat(np.where(edge < 0, -1, wall_of_edge), starts)
    is_divided = np.logical_or.reduceat(is_concave_point[interior.nodes], starts)
    is_divided &= lowest < highest

    is_line_after = is_junction[boundary.edge]
    is_line_before = np.empty_like(is_line_after)
    is_line_before[boundary.following] = is_line_after
    n_lines = np.bincount(ends.ravel(), minlength=len(points))
    is_on_line = is_line_before & is_line_after & (n_lines[boundary.nodes] == 2)
    is_on_line &= np.diff(boundary.offsets)[boundary.face] >= 4
    entries = np.flatnonzero(is_on_line)
    divided, chosen = np.unique(boundary.face[entries], return_index=True)
    corner = np.full(len(wall), -1)
    corner[divided] = entries[chosen] - boundary.offsets[divided]
    return is_divided, corner


def _divide_faces(
    faces: _Faces, fans: np.ndarray, quads: np.ndarray, corner: np.ndarray, n_points: int
) -> tuple[_Faces, np.ndarray]:
    """Divide faces into triangles.

    Parameters
    ----------
    faces : _Faces
        Faces of the mesh.
    fans : numpy.ndarray
        Faces to divide from new points at their centres.
    quads, corner : numpy.ndarray
        Faces to divide into two, and the corner that both parts share.
    n_points : int
        Number of the first new point.

    Returns
    -------
    divided : _Faces
        New faces, in the order of the old ones.
    starts : numpy.ndarray
        First new face of each old one, and the total.
    """
    n_faces = len(faces.offsets) - 1
    is_kept = np.ones(n_faces, dtype=bool)
    is_kept[fans] = is_kept[quads] = False
    kept = np.flatnonzero(is_kept)
    kept_faces, fan_faces = faces.selected(kept), faces.selected(fans)
    n_sides = np.diff(fan_faces.offsets)
    centre = np.repeat(n_points + np.arange(len(fans)), n_sides)
    a, b, c, d = (faces.nodes[faces.offsets[quads] + (corner + i) % 4] for i in range(4))
    nodes = np.concatenate(
        (
            kept_faces.nodes,
            np.column_stack((*fan_faces.sides(), centre)).ravel(),
            np.column_stack((a, b, c, a, c, d)).ravel(),
        )
    )
    triangles = np.arange(kept_faces.offsets[-1], len(nodes), 3) + 3
    source = np.concatenate((kept, np.repeat(fans, n_sides), np.repeat(quads, 2)))
    order, starts = pack_rows(source, np.arange(len(source)), n_faces)
    return _Faces(nodes, np.concatenate((kept_faces.offsets, triangles))).selected(order), starts


# New cells
class _Sides(NamedTuple):
    """Sides of all cells: first those of the cells that stay, then those of the divided ones.

    Attributes
    ----------
    cell : numpy.ndarray
        Cell of the first mesh.
    face : numpy.ndarray
        Face after the division.
    is_owner : numpy.ndarray
        Whether the normal of the face points out of the cell.
    new_cell : numpy.ndarray
        Cell of the new mesh: the same cell, or the pyramid on this side.
    """

    cell: np.ndarray
    face: np.ndarray
    is_owner: np.ndarray
    new_cell: np.ndarray


def _sides_of_cells(mesh_data: MeshData, starts: np.ndarray, is_divided: np.ndarray) -> _Sides:
    """Return the sides of all cells; ``starts`` holds the first new face of each old one.

    A cell has its interior sides in their old order, followed by those on the boundary.
    """
    n_interior = mesh_data["n_interior_faces"]
    old_face, cell_starts = mesh_data["_cell_face_order"]
    old_cell = np.repeat(np.arange(mesh_data["n_cells"]), np.diff(cell_starts))
    is_interior = old_face < n_interior
    old_face, old_cell = old_face[is_interior], old_cell[is_interior]
    n_parts = np.diff(starts)
    owners = np.repeat(mesh_data["owners"], n_parts)
    on_boundary = np.arange(starts[n_interior], starts[-1])
    cell = np.concatenate((np.repeat(old_cell, n_parts[old_face]), owners[on_boundary]))
    face = np.concatenate((packed_entries(starts, old_face)[0], on_boundary))
    order = np.lexsort((cell, is_divided[cell]))
    cell, face = cell[order], face[order]
    number = np.cumsum(~is_divided) - 1
    pyramid = number[-1] + np.cumsum(is_divided[cell])
    new_cell = np.where(is_divided[cell], pyramid, number[cell])
    return _Sides(cell, face, owners[face] == cell, new_cell)


@njit(cache=True)
def _mean_corners(points: np.ndarray, sides: _Faces, cell_starts: np.ndarray) -> np.ndarray:
    """Return the mean of the corners of each cell, summed in the order of its sides."""
    means = np.empty((len(cell_starts) - 1, 3))
    corners = np.empty(len(sides.nodes), dtype=np.int64)
    for cell in range(len(means)):
        count = 0
        first, last = cell_starts[cell], cell_starts[cell + 1]
        for node in sides.nodes[sides.offsets[first] : sides.offsets[last]]:
            if not np.any(corners[:count] == node):
                corners[count] = node
                count += 1
        means[cell] = corner_mean(points, corners[:count])
    return means


def _turned(faces: _Faces, is_reversed: np.ndarray) -> _Faces:
    """Return the faces with some of them reversed; each keeps its first point."""
    lengths = np.diff(faces.offsets)
    start, length = np.repeat(faces.offsets[:-1], lengths), np.repeat(lengths, lengths)
    entry = np.arange(len(faces.nodes))
    reversed_entry = start + (start - entry) % length
    entries = np.where(np.repeat(is_reversed, lengths), reversed_entry, entry)
    return _Faces(faces.nodes[entries], faces.offsets)


class _InteriorFaces(NamedTuple):
    """Interior faces of the new mesh, their owners and neighbours, and their two places.

    The places number the faces as the cells list them, one cell after the other.
    """

    faces: _Faces
    cells: np.ndarray
    places: np.ndarray


def _interior_faces(
    faces: _Faces, sides: _Sides, n_interior: int, n_kept: int, apex: np.ndarray
) -> _InteriorFaces:
    """Collect the faces between two new cells, in the order in which the cells list them.

    A pyramid lists its base before its other sides. The normal of a face points
    out of the first cell that lists it.

    Parameters
    ----------
    faces : _Faces
        Faces after the division, of which the first ``n_interior`` are interior.
    sides : _Sides
        Sides of all cells; the first ``n_kept`` belong to cells that stay.
    n_interior, n_kept : int
        Number of the first boundary face and of the first side of a divided cell.
    apex : numpy.ndarray
        Point in the centre of the cell, for each side of a divided cell.
    """
    bases = faces.selected(sides.face[n_kept:])
    n_triangles = np.diff(bases.offsets)
    base = np.repeat(np.arange(n_kept, len(sides.face)), n_triangles)
    start, end = bases.sides()
    top = np.repeat(apex, n_triangles)
    is_owner = sides.is_owner[base]
    triangles = np.column_stack(
        (end, np.where(is_owner, start, top), np.where(is_owner, top, start))
    )
    place = np.arange(len(sides.face))
    place[n_kept:] += bases.offsets[:-1]
    triangle_place = base + 1 + np.arange(len(base))

    inside = np.flatnonzero(sides.face < n_interior)
    pairs = inside[np.argsort(sides.face[inside], kind="stable")].reshape(-1, 2)
    shared = _turned(faces.selected(sides.face[pairs[:, 0]]), ~sides.is_owner[pairs[:, 0]])
    triangle_pairs = np.column_stack(pair_faces(triangles))
    nodes = np.concatenate((shared.nodes, triangles[triangle_pairs[:, 0]].ravel()))
    offsets = np.concatenate((shared.offsets, np.arange(shared.offsets[-1], len(nodes), 3) + 3))
    cells = np.concatenate((sides.new_cell[pairs], sides.new_cell[base[triangle_pairs]]))
    places = np.concatenate((place[pairs], triangle_place[triangle_pairs]))
    order = np.argsort(places[:, 0])
    return _InteriorFaces(_Faces(nodes, offsets).selected(order), cells[order], places[order])


def extract_edges(mesh_data: MeshData, *, patch_groups: Sequence[Sequence[str]] = ()) -> None:
    """Divide the faces that touch two walls, and the cells beside them, in place.

    ``mesh_generation["edge_extraction"]`` records the numbers of divided faces
    and cells.

    Parameters
    ----------
    mesh_data : dict
        Mesh with a closed boundary, and with the faces of each cell in the
        order of cfMesh.
    patch_groups : sequence of sequence of str, default=()
        Names of patches that belong to one wall.

    Raises
    ------
    ValueError
        If the boundary or a cell to divide is not closed.
    """
    points, n_interior = mesh_data["vertex_position"], mesh_data["n_interior_faces"]
    old = _Faces(*pack_face_nodes(mesh_data["faces"]))
    is_face_divided, corner = _faces_to_divide(mesh_data, old, patch_groups)
    in_patch = np.flatnonzero(corner >= 0)
    is_quad = np.diff(old.offsets)[n_interior + in_patch] == 4
    fans = np.concatenate((np.flatnonzero(is_face_divided), n_interior + in_patch[~is_quad]))
    quads = in_patch[is_quad]
    faces, starts = _divide_faces(old, fans, n_interior + quads, corner[quads], len(points))
    points = np.concatenate((points, _face_centres(points, old.selected(fans))))

    is_divided = np.zeros(mesh_data["n_cells"], dtype=bool)
    is_divided[mesh_data["owners"][fans]] = True
    is_divided[mesh_data["owners"][n_interior + quads]] = True
    is_divided[mesh_data["neighbours"][np.flatnonzero(is_face_divided)]] = True
    sides = _sides_of_cells(mesh_data, starts, is_divided)
    n_kept = np.count_nonzero(~is_divided[sides.cell])
    n_sides = np.bincount(sides.cell[n_kept:], minlength=len(is_divided))[is_divided]
    cell_starts = np.concatenate(([0], np.cumsum(n_sides)))
    apex = np.repeat(len(points) + np.arange(len(n_sides)), n_sides)
    centres = _mean_corners(points, faces.selected(sides.face[n_kept:]), cell_starts)
    interior = _interior_faces(faces, sides, starts[n_interior], n_kept, apex)

    on_boundary = np.flatnonzero(sides.face >= starts[n_interior])
    on_boundary = on_boundary[np.argsort(sides.face[on_boundary])]
    rim = faces.selected(sides.face[on_boundary])
    owners = np.concatenate((interior.cells[:, 0], sides.new_cell[on_boundary]))
    n_new_interior, n_faces = len(interior.cells), len(owners)
    n_cells = int(sides.new_cell[-1]) + 1
    by_place = np.argsort(interior.places.ravel())
    mesh_data["_cell_face_order"] = pack_rows(
        np.concatenate((interior.cells.ravel()[by_place], owners[n_new_interior:])),
        np.concatenate((by_place // 2, np.arange(n_new_interior, n_faces))),
        n_cells,
    )
    for patch in mesh_data["boundary"]:
        first, last = starts[[patch["start_face"], patch["start_face"] + patch["n_faces"]]]
        patch["start_face"] = int(n_new_interior + first - starts[n_interior])
        patch["n_faces"] = int(last - first)
    old_cell = np.concatenate((np.flatnonzero(~is_divided), sides.cell[n_kept:]))
    mesh_data["cell_levels"] = mesh_data["cell_levels"][old_cell]
    mesh_data["cell_sizes"] = mesh_data["cell_sizes"][old_cell]
    mesh_data["vertex_position"] = np.concatenate((points, centres))
    mesh_data["faces"] = unpack_faces(
        np.concatenate((interior.faces.nodes, rim.nodes)).astype(np.int32),
        np.concatenate((interior.faces.offsets, interior.faces.offsets[-1] + rim.offsets[1:])),
    )
    mesh_data["owners"] = owners.astype(np.int32)
    mesh_data["neighbours"] = interior.cells[:, 1].astype(np.int32)
    mesh_data["n_cells"], mesh_data["n_faces"] = n_cells, n_faces
    mesh_data["n_interior_faces"] = n_new_interior
    mesh_data["n_points"] = len(mesh_data["vertex_position"])
    # The table of the corners holds hexahedra only.
    for name in ("cell_vertex_indices", "cell_type_code"):
        mesh_data.pop(name, None)
    mesh_data["mesh_generation"]["edge_extraction"] = {
        "divided_interior_faces": int(np.count_nonzero(is_face_divided)),
        "divided_boundary_faces": len(in_patch),
        "divided_cells": len(n_sides),
        "pyramids": len(apex),
    }
