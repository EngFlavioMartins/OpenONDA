# SPDX-License-Identifier: GPL-3.0-or-later
"""Vertices, edges and neighbours of the boundary faces of a mesh."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..data import MeshData
from ..geometry import Vector, along, cross, dot, minus, plus, row
from ..topology import pack_face_nodes

_TINY = 1.0e-300


class BoundaryFaces(NamedTuple):
    """Topology of the boundary faces, numbered from 0.

    An entry is one vertex of one face; the entries are packed face by face.

    Attributes
    ----------
    nodes : numpy.ndarray
        Mesh vertex of each entry.
    offsets : numpy.ndarray
        First entry of each face, and the total.
    face : numpy.ndarray
        Face of each entry.
    edge : numpy.ndarray
        Edge from the vertex of each entry to the next vertex of its face.
    edge_nodes : numpy.ndarray
        Both vertices of each edge, ascending, shape ``(n_edges, 2)``.
    edge_starts, edge_faces : numpy.ndarray
        Faces at each edge, packed and ascending.
    point_starts, point_entries : numpy.ndarray
        Entries of each vertex of the mesh, packed and ascending.
    """

    nodes: np.ndarray
    offsets: np.ndarray
    face: np.ndarray
    edge: np.ndarray
    edge_nodes: np.ndarray
    edge_starts: np.ndarray
    edge_faces: np.ndarray
    point_starts: np.ndarray
    point_entries: np.ndarray

    @classmethod
    def of(cls, mesh_data: MeshData) -> BoundaryFaces:
        """Collect the boundary faces of a mesh."""
        n_points = len(mesh_data["vertex_position"])
        nodes, offsets = pack_face_nodes(mesh_data["faces"][mesh_data["n_interior_faces"] :])
        nodes, offsets = nodes.astype(np.int64), offsets.astype(np.int64)
        face = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
        ends = np.sort(np.column_stack((nodes, nodes[next_in_row(offsets)])), axis=1)
        keys, edge, n_faces = np.unique(
            ends[:, 0] * n_points + ends[:, 1], return_inverse=True, return_counts=True
        )
        return cls(
            nodes,
            offsets,
            face,
            edge,
            np.column_stack((keys // n_points, keys % n_points)),
            _starts(n_faces),
            face[np.argsort(edge, kind="stable")],
            _starts(np.bincount(nodes, minlength=n_points)),
            np.argsort(nodes, kind="stable"),
        )

    @property
    def points(self) -> np.ndarray:
        """Mesh vertices on the boundary, ascending."""
        return np.flatnonzero(np.diff(self.point_starts))

    @property
    def following(self) -> np.ndarray:
        """Entry of the next vertex of the same face, for each entry."""
        return next_in_row(self.offsets)

    def nodes_of(self, face: int) -> np.ndarray:
        """Return the vertices of a face."""
        return self.nodes[self.offsets[face] : self.offsets[face + 1]]

    def faces_beside_edges(self) -> tuple[np.ndarray, np.ndarray]:
        """Return both faces at each edge.

        The first one runs along the edge from its lower to its higher vertex.

        Raises
        ------
        ValueError
            If the boundary is not closed or two parts of it touch at an edge.
        """
        if np.any(np.diff(self.edge_starts) != 2):
            raise ValueError("The boundary of the mesh has an edge without exactly two faces")
        is_backward = self.nodes != self.edge_nodes[self.edge, 0]
        first, second = self.face[np.lexsort((is_backward, self.edge))].reshape(-1, 2).T
        return first, second

    def edge_between(self, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        """Return the edge between each two vertices of the mesh, -1 for none."""
        n_points = len(self.point_starts) - 1
        keys = self.edge_nodes[:, 0] * n_points + self.edge_nodes[:, 1]
        wanted = np.minimum(start, end) * n_points + np.maximum(start, end)
        edge = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
        return np.where(keys[edge] == wanted, edge, -1)

    def with_neighbours(self, selected: np.ndarray, n_layers: int) -> np.ndarray:
        """Return a mask of vertices grown by layers of vertices that share an edge."""
        for _ in range(n_layers):
            touched = self.edge_nodes[selected[self.edge_nodes].any(axis=1)]
            selected = selected.copy()
            selected[touched] = True
        return selected

    def patches_at_points(self, patch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the patches of the faces around each vertex of the mesh.

        ``patch`` is the patch number of each boundary face. The first result
        holds the first entry of each vertex in the second, and the total; the
        patches of a vertex are ascending.
        """
        return packed_sets(self.nodes, patch[self.face], len(self.point_starts) - 1)

    def patch_lines(self, patch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the vertices on the lines between patches.

        Returns
        -------
        n_edges : numpy.ndarray
            Number of edges between patches at each vertex of the mesh.
        points : numpy.ndarray
            Vertices with exactly two of these edges.
        neighbours : numpy.ndarray
            The vertices at the other ends, shape ``(len(points), 2)``.
        """
        patches = patch[self.edge_faces]
        first = self.edge_starts[:-1]
        is_line = np.minimum.reduceat(patches, first) != np.maximum.reduceat(patches, first)
        ends = self.edge_nodes[is_line]
        start, end = np.concatenate((ends, ends[:, ::-1])).T
        n_edges = np.bincount(start, minlength=len(self.point_starts) - 1)
        points = np.flatnonzero(n_edges == 2)
        rows = _starts(n_edges)[points][:, np.newaxis] + np.arange(2)
        return n_edges, points, end[np.argsort(start, kind="stable")][rows]


def next_in_row(offsets: np.ndarray) -> np.ndarray:
    """Return the next entry of each entry of a packed array, on the ring of its row."""
    following = np.arange(1, offsets[-1] + 1)
    following[offsets[1:] - 1] = offsets[:-1]
    return following


def _starts(counts: np.ndarray) -> np.ndarray:
    """Return the first entry of each packed row, and the total."""
    return np.concatenate(([0], np.cumsum(counts)))


def packed_sets(rows: np.ndarray, values: np.ndarray, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Collect the distinct ``values`` of each row in ascending order.

    Returns
    -------
    starts : numpy.ndarray
        First entry of each row in ``members``, and the total.
    members : numpy.ndarray
        Values of the rows, one row after the other.
    """
    n_values = int(values.max(initial=0)) + 1
    keys = np.unique(rows.astype(np.int64) * n_values + values)
    return _starts(np.bincount(keys // n_values, minlength=n_rows)), keys % n_values


def pair_faces(nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the first and the second of each pair of faces with the same corners.

    The pairs are ordered by their first face.

    Raises
    ------
    ValueError
        If a face has no partner.
    """
    corners = np.sort(nodes, axis=1)
    order = np.lexsort(corners.T)
    first, second = order[::2], order[1::2]
    if len(first) != len(second) or np.any(corners[first] != corners[second]):
        raise ValueError("The new cells have a side without a neighbour")
    by_first = np.argsort(first)
    return first[by_first], second[by_first]


def patch_of_faces(mesh_data: MeshData) -> np.ndarray:
    """Return the patch number of each boundary face."""
    n_faces = [patch["n_faces"] for patch in mesh_data["boundary"]]
    return np.repeat(np.arange(len(n_faces)), n_faces)


def sort_faces_by_patch(mesh_data: MeshData, patch: np.ndarray, names: Sequence[str]) -> None:
    """Bring the boundary faces into the order of their patches and list the patches.

    Parameters
    ----------
    mesh_data : MeshData
        Mesh to change in place. The faces of a patch keep their order.
    patch : numpy.ndarray
        New patch number of each boundary face.
    names : sequence of str
        Name of each patch.
    """
    n_interior = mesh_data["n_interior_faces"]
    order = np.arange(mesh_data["n_faces"])
    order[n_interior:] = n_interior + np.argsort(patch, kind="stable")
    faces = mesh_data["faces"]
    mesh_data["faces"] = (
        faces[order] if isinstance(faces, np.ndarray) else [faces[face] for face in order]
    )
    mesh_data["owners"] = mesh_data["owners"][order]
    cell_faces, starts = mesh_data["_cell_face_order"]
    mesh_data["_cell_face_order"] = np.argsort(order)[cell_faces], starts
    counts = np.bincount(patch, minlength=len(names))
    starts = n_interior + np.cumsum(counts) - counts
    mesh_data["boundary"] = [
        {"name": name, "start_face": start, "n_faces": count, "type": "patch"}
        for name, start, count in zip(names, starts.tolist(), counts.tolist(), strict=True)
    ]


@njit(cache=True)
def corner_mean(points: np.ndarray, nodes: np.ndarray, first: int = 0) -> Vector:
    """Return the mean of the corners of a polygon, summed from corner ``first`` on."""
    mean = (0.0, 0.0, 0.0)
    for i in range(first, first + len(nodes)):
        mean = plus(mean, row(points, nodes[i % len(nodes)]))
    return mean[0] / len(nodes), mean[1] / len(nodes), mean[2] / len(nodes)


@njit(cache=True)
def weighted_centre(points: np.ndarray, nodes: np.ndarray, mean: Vector, first: int = 0) -> Vector:
    """Return the area-weighted centre of the triangles between the edges and ``mean``.

    The sums begin at edge ``first``. A polygon without area has its centre at ``mean``.
    """
    total_area, weighted = 0.0, (0.0, 0.0, 0.0)
    for i in range(first, first + len(nodes)):
        current = row(points, nodes[i % len(nodes)])
        following = row(points, nodes[(i + 1) % len(nodes)])
        normal = cross(minus(current, mean), minus(following, mean))
        area = np.sqrt(dot(normal, normal))
        total_area += area
        weighted = along(weighted, plus(plus(current, following), mean), area)
    if total_area <= _TINY:
        return mean
    weight = 3.0 * total_area
    return weighted[0] / weight, weighted[1] / weight, weighted[2] / weight


@njit(cache=True)
def face_centre(points: np.ndarray, nodes: np.ndarray) -> Vector:
    """Return the area-weighted centre of a polygon; that of a triangle is the mean corner."""
    if len(nodes) == 3:
        total = plus(plus(row(points, nodes[0]), row(points, nodes[1])), row(points, nodes[2]))
        return along((0.0, 0.0, 0.0), total, 1.0 / 3.0)
    return weighted_centre(points, nodes, corner_mean(points, nodes))


@njit(cache=True)
def face_area_vector(points: np.ndarray, nodes: np.ndarray, centre: Vector) -> Vector:
    """Return the area vector of the triangles between the edges of a polygon and a point."""
    area = (0.0, 0.0, 0.0)
    for i in range(len(nodes)):
        current, following = row(points, nodes[i]), row(points, nodes[(i + 1) % len(nodes)])
        area = along(area, cross(minus(following, current), minus(centre, current)), 0.5)
    return area


@njit(cache=True)
def face_normal(points: np.ndarray, nodes: np.ndarray) -> Vector:
    """Return the area vector of a polygon from the triangles around its mean corner."""
    if len(nodes) == 3:
        a, b, c = row(points, nodes[0]), row(points, nodes[1]), row(points, nodes[2])
        return along((0.0, 0.0, 0.0), cross(minus(b, a), minus(c, a)), 0.5)
    return face_area_vector(points, nodes, corner_mean(points, nodes))


@njit(cache=True)
def unit(vector: Vector) -> Vector:
    """Return a vector scaled to length 1; a vector of almost zero length stays as it is."""
    length = np.sqrt(dot(vector, vector))
    if length <= _TINY:
        return vector
    return vector[0] / length, vector[1] / length, vector[2] / length
