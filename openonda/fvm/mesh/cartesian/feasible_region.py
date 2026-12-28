# SPDX-License-Identifier: GPL-3.0-or-later
"""Region in which a vertex has no inverted tetrahedra, after the untangler of cfMesh.

The region is the part of a box on the inner side of several planes. It is kept
as a convex body of points, edges and faces that one plane after the other cuts.
"""

from __future__ import annotations

import numpy as np

_SMALL = 1.0e-15
_TINY = 1.0e-300

# Sides of a plane: cut away, kept, and closer to the plane than the tolerance.
_CUT, _KEPT, _ON_PLANE = 0, 1, 2

_BOX_CORNERS = np.array(
    [
        (-1.0, -1.0, -1.0),
        (1.0, -1.0, -1.0),
        (1.0, 1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
    ]
)
_BOX_EDGES = (
    (0, 1),
    (3, 2),
    (7, 6),
    (4, 5),
    (1, 2),
    (0, 3),
    (4, 7),
    (5, 6),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)
_BOX_FACES = (
    (5, 11, 6, 8),
    (4, 10, 7, 9),
    (0, 8, 3, 9),
    (1, 11, 2, 10),
    (0, 4, 1, 5),
    (3, 7, 2, 6),
)

Edge = tuple[int, int]


class FeasibleRegion:
    """Part of a box that remains after cuts by planes.

    Parameters
    ----------
    lower, upper : numpy.ndarray
        Corners of the box in m.

    Attributes
    ----------
    points : list of numpy.ndarray
        Corners of the region in m.
    """

    def __init__(self, lower: np.ndarray, upper: np.ndarray) -> None:
        self.points = list(0.5 * (lower + upper) + 0.5 * (upper - lower) * _BOX_CORNERS)
        self._edges: list[Edge] = list(_BOX_EDGES)
        self._faces = [list(face) for face in _BOX_FACES]
        self._tolerance = _SMALL * _length(upper - lower)
        self._is_closed = True

    def cut(self, reference: np.ndarray, normal: np.ndarray) -> None:
        """Remove the part behind the plane through ``reference``; ``normal`` points to the rest.

        When round-off leaves a face that no single line cuts, its corners are
        sorted again. A region whose faces do not close stays as it is.
        """
        length = _length(normal)
        if not self._is_closed or length <= _TINY:
            return
        normal = normal / length
        distance = [_dot(point - reference, normal) for point in self.points]
        side = [_KEPT if d > self._tolerance else _CUT for d in distance]
        for i, d in enumerate(distance):
            if abs(d) <= self._tolerance:
                side[i], distance[i] = _ON_PLANE, 0.0
        if _CUT not in side:
            return
        while True:
            points, edges, new_edge = self._cut_edges(side, distance)
            faces, unclear = self._cut_faces(edges, new_edge)
            if unclear is None:
                self.points, self._edges, self._faces = points, edges, faces
                return
            corners = _corners_in_order([self._edges[edge] for edge in unclear])
            if corners is None:
                self._is_closed = False
                return
            _sort_again(corners, side, distance)

    def _cut_edges(
        self, side: list[int], distance: list[float]
    ) -> tuple[list[np.ndarray], list[Edge], list[int]]:
        """Return the remaining points and edges, and the new number of each edge or -1."""
        points = [point for point, s in zip(self.points, side, strict=True) if s != _CUT]
        number = np.cumsum(np.array(side) != _CUT) - 1
        edges: list[Edge] = []
        new_edge = [-1] * len(self._edges)
        for i, (start, end) in enumerate(self._edges):
            if side[start] != _CUT and side[end] != _CUT:
                edge = int(number[start]), int(number[end])
            elif _KEPT in (side[start], side[end]):
                kept, removed = (end, start) if side[end] == _KEPT else (start, end)
                edge = int(number[kept]), len(points)
                fraction = -distance[removed] / (distance[kept] - distance[removed])
                points.append(
                    (1.0 - fraction) * self.points[removed] + fraction * self.points[kept]
                )
            else:
                continue
            new_edge[i] = len(edges)
            edges.append(edge)
        return points, edges, new_edge

    def _cut_faces(
        self, edges: list[Edge], new_edge: list[int]
    ) -> tuple[list[list[int]], list[int] | None]:
        """Return the remaining faces, and the first face that a single line does not cut.

        Appends the edges that close the cut faces to ``edges``. The last face
        lies on the plane.
        """
        faces: list[list[int]] = []
        for old_face in self._faces:
            face = [new_edge[edge] for edge in old_face if new_edge[edge] != -1]
            if len(face) <= 1:
                continue
            open_points = _met_once([point for edge in face for point in edges[edge]])
            if len(open_points) == 2:
                face.append(len(edges))
                edges.append((open_points[0], open_points[1]))
            elif len(open_points) > 2:
                return [], old_face
            faces.append(face)
        plane_face = _met_once([edge for face in faces for edge in face])
        if len(plane_face) > 2:
            faces.append(plane_face)
        return faces, None


def _dot(a: np.ndarray, b: np.ndarray) -> float:
    """Return the scalar product, summed in the order x, y, z."""
    return float(a[0] * b[0] + a[1] * b[1] + a[2] * b[2])


def _length(vector: np.ndarray) -> float:
    """Return the length of a vector."""
    return float(np.sqrt(_dot(vector, vector)))


def _met_once(values: list[int]) -> list[int]:
    """Return the values that occur exactly once, ascending."""
    return np.flatnonzero(np.bincount(values) == 1).tolist() if values else []


def _corners_in_order(edges: list[Edge]) -> list[int] | None:
    """Return the corners along the edges of a polygon, or None when these do not close."""
    corners, unused = list(edges[0]), list(edges[1:])
    while unused:
        for edge in unused:
            if corners[-1] in edge:
                corners.append(edge[1] if edge[0] == corners[-1] else edge[0])
                unused.remove(edge)
                break
        else:
            return None
    return corners[:-1] if corners[-1] == corners[0] else None


def _runs(is_member: list[bool]) -> list[int]:
    """Number the runs of members on a ring from 1; other entries get 0."""
    size, run, n_runs = len(is_member), [0] * len(is_member), 0
    for i in range(size):
        if not is_member[i] or run[i]:
            continue
        n_runs += 1
        run[i] = n_runs
        for step in (1, -1):
            j = (i + step) % size
            while is_member[j] and not run[j]:
                run[j] = n_runs
                j = (j + step) % size
    return run


def _sort_again(corners: list[int], side: list[int], distance: list[float]) -> None:
    """Change the sides of the corners of a face so that a single line cuts it.

    When several runs of corners are cut away, only the run with the farthest
    corner stays cut and the others move onto the plane. Otherwise the corners
    on the plane without a cut neighbour count as kept.
    """
    run = _runs([side[corner] == _CUT for corner in corners])
    size = len(corners)
    if max(run) > 1:
        cut = [i for i in range(size) if run[i]]
        farthest = run[min(cut, key=lambda i: distance[corners[i]])]
        for i in cut:
            if run[i] != farthest:
                side[corners[i]] = _ON_PLANE
        return
    for i in range(size):
        if side[corners[i]] == _ON_PLANE and not run[i - 1] and not run[(i + 1) % size]:
            side[corners[i]] = _KEPT


def centre_of_feasible_region(triangles: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Return a position at which no tetrahedron around a vertex is inverted.

    Parameters
    ----------
    triangles : numpy.ndarray
        Triangles opposite to the vertex, shape ``(n, 3, 3)``.
    start : numpy.ndarray
        Present position, returned when no such region exists.

    Returns
    -------
    numpy.ndarray
        Mean of the corners of the part of the box around the triangles that
        lies on the inner side of all of them.
    """
    corners = triangles.reshape(-1, 3)
    region = FeasibleRegion(corners.min(axis=0), corners.max(axis=0))
    for a, b, c in triangles:
        region.cut(a, np.cross(b - a, c - a))
    if not region.points:
        return start
    centre = np.mean(region.points, axis=0)
    return centre if np.isfinite(centre).all() else start
