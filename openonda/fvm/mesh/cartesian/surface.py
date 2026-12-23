# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared edges, orientation and smooth regions of a triangulated surface."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..triangulated_surface import SurfaceBounds, TriangulatedSurface

# Corners closer than this fraction of the surface size are one point.
_MERGE_TOLERANCE = 1.0e-9


class SharedEdges(NamedTuple):
    """Points and edges that the triangles of a surface share.

    Points and edges are numbered in the order in which they first appear.

    Attributes
    ----------
    points : numpy.ndarray
        Coordinates of the points in m, shape ``(n_points, 3)``.
    corners : numpy.ndarray
        Points of each triangle, shape ``(n, 3)``.
    edges : numpy.ndarray
        Start and end point of each edge, in the direction of its first triangle.
    sides : numpy.ndarray
        Edge from each corner of a triangle to the next one, shape ``(n, 3)``.
    count : numpy.ndarray
        Number of triangles at each edge.
    pairs : numpy.ndarray
        First and last triangle at each edge, shape ``(n_edges, 2)``.
    """

    points: np.ndarray
    corners: np.ndarray
    edges: np.ndarray
    sides: np.ndarray
    count: np.ndarray
    pairs: np.ndarray


def _number_rows(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Number equal rows in the order of appearance; return their first rows and the numbers."""
    _, first, label = np.unique(rows, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    number = np.empty_like(order)
    number[order] = np.arange(len(order))
    return first[order], number[label.ravel()]


def share_edges(triangles: np.ndarray, tolerance: float = 0.0) -> SharedEdges:
    """Find the points and edges that triangles share.

    Parameters
    ----------
    triangles : numpy.ndarray
        Corners in m, shape ``(n, 3, 3)``.
    tolerance : float, default=0
        Grid in m to which the coordinates are rounded before they are compared.
    """
    corners = triangles.reshape(-1, 3)
    # Adding zero turns -0.0 into 0.0.
    rounded = np.rint(corners / tolerance) if tolerance > 0.0 else corners
    first, number = _number_rows(rounded + 0.0)
    triangle_points = number.reshape(-1, 3)
    sides = np.stack((triangle_points, np.roll(triangle_points, -1, axis=1)), axis=2)
    sides = sides.reshape(-1, 2)
    first_side, edge = _number_rows(np.sort(sides, axis=1))
    count = np.bincount(edge)
    last = np.cumsum(count) - 1
    triangle = np.argsort(edge, kind="stable") // 3
    return SharedEdges(
        corners[first],
        triangle_points,
        sides[first_side],
        edge.reshape(-1, 3),
        count,
        np.column_stack((triangle[last - count + 1], triangle[last])),
    )


def merge_distance(triangles: np.ndarray) -> float:
    """Return the distance in m within which corners of a surface are one point."""
    return _MERGE_TOLERANCE * max(float(np.ptp(triangles, axis=(0, 1)).max()), 1.0)


def connected_parts(n_items: int, pairs: np.ndarray) -> np.ndarray:
    """Number the parts that linked ``pairs`` of items form, in the order of their first items."""
    links = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n_items, n_items))
    return _number_rows(connected_components(links, directed=False)[1][:, np.newaxis])[1]


def validate_surface_orientation(surface: TriangulatedSurface) -> None:
    """Check that all triangles of a watertight surface are oriented alike.

    Raises
    ------
    ValueError
        If two triangles run along their common edge in the same direction, if
        no part of the surface encloses a volume, or if some parts are oriented
        outward and others inward.
    """
    triangles = surface.triangles
    shared = share_edges(triangles, merge_distance(triangles))
    starts = shared.edges[shared.sides, 0]
    n_forward = np.bincount(shared.sides.ravel(), (starts == shared.corners).ravel())
    if np.any(n_forward != 1):
        edge = int(np.flatnonzero(n_forward != 1)[0])
        start, end = shared.points[shared.edges[edge]].tolist()
        raise ValueError(
            f"Surface {surface.path} has triangles of inconsistent orientation at the edge "
            f"from {start} to {end}"
        )
    part = connected_parts(len(triangles), shared.pairs)
    a, b, c = triangles.transpose(1, 0, 2)
    volume = np.bincount(part, np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0)
    volume = volume[np.abs(volume) > np.finfo(np.float64).eps]
    if not len(volume):
        raise ValueError(f"Surface {surface.path} encloses no volume")
    if volume.min() < 0.0 < volume.max():
        raise ValueError(
            f"Surface {surface.path} has separate parts, some oriented outward and some inward"
        )


def load_surface(path: str | Path) -> TriangulatedSurface:
    """Read an STL file and check that its surface is watertight and oriented."""
    surface = TriangulatedSurface.from_stl(path)
    validate_surface_orientation(surface)
    return surface


def feature_regions(surface: TriangulatedSurface, sharp_cosine: float) -> np.ndarray:
    """Number the smooth region that each triangle belongs to.

    Two triangles at a common edge are in one region unless the cosine between
    their normals is below ``sharp_cosine``. Sharp edges, such as the rim of a
    flat cap or the edges of a blunt trailing edge, therefore bound the regions.
    Regions count from 0 in the order of their first triangles.
    """
    triangles = surface.triangles
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, np.newaxis]
    pairs = share_edges(triangles, merge_distance(triangles)).pairs
    cosine = np.einsum("ij,ij->i", normals[pairs[:, 0]], normals[pairs[:, 1]])
    return connected_parts(len(triangles), pairs[cosine >= sharp_cosine])


def box_triangles(bounds: SurfaceBounds) -> np.ndarray:
    """Return the two outward triangles of each side of a box, shape ``(6, 2, 3, 3)``.

    The sides are in the order xmin, xmax, ymin, ymax, zmin, zmax.
    """
    # Corner x + 2 y + 4 z takes the upper bound along each axis whose bit is set.
    corners = np.asarray(bounds, dtype=np.float64).reshape(3, 2)[
        np.arange(3), (np.arange(8)[:, np.newaxis] >> np.arange(3)) & 1
    ]
    sides = np.array(
        [(0, 4, 6, 2), (1, 3, 7, 5), (0, 1, 5, 4), (2, 6, 7, 3), (0, 2, 3, 1), (4, 5, 7, 6)]
    )
    return corners[sides[:, [(0, 1, 2), (0, 2, 3)]]]
