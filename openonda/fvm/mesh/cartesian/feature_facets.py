# SPDX-License-Identifier: GPL-3.0-or-later
"""Flat facets of a body surface with a sharp rim, and the wall points tied to them.

A wall face of the mesh may bridge a flat cap and the curved side beside it. Moving
each of its vertices to the nearest surface point can put half of the face on each side
of the rim and collapse the cell there. The facet under the face is therefore chosen
first, and a vertex of two or three facets goes to their shared edge or corner.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import math
from typing import NamedTuple, TypeAlias

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError

from openonda.core._numba import cacheable_njit as njit

from ..surface_classification import SurfaceIndex

# Facets meet at a sharp rim when the surface turns by more than 45 degrees. The margin
# keeps round-off from deciding on a tessellation that turns by exactly 45 degrees.
SHARP_RIM_COSINE = math.cos(math.pi / 4.0) - 1.0e-8
# A cap, such as that of a wing tip, turns by more than 60 degrees from the wall beside it.
_CAP_RIM_COSINE = math.cos(math.pi / 3.0)
# Accepted distance from a plane, relative to the size of the surface.
_PLANE_TOLERANCE = 1.0e-8


class Facet(NamedTuple):
    """Connected coplanar triangles that a sharp rim bounds on at least one side.

    ``normal . x = offset`` is the plane in m, ``width`` the smallest extent of the
    facet in m, ``index`` finds points on its triangles, and ``region`` is the smooth
    surface region it belongs to, ``-1`` without regions.
    """

    normal: np.ndarray
    offset: float
    width: float
    index: SurfaceIndex
    region: int


FacetsOfPoints: TypeAlias = dict[int, list[Facet]]


class WallFaces(NamedTuple):
    """Shape of the wall faces of one surface.

    ``nodes[offsets[f] : offsets[f + 1]]`` are the vertices of face ``f``; ``centre``
    is their mean in m, ``area_vector`` and ``area`` are in m^2 and ``size`` is the
    largest distance between two vertices in m.
    """

    nodes: np.ndarray
    offsets: np.ndarray
    centre: np.ndarray
    area_vector: np.ndarray
    area: np.ndarray
    size: np.ndarray

    @classmethod
    def of(cls, points: np.ndarray, nodes: np.ndarray, offsets: np.ndarray) -> WallFaces:
        """Measure packed faces of the vertices ``points``."""
        return cls(nodes, offsets, *_face_shapes(points, nodes, offsets))


@njit(cache=True)
def _face_shapes(
    points: np.ndarray, nodes: np.ndarray, offsets: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the centre, area vector, area and size of packed faces."""
    n_faces = len(offsets) - 1
    centres, area_vectors = np.zeros((n_faces, 3)), np.zeros((n_faces, 3))
    areas, sizes = np.empty(n_faces), np.empty(n_faces)
    for face in range(n_faces):
        corners = points[nodes[offsets[face] : offsets[face + 1]]]
        count = len(corners)
        centre, vector = centres[face], area_vectors[face]
        for corner in corners:
            centre += corner
        centre /= count
        size = 0.0
        for i in range(count):
            a, b = corners[i] - centre, corners[(i + 1) % count] - centre
            vector[0] += a[1] * b[2] - a[2] * b[1]
            vector[1] += a[2] * b[0] - a[0] * b[2]
            vector[2] += a[0] * b[1] - a[1] * b[0]
            for j in range(i):
                edge = corners[i] - corners[j]
                size = max(size, np.sqrt(edge[0] ** 2 + edge[1] ** 2 + edge[2] ** 2))
        vector *= 0.5
        areas[face] = np.sqrt(np.dot(vector, vector))
        sizes[face] = size
    return centres, area_vectors, areas, sizes


def unit_normals(triangles: np.ndarray) -> np.ndarray:
    """Return the unit normal of each triangle, shape ``(n, 3)``.

    Raises
    ------
    ValueError
        If a triangle has no area.
    """
    vectors = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(vectors, axis=1)
    if np.any(lengths <= 0.0):
        raise ValueError("A flat facet needs surface triangles with an area")
    return vectors / lengths[:, np.newaxis]


def _coplanar_components(
    triangles: np.ndarray, normals: np.ndarray, offsets: np.ndarray, scale: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the connected coplanar component of each triangle and which have a sharp rim."""
    n_triangles = len(triangles)
    planes = np.round(np.column_stack((normals, offsets / scale)), 8) + 0.0
    _, plane = np.unique(planes, axis=0, return_inverse=True)
    _, vertex = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    corners = vertex.reshape(-1, 3)
    edges = np.sort(np.stack((corners, np.roll(corners, -1, axis=1)), axis=2), axis=2)
    keys = (edges[:, :, 0] * (3 * n_triangles) + edges[:, :, 1]).ravel()
    order = np.argsort(keys, kind="stable")
    shared = np.flatnonzero(np.diff(keys[order]) == 0)
    first, second = order[shared] // 3, order[shared + 1] // 3

    is_coplanar = plane.ravel()[first] == plane.ravel()[second]
    links = (np.ones(is_coplanar.sum()), (first[is_coplanar], second[is_coplanar]))
    n_components, component = connected_components(
        coo_matrix(links, shape=(n_triangles, n_triangles)), directed=False
    )
    is_rim = component[first] != component[second]
    turn = np.einsum("ij,ij->i", normals[first], normals[second])
    is_sharp = is_rim & (turn < SHARP_RIM_COSINE)
    has_sharp_rim = np.zeros(n_components, dtype=bool)
    has_sharp_rim[component[first[is_sharp]]] = True
    has_sharp_rim[component[second[is_sharp]]] = True
    return component, has_sharp_rim


def _width(vertices: np.ndarray, normal: np.ndarray) -> float | None:
    """Return the smallest extent in m of coplanar points, ``None`` when they are on a line."""
    tangent = np.eye(3)[np.argmin(np.abs(normal))]
    tangent -= np.dot(tangent, normal) * normal
    tangent /= np.linalg.norm(tangent)
    planar = np.column_stack((vertices @ tangent, vertices @ np.cross(normal, tangent)))
    try:
        rim = planar[ConvexHull(planar).vertices]
    except QhullError:
        return None
    edges = np.roll(rim, -1, axis=0) - rim
    across = np.column_stack((-edges[:, 1], edges[:, 0]))
    across /= np.linalg.norm(across, axis=1)[:, np.newaxis]
    return float(np.ptp(planar @ across.T, axis=0).min())


def sharp_facets(triangles: np.ndarray, regions: np.ndarray | None = None) -> list[Facet]:
    """Return the flat facets of a surface that a sharp rim bounds.

    Parameters
    ----------
    triangles : numpy.ndarray
        Triangles of the surface in m, shape ``(n, 3, 3)``.
    regions : numpy.ndarray, optional
        Smooth surface region of each triangle.
    """
    normals = unit_normals(triangles)
    offsets = np.einsum("ij,ij->i", normals, triangles[:, 0])
    component, has_sharp_rim = _coplanar_components(
        triangles, normals, offsets, surface_scale(triangles)
    )
    order = np.argsort(component, kind="stable")
    starts = np.searchsorted(component[order], np.arange(len(has_sharp_rim) + 1))
    facets = []
    for number in np.flatnonzero(has_sharp_rim):
        members = order[starts[number] : starts[number + 1]]
        first = members[0]
        width = _width(np.unique(triangles[members].reshape(-1, 3), axis=0), normals[first])
        if width is not None:
            # Coplanar neighbours never meet at a sharp edge, so one region holds the facet.
            region = -1 if regions is None else int(regions[first])
            index = SurfaceIndex.build(triangles[members])
            facets.append(Facet(normals[first], float(offsets[first]), width, index, region))
    return facets


def surface_scale(triangles: np.ndarray) -> float:
    """Return the larger of the extent of a surface and 1 m, the scale of its tolerances."""
    return max(float(np.ptp(triangles, axis=(0, 1)).max()), 1.0)


@njit(cache=True)
def _faces_along_facet(
    centres: np.ndarray,
    area_vectors: np.ndarray,
    areas: np.ndarray,
    sizes: np.ndarray,
    normal: np.ndarray,
    offset: float,
    width: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return which faces are near the plane of a facet and along it, and their alignment.

    The alignment is the cosine between the normals; a face with ``1 / sqrt(3)`` or less
    has another main direction. A face wider than the facet does not belong to it.
    """
    alignment = np.zeros(len(centres))
    is_along = np.zeros(len(centres), dtype=np.bool_)
    for face in range(len(centres)):
        if areas[face] <= 0.0 or width < sizes[face]:
            continue
        alignment[face] = abs(np.dot(area_vectors[face], normal)) / areas[face]
        distance = abs(np.dot(centres[face], normal) - offset)
        is_along[face] = alignment[face] > 1.0 / math.sqrt(3.0) and distance <= sizes[face]
    return is_along, alignment


def _facet_of_faces(
    faces: WallFaces,
    face_regions: np.ndarray | None,
    facets: Sequence[Facet],
    surface: SurfaceIndex,
    is_box: bool,
) -> np.ndarray:
    """Return the facet that each wall face lies on, ``-1`` for none.

    Unless the surface is a box, a face takes only the facet that holds the wall point
    under its centre, or one that meets that wall at a cap-like rim. The seams of a curved
    wall turn less, and a facet further along it would drag the face over a seam.
    """
    n_faces = len(faces.centre)
    chosen = np.full(n_faces, -1, dtype=np.int64)
    best_distance, best_alignment = np.full(n_faces, np.inf), np.zeros(n_faces)
    if not is_box:
        _, wall_distance, triangle = surface.nearest_points(faces.centre)
        wall_normal = unit_normals(surface.triangles)[triangle]
        accepted_distance = wall_distance + _PLANE_TOLERANCE * surface_scale(surface.triangles)
    for number, facet in enumerate(facets):
        is_along, alignment = _faces_along_facet(
            *faces[2:], facet.normal, facet.offset, facet.width
        )
        if face_regions is not None:
            is_along &= face_regions == facet.region
        near = np.flatnonzero(is_along)
        if not len(near):
            continue
        distance = facet.index.indexed_nearest_points(faces.centre[near])[1]
        is_candidate = distance <= faces.size[near]
        if not is_box:
            across_rim = np.abs(wall_normal[near] @ facet.normal) < _CAP_RIM_COSINE
            is_candidate &= (distance <= accepted_distance[near]) | across_rim
        is_better = (distance < best_distance[near]) | (
            (distance == best_distance[near]) & (alignment[near] > best_alignment[near])
        )
        taken = near[is_candidate & is_better]
        chosen[taken] = number
        best_distance[taken] = distance[is_candidate & is_better]
        best_alignment[taken] = alignment[taken]
    return chosen


def _share_plane(first: Facet, second: Facet, scale: float) -> bool:
    """Return whether two facets lie in one plane, facing the same way."""
    return (
        abs(np.dot(first.normal, second.normal) - 1.0) < _PLANE_TOLERANCE
        and abs(first.offset - second.offset) <= _PLANE_TOLERANCE * scale
    )


def _incident_facets(
    faces: WallFaces, facet_of_face: np.ndarray, facets: Sequence[Facet], scale: float
) -> FacetsOfPoints:
    """Return the facets, one per plane, of the faces around each wall point."""
    facet_of_entry = np.repeat(facet_of_face, np.diff(faces.offsets))
    has_facet = facet_of_entry >= 0
    pairs = faces.nodes[has_facet] * len(facets) + facet_of_entry[has_facet]
    _, first = np.unique(pairs, return_index=True)
    incident: FacetsOfPoints = {}
    for pair in pairs[np.sort(first)].tolist():
        point, number = divmod(pair, len(facets))
        others = incident.setdefault(point, [])
        if not any(_share_plane(other, facets[number], scale) for other in others):
            others.append(facets[number])
    return incident


def points_by_facet(
    facets_of_points: Mapping[int, Sequence[Facet]],
) -> Iterator[tuple[Facet, list]]:
    """Yield every facet with the points tied to it."""
    groups: dict[int, tuple[Facet, list[int]]] = {}
    for point, facets in facets_of_points.items():
        for facet in facets:
            groups.setdefault(id(facet.index), (facet, []))[1].append(point)
    yield from groups.values()


def _nearby_features(
    points: np.ndarray, incident: FacetsOfPoints, reach: np.ndarray, scale: float
) -> FacetsOfPoints:
    """Keep of the facets of each point those that form a feature within its ``reach`` in m.

    The seam between two facets of a tessellated curved wall is no feature, and pulling a
    vertex to a distant edge collapses the faces between them. A cap narrower than the
    face beside it, as at a thin trailing edge, is out of reach as well.
    """
    distances: dict[tuple[int, int], float] = {}
    for facet, tied in points_by_facet(incident):
        nearest = facet.index.indexed_nearest_points(points[tied])[1].tolist()
        distances.update(
            ((point, id(facet.index)), d) for point, d in zip(tied, nearest, strict=True)
        )
    kept_facets: FacetsOfPoints = {}
    for point, facets in incident.items():
        ranked = sorted(facets, key=lambda facet: distances[point, id(facet.index)])
        if distances[point, id(ranked[0].index)] > reach[point]:
            continue
        kept = ranked[:1]
        for facet in ranked[1:]:
            if any(abs(np.dot(facet.normal, other.normal)) >= SHARP_RIM_COSINE for other in kept):
                continue
            shared = shared_point(points[point], [*kept, facet], scale)
            if shared is not None and np.linalg.norm(shared - points[point]) <= reach[point]:
                kept.append(facet)
        kept_facets[point] = kept
    return kept_facets


def facets_of_wall_points(
    points: np.ndarray,
    faces: WallFaces,
    face_regions: np.ndarray | None,
    facets: Sequence[Facet],
    surface: SurfaceIndex,
    *,
    is_box: bool,
) -> FacetsOfPoints:
    """Return the facets that each wall point must lie on.

    Parameters
    ----------
    points : numpy.ndarray
        Vertices of the mesh in m.
    faces : WallFaces
        Wall faces of one surface.
    face_regions : numpy.ndarray or None
        Smooth surface region of each face. A face takes only facets of its own region:
        one of a blade side tilted towards the flat base beside it lies on the side.
    facets : sequence of Facet
        Facets of the surface from :func:`sharp_facets`.
    surface : SurfaceIndex
        The whole surface.
    is_box : bool
        Whether the surface is an axis-aligned box. Its edge and corner faces need the
        planes of all incident facets, so every facet near a face counts.

    Returns
    -------
    dict
        Facets of each point that has any.
    """
    if not facets:
        return {}
    scale = surface_scale(surface.triangles)
    facet_of_face = _facet_of_faces(faces, face_regions, facets, surface, is_box)
    incident = _incident_facets(faces, facet_of_face, facets, scale)
    if is_box:
        return incident
    reach = np.full(len(points), np.inf)
    sizes = np.where(faces.area > 0.0, faces.size, np.inf)
    np.minimum.at(reach, faces.nodes, np.repeat(0.5 * sizes, np.diff(faces.offsets)))
    return _nearby_features(points, incident, reach, scale)


# Shared edges and corners of facets
def _cut_intervals(
    triangles: np.ndarray, plane: Facet, anchor: np.ndarray, direction: np.ndarray, tolerance: float
) -> list[tuple[float, float]]:
    """Return the intervals in m, along a line, where triangles of one plane meet ``plane``."""
    intervals = []
    for triangle in triangles:
        heights = (triangle @ plane.normal - plane.offset).tolist()
        crossings = []
        for i in range(3):
            j = (i + 1) % 3
            if abs(heights[i]) <= tolerance:
                crossings.append(triangle[i])
            if heights[i] * heights[j] < 0.0:
                crossings.append(
                    triangle[i]
                    + (triangle[j] - triangle[i]) * heights[i] / (heights[i] - heights[j])
                )
        if crossings:
            positions = (np.asarray(crossings) - anchor) @ direction
            intervals.append((float(positions.min()), float(positions.max())))
    return intervals


def _nearest_on_shared_edge(
    point: np.ndarray, first: Facet, second: Facet, tolerance: float
) -> np.ndarray | None:
    """Return the point of the edge between two facets nearest to ``point``, if they meet."""
    direction = np.cross(first.normal, second.normal)
    length = np.linalg.norm(direction)
    if length <= 1.0e-12:
        return None
    direction /= length
    normals = np.stack((first.normal, second.normal))
    anchor = normals.T @ np.linalg.solve(
        normals @ normals.T, np.array([first.offset, second.offset])
    )
    target = float(np.dot(point - anchor, direction))
    candidates = []
    second_intervals = _cut_intervals(second.index.triangles, first, anchor, direction, tolerance)
    for first_low, first_high in _cut_intervals(
        first.index.triangles, second, anchor, direction, tolerance
    ):
        for second_low, second_high in second_intervals:
            low, high = max(first_low, second_low), min(first_high, second_high)
            if low > high + tolerance:
                continue
            candidate = anchor + np.clip(target, low, high) * direction
            if all(f.index.nearest_point(candidate)[1] <= tolerance for f in (first, second)):
                candidates.append(candidate)
    return min(candidates, key=lambda c: np.linalg.norm(c - point), default=None)


def shared_point(point: np.ndarray, facets: Sequence[Facet], scale: float) -> np.ndarray | None:
    """Return the point nearest to ``point`` that lies on all ``facets``, if they meet.

    ``scale`` in m is that of the surface, :func:`surface_scale`.
    """
    tolerance = _PLANE_TOLERANCE * scale
    if len(facets) == 1:
        return facets[0].index.nearest_point(point)[0]
    if len(facets) == 2:
        return _nearest_on_shared_edge(point, facets[0], facets[1], tolerance)
    normals = np.array([facet.normal for facet in facets])
    offsets = np.array([facet.offset for facet in facets])
    correction = np.linalg.lstsq(normals @ normals.T, normals @ point - offsets, rcond=None)[0]
    corner = point - normals.T @ correction
    if np.max(np.abs(normals @ corner - offsets)) > tolerance:
        return None
    if any(facet.index.nearest_point(corner)[1] > tolerance for facet in facets):
        return None
    return corner


def project_to_facets(
    points: np.ndarray, facets_of_points: FacetsOfPoints, scale: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the points that have facets and their projections onto them.

    Raises
    ------
    ValueError
        If the facets of a point do not meet.
    """
    tied = np.fromiter(facets_of_points, dtype=np.int64, count=len(facets_of_points))
    projected = np.empty((len(tied), 3))
    row = {point: number for number, point in enumerate(tied.tolist())}
    single = {point: facets for point, facets in facets_of_points.items() if len(facets) == 1}
    for facet, on_facet in points_by_facet(single):
        rows = [row[point] for point in on_facet]
        projected[rows] = facet.index.indexed_nearest_points(points[on_facet])[0]
    for point, facets in facets_of_points.items():
        if len(facets) > 1:
            shared = shared_point(points[point], facets, scale)
            if shared is None:
                raise ValueError("The surface facets of a wall point do not meet")
            projected[row[point]] = shared
    return tied, projected
