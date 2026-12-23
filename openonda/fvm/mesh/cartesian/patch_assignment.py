# SPDX-License-Identifier: GPL-3.0-or-later
"""Assignment of the boundary faces to patches, and mapping of their vertices onto them.

These are cfMesh's ``surfaceProjection``, the patch part of ``edgeExtraction``
and the mapping that its surface optimisers call between their passes.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..data import MeshData
from ..geometry import Vector, along, cross, dot, minus, plus, row
from ..topology import renumbered_rows
from .boundary_faces import (
    BoundaryFaces,
    face_area_vector,
    face_centre,
    patch_of_faces,
)
from .surface import merge_distance, share_edges
from .surface_search import (
    PatchSurface,
    PatchTriangles,
    WalkMemory,
    nearest_in_patch,
    nearest_patch_corner,
    nearest_patch_edge,
    walk_memory,
)
from .surface_smoothing import (
    SurfaceSmoother,
    face_shapes,
    inverted_points,
    untangle_projected_surface,
)

_SMALLEST = np.finfo(np.float64).tiny
# Doublings of the search box that find a patch, and those that find the surface.
_PATCH_DOUBLINGS = 5
_SURFACE_DOUBLINGS = 100
_SMOOTHING_PASSES = 5


def project_to_surface(mesh_data: MeshData, surface: PatchSurface) -> None:
    """Move the boundary vertices of the octree mesh to the nearest surface points."""
    points = mesh_data["vertex_position"]
    boundary = BoundaryFaces.of(mesh_data)
    ids = boundary.points
    points[ids] = surface.index.nearest_triangles(points[ids])[0]
    mesh_data["mesh_generation"]["surface_projection"] = {
        "points": len(ids),
        "untangling": untangle_projected_surface(points, boundary, surface.index),
    }


# Vertices on their patches
@njit(cache=True)
def _mean_on_patches(
    point: Vector, patches: np.ndarray, surface: PatchTriangles, memory: WalkMemory
) -> Vector:
    """Return the mean of the points on each of ``patches`` that are nearest to a point."""
    total = (0.0, 0.0, 0.0)
    for patch in patches:
        total = plus(total, nearest_in_patch(point, patch, _PATCH_DOUBLINGS, surface, memory)[0])
    return total[0] / len(patches), total[1] / len(patches), total[2] / len(patches)


@njit(cache=True)
def _map_line_points(
    points: np.ndarray,
    ids: np.ndarray,
    patch_starts: np.ndarray,
    point_patches: np.ndarray,
    boundary: BoundaryFaces,
    surface: PatchTriangles,
) -> np.ndarray:
    """Return the positions of vertices between patches on the edges and corners of the patches.

    The patches of a vertex are ``point_patches`` from entry ``patch_starts`` on.
    Averaging the nearest points of all of them gives a first position. The
    nearest edge of two patches, or corner of more, replaces it unless that is
    1.2 times farther away in squared distance. An edge point stays within
    twice the largest distance from the vertex to the centres of its faces.
    """
    memory = walk_memory(surface)
    mapped = np.empty((len(ids), 3))
    for i in range(len(ids)):
        point = row(points, ids[i])
        patches = point_patches[patch_starts[ids[i]] : patch_starts[ids[i] + 1]]
        limit = 0.0
        for entry in boundary.point_entries[
            boundary.point_starts[ids[i]] : boundary.point_starts[ids[i] + 1]
        ]:
            face = boundary.face[entry]
            nodes = boundary.nodes[boundary.offsets[face] : boundary.offsets[face + 1]]
            gap = minus(face_centre(points, nodes), point)
            limit = max(limit, 4.0 * dot(gap, gap))
        average = point
        for _ in range(20):
            mean = _mean_on_patches(average, patches, surface, memory)
            step = minus(mean, average)
            if dot(step, step) < 1.0e-8 * limit:
                break
            average = mean
        gap = minus(average, point)
        average_squared = dot(gap, gap)

        is_edge = len(patches) == 2
        if is_edge:
            target, squared = nearest_patch_edge(point, patches, surface, memory)
        else:
            target, squared = nearest_patch_corner(point, patches, limit, surface)
        if squared > 1.2 * average_squared:
            target, squared = average, average_squared
        if is_edge and squared > limit:
            target = along(point, minus(target, point), np.sqrt(limit / squared))
        mapped[i, 0], mapped[i, 1], mapped[i, 2] = target
    return mapped


def map_to_patches(
    points: np.ndarray,
    boundary: BoundaryFaces,
    patch: np.ndarray,
    surface: PatchSurface,
    selected: np.ndarray | None = None,
) -> None:
    """Move the boundary vertices onto the patches of the faces around them.

    Parameters
    ----------
    points : numpy.ndarray
        Vertices of the mesh in m, changed in place.
    boundary : BoundaryFaces
        Topology of the boundary faces.
    patch : numpy.ndarray
        Patch number of each boundary face.
    surface : PatchSurface
        Patches of the box and the bodies.
    selected : numpy.ndarray, optional
        Mask of the vertices to move; all by default.
    """
    starts, patches = boundary.patches_at_points(patch)
    n_patches = np.diff(starts)
    if selected is not None:
        n_patches[~selected] = 0
    inside = np.flatnonzero(n_patches == 1)
    own_patch = patches[starts[inside]]
    for number in np.unique(own_patch).tolist():
        ids = inside[own_patch == number]
        points[ids] = surface.nearest(points[ids], number, _PATCH_DOUBLINGS)
    ids = np.flatnonzero(n_patches > 1)
    points[ids] = _map_line_points(points, ids, starts, patches, boundary, surface.search)


def _smooth_on_patches(
    points: np.ndarray,
    boundary: BoundaryFaces,
    patch: np.ndarray,
    surface: PatchSurface,
    smoother: SurfaceSmoother,
    selected: np.ndarray,
    is_mapped: bool,
) -> None:
    """Smooth vertices along the lines between patches, then vertices inside patches."""
    n_patches = np.diff(boundary.patches_at_points(patch)[0])
    on_line = selected & (n_patches == 2)
    _, line_points, neighbours = boundary.patch_lines(patch)
    is_smoothed = on_line[line_points]
    points[line_points[is_smoothed]] = points[neighbours[is_smoothed]].mean(axis=1)
    if is_mapped:
        map_to_patches(points, boundary, patch, surface, on_line)
    inside = np.flatnonzero(selected & (n_patches == 1))
    smoother.smooth(inside)
    if is_mapped:
        points[inside] = surface.nearest(points[inside], max_doublings=_SURFACE_DOUBLINGS)


@njit(cache=True)
def _mean_face_centres(points: np.ndarray, ids: np.ndarray, boundary: BoundaryFaces) -> np.ndarray:
    """Return the mean of the centres of the faces around each of some vertices."""
    means = np.zeros((len(ids), 3))
    for i in range(len(ids)):
        first, last = boundary.point_starts[ids[i]], boundary.point_starts[ids[i] + 1]
        for entry in boundary.point_entries[first:last]:
            face = boundary.face[entry]
            nodes = boundary.nodes[boundary.offsets[face] : boundary.offsets[face + 1]]
            centre = face_centre(points, nodes)
            for axis in range(3):
                means[i, axis] += centre[axis]
        means[i] /= last - first
    return means


def _untangle(
    points: np.ndarray,
    boundary: BoundaryFaces,
    patch: np.ndarray,
    surface: PatchSurface,
    inverted: np.ndarray,
    n_layers: int,
) -> list[int]:
    """Move vertices until no boundary face is inverted; return the inverted vertices per pass.

    Up to ten rounds smooth the ``inverted`` vertices and ``n_layers`` around
    them. A round ends when the count stops falling; it goes back to the best
    positions, from which the vertices move to the mean of their face centres.
    The last rounds leave the vertices off the surface.
    """
    smoother = SurfaceSmoother(points, boundary)
    ids = boundary.points
    active = inverted
    fewest, best = len(ids), points[ids].copy()
    is_mapped = True
    counts: list[int] = []
    for round_number in range(10):
        n_passes = 0
        for _ in range(20):
            inverted = inverted_points(points, boundary, patch, active)
            counts.append(int(np.count_nonzero(inverted)))
            if counts[-1] == 0:
                return counts
            active = boundary.with_neighbours(inverted, n_layers)
            if counts[-1] < fewest:
                fewest, best = counts[-1], points[ids].copy()
                n_passes = 0
            n_passes += 1
            is_best = fewest in counts[-min(2, n_passes) :]
            if not is_best or n_passes > 2:
                break
            _smooth_on_patches(points, boundary, patch, surface, smoother, active, is_mapped)
        points[ids] = best
        moved = np.flatnonzero(active)
        points[moved] = _mean_face_centres(points, moved, boundary)
        if is_mapped:
            points[moved] = surface.nearest(points[moved], max_doublings=_SURFACE_DOUBLINGS)
        is_mapped = is_mapped and round_number <= 5
    return counts


# Patch of each face
@njit(cache=True)
def _patches_by_normal(
    points: np.ndarray, boundary: BoundaryFaces, patch: np.ndarray, surface: PatchTriangles
) -> np.ndarray:
    """Return the patch of each face after one comparison with the patches of its neighbours.

    A face between several patches takes the one that is near its centre and
    parallel to it: the largest cosine divided by the distance.
    """
    memory = walk_memory(surface)
    updated = patch.copy()
    candidates = np.empty(64, dtype=np.int64)
    distances, cosines = np.empty(64), np.empty(64)
    for face in range(len(patch)):
        n_candidates = 0
        first, last = boundary.offsets[face], boundary.offsets[face + 1]
        for edge in boundary.edge[first:last]:
            for other in boundary.edge_faces[
                boundary.edge_starts[edge] : boundary.edge_starts[edge + 1]
            ]:
                if other != face and patch[other] not in candidates[:n_candidates]:
                    candidates[n_candidates] = patch[other]
                    n_candidates += 1
        if n_candidates < 2:
            continue
        nodes = boundary.nodes[first:last]
        centre = face_centre(points, nodes)
        normal = face_area_vector(points, nodes, centre)
        area = max(np.sqrt(dot(normal, normal)), _SMALLEST)
        normal = normal[0] / area, normal[1] / area, normal[2] / area
        for i in range(n_candidates):
            _, squared, triangle = nearest_in_patch(
                centre, candidates[i], _PATCH_DOUBLINGS, surface, memory
            )
            corners = surface.triangles[triangle]
            a, b, c = row(corners, 0), row(corners, 1), row(corners, 2)
            across = cross(minus(b, a), minus(c, a))
            area = max(np.sqrt(dot(across, across)), _SMALLEST)
            across = across[0] / area, across[1] / area, across[2] / area
            distances[i], cosines[i] = np.sqrt(squared), abs(dot(across, normal))
        # The largest distance keeps the weights finite; when it is zero, all are zero.
        distance, cosine = distances[:n_candidates], cosines[:n_candidates]
        weight = distance.max() / np.maximum(distance, np.sqrt(_SMALLEST)) * cosine
        updated[face] = candidates[np.argmax(weight)]
    return updated


def _faces_across(boundary: BoundaryFaces) -> np.ndarray:
    """Return the other face at the edge of each entry, -1 unless exactly two faces share it."""
    starts, n_faces = boundary.edge_starts[:-1], np.diff(boundary.edge_starts)
    both = np.add.reduceat(boundary.edge_faces, starts)[boundary.edge]
    return np.where(n_faces[boundary.edge] == 2, both - boundary.face, -1)


def _is_one_chain(selected: Sequence[bool]) -> bool:
    """Whether the selected entries of a cyclic list follow one another without a gap."""
    return sum(selected[i] and not selected[i - 1] for i in range(len(selected))) <= 1


def _most_common_patch(around: list[int], current: int) -> tuple[int, int]:
    """Return the patch of most entries and their number.

    Of equally many, ``current`` wins, then the lowest number.
    """
    counts = {patch: around.count(patch) for patch in sorted(set(around))}
    best = max(counts, key=lambda patch: (counts[patch], patch == current))
    return best, counts[best]


def _nearest_on_segments(points: np.ndarray, segments: np.ndarray) -> np.ndarray:
    """Return the nearest point of a set of segments, shape ``(n, 2, 3)``, to each point."""
    start, direction = segments[:, 0], segments[:, 1] - segments[:, 0]
    length_squared = np.maximum(np.einsum("ij,ij->i", direction, direction), 1.0e-300)
    fraction = np.einsum("kij,ij->ki", points[:, np.newaxis] - start, direction) / length_squared
    candidates = start + np.clip(fraction, 0.0, 1.0)[..., np.newaxis] * direction
    gap = np.linalg.norm(candidates - points[:, np.newaxis], axis=2)
    return candidates[np.arange(len(points)), np.argmin(gap, axis=1)]


def _polygon_area(corners: np.ndarray) -> float:
    """Return the length of the area vector of a polygon in m2."""
    relative = corners - corners.mean(axis=0)
    return 0.5 * float(
        np.linalg.norm(np.cross(relative, np.roll(relative, -1, axis=0)).sum(axis=0))
    )


class _RegionEdges:
    """Sharp edges between the smooth regions of one body.

    ``groups`` holds the names of the regions of each body.
    """

    def __init__(self, surface: PatchSurface, groups: Sequence[Sequence[str]]) -> None:
        body = np.full(len(surface.names), -1)
        for number, names in enumerate(groups):
            if len(names) > 1:
                body[[surface.names.index(name) for name in names]] = number
        is_region = body[surface.patch] >= 0
        self.exist = bool(is_region.any())
        if self.exist:
            triangles = surface.index.triangles[is_region]
            shared = share_edges(triangles, merge_distance(triangles))
            sides = np.sort(surface.patch[is_region][shared.pairs], axis=1)
            first, second = sides.T
            is_between = (first != second) & (body[first] == body[second])
            self._sides = sides[is_between]
            self._segments = shared.points[shared.edges[is_between]]

    def flatten(self, corners: np.ndarray, first: int, second: int) -> bool:
        """Whether mapping a face onto the edges between two regions halves its area.

        A face that spans a region narrower than itself touches two separate
        edges and keeps its area.
        """
        is_pair = np.all(self._sides == sorted((first, second)), axis=1)
        if not is_pair.any():
            return False
        mapped = _nearest_on_segments(corners, self._segments[is_pair])
        return _polygon_area(mapped) < 0.5 * _polygon_area(corners)


def _patches_by_topology(
    points: np.ndarray,
    boundary: BoundaryFaces,
    patch: np.ndarray,
    surface: PatchSurface,
    groups: Sequence[Sequence[str]],
) -> np.ndarray:
    """Return the patch of each face without notches in the lines between regions of a body.

    A face that borders several patches moves to the patch across most of its
    edges, when these edges follow one another and mapping would flatten it onto
    the sharp edge between the two regions. A face whose vertices are all
    nearest to its own patch stays.
    """
    edges = _RegionEdges(surface, groups)
    if not edges.exist:
        return patch
    ids = boundary.points
    nearest_patch = np.full(len(points), -1)
    nearest_patch[ids] = surface.patch[surface.index.nearest_triangles(points[ids])[2]]
    across = _faces_across(boundary)
    first = boundary.offsets[:-1]
    has_all = np.minimum.reduceat(across, first) >= 0
    is_home = np.logical_and.reduceat(nearest_patch[boundary.nodes] == patch[boundary.face], first)

    def entries(face: int) -> slice:
        return slice(boundary.offsets[face], boundary.offsets[face + 1])

    def flattens(face: int, old: int, new: int) -> bool:
        return edges.flatten(points[boundary.nodes[entries(face)]], old, new)

    for _ in range(4):
        around = np.where(across >= 0, patch[across], patch[boundary.face])
        is_mixed = np.minimum.reduceat(around, first) < np.maximum.reduceat(around, first)
        updated = patch.copy()
        moved = []
        for face in np.flatnonzero(is_mixed & has_all & ~is_home).tolist():
            patches, old = around[entries(face)].tolist(), int(patch[face])
            new, _ = _most_common_patch(patches, old)
            if (
                new != old
                and _is_one_chain([number == new for number in patches])
                and flattens(face, old, new)
            ):
                updated[face] = new
                moved.append(face)
        if not moved:
            break
        # Faces after the present one count with their old patch, so that two
        # neighbours do not swap into each other's patch.
        for face in moved:
            others = across[entries(face)]
            patches = np.where(others > face, patch[others], updated[others]).tolist()
            old, new = int(patch[face]), int(updated[face])
            best, count = _most_common_patch(patches, new)
            if (
                count >= len(patches) - 1
                and _is_one_chain([number == best for number in patches])
                and (best in (old, new) or flattens(face, old, best))
            ):
                updated[face] = best
        patch = updated
        is_home = np.logical_and.reduceat(
            nearest_patch[boundary.nodes] == patch[boundary.face], first
        )
    return patch


@njit(cache=True)
def _line_energy(
    points: np.ndarray,
    edge: int,
    patches: np.ndarray,
    boundary: BoundaryFaces,
    surface: PatchTriangles,
    memory: WalkMemory,
) -> float:
    """Return how far, in m, mapping an edge onto the line between two patches moves and turns it."""
    moved = 0.0
    mapped = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]
    ends = [row(points, node) for node in boundary.edge_nodes[edge]]
    for i in range(2):
        mapped[i] = ends[i]
        for _ in range(40):
            mean = _mean_on_patches(mapped[i], patches, surface, memory)
            step, distance = minus(mean, mapped[i]), minus(mean, ends[i])
            mapped[i] = mean
            if dot(step, step) < 1.0e-4 * dot(distance, distance):
                break
        distance = minus(mapped[i], ends[i])
        moved += 0.5 * np.sqrt(dot(distance, distance))
    old, new = minus(ends[1], ends[0]), minus(mapped[1], mapped[0])
    length = np.sqrt(dot(old, old))
    cosine = dot(old, new) / max(length * np.sqrt(dot(new, new)), _SMALLEST)
    return moved + length * np.arccos(min(max(cosine, -1.0), 1.0))


@njit(cache=True)
def _patches_by_energy(
    points: np.ndarray,
    boundary: BoundaryFaces,
    patch: np.ndarray,
    inverted: np.ndarray,
    surface: PatchTriangles,
) -> np.ndarray:
    """Return the patch of each face after the faces at ``inverted`` vertices chose the best one.

    A face takes the patch of a neighbour with which mapping its edges onto the
    lines towards the other neighbours costs least.
    """
    memory = walk_memory(surface)
    updated = patch.copy()
    for face in range(len(patch)):
        first, last = boundary.offsets[face], boundary.offsets[face + 1]
        if not np.any(inverted[boundary.nodes[first:last]]):
            continue
        edges = boundary.edge[first:last]
        around = np.full(last - first, patch[face])
        for i in range(last - first):
            for other in boundary.edge_faces[
                boundary.edge_starts[edges[i]] : boundary.edge_starts[edges[i] + 1]
            ]:
                if other != face:
                    around[i] = patch[other]
                    break
        least = np.inf
        for candidate in around:
            energy = 0.0
            for i in range(last - first):
                if around[i] != candidate:
                    patches = np.array([min(candidate, around[i]), max(candidate, around[i])])
                    energy += _line_energy(points, edges[i], patches, boundary, surface, memory)
            if energy < least:
                least = energy
                updated[face] = candidate
    return updated


def _patches_without_inversion(
    points: np.ndarray, boundary: BoundaryFaces, patch: np.ndarray, surface: PatchSurface
) -> np.ndarray:
    """Map the vertices onto the patches, and change the patches of faces that this inverts."""
    active = None
    for _ in range(3):
        map_to_patches(points, boundary, patch, surface, active)
        inverted = inverted_points(points, boundary, patch, active)
        if not inverted.any():
            break
        _untangle(points, boundary, patch, surface, inverted, n_layers=1)
        updated = _patches_by_energy(points, boundary, patch, inverted, surface.search)
        if np.array_equal(updated, patch):
            break
        active, patch = inverted, updated
    return patch


def _sort_faces_by_patch(mesh_data: MeshData, patch: np.ndarray, names: Sequence[str]) -> None:
    """Bring the boundary faces into the order of their patches and list the patches."""
    n_interior = mesh_data["n_interior_faces"]
    order = np.arange(mesh_data["n_faces"])
    order[n_interior:] = n_interior + np.argsort(patch, kind="stable")
    faces = mesh_data["faces"]
    mesh_data["faces"] = (
        faces[order] if isinstance(faces, np.ndarray) else [faces[face] for face in order]
    )
    mesh_data["owners"] = mesh_data["owners"][order]
    mesh_data["_cfmesh_cell_face_order"] = renumbered_rows(
        mesh_data["_cfmesh_cell_face_order"], np.argsort(order)
    )
    counts = np.bincount(patch, minlength=len(names))
    starts = n_interior + np.cumsum(counts) - counts
    mesh_data["boundary"] = [
        {"name": name, "start_face": start, "n_faces": count, "type": "patch"}
        for name, start, count in zip(names, starts.tolist(), counts.tolist(), strict=True)
    ]


def assign_patches(
    mesh_data: MeshData, surface: PatchSurface, groups: Sequence[Sequence[str]] = ()
) -> None:
    """Give each boundary face a patch and sort the faces by patch.

    The nearest triangle of the surface gives the first patch. The directions
    of the faces, the lines between smooth regions of one body and the faces
    that mapping would invert correct it.

    Parameters
    ----------
    mesh_data : MeshData
        Mesh whose boundary vertices lie on the surface, changed in place.
    surface : PatchSurface
        Patches of the box and the bodies.
    groups : sequence of sequence of str
        Names of the smooth regions of each body.
    """
    points = mesh_data["vertex_position"]
    boundary = BoundaryFaces.of(mesh_data)
    centres = face_shapes(points, boundary)[0]
    patch = surface.patch[surface.index.nearest_triangles(centres)[2]]
    for _ in range(5):
        updated = _patches_by_normal(points, boundary, patch, surface.search)
        if np.array_equal(updated, patch):
            break
        patch = updated
    patch = _patches_by_topology(points, boundary, patch, surface, groups)
    patch = _patches_without_inversion(points, boundary, patch, surface)
    _sort_faces_by_patch(mesh_data, patch, surface.names)


class PatchMapper:
    """Keeps the boundary vertices of a mesh on their patches while it is smoothed.

    Parameters
    ----------
    mesh_data : MeshData
        Mesh with the patches of ``surface`` in the same order. Its faces may change later.
    surface : PatchSurface
        Patches of the box and the bodies.
    """

    def __init__(self, mesh_data: MeshData, surface: PatchSurface) -> None:
        if tuple(patch["name"] for patch in mesh_data["boundary"]) != surface.names:
            raise ValueError("The boundary patches of the mesh differ from those of the surface")
        self._mesh_data = mesh_data
        self._surface = surface

    def map_points(self, ids: np.ndarray | None = None) -> None:
        """Move the boundary vertices ``ids``, or all of them, onto their patches."""
        points = self._mesh_data["vertex_position"]
        selected = None
        if ids is not None:
            selected = np.zeros(len(points), dtype=bool)
            selected[ids] = True
        boundary, patch = BoundaryFaces.of(self._mesh_data), patch_of_faces(self._mesh_data)
        map_to_patches(points, boundary, patch, self._surface, selected)

    def smooth(self) -> None:
        """Smooth the lines between the patches, then the patches, and untangle the surface."""
        points = self._mesh_data["vertex_position"]
        boundary, patch = BoundaryFaces.of(self._mesh_data), patch_of_faces(self._mesh_data)
        n_edges, line_points, neighbours = boundary.patch_lines(patch)
        for _ in range(_SMOOTHING_PASSES):
            points[line_points] = points[neighbours].mean(axis=1)
            self.map_points(line_points)
        inside = boundary.points[n_edges[boundary.points] < 2]
        SurfaceSmoother(points, boundary).smooth(inside, _SMOOTHING_PASSES)
        self.untangle()

    def untangle(self) -> None:
        """Move vertices on the patches until no boundary face is inverted."""
        points = self._mesh_data["vertex_position"]
        boundary, patch = BoundaryFaces.of(self._mesh_data), patch_of_faces(self._mesh_data)
        inverted = inverted_points(points, boundary, patch)
        _untangle(points, boundary, patch, self._surface, inverted, n_layers=0)
