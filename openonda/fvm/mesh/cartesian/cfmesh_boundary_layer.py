# SPDX-License-Identifier: GPL-3.0-or-later
"""cfMesh's mandatory all-patch wrapper-layer topology.

``cartesianMeshGenerator::generateBoundaryLayers`` invokes
``boundaryLayers::addLayerForAllPatches`` even without user layer controls.
The operation is topological: it creates one cell per boundary face, one cell
per edge between distinct patch keys, and one cell at every three-patch
corner.  Boundary vertices are expanded into the subset lattice of their
incident patch-normal displacements.  This module reproduces that serial
patch-wise construction; it does not substitute vertex smoothing for cells.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from itertools import combinations

import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..data import BoundaryPatchData, MeshData
from ..topology import face_vertex_keys, last_key_matches, pack_face_nodes, renumbered_rows
from .boundary_faces import BoundaryFaces, face_normal
from .surface_smoothing import inverted_points

_VSMALL = 1.0e-300


def _dot(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the scalar product of the rows of an array with a vector."""
    return first[..., 0] * second[0] + first[..., 1] * second[1] + first[..., 2] * second[2]


def _mag_squared(value: np.ndarray) -> float:
    """Return the squared length of a vector."""
    return float(_dot(value, value))


@njit(cache=True, fastmath=False)
def _core_cell_references(
    points: np.ndarray,
    vertices: np.ndarray,
    offsets: np.ndarray,
    owners: np.ndarray,
    neighbours: np.ndarray,
    n_cells: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate source-face means in the original face traversal order."""
    references = np.zeros((n_cells, 3), dtype=np.float64)
    counts = np.zeros(n_cells, dtype=np.int32)
    for face in range(len(owners)):
        first, stop = offsets[face], offsets[face + 1]
        centre = np.zeros(3, dtype=np.float64)
        for entry in range(first, stop):
            centre += points[vertices[entry]]
        centre /= stop - first
        references[owners[face]] += centre
        counts[owners[face]] += 1
        if face < len(neighbours):
            references[neighbours[face]] += centre
            counts[neighbours[face]] += 1
    return references, counts


def _distance_to_line(point: np.ndarray, first: np.ndarray, second: np.ndarray) -> float:
    """cfMesh's non-clamped distanceOfPointFromTheEdge helper."""
    edge = second - first
    length = float(np.sqrt(_mag_squared(edge)))
    if length < 1.0e-150:
        nearest = first
    else:
        nearest = first + (edge / (length * length)) * float(_dot(edge, point - first))
    return float(np.sqrt(_mag_squared(nearest - point)))


def _normalised(vector: np.ndarray, *, context: str) -> np.ndarray:
    magnitude = float(np.sqrt(_mag_squared(vector)))
    if magnitude <= _VSMALL:
        raise ValueError(f"cfMesh wrapper has a zero normal at {context}")
    return vector / magnitude


def _proper_subsets(values: tuple[int, ...]) -> Iterable[frozenset[int]]:
    for size in range(len(values)):
        for subset in combinations(values, size):
            yield frozenset(subset)


def _signed_tetrahedron_volume(
    first: np.ndarray,
    second: np.ndarray,
    third: np.ndarray,
    fourth: np.ndarray,
) -> float:
    return float(np.dot(np.cross(second - first, third - first), fourth - first) / 6.0)


def _shared_edge_is_concave(
    points: np.ndarray, first_face: np.ndarray, second_face: np.ndarray
) -> bool:
    """Match cfMesh's shared-edge convexity and 135-degree tests."""
    angles: list[float] = []
    second_positions = {int(point): position for position, point in enumerate(second_face)}
    for first_position, point_value in enumerate(first_face):
        point_id = int(point_value)
        second_position = second_positions.get(point_id)
        if second_position is None:
            continue
        own = (
            point_id,
            int(first_face[(first_position + 1) % len(first_face)]),
            int(first_face[(first_position - 1) % len(first_face)]),
        )
        neighbour = (
            point_id,
            int(second_face[(second_position + 1) % len(second_face)]),
            int(second_face[(second_position - 1) % len(second_face)]),
        )
        unique_own = next((point for point in own if point not in neighbour), None)
        if unique_own is None:
            continue
        volume = _signed_tetrahedron_volume(
            points[neighbour[0]],
            points[neighbour[1]],
            points[neighbour[2]],
            points[unique_own],
        )
        own_normal = np.cross(
            points[own[1]] - points[own[0]],
            points[own[2]] - points[own[0]],
        )
        neighbour_normal = np.cross(
            points[neighbour[1]] - points[neighbour[0]],
            points[neighbour[2]] - points[neighbour[0]],
        )
        own_normal = _normalised(own_normal, context="shared-edge own face")
        neighbour_normal = _normalised(neighbour_normal, context="shared-edge neighbour face")
        dot = float(np.clip(np.dot(own_normal, neighbour_normal), -1.0, 1.0))
        if volume > -_VSMALL:
            return True
        angles.append(float(np.arccos(-dot)))
    if not angles:
        raise ValueError("cfMesh wrapper found boundary faces without a shared edge")
    return float(np.mean(angles)) > 0.75 * np.pi


def _cfmesh_patch_keys(
    mesh_data: MeshData,
    points: np.ndarray,
    faces: list[np.ndarray],
    face_patch: dict[int, int],
    point_patches: dict[int, set[int]],
    edge_faces: dict[tuple[int, int], list[int]],
    patch_groups: Sequence[Sequence[str]] = (),
) -> tuple[dict[int, int], list[tuple[int, int]]]:
    """Build cfMesh's transitive patch groups for concave junctions and ``patch_groups``."""
    patch_count = len(mesh_data["boundary"])
    parent = list(range(patch_count))

    def find(patch_id: int) -> int:
        while parent[patch_id] != patch_id:
            parent[patch_id] = parent[parent[patch_id]]
            patch_id = parent[patch_id]
        return patch_id

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root == second_root:
            return
        parent[max(first_root, second_root)] = min(first_root, second_root)

    patch_ids = {
        str(patch["name"]): patch_id for patch_id, patch in enumerate(mesh_data["boundary"])
    }
    group_of: dict[int, int] = {}
    for group_index, group in enumerate(patch_groups):
        for name in group:
            group_of[patch_ids[name]] = group_index
        for name in group[1:]:
            union(patch_ids[group[0]], patch_ids[name])

    # A corner carrying more than three raw patches is handled as one group.
    for raw_patches in point_patches.values():
        if len(raw_patches) <= 3:
            continue
        first = min(raw_patches)
        for other in raw_patches:
            union(first, other)

    face_patch_ids = [
        face_patch[face_id] for face_id in range(int(mesh_data["n_interior_faces"]), len(faces))
    ]
    inverted = inverted_points(points, BoundaryFaces.of(mesh_data), np.asarray(face_patch_ids))
    concave_pairs: set[tuple[int, int]] = set()
    for edge, attached in edge_faces.items():
        if len(attached) != 2 or inverted[list(edge)].any():
            continue
        patch_i = face_patch[attached[0]]
        patch_j = face_patch[attached[1]]
        if patch_i == patch_j:
            continue
        # Patches of one group form one wall, as one patch would: no junction between them
        if patch_i in group_of and group_of.get(patch_j) == group_of[patch_i]:
            continue
        pair = (min(patch_i, patch_j), max(patch_i, patch_j))
        if _shared_edge_is_concave(points, faces[attached[0]], faces[attached[1]]):
            concave_pairs.add(pair)
            union(*pair)

    roots = {patch_id: find(patch_id) for patch_id in range(patch_count)}
    root_keys = {root: key for key, root in enumerate(sorted(set(roots.values())))}
    return (
        {patch_id: root_keys[root] for patch_id, root in roots.items()},
        sorted(concave_pairs),
    )


def _ordered_point_patch_ids(
    point_id: int,
    point_face_ids: list[int],
    faces: list[np.ndarray],
    face_patch: dict[int, int],
) -> tuple[int, ...]:
    """Reproduce cfMesh's cyclic face walk around a boundary corner."""
    ordered_faces = point_face_ids.copy()
    for index in range(len(ordered_faces) - 1):
        face = faces[ordered_faces[index]]
        position = int(np.flatnonzero(face == point_id)[0])
        edge = {
            point_id,
            int(face[(position + 1) % len(face)]),
        }
        for candidate in range(index + 1, len(ordered_faces)):
            if edge.issubset(set(map(int, faces[ordered_faces[candidate]]))):
                ordered_faces[index + 1], ordered_faces[candidate] = (
                    ordered_faces[candidate],
                    ordered_faces[index + 1],
                )
                break
    patch_ids: list[int] = []
    for face_id in ordered_faces:
        patch_id = face_patch[face_id]
        if patch_id not in patch_ids:
            patch_ids.append(patch_id)
    return tuple(patch_ids)


def _wrapper_point_states(source_points, point_patches, point_keys, penetration, displaced_points):
    """Return the wrapper points and the label of each subset state of every boundary point."""
    all_points = [point.copy() for point in source_points]
    state_id: dict[tuple[int, frozenset[int]], int] = {}
    for point_id in sorted(point_patches):
        keys = tuple(sorted(point_keys[point_id]))
        full = frozenset(keys)
        base = source_points[point_id]
        full_position = base.copy()
        for key in keys:
            full_position += penetration[(point_id, key)]
        all_points[point_id] = (
            displaced_points[(point_id, keys[0])] if len(keys) == 1 else full_position
        )
        state_id[(point_id, full)] = point_id
        for subset in _proper_subsets(keys):
            coordinate = base.copy()
            for key in keys:
                if key in subset:
                    coordinate += penetration[(point_id, key)]
            if len(subset) == 1:
                coordinate = displaced_points[(point_id, next(iter(subset)))]
            state_id[(point_id, subset)] = len(all_points)
            all_points.append(coordinate)
    points = np.ascontiguousarray(all_points, dtype=np.float64)
    return state_id, points


def _wrapper_displacements(
    source_points,
    source_faces,
    n_internal,
    point_patches,
    point_keys,
    patch_key,
    point_faces,
    point_neighbours,
    face_patch,
):
    """Return the displaced position and the displacement of each boundary point for each patch key."""
    face_normals: dict[int, np.ndarray] = {
        face_id: np.asarray(face_normal(source_points, source_faces[face_id]))
        for face_id in range(n_internal, len(source_faces))
    }
    penetration: dict[tuple[int, int], np.ndarray] = {}
    displaced_points: dict[tuple[int, int], np.ndarray] = {}
    for point_id in sorted(point_patches):
        keys = tuple(sorted(point_keys[point_id]))
        raw_patches = point_patches[point_id]
        point = source_points[point_id]
        for key in keys:
            group_patches = {patch_id for patch_id in raw_patches if patch_key[patch_id] == key}
            other_patches = tuple(sorted(raw_patches - group_patches))
            if not other_patches:
                normal = sum(
                    (face_normals[face_id] for face_id in point_faces[point_id]),
                    np.zeros(3, dtype=np.float64),
                )
                normal = _normalised(normal, context=f"point {point_id}, key {key}")
                distance = 0.5 * min(
                    float(np.sqrt(_mag_squared(source_points[neighbour] - point)))
                    for neighbour in point_neighbours[point_id]
                )
            elif len(other_patches) == 1:
                normal = sum(
                    (
                        face_normals[face_id]
                        for face_id in point_faces[point_id]
                        if patch_key[face_patch[face_id]] == key
                    ),
                    np.zeros(3, dtype=np.float64),
                )
                other_normal = sum(
                    (
                        face_normals[face_id]
                        for face_id in point_faces[point_id]
                        if face_patch[face_id] in other_patches
                    ),
                    np.zeros(3, dtype=np.float64),
                )
                other_normal = _normalised(other_normal, context=f"point {point_id}, other patch")
                normal -= float(_dot(normal, other_normal)) * other_normal
                normal = _normalised(normal, context=f"edge point {point_id}, key {key}")
                candidates = [
                    0.5 * abs(float(_dot(source_points[neighbour] - point, normal)))
                    for neighbour in point_neighbours[point_id]
                    if key not in point_keys[neighbour]
                ]
                if not candidates:
                    # A clipped surface meeting a domain span can have a
                    # point whose complete one-ring is already in the same
                    # patch key.  The native closed-surface path normally
                    # supplies an off-patch neighbour here; retain the
                    # geometric normal and use the local projected edge
                    # scale for this explicit span-intersection case.
                    candidates = [
                        0.5 * abs(float(_dot(source_points[neighbour] - point, normal)))
                        for neighbour in point_neighbours[point_id]
                    ]
                    if not candidates or max(candidates) <= _VSMALL:
                        candidates = [
                            0.5 * float(np.sqrt(_mag_squared(source_points[neighbour] - point)))
                            for neighbour in point_neighbours[point_id]
                        ]
                distance = min(candidates)
            else:
                other_vertex = next(
                    (
                        neighbour
                        for neighbour in point_neighbours[point_id]
                        if set(other_patches).issubset(point_patches[neighbour])
                    ),
                    None,
                )
                if other_vertex is None:
                    raise ValueError(
                        f"cfMesh wrapper cannot find a corner edge for point {point_id}"
                    )
                direction = point - source_points[other_vertex]
                distance = 0.5 * float(np.sqrt(_mag_squared(direction))) + _VSMALL
                normal = direction / (2.0 * distance)
            if other_patches:
                for face_id in point_faces[point_id]:
                    if face_patch[face_id] not in other_patches:
                        continue
                    face = source_faces[face_id]
                    position = int(np.flatnonzero(face == point_id)[0])
                    limit = _distance_to_line(
                        point,
                        source_points[int(face[(position - 1) % len(face)])],
                        source_points[int(face[(position + 1) % len(face)])],
                    )
                    if limit < distance:
                        distance = 0.9 * limit
            displaced = point - max(distance, _VSMALL) * normal
            displaced_points[(point_id, key)] = displaced
            penetration[(point_id, key)] = displaced - point
    return penetration, displaced_points


def _boundary_topology(patches, source_faces):
    """Return the patch of each boundary face and the faces, patches, neighbours and edges of each boundary point."""
    face_patch: dict[int, int] = {}
    point_faces: dict[int, list[int]] = defaultdict(list)
    point_patches: dict[int, set[int]] = defaultdict(set)
    point_neighbours: dict[int, set[int]] = defaultdict(set)
    edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for patch_id, patch in enumerate(patches):
        start = int(patch["start_face"])
        stop = start + int(patch["n_faces"])
        for face_id in range(start, stop):
            face_patch[face_id] = patch_id
            face = source_faces[face_id]
            for position, point_value in enumerate(face):
                point_id = int(point_value)
                previous = int(face[(position - 1) % len(face)])
                following = int(face[(position + 1) % len(face)])
                point_faces[point_id].append(face_id)
                point_patches[point_id].add(patch_id)
                point_neighbours[point_id].update((previous, following))
                edge = (min(point_id, following), max(point_id, following))
                if face_id not in edge_faces[edge]:
                    edge_faces[edge].append(face_id)
    return face_patch, point_faces, point_patches, point_neighbours, edge_faces


def _wrapper_cell_references(
    source_faces, points, source_owners, source_neighbours, n_core_cells, new_cells
):
    """Return one geometric reference point per core and wrapper cell."""
    source_vertices, source_offsets = pack_face_nodes(source_faces)
    cell_references, reference_counts = _core_cell_references(
        points,
        source_vertices,
        source_offsets,
        source_owners,
        source_neighbours,
        n_core_cells + len(new_cells),
    )
    for local_cell, entries in enumerate(new_cells):
        unique_points = np.unique(np.concatenate([entry[0] for entry in entries]))
        cell_id = n_core_cells + local_cell
        cell_references[cell_id] = points[unique_points].mean(axis=0)
        reference_counts[cell_id] = 1
    if np.any(reference_counts == 0):
        raise ValueError("cfMesh wrapper encountered a cell without a geometric reference")
    cell_references /= reference_counts[:, None]
    return cell_references


def _wrapper_cell_face_order(
    new_cells,
    interface_cells,
    source_faces,
    combined_faces,
    mesh_data,
    n_core_cells,
    source_owners,
    n_internal,
    source_neighbours,
    internal_faces,
):
    """Return cfMesh's per-cell face order in combined face ids."""
    new_cell_faces: list[np.ndarray] = []
    for local_cell, entries in enumerate(new_cells):
        if local_cell < len(interface_cells):
            new_cell_faces.append(source_faces[interface_cells[local_cell][0]])
        new_cell_faces.extend(face for face, _boundary_patch in entries)
    width = max(
        max(map(len, combined_faces), default=0),
        max(map(len, source_faces), default=0),
        max(map(len, new_cell_faces), default=0),
    )
    combined_keys = face_vertex_keys(combined_faces, width)

    def combined_ids(faces: list[np.ndarray]) -> np.ndarray:
        ids, matched = last_key_matches(combined_keys, face_vertex_keys(faces, width))
        if not np.all(matched):
            raise KeyError("A cfMesh wrapper cell face is missing from the combined faces")
        return ids

    source_order = mesh_data.get("_cfmesh_cell_face_order")
    if source_order is None:
        source_order = [[] for _cell in range(n_core_cells)]
        for face_id, owner_value in enumerate(source_owners):
            source_order[int(owner_value)].append(face_id)
            if face_id < n_internal:
                source_order[int(source_neighbours[face_id])].append(face_id)
    cfmesh_cell_face_order = renumbered_rows(source_order, combined_ids(source_faces))
    new_ids = combined_ids(new_cell_faces).tolist() if new_cell_faces else []
    position = 0
    for local_cell, entries in enumerate(new_cells):
        first = position
        position += int(local_cell < len(interface_cells))
        entry_ids = new_ids[position : position + len(entries)]
        position += len(entries)
        cfmesh_cell_face_order.append(
            [face_id for face_id in new_ids[first:position] if face_id < len(internal_faces)]
        )
        # Native replaceBoundary appends these in the new-boundary input
        # order (cell construction order), not the later patch-grouped order.
        cfmesh_cell_face_order[-1].extend(
            face_id
            for face_id, (_face, boundary_patch) in zip(entry_ids, entries, strict=True)
            if boundary_patch is not None
        )
    return cfmesh_cell_face_order


class _WrapperCells:
    """The cells of a wrapper layer under construction, one list of face records each.

    A face record is (face vertices, output boundary patch or None); faces marked
    None pair with another newly created cell face.
    """

    def __init__(
        self,
        state_id: dict[tuple[int, frozenset[int]], int],
        point_keys: dict[int, frozenset[int]],
        source_owners: np.ndarray,
        n_core_cells: int,
        n_patches: int,
    ) -> None:
        self.state_id = state_id
        self.point_keys = point_keys
        self.source_owners = source_owners
        self.n_core_cells = n_core_cells
        self.new_cells: list[list[tuple[np.ndarray, int | None]]] = []
        self.interface_cells: list[tuple[int, int]] = []
        self.source_cell_for_new: list[int] = []
        self.layer_outer_signatures: set[tuple[int, ...]] = set()
        # Preserve cfMesh's point-column correspondence.  The boundary face and
        # its core interface are created from the same ordered source face, so
        # every outer wall point has an unambiguous inner partner for that patch.
        self.boundary_column_inner: list[dict[int, int]] = [{} for _patch in range(n_patches)]

    def state(self, point_id: int, retained: Iterable[int]) -> int:
        """Return the output point of ``point_id`` displaced by the ``retained`` patch keys."""
        return self.state_id[(point_id, frozenset(retained))]

    def add_face_columns(
        self,
        source_faces: list[np.ndarray],
        n_internal: int,
        face_patch: list[int],
        patch_key: list[int],
    ) -> None:
        """Add one prism column above every boundary face."""
        for face_id in range(n_internal, len(source_faces)):
            face = source_faces[face_id]
            patch_id = face_patch[face_id]
            key = patch_key[patch_id]
            cell_id = self.n_core_cells + len(self.new_cells)
            self.interface_cells.append((face_id, cell_id))
            full_states = [self.state(int(point), self.point_keys[int(point)]) for point in face]
            outer_states = [
                self.state(int(point), self.point_keys[int(point)] - {key}) for point in face
            ]
            for outer_state, full_state in zip(outer_states, full_states, strict=True):
                previous = self.boundary_column_inner[patch_id].setdefault(outer_state, full_state)
                if previous != full_state:
                    raise ValueError(
                        "cfMesh wrapper produced an inconsistent boundary-column point mapping"
                    )
            entries: list[tuple[np.ndarray, int | None]] = [
                (np.asarray(outer_states, dtype=np.int32), patch_id)
            ]
            self.layer_outer_signatures.add(tuple(sorted(outer_states)))
            for position in range(len(face)):
                following = (position + 1) % len(face)
                entries.append(
                    (
                        np.asarray(
                            (
                                full_states[position],
                                full_states[following],
                                outer_states[following],
                                outer_states[position],
                            ),
                            dtype=np.int32,
                        ),
                        None,
                    )
                )
            self.new_cells.append(entries)
            self.source_cell_for_new.append(int(self.source_owners[face_id]))

    def add_edge_cells(
        self,
        source_faces: list[np.ndarray],
        edge_faces: dict[tuple[int, int], list[int]],
        face_patch: list[int],
        patch_key: list[int],
    ) -> int:
        """Add one cell along every feature edge between two patch keys; return their count."""
        feature_edges = 0
        for (start_point, end_point), attached_faces in sorted(edge_faces.items()):
            # meshSurfaceEngine creates lexicographically ordered endpoint pairs
            # and puts the face owning that directed edge first.
            first_face, second_face = attached_faces
            second = source_faces[second_face]
            position = int(np.flatnonzero(second == start_point)[0])
            if int(second[(position + 1) % len(second)]) == end_point:
                attached_faces = [second_face, first_face]
            patch_i = face_patch[attached_faces[0]]
            patch_j = face_patch[attached_faces[1]]
            key_i = patch_key[patch_i]
            key_j = patch_key[patch_j]
            if key_i == key_j:
                continue
            feature_edges += 1

            def edge_states(
                point_id: int, first_patch: int = patch_i, second_patch: int = patch_j
            ) -> tuple[int, int, int, int]:
                keys = self.point_keys[point_id]
                return (
                    self.state(point_id, keys),
                    self.state(point_id, keys - {patch_key[second_patch]}),
                    self.state(point_id, keys - {patch_key[first_patch]}),
                    self.state(
                        point_id,
                        keys - {patch_key[first_patch], patch_key[second_patch]},
                    ),
                )

            sf, p0s, p1s, ns = edge_states(start_point)
            ef, p0e, p1e, ne = edge_states(end_point)
            self.new_cells.append(
                [
                    (np.asarray((ef, sf, p1s, p1e), dtype=np.int32), None),
                    (np.asarray((p0e, ne, ns, p0s), dtype=np.int32), patch_j),
                    (np.asarray((sf, ef, p0e, p0s), dtype=np.int32), None),
                    (np.asarray((p1s, ns, ne, p1e), dtype=np.int32), patch_i),
                    (np.asarray((ef, p1e, ne, p0e), dtype=np.int32), None),
                    (np.asarray((sf, p0s, ns, p1s), dtype=np.int32), None),
                ]
            )
            self.source_cell_for_new.append(int(self.source_owners[attached_faces[0]]))

        return feature_edges

    def add_corner_cells(
        self,
        source_faces: list[np.ndarray],
        point_patches: dict[int, set[int]],
        point_faces: dict[int, list[int]],
        face_patch: list[int],
        patch_key: list[int],
    ) -> int:
        """Add one cell at every point where three patch keys meet; return their count."""
        corner_points = 0
        for point_id in sorted(point_patches):
            patch_ids = _ordered_point_patch_ids(
                point_id, point_faces[point_id], source_faces, face_patch
            )
            keys = tuple(dict.fromkeys(patch_key[patch_id] for patch_id in patch_ids))
            if len(keys) != 3:
                continue
            corner_points += 1
            first_key, second_key, third_key = keys
            full_state = self.state(point_id, keys)
            empty_state = self.state(point_id, ())
            p00 = self.state(point_id, (first_key,))
            p11 = self.state(point_id, (second_key,))
            p22 = self.state(point_id, (third_key,))
            p01 = self.state(point_id, (first_key, second_key))
            p02 = self.state(point_id, (first_key, third_key))
            p12 = self.state(point_id, (second_key, third_key))
            self.new_cells.append(
                [
                    (np.asarray((full_state, p02, p00, p01), dtype=np.int32), None),
                    (np.asarray((p12, p11, empty_state, p22), dtype=np.int32), patch_ids[0]),
                    (np.asarray((full_state, p01, p11, p12), dtype=np.int32), None),
                    (np.asarray((p02, p22, empty_state, p00), dtype=np.int32), patch_ids[1]),
                    (np.asarray((full_state, p12, p22, p02), dtype=np.int32), None),
                    (np.asarray((p01, p00, empty_state, p11), dtype=np.int32), patch_ids[2]),
                ]
            )
            self.source_cell_for_new.append(int(self.source_owners[point_faces[point_id][0]]))
        return corner_points

    def complete_column_mapping(
        self, boundary_faces: list[list[np.ndarray]], patch_key: list[int]
    ) -> None:
        """Map the outer points of the edge and corner cells to their inner partners.

        Edge and corner cells introduce outer states that the face columns do not have.
        Restoring the patch key in the subset lattice completes each patch's mapping and
        checks the lattice topology.
        """
        state_source = {
            output_point: (source_point, retained)
            for (source_point, retained), output_point in self.state_id.items()
        }
        for patch_id, patch_faces in enumerate(boundary_faces):
            key = patch_key[patch_id]
            mapping = self.boundary_column_inner[patch_id]
            for face in patch_faces:
                for outer_value in face:
                    outer = int(outer_value)
                    source_point, retained = state_source[outer]
                    if key in retained:
                        raise ValueError(
                            "cfMesh wrapper boundary point unexpectedly retains its patch key"
                        )
                    inner = self.state(source_point, retained | {key})
                    previous = mapping.setdefault(outer, inner)
                    if previous != inner:
                        raise ValueError(
                            "cfMesh wrapper produced an inconsistent boundary-column point mapping"
                        )


def _wrapper_faces(
    new_cells,
    n_core_cells,
    source_faces,
    points,
    source_owners,
    source_neighbours,
    n_internal,
    interface_cells,
    patches,
    layer_outer_signatures,
):
    """Return the oriented internal faces and the boundary faces of each patch, with owners."""
    records: dict[tuple[int, ...], list[tuple[np.ndarray, int, int | None]]] = defaultdict(list)
    for local_cell, cell_entries in enumerate(new_cells):
        cell_id = n_core_cells + local_cell
        for face, boundary_patch in cell_entries:
            signature = tuple(sorted(map(int, face)))
            records[signature].append((face, cell_id, boundary_patch))

    cell_references = _wrapper_cell_references(
        source_faces, points, source_owners, source_neighbours, n_core_cells, new_cells
    )

    def orient(face: np.ndarray, owner: int, neighbour: int | None = None) -> np.ndarray:
        centre = points[face].mean(axis=0)
        direction = (
            cell_references[neighbour] - cell_references[owner]
            if neighbour is not None
            else centre - cell_references[owner]
        )
        if float(np.dot(face_normal(points, face), direction)) < 0.0:
            return face[::-1].copy()
        return face.copy()

    # Existing core faces already obey OpenFOAM's owner-to-neighbour
    # orientation. Re-estimating that orientation from cell references is
    # unstable for the very small pyramids created during edge extraction.
    internal_faces = source_faces[:n_internal]
    internal_owners = list(map(int, source_owners[:n_internal]))
    internal_neighbours = list(map(int, source_neighbours))
    for face_id, layer_cell in interface_cells:
        internal_faces.append(source_faces[face_id].copy())
        internal_owners.append(int(source_owners[face_id]))
        internal_neighbours.append(layer_cell)
    boundary_faces: list[list[np.ndarray]] = [[] for _patch in patches]
    boundary_owners: list[list[int]] = [[] for _patch in patches]
    for signature, face_records in records.items():
        if len(face_records) == 2:
            first_record, second_record = face_records
            if first_record[2] is not None or second_record[2] is not None:
                raise ValueError(f"cfMesh wrapper boundary face was duplicated: {signature}")
            internal_faces.append(orient(first_record[0], first_record[1], second_record[1]))
            internal_owners.append(first_record[1])
            internal_neighbours.append(second_record[1])
        elif len(face_records) == 1:
            face, owner, boundary_patch = face_records[0]
            if boundary_patch is None:
                raise ValueError(f"cfMesh wrapper has an unmatched internal face: {signature}")
            boundary_faces[boundary_patch].append(
                face.copy() if signature in layer_outer_signatures else orient(face, owner)
            )
            boundary_owners[boundary_patch].append(owner)
        else:
            raise ValueError(f"cfMesh wrapper produced a non-manifold face: {signature}")
    return internal_faces, internal_owners, internal_neighbours, boundary_faces, boundary_owners


def add_cfmesh_wrapper_layer(
    mesh_data: MeshData, *, patch_groups: Sequence[Sequence[str]] = ()
) -> None:
    """Add cfMesh's default patch-wise boundary wrapper in place.

    Patch keys merge transitively at concave multi-patch junctions, matching
    ``boundaryLayers::findPatchesToBeTreatedTogether``, and within each of
    ``patch_groups``, patches that form one wall.
    """
    source_points = np.asarray(mesh_data["vertex_position"], dtype=np.float64)
    source_faces = [np.asarray(face, dtype=np.int32) for face in mesh_data["faces"]]
    source_owners = np.asarray(mesh_data["owners"], dtype=np.int32)
    source_neighbours = np.asarray(mesh_data["neighbours"], dtype=np.int32)
    n_internal = int(mesh_data["n_interior_faces"])
    n_core_cells = int(mesh_data["n_cells"])
    patches = tuple(mesh_data["boundary"])

    face_patch, point_faces, point_patches, point_neighbours, edge_faces = _boundary_topology(
        patches, source_faces
    )

    open_edges = [edge for edge, attached in edge_faces.items() if len(attached) != 2]
    if open_edges:
        raise ValueError(
            f"cfMesh wrapper requires a closed manifold boundary; edge {open_edges[0]}"
        )

    patch_key, concave_patch_pairs = _cfmesh_patch_keys(
        mesh_data,
        source_points,
        source_faces,
        face_patch,
        point_patches,
        edge_faces,
        patch_groups,
    )
    point_keys = {
        point_id: {patch_key[patch_id] for patch_id in raw_patches}
        for point_id, raw_patches in point_patches.items()
    }

    penetration, displaced_points = _wrapper_displacements(
        source_points,
        source_faces,
        n_internal,
        point_patches,
        point_keys,
        patch_key,
        point_faces,
        point_neighbours,
        face_patch,
    )

    # cfMesh stores the fully displaced position at the original point label;
    # every proper subset, including the unchanged surface position, gets a
    # new label. This is the 2^k vertex lattice at k-patch edges and corners.
    state_id, points = _wrapper_point_states(
        source_points, point_patches, point_keys, penetration, displaced_points
    )

    cells_builder = _WrapperCells(state_id, point_keys, source_owners, n_core_cells, len(patches))
    cells_builder.add_face_columns(source_faces, n_internal, face_patch, patch_key)
    feature_edges = cells_builder.add_edge_cells(source_faces, edge_faces, face_patch, patch_key)
    corner_points = cells_builder.add_corner_cells(
        source_faces, point_patches, point_faces, face_patch, patch_key
    )
    new_cells = cells_builder.new_cells
    interface_cells = cells_builder.interface_cells
    source_cell_for_new = cells_builder.source_cell_for_new
    layer_outer_signatures = cells_builder.layer_outer_signatures
    boundary_column_inner = cells_builder.boundary_column_inner

    internal_faces, internal_owners, internal_neighbours, boundary_faces, boundary_owners = (
        _wrapper_faces(
            new_cells,
            n_core_cells,
            source_faces,
            points,
            source_owners,
            source_neighbours,
            n_internal,
            interface_cells,
            patches,
            layer_outer_signatures,
        )
    )

    cells_builder.complete_column_mapping(boundary_faces, patch_key)

    combined_faces = internal_faces.copy()
    combined_owners = internal_owners.copy()
    combined_neighbours = internal_neighbours.copy()
    boundary: list[BoundaryPatchData] = []
    start_face = len(internal_faces)
    for patch_id, patch in enumerate(patches):
        combined_faces.extend(boundary_faces[patch_id])
        combined_owners.extend(boundary_owners[patch_id])
        boundary.append(
            {
                "name": str(patch["name"]),
                "start_face": start_face,
                "n_faces": len(boundary_faces[patch_id]),
                "type": str(patch.get("type", "patch")),
            }
        )
        start_face += len(boundary_faces[patch_id])

    widths = {len(face) for face in combined_faces}
    n_new_cells = len(new_cells)
    old_levels = mesh_data["cell_levels"]
    old_sizes = mesh_data["cell_sizes"]
    source_ids = np.asarray(source_cell_for_new, dtype=np.int32)
    # Faces are found by vertex set, the last combined face of a set winning
    cfmesh_cell_face_order = _wrapper_cell_face_order(
        new_cells,
        interface_cells,
        source_faces,
        combined_faces,
        mesh_data,
        n_core_cells,
        source_owners,
        n_internal,
        source_neighbours,
        internal_faces,
    )
    mesh_data.update(
        {
            "vertex_position": points,
            "faces": (
                np.ascontiguousarray(combined_faces, dtype=np.int32)
                if len(widths) == 1
                else combined_faces
            ),
            "owners": np.ascontiguousarray(combined_owners, dtype=np.int32),
            "neighbours": np.ascontiguousarray(combined_neighbours, dtype=np.int32),
            "boundary": boundary,
            "n_cells": n_core_cells + n_new_cells,
            "n_faces": len(combined_faces),
            "n_interior_faces": len(internal_faces),
            "n_points": len(points),
            "cell_levels": np.concatenate((old_levels, old_levels[source_ids])),
            "cell_sizes": np.concatenate((old_sizes, old_sizes[source_ids])),
            "boundary_layer_index": np.concatenate(
                (
                    np.full(n_core_cells, -1, dtype=np.int16),
                    np.zeros(n_new_cells, dtype=np.int16),
                )
            ),
            "_cfmesh_cell_face_order": cfmesh_cell_face_order,
            "_cfmesh_boundary_column_inner": {
                str(patch["name"]): mapping
                for patch, mapping in zip(patches, boundary_column_inner, strict=True)
            },
        }
    )
    # The cells are no longer all hexahedra, and the vertex table is gone
    mesh_data.pop("cell_vertex_indices", None)
    mesh_data.pop("cell_type_code", None)
    mesh_data.pop("cell_face_indices", None)
    mesh_data.pop("cell_face_offset", None)
    mesh_data.pop("global_cell_id", None)
    mesh_data.pop("global_face_id", None)
    mesh_data["mesh_generation"]["workflow_checkpoint"] = "boundaryLayerGeneration"
    mesh_data["mesh_generation"]["cfmesh_wrapper_layer"] = {
        "face_cells": len(interface_cells),
        "edge_cells": feature_edges,
        "corner_cells": corner_points,
        "new_cells": n_new_cells,
        "new_points": len(points) - len(source_points),
        "core_points": len(source_points),
        "patch_keys": {str(patches[patch_id]["name"]): key for patch_id, key in patch_key.items()},
        "concave_patch_pairs": [
            [str(patches[first]["name"]), str(patches[second]["name"])]
            for first, second in concave_patch_pairs
        ],
    }


__all__ = ["add_cfmesh_wrapper_layer"]
