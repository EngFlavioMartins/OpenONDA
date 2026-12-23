# SPDX-License-Identifier: GPL-3.0-or-later
"""Return of the boundary vertices of an optimised mesh to the box planes and body surfaces.

The finite-volume optimisation moves boundary vertices a little while it untangles the
wrapper layer. Each one goes back to its plane or surface here, and the inner end of its
wrapper column follows by the same displacement. The columns are then turned towards the
wall normal as far as the mesh stays valid.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..data import BoundaryPatchData, GeometryData, MeshData
from ..geometry import compute_mesh_geometry
from ..subset import cells_incident_to_points, extract_cells
from ..surface_classification import SurfaceIndex
from ..topology import build_cell_face_csr, pack_face_nodes, packed_entries
from ..validation import (
    MeshQualityReport,
    MeshValidationError,
    find_intersecting_cells,
    validate_geometry,
    validate_topology,
)
from .config import BoxDomain, STLSurface
from .feature_facets import (
    FacetsOfPoints,
    WallFaces,
    facets_of_wall_points,
    points_by_facet,
    project_to_facets,
    sharp_facets,
    surface_scale,
)

# Fractions of a displacement tried in turn until the mesh stays valid.
_RELAXATIONS = (1.0, 0.75, 0.5, 0.25, 0.125, 0.0)
# Accepted distance in m of a wall vertex from its facet.
_FACET_TOLERANCE = 1.0e-8


class _Columns(NamedTuple):
    """Wrapper columns of one patch: outer vertices, ascending, and their inner partners."""

    outer: np.ndarray
    inner: np.ndarray

    @classmethod
    def of_patch(cls, mesh_data: MeshData, name: str) -> _Columns:
        """Return the columns that the wrapper layer stored for a patch."""
        columns = mesh_data.get("_cfmesh_boundary_column_inner", {}).get(name)
        if columns is None:
            raise ValueError(f"The wrapper layer has no columns for patch {name!r}")
        outer = np.fromiter(columns.keys(), dtype=np.int64, count=len(columns))
        inner = np.fromiter(columns.values(), dtype=np.int64, count=len(columns))
        order = np.argsort(outer)
        return cls(outer[order], inner[order])

    def inner_of(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the inner partner of each point and whether it has one."""
        position = np.minimum(np.searchsorted(self.outer, points), len(self.outer) - 1)
        return self.inner[position], self.outer[position] == points


class _WallPatch(NamedTuple):
    """Consecutive boundary faces of one wall or box side and their wrapper columns."""

    first_face: int
    last_face: int
    wall: int
    columns: _Columns


class _BoxPlane(NamedTuple):
    """Vertices that belong to the side ``x[axis] = bound``, in m, of the box."""

    axis: int
    bound: float
    points: np.ndarray
    columns: _Columns


def _boundary_planes_of_box(
    points: np.ndarray,
    faces: WallFaces,
    bounds: Sequence[float],
    facets_of_points: FacetsOfPoints,
) -> np.ndarray:
    """Return the box planes through each vertex of the wall of an axis-aligned box.

    Nearest points alone would put the vertices of a face on two sides of the box and
    the face inside it. The planes follow from the main direction of each face instead,
    and at an edge or corner from the facet that all its vertices share.

    Returns
    -------
    numpy.ndarray
        Coordinate in m of the plane per axis, shape ``(n_points, 3)``, NaN for none.

    Raises
    ------
    ValueError
        If a face has no plane, or a vertex belongs to two opposite sides.
    """
    limits = np.asarray(bounds, dtype=np.float64).reshape(3, 2)
    rows = np.arange(len(faces.centre))
    axis = np.argmax(np.abs(faces.area_vector), axis=1)
    is_upper = np.abs(faces.centre[rows, axis] - limits[axis, 0]) >= np.abs(
        faces.centre[rows, axis] - limits[axis, 1]
    )
    bound = limits[axis, is_upper.astype(np.int64)]
    for face in np.flatnonzero(np.abs(faces.area_vector[rows, axis]) <= 0.75 * faces.area):
        corners = faces.nodes[faces.offsets[face] : faces.offsets[face + 1]].tolist()
        shared = [
            facet
            for facet in facets_of_points.get(corners[0], ())
            if all(
                any(
                    np.allclose(other.normal, facet.normal, rtol=0.0, atol=1.0e-8)
                    and abs(other.offset - facet.offset) <= 1.0e-8
                    for other in facets_of_points.get(corner, ())
                )
                for corner in corners[1:]
            )
        ]
        if not shared:
            raise ValueError("A wall face of a box has no side of the box that it belongs to")
        centre = faces.centre[face]
        facet = min(shared, key=lambda item: abs(np.dot(centre, item.normal) - item.offset))
        axis[face] = np.argmax(np.abs(facet.normal))
        if abs(facet.normal[axis[face]]) <= 1.0 - 1.0e-8:
            raise ValueError("A wall face of a box belongs to a facet that is not a side")
        bound[face] = facet.offset / facet.normal[axis[face]]

    counts = np.diff(faces.offsets)
    entries = (faces.nodes, np.repeat(axis, counts))
    lowest, highest = np.full(points.shape, np.nan), np.full(points.shape, np.nan)
    np.fmin.at(lowest, entries, np.repeat(bound, counts))
    np.fmax.at(highest, entries, np.repeat(bound, counts))
    if np.any(lowest != highest, where=~np.isnan(lowest)):
        raise ValueError("A wall vertex of a box belongs to two opposite sides")
    return lowest


@njit(cache=True)
def _add_column_targets(
    points: np.ndarray,
    offsets: np.ndarray,
    outer_nodes: np.ndarray,
    inner_nodes: np.ndarray,
    area_vectors: np.ndarray,
    targets: np.ndarray,
    counts: np.ndarray,
) -> None:
    """Add to ``targets`` the inner end of each column when it stands normal to its face.

    The length of all columns of a face is the median of their present lengths.
    ``offsets`` are the positions of the faces in the two arrays of nodes.
    """
    for face in range(len(offsets) - 1):
        magnitude = np.sqrt(np.dot(area_vectors[face], area_vectors[face]))
        if magnitude <= np.finfo(np.float64).tiny:
            continue
        direction = area_vectors[face] / magnitude
        outer = outer_nodes[offsets[face] : offsets[face + 1]]
        inner = inner_nodes[offsets[face] : offsets[face + 1]]
        mean = np.zeros(3)
        lengths = np.empty(len(outer))
        for i in range(len(outer)):
            column = points[inner[i]] - points[outer[i]]
            mean += column
            lengths[i] = np.sqrt(column[0] ** 2 + column[1] ** 2 + column[2] ** 2)
        if np.dot(mean / len(outer), direction) < 0.0:
            direction = -direction
        thickness = np.median(lengths)
        if thickness <= np.finfo(np.float64).tiny:
            continue
        for i in range(len(outer)):
            targets[inner[i]] += points[outer[i]] + thickness * direction
            counts[inner[i]] += 1


class _WallConstraint:
    """Boundary vertices on their way back to the box planes and body surfaces.

    Parameters
    ----------
    mesh_data : MeshData
        Optimised mesh with the wrapper columns. Its coordinates are replaced.
    """

    def __init__(self, mesh_data: MeshData) -> None:
        self.mesh_data = mesh_data
        self.points = np.array(mesh_data["vertex_position"], dtype=np.float64)
        self.nodes, self.offsets = pack_face_nodes(mesh_data["faces"])
        self.is_outer = np.zeros(len(self.points), dtype=bool)
        self.is_on_surface = np.zeros(len(self.points), dtype=bool)
        self.patches: list[_WallPatch] = []
        self.box_planes: list[_BoxPlane] = []
        self.planes_of_boxes = np.full(self.points.shape, np.nan)
        self.facets_of_points: FacetsOfPoints = {}
        self.max_distance_before = self.max_distance_after = 0.0
        # Displacements requested of the inner ends of the columns, in the order they arise
        self._inner_points: list[np.ndarray] = []
        self._inner_displacements: list[np.ndarray] = []

    def _points_of(self, patch: BoundaryPatchData) -> np.ndarray:
        """Return the vertices of a patch, ascending."""
        first = patch["start_face"]
        nodes = self.nodes[self.offsets[first] : self.offsets[first + patch["n_faces"]]]
        return np.unique(nodes)

    def _add_patch(self, patch: BoundaryPatchData, wall: int) -> _Columns:
        """Register the faces and the columns of a patch as part of a wall."""
        columns = _Columns.of_patch(self.mesh_data, patch["name"])
        first = patch["start_face"]
        self.patches.append(_WallPatch(first, first + patch["n_faces"], wall, columns))
        self.is_outer[self._points_of(patch)] = True
        return columns

    def _move_columns(
        self, points: np.ndarray, displacement: np.ndarray, columns: Sequence[_Columns]
    ) -> None:
        """Request of the inner partners of ``points`` the same displacement in m."""
        rows, partners = [], []
        for patch_columns in columns:
            inner, has_inner = patch_columns.inner_of(points)
            rows.append(np.flatnonzero(has_inner))
            partners.append(inner[has_inner])
        # A partner that two patches of one surface share follows the vertex once.
        pairs = np.unique(np.column_stack((np.concatenate(rows), np.concatenate(partners))), axis=0)
        if len(np.unique(pairs[:, 0])) < len(points):
            raise ValueError("The wrapper layer has no inner vertex for a boundary vertex")
        self._inner_points.append(pairs[:, 1])
        self._inner_displacements.append(displacement[pairs[:, 0]])

    def _move_to_plane(self, plane: _BoxPlane) -> None:
        """Move the vertices of a box side to its plane."""
        displacement = np.zeros((len(plane.points), 3))
        displacement[:, plane.axis] = plane.bound - self.points[plane.points, plane.axis]
        self.points[plane.points, plane.axis] = plane.bound
        self._move_columns(plane.points, displacement, [plane.columns])

    def restore_box(self, domain: BoxDomain) -> bool:
        """Return the vertices of the outer boundary to the sides of the box.

        With one patch over several sides, a vertex has no single side, and the outer
        boundary keeps its optimised position. Returns whether the sides were restored.
        """
        names = domain.patches.as_tuple()
        has_named_sides = len(set(names)) == len(names)
        by_name = {patch["name"]: patch for patch in self.mesh_data["boundary"]}
        for wall, name in enumerate(dict.fromkeys(names)):
            patch = by_name.get(name)
            if patch is None or patch["n_faces"] == 0:
                raise ValueError(f"The mesh has no faces on the domain patch {name!r}")
            columns = self._add_patch(patch, wall)
            if has_named_sides:
                bound = float(domain.bounds[wall])
                plane = _BoxPlane(wall // 2, bound, self._points_of(patch), columns)
                self.box_planes.append(plane)
                self._move_to_plane(plane)
        return has_named_sides

    def repeat_box_planes(self) -> None:
        """Return the vertices that a surface shares with a box side to that side."""
        for plane in self.box_planes:
            self._move_to_plane(plane)

    def project_to_surface(
        self, surface: STLSurface, regions: Sequence[str], triangle_regions: np.ndarray
    ) -> None:
        """Move the wall vertices of a body to its surface.

        Parameters
        ----------
        surface : STLSurface
            Surface of the body.
        regions : sequence of str
            Patch of each smooth region of the surface.
        triangle_regions : numpy.ndarray
            Region of each triangle.
        """
        patches = [patch for patch in self.mesh_data["boundary"] if patch["name"] in regions]
        if surface.patch not in {patch["name"] for patch in patches}:
            raise ValueError(f"The mesh has no wall patch {surface.patch!r}")
        wall = 1 + self.patches[-1].wall
        columns = [self._add_patch(patch, wall) for patch in patches]
        faces = np.concatenate(
            [np.arange(p["start_face"], p["start_face"] + p["n_faces"]) for p in patches]
        )
        face_regions = np.repeat(
            [regions.index(patch["name"]) for patch in patches], [p["n_faces"] for p in patches]
        )
        entries, offsets = packed_entries(self.offsets, faces)
        wall_faces = WallFaces.of(self.points, self.nodes[entries], offsets)
        points = np.unique(wall_faces.nodes)
        if np.any(self.is_on_surface[points]):
            raise ValueError(f"The wall {surface.patch!r} shares a vertex with another surface")
        self.is_on_surface[points] = True

        index = SurfaceIndex.build(surface.triangles)
        is_box = surface.kind == "box"
        facets_of_points = facets_of_wall_points(
            self.points,
            wall_faces,
            face_regions,
            sharp_facets(surface.triangles, triangle_regions),
            index,
            is_box=is_box,
        )
        target, distance = index.indexed_nearest_points(self.points[points])
        if is_box:
            planes = _boundary_planes_of_box(
                self.points, wall_faces, surface.bounds, facets_of_points
            )[points]
            target = np.where(np.isnan(planes), target, planes)
            self.planes_of_boxes[points] = planes
        else:
            tied, projected = project_to_facets(
                self.points, facets_of_points, surface_scale(surface.triangles)
            )
            target[np.searchsorted(points, tied)] = projected
            self.facets_of_points.update(facets_of_points)
        displacement = target - self.points[points]
        self.points[points] = target
        self._move_columns(points, displacement, columns)
        self.max_distance_before = max(self.max_distance_before, float(distance.max()))
        remaining = index.indexed_nearest_points(target)[1]
        self.max_distance_after = max(self.max_distance_after, float(remaining.max()))

    def _set_points(self, points: np.ndarray) -> tuple[GeometryData, MeshQualityReport]:
        """Give the mesh new vertices and return its geometry and quality when it is valid."""
        self.mesh_data["vertex_position"] = points
        geometry = compute_mesh_geometry(self.mesh_data)
        return geometry, validate_geometry(self.mesh_data, geometry)

    def move_inner_points(self) -> tuple[GeometryData, MeshQualityReport, dict[str, float | int]]:
        """Move the inner ends of the columns with the outer ones, as far as possible.

        Columns of several patches can ask for different displacements, so the mean may
        fold a cell; only this inner displacement is reduced then.

        Returns
        -------
        geometry, quality
            Of the mesh with the moved vertices.
        record : dict
            Number of inner vertices, their largest displacement in m and its fraction.

        Raises
        ------
        MeshValidationError
            If the mesh is not valid even with the inner vertices at rest.
        """
        inner, number = np.unique(np.concatenate(self._inner_points), return_inverse=True)
        displacement = np.zeros((len(inner), 3))
        np.add.at(displacement, number, np.concatenate(self._inner_displacements))
        displacement /= np.bincount(number)[:, np.newaxis]
        validate_topology(self.mesh_data)
        failure: MeshValidationError | None = None
        for relaxation in _RELAXATIONS:
            trial = self.points.copy()
            trial[inner] += relaxation * displacement
            try:
                geometry, quality = self._set_points(trial)
            except MeshValidationError as error:
                failure = error
                continue
            self.points = trial
            record = {
                "moved_inner_points": len(inner),
                "max_inner_displacement": float(np.linalg.norm(displacement, axis=1).max()),
                "column_translation_relaxation": relaxation,
            }
            return geometry, quality, record
        assert failure is not None
        raise failure

    def _column_targets(self, geometry: GeometryData) -> tuple[np.ndarray, np.ndarray, int]:
        """Return the inner vertices to straighten, their targets and how many stay protected.

        The small cells that the edge extraction inserted have other than six faces. A
        shared vertex moved for a neighbouring column can flatten them, so it stays.
        """
        n_cells, n_faces = self.mesh_data["n_cells"], self.mesh_data["n_faces"]
        cell_faces, cell_offsets = build_cell_face_csr(
            self.mesh_data["owners"], self.mesh_data["neighbours"], n_cells, n_faces
        )
        irregular = np.flatnonzero(np.diff(cell_offsets) != 6)
        irregular_faces = np.unique(cell_faces[packed_entries(cell_offsets, irregular)[0]])
        is_protected = np.zeros(len(self.points), dtype=bool)
        is_protected[self.nodes[packed_entries(self.offsets, irregular_faces)[0]]] = True

        targets, counts = np.zeros(self.points.shape), np.zeros(len(self.points), dtype=np.int64)
        wall_of_inner = np.full(len(self.points), -1, dtype=np.int64)
        is_shared = np.zeros(len(self.points), dtype=bool)
        for patch in self.patches:
            entries, offsets = packed_entries(
                self.offsets, np.arange(patch.first_face, patch.last_face)
            )
            outer = self.nodes[entries]
            inner, has_inner = patch.columns.inner_of(outer)
            if not np.all(has_inner):
                raise ValueError("The wrapper layer has no inner vertex for a boundary vertex")
            area_vectors = geometry["face_area_vector"][patch.first_face : patch.last_face]
            _add_column_targets(
                self.points,
                offsets,
                outer,
                inner,
                np.ascontiguousarray(area_vectors),
                targets,
                counts,
            )
            is_shared[inner] |= (wall_of_inner[inner] >= 0) & (wall_of_inner[inner] != patch.wall)
            wall_of_inner[inner] = patch.wall
        inner = np.flatnonzero((counts > 0) & ~is_shared & ~self.is_outer & ~is_protected)
        return inner, targets[inner] / counts[inner, np.newaxis], int(is_protected.sum())

    def straighten_columns(
        self, geometry: GeometryData, quality: MeshQualityReport
    ) -> dict[str, float | int]:
        """Turn the columns towards the wall normal, as far as the mesh stays valid.

        Besides a valid geometry, the skewness must not exceed the larger of 1 and that of
        ``quality``, and no more cells than before may have crossing faces, which positive
        volumes at the corners between patches do not exclude.

        Returns
        -------
        dict
            Numbers of moved and protected vertices, the accepted fraction of the
            displacement, and the numbers of checked cells and of those with crossing faces.
        """
        # The VTK exporter imports the mesh package.
        from ...io.vtk_exporter import build_grid

        inner, targets, n_protected = self._column_targets(geometry)
        cells = cells_incident_to_points(self.mesh_data, inner)
        n_intersecting = 0
        if len(cells):
            part, part_points = extract_cells(self.mesh_data, cells)
            grid = build_grid(part)
            n_intersecting = len(find_intersecting_cells(grid))
        failure: MeshValidationError | None = None
        for relaxation in _RELAXATIONS:
            trial = self.points.copy()
            trial[inner] += relaxation * (targets - self.points[inner])
            try:
                _, trial_quality = self._set_points(trial)
                if trial_quality["max_skewness"] > max(1.0, quality["max_skewness"]):
                    raise MeshValidationError("Straight wrapper columns are too skew")
                if len(cells):
                    grid.points = trial[part_points]
                    found = find_intersecting_cells(grid)
                    if len(found) > n_intersecting:
                        raise MeshValidationError(
                            f"Straight wrapper columns give {len(found)} cells with crossing "
                            f"faces; first cells: {cells[found[:8]].tolist()}"
                        )
            except MeshValidationError as error:
                failure = error
                continue
            self.points = trial
            return {
                "straightened_inner_points": len(inner),
                "protected_transition_points": n_protected,
                "straightening_relaxation": relaxation,
                "baseline_intersecting_vtk_cells": n_intersecting,
                "vtk_validation_cell_count": len(cells),
            }
        assert failure is not None
        raise failure

    def check_planes(self) -> None:
        """Require that the boundary vertices are still on their planes and facets.

        The outer end of one column can be the inner end of another at the edge between
        two patches, and has then moved after it was placed.
        """
        on_plane = ~np.isnan(self.planes_of_boxes)
        if np.any(self.points[on_plane] != self.planes_of_boxes[on_plane]):
            raise MeshValidationError("A wall vertex has left the side of its box")
        for facet, tied in points_by_facet(self.facets_of_points):
            points = self.points[tied]
            distance = facet.index.indexed_nearest_points(points)[1]
            height = np.abs(points @ facet.normal - facet.offset)
            if max(distance.max(), height.max()) > _FACET_TOLERANCE:
                raise MeshValidationError("A wall vertex has left the flat facet of its surface")
        for plane in self.box_planes:
            deviation = np.abs(self.points[plane.points, plane.axis] - plane.bound)
            if np.any(deviation > 1.0e-12 * max(abs(plane.bound), 1.0)):
                raise MeshValidationError("A boundary vertex has left the side of the domain")


def constrain_wall_points(
    mesh_data: MeshData,
    domain: BoxDomain,
    surfaces: Sequence[STLSurface],
    region_surfaces: dict[str, str],
    triangle_regions: dict[str, np.ndarray],
) -> None:
    """Return the boundary vertices of a mesh to the sides of the box and the surfaces.

    Replaces ``vertex_position`` of ``mesh_data`` and stores what was done in
    ``mesh_generation["surface_constraint"]``.

    Parameters
    ----------
    mesh_data : MeshData
        Optimised mesh with the columns of its wrapper layer.
    domain : BoxDomain
        Box of the mesh.
    surfaces : sequence of STLSurface
        Bodies in the box.
    region_surfaces : dict
        Wall patch of the body for each patch of a smooth surface region.
    triangle_regions : dict
        Region of each triangle of the surface, for each wall patch.

    Raises
    ------
    MeshValidationError
        If no valid mesh with its boundary in place was found.
    """
    constraint = _WallConstraint(mesh_data)
    has_restored_box = constraint.restore_box(domain)
    for surface in surfaces:
        regions = [name for name, patch in region_surfaces.items() if patch == surface.patch]
        constraint.project_to_surface(surface, regions, triangle_regions[surface.patch])
    constraint.repeat_box_planes()
    try:
        geometry, quality, moved = constraint.move_inner_points()
        straightened = constraint.straighten_columns(geometry, quality)
        constraint.check_planes()
    except MeshValidationError as error:
        raise MeshValidationError(f"The wall vertices do not fit the surface: {error}") from error
    mesh_data["mesh_generation"]["surface_constraint"] = {
        "max_distance_before": constraint.max_distance_before,
        "max_distance_after": constraint.max_distance_after,
        "outer_domain_planes_constrained": has_restored_box,
        "planar_feature_points_constrained": len(constraint.facets_of_points),
        **moved,
        **straightened,
    }
