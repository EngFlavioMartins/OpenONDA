# SPDX-License-Identifier: GPL-3.0-or-later
"""Public control object for the native Cartesian mesher."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np

from ..data import GeometryData, MeshData
from ..geometry import compute_mesh_geometry
from ..progress import mesh_stage
from ..surface_classification import SurfaceIndex
from ..topology import pack_face_nodes, renumbered_rows, unpaired_boundary_cells
from ..validation import (
    validate_cell_area_closure,
    validate_geometry,
    validate_no_fluid_cell_centres_inside_surface,
    validate_single_fluid_component,
    validate_topology,
    validate_wall_vertex_conformance,
)
from .cfmesh_boundary_layer import add_cfmesh_wrapper_layer
from .cfmesh_edge_extraction import extract_cfmesh_edges
from .cfmesh_mesh_optimisation import optimise_cfmesh_mesh
from .cfmesh_octree import object_additional_level
from .cfmesh_surface_optimisation import optimise_cfmesh_surface
from .cfmesh_template import (
    _additional_level,
    assign_cfmesh_patches,
    build_cfmesh_template,
    project_cfmesh_template,
    remap_cfmesh_patch_points,
)
from .config import (
    BoxDomain,
    BoxRefinement,
    PatchRefinement,
    STLSurface,
)
from .coupling_box import (
    BLEND_LAYERS,
    EXACT_LAYERS,
    MARGIN_CELLS,
    clip_to_box,
    exact_side_layout,
    restore_exact_zone,
    validate_exact_sides,
    workflow_bounds,
)
from .feature_facets import SHARP_RIM_COSINE
from .report import (
    GenerationReport,
    OptimisationDiagnostics,
    RecoveryDiagnostics,
    SizeReport,
)
from .surface import feature_regions
from .wall_constraint import constrain_wall_points


def _merge_feature_regions(mesh_data: MeshData, region_surfaces: dict[str, str]) -> None:
    """Return the boundary faces of every feature region to its surface's patch.

    ``region_surfaces`` maps each region patch to the patch of its surface.
    The faces keep their order within a region and the patches their order by
    name, as if the surface had been one patch throughout.
    """
    boundary = mesh_data["boundary"]
    regions = {name for name, surface_patch in region_surfaces.items() if name != surface_patch}
    if not any(str(patch["name"]) in regions for patch in boundary):
        return
    n_internal = int(mesh_data["n_interior_faces"])
    patch_faces: dict[str, list[np.ndarray]] = {}
    for patch in boundary:
        name = str(patch["name"])
        start = int(patch["start_face"])
        patch_faces.setdefault(region_surfaces.get(name, name), []).append(
            np.arange(start, start + int(patch["n_faces"]))
        )
    names = sorted(patch_faces)
    order = np.concatenate(
        (np.arange(n_internal), *(np.concatenate(patch_faces[name]) for name in names))
    )
    faces = mesh_data["faces"]
    mesh_data["faces"] = (
        faces[order] if isinstance(faces, np.ndarray) else [faces[face_id] for face_id in order]
    )
    mesh_data["owners"] = np.ascontiguousarray(np.asarray(mesh_data["owners"])[order])
    if "_cfmesh_cell_face_order" in mesh_data:
        new_ids = np.empty_like(order)
        new_ids[order] = np.arange(len(order))
        mesh_data["_cfmesh_cell_face_order"] = renumbered_rows(
            mesh_data["_cfmesh_cell_face_order"], new_ids
        )
    # The cell-face connectivity of the old face order
    mesh_data.pop("cell_face_indices", None)
    mesh_data.pop("cell_face_offset", None)
    merged = []
    start = n_internal
    for name in names:
        patch = dict(next(item for item in boundary if item["name"] == name))
        patch["start_face"] = start
        patch["n_faces"] = sum(len(ids) for ids in patch_faces[name])
        merged.append(patch)
        start += patch["n_faces"]
    mesh_data["boundary"] = merged


def _quality_snapshot(mesh_data: MeshData) -> tuple[dict[str, Any], GeometryData]:
    """Compute the native geometry and mesh-quality measurements."""
    topology = validate_topology(mesh_data)
    geometry = compute_mesh_geometry(mesh_data)
    quality: dict[str, Any] = dict(validate_geometry(mesh_data, geometry))
    quality.update(validate_cell_area_closure(mesh_data, geometry))
    quality.update(validate_single_fluid_component(mesh_data))
    skew_face = int(quality.get("max_skewness_face", -1))
    if skew_face >= 0:
        owner = int(mesh_data["owners"][skew_face])
        neighbour = (
            int(mesh_data["neighbours"][skew_face])
            if skew_face < int(mesh_data["n_interior_faces"])
            else None
        )
        layer_index = np.asarray(mesh_data.get("boundary_layer_index", ()), dtype=np.int64)
        quality["max_skewness_context"] = {
            "face": skew_face,
            "face_centre": tuple(map(float, geometry["face_centre"][skew_face])),
            "face_points": tuple(
                tuple(map(float, point))
                for point in np.asarray(mesh_data["vertex_position"])[
                    np.asarray(mesh_data["faces"][skew_face], dtype=np.int64)
                ]
            ),
            "vertices": len(mesh_data["faces"][skew_face]),
            "owner": owner,
            "owner_centre": tuple(map(float, geometry["cell_centre"][owner])),
            "owner_layer": int(layer_index[owner]) if len(layer_index) else None,
            "neighbour": neighbour,
            "neighbour_centre": (
                tuple(map(float, geometry["cell_centre"][neighbour]))
                if neighbour is not None
                else None
            ),
            "neighbour_layer": (
                int(layer_index[neighbour]) if neighbour is not None and len(layer_index) else None
            ),
        }
    face_areas = np.asarray(geometry["face_area"])
    quality["patch_areas"] = {
        str(patch["name"]): float(
            face_areas[
                int(patch["start_face"]) : int(patch["start_face"]) + int(patch["n_faces"])
            ].sum()
        )
        for patch in mesh_data["boundary"]
    }
    return {**topology, **quality}, geometry


def _verify_cfmesh_surface_topology(mesh_data: MeshData) -> dict[str, Any]:
    """Evaluate the native surface-topology repair predicates.

    The extracted template is allowed to continue only when the four native
    repair passes are a genuine fixed-point no-op.  This is deliberately
    computed from the current ragged face incidence; recording ``0`` without
    evaluating these predicates was the previous, unsafe shortcut.
    """
    faces = mesh_data["faces"]
    boundary_start = int(mesh_data["n_interior_faces"])
    nodes, offsets = pack_face_nodes(faces)
    lengths = np.diff(offsets)
    face_ids = np.repeat(np.arange(len(faces), dtype=np.int64), lengths)
    stride = int(nodes.max(initial=-1)) + 1
    # A face is degenerate when it has fewer than three nodes or repeats one.
    ordered = np.sort(face_ids * stride + nodes)
    repeats = np.zeros(len(faces), dtype=bool)
    repeats[ordered[1:][np.diff(ordered) == 0] // stride] = True
    degenerate = (lengths < 3) | repeats
    degenerate_faces = int(np.count_nonzero(degenerate[boundary_start:]))
    internal_connection_issues = int(np.count_nonzero(degenerate[:boundary_start]))

    # Boundary edges as (smaller node, larger node), with the face that holds each.
    edge_start = offsets[boundary_start]
    first = nodes[edge_start:]
    following = np.roll(first, -1)
    last_of_face = offsets[boundary_start + 1 :] - edge_start - 1
    following[last_of_face[lengths[boundary_start:] > 0]] = first[
        (offsets[boundary_start:-1] - edge_start)[lengths[boundary_start:] > 0]
    ]
    edge_keys = np.minimum(first, following) * stride + np.maximum(first, following)
    edge_face = face_ids[edge_start:]
    order = np.argsort(edge_keys, kind="stable")
    sorted_keys = edge_keys[order]
    group_starts = np.flatnonzero(np.concatenate(([True], np.diff(sorted_keys) != 0)))
    group_sizes = np.diff(np.append(group_starts, len(sorted_keys)))
    irregular_edges = int(np.count_nonzero(group_sizes > 2))
    pair_starts = group_starts[group_sizes == 2]
    sharing_two_edges = 0
    if len(pair_starts):
        owner_a = edge_face[order[pair_starts]]
        owner_b = edge_face[order[pair_starts + 1]]
        pair_keys = np.minimum(owner_a, owner_b) * (len(faces) + 1) + np.maximum(owner_a, owner_b)
        _pairs, pair_counts = np.unique(pair_keys, return_counts=True)
        sharing_two_edges = int(np.count_nonzero(pair_counts >= 2))
    passes = {
        "checkIrregularSurfaceConnections": irregular_edges,
        "checkNonMappableCellConnections": degenerate_faces,
        "checkCellConnectionsOverFaces": internal_connection_issues,
        "checkBoundaryFacesSharingTwoEdges": sharing_two_edges,
    }
    changed = int(sum(passes.values()))
    if changed:
        raise ValueError(
            "cfMesh surfaceTopology predicates require repair; refusing to claim a "
            f"fixed-point no-op: {passes}"
        )
    return {
        "passes": passes,
        "iterations": 1,
        "changes": 0,
        "fixed_point": True,
    }


def _surface_distance_snapshot(
    mesh_data: MeshData, surfaces: tuple[STLSurface, ...]
) -> dict[str, dict[str, float]]:
    """Measure configured wall vertices against their reference surfaces."""
    points = np.asarray(mesh_data["vertex_position"], dtype=np.float64)
    result: dict[str, dict[str, float]] = {}
    for surface in surfaces:
        patch = next(item for item in mesh_data["boundary"] if item["name"] == surface.patch)
        start = int(patch["start_face"])
        stop = start + int(patch["n_faces"])
        vertex_ids = np.unique(
            np.concatenate(
                [np.asarray(face, dtype=np.int64) for face in mesh_data["faces"][start:stop]]
            )
        )
        index = SurfaceIndex.build(surface.triangles)
        distances = np.asarray(
            [index.nearest_point(points[int(vertex_id)])[1] for vertex_id in vertex_ids],
            dtype=np.float64,
        )
        result[surface.patch] = {
            "max": float(distances.max(initial=0.0)),
            "mean": float(distances.mean() if len(distances) else 0.0),
        }
    return result


def _cell_type_counts(mesh_data: MeshData) -> dict[str, int]:
    """Classify untouched hexahedra versus general polyhedral control volumes."""
    n_cells = int(mesh_data["n_cells"])
    n_internal = int(mesh_data["n_interior_faces"])
    owners = np.asarray(mesh_data["owners"], dtype=np.int64)
    neighbours = np.asarray(mesh_data["neighbours"], dtype=np.int64)
    face_count = np.zeros(n_cells, dtype=np.int16)
    non_quad_count = np.zeros(n_cells, dtype=np.int16)
    np.add.at(face_count, owners, 1)
    np.add.at(face_count, neighbours, 1)
    non_quad = np.fromiter(
        (len(face) != 4 for face in mesh_data["faces"]),
        dtype=bool,
        count=int(mesh_data["n_faces"]),
    )
    np.add.at(non_quad_count, owners[non_quad], 1)
    internal_non_quad = non_quad[:n_internal]
    np.add.at(non_quad_count, neighbours[internal_non_quad], 1)
    hexahedra = (face_count == 6) & (non_quad_count == 0)
    labels = np.asarray(mesh_data.get("boundary_layer_index", ()), dtype=np.int16)
    return {
        "hexahedra": int(np.count_nonzero(hexahedra)),
        "polyhedra": int(n_cells - np.count_nonzero(hexahedra)),
        "boundary_layer_cells": int(
            np.count_nonzero(labels >= 0) if labels.shape == (n_cells,) else 0
        ),
    }


def _anchored_background_size(
    cell_size_anchor,
    max_cell_size,
    refinements,
    patch_refinements,
    boundary_size_is_default,
    resolved_boundary_cell_size,
    domain,
):
    """Return the background cell size and refinement levels aligned to the anchor cell size."""
    if cell_size_anchor is not None:
        cell_size_anchor = float(cell_size_anchor)
        if not math.isfinite(cell_size_anchor) or cell_size_anchor <= 0.0:
            raise ValueError("cell_size_anchor must be finite and positive")
        if cell_size_anchor > max_cell_size:
            raise ValueError("cell_size_anchor must not exceed max_cell_size")
        background_level = int(math.floor(math.log2(max_cell_size / cell_size_anchor) + 1e-12))
        background_cell_size = cell_size_anchor * (2**background_level)
        exact_controls = [
            *(item.cell_size for item in refinements),
            *(item.cell_size for item in patch_refinements),
        ]
        if not boundary_size_is_default:
            exact_controls.append(resolved_boundary_cell_size)
        for requested in exact_controls:
            if requested > background_cell_size * (1.0 + 1e-12):
                raise ValueError(
                    f"cell size {requested:g} exceeds the resolved exact-lattice "
                    f"background {background_cell_size:g}; increase max_cell_size "
                    "to the next compatible power-of-two multiple"
                )
            ratio = requested / cell_size_anchor
            level = round(math.log2(ratio)) if ratio >= 1.0 else -1
            if level < 0 or not math.isclose(ratio, 2**level, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(
                    f"cell size {requested:g} is incompatible with exact lattice anchor "
                    f"{cell_size_anchor:g}; local sizes must be power-of-two multiples"
                )
        if boundary_size_is_default:
            resolved_boundary_cell_size = background_cell_size
        requested_bounds = np.asarray(domain.bounds, dtype=np.float64)
        resolved_bounds: list[float] = []
        tolerance = 1e-12 * background_cell_size
        for axis in range(3):
            lower = requested_bounds[2 * axis]
            upper = requested_bounds[2 * axis + 1]
            resolved_bounds.extend(
                (
                    background_cell_size * math.floor((lower + tolerance) / background_cell_size),
                    background_cell_size * math.ceil((upper - tolerance) / background_cell_size),
                )
            )
        requested_domain = domain
        lower_x, upper_x, lower_y, upper_y, lower_z, upper_z = resolved_bounds
        domain = BoxDomain((lower_x, upper_x, lower_y, upper_y, lower_z, upper_z), domain.patches)
    else:
        background_cell_size = max_cell_size
        requested_domain = domain
    return (
        cell_size_anchor,
        background_cell_size,
        resolved_boundary_cell_size,
        requested_domain,
        domain,
    )


class CartesianMesher:
    """Build and validate an OpenONDA-native Cartesian mesh.

    The cfMesh-style workflow builds the octree template, projects it onto the
    surfaces, adds the wrapper layer, optimises the mesh, constrains wall
    points, and validates the result. All accepted controls are
    geometry-independent; unsupported topology or invalid configuration raises
    a diagnostic error instead of being silently ignored.

    Parameters
    ----------
    domain : BoxDomain
        Axis-aligned outer domain in metres with six named outer patches.
    surfaces : tuple[STLSurface, ...]
        Validated surfaces to carve/fit as wall patches.
    max_cell_size : float
        Background upper cell size in metres. With ``cell_size_anchor``, the
        realized background is the largest compatible power-of-two multiple
        that does not exceed this value.
    boundary_cell_size : float or None
        Upper size near surfaces; defaults to ``max_cell_size``.
    min_cell_size : float or None
        Optional lower safety floor for dyadic refinement in metres.
    refinements : tuple[BoxRefinement, ...]
        Boxes whose requested upper sizes are applied.
    patch_refinements : tuple[PatchRefinement, ...]
        Exact named-patch sizing requests in metres.
    surface_may_cross_domain_boundary : bool, default=False
        Permit a surface intersecting the outer domain; otherwise surfaces must
        lie strictly inside it.
    cell_size_anchor : float or None, default=None
        Exact Cartesian lattice spacing in metres. When supplied, every explicit
        local size must be a power-of-two multiple of this value. The background
        becomes the largest compatible spacing not exceeding ``max_cell_size``,
        and the outer domain expands to background-cell planes. Embedded surface
        coordinates are never scaled or translated.
    inside_centre_tolerance : float, default=0.15
        Fraction of the finest cell size at a surface (its patch refinement, or
        the boundary size, or a finer box that overlaps it) by which a fluid-cell
        centre may lie inside that surface. The wall faces are flat chords of the
        surface and lie inside it where it curves within one wall cell; a thin
        wall cell there can have its centre inside by a small fraction of a cell.
        Deeper centres stop the build. ``0`` refuses every centre inside. The
        accepted centres are counted in ``surface_conformance``.

    Coupling boxes
    --------------
    When ``domain.patches.coupling`` names coupling patches, every box side
    that no surface crosses is meshed as an exact Cartesian plane, with
    undistorted, axis-aligned cells in the first layers at its faces, edges and
    corners (see :mod:`~openonda.fvm.mesh.cartesian.coupling_box`). The octree
    keeps the lattice it would place for the box; an axis with an odd number of
    background cells grows outward by half a cell on each side so that its
    faces lie on that lattice. ``cell_size_anchor`` defaults to
    ``max_cell_size``. Surfaces must not cross a coupling side and must stay
    ``SURFACE_CLEARANCE_CELLS`` background cells from every exact side. The
    built mesh is checked and ``mesh_generation["coupling_box"]`` records it.

    Notes
    -----
    Construction validates inputs but does not run native extraction. The first
    :meth:`build` call performs the geometry/topology workflow and stores a
    :class:`GenerationReport`. Repeated builds recompute the mesh.
    """

    def _resolve_coupling_sides(self, coupling_sides, domain, background_cell_size, surfaces):
        """Return the domain grown so that its coupling sides lie on octree lattice planes."""
        if coupling_sides:
            # Keep the octree lattice that the workflow would place for this box
            # (centred on it): the meshing of thin surface features depends on it.
            # Exact sides must be lattice planes, so an axis with an odd number of
            # background cells grows outward by half a cell on each side.
            bounds = np.asarray(domain.bounds, dtype=np.float64)
            centre = 0.5 * (bounds[::2] + bounds[1::2])
            natural = []
            for axis in range(3):
                lower = (bounds[2 * axis] - centre[axis]) / background_cell_size
                upper = (bounds[2 * axis + 1] - centre[axis]) / background_cell_size
                natural.extend(
                    (
                        centre[axis] + background_cell_size * math.floor(lower + 1.0e-9),
                        centre[axis] + background_cell_size * math.ceil(upper - 1.0e-9),
                    )
                )
            domain = BoxDomain(tuple(float(value) for value in natural), domain.patches)
            self.domain = domain
            self._lattice_origin = tuple(float(value) for value in centre)
            self.exact_sides, self.crossed_sides = exact_side_layout(
                np.asarray(domain.bounds, dtype=np.float64),
                coupling_sides,
                [np.asarray(surface.bounds, dtype=np.float64) for surface in surfaces],
                background_cell_size,
            )
            self._workflow_domain = BoxDomain(
                tuple(
                    float(value)
                    for value in workflow_bounds(
                        np.asarray(domain.bounds, dtype=np.float64),
                        self.exact_sides,
                        background_cell_size,
                    )
                ),
                domain.patches,
            )
        else:
            self.exact_sides, self.crossed_sides = (), ()
            self._workflow_domain = domain
        return domain

    def __init__(
        self,
        *,
        domain: BoxDomain,
        surfaces: tuple[STLSurface, ...],
        max_cell_size: float,
        boundary_cell_size: float | None = None,
        min_cell_size: float | None = None,
        refinements: tuple[BoxRefinement, ...] = (),
        patch_refinements: tuple[PatchRefinement, ...] = (),
        surface_may_cross_domain_boundary: bool = False,
        cell_size_anchor: float | None = None,
        inside_centre_tolerance: float = 0.15,
    ) -> None:
        """Validate and retain meshing intent without generating a mesh.

        See the class-level ``Parameters`` section for units and accepted
        object types. Surface files have already been read by ``STLSurface``;
        meshing, optimisation, and report creation occur only in :meth:`build`.
        """
        if not isinstance(domain, BoxDomain):
            raise TypeError("domain must be a BoxDomain instance")
        if not surfaces:
            raise ValueError("surfaces must contain at least one STLSurface")
        if any(not isinstance(surface, STLSurface) for surface in surfaces):
            raise TypeError("surfaces must contain only STLSurface instances")
        max_cell_size = float(max_cell_size)
        if not math.isfinite(max_cell_size) or max_cell_size <= 0.0:
            raise ValueError("max_cell_size must be finite and positive")
        boundary_size_is_default = boundary_cell_size is None
        resolved_boundary_cell_size = float(
            max_cell_size if boundary_cell_size is None else boundary_cell_size
        )
        if not math.isfinite(resolved_boundary_cell_size) or resolved_boundary_cell_size <= 0.0:
            raise ValueError("boundary_cell_size must be finite and positive")
        if resolved_boundary_cell_size > max_cell_size:
            raise ValueError("boundary_cell_size must not exceed max_cell_size")
        if not isinstance(surface_may_cross_domain_boundary, bool):
            raise TypeError("surface_may_cross_domain_boundary must be a bool")
        inside_centre_tolerance = float(inside_centre_tolerance)
        if not math.isfinite(inside_centre_tolerance) or not 0.0 <= inside_centre_tolerance < 0.5:
            raise ValueError("inside_centre_tolerance must lie in [0, 0.5)")
        if min_cell_size is not None:
            min_cell_size = float(min_cell_size)
            if not math.isfinite(min_cell_size) or min_cell_size <= 0.0:
                raise ValueError("min_cell_size must be finite and positive")
            if min_cell_size > resolved_boundary_cell_size:
                raise ValueError("min_cell_size must not exceed boundary_cell_size")
        surfaces = tuple(surfaces)
        patches = tuple(surface.patch for surface in surfaces)
        if len(set(patches)) != len(patches):
            raise ValueError("surface patch names must be unique")
        if set(patches) & set(domain.patches.as_tuple()):
            raise ValueError("surface and outer-domain patch names must be distinct")
        for surface in surfaces:
            if surface_may_cross_domain_boundary:
                intersects = all(
                    domain.bounds[2 * axis] < surface.bounds[2 * axis + 1]
                    and surface.bounds[2 * axis] < domain.bounds[2 * axis + 1]
                    for axis in range(3)
                )
                if not intersects:
                    raise ValueError(f"surface {surface.patch!r} does not overlap domain")
            elif not all(
                domain.bounds[2 * axis] < surface.bounds[2 * axis]
                and surface.bounds[2 * axis + 1] < domain.bounds[2 * axis + 1]
                for axis in range(3)
            ):
                raise ValueError(f"surface {surface.patch!r} must lie strictly inside domain")
        refinements = tuple(refinements)
        if any(not isinstance(refinement, BoxRefinement) for refinement in refinements):
            raise TypeError("refinements must contain only BoxRefinement instances")
        known_patches = set(patches)
        patch_refinements = tuple(patch_refinements)
        if any(not isinstance(item, PatchRefinement) for item in patch_refinements):
            raise TypeError("patch_refinements must contain only PatchRefinement instances")
        if len({item.patch for item in patch_refinements}) != len(patch_refinements):
            raise ValueError("patch_refinements must target unique patches")
        unknown_local = {item.patch for item in patch_refinements} - (
            known_patches | set(domain.patches.as_tuple())
        )
        if unknown_local:
            raise ValueError(f"patch refinement refers to unknown patches: {sorted(unknown_local)}")
        coupling_sides = domain.patches.coupling_sides()
        if coupling_sides and cell_size_anchor is None:
            # Exact coupling planes are lattice planes: anchor the lattice at the
            # background spacing so that the box resolves outward onto it.
            cell_size_anchor = max_cell_size
        (
            cell_size_anchor,
            background_cell_size,
            resolved_boundary_cell_size,
            requested_domain,
            domain,
        ) = _anchored_background_size(
            cell_size_anchor,
            max_cell_size,
            refinements,
            patch_refinements,
            boundary_size_is_default,
            resolved_boundary_cell_size,
            domain,
        )
        for refinement in refinements:
            bounds = refinement.bounds
            if not all(
                domain.bounds[2 * axis] <= bounds[2 * axis]
                and bounds[2 * axis + 1] <= domain.bounds[2 * axis + 1]
                for axis in range(3)
            ):
                raise ValueError(f"refinement {refinement.name!r} must lie inside domain")
        self.requested_domain = requested_domain
        self.domain = domain
        # Coupling boxes: exact Cartesian sides, meshed on an enlarged workflow
        # domain and clipped back (see ``coupling_box``).
        self._lattice_origin: tuple[float, float, float] | None = None
        domain = self._resolve_coupling_sides(
            coupling_sides, domain, background_cell_size, surfaces
        )
        self._template_points: np.ndarray | None = None
        # cfMesh captures the edges between patches. Each feature region of a
        # surface, bounded by its sharp edges, therefore takes a patch of its
        # own through the surface stages, and the wall constraint returns the
        # regions to the surface's patch. A box surface keeps its exact planes;
        # a region outside the meshed domain, such as the end cap of a body
        # crossing it, carries no wall and stays with the surface's first region.
        self._region_surfaces: dict[str, str] = {}
        self._region_triangles: list[np.ndarray] = []
        # The region of every triangle of each surface, by surface patch
        self._triangle_regions: dict[str, np.ndarray] = {}
        lower = np.asarray(self._workflow_domain.bounds[::2])
        upper = np.asarray(self._workflow_domain.bounds[1::2])
        for surface in surfaces:
            labels = (
                np.zeros(len(surface.triangles), dtype=np.int64)
                if surface.kind == "box"
                else feature_regions(surface.surface_data, SHARP_RIM_COSINE)
            )
            reached = [
                label
                for label in range(int(labels.max()) + 1)
                if np.all(surface.triangles[labels == label].max(axis=(0, 1)) > lower)
                and np.all(surface.triangles[labels == label].min(axis=(0, 1)) < upper)
            ] or [0]
            labels = np.searchsorted(
                reached, np.where(np.isin(labels, reached), labels, reached[0])
            )
            self._triangle_regions[surface.patch] = labels
            for label in range(int(labels.max()) + 1):
                name = surface.patch if label == 0 else f"{surface.patch} region {label}"
                if label and name in set(patches) | set(domain.patches.as_tuple()):
                    raise ValueError(f"patch name {name!r} is reserved for a surface region")
                self._region_surfaces[name] = surface.patch
                self._region_triangles.append(
                    surface.triangles if not labels.any() else surface.triangles[labels == label]
                )
        # The regions of a surface form one wall for the edge extraction and the wrapper layer
        self._region_groups = tuple(
            tuple(name for name, patch in self._region_surfaces.items() if patch == surface.patch)
            for surface in surfaces
        )
        self.surfaces = surfaces
        self.max_cell_size = max_cell_size
        self.background_cell_size = background_cell_size
        self.cell_size_anchor = cell_size_anchor
        self.boundary_cell_size = resolved_boundary_cell_size
        self.min_cell_size = min_cell_size
        self.refinements = refinements
        self.patch_refinements = patch_refinements
        self.surface_may_cross_domain_boundary = surface_may_cross_domain_boundary
        self.inside_centre_tolerance = inside_centre_tolerance
        self._report: GenerationReport | None = None

    @property
    def report(self) -> GenerationReport | None:
        """Return the latest immutable generation report, or ``None`` before build."""
        return self._report

    def effective_cell_size(self, requested: float) -> float:
        """Return the nominal octree size selected for one request.

        Parameters
        ----------
        requested : float
            Positive requested upper size in metres.

        Returns
        -------
        float
            The resolved background size divided by a power of two, never
            coarser than the request.

        Notes
        -----
        ``min_cell_size`` is an automatic curvature/proximity guard.  Explicit
        box, patch, and boundary requests retain their requested precedence;
        callers that need the automatic guard use the private helper below.
        These sizes describe the octree lattice. Neighbour balancing, surface
        projection, and wrapper cells can produce different final geometry.
        """
        if not math.isfinite(requested) or requested <= 0.0:
            raise ValueError("requested cell sizes must be finite and positive")
        return self.background_cell_size / (2 ** self._size_level(requested, strict=False))

    def _size_level(self, requested: float, *, strict: bool) -> int:
        """Return the octree level below the background that serves one request.

        Without ``cell_size_anchor``, a ``BoxRefinement`` (``strict``) uses the
        cfMesh object-refinement rule, which selects a size strictly below the
        request. Exact anchored lattices and every other request use the
        inclusive level that preserves a compatible requested size.
        """
        conversion = (
            object_additional_level
            if strict and self.cell_size_anchor is None
            else _additional_level
        )
        return conversion(self.background_cell_size, requested)

    def _finest_cell_size_at(self, surface: STLSurface) -> float:
        """Finest nominal cell size at ``surface``: its patch refinement or the boundary
        size, or a finer box refinement whose box overlaps the surface bounds."""
        sizes = [
            self.effective_cell_size(item.cell_size)
            for item in self.patch_refinements
            if item.patch == surface.patch
        ] or [self.effective_cell_size(self.boundary_cell_size)]
        for box in self.refinements:
            if all(
                box.bounds[2 * axis] <= surface.bounds[2 * axis + 1]
                and surface.bounds[2 * axis] <= box.bounds[2 * axis + 1]
                for axis in range(3)
            ):
                sizes.append(
                    self.background_cell_size / (2 ** self._size_level(box.cell_size, strict=True))
                )
        return float(min(sizes))

    def _cfmesh_size_reports(self) -> tuple[SizeReport, ...]:
        """Report the same control levels used by the production octree."""
        controls = [
            ("background", self.max_cell_size, False),
            ("boundary", self.boundary_cell_size, False),
        ]
        controls.extend(
            (
                item.name,
                item.cell_size,
                True,
            )
            for item in self.refinements
        )
        controls.extend(
            (f"patch:{item.patch}", item.cell_size, False) for item in self.patch_refinements
        )
        sizes = []
        for name, requested, strict in controls:
            level = self._size_level(requested, strict=strict)
            sizes.append(SizeReport(name, requested, self.background_cell_size / (2**level), level))
        if self.min_cell_size is not None:
            level = _additional_level(
                self.background_cell_size, self.min_cell_size * (1.0 + 1.0e-15)
            )
            sizes.insert(
                2,
                SizeReport(
                    "minimum",
                    self.min_cell_size,
                    self.background_cell_size / (2**level),
                    level,
                ),
            )
        return tuple(sizes)

    supported_workflow_stages = (
        "templateGeneration",
        "surfaceTopology",
        "surfaceProjection",
        "patchAssignment",
        "edgeExtraction",
        "boundaryLayerGeneration",
        "meshOptimisation",
    )

    def _run_cfmesh_workflow(self, stop_after: str) -> MeshData:
        """Run one prefix of the single production cfMesh-style workflow.

        Checkpoint builds and the ordinary public build share this method so a
        diagnostic stage cannot silently select a second meshing algorithm.
        The public default requests the final ``meshOptimisation`` prefix.
        """
        if stop_after not in self.supported_workflow_stages:
            raise ValueError(f"Unsupported Cartesian-mesher checkpoint: {stop_after!r}")
        with mesh_stage("template generation") as progress:
            stage_mesh = build_cfmesh_template(
                domain=self._workflow_domain.bounds,
                surfaces=tuple(surface.surface_data for surface in self.surfaces),
                max_cell_size=self.background_cell_size,
                boundary_cell_size=self.boundary_cell_size,
                min_cell_size=self.min_cell_size,
                box_refinements=self.refinements,
                patch_refinements=self.patch_refinements,
                domain_patch_names=self.domain.patches.as_tuple(),
                surface_patch_names=tuple(surface.patch for surface in self.surfaces),
                exact_cell_sizes=self.cell_size_anchor is not None,
                root_lattice_spacing=self.background_cell_size if self.exact_sides else None,
                root_lattice_origin=self._lattice_origin,
            )
            # Template points keep their indices through the workflow; the exact
            # coupling sides restore them (``restore_exact_zone``).
            self._template_points = (
                np.asarray(stage_mesh["vertex_position"], dtype=np.float64).copy()
                if self.exact_sides
                else None
            )
            progress.details(
                cells=stage_mesh.get("n_cells"),
                faces=stage_mesh.get("n_faces"),
                points=stage_mesh.get("n_points"),
            )
        generation = stage_mesh["mesh_generation"]
        generation["requested_domain_bounds"] = list(self.requested_domain.bounds)
        generation["resolved_domain_bounds"] = list(self.domain.bounds)
        if self.exact_sides:
            generation["workflow_domain_bounds"] = list(self._workflow_domain.bounds)
        generation["cell_size_anchor"] = self.cell_size_anchor
        generation["resolved_background_cell_size"] = self.background_cell_size
        generation["resolved_box_sizes"] = {
            request.name: self.background_cell_size
            / (2 ** self._size_level(request.cell_size, strict=True))
            for request in self.refinements
        }
        root_box = generation["root_box"]
        root_size = float(root_box[1] - root_box[0])
        patch_levels = generation.get("surface_patch_refinement_levels", {})
        generation["resolved_surface_patch_sizes"] = {
            str(name): root_size / (2 ** int(level)) for name, level in patch_levels.items()
        }
        with mesh_stage("surface topology check") as progress:
            topology_trace = _verify_cfmesh_surface_topology(stage_mesh)
            progress.details(changes=topology_trace["changes"])
        stage_mesh["mesh_generation"]["surface_topology"] = topology_trace
        stage_mesh["mesh_generation"]["workflow_checkpoint"] = stop_after

        def reached(stage: str) -> bool:
            stages = self.supported_workflow_stages
            return stages.index(stop_after) >= stages.index(stage)

        if not reached("surfaceTopology"):
            return stage_mesh
        stage_mesh["mesh_generation"]["surface_topology_changes"] = topology_trace["changes"]
        surface_arguments = {
            "domain": self._workflow_domain.bounds,
            "domain_patch_names": self.domain.patches.as_tuple(),
            "surface_triangles": tuple(self._region_triangles),
            "surface_patch_names": tuple(self._region_surfaces),
        }
        if reached("surfaceProjection"):
            with mesh_stage("surface projection"):
                project_cfmesh_template(stage_mesh, **surface_arguments)
        if reached("patchAssignment"):
            with mesh_stage("patch assignment"):
                assign_cfmesh_patches(
                    stage_mesh, **surface_arguments, patch_groups=self._region_groups
                )
        if reached("edgeExtraction"):
            with mesh_stage("edge extraction"):
                extract_cfmesh_edges(stage_mesh, patch_groups=self._region_groups)
            with mesh_stage("patch point remapping"):
                edge_mapper, surface_untangler = remap_cfmesh_patch_points(
                    stage_mesh, **surface_arguments
                )
            with mesh_stage("surface optimisation"):
                optimise_cfmesh_surface(
                    stage_mesh,
                    map_edge_points=edge_mapper,
                    untangle_surface=surface_untangler,
                )
            if reached("boundaryLayerGeneration"):
                with mesh_stage("wrapper layer generation"):
                    add_cfmesh_wrapper_layer(stage_mesh, patch_groups=self._region_groups)
            if reached("meshOptimisation"):
                with mesh_stage("mesh optimisation"):
                    optimise_cfmesh_mesh(
                        stage_mesh,
                        map_edge_points=edge_mapper,
                        untangle_surface=surface_untangler,
                    )
        return stage_mesh

    def _apply_exact_sides(self, mesh_data: MeshData) -> MeshData:
        """Restore the template lattice at the exact sides and clip to the requested box."""
        if self._template_points is None:
            raise RuntimeError("Exact coupling sides require the octree-template points")
        bounds = np.asarray(self.domain.bounds, dtype=np.float64)
        with mesh_stage("coupling box") as progress:
            restored = restore_exact_zone(
                mesh_data,
                self._template_points,
                bounds,
                self.exact_sides,
                self.crossed_sides,
                self.background_cell_size,
            )
            generation = mesh_data["mesh_generation"]
            clipped = clip_to_box(
                mesh_data,
                bounds,
                self.exact_sides,
                self.domain.patches.as_tuple(),
                self.background_cell_size,
            )
            clipped["mesh_generation"] = generation
            generation["coupling_box"] = {
                "coupling_patches": list(self.domain.patches.coupling),
                "exact_sides": [int(side) for side in self.exact_sides],
                "crossed_sides": [int(side) for side in self.crossed_sides],
                "margin_cells": MARGIN_CELLS,
                "exact_layers": EXACT_LAYERS,
                "blend_layers": BLEND_LAYERS,
                **restored,
            }
            progress.details(cells=clipped["n_cells"], **restored)
        return clipped

    def _finalize_cfmesh_mesh(self, mesh_data: MeshData) -> MeshData:
        """Name, validate, and report the completed cfMesh-style mesh."""
        surface_names = {surface.patch for surface in self.surfaces}
        domain_names = set(self.domain.patches.as_tuple())
        for patch in mesh_data["boundary"]:
            name = str(patch["name"])
            if name in surface_names:
                patch["type"] = "wall"
            elif name in domain_names:
                patch["type"] = "patch"
            else:
                raise ValueError(f"cfMesh workflow produced unknown boundary patch {name!r}")

        # Template generation deliberately removes leaves carrying boundary
        # surface data.  A background size that consumes a thin domain can
        # otherwise erase an entire outer plane while still leaving a locally
        # refined island that looks like a mesh.  Never publish that truncated
        # topology as the requested BoxDomain.
        patch_by_name = {str(patch["name"]): patch for patch in mesh_data["boundary"]}
        missing_domain = [
            name
            for name in self.domain.patches.as_tuple()
            if name not in patch_by_name or int(patch_by_name[name]["n_faces"]) == 0
        ]
        if missing_domain:
            spans = [
                self.domain.bounds[2 * axis + 1] - self.domain.bounds[2 * axis] for axis in range(3)
            ]
            raise ValueError(
                "cfMesh template did not preserve the complete BoxDomain; empty outer "
                f"patches: {missing_domain}. Reduce max_cell_size relative to the "
                f"thinnest domain span ({min(spans):g})."
            )

        # These are construction-only addressing arrays.  They are not part
        # of the solver-native public mesh and can retain hundreds of
        # megabytes on the reference grid if left attached to the result.
        mesh_data.pop("_cfmesh_octree_leaves", None)
        mesh_data.pop("_cfmesh_cell_face_order", None)
        mesh_data.pop("_cfmesh_boundary_column_inner", None)
        mesh_data["mesh_generation"]["method"] = "cartesian_cfmesh"
        quality, geometry = _quality_snapshot(mesh_data)
        if self.exact_sides:
            mesh_data["mesh_generation"]["coupling_box"]["validation"] = validate_exact_sides(
                mesh_data,
                geometry,
                np.asarray(self.domain.bounds, dtype=np.float64),
                self.exact_sides,
                self.crossed_sides,
                self.domain.patches.as_tuple(),
                self.background_cell_size,
            )
        surface_conformance: dict[str, dict[str, float | int]] = {}
        for surface in self.surfaces:
            if surface.kind == "box":
                continue
            wall = validate_wall_vertex_conformance(
                mesh_data,
                surface.triangles,
                surface.patch,
            )
            centres = validate_no_fluid_cell_centres_inside_surface(
                geometry["cell_centre"],
                surface.triangles,
                self.inside_centre_tolerance * self._finest_cell_size_at(surface),
            )
            surface_conformance[surface.patch] = {**wall, **centres}
        quality["surface_conformance"] = surface_conformance
        quality["surface_distance"] = _surface_distance_snapshot(mesh_data, self.surfaces)
        recovery = RecoveryDiagnostics.from_mesh(mesh_data)
        optimisation = OptimisationDiagnostics.from_quality(quality)
        sizes = self._cfmesh_size_reports()
        diagnostics = {
            "quality": quality,
            "recovery": recovery.as_dict(),
            "optimisation": optimisation.as_dict(),
            "surface_count": len(self.surfaces),
            "surface_patches": tuple(surface.patch for surface in self.surfaces),
            "surface_may_cross_domain_boundary": self.surface_may_cross_domain_boundary,
            "refinement_count": len(self.refinements),
            "cell_types": _cell_type_counts(mesh_data),
        }
        self._report = GenerationReport(
            method="cartesian_cfmesh",
            sizes=sizes,
            boundary_patches=tuple(patch["name"] for patch in mesh_data["boundary"]),
            surface_hashes=tuple(surface.sha256 for surface in self.surfaces),
            diagnostics=diagnostics,
        )
        mesh_data["mesh_generation"].update(
            {
                "requested_sizes": [size.as_dict() for size in sizes],
                "cartesian_report": self._report.as_dict(),
                "cell_types": diagnostics["cell_types"],
            }
        )
        generation = mesh_data["mesh_generation"]
        root_box = generation.get("root_box")
        global_level = generation.get("global_refinement_level")
        boundary_level = generation.get("boundary_refinement_level")
        if root_box is not None and global_level is not None:
            root_size = float(root_box[1] - root_box[0])
            generated_background = root_size / (2 ** int(global_level))
            if not math.isclose(
                generated_background,
                self.background_cell_size,
                rel_tol=1e-12,
                abs_tol=1e-14,
            ):
                raise RuntimeError("Cartesian template changed the resolved background spacing")
            if boundary_level is not None:
                generation["resolved_boundary_cell_size"] = root_size / (2 ** int(boundary_level))
        return mesh_data

    def build(
        self,
        *,
        stop_after: str | None = None,
        on_generated: Callable[[MeshData], None] | None = None,
    ) -> MeshData:
        """Build, validate, name, and return native face-based mesh data.

        Parameters
        ----------
        stop_after : str or None
            Optional native workflow stage at which to return intermediate
            mesh data for diagnostics. The default runs through final wall
            conformance and quality validation.
        on_generated : callable or None
            Callback receiving generated native mesh data before final
            conformance. It is intended for diagnostics and should not mutate
            the mesh in place.

        Returns
        -------
        MeshData
            Native face-based mesh with vertices, faces, owner/neighbour
            indices, boundary ranges, counts, and generation diagnostics.
            Coordinates and lengths use metres.

        Raises
        ------
        ValueError, RuntimeError
            If extraction, topology, surface conformance, or quality
            validation fails.

        Notes
        -----
        ``on_generated`` receives the completed native workflow mesh before
        OpenONDA's stricter final wall-conformance state update.  It is intended
        for durable diagnostics: a rejected projection must not make the
        generated grid disappear.
        """
        if stop_after is not None:
            mesh_data = self._run_cfmesh_workflow(stop_after)
            _merge_feature_regions(mesh_data, self._region_surfaces)
            if self.exact_sides and stop_after == "meshOptimisation":
                # Completed workflow prefixes (used by the extruded mesher) carry
                # the exact coupling sides; earlier diagnostic checkpoints keep
                # the enlarged workflow domain.
                mesh_data = self._apply_exact_sides(mesh_data)
            mesh_data["boundary_neighbour_cell"] = unpaired_boundary_cells(mesh_data["n_faces"])
            if on_generated is not None:
                on_generated(mesh_data)
            return mesh_data
        mesh_data = self._run_cfmesh_workflow("meshOptimisation")
        if on_generated is not None:
            on_generated(mesh_data)
        with mesh_stage("wall constraint"):
            constrain_wall_points(
                mesh_data,
                self._workflow_domain,
                self.surfaces,
                self._region_surfaces,
                self._triangle_regions,
            )
            _merge_feature_regions(mesh_data, self._region_surfaces)
        if self.exact_sides:
            mesh_data = self._apply_exact_sides(mesh_data)
        with mesh_stage("final mesh validation") as progress:
            finalized = self._finalize_cfmesh_mesh(mesh_data)
            progress.details(
                cells=finalized.get("n_cells"),
                faces=finalized.get("n_faces"),
                points=finalized.get("n_points"),
            )
        finalized["boundary_neighbour_cell"] = unpaired_boundary_cells(finalized["n_faces"])
        return finalized


__all__ = ["CartesianMesher"]
