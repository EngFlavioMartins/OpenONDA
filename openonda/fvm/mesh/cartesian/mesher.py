# SPDX-License-Identifier: GPL-3.0-or-later
"""Cartesian mesher for the flow around bodies in a box."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict
import math
from typing import Any

import numpy as np

from ..data import MeshData
from ..geometry import compute_mesh_geometry
from ..progress import mesh_stage
from ..topology import unpaired_boundary_cells
from ..triangulated_surface import SurfaceBounds
from ..validation import (
    validate_no_fluid_cell_centres_inside_surface,
    validate_wall_vertex_conformance,
)
from .config import BoxDomain, BoxRefinement, PatchRefinement, STLSurface, positive_size
from .coupling_box import BLEND_LAYERS, EXACT_LAYERS, MARGIN_CELLS, CouplingBox
from .edge_extraction import extract_edges
from .octree import halvings_below, halvings_in_box
from .patch_assignment import PatchMapper, assign_patches, project_to_surface
from .report import GenerationReport, SizeReport, count_cell_types, measure_quality
from .surface_regions import SurfaceRegions, merge_patches, split_side_patches
from .surface_search import PatchSurface
from .template import build_template, validate_first_boundary
from .volume_smoothing import smooth_volume
from .wall_constraint import constrain_wall_points
from .wrapper_layer import add_wrapper_layer

# Stages of the mesh generation, with the names that cfMesh gives them.
_STAGES = (
    "templateGeneration",
    "surfaceTopology",
    "surfaceProjection",
    "patchAssignment",
    "edgeExtraction",
    "boundaryLayerGeneration",
    "meshOptimisation",
)
_METHOD = "cartesian_cfmesh"


def _tuple_of(values: Sequence[Any], kind: type, name: str) -> tuple[Any, ...]:
    """Return ``values`` as a tuple, or raise ``TypeError`` if one is not of a kind."""
    values = tuple(values)
    if not all(isinstance(value, kind) for value in values):
        raise TypeError(f"{name} must contain only {kind.__name__} instances")
    return values


def _check_patch_names(
    domain: BoxDomain,
    surfaces: Sequence[STLSurface],
    patch_refinements: Sequence[PatchRefinement],
) -> None:
    """Require distinct patches of the surfaces, and refinements at existing patches."""
    patches, sides = [surface.patch for surface in surfaces], set(domain.patches.as_tuple())
    if len(set(patches)) != len(patches):
        raise ValueError("surface patch names must be unique")
    if sides.intersection(patches):
        raise ValueError("surface and outer-domain patch names must be distinct")
    refined = [request.patch for request in patch_refinements]
    if len(set(refined)) != len(refined):
        raise ValueError("patch_refinements must target unique patches")
    unknown = sorted(set(refined) - sides.union(patches))
    if unknown:
        raise ValueError(f"patch refinement refers to unknown patches: {unknown}")


def _lies_inside(bounds: SurfaceBounds, box: SurfaceBounds) -> bool:
    """Whether bounds lie inside a box or touch its sides from inside."""
    lower, upper = np.reshape(bounds, (3, 2)).T
    return bool(np.all((lower >= box[::2]) & (upper <= box[1::2])))


def _check_places(
    domain: BoxDomain, surfaces: Sequence[STLSurface], may_cross_domain_boundary: bool
) -> None:
    """Require surfaces inside the domain, or that only overlap it if they may cross its sides."""
    lower, upper = np.reshape(domain.bounds, (3, 2)).T
    for surface in surfaces:
        lowest, highest = np.reshape(surface.bounds, (3, 2)).T
        if may_cross_domain_boundary:
            if not np.all((lower < highest) & (lowest < upper)):
                raise ValueError(f"surface {surface.patch!r} does not overlap domain")
        elif not np.all((lower < lowest) & (highest < upper)):
            raise ValueError(f"surface {surface.patch!r} must lie strictly inside domain")


def _anchored_background(
    anchor: float, max_cell_size: float, requested_sizes: Sequence[float]
) -> float:
    """Return the largest power-of-two multiple of the anchor up to ``max_cell_size``, in m.

    Raises
    ------
    ValueError
        If a requested size exceeds it or is not such a multiple.
    """
    if anchor > max_cell_size:
        raise ValueError("cell_size_anchor must not exceed max_cell_size")
    background = anchor * 2 ** math.floor(math.log2(max_cell_size / anchor) + 1e-12)
    for requested in requested_sizes:
        if requested > background * (1.0 + 1e-12):
            raise ValueError(
                f"cell size {requested:g} exceeds the background cell size {background:g}; "
                "increase max_cell_size to the next power-of-two multiple of cell_size_anchor"
            )
        level = round(math.log2(requested / anchor))
        if level < 0 or not math.isclose(requested / anchor, 2**level, rel_tol=1e-12):
            raise ValueError(
                f"cell size {requested:g} is not a power-of-two multiple of cell_size_anchor "
                f"{anchor:g}"
            )
    return background


def _expanded_to_lattice(
    domain: BoxDomain, cell_size: float, origin: Sequence[float], tolerance: float
) -> BoxDomain:
    """Return the smallest domain around ``domain`` whose sides lie on a lattice of cells.

    A side within ``tolerance`` cells outside a plane of the lattice counts as on it.
    """
    centre = np.asarray(origin)[:, np.newaxis]
    cells = (np.reshape(domain.bounds, (3, 2)) - centre) / cell_size
    cells = np.column_stack((np.floor(cells[:, 0] + tolerance), np.ceil(cells[:, 1] - tolerance)))
    # Adding zero turns -0.0 into 0.0.
    bounds = centre + cell_size * (cells + 0.0)
    return BoxDomain(tuple(bounds.ravel().tolist()), domain.patches)


def _finish(mesh_data: MeshData) -> None:
    """Remove the state that the stages share, and mark all boundary faces as not paired."""
    for name in ("_first_points", "_cell_face_order", "_wrapper_columns"):
        mesh_data.pop(name, None)
    mesh_data["boundary_neighbour_cell"] = unpaired_boundary_cells(mesh_data["n_faces"])


class CartesianMesher:
    """Mesher that fits the cells of an octree to the surfaces of bodies in a box.

    The method is that of cfMesh. The octree cells that no surface touches form
    the first mesh. Its boundary is moved onto the surfaces, gets a layer of
    cells at every wall, and all cells are smoothed. The wall points then return
    exactly to the surfaces, and the finished mesh is checked.

    Parameters
    ----------
    domain : BoxDomain
        Outer box.
    surfaces : tuple of STLSurface
        Surfaces of the bodies.
    max_cell_size : float
        Largest cell size in m, that of the background cells.
    boundary_cell_size : float, optional
        Largest cell size in m at the surfaces and the sides of the box,
        ``max_cell_size`` by default.
    min_cell_size : float, optional
        Smallest cell size in m of the automatic refinement at curved surfaces
        and in narrow gaps, which there is none of by default.
    refinements : tuple of BoxRefinement
        Boxes with smaller cells.
    patch_refinements : tuple of PatchRefinement
        Patches with their own cell size.
    surface_may_cross_domain_boundary : bool, default=False
        Whether a surface may cross the sides of the box. By default it has to
        lie inside.
    cell_size_anchor : float, optional
        Cell size in m of which all requested sizes are power-of-two multiples.
        The cells then have exactly these sizes, the background cells the largest
        such size up to ``max_cell_size``, and the box expands to whole
        background cells from the origin. The surfaces keep their places.
    inside_centre_tolerance : float, default=0.15
        Depth to which the centre of a cell may lie inside a surface, as a
        fraction of the finest cell size there. The wall faces are flat, and
        where the surface curves within one of them they cut into the body.
        A deeper centre stops the build. ``0`` accepts none.

    Attributes
    ----------
    requested_domain, domain : BoxDomain
        Given box, and the box of the mesh, whose sides lie on the lattice.
    background_cell_size : float
        Size of the background cells in m.

    Notes
    -----
    With coupling patches (:class:`BoxPatches`) all sides of the box that no
    surface crosses are plane and have rectangular cells (see
    :mod:`~openonda.fvm.mesh.cartesian.coupling_box`). ``cell_size_anchor`` is
    then ``max_cell_size`` by default, so smaller cells need a given one. The
    octree keeps the lattice that it would have for the box, so an axis with an
    odd number of background cells grows by half a cell at both ends. A surface
    must not cross a coupling side, and has to stay
    ``SURFACE_CLEARANCE_CELLS`` background cells away from every plane side.
    """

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
        if not isinstance(domain, BoxDomain):
            raise TypeError("domain must be a BoxDomain instance")
        if not isinstance(surface_may_cross_domain_boundary, bool):
            raise TypeError("surface_may_cross_domain_boundary must be a bool")
        self.surfaces = _tuple_of(surfaces, STLSurface, "surfaces")
        self.refinements = _tuple_of(refinements, BoxRefinement, "refinements")
        self.patch_refinements = _tuple_of(patch_refinements, PatchRefinement, "patch_refinements")
        if not self.surfaces:
            raise ValueError("surfaces must contain at least one STLSurface")
        _check_patch_names(domain, self.surfaces, self.patch_refinements)
        _check_places(domain, self.surfaces, surface_may_cross_domain_boundary)
        self.surface_may_cross_domain_boundary = surface_may_cross_domain_boundary
        self.inside_centre_tolerance = float(inside_centre_tolerance)
        if not 0.0 <= self.inside_centre_tolerance < 0.5:
            raise ValueError("inside_centre_tolerance must lie in [0, 0.5)")

        self.max_cell_size = positive_size(max_cell_size, "max_cell_size")
        self.boundary_cell_size = self.max_cell_size
        requested_sizes = [box.cell_size for box in (*self.refinements, *self.patch_refinements)]
        if boundary_cell_size is not None:
            self.boundary_cell_size = positive_size(boundary_cell_size, "boundary_cell_size")
            requested_sizes.append(self.boundary_cell_size)
        if self.boundary_cell_size > self.max_cell_size:
            raise ValueError("boundary_cell_size must not exceed max_cell_size")
        self.min_cell_size = min_cell_size
        if min_cell_size is not None:
            self.min_cell_size = positive_size(min_cell_size, "min_cell_size")
            if self.min_cell_size > self.boundary_cell_size:
                raise ValueError("min_cell_size must not exceed boundary_cell_size")

        self.requested_domain = self.domain = domain
        self.background_cell_size = self.max_cell_size
        coupling_sides = domain.patches.coupling_sides()
        if cell_size_anchor is None and coupling_sides:
            cell_size_anchor = self.max_cell_size
        self.cell_size_anchor = cell_size_anchor
        if cell_size_anchor is not None:
            self.cell_size_anchor = positive_size(cell_size_anchor, "cell_size_anchor")
            self.background_cell_size = _anchored_background(
                self.cell_size_anchor, self.max_cell_size, requested_sizes
            )
            if boundary_cell_size is None:
                self.boundary_cell_size = self.background_cell_size
            self.domain = _expanded_to_lattice(
                domain, self.background_cell_size, (0.0, 0.0, 0.0), tolerance=1.0e-12
            )
        for box in self.refinements:
            if not _lies_inside(box.bounds, self.domain.bounds):
                raise ValueError(f"refinement {box.name!r} must lie inside domain")

        # Box in which the mesh is made; plane sides are cut out of a larger one.
        self._coupling_box: CouplingBox | None = None
        self._lattice_origin: list[float] | None = None
        if coupling_sides:
            self._lattice_origin = np.reshape(self.domain.bounds, (3, 2)).mean(axis=1).tolist()
            self.domain = _expanded_to_lattice(
                self.domain, self.background_cell_size, self._lattice_origin, tolerance=1.0e-9
            )
            self._coupling_box = CouplingBox.around(
                self.domain.bounds,
                self.background_cell_size,
                domain.patches.as_tuple(),
                coupling_sides,
                [surface.bounds for surface in self.surfaces],
            )
            self._meshed_domain = BoxDomain(self._coupling_box.enlarged_bounds, domain.patches)
        else:
            self._meshed_domain = BoxDomain(self.domain.bounds, split_side_patches(domain.patches))
        side_names = self._meshed_domain.patches.as_tuple()
        patches = {*side_names, *(surface.patch for surface in self.surfaces)}
        self._regions = SurfaceRegions.of(self.surfaces, self._meshed_domain.bounds, patches)
        self._merged_names = self._regions.merged_names | dict(
            zip(side_names, domain.patches.as_tuple(), strict=True)
        )
        self._report: GenerationReport | None = None

    @property
    def report(self) -> GenerationReport | None:
        """Report of the last complete build, ``None`` before."""
        return self._report

    def effective_cell_size(self, requested: float) -> float:
        """Return the size in m of the octree cells for a requested size at a surface.

        It is the largest size ``background_cell_size / 2**level`` that does not
        exceed ``requested``. The cells in a :class:`BoxRefinement` are smaller
        than requested unless ``cell_size_anchor`` is given.
        """
        return self._size("", positive_size(requested, "requested cell size")).effective

    def _size(self, name: str, requested: float, *, in_box: bool = False) -> SizeReport:
        """Return the size of the octree cells for a request at a surface or in a box."""
        background = self.background_cell_size
        if in_box:
            level = halvings_in_box(background, requested, self.cell_size_anchor is not None)
        else:
            level = halvings_below(background, requested)
        return SizeReport(name, requested, background / 2**level, level)

    def size_reports(self) -> tuple[SizeReport, ...]:
        """Return the sizes of the octree cells for all requests."""
        sizes = [
            self._size("background", self.max_cell_size),
            self._size("boundary", self.boundary_cell_size),
        ]
        if self.min_cell_size is not None:
            sizes.append(self._size("minimum", self.min_cell_size))
        sizes += [self._size(box.name, box.cell_size, in_box=True) for box in self.refinements]
        sizes += [
            self._size(f"patch:{request.patch}", request.cell_size)
            for request in self.patch_refinements
        ]
        return tuple(sizes)

    def _finest_size_at(self, surface: STLSurface) -> float:
        """Return the finest octree cell size in m at a surface.

        This is the size at its patch, or that of a refinement box that meets
        the box around the surface.
        """
        sizes = [
            self._size("", request.cell_size).effective
            for request in self.patch_refinements
            if request.patch == surface.patch
        ] or [self._size("", self.boundary_cell_size).effective]
        lowest, highest = np.reshape(surface.bounds, (3, 2)).T
        for box in self.refinements:
            lower, upper = np.reshape(box.bounds, (3, 2)).T
            if np.all((lower <= highest) & (lowest <= upper)):
                sizes.append(self._size("", box.cell_size, in_box=True).effective)
        return min(sizes)

    def _stages(self) -> Iterator[tuple[str, MeshData]]:
        """Make the mesh step by step; yield the name of each stage and the mesh after it."""
        side_names = self._meshed_domain.patches.as_tuple()
        with mesh_stage("template generation") as progress:
            mesh, tree = build_template(
                domain=self._meshed_domain.bounds,
                side_names=side_names,
                bodies=[surface.surface_data for surface in self.surfaces],
                body_names=[surface.patch for surface in self.surfaces],
                max_cell_size=self.background_cell_size,
                boundary_cell_size=self.boundary_cell_size,
                min_cell_size=self.min_cell_size,
                box_refinements=self.refinements,
                patch_refinements=self.patch_refinements,
                exact_cell_sizes=self.cell_size_anchor is not None,
                lattice_origin=self._lattice_origin,
            )
            progress.details(cells=mesh["n_cells"], faces=mesh["n_faces"], points=mesh["n_points"])
        if self._coupling_box is not None:
            mesh["_first_points"] = mesh["vertex_position"].copy()
        mesh["mesh_generation"].update(
            method=_METHOD,
            requested_domain_bounds=list(self.requested_domain.bounds),
            resolved_domain_bounds=list(self.domain.bounds),
            meshed_domain_bounds=list(self._meshed_domain.bounds),
            cell_size_anchor=self.cell_size_anchor,
            resolved_background_cell_size=self.background_cell_size,
            requested_sizes=[asdict(size) for size in self.size_reports()],
        )
        yield "templateGeneration", mesh

        with mesh_stage("surface topology check"):
            validate_first_boundary(mesh)
        yield "surfaceTopology", mesh

        surface = PatchSurface(
            self._meshed_domain.bounds, side_names, self._regions.triangles, tree
        )
        # The regions of a surface form one wall for the edges and the wall layer.
        walls = tuple(self._regions.patches.values())
        with mesh_stage("surface projection"):
            project_to_surface(mesh, surface)
        yield "surfaceProjection", mesh

        with mesh_stage("patch assignment"):
            assign_patches(mesh, surface, walls)
        yield "patchAssignment", mesh

        with mesh_stage("edge extraction"):
            extract_edges(mesh, patch_groups=walls)
        with mesh_stage("patch point remapping"):
            mapper = PatchMapper(mesh, surface)
            mapper.map_points()
        with mesh_stage("surface optimisation"):
            mapper.smooth()
        yield "edgeExtraction", mesh

        with mesh_stage("wrapper layer generation"):
            add_wrapper_layer(mesh, patch_groups=walls)
        yield "boundaryLayerGeneration", mesh

        with mesh_stage("mesh optimisation"):
            mapper.smooth()
            smooth_volume(mesh)
        yield "meshOptimisation", mesh

    def _generate(self, last_stage: str) -> MeshData:
        """Run the stages up to ``last_stage`` and return their mesh."""
        if last_stage not in _STAGES:
            raise ValueError(f"Unknown stage {last_stage!r}; the stages are {', '.join(_STAGES)}")
        return next(mesh for stage, mesh in self._stages() if stage == last_stage)

    def _cut_to_domain(self, mesh_data: MeshData) -> MeshData:
        """Return the mesh without the cells beyond the plane sides of a coupled domain."""
        box = self._coupling_box
        if box is None:
            return mesh_data
        with mesh_stage("coupling box") as progress:
            restored = box.restore(mesh_data)
            mesh_data = box.clip(mesh_data)
            progress.details(cells=mesh_data["n_cells"], **restored)
        mesh_data["mesh_generation"]["coupling_box"] = {
            "coupling_patches": list(self.domain.patches.coupling),
            "exact_sides": list(box.exact_sides),
            "crossed_sides": list(box.crossed_sides),
            "margin_cells": MARGIN_CELLS,
            "exact_layers": EXACT_LAYERS,
            "blend_layers": BLEND_LAYERS,
            **restored,
        }
        return mesh_data

    def _check(self, mesh_data: MeshData) -> None:
        """Check the finished mesh and record its quality in it and in :attr:`report`."""
        geometry = compute_mesh_geometry(mesh_data)
        quality = measure_quality(mesh_data, geometry)
        generation = mesh_data["mesh_generation"]
        if self._coupling_box is not None:
            validation = self._coupling_box.validate(mesh_data, geometry)
            generation["coupling_box"]["validation"] = validation
        conformance = {}
        for surface in self.surfaces:
            depth = self.inside_centre_tolerance * self._finest_size_at(surface)
            conformance[surface.patch] = {
                **validate_wall_vertex_conformance(mesh_data, surface.triangles, surface.patch),
                **validate_no_fluid_cell_centres_inside_surface(
                    geometry["cell_centre"], surface.triangles, depth
                ),
            }
        quality["surface_conformance"] = conformance
        self._report = GenerationReport(
            method=_METHOD,
            sizes=self.size_reports(),
            boundary_patches=tuple(patch["name"] for patch in mesh_data["boundary"]),
            surface_hashes=tuple(surface.sha256 for surface in self.surfaces),
            diagnostics={"quality": quality, "cell_types": count_cell_types(mesh_data)},
        )
        generation["cartesian_report"] = self._report.as_dict()

    def build(
        self,
        *,
        stop_after: str | None = None,
        on_generated: Callable[[MeshData], object] | None = None,
    ) -> MeshData:
        """Make the mesh and check it.

        Parameters
        ----------
        stop_after : str, optional
            Stage of cfMesh after which the mesh is returned without the return of
            the wall points to the surfaces and without checks:
            ``"templateGeneration"``, ``"surfaceTopology"``, ``"surfaceProjection"``,
            ``"patchAssignment"``, ``"edgeExtraction"``, ``"boundaryLayerGeneration"``
            or ``"meshOptimisation"``. Only after the last one are plane sides cut out.
        on_generated : callable, optional
            Receives the mesh before the wall points return to the surfaces, or
            with ``stop_after`` the returned mesh, so that it can be looked at
            when a later step fails.

        Returns
        -------
        MeshData
            Mesh with coordinates in m. ``mesh_generation`` holds the record of
            all steps.

        Raises
        ------
        ValueError
            If no mesh that fits the surfaces and passes the checks was found.
        """
        if stop_after is not None:
            mesh_data = self._generate(stop_after)
            merge_patches(mesh_data, self._merged_names)
            if stop_after == _STAGES[-1]:
                mesh_data = self._cut_to_domain(mesh_data)
            _finish(mesh_data)
            if on_generated is not None:
                on_generated(mesh_data)
            return mesh_data

        mesh_data = self._generate(_STAGES[-1])
        if on_generated is not None:
            on_generated(mesh_data)
        with mesh_stage("wall constraint"):
            constrain_wall_points(mesh_data, self._meshed_domain, self.surfaces, self._regions)
            merge_patches(mesh_data, self._merged_names)
        mesh_data = self._cut_to_domain(mesh_data)
        for patch in mesh_data["boundary"]:
            if patch["name"] in self._regions.patches:
                patch["type"] = "wall"
        _finish(mesh_data)
        with mesh_stage("final mesh validation"):
            self._check(mesh_data)
        return mesh_data


__all__ = ["CartesianMesher"]
