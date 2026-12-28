# SPDX-License-Identifier: GPL-3.0-or-later
"""Report of one build of the Cartesian mesher."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ..data import GeometryData, MeshData
from ..topology import pack_face_nodes
from ..validation import (
    validate_cell_area_closure,
    validate_geometry,
    validate_single_fluid_component,
    validate_topology,
)


@dataclass(frozen=True, slots=True)
class SizeReport:
    """Requested cell size and the size of the octree cells that serve it.

    Overlapping requests, the 2:1 transition between levels, the projection onto
    the surface and the wall layer change the sizes of the final cells.

    Parameters
    ----------
    name : str
        Name of the request, such as ``"background"`` or ``"patch:wall"``.
    requested, effective : float
        Requested and octree cell size in m; the octree cells are not larger.
    level : int
        Number of times the background cell size is halved.
    """

    name: str
    requested: float
    effective: float
    level: int


@dataclass(frozen=True, slots=True)
class GenerationReport:
    """Sizes, patches, surfaces and quality of a generated mesh.

    Parameters
    ----------
    method : str
        Name of the mesh generation method.
    sizes : tuple of SizeReport
        Requested cell sizes.
    boundary_patches : tuple of str
        Patches in the order of their faces.
    surface_hashes : tuple of str
        SHA-256 digests of the surface files.
    diagnostics : dict
        Measured quality of the mesh and its numbers of cells by type.
    """

    method: str
    sizes: tuple[SizeReport, ...]
    boundary_patches: tuple[str, ...]
    surface_hashes: tuple[str, ...]
    diagnostics: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        """Return a copy that can be written as JSON."""
        return asdict(self)


def measure_quality(mesh_data: MeshData, geometry: GeometryData) -> dict[str, Any]:
    """Check a finished mesh and return its quality and the area in m^2 of each patch.

    Raises
    ------
    MeshValidationError
        If the connectivity or the geometry of the mesh is not valid.
    """
    quality = {
        **validate_topology(mesh_data),
        **validate_geometry(mesh_data, geometry),
        **validate_cell_area_closure(mesh_data, geometry),
        **validate_single_fluid_component(mesh_data),
        "patch_areas": {},
    }
    for patch in mesh_data["boundary"]:
        first, last = patch["start_face"], patch["start_face"] + patch["n_faces"]
        quality["patch_areas"][patch["name"]] = float(geometry["face_area"][first:last].sum())
    return quality


def count_cell_types(mesh_data: MeshData) -> dict[str, int]:
    """Count the hexahedra, the other cells and the cells of the wall layer."""
    n_cells, neighbours = mesh_data["n_cells"], mesh_data["neighbours"]
    cells = np.concatenate((mesh_data["owners"], neighbours))
    is_quad = np.diff(pack_face_nodes(mesh_data["faces"])[1]) == 4
    is_quad = np.concatenate((is_quad, is_quad[: len(neighbours)]))
    n_sides = np.bincount(cells, minlength=n_cells)
    n_quads = np.bincount(cells[is_quad], minlength=n_cells)
    n_hexahedra = int(np.count_nonzero((n_sides == 6) & (n_quads == 6)))
    return {
        "hexahedra": n_hexahedra,
        "polyhedra": n_cells - n_hexahedra,
        "boundary_layer_cells": int(np.count_nonzero(mesh_data["boundary_layer_index"] >= 0)),
    }


__all__ = ["GenerationReport", "SizeReport"]
