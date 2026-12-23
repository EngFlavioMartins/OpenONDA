"""Reuse of the stored mesh of a case.

A stored mesh is reused when it was built from the same specification: sizes,
domain, refinements and content of the surface files. The solver and library
versions that built it do not matter. A run whose specification differs from
that of its stored mesh stops, and ``OPENONDA_REMESH=1`` in the environment
builds the mesh again.

Every generated mesh carries the digest of its specification and a full digest,
which adds the source files that make the mesh and the versions of the numerical
libraries. Modules that only store, partition or log a mesh are not part of it.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from typing import TypeGuard
from zipfile import BadZipFile

import numba
import numpy as np
import scipy
import vtk

from ..io.mesh_storage import load_native_mesh
from .cartesian.config import (
    BoxDomain,
    BoxPatches,
    BoxRefinement,
    PatchRefinement,
    STLSurface,
)
from .cartesian.extrusion import ExtrudedCartesianMesher
from .cartesian.mesher import CartesianMesher
from .data import MeshData
from .progress import mesh_event

# Environment variable that asks to build stored meshes again.
REMESH_VARIABLE = "OPENONDA_REMESH"

_OPENONDA_ROOT = Path(__file__).resolve().parents[2]
_MESH_SOURCES = (
    "fvm/mesh/data.py",
    "fvm/mesh/geometry.py",
    "fvm/mesh/subset.py",
    "fvm/mesh/surface_classification.py",
    "fvm/mesh/topology.py",
    "fvm/mesh/triangulated_surface.py",
    "fvm/mesh/validation.py",
    "fvm/io/mesh_storage.py",
    "fvm/io/vtk_exporter.py",
    "core/_numba.py",
)


class StoredMeshMismatchError(RuntimeError):
    """The stored mesh of a case was built from another specification."""


def meshing_source_files() -> tuple[Path, ...]:
    """Return the source files that enter the full digest, in hashing order."""
    cartesian = sorted((_OPENONDA_ROOT / "fvm/mesh/cartesian").glob("*.py"))
    return (*cartesian, *(_OPENONDA_ROOT / name for name in _MESH_SOURCES))


def can_reuse_mesh(mesher: object) -> TypeGuard[CartesianMesher | ExtrudedCartesianMesher]:
    """Whether the specification describes all inputs of ``mesher``.

    Subclasses may use inputs that the specification does not hold.
    """
    if type(mesher) is ExtrudedCartesianMesher:
        return (
            can_reuse_mesh(mesher.source)
            and type(mesher.domain) is BoxDomain
            and type(mesher.domain.patches) is BoxPatches
        )
    if type(mesher) is not CartesianMesher:
        return False
    return (
        all(
            type(domain) is BoxDomain and type(domain.patches) is BoxPatches
            for domain in (mesher.domain, mesher.requested_domain)
        )
        and all(type(surface) is STLSurface for surface in mesher.surfaces)
        and all(type(value) is BoxRefinement for value in mesher.refinements)
        and all(type(value) is PatchRefinement for value in mesher.patch_refinements)
    )


def _specification(mesher: CartesianMesher | ExtrudedCartesianMesher) -> dict[str, object]:
    """Return the inputs of a mesher as JSON data."""
    if isinstance(mesher, ExtrudedCartesianMesher):
        return {
            "type": "extruded",
            "source": _specification(mesher.source),
            "domain": asdict(mesher.domain),
            "levels": tuple(float(value) for value in mesher.levels),
        }
    data = {
        name: getattr(mesher, name)
        for name in (
            "max_cell_size",
            "boundary_cell_size",
            "min_cell_size",
            "cell_size_anchor",
            "surface_may_cross_domain_boundary",
            "inside_centre_tolerance",
        )
    }
    data["type"] = "cartesian"
    data["domain"] = asdict(mesher.domain)
    data["requested_domain"] = asdict(mesher.requested_domain)
    data["surfaces"] = [
        {"sha256": surface.sha256, "patch": surface.patch} for surface in mesher.surfaces
    ]
    data["refinements"] = [asdict(value) for value in mesher.refinements]
    # Stored meshes without a layer thickness have no such entry in their specification.
    data["patch_refinements"] = [
        {name: value for name, value in asdict(item).items() if name != "thickness" or value}
        for item in mesher.patch_refinements
    ]
    return data


def _specification_bytes(mesher: CartesianMesher | ExtrudedCartesianMesher) -> bytes:
    """Return the specification of a mesher in a unique form."""
    if not can_reuse_mesh(mesher):
        raise TypeError("Only an unmodified Cartesian mesher and its inputs have a mesh digest")
    return json.dumps(_specification(mesher), sort_keys=True, allow_nan=False).encode()


def meshing_specification_hash(mesher: CartesianMesher | ExtrudedCartesianMesher) -> str:
    """Return the digest of the specification: sizes, domain, refinements and surfaces."""
    return hashlib.sha256(b"meshing-specification-v1" + _specification_bytes(mesher)).hexdigest()


def meshing_input_hash(mesher: CartesianMesher | ExtrudedCartesianMesher) -> str:
    """Return the full digest: specification, source files and library versions."""
    digest = hashlib.sha256(_specification_bytes(mesher))
    for path in meshing_source_files():
        digest.update(path.relative_to(_OPENONDA_ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    for library in (np, numba, scipy, vtk):
        digest.update(f"{library.__name__}=={library.__version__}".encode())
    return digest.hexdigest()


def remesh_requested() -> bool:
    """Whether the environment asks to build stored meshes again."""
    return os.environ.get(REMESH_VARIABLE, "").strip().lower() in {"1", "true", "yes", "on"}


def build_or_load_cached_mesh(
    mesher: CartesianMesher | ExtrudedCartesianMesher, path: Path
) -> tuple[MeshData, bool]:
    """Return the mesh of a case and whether it was loaded from ``path``.

    A file that cannot be read is replaced by a new mesh.

    Raises
    ------
    StoredMeshMismatchError
        If the stored mesh has another specification or records none, and no new
        mesh is asked for.
    """
    input_hash = meshing_input_hash(mesher)
    specification_hash = meshing_specification_hash(mesher)
    if path.is_file() and not remesh_requested():
        try:
            mesh = load_native_mesh(path)
        except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile):
            mesh = None
        if mesh is not None:
            if mesh.get("meshing_input_hash") == input_hash:
                mesh_event("mesh cache hit", path=path.resolve(), cells=mesh["n_cells"])
                return mesh, True
            if mesh.get("meshing_specification_hash") == specification_hash:
                mesh_event(
                    "mesh cache hit, built by another solver or library version",
                    path=path.resolve(),
                    cells=mesh["n_cells"],
                )
                return mesh, True
            raise StoredMeshMismatchError(
                f"The stored mesh {path} was built from another mesher specification, or by a "
                f"solver too old to record one. Set {REMESH_VARIABLE}=1 to rebuild it, or move "
                "it away."
            )
    mesh = mesher.build()
    mesh["meshing_input_hash"] = input_hash
    mesh["meshing_specification_hash"] = specification_hash
    return mesh, False
