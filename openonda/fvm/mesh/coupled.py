"""Pairing of the faces of cyclic patches, across which the flow is periodic."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree  # pyrefly: ignore[missing-module-attribute]

from .data import BoundaryPatchData, GeometryData, MeshData, patch_slices
from .validation import MeshValidationError


def _is_cyclic(patch: BoundaryPatchData) -> bool:
    return patch.get("velocity_type") == "cyclic" and patch.get("pressure_type") == "cyclic"


def _cyclic_partner(
    patch: BoundaryPatchData, patches: dict[str, BoundaryPatchData]
) -> BoundaryPatchData:
    """Return the patch that a cyclic patch is paired with, after checking both."""
    name, other_name = patch["name"], patch.get("neighbour_patch")
    if not _is_cyclic(patch):
        raise MeshValidationError(
            f"Cyclic patch {name!r} must use cyclic for both velocity and pressure"
        )
    if not other_name:
        raise MeshValidationError(f"Cyclic patch {name!r} names no neighbour patch")
    if other_name not in patches:
        raise MeshValidationError(f"Cyclic patch {name!r} names unknown neighbour {other_name!r}")
    other = patches[other_name]
    if not _is_cyclic(other):
        raise MeshValidationError(
            f"Cyclic neighbour {other_name!r} must use cyclic for velocity and pressure"
        )
    if other.get("neighbour_patch") != name:
        raise MeshValidationError(
            f"Cyclic patches {name!r} and {other_name!r} do not name each other"
        )
    if other["n_faces"] != patch["n_faces"]:
        raise MeshValidationError(
            f"Cyclic patches {name!r} and {other_name!r} have different face counts"
        )
    return other


def _match_faces(
    faces: slice, other_faces: slice, geo_data: GeometryData, tolerance: float, names: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return the face paired with each of ``faces`` and the translation from it to them."""
    centre, area = geo_data["face_centre"], geo_data["face_area"]
    area_vector = geo_data["face_area_vector"]
    shift = np.mean(centre[faces], axis=0) - np.mean(centre[other_faces], axis=0)
    distance, match = cKDTree(centre[other_faces] + shift).query(centre[faces])
    if len(np.unique(match)) != len(match) or np.any(distance > tolerance):
        raise MeshValidationError(f"Cyclic faces on {names} do not match by translation")
    paired = other_faces.start + match
    if not np.allclose(area[faces], area[paired], rtol=1.0e-8, atol=tolerance**2):
        raise MeshValidationError(f"Cyclic face areas differ on {names}")
    if not np.allclose(area_vector[faces], -area_vector[paired], rtol=1.0e-8, atol=tolerance**2):
        raise MeshValidationError(f"Cyclic face normals are not opposite on {names}")
    return paired, shift


def connect_cyclic_cells(mesh_data: MeshData, geo_data: GeometryData, faces: np.ndarray) -> None:
    """Write the connection vectors and interpolation weights of paired cyclic ``faces``."""
    centre, owner = geo_data["cell_centre"], mesh_data["owners"][faces]
    image = centre[mesh_data["boundary_neighbour_cell"][faces]]
    connection = image + geo_data["boundary_translation"][faces] - centre[owner]
    normal = geo_data["face_area_vector"][faces] / geo_data["face_area"][faces, np.newaxis]
    owner_distance = np.sum((geo_data["face_centre"][faces] - centre[owner]) * normal, axis=1)
    geo_data["cell_connection_vector"][faces] = connection
    geo_data["face_interpolation_weight"][faces] = owner_distance / np.sum(
        connection * normal, axis=1
    )


def configure_cyclic_boundaries(mesh_data: MeshData, geo_data: GeometryData) -> None:
    """Pair the faces of the cyclic patches and connect the cells across them, in place.

    Two paired patches differ by a translation. Each of their faces gets its
    paired face and the cell behind that, the translation, and the connection
    vector and interpolation weight of an interior face.

    Parameters
    ----------
    mesh_data, geo_data : MeshData, GeometryData
        Mesh with the boundary conditions of its patches, and its geometry.

    Raises
    ------
    MeshValidationError
        If a cyclic patch has no valid partner or their faces do not match.
    """
    n_faces = mesh_data["n_faces"]
    paired_faces = np.full(n_faces, -1, dtype=np.int32)
    translation = np.zeros((n_faces, 3))
    patches = {patch["name"]: patch for patch in mesh_data["boundary"]}
    extent = float(np.ptp(mesh_data["vertex_position"], axis=0).max())
    tolerance = max(1.0e-10, 1.0e-8 * max(extent, 1.0))
    for name, patch in patches.items():
        if "cyclic" not in (patch.get("velocity_type"), patch.get("pressure_type")):
            continue
        other = _cyclic_partner(patch, patches)
        if patch["n_faces"]:
            faces, _ = patch_slices(patch, mesh_data)
            other_faces, _ = patch_slices(other, mesh_data)
            paired_faces[faces], translation[faces] = _match_faces(
                faces, other_faces, geo_data, tolerance, f"{name!r} and {other['name']!r}"
            )

    coupled = np.flatnonzero(paired_faces >= 0)
    paired_cells = np.full(n_faces, -1, dtype=np.int32)
    paired_cells[coupled] = mesh_data["owners"][paired_faces[coupled]]
    mesh_data["boundary_pair_face"] = paired_faces
    mesh_data["boundary_neighbour_cell"] = paired_cells
    geo_data["boundary_translation"] = translation
    # The pairs add entries to the assembled matrices.
    mesh_data.pop("_fvm_csr_pattern", None)
    connect_cyclic_cells(mesh_data, geo_data, coupled)
    weight = geo_data["face_interpolation_weight"][coupled]
    if not np.all((weight > 0.0) & (weight < 1.0)):
        raise MeshValidationError("Cyclic interpolation weights must lie strictly inside (0, 1)")
