"""Velocity on a coupling patch: prescribed normal velocity and tangential normal gradient.

The condition ``U_f . n = u_n`` and ``P dU/dn = g`` with ``P = I - n n`` follows
Billuart et al. (2023), Eqs. (11)-(12). It holds on every face whatever the
flow direction, so the flow may enter, leave or reverse anywhere. Prescribing
the whole velocity on inflow faces instead would put the sampling error of the
particle velocity into the boundary cells as a vorticity sheet.
"""

from __future__ import annotations

import numpy as np

from ..mesh.data import BoundaryPatchData, GeometryData, MeshData, patch_slices
from .least_squares import boundary_stencil


def tangential_offset_increment(
    velocity: np.ndarray,
    mesh_data: MeshData,
    geo_data: GeometryData,
    faces: slice,
    normals: np.ndarray,
) -> np.ndarray | None:
    """Return the velocity change over the tangential offset of each face centre.

    The offset ``r - (r . n) n`` of the vector ``r`` from the owner centre to the
    face centre is zero on an orthogonal cell; ``None`` stands for no offset on
    any face. The gradient uses cell values only, so the result does not depend
    on the boundary values. The halo velocities must be current.
    """
    owner_to_face = geo_data["cell_connection_vector"][faces]
    normal_distance = np.einsum("fi,fi->f", owner_to_face, normals)
    offset = owner_to_face - normal_distance[:, np.newaxis] * normals
    # Smaller offsets are round-off.
    skewed = np.linalg.norm(offset, axis=1) > 1e-12 * np.linalg.norm(owner_to_face, axis=1)
    if not np.any(skewed):
        return None
    stencil = boundary_stencil(mesh_data, geo_data, faces.start + np.flatnonzero(skewed))
    if np.any(stencil.unresolved(offset[skewed])):
        raise ValueError("The cells next to a coupling patch do not resolve its tangential offset")
    increment = np.zeros_like(offset)
    increment[skewed] = stencil.increment(velocity, offset[skewed])
    return increment


def update_mixed_velocity_boundary(
    velocity: np.ndarray,
    boundary: BoundaryPatchData,
    mesh_data: MeshData,
    geo_data: GeometryData,
) -> None:
    """Set the ghost velocities of a ``mixed_velocity`` patch in place.

    The owner velocity is carried to the face with the prescribed normal gradient
    of the tangential velocity and, on skewed cells, with the change over the
    tangential offset; the prescribed value then replaces its normal component.
    """
    faces, ghosts = patch_slices(boundary, mesh_data)
    normals = geo_data["face_area_vector"][faces]
    normals = normals / np.linalg.norm(normals, axis=1)[:, np.newaxis]
    distance = np.einsum("fi,fi->f", geo_data["cell_connection_vector"][faces], normals)
    face_velocity = (
        velocity[mesh_data["owners"][faces]]
        + distance[:, np.newaxis] * boundary["tangential_velocity_normal_gradient_field"]
    )
    increment = tangential_offset_increment(velocity, mesh_data, geo_data, faces, normals)
    if increment is not None:
        face_velocity += increment
    missing = boundary["normal_velocity_field"] - np.einsum("fi,fi->f", face_velocity, normals)
    velocity[ghosts] = face_velocity + missing[:, np.newaxis] * normals
