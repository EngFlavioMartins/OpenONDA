"""Boundary pressure that leaves a prescribed face flux unchanged.

On a patch with a prescribed velocity the normal pressure gradient follows from
the momentum equation at the face: the pressure-free flux ``(H/A)_f . S`` minus
``D |S| dp/dn`` has to equal the prescribed flux, with ``D = V / a_P``.
"""

from __future__ import annotations

import numpy as np

from ..mesh.data import BoundaryPatchData, GeometryData, MeshData, patch_slices
from ..schemes.boundaries import BoundaryStrategy, boundary_strategy
from . import gradients
from .boundary_reconstruction import boundary_owner_gradient, boundary_resolved_displacement


def _fixed_flux_patches(boundaries: list[BoundaryPatchData]) -> list[BoundaryPatchData]:
    """Return the patches with the ``fixed_flux_pressure`` condition."""
    return [
        patch
        for patch in boundaries
        if boundary_strategy(patch["pressure_type"], "kinematic_pressure")
        is BoundaryStrategy.FIXED_FLUX_PRESSURE
    ]


def pressure_free_boundary_flux(
    h_over_a: np.ndarray,
    velocity: np.ndarray,
    pressure_gradient: np.ndarray,
    pressure_coefficient: np.ndarray,
    mesh_data: MeshData,
    geo_data: GeometryData,
    boundaries: list[BoundaryPatchData],
) -> np.ndarray | None:
    """Extrapolate the pressure-free velocity to the ``fixed_flux_pressure`` faces.

    The extrapolation uses the least-squares gradient of the cell and halo
    values, so it depends neither on the boundary values nor on the order of the
    patches. In a layer one cell thick these values leave a direction
    undetermined; only there the boundary values of the predictor complete the
    gradient.

    Parameters
    ----------
    h_over_a : numpy.ndarray, shape (n_cells, 3)
        Velocity without its pressure-gradient part in m/s.
    velocity : numpy.ndarray, shape (n_cells + n_boundary_faces, 3)
        Predicted velocity in m/s.
    pressure_gradient : numpy.ndarray, shape (n_cells + n_boundary_faces, 3)
        Gradient of the kinematic pressure of the predictor in m/s^2.
    pressure_coefficient : numpy.ndarray, shape (n_cells, 1) or (n_cells, 3)
        Cell volume over the momentum diagonal in s.
    mesh_data, geo_data : dict
        Mesh topology and geometry.
    boundaries : list of dict
        Boundary patches with their pressure conditions.

    Returns
    -------
    numpy.ndarray, shape (n_faces,), or None
        Flux in m^3/s on the faces of these patches, zero elsewhere; ``None``
        without such a patch.
    """
    patches = _fixed_flux_patches(boundaries)
    if not patches:
        return None
    all_faces = np.arange(mesh_data["n_faces"])
    faces = np.concatenate([all_faces[patch_slices(patch, mesh_data)[0]] for patch in patches])
    owners = mesh_data["owners"]
    displacement = geo_data["cell_connection_vector"][faces]
    gradient = boundary_owner_gradient(h_over_a, mesh_data, geo_data, faces)
    face_velocity = h_over_a[owners[faces]] + np.einsum("fji,fj->fi", gradient, displacement)

    unresolved = displacement - boundary_resolved_displacement(
        mesh_data, geo_data, faces, displacement
    )
    missing = (
        np.linalg.norm(unresolved, axis=1) > 1e-8 * np.linalg.norm(displacement, axis=1) + 1e-13
    )
    if np.any(missing):
        n_cells, n_interior = mesh_data["n_cells"], mesh_data["n_interior_faces"]
        boundary_h_over_a = (
            velocity[n_cells:]
            + pressure_coefficient[owners[n_interior:]] * pressure_gradient[n_cells:]
        )
        gradient = boundary_owner_gradient(
            np.concatenate([h_over_a, boundary_h_over_a]),
            mesh_data,
            geo_data,
            faces[missing],
            include_physical_ghosts=True,
            displacements=unresolved[missing],
        )
        face_velocity[missing] += np.einsum("fji,fj->fi", gradient, unresolved[missing])
    result = np.zeros(mesh_data["n_faces"])
    result[faces] = np.einsum("ij,ij->i", face_velocity, geo_data["face_area_vector"][faces])
    return result


def update_fixed_flux_pressure(
    kinematic_pressure: np.ndarray,
    pressure_gradient: np.ndarray,
    velocity: np.ndarray,
    pressure_coefficient: np.ndarray,
    pressure_free_flux: np.ndarray | None,
    mesh_data: MeshData,
    geo_data: GeometryData,
    boundaries: list[BoundaryPatchData],
) -> np.ndarray:
    """Set the ghost pressure of the ``fixed_flux_pressure`` patches in place.

    Each ghost value is the owner value plus the difference that turns
    ``pressure_free_flux`` into the flux of the boundary velocity. The
    difference is also kept in the patch for later ghost updates.

    Returns
    -------
    numpy.ndarray, shape (n_cells + n_boundary_faces, 3)
        Gradient of the updated pressure, recomputed on all ranks if any rank
        has such a patch and otherwise ``pressure_gradient`` itself.
    """
    patches = _fixed_flux_patches(boundaries)
    updated = bool(patches)
    parallel = mesh_data.get("_parallel_context")
    if parallel is not None:
        updated = parallel.global_max(int(updated)) > 0
    if not updated:
        return pressure_gradient
    for boundary in patches:
        faces, ghosts = patch_slices(boundary, mesh_data)
        owner_cells = mesh_data["owners"][faces]
        area_vector = geo_data["face_area_vector"][faces]
        area = np.linalg.norm(area_vector, axis=1)
        normal = area_vector / area[:, np.newaxis]
        displacement = geo_data["cell_connection_vector"][faces]
        distance = np.einsum("ij,ij->i", displacement, normal)
        owner_gradient = pressure_gradient[owner_cells]
        tangential_gradient = (
            owner_gradient - np.einsum("ij,ij->i", owner_gradient, normal)[:, np.newaxis] * normal
        )
        coefficient = pressure_coefficient[owner_cells]
        normal_coefficient = np.sum(coefficient * normal**2, axis=1)
        if not np.all(np.isfinite(normal_coefficient) & (normal_coefficient > 0.0)):
            raise ValueError("fixed_flux_pressure requires a finite positive momentum diagonal")
        prescribed_flux = np.einsum("ij,ij->i", velocity[ghosts], area_vector)
        normal_gradient = (
            (pressure_free_flux[faces] - prescribed_flux) / area
            - np.sum(coefficient * normal * tangential_gradient, axis=1)
        ) / normal_coefficient
        tangential_displacement = displacement - distance[:, np.newaxis] * normal
        difference = normal_gradient * distance + np.einsum(
            "ij,ij->i", tangential_gradient, tangential_displacement
        )
        boundary["fixed_flux_pressure_delta"] = difference
        kinematic_pressure[ghosts] = kinematic_pressure[owner_cells] + difference
    return gradients.gradient(kinematic_pressure, mesh_data, geo_data)
