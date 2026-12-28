"""Boundary ghost values of the velocity and pressure fields.

One rule serves every site that refreshes the velocity ghosts: field
initialisation and restart, the momentum predictor, and the end of each
pressure correction. Per velocity boundary type:

- ``zero_gradient``: the owner-cell value.
- ``inlet_outlet`` and ``freestream``: the owner-cell value on outflow faces and
  the prescribed value on inflow faces. A face is outflow where
  ``_freestream_outflow`` marks it, otherwise where the face flux is not
  negative.
- ``fixed_value``: the prescribed value.
- ``empty`` and ``slip``: the owner-cell velocity without its normal component.
- ``mixed_velocity``: :func:`update_mixed_velocity_boundary`.
- ``cyclic``: the paired owner cell.

The ghost pressure is the owner-cell value, the prescribed value on
``fixed_value`` faces and on the downstream faces of a ``freestream`` patch, the
paired owner cell on ``cyclic`` faces, and the owner-cell value plus the stored
difference on ``fixed_flux_pressure`` faces.
"""

from __future__ import annotations

import numpy as np

from ..mesh.data import BoundaryPatchData, GeometryData, MeshData, patch_slices
from ..schemes.boundaries import BoundaryStrategy, boundary_strategy
from .mixed_velocity_boundary import update_mixed_velocity_boundary


def _prescribed_velocity(boundary: BoundaryPatchData) -> np.ndarray:
    """Return the velocity of a patch, shape ``(3,)`` or one row per face."""
    value = boundary.get("velocity_value_field")
    if value is None:
        value = boundary.get("velocity_value")
    if value is None:
        raise ValueError(f"Velocity boundary {boundary.get('name')!r} has no configured value")
    value = np.asarray(value, dtype=float)
    n_faces = boundary["n_faces"]
    if value.shape not in ((3,), (n_faces, 3)):
        raise ValueError(
            f"The velocity of patch {boundary.get('name')!r} must have shape (3,) or "
            f"({n_faces}, 3), got {value.shape}"
        )
    return value


def _remove_normal_component(
    owner_velocity: np.ndarray, face_area_vector: np.ndarray
) -> np.ndarray:
    """Return ``owner_velocity`` without its normal component; degenerate faces keep it."""
    magnitudes = np.linalg.norm(face_area_vector, axis=1)
    valid = magnitudes > 1e-10
    projected = owner_velocity.copy()
    if np.any(valid):
        normals = face_area_vector[valid] / magnitudes[valid, np.newaxis]
        normal_velocity = np.sum(owner_velocity[valid] * normals, axis=1)
        projected[valid] -= normal_velocity[:, np.newaxis] * normals
    return projected


def update_velocity_boundaries(
    velocity: np.ndarray,
    face_flux: np.ndarray,
    boundaries: list[BoundaryPatchData],
    mesh_data: MeshData,
    geo_data: GeometryData,
) -> None:
    """Set the boundary ghost velocities of ``velocity`` in place.

    ``face_flux`` selects the outflow faces of ``inlet_outlet`` and ``freestream``
    patches that carry no ``_freestream_outflow`` mask; on a moving mesh pass the
    flux relative to the moving faces.
    """
    owners = mesh_data["owners"]
    for boundary in boundaries:
        strategy = boundary_strategy(boundary["velocity_type"], "velocity")
        faces, ghosts = patch_slices(boundary, mesh_data)
        if strategy is BoundaryStrategy.ZERO_GRADIENT:
            velocity[ghosts] = velocity[owners[faces]]
        elif strategy in (BoundaryStrategy.INLET_OUTLET, BoundaryStrategy.FREESTREAM):
            outflow = boundary.get("_freestream_outflow")
            if outflow is None:
                outflow = face_flux[faces] >= 0.0
            velocity[ghosts] = np.where(
                outflow[:, np.newaxis], velocity[owners[faces]], _prescribed_velocity(boundary)
            )
        elif strategy is BoundaryStrategy.FIXED_VALUE:
            velocity[ghosts] = _prescribed_velocity(boundary)
        elif strategy is BoundaryStrategy.MIXED_VELOCITY:
            update_mixed_velocity_boundary(velocity, boundary, mesh_data, geo_data)
        elif strategy is BoundaryStrategy.CYCLIC:
            velocity[ghosts] = velocity[mesh_data["boundary_neighbour_cell"][faces]]
        else:  # empty or slip
            velocity[ghosts] = _remove_normal_component(
                velocity[owners[faces]], geo_data["face_area_vector"][faces]
            )


def _freestream_flux(boundary: BoundaryPatchData, geo_data: GeometryData) -> np.ndarray:
    """Return the flux of the prescribed stream through each face of a patch in m^3/s."""
    start = boundary["start_face"]
    surface = geo_data["face_area_vector"][start : start + boundary["n_faces"]]
    stream = np.broadcast_to(_prescribed_velocity(boundary), surface.shape)
    return np.einsum("ij,ij->i", stream, surface)


def freestream_pressure_outflow(boundary: BoundaryPatchData, geo_data: GeometryData) -> np.ndarray:
    """Return the mask of the freestream faces with a fixed pressure, those downstream."""
    outflow = boundary.get("_freestream_pressure_outflow")
    if outflow is None:
        outflow = _freestream_flux(boundary, geo_data) >= 0.0
    return outflow


def _select_freestream_faces(
    boundary: BoundaryPatchData,
    relative_flux: np.ndarray,
    mesh_flux: np.ndarray | None,
    geo_data: GeometryData,
) -> None:
    r"""Classify the faces of one freestream patch for pressure and velocity.

    The pressure is fixed on the downstream faces of the prescribed stream,
    :math:`\mathbf{U}_\infty\cdot\mathbf{S}_f - \phi_{mesh} \ge 0`, and has a
    zero normal gradient on the others; on a static mesh this split does not
    change in time. The velocity is the prescribed stream on upstream faces and
    ``inlet_outlet`` on downstream faces.

    The instantaneous flux is not used for the pressure: it reverses on nearly
    tangential faces and where wake vortices cross the far field, and faces that
    switch between a fixed value and a fixed gradient of the pressure leave a
    disturbance that does not decay.
    """
    stream_flux = _freestream_flux(boundary, geo_data)
    if mesh_flux is not None:
        stream_flux -= mesh_flux
    downstream = stream_flux >= 0.0
    boundary["_freestream_pressure_outflow"] = downstream
    boundary["_freestream_outflow"] = downstream & (relative_flux >= 0.0)


def select_outflow_faces(
    velocity: np.ndarray,
    kinematic_pressure: np.ndarray,
    face_flux: np.ndarray,
    mesh_data: MeshData,
    geo_data: GeometryData,
    boundaries: list[BoundaryPatchData],
    mesh_face_flux: np.ndarray | None = None,
) -> None:
    """Fix the inflow and outflow faces of the open boundaries for one time step.

    ``freestream`` patches are classified on every mesh and ``inlet_outlet``
    patches on a moving mesh, where the flux relative to the moving faces,
    ``face_flux - mesh_face_flux``, decides. The ghost values of ``velocity``
    and ``kinematic_pressure`` are refreshed in place if any patch was classified.
    """
    classified = False
    for boundary in boundaries:
        strategy = boundary_strategy(boundary["velocity_type"], "velocity")
        faces, _ = patch_slices(boundary, mesh_data)
        mesh_flux = None if mesh_face_flux is None else mesh_face_flux[faces]
        relative_flux = face_flux[faces] if mesh_flux is None else face_flux[faces] - mesh_flux
        if strategy is BoundaryStrategy.FREESTREAM:
            _select_freestream_faces(boundary, relative_flux, mesh_flux, geo_data)
        elif strategy is BoundaryStrategy.INLET_OUTLET and mesh_flux is not None:
            boundary["_freestream_outflow"] = relative_flux >= 0.0
        else:
            continue
        classified = True
    if classified:
        update_velocity_boundaries(velocity, face_flux, boundaries, mesh_data, geo_data)
        update_pressure_boundaries(kinematic_pressure, mesh_data, geo_data, boundaries)


def update_pressure_boundaries(
    kinematic_pressure: np.ndarray,
    mesh_data: MeshData,
    geo_data: GeometryData,
    boundaries: list[BoundaryPatchData],
) -> None:
    """Set the boundary ghost values of ``kinematic_pressure`` in place."""
    owners = mesh_data["owners"]
    for boundary in boundaries:
        strategy = boundary_strategy(boundary["pressure_type"], "kinematic_pressure")
        faces, ghosts = patch_slices(boundary, mesh_data)
        if strategy is BoundaryStrategy.FIXED_VALUE:
            kinematic_pressure[ghosts] = boundary["kinematic_pressure_value"]
        elif strategy is BoundaryStrategy.CYCLIC:
            paired = mesh_data["boundary_neighbour_cell"][faces]
            kinematic_pressure[ghosts] = kinematic_pressure[paired]
        elif strategy is BoundaryStrategy.FREESTREAM:
            kinematic_pressure[ghosts] = np.where(
                freestream_pressure_outflow(boundary, geo_data),
                boundary["kinematic_pressure_value"],
                kinematic_pressure[owners[faces]],
            )
        else:  # zero gradient, empty or fixed flux
            kinematic_pressure[ghosts] = kinematic_pressure[owners[faces]]
            difference = boundary.get("fixed_flux_pressure_delta")
            if strategy is BoundaryStrategy.FIXED_FLUX_PRESSURE and difference is not None:
                kinematic_pressure[ghosts] += difference
