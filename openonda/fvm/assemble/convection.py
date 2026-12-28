"""Convective face fluxes of the momentum equation.

Every scheme keeps the first-order upwind flux implicit and adds the difference
to its own face value explicitly; ``central`` is fully implicit.
"""

from __future__ import annotations

import numpy as np

from openonda.core._numba import cacheable_njit as njit
from openonda.core.errors import NonFiniteSolutionError

from ..mesh.data import BoundaryPatchData, GeometryData, MeshData, patch_slices
from ..schemes.boundaries import BoundaryStrategy, boundary_strategy
from .face_fluxes import MomentumFaceFluxes

_UPWIND, _CENTRAL, _LINEAR_UPWIND, _LIMITED_LINEAR = range(4)

# Kernel code and weight of the linear face value in the blend with linear upwind.
_SCHEMES = {
    "upwind": (_UPWIND, 0.0),
    "central": (_CENTRAL, 0.0),
    "linear_upwind": (_LINEAR_UPWIND, 0.0),
    "lust": (_LINEAR_UPWIND, 0.75),
    "limited_linear": (_LIMITED_LINEAR, 0.0),
}


@njit(cache=True)
def _add_coupled_faces(
    start: int,
    stop: int,
    periodic: bool,
    owners: np.ndarray,
    others: np.ndarray,
    velocity: np.ndarray,
    velocity_gradient: np.ndarray,
    face_flux: np.ndarray,
    weights: np.ndarray,
    face_centres: np.ndarray,
    cell_centres: np.ndarray,
    connections: np.ndarray,
    scheme: int,
    linear_blend: float,
    owner_coefficient: np.ndarray,
    neighbour_coefficient: np.ndarray,
    explicit: np.ndarray,
) -> None:
    """Add the convective flux of the faces ``start`` to ``stop`` between two cells.

    ``others`` gives the neighbour cell or, on ``periodic`` faces, the paired
    cell, whose image lies at the owner centre plus the connection vector.

    The linear-upwind value is ``u_U + (x_f - x_U) . grad u_U`` with the upwind
    cell ``U``. The limited linear value moves from upwind to linear by the factor
    ``min(max(2 r, 0), 1)`` with ``r = 2 (d . grad u_U) / (u_N - u_P) - 1``.
    """
    to_face = np.empty(3)
    for face in range(start, stop):
        owner, other = owners[face], others[face]
        flux = face_flux[face]
        weight = weights[face]
        if scheme == _CENTRAL:
            owner_coefficient[face] += (1 - weight) * flux
            neighbour_coefficient[face] += weight * flux
            continue
        owner_coefficient[face] += max(flux, 0.0)
        neighbour_coefficient[face] += min(flux, 0.0)
        if scheme == _UPWIND:
            continue
        from_owner = flux >= 0.0
        upwind = owner if from_owner else other
        for axis in range(3):
            if periodic and not from_owner:
                to_face[axis] = (
                    face_centres[face, axis] - cell_centres[owner, axis] - connections[face, axis]
                )
            else:
                to_face[axis] = face_centres[face, axis] - cell_centres[upwind, axis]
        for component in range(3):
            upwind_value = velocity[upwind, component]
            linear_value = (
                weight * velocity[other, component] + (1.0 - weight) * velocity[owner, component]
            )
            if scheme == _LINEAR_UPWIND:
                increment = 0.0
                for axis in range(3):
                    increment += velocity_gradient[upwind, axis, component] * to_face[axis]
                value = linear_blend * linear_value + (1.0 - linear_blend) * (
                    upwind_value + increment
                )
                explicit[face, component] += flux * (value - upwind_value)
            else:
                jump = velocity[other, component] - velocity[owner, component]
                if jump == 0.0:
                    continue
                increment = 0.0
                for axis in range(3):
                    increment += (
                        velocity_gradient[upwind, axis, component] * connections[face, axis]
                    )
                ratio = 2.0 * increment / jump - 1.0
                limiter = max(0.0, min(2.0 * ratio, 1.0))
                explicit[face, component] += limiter * flux * (linear_value - upwind_value)


def add_convection_fluxes(
    fluxes: MomentumFaceFluxes,
    velocity: np.ndarray,
    velocity_gradient: np.ndarray,
    relative_face_flux: np.ndarray,
    mesh_data: MeshData,
    geo_data: GeometryData,
    boundaries: list[BoundaryPatchData],
    scheme: str,
) -> None:
    """Add the convective fluxes ``phi u_f`` of all faces to ``fluxes``.

    Parameters
    ----------
    fluxes : MomentumFaceFluxes
        Fluxes to add to, in place.
    velocity : numpy.ndarray, shape (n_cells + n_boundary_faces, 3)
        Cell and boundary velocity in m/s.
    velocity_gradient : numpy.ndarray, shape (n_cells + n_boundary_faces, 3, 3)
        ``velocity_gradient[c, i, j]`` is ``d(u_j)/d(x_i)`` in 1/s.
    relative_face_flux : numpy.ndarray, shape (n_faces,)
        Volumetric flux ``phi`` relative to the moving faces in m^3/s.
    mesh_data, geo_data : dict
        Mesh topology and geometry.
    boundaries : list of dict
        Boundary patches with their velocity conditions.
    scheme : str
        ``upwind``, ``central``, ``linear_upwind``, ``lust`` (0.75 linear and
        0.25 linear upwind) or ``limited_linear``.
    """
    if scheme not in _SCHEMES:
        raise ValueError(f"Unknown convection scheme {scheme!r}; known: {sorted(_SCHEMES)}")
    code, linear_blend = _SCHEMES[scheme]
    # A NaN fails every comparison of the limiter and would pass as an upwind value.
    if code == _LIMITED_LINEAR and not (
        np.isfinite(velocity).all() and np.isfinite(velocity_gradient).all()
    ):
        raise NonFiniteSolutionError("The convected velocity or its gradient is not finite")
    owners = mesh_data["owners"]

    def add_coupled_faces(start: int, stop: int, others: np.ndarray, periodic: bool) -> None:
        _add_coupled_faces(
            start,
            stop,
            periodic,
            owners,
            others,
            velocity,
            velocity_gradient,
            relative_face_flux,
            geo_data["face_interpolation_weight"],
            geo_data["face_centre"],
            geo_data["cell_centre"],
            geo_data["cell_connection_vector"],
            code,
            linear_blend,
            fluxes.owner,
            fluxes.neighbour,
            fluxes.explicit,
        )

    add_coupled_faces(0, mesh_data["n_interior_faces"], mesh_data["neighbours"], False)
    for boundary in boundaries:
        strategy = boundary_strategy(boundary["velocity_type"], "velocity")
        if strategy in (BoundaryStrategy.EMPTY, BoundaryStrategy.SLIP):
            continue
        faces, ghosts = patch_slices(boundary, mesh_data)
        flux = relative_face_flux[faces]
        boundary_velocity = velocity[ghosts]
        if strategy is BoundaryStrategy.CYCLIC:
            add_coupled_faces(faces.start, faces.stop, mesh_data["boundary_neighbour_cell"], True)
        elif strategy is BoundaryStrategy.FIXED_VALUE:
            fluxes.explicit[faces] += flux[:, np.newaxis] * boundary_velocity
        elif strategy is BoundaryStrategy.MIXED_VELOCITY:
            # The tangential face velocity follows the owner cell, so the diagonal
            # of the tangential projection of u_P is implicit.
            area_vectors = geo_data["face_area_vector"][faces]
            normals = area_vectors / np.linalg.norm(area_vectors, axis=1)[:, np.newaxis]
            implicit = flux[:, np.newaxis] * (1.0 - normals**2)
            fluxes.add_component_diagonal(owners[faces], implicit)
            fluxes.explicit[faces] += (
                flux[:, np.newaxis] * boundary_velocity - implicit * velocity[owners[faces]]
            )
        else:
            # Outflow convects the owner velocity, reverse flow the boundary value.
            fluxes.owner[faces] += np.maximum(flux, 0.0)
            fluxes.explicit[faces] += np.minimum(flux, 0.0)[:, np.newaxis] * boundary_velocity


@njit(cache=True)
def _interpolated_flux(
    velocity: np.ndarray,
    owners: np.ndarray,
    neighbours: np.ndarray,
    paired: np.ndarray,
    weights: np.ndarray,
    areas: np.ndarray,
    n_cells: int,
    n_interior: int,
) -> np.ndarray:
    """Return the flux of the face velocity through every face."""
    flux = np.empty(len(owners))
    for face in range(len(owners)):
        owner, weight = owners[face], weights[face]
        other = neighbours[face] if face < n_interior else paired[face]
        value = 0.0
        for axis in range(3):
            if other >= 0:
                face_velocity = (
                    weight * velocity[other, axis] + (1.0 - weight) * velocity[owner, axis]
                )
            else:
                face_velocity = velocity[n_cells + face - n_interior, axis]
            value += face_velocity * areas[face, axis]
        flux[face] = value
    return flux


def compute_volumetric_face_flux(
    velocity: np.ndarray, mesh_data: MeshData, geo_data: GeometryData
) -> np.ndarray:
    """Return the volumetric flux of the linearly interpolated velocity through every face.

    Parameters
    ----------
    velocity : numpy.ndarray, shape (n_cells + n_boundary_faces, 3)
        Cell and boundary velocity in m/s.
    mesh_data, geo_data : dict
        Mesh topology and geometry.

    Returns
    -------
    numpy.ndarray, shape (n_faces,)
        Flux in m^3/s, positive from owner to neighbour and out of the domain.
    """
    return _interpolated_flux(
        velocity,
        mesh_data["owners"],
        mesh_data["neighbours"],
        mesh_data["boundary_neighbour_cell"],
        geo_data["face_interpolation_weight"],
        geo_data["face_area_vector"],
        mesh_data["n_cells"],
        mesh_data["n_interior_faces"],
    )
