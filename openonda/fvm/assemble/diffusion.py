"""Viscous face fluxes of the momentum equation.

The area vector of a face is split into a part along the line between the two
cell centres, which is implicit, and a remainder that uses the interpolated
gradient (over-relaxed decomposition).
"""

from __future__ import annotations

import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..fields.mixed_velocity_boundary import boundary_skew_velocity_increment
from ..mesh.data import BoundaryPatchData, GeometryData, MeshData, patch_slices
from ..schemes.boundaries import BoundaryStrategy, boundary_strategy
from .face_fluxes import MomentumFaceFluxes


@njit(cache=True)
def _add_coupled_faces(
    start: int,
    stop: int,
    owners: np.ndarray,
    others: np.ndarray,
    velocity_gradient: np.ndarray,
    viscosity: np.ndarray,
    areas: np.ndarray,
    connections: np.ndarray,
    weights: np.ndarray,
    owner_coefficient: np.ndarray,
    neighbour_coefficient: np.ndarray,
    explicit: np.ndarray,
) -> None:
    """Add the viscous flux of the faces ``start`` to ``stop`` between two cells.

    ``others`` gives the neighbour cell, or the paired cell of a cyclic face.
    ``viscosity`` holds one value or one per cell.
    """
    remainder = np.empty(3)
    for face in range(start, stop):
        owner, other = owners[face], others[face]
        distance = np.sqrt(
            connections[face, 0] ** 2 + connections[face, 1] ** 2 + connections[face, 2] ** 2
        )
        area_along_connection = 0.0
        area_squared = 0.0
        for axis in range(3):
            area_along_connection += areas[face, axis] * connections[face, axis] / distance
            area_squared += areas[face, axis] ** 2
        if abs(area_along_connection) < 1e-30:
            area_along_connection = 1e-30
        orthogonal_area = area_squared / area_along_connection
        for axis in range(3):
            remainder[axis] = (
                areas[face, axis] - orthogonal_area * connections[face, axis] / distance
            )
        weight = weights[face]
        if len(viscosity) == 1:
            face_viscosity = viscosity[0]
        else:
            face_viscosity = weight * viscosity[other] + (1 - weight) * viscosity[owner]
        coefficient = face_viscosity * orthogonal_area / distance
        owner_coefficient[face] += coefficient
        neighbour_coefficient[face] -= coefficient
        for component in range(3):
            correction = 0.0
            for axis in range(3):
                face_gradient = (
                    weight * velocity_gradient[other, axis, component]
                    + (1 - weight) * velocity_gradient[owner, axis, component]
                )
                correction += face_gradient * remainder[axis]
            explicit[face, component] -= correction * face_viscosity


def _owner_viscosity(viscosity: float | np.ndarray, owners: np.ndarray) -> float | np.ndarray:
    """Return the viscosity at the boundary faces of the given owner cells."""
    return viscosity if np.ndim(viscosity) == 0 else viscosity[owners]


def _normal_component(vectors: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Return the dot product of each vector with the unit normal of its face."""
    return np.einsum("ij,ij->i", vectors, normals)


def _add_fixed_value_faces(
    fluxes: MomentumFaceFluxes,
    faces: slice,
    ghosts: slice,
    fixed: np.ndarray | None,
    velocity: np.ndarray,
    velocity_gradient: np.ndarray,
    viscosity: float | np.ndarray,
    owners: np.ndarray,
    geo_data: GeometryData,
) -> None:
    """Add the viscous flux of faces with a prescribed velocity.

    The normal derivative is ``(u_b - u_P - r . grad u_P) / d``, with ``d`` the
    normal distance of the owner centre from the face and ``r`` the tangential
    offset of the face centre from the foot of that normal. ``fixed`` selects the
    faces of the patch that carry the value; None selects all of them.
    """
    area_vectors = geo_data["face_area_vector"][faces]
    area = np.linalg.norm(area_vectors, axis=1)
    distance = geo_data["wall_distance"][faces]
    coefficient = _owner_viscosity(viscosity, owners) * (area / distance)
    if fixed is not None:
        coefficient = np.where(fixed, coefficient, 0.0)
    normals = area_vectors / area[:, np.newaxis]
    offset = geo_data["cell_connection_vector"][faces] - distance[:, np.newaxis] * normals
    offset_velocity = np.einsum("fj,fjc->fc", offset, velocity_gradient[owners])
    fluxes.owner[faces] += coefficient
    fluxes.explicit[faces] += (
        coefficient[:, np.newaxis] * offset_velocity - coefficient[:, np.newaxis] * velocity[ghosts]
    )


def _add_slip_faces(
    fluxes: MomentumFaceFluxes,
    faces: slice,
    velocity: np.ndarray,
    viscosity: float | np.ndarray,
    owners: np.ndarray,
    geo_data: GeometryData,
) -> None:
    """Add the viscous flux of a slip plane, which carries no tangential stress.

    The plane has zero normal velocity, so the flux is ``nu A (u_P . n) n / d``.
    Each component is implicit in itself and uses the current value of the others.
    """
    area_vectors = geo_data["face_area_vector"][faces]
    area = np.linalg.norm(area_vectors, axis=1)
    normals = area_vectors / area[:, np.newaxis]
    coefficient = (_owner_viscosity(viscosity, owners) * area / geo_data["wall_distance"][faces])[
        :, np.newaxis
    ]
    owner_velocity = velocity[owners]
    normal_velocity = _normal_component(owner_velocity, normals)[:, np.newaxis]
    fluxes.add_component_diagonal(owners, coefficient * normals * normals)
    fluxes.explicit[faces] += coefficient * normals * (normal_velocity - normals * owner_velocity)


def _add_mixed_velocity_faces(
    fluxes: MomentumFaceFluxes,
    boundary: BoundaryPatchData,
    faces: slice,
    velocity: np.ndarray,
    viscosity: float | np.ndarray,
    owners: np.ndarray,
    mesh_data: MeshData,
    geo_data: GeometryData,
) -> None:
    """Add the viscous flux of faces with a prescribed normal velocity and tangential gradient.

    The flux is ``nu A [(u_P + r . grad u_P) . n - u_n] n / d - nu A g``, with the
    prescribed normal velocity ``u_n``, the prescribed normal gradient ``g`` of the
    tangential velocity and the tangential offset ``r`` of the face centre.
    """
    area_vectors = geo_data["face_area_vector"][faces]
    area = np.linalg.norm(area_vectors, axis=1)
    normals = area_vectors / area[:, np.newaxis]
    owner_to_face = geo_data["cell_connection_vector"][faces]
    viscous_area = (_owner_viscosity(viscosity, owners) * area)[:, np.newaxis]
    coefficient = viscous_area / _normal_component(owner_to_face, normals)[:, np.newaxis]

    owner_velocity = velocity[owners]
    normal_velocity = _normal_component(owner_velocity, normals)[:, np.newaxis]
    prescribed_normal_velocity = boundary["normal_velocity_field"][:, np.newaxis]
    fluxes.add_component_diagonal(owners, coefficient * normals * normals)
    fluxes.explicit[faces] += (
        coefficient
        * normals
        * (normal_velocity - normals * owner_velocity - prescribed_normal_velocity)
        - viscous_area * boundary["tangential_velocity_normal_gradient_field"]
    )
    offset_velocity = boundary_skew_velocity_increment(
        velocity,
        mesh_data,
        geo_data,
        np.arange(faces.start, faces.stop),
        normals,
        owner_to_face,
    )
    if offset_velocity is not None:
        fluxes.explicit[faces] += (
            coefficient * normals * _normal_component(offset_velocity, normals)[:, np.newaxis]
        )


def add_diffusion_fluxes(
    fluxes: MomentumFaceFluxes,
    velocity: np.ndarray,
    velocity_gradient: np.ndarray,
    kinematic_viscosity: float | np.ndarray,
    relative_face_flux: np.ndarray,
    mesh_data: MeshData,
    geo_data: GeometryData,
    boundaries: list[BoundaryPatchData],
) -> None:
    """Add the viscous fluxes ``-nu (dU/dn) A`` of all faces to ``fluxes``.

    Parameters
    ----------
    fluxes : MomentumFaceFluxes
        Fluxes to add to, in place.
    velocity : numpy.ndarray, shape (n_cells + n_boundary_faces, 3)
        Cell and boundary velocity in m/s.
    velocity_gradient : numpy.ndarray, shape (n_cells + n_boundary_faces, 3, 3)
        ``velocity_gradient[c, i, j]`` is ``d(u_j)/d(x_i)`` in 1/s.
    kinematic_viscosity : float or numpy.ndarray, shape (n_cells,)
        Molecular plus eddy viscosity in m^2/s.
    relative_face_flux : numpy.ndarray, shape (n_faces,)
        Volumetric flux relative to the moving faces in m^3/s. Its sign separates
        the inflow faces of a patch from the outflow faces, which have zero gradient.
    mesh_data, geo_data : dict
        Mesh topology and geometry.
    boundaries : list of dict
        Boundary patches with their velocity conditions.
    """
    owners = mesh_data["owners"]
    viscosity_values = np.atleast_1d(np.asarray(kinematic_viscosity, dtype=np.float64))

    def add_coupled_faces(start: int, stop: int, others: np.ndarray) -> None:
        _add_coupled_faces(
            start,
            stop,
            owners,
            others,
            velocity_gradient,
            viscosity_values,
            geo_data["face_area_vector"],
            geo_data["cell_connection_vector"],
            geo_data["face_interpolation_weight"],
            fluxes.owner,
            fluxes.neighbour,
            fluxes.explicit,
        )

    add_coupled_faces(0, mesh_data["n_interior_faces"], mesh_data["neighbours"])
    for boundary in boundaries:
        strategy = boundary_strategy(boundary["velocity_type"], "velocity")
        faces, ghosts = patch_slices(boundary, mesh_data)
        if strategy in (BoundaryStrategy.EMPTY, BoundaryStrategy.ZERO_GRADIENT):
            continue
        if strategy is BoundaryStrategy.CYCLIC:
            add_coupled_faces(faces.start, faces.stop, mesh_data["boundary_neighbour_cell"])
        elif strategy is BoundaryStrategy.SLIP:
            _add_slip_faces(fluxes, faces, velocity, kinematic_viscosity, owners[faces], geo_data)
        elif strategy is BoundaryStrategy.MIXED_VELOCITY:
            _add_mixed_velocity_faces(
                fluxes,
                boundary,
                faces,
                velocity,
                kinematic_viscosity,
                owners[faces],
                mesh_data,
                geo_data,
            )
        else:
            fixed = None
            if strategy is not BoundaryStrategy.FIXED_VALUE:
                outflow = boundary.get("_freestream_outflow")
                if strategy is BoundaryStrategy.INLET_OUTLET or outflow is None:
                    fixed = relative_face_flux[faces] < 0.0
                else:
                    fixed = ~outflow
            _add_fixed_value_faces(
                fluxes,
                faces,
                ghosts,
                fixed,
                velocity,
                velocity_gradient,
                kinematic_viscosity,
                owners[faces],
                geo_data,
            )
