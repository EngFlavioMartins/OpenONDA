"""Momentum equation of incompressible flow with the kinematic pressure.

``du/dt + div(u u) = -grad(p/rho) + div(nu grad u) + div(nu dev2(grad u)^T)``,
integrated over each cell. The three components are solved one after the other.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..mesh.data import BoundaryPatchData, GeometryData, MeshData
from .convection import add_convection_fluxes
from .diffusion import add_diffusion_fluxes
from .face_fluxes import MomentumFaceFluxes
from .matrix_assembly import MatrixAssemblyWorkspace, assemble_rhs, copy_values

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix

    from .time_integration import TimeLevels


@njit(cache=True)
def _transpose_stress_force(
    velocity_gradient: np.ndarray,
    viscosity: np.ndarray,
    owners: np.ndarray,
    neighbours: np.ndarray,
    paired: np.ndarray,
    weights: np.ndarray,
    areas: np.ndarray,
    n_cells: int,
    n_interior: int,
) -> np.ndarray:
    """Return the integral of the transpose stress over the faces of each cell."""
    force = np.zeros((n_cells, 3))
    gradient = np.empty((3, 3))
    for face in range(len(owners)):
        owner = owners[face]
        other = neighbours[face] if face < n_interior else paired[face]
        constant = len(viscosity) == 1
        face_viscosity = viscosity[0] if constant else viscosity[owner]
        if other >= 0:
            weight = weights[face]
            if not constant:
                face_viscosity = weight * viscosity[other] + (1.0 - weight) * viscosity[owner]
            for row in range(3):
                for column in range(3):
                    gradient[row, column] = (
                        weight * velocity_gradient[other, row, column]
                        + (1.0 - weight) * velocity_gradient[owner, row, column]
                    )
        else:
            gradient[:] = velocity_gradient[n_cells + face - n_interior]
        trace = gradient[0, 0] + gradient[1, 1] + gradient[2, 2]
        for row in range(3):
            traction = 0.0
            for column in range(3):
                traction += gradient[row, column] * areas[face, column]
            flux = face_viscosity * (traction - (2.0 / 3.0) * trace * areas[face, row])
            force[owner, row] += flux
            if face < n_interior:
                force[other, row] -= flux
    return force


def transpose_stress_force(
    velocity_gradient: np.ndarray,
    kinematic_viscosity: float | np.ndarray,
    mesh_data: MeshData,
    geo_data: GeometryData,
) -> np.ndarray:
    r"""Return the explicit part :math:`\int \nabla\cdot(\nu\,\mathrm{dev2}(\nabla u)^T) dV`.

    The implicit Laplacian :math:`\nabla\cdot(\nu\nabla u)` holds the whole
    viscous stress only for a constant viscosity. This term adds the transposed
    gradient, with :math:`\mathrm{dev2}(A) = A - \tfrac{2}{3}\,\mathrm{tr}(A) I`.
    Next to a wall, where the eddy viscosity falls to zero across one cell, it
    is as large as the Laplacian.

    Parameters
    ----------
    velocity_gradient : numpy.ndarray, shape (n_cells + n_boundary_faces, 3, 3)
        ``velocity_gradient[c, i, j]`` is ``d(u_j)/d(x_i)`` in 1/s.
    kinematic_viscosity : float or numpy.ndarray, shape (n_cells,)
        Molecular plus eddy viscosity in m^2/s.
    mesh_data, geo_data : dict
        Mesh topology and geometry.

    Returns
    -------
    numpy.ndarray, shape (n_cells, 3)
        Force per unit density in m^4/s^2.
    """
    return _transpose_stress_force(
        velocity_gradient,
        np.atleast_1d(np.asarray(kinematic_viscosity, dtype=np.float64)),
        mesh_data["owners"],
        mesh_data["neighbours"],
        mesh_data["boundary_neighbour_cell"],
        geo_data["face_interpolation_weight"],
        geo_data["face_area_vector"],
        mesh_data["n_cells"],
        mesh_data["n_interior_faces"],
    )


@dataclass(frozen=True)
class MomentumEquation:
    """Linear systems ``matrices[i] x = right_hand_side[:, i]`` of the velocity components.

    Components with equal coefficients share one matrix object. A shared matrix
    is that of the assembly workspace, so the next assembly overwrites it.

    Attributes
    ----------
    matrices : tuple of scipy.sparse.csr_matrix
        Matrix of each component in m^3/s.
    right_hand_side : numpy.ndarray, shape (n_cells, 3)
        Right-hand sides in m^4/s^2.
    diagonal : numpy.ndarray, shape (n_cells, 1) or (n_cells, 3)
        Unrelaxed diagonal, with one column if the components share a matrix.
    diagonal_slots : numpy.ndarray, shape (n_cells,)
        Positions of the diagonal in the data of each matrix.
    """

    matrices: tuple[csr_matrix, csr_matrix, csr_matrix]
    right_hand_side: np.ndarray
    diagonal: np.ndarray
    diagonal_slots: np.ndarray

    def relax(self, factor: float, velocity: np.ndarray) -> None:
        """Relax the equation implicitly around ``velocity``, in place."""
        if factor == 1.0:
            return
        relaxed = self.diagonal / factor
        for component in range(relaxed.shape[1]):
            self.matrices[component].data[self.diagonal_slots] = relaxed[:, component]
        self.right_hand_side[:] += (1.0 - factor) * relaxed * velocity[: len(relaxed)]


def assemble_momentum_equation(
    velocity: np.ndarray,
    velocity_gradient: np.ndarray,
    pressure_gradient: np.ndarray,
    relative_face_flux: np.ndarray,
    kinematic_viscosity: float | np.ndarray,
    time_levels: TimeLevels,
    mesh_data: MeshData,
    geo_data: GeometryData,
    boundaries: list[BoundaryPatchData],
    convection_scheme: str,
    workspace: MatrixAssemblyWorkspace,
) -> MomentumEquation:
    """Assemble the momentum equation of the three velocity components.

    Parameters
    ----------
    velocity : numpy.ndarray, shape (n_cells + n_boundary_faces, 3)
        Current cell and boundary velocity in m/s.
    velocity_gradient : numpy.ndarray, shape (n_cells + n_boundary_faces, 3, 3)
        Its gradient, ``velocity_gradient[c, i, j] = d(u_j)/d(x_i)``, in 1/s.
    pressure_gradient : numpy.ndarray, shape (n_cells + n_boundary_faces, 3)
        Gradient of the kinematic pressure in m/s^2.
    relative_face_flux : numpy.ndarray, shape (n_faces,)
        Convecting volumetric flux relative to the moving faces in m^3/s.
    kinematic_viscosity : float or numpy.ndarray, shape (n_cells,)
        Molecular plus eddy viscosity in m^2/s.
    time_levels : TimeLevels
        Earlier time levels and the step size.
    mesh_data, geo_data : dict
        Mesh topology and geometry.
    boundaries : list of dict
        Boundary patches with their velocity conditions.
    convection_scheme : str
        Scheme name; see :func:`~openonda.fvm.assemble.convection.add_convection_fluxes`.
    workspace : MatrixAssemblyWorkspace
        Matrix storage, overwritten.

    Returns
    -------
    MomentumEquation
        Unrelaxed matrices and right-hand sides in m^3/s and m^4/s^2.
    """
    fluxes = MomentumFaceFluxes.zeros(mesh_data)
    add_diffusion_fluxes(
        fluxes,
        velocity,
        velocity_gradient,
        kinematic_viscosity,
        relative_face_flux,
        mesh_data,
        geo_data,
        boundaries,
    )
    add_convection_fluxes(
        fluxes,
        velocity,
        velocity_gradient,
        relative_face_flux,
        mesh_data,
        geo_data,
        boundaries,
        convection_scheme,
    )
    volume = geo_data["cell_volume"]
    right_hand_side = assemble_rhs(fluxes.explicit, mesh_data)
    right_hand_side -= pressure_gradient[: len(volume)] * volume[:, np.newaxis]
    right_hand_side += transpose_stress_force(
        velocity_gradient, kinematic_viscosity, mesh_data, geo_data
    )
    volume_rate = volume / time_levels.time_step_size
    history = time_levels.velocity_history(time_levels.cell_weights(geo_data))
    right_hand_side += volume_rate[:, np.newaxis] * history

    matrix = workspace.assemble(fluxes.owner, fluxes.neighbour)
    slots = workspace.diagonal_slots
    diagonal = matrix.data[slots] + time_levels.coefficients[0] * volume_rate
    matrix.data[slots] = diagonal
    diagonal = diagonal[:, np.newaxis]
    matrices = (matrix, matrix, matrix)
    if fluxes.component_diagonal is not None:
        diagonal = diagonal + fluxes.component_diagonal
        matrices = tuple(copy_values(matrix) for _ in range(3))
        for component in range(3):
            matrices[component].data[slots] = diagonal[:, component]
    return MomentumEquation(matrices, right_hand_side, diagonal, slots)
