"""Cell quantities derived from the solution: Courant number, continuity error, vorticity."""

import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..mesh.data import GeometryData, MeshData


def _sum_over_faces(
    face_values: np.ndarray, mesh_data: MeshData, neighbour_sign: float
) -> np.ndarray:
    """Add the face values to the owner cells and, times ``neighbour_sign``, to the neighbours."""
    n_cells, n_interior = mesh_data["n_cells"], mesh_data["n_interior_faces"]
    owners, neighbours = mesh_data["owners"], mesh_data["neighbours"][:n_interior]
    interior, boundary = face_values[:n_interior], face_values[n_interior:]
    total = np.bincount(owners[:n_interior], weights=interior, minlength=n_cells)
    total += neighbour_sign * np.bincount(neighbours, weights=interior, minlength=n_cells)
    total += np.bincount(owners[n_interior:], weights=boundary, minlength=n_cells)
    return total


def compute_courant_number(
    volumetric_face_flux: np.ndarray,
    time_step_size: float,
    mesh_data: MeshData,
    geo_data: GeometryData,
) -> np.ndarray:
    """Return the Courant number ``0.5 dt sum(abs(flux)) / V`` of every cell.

    Parameters
    ----------
    volumetric_face_flux : numpy.ndarray
        Volume flux through every face in m^3/s, shape ``(n_faces,)``.
    time_step_size : float
        Time-step size in s.
    mesh_data, geo_data : dict
        Mesh and geometry of the solver.

    Returns
    -------
    numpy.ndarray
        Courant number, shape ``(n_cells,)``.
    """
    outflow_and_inflow = _sum_over_faces(np.abs(volumetric_face_flux), mesh_data, 1.0)
    return 0.5 * time_step_size * outflow_and_inflow / geo_data["cell_volume"]


def compute_continuity_error(volumetric_face_flux: np.ndarray, mesh_data: MeshData) -> np.ndarray:
    """Return the net volume flux out of every cell, zero for an incompressible flow.

    Parameters
    ----------
    volumetric_face_flux : numpy.ndarray
        Volume flux in m^3/s, shape ``(n_faces,)``: from owner to neighbour on an
        interior face, out of the domain on a boundary face.
    mesh_data : dict
        Mesh of the solver.

    Returns
    -------
    numpy.ndarray
        Net outward flux in m^3/s, shape ``(n_cells,)``. Divided by the cell
        volume it is the divergence of the velocity in 1/s.
    """
    return _sum_over_faces(volumetric_face_flux, mesh_data, -1.0)


def vorticity_from_gradient(velocity_gradient: np.ndarray) -> np.ndarray:
    """Return the vorticity in 1/s, shape ``(n, 3)``, of the gradients ``G[n, i, j] = d u_j / d x_i``."""
    gradient = velocity_gradient
    vorticity = np.empty((len(gradient), 3))
    vorticity[:, 0] = gradient[:, 1, 2] - gradient[:, 2, 1]
    vorticity[:, 1] = gradient[:, 2, 0] - gradient[:, 0, 2]
    vorticity[:, 2] = gradient[:, 0, 1] - gradient[:, 1, 0]
    return vorticity


@njit(cache=True)
def enstrophy_from_gradient(velocity_gradient: np.ndarray, cell_volume: np.ndarray) -> float:
    """Return ``0.5 sum(V |curl u|^2)`` in m^3/s^2 over the cells of ``cell_volume`` (m^3).

    ``velocity_gradient[cell, i, j]`` is ``d u_j / d x_i`` in 1/s.
    """
    total = 0.0
    for cell in range(len(cell_volume)):
        gradient = velocity_gradient[cell]
        vorticity_x = gradient[1, 2] - gradient[2, 1]
        vorticity_y = gradient[2, 0] - gradient[0, 2]
        vorticity_z = gradient[0, 1] - gradient[1, 0]
        total += cell_volume[cell] * (vorticity_x**2 + vorticity_y**2 + vorticity_z**2)
    return 0.5 * total
