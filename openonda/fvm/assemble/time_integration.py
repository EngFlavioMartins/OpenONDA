"""Implicit Euler and variable-step backward (BDF2) time derivatives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..mesh.data import BoundaryPatchData, GeometryData, MeshData
from ..schemes.boundaries import BoundaryStrategy, boundary_strategy


def backward_coefficients(
    time_step_size: float,
    previous_time_step_size: float,
) -> tuple[float, float, float]:
    """Return the dimensionless coefficients of the variable-step BDF2 derivative.

    The derivative at the end of a step ``dt`` that follows a step ``dt0`` is
    ``(new * u_new - old * u_old + older * u_older) / dt``. Equal steps give
    ``(3/2, 2, 1/2)``.
    """
    time_step_size = float(time_step_size)
    previous_time_step_size = float(previous_time_step_size)
    if not np.isfinite(time_step_size) or time_step_size <= 0.0:
        raise ValueError("time_step_size must be finite and positive")
    if not np.isfinite(previous_time_step_size) or previous_time_step_size <= 0.0:
        raise ValueError("previous_time_step_size must be finite and positive")
    total = time_step_size + previous_time_step_size
    new = 1.0 + time_step_size / total
    old = 1.0 + time_step_size / previous_time_step_size
    older = time_step_size * time_step_size / (previous_time_step_size * total)
    return new, old, older


@dataclass(frozen=True)
class TimeLevels:
    """Velocity and face flux at the earlier time levels of one time step.

    The time derivative is BDF2 when the older level is given and implicit
    Euler otherwise, as in the first step of a run.

    Attributes
    ----------
    time_step_size : float
        Size of the current step in s.
    velocity_old, face_flux_old : numpy.ndarray
        Velocity in m/s and volumetric face flux in m^3/s at the start of the step.
    velocity_older, face_flux_older : numpy.ndarray or None
        The same fields one step earlier.
    previous_time_step_size : float or None
        Size of the step between the older and the old level in s.
    """

    time_step_size: float
    velocity_old: np.ndarray
    face_flux_old: np.ndarray
    velocity_older: np.ndarray | None = None
    face_flux_older: np.ndarray | None = None
    previous_time_step_size: float | None = None

    @property
    def coefficients(self) -> tuple[float, float, float]:
        """Dimensionless coefficients of the new, old and older time level."""
        if self.velocity_older is None or self.previous_time_step_size is None:
            return 1.0, 1.0, 0.0
        return backward_coefficients(self.time_step_size, self.previous_time_step_size)

    def cell_weights(self, geo_data: GeometryData) -> np.ndarray:
        """Return the weights of the old and the older level per cell, shape ``(n_cells, 2)``.

        They are the time coefficients times the cell volume of that level over
        the current one, which differs from one only on a deforming mesh.
        """
        volume = geo_data["cell_volume"]
        weights = np.empty((len(volume), 2))
        weights[:] = self.coefficients[1:]
        volume_old = geo_data.get("_cell_volume_old")
        if volume_old is not None:
            weights[:, 0] *= volume_old / volume
            weights[:, 1] *= geo_data.get("_cell_volume_older", volume_old) / volume
        return weights

    def velocity_history(self, weights: np.ndarray) -> np.ndarray:
        """Return the old-time part of ``dt * du/dt`` per cell in m/s, shape ``(n_cells, 3)``."""
        n_cells = len(weights)
        history = weights[:, :1] * self.velocity_old[:n_cells]
        if self.velocity_older is not None:
            history -= weights[:, 1:] * self.velocity_older[:n_cells]
        return history


@njit(cache=True)
def _face_flux_correction(
    weights: np.ndarray,
    velocity_history: np.ndarray,
    velocity_old: np.ndarray,
    flux_old: np.ndarray,
    flux_older: np.ndarray,
    relative_flux_old: np.ndarray,
    owners: np.ndarray,
    neighbours: np.ndarray,
    paired: np.ndarray,
    face_weights: np.ndarray,
    areas: np.ndarray,
    n_interior: int,
) -> np.ndarray:
    """Return ``dt`` times :func:`face_flux_correction`."""
    correction = np.zeros(len(owners))
    tiny = np.finfo(np.float64).tiny
    for face in range(len(owners)):
        owner = owners[face]
        other = neighbours[face] if face < n_interior else paired[face]
        if other < 0:
            continue
        w = face_weights[face]
        interpolated_old = 0.0
        interpolated_history = 0.0
        for axis in range(3):
            interpolated_old += areas[face, axis] * (
                w * velocity_old[other, axis] + (1.0 - w) * velocity_old[owner, axis]
            )
            interpolated_history += areas[face, axis] * (
                w * velocity_history[other, axis] + (1.0 - w) * velocity_history[owner, axis]
            )
        history = (w * weights[other, 0] + (1.0 - w) * weights[owner, 0]) * flux_old[face]
        history -= (w * weights[other, 1] + (1.0 - w) * weights[owner, 1]) * flux_older[face]
        mismatch = abs(flux_old[face] - interpolated_old)
        limiter = 1.0 - min(mismatch / (abs(relative_flux_old[face]) + tiny), 1.0)
        correction[face] = limiter * (history - interpolated_history)
    return correction


def face_flux_correction(
    time_levels: TimeLevels,
    mesh_data: MeshData,
    geo_data: GeometryData,
    boundaries: list[BoundaryPatchData],
    mesh_face_flux: np.ndarray | None = None,
) -> np.ndarray:
    """Return the correction that puts the old face flux into the Rhie-Chow flux, in m^3/s^2.

    The face value of ``H/A`` interpolates the cell velocity, whose transient
    source holds ``V/dt * u_old``. This correction, multiplied by the face
    value of ``V/a_P``, replaces the interpolated old velocity by the old face
    flux, so that a steady state does not depend on the time step. It is
    limited where the two differ by more than the flux itself.

    It is zero on boundary faces without a paired cell, and everywhere in a
    fully periodic domain: there the difference between face flux and
    interpolated velocity accumulates from step to step and, on a periodic
    Taylor-Green vortex, multiplies the velocity error.

    Parameters
    ----------
    time_levels : TimeLevels
        Earlier time levels and the step size.
    mesh_data, geo_data : dict
        Mesh topology and geometry.
    boundaries : list of dict
        Boundary patches with their velocity conditions.
    mesh_face_flux : numpy.ndarray, shape (n_faces,), optional
        Flux swept by the moving faces in m^3/s. The limiter then uses the
        relative flux, which a uniform frame velocity does not change.
    """
    periodic = (BoundaryStrategy.CYCLIC, BoundaryStrategy.EMPTY)
    if boundaries and all(
        boundary_strategy(patch["velocity_type"], "velocity") in periodic for patch in boundaries
    ):
        return np.zeros(mesh_data["n_faces"])
    weights = time_levels.cell_weights(geo_data)
    flux_old = time_levels.face_flux_old
    flux_older = time_levels.face_flux_older
    correction = _face_flux_correction(
        weights,
        time_levels.velocity_history(weights),
        time_levels.velocity_old,
        flux_old,
        flux_old if flux_older is None else flux_older,
        flux_old if mesh_face_flux is None else flux_old - mesh_face_flux,
        mesh_data["owners"],
        mesh_data["neighbours"],
        mesh_data["boundary_neighbour_cell"],
        geo_data["face_interpolation_weight"],
        geo_data["face_area_vector"],
        mesh_data["n_interior_faces"],
    )
    correction /= time_levels.time_step_size
    return correction
