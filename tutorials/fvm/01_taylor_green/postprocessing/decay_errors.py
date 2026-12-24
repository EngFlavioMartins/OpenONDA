"""Errors of a run against the exact viscous decay of the Taylor-Green vortex."""

from collections.abc import Callable

import numpy as np

import openonda.fvm as fvm


def relative_l2(numerical: np.ndarray, analytic: np.ndarray, cell_volume: np.ndarray) -> float:
    """Return the volume-weighted L2 error of a vector field over the norm of the exact one."""
    numerator = np.sum(cell_volume[:, None] * (numerical - analytic) ** 2)
    denominator = np.sum(cell_volume[:, None] * analytic**2)
    return float(np.sqrt(numerator / denominator))


def flow_integrals(fields: fvm.AnalysisSnapshot) -> tuple[float, float]:
    """Return the kinetic energy and the enstrophy per unit density, summed over the cells."""
    energy = 0.5 * np.sum(fields.cell_volume * np.sum(fields.velocity**2, axis=1))
    enstrophy = 0.5 * np.sum(fields.cell_volume * np.sum(fields.vorticity**2, axis=1))
    return float(energy), float(enstrophy)


def history_row(
    fields: fvm.AnalysisSnapshot,
    exact_velocity: Callable[[np.ndarray, float, float], np.ndarray],
    kinematic_viscosity: float,
    initial_energy: float,
    initial_enstrophy: float,
) -> dict[str, float]:
    """Return one row of ``history.csv``: integrals and errors at the current time.

    The velocity decays as exp(-2 nu t), the energy and the enstrophy as its square.
    """
    velocity = exact_velocity(fields.cell_centre, fields.time, kinematic_viscosity)
    energy, enstrophy = flow_integrals(fields)
    decay = np.exp(-4.0 * kinematic_viscosity * fields.time)
    exact_energy, exact_enstrophy = initial_energy * decay, initial_enstrophy * decay
    return {
        "time": fields.time,
        "total_kinetic_energy": energy,
        "analytic_total_kinetic_energy": exact_energy,
        "total_kinetic_energy_relative_error": abs(energy - exact_energy) / exact_energy,
        "velocity_l2_error": relative_l2(fields.velocity, velocity, fields.cell_volume),
        "total_enstrophy": enstrophy,
        "analytic_total_enstrophy": exact_enstrophy,
        "total_enstrophy_relative_error": abs(enstrophy - exact_enstrophy) / exact_enstrophy,
        "max_continuity_error": fields.max_continuity_error,
        "max_courant_number": fields.max_courant_number,
    }
