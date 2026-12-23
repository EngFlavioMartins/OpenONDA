"""Record of one FVM time step: convergence, mass conservation and field ranges."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..solve.linear_interface import LinearSolveResult
from .fields import enstrophy_from_gradient

if TYPE_CHECKING:
    from ..core.parallel import ParallelContext
    from ..core.solver import FVMSolver


@dataclass(frozen=True)
class OuterCorrectorDiagnostics:
    """Convergence after one outer corrector of the PIMPLE loop.

    Attributes
    ----------
    index : int
        Number of the outer corrector, counted from zero.
    velocity_residual : float
        Relative residual of the momentum equation.
    kinematic_pressure_residual : float
        Relative residual of the pressure equation.
    max_continuity_error : float
        Largest velocity divergence of a cell in 1/s.
    state_update : float
        Relative change of velocity and pressure over the corrector, which
        ends the outer loop when it falls below the tolerance.
    """

    index: int
    velocity_residual: float
    kinematic_pressure_residual: float
    max_continuity_error: float
    state_update: float = 0.0


@dataclass(frozen=True)
class StepDiagnostics:
    """Convergence, mass conservation and field ranges of one time step.

    ``solution/diagnostics.jsonl`` holds one such record per accepted step, and
    the acceptance limits of the run are checked against it. All values cover
    the whole mesh, on any number of ranks.

    Attributes
    ----------
    step : int
        Number of the step, counted from one.
    time : float
        Time at the end of the step in s.
    time_step_size : float
        Step size in s.
    residuals : dict[str, float]
        Relative residual of each equation.
    outer_correctors : tuple of OuterCorrectorDiagnostics
        Convergence of each outer corrector.
    linear_solves : tuple of LinearSolveResult
        Every linear solve of the step.
    max_continuity_error : float
        Largest velocity divergence of a cell in 1/s.
    sum_absolute_continuity_error : float
        Sum over the cells of the magnitude of their net outflow in m^3/s.
    net_boundary_volumetric_flux : float
        Net outflow through the boundary in m^3/s.
    max_courant_number : float
        Largest Courant number of a cell.
    min_velocity, max_velocity : tuple[float, float, float]
        Smallest and largest value of each velocity component in m/s.
    min_kinematic_pressure, max_kinematic_pressure : float
        Range of the pressure over density in m^2/s^2.
    n_nonfinite_values : int
        Number of values that are infinite or not a number.
    total_kinetic_energy : float
        Kinetic energy of the fluid in J.
    total_enstrophy : float
        Half the volume integral of the squared vorticity in m^3/s^2.
    max_velocity_magnitude : float
        Largest speed in m/s.
    min_eddy_viscosity, max_eddy_viscosity : float or None
        Range of the eddy viscosity in m^2/s; ``None`` without a turbulence model.
    warnings : tuple[str, ...]
        Exceeded warning limits.
    """

    step: int
    time: float
    time_step_size: float
    residuals: dict[str, float]
    outer_correctors: tuple[OuterCorrectorDiagnostics, ...]
    linear_solves: tuple[LinearSolveResult, ...]
    max_continuity_error: float
    sum_absolute_continuity_error: float
    net_boundary_volumetric_flux: float
    max_courant_number: float
    min_velocity: tuple[float, float, float]
    max_velocity: tuple[float, float, float]
    min_kinematic_pressure: float
    max_kinematic_pressure: float
    n_nonfinite_values: int
    total_kinetic_energy: float
    total_enstrophy: float
    max_velocity_magnitude: float
    min_eddy_viscosity: float | None = None
    max_eddy_viscosity: float | None = None
    warnings: tuple[str, ...] = ()


def _global_range(
    parallel: ParallelContext, values: np.ndarray
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the smallest and largest value of each column over all ranks, without the NaNs."""
    columns = values.reshape(len(values), -1)
    minimum = np.fmin.reduce(columns, axis=0, initial=np.inf)
    maximum = np.fmax.reduce(columns, axis=0, initial=-np.inf)
    return (
        tuple(float(parallel.global_min(float(value))) for value in minimum),
        tuple(float(parallel.global_max(float(value))) for value in maximum),
    )


def build_step_diagnostics(
    solver: FVMSolver, step_time_step_size: float, residuals: Mapping[str, float]
) -> StepDiagnostics:
    """Return the record of the solved, not yet accepted step; collective.

    Parameters
    ----------
    solver : FVMSolver
        Solver whose fields hold the end of the step. Its
        ``max_courant_number`` is updated.
    step_time_step_size : float
        Step size in s.
    residuals : mapping
        Relative residual of each equation.
    """
    parallel = solver.parallel
    n_owned = parallel.n_owned if parallel.is_partitioned else solver.mesh_data["n_cells"]
    velocity = solver.velocity[:n_owned]
    pressure = solver.kinematic_pressure[:n_owned]
    volume = solver.geo_data["cell_volume"][:n_owned]
    solver.max_courant_number = solver._measure_maximum_courant_number(step_time_step_size)

    checked = [velocity, pressure, solver.volumetric_face_flux]
    eddy_viscosity_range = {}
    if solver.eddy_viscosity is not None:
        eddy_viscosity = solver.eddy_viscosity[:n_owned]
        checked.append(eddy_viscosity)
        (minimum,), (maximum,) = _global_range(parallel, eddy_viscosity)
        eddy_viscosity_range = {"min_eddy_viscosity": minimum, "max_eddy_viscosity": maximum}
    n_nonfinite = sum(int(np.count_nonzero(~np.isfinite(values))) for values in checked)
    min_velocity, max_velocity = _global_range(parallel, velocity)
    (min_pressure,), (max_pressure,) = _global_range(parallel, pressure)
    speed_squared = np.sum(velocity * velocity, axis=1)
    finite_speed_squared = np.where(np.isfinite(speed_squared), speed_squared, 0.0)
    kinetic_energy = (
        0.5
        * solver._configuration.numerics.transport.density
        * float(np.sum(volume * speed_squared))
    )
    enstrophy = enstrophy_from_gradient(solver._velocity_gradient(), volume)
    boundary_flux = solver.volumetric_face_flux[solver.mesh_data["n_interior_faces"] :]
    return StepDiagnostics(
        step=solver.step + 1,
        time=solver.time + step_time_step_size,
        time_step_size=float(step_time_step_size),
        residuals={name: float(value) for name, value in residuals.items()},
        outer_correctors=solver.algorithm.last_outer_diagnostics,
        linear_solves=tuple(solver.algorithm.last_linear_results),
        max_continuity_error=solver.max_continuity_error,
        sum_absolute_continuity_error=solver.sum_absolute_continuity_error,
        net_boundary_volumetric_flux=float(parallel.global_sum(float(np.sum(boundary_flux)))),
        max_courant_number=solver.max_courant_number,
        min_velocity=min_velocity,
        max_velocity=max_velocity,
        min_kinematic_pressure=min_pressure,
        max_kinematic_pressure=max_pressure,
        n_nonfinite_values=int(parallel.global_sum(n_nonfinite)),
        total_kinetic_energy=float(parallel.global_sum(kinetic_energy)),
        total_enstrophy=float(parallel.global_sum(enstrophy)),
        max_velocity_magnitude=float(
            parallel.global_max(float(np.sqrt(np.max(finite_speed_squared, initial=0.0))))
        ),
        **eddy_viscosity_range,
    )
