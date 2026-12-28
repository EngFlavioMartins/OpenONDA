"""Global flow integrals and particle statistics of the VPM flow."""

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from openonda.core.file_output import append_csv_rows
from openonda.core.sampling import Sampler
from openonda.core.schedules import EverySteps, Schedule

from ..io.logging import flow_diagnostics

if TYPE_CHECKING:
    from ..core.solver import VPMSolver
    from ..vlm.solver import VLMSolver
    from .manager import SamplingContext

__all__ = ["FlowIntegralsSampler"]

# Columns of the table, in the order of the file; the units are those of ParticleFieldEvaluation.
_SCALAR_COLUMNS = (
    "total_kinetic_energy",
    "energy_measurement",
    "total_enstrophy",
    "test_filtered_enstrophy",
    "kinetic_energy_rate",
    "kinetic_energy_rate_source",
    "viscous_kinetic_energy_rate",
    "total_helicity",
    "vortex_strength_magnitude_sum",
)
_VECTOR_COLUMNS = ("net_vortex_strength", "linear_impulse", "angular_impulse")
_RESOLUTION_COLUMNS = (
    "mean_core_radius",
    "mean_overlap_ratio",
    "max_overlap_ratio",
    "vorticity_divergence_error",
    "vortex_strength_misalignment_degrees",
)
# Column of the largest value over the particles, by attribute of ParticleStateMetrics.
_STATE_COLUMNS = {
    "strain_increment_infinity": "strain_increment_infinity",
    "strain_increment_spectral": "strain_increment_spectral",
    "maximum_particle_strength": "maximum_particle_strength",
    "maximum_particle_vorticity": "maximum_vorticity",
}


def _components(name: str, vector: np.ndarray) -> dict[str, float]:
    """Return the columns ``name_x``, ``name_y`` and ``name_z`` of a vector."""
    return {f"{name}_{axis}": float(value) for axis, value in zip("xyz", vector, strict=True)}


def _mean(values: np.ndarray) -> float:
    """Return the mean of ``values``, or zero without particles."""
    return float(values.mean()) if len(values) else 0.0


def _particle_statistics(solver: "VPMSolver") -> dict[str, float]:
    """Return the strength, core radius (m) and viscosity (m^2/s) statistics of the particles."""
    particles = solver.particles
    magnitude = np.linalg.norm(particles.vortex_strength_cpu(), axis=1)
    core_radius = particles.core_radius_cpu()
    eddy_viscosity = particles.eddy_viscosity_cpu()
    effective_viscosity = particles.effective_viscosity_cpu()
    return {
        "n_particles": len(particles),
        "max_vortex_strength_magnitude": float(magnitude.max(initial=0.0)),
        "min_particle_core_radius": float(core_radius.min()) if len(core_radius) else 0.0,
        "mean_particle_core_radius": _mean(core_radius),
        "max_particle_core_radius": float(core_radius.max(initial=0.0)),
        "mean_eddy_viscosity": _mean(eddy_viscosity),
        "max_eddy_viscosity": float(eddy_viscosity.max(initial=0.0)),
        "mean_effective_viscosity": _mean(effective_viscosity),
        "max_effective_viscosity": float(effective_viscosity.max(initial=0.0)),
    }


def flow_integral_row(solver: "VPMSolver") -> dict[str, Any]:
    """Return one row of the table by column name, for the present state of ``solver``."""
    integrals = solver.flow_integrals
    row: dict[str, Any] = {"time": solver.time}
    row.update({name: integrals[name] for name in _SCALAR_COLUMNS})
    for name in _VECTOR_COLUMNS:
        row.update(_components(name, integrals[name]))
    row.update(_particle_statistics(solver))
    resolution = solver._particle_resolution_metrics
    row.update({name: resolution.get(name, math.nan) for name in _RESOLUTION_COLUMNS})
    row.update(solver.stabilization.diagnostics)
    if solver.spectral_closure is not None:
        row.update(solver.spectral_closure.statistics.as_row())
    if solver.solenoidal_projection is not None:
        row.update(solver.solenoidal_projection.statistics.as_row())
    if solver.vlm_solver is not None:
        row.update(_bound_columns(solver.vlm_solver, integrals))
    metrics = solver._accepted_state_metrics
    row.update(
        {
            column: math.nan if metrics is None else getattr(metrics, attribute)
            for column, attribute in _STATE_COLUMNS.items()
        }
    )
    return row


def _bound_columns(vlm: "VLMSolver", integrals: dict[str, Any]) -> dict[str, float]:
    """Return impulse and strength of the lifting surfaces, alone and with the particles."""
    impulse = vlm.compute_bound_linear_impulse()
    strength = vlm.compute_total_bound_vortex_strength()
    coupled_impulse = integrals["linear_impulse"] + impulse
    coupled_strength = integrals["net_vortex_strength"] + strength
    columns = {}
    for index, axis in enumerate("xyz"):
        columns[f"bound_linear_impulse_{axis}"] = float(impulse[index])
        columns[f"coupled_linear_impulse_{axis}"] = float(coupled_impulse[index])
        columns[f"bound_vortex_strength_{axis}"] = float(strength[index])
        columns[f"coupled_vortex_strength_{axis}"] = float(coupled_strength[index])
    return columns


class FlowIntegralsSampler(Sampler):
    """Append the flow integrals of each sampled state to ``flow_integrals.csv``.

    The table holds kinetic energy, enstrophy, helicity, total vortex strength and the impulses,
    all per unit density, the statistics and the resolution of the particles, and the record of
    the particle control. Lifting surfaces add their bound strength and impulse, the turbulence
    closure and the solenoidal projection what they removed in the last step.

    Parameters
    ----------
    file_name : str, default='flow_integrals'
    schedule : EverySteps, EveryTime or FinalOnly, default=EverySteps(1)
    initial : bool, default=True
        Output arguments of :class:`~openonda.core.sampling.Sampler`.
    """

    requires_flow_integrals = True

    def __init__(
        self,
        *,
        file_name: str = "flow_integrals",
        schedule: Schedule = EverySteps(1),
        initial: bool = True,
    ) -> None:
        super().__init__(file_name=file_name, schedule=schedule, initial=initial)

    def write(self, context: "SamplingContext") -> None:
        """Append the integrals of the current state and log them."""
        solver = context.solver
        flow_diagnostics(solver)
        path = context.output_directory / f"{self.name}.csv"
        if not context.continuing_output:
            path.unlink(missing_ok=True)
        row = flow_integral_row(solver)
        append_csv_rows(path, tuple(row), [tuple(row.values())])
