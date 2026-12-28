"""Samplers of the wall loads and of the wall resolution."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from openonda.core.file_output import append_csv_rows
from openonda.core.schedules import EverySteps, Schedule

from ..diagnostics.wall_loads import (
    SurfaceLoads,
    WallResolution,
    compute_surface_loads,
    compute_wall_resolution,
    merge_patch_results,
)
from ..io.logging import record_forces, record_y_plus
from .base import FVMSampler

if TYPE_CHECKING:
    from ..core.solver import FVMSolver
    from ..mesh.data import BoundaryPatchData

COEFFICIENT_NAMES = (
    "drag_coefficient",
    "lift_coefficient",
    "side_force_coefficient",
    "pitching_moment_coefficient",
)
FORCE_SAMPLE_COLUMNS = (
    "time",
    "time_step_size",
    "patch",
    *(f"{part}_force_{axis}" for part in ("pressure", "viscous", "total") for axis in "xyz"),
    *(f"moment_{axis}" for axis in "xyz"),
    *COEFFICIENT_NAMES,
    "rotational_power",
    "translational_power",
    "power",
)
"""CSV columns: time and step size in s, forces in N, moment in N*m, power in W."""

Y_PLUS_SAMPLE_COLUMNS = ("time", "patch", "min", "max", "avg")


def _selected_patches(
    solver: FVMSolver, patch_names: Sequence[str] | None
) -> list[BoundaryPatchData]:
    """Return the named patches with faces on this rank; ``None`` selects the walls."""
    if patch_names is None:
        return [patch for patch in solver.boundaries if patch.get("type") == "wall"]
    known = {boundary.name for boundary in solver.case.boundaries}
    if unknown := sorted(set(patch_names) - known):
        raise ValueError(f"Sampled patches {unknown} are not patches of the case: {sorted(known)}")
    return [patch for patch in solver.boundaries if patch["name"] in patch_names]


def wall_loads(
    solver: FVMSolver,
    patch_names: Sequence[str] | None,
    moment_centre: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
    parts: Mapping[str, Callable[[np.ndarray], np.ndarray]] | None = None,
) -> dict[str, SurfaceLoads]:
    """Return the load of the fluid on boundary patches; collective in a partitioned run.

    Parameters
    ----------
    solver : FVMSolver
        Solver at the state to evaluate. The viscous stress uses its effective
        viscosity, the molecular plus the eddy viscosity.
    patch_names : sequence of str or None
        Patches to integrate; ``None`` selects all walls.
    moment_centre : sequence of float, default=(0, 0, 0)
        Moment centre in m. On a moving mesh it is the start position of a point
        that moves with the mesh.
    parts : mapping of str to callable, optional
        Parts of the patches with a load of their own, as in :class:`ForceSampler`.
    """
    centre = np.asarray(moment_centre, dtype=np.float64)
    if solver.mesh_motion is not None:
        centre = solver.mesh_motion.current_position(centre)
    density = solver.case.numerics.transport.density
    viscosity = solver._kinematic_viscosity
    if solver.eddy_viscosity is not None:
        viscosity = viscosity + solver.eddy_viscosity
    loads = compute_surface_loads(
        solver.velocity,
        solver.kinematic_pressure,
        solver._velocity_gradient(),
        density * viscosity,
        density,
        solver.mesh_data,
        solver.geo_data,
        _selected_patches(solver, patch_names),
        centre,
        parts,
    )
    if solver.parallel.is_partitioned:
        loads = merge_patch_results(solver.parallel.comm.allgather(loads))
    return loads


def _motion_power(solver: FVMSolver, loads: SurfaceLoads) -> tuple[float, float]:
    """Return the power in W the fluid does on a moving body by its rotation and its translation.

    The rotational power is the shaft power if the moment centre lies on the
    rotation axis. Both are zero on a static mesh.
    """
    if solver.mesh_motion is None:
        return 0.0, 0.0
    kinematics = solver.mesh_motion.kinematics
    angular_velocity = kinematics.get_angular_velocity(solver.time)
    velocity = kinematics.get_velocity(solver.time)
    return (
        float(np.dot(loads.moment, angular_velocity)),
        float(np.dot(loads.total_force, velocity)),
    )


class ForceSampler(FVMSampler):
    """Record the forces, moments and force coefficients of boundary patches.

    Every sampled state adds one row per patch to ``samples/<name>.csv`` with the
    columns :data:`FORCE_SAMPLE_COLUMNS`. The coefficients divide by the dynamic
    pressure ``0.5 rho U^2`` and the reference area; drag, lift and side force
    are along x, y and z, and the pitching moment is about z. ``power`` is the
    power the fluid does on the body, on a deforming wall that of the local wall
    velocity.

    Parameters
    ----------
    patch_names : sequence of str or None, default=None
        Patches to integrate; ``None`` selects all walls.
    reference_velocity : float, default=1.0
        Reference speed ``U`` in m/s.
    reference_area : float, default=1.0
        Reference area in m^2.
    reference_length : float, default=1.0
        Reference length in m of the pitching-moment coefficient.
    moment_centre : sequence of float, default=(0, 0, 0)
        Moment centre in m, shape ``(3,)``. On a moving mesh it is the start
        position of a point that moves with the mesh.
    parts : mapping of str to callable, optional
        Parts of the patches that get a row of their own, named ``<patch>/<part>``
        in the column ``patch``. A function takes the present face centres in m,
        shape ``(n, 3)``, and returns a boolean array, True for the faces of the part.
    file_name : str or None, default='forces_history'
        Stem of the CSV file.
    schedule : EverySteps, EveryTime or FinalOnly, default=EverySteps(1)
        Accepted states that are sampled.
    initial : bool, default=True
        Sample the initial state.

    Examples
    --------
    >>> sampler = ForceSampler(["cube"], reference_velocity=2.0, reference_area=0.5)
    >>> sampler.name
    'forces_history'
    """

    def __init__(
        self,
        patch_names: Sequence[str] | None = None,
        reference_velocity: float = 1.0,
        reference_area: float = 1.0,
        reference_length: float = 1.0,
        moment_centre: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        parts: Mapping[str, Callable[[np.ndarray], np.ndarray]] | None = None,
        file_name: str | None = "forces_history",
        schedule: Schedule = EverySteps(1),
        initial: bool = True,
    ) -> None:
        super().__init__(file_name=file_name, schedule=schedule, initial=initial)
        if min(reference_velocity, reference_area, reference_length) <= 0.0:
            raise ValueError("The reference velocity, area and length must be positive")
        self.patch_names = patch_names
        self.reference_velocity = reference_velocity
        self.reference_area = reference_area
        self.reference_length = reference_length
        self.moment_centre = list(moment_centre)
        self.parts = dict(parts or {})
        if len(self.moment_centre) != 3:
            raise ValueError("moment_centre must have three coordinates")

    def config_dict(self) -> dict[str, Any]:
        """Return the JSON-compatible constructor arguments."""
        return {
            **super().config_dict(),
            "patch_names": self.patch_names,
            "reference_velocity": self.reference_velocity,
            "reference_area": self.reference_area,
            "reference_length": self.reference_length,
            "moment_centre": self.moment_centre,
            "parts": list(self.parts),
        }

    def sample(self, solver: FVMSolver) -> dict[str, SurfaceLoads]:
        """Return the load on every sampled patch; collective in a partitioned run."""
        return wall_loads(solver, self.patch_names, self.moment_centre, self.parts)

    def coefficients(self, loads: SurfaceLoads, density: float) -> dict[str, float]:
        """Return the force and pitching-moment coefficients for a density in kg/m^3."""
        force_scale = 0.5 * density * self.reference_velocity**2 * self.reference_area
        values = (
            *(loads.total_force / force_scale),
            loads.moment[2] / (force_scale * self.reference_length),
        )
        return {name: float(value) for name, value in zip(COEFFICIENT_NAMES, values, strict=True)}

    def write(self, solver: FVMSolver, directory: Path) -> None:
        """Append one row per patch and part to the CSV file and log the coefficients."""
        loads = self.sample(solver)
        if not solver.parallel.is_root:
            return
        density = solver.case.numerics.transport.density
        coefficients = {name: self.coefficients(load, density) for name, load in loads.items()}
        is_deforming = solver.mesh_motion is not None and solver.mesh_motion.deformation is not None
        rows = []
        for name, load in loads.items():
            rotational_power, translational_power = _motion_power(solver, load)
            power = load.wall_power if is_deforming else rotational_power + translational_power
            rows.append(
                [
                    solver.time,
                    solver.solved_time_step_size,
                    name,
                    *load.pressure_force,
                    *load.viscous_force,
                    *load.total_force,
                    *load.moment,
                    *coefficients[name].values(),
                    rotational_power,
                    translational_power,
                    power,
                ]
            )
        append_csv_rows(directory / f"{self.name}.csv", FORCE_SAMPLE_COLUMNS, rows)
        record_forces(solver.logger, coefficients)


class YPlusSampler(FVMSampler):
    """Record the smallest, largest and mean ``y+`` of the first cells at walls.

    Parameters
    ----------
    patch_names : sequence of str or None, default=None
        Patches to evaluate; ``None`` selects all walls.
    file_name : str or None, default=None
        Stem of the CSV file with the columns :data:`Y_PLUS_SAMPLE_COLUMNS`;
        ``None`` writes the statistics to the debug log only.
    schedule : EverySteps, EveryTime or FinalOnly, default=EverySteps(1)
        Accepted states that are sampled.
    initial : bool, default=True
        Sample the initial state.

    Examples
    --------
    >>> YPlusSampler(["cube"]).patch_names
    ['cube']
    """

    def __init__(
        self,
        patch_names: Sequence[str] | None = None,
        *,
        file_name: str | None = None,
        schedule: Schedule = EverySteps(1),
        initial: bool = True,
    ) -> None:
        super().__init__(file_name=file_name, schedule=schedule, initial=initial)
        self.patch_names = patch_names

    def config_dict(self) -> dict[str, Any]:
        """Return the JSON-compatible constructor arguments."""
        return {**super().config_dict(), "patch_names": self.patch_names}

    def sample(self, solver: FVMSolver) -> Mapping[str, WallResolution]:
        """Return the ``y+`` statistics of every sampled patch; collective in a partitioned run."""
        statistics = compute_wall_resolution(
            solver.velocity,
            solver._kinematic_viscosity,
            solver.mesh_data,
            solver.geo_data,
            _selected_patches(solver, self.patch_names),
        )
        if solver.parallel.is_partitioned:
            statistics = merge_patch_results(solver.parallel.comm.allgather(statistics))
        return statistics

    def write(self, solver: FVMSolver, directory: Path) -> None:
        """Log the statistics and append one row per patch to the CSV file, if there is one."""
        statistics = self.sample(solver)
        if not solver.parallel.is_root:
            return
        record_y_plus(solver.logger, statistics)
        if self.file_name is not None:
            rows = [
                [solver.time, name, values.minimum, values.maximum, values.mean]
                for name, values in sorted(statistics.items())
            ]
            append_csv_rows(directory / f"{self.name}.csv", Y_PLUS_SAMPLE_COLUMNS, rows)
