"""Resolved settings consumed by the FVM numerical kernels."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

from ..motion.mesh_motion import MeshMotion, mesh_motion_to_dict
from ..sampling.base import FVMSampler
from .boundaries import BoundaryConfig, VelocityBoundary
from .case import FVMCase, InitialFields, RunPlan
from .mesh_quality import MeshQualityConfig
from .numerics import LinearSolverConfig, Numerics
from .output import Backup, LoggingConfig, Output
from .turbulence import TurbulenceConfig

ITERATIVE_TOLERANCE = 1e-10
"""Largest residual tolerance of an iterative solve that stands in for a direct one."""


@dataclass(frozen=True, slots=True)
class FVMConfiguration:
    """Settings of one FVM run after the execution backends are resolved.

    A multi-rank case selects PETSc, synchronous output and an iterative
    replacement of a serial direct solve. :meth:`from_case` applies these
    rules once; the solver and its kernels read only this object.
    """

    case_name: str
    cores: int
    numerics: Numerics
    run: RunPlan
    output: Output
    logging: LoggingConfig
    backup: Backup
    mesh_quality: MeshQualityConfig
    boundaries: tuple[BoundaryConfig, ...]
    velocity_boundaries: tuple[VelocityBoundary, ...]
    samplers: tuple[FVMSampler, ...]
    initial_conditions: InitialFields
    mesh_motion: MeshMotion | None

    @classmethod
    def from_case(cls, case: FVMCase) -> FVMConfiguration:
        """Return the resolved settings of ``case``.

        Raises
        ------
        ValueError
            If a linear-solver setting does not work with the execution backend.
        """
        numerics = case.numerics
        output = case.output
        if case.cores > 1:
            parallel_mode = (
                "petsc_replicated"
                if numerics.execution.parallel_mode == "petsc_replicated"
                or any(boundary.velocity_type == "cyclic" for boundary in case.boundaries)
                else "petsc_partitioned"
            )
            numerics = replace(
                numerics,
                execution=replace(
                    numerics.execution, linear_backend="petsc", parallel_mode=parallel_mode
                ),
                linear=_without_direct_solves(numerics.linear),
            )
            output = replace(output, asynchronous=False)
        _check_linear_solvers(numerics)
        return cls(
            case_name=case.name,
            cores=case.cores,
            numerics=numerics,
            run=case.run,
            output=output,
            logging=case.logging,
            backup=case.backup,
            mesh_quality=case.mesh_quality,
            boundaries=case.boundaries,
            velocity_boundaries=case.velocity_boundaries,
            samplers=case.samplers.samples,
            initial_conditions=case.initial_conditions,
            mesh_motion=case.mesh_motion,
        )

    def restart_configuration(self) -> dict[str, Any]:
        """Return the settings a restart backup must match.

        Only settings that change the computed solution are included. The
        execution backend, the linear-solver options, the output, logging,
        backup and sampler settings, the step-acceptance and mesh-quality
        limits, the core count and the end time may change when a run is
        continued. The initial fields are replaced by the saved state. A
        boundary velocity that is a Python function is identified by its
        qualified name.
        """
        numerics = self.numerics
        return {
            "time_step_size": numerics.time_step_size,
            "time_step_control": (
                None if numerics.time_step_control is None else asdict(numerics.time_step_control)
            ),
            "transport": asdict(numerics.transport),
            "schemes": asdict(numerics.schemes),
            "pimple": asdict(numerics.pimple),
            "turbulence": _turbulence_digest(numerics.turbulence),
            "start_time": self.run.start_time,
            "boundaries": [asdict(boundary) for boundary in self.boundaries],
            "velocity_boundaries": [asdict(item) for item in self.velocity_boundaries],
            "mesh_motion": (
                None if self.mesh_motion is None else mesh_motion_to_dict(self.mesh_motion)
            ),
        }


def _without_direct_solves(linear: LinearSolverConfig) -> LinearSolverConfig:
    """Return ``linear`` with tightly converged iterative solves in place of direct ones.

    The SciPy direct solver runs on one rank only.
    """
    pressure_solver = linear.pressure_solver or linear.linear_solver
    if linear.linear_solver == "spsolve":
        linear = replace(
            linear,
            linear_solver="bicgstab",
            momentum_tolerance=min(linear.momentum_tolerance, ITERATIVE_TOLERANCE),
            momentum_relative_tolerance=0.0,
        )
    if pressure_solver == "spsolve":
        linear = replace(
            linear,
            pressure_solver="amg",
            pressure_tolerance=min(linear.pressure_tolerance, ITERATIVE_TOLERANCE),
            pressure_relative_tolerance=0.0,
        )
    return linear


def _check_linear_solvers(numerics: Numerics) -> None:
    """Refuse linear-solver settings that do not work with the execution backend."""
    linear, execution = numerics.linear, numerics.execution
    uses_petsc = execution.linear_backend == "petsc"
    if uses_petsc:
        methods = {
            "momentum": linear.linear_solver,
            "pressure": linear.pressure_solver or linear.linear_solver,
        }
        invalid = {name: method for name, method in methods.items() if method == "spsolve"}
        if invalid:
            raise ValueError(
                "PETSc needs iterative solvers for momentum and pressure (bicgstab, or amg "
                f"for the pressure); got {invalid!r}"
            )
    elif linear.pressure_nullspace_method == "petsc":
        raise ValueError(
            "pressure_nullspace_method='petsc' requires execution.linear_backend='petsc'"
        )
    if (
        execution.parallel_mode == "petsc_partitioned"
        and linear.pressure_nullspace_method == "reference"
    ):
        raise ValueError(
            "petsc_partitioned requires pressure_nullspace_method='auto' or 'petsc': a "
            "reference row belongs to one rank and does not fix the pressure of the others"
        )


def _turbulence_digest(turbulence: TurbulenceConfig) -> dict[str, Any]:
    """Return the turbulence settings of the digest; only WALE has a ``wale_coefficient``."""
    values = asdict(turbulence)
    if turbulence.model != "wale":
        del values["wale_coefficient"]
    return values
