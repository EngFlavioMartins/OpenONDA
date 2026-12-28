"""Log records of the FVM solver: the quantities of a step, the reports of a run.

The solver writes through a :class:`~openonda.core.log_style.StepLog`. The
functions here turn the diagnostics of the FVM into its sections.
"""

from __future__ import annotations

from collections.abc import Mapping
import sys
from typing import TYPE_CHECKING, Any

from openonda.core import log_style
from openonda.core.profiling import Profiler

if TYPE_CHECKING:
    from ..config.numerics import LinearSolverConfig
    from ..core.solver import FVMSolver
    from ..diagnostics.wall_loads import WallResolution

_MIB = 1024.0 * 1024.0  # bytes

# Labels of the residuals, in the order of the log.
_RESIDUAL_LABELS = {
    "velocity": "residual, velocity",
    "velocity_increment": "residual, velocity increment",
    "velocity_x": "residual, velocity x",
    "velocity_y": "residual, velocity y",
    "velocity_z": "residual, velocity z",
    "kinematic_pressure": "residual, pressure",
    "initial_kinematic_pressure": "residual, pressure initial",
}


def standalone_report(topic: str, *rows: log_style.Row, warning: bool = False) -> None:
    """Print a mesh or linear-algebra report made outside a solver.

    Solver code reports through its :class:`~openonda.core.log_style.StepLog`;
    this function gives library operations without a solver the same layout.
    """
    print(
        log_style.block_section(topic, rows), file=sys.stderr if warning else sys.stdout, flush=True
    )


def _record(log: log_style.StepLog, title: str, rows: list[log_style.Row]) -> None:
    """Add a section to the open step; outside a step only the debug mode writes it."""
    if rows and log.enabled and (log.in_step or log.debug_enabled):
        log.section(title, *rows)


def record_convergence(log: log_style.StepLog, residuals: dict[str, float]) -> None:
    """Record the nonlinear and linear residuals; the simple layout shows velocity and pressure."""
    if log.debug_enabled:
        keys = [key for key in _RESIDUAL_LABELS if key in residuals]
        keys.extend(key for key in residuals if key not in keys)
        rows = [(_RESIDUAL_LABELS.get(key, key), f"{float(residuals[key]):.3e}") for key in keys]
    else:
        rows = [
            (_RESIDUAL_LABELS[key], f"{float(residuals[key]):.2e}")
            for key in ("velocity", "kinematic_pressure")
            if key in residuals
        ]
    _record(log, "convergence", rows)


def record_continuity(log: log_style.StepLog, maximum: float, total: float) -> None:
    """Record the largest divergence in 1/s and the summed imbalance of the cells in m^3/s."""
    if log.debug_enabled:
        rows: list[log_style.Row] = [
            ("continuity error, max", f"{maximum:.3e}", "1/s"),
            ("cell imbalance, sum", f"{total:.3e}", "m^3/s"),
        ]
    else:
        rows = [("continuity error, max", f"{maximum:.2e}", "1/s")]
    _record(log, "conservation", rows)


def record_courant(
    log: log_style.StepLog, time_step_size: float, maximum: float, target: float | None
) -> None:
    """Record the time step in s and the global Courant number."""
    detailed = log.debug_enabled
    rows: list[log_style.Row] = [
        ("time step", f"{time_step_size:.3e}", "s"),
        ("courant, max", f"{maximum:.3e}" if detailed else f"{maximum:.3f}"),
    ]
    if detailed and target is not None:
        rows.append(("courant target", f"{target:.3e}"))
    _record(log, "time control", rows)


def record_y_plus(log: log_style.StepLog, statistics: Mapping[str, WallResolution]) -> None:
    """Record the wall resolution of every wall patch; debug mode only."""
    if not log.debug_enabled:
        return
    rows: list[log_style.Row] = []
    for name, values in statistics.items():
        rows.extend(
            (
                (f"{name}, y+ min", f"{values.minimum:.3e}"),
                (f"{name}, y+ mean", f"{values.mean:.3e}"),
                (f"{name}, y+ max", f"{values.maximum:.3e}"),
            )
        )
    _record(log, "wall resolution", rows)


def record_forces(log: log_style.StepLog, coefficients: Mapping[str, Mapping[str, float]]) -> None:
    """Record the force coefficients of every patch; the simple layout shows the drag."""
    labels = {"drag": "drag_coefficient"}
    if log.debug_enabled:
        labels |= {"lift": "lift_coefficient", "pitching moment": "pitching_moment_coefficient"}
    rows: list[log_style.Row] = [
        (f"{patch}, {label}", f"{values[name]:.4f}")
        for patch, values in coefficients.items()
        for label, name in labels.items()
    ]
    _record(log, "aerodynamic loads", rows)


def record_turbulence(
    log: log_style.StepLog,
    minimum: float,
    maximum: float,
    mean: float,
    kinematic_viscosity: float,
) -> None:
    """Record the eddy viscosity and the molecular viscosity it adds to, both in m^2/s."""
    values = {"min": minimum, "mean": mean, "max": maximum}
    if not log.debug_enabled:
        rows: list[log_style.Row] = [
            (f"eddy viscosity, {name}", float(value), "m^2/s") for name, value in values.items()
        ]
    else:
        rows = [
            (f"eddy viscosity, {name}", f"{value:.3e}", "m^2/s") for name, value in values.items()
        ]
        rows += [
            (f"viscosity ratio, {name}", f"{values[name] / kinematic_viscosity:.3e}")
            for name in ("min", "max")
        ]
    _record(log, "turbulence", rows)


def end_step(log: log_style.StepLog, elapsed: float, *, accepted: bool) -> bool:
    """Add the step timing, close the step and publish it when it is due.

    Returns
    -------
    bool
        Whether the step was published.
    """
    if accepted and log.in_step:
        rows: list[log_style.Row] = [("step wall time", f"{elapsed:.2f}", "s")]
        if log.debug_enabled:
            rows.append(("cumulative wall time", f"{log.wall_time + elapsed:.3e}", "s"))
        log.section("timing", *rows)
    return log.end_step(elapsed, accepted=accepted)


def record_profile(log: log_style.StepLog, record: dict[str, Any]) -> None:
    """Record the section times of a profiled, published step; debug mode only."""
    if not log.debug_enabled:
        return
    rows: list[log_style.Row] = [("sections, max over ranks:", "")]
    for name, values in record["sections"].items():
        seconds = values["seconds"]
        rows.append((f"  {name}", f"{seconds['max']:.3f}", "s"))
        if "fraction_of_step" in values:
            rows.append((f"  {name}, share", f"{100.0 * values['fraction_of_step']:.1f}", "%"))
    for name, values in record["details"].items():
        rows.append((f"  {name}, max", f"{values['max']:.0f}"))
    memory = record["memory"]
    rows.extend(
        (
            ("memory:", ""),
            (
                "  resident, all ranks",
                f"{memory['total_resident_end_bytes'] / _MIB:.1f}",
                "MiB",
            ),
            ("  slowest rank", f"{record['step_seconds']['max']:.3f}", "s"),
        )
    )
    log.section("performance profile", *rows)


def close_log(
    log: log_style.StepLog,
    *,
    status: str,
    failure: BaseException | None = None,
    profiler: Profiler | None = None,
) -> None:
    """Write the run summary and the runtime profile, then close the log. Idempotent."""
    if log.closed:
        return
    log.abandon_step()
    if log.enabled:
        mean = log.wall_time / log.n_steps if log.n_steps else 0.0
        rows: list[log_style.Row] = [
            ("status", str(status)),
            ("steps", f"{log.n_steps:,}"),
            ("wall time, total", f"{log.wall_time:.3e}", "s"),
            ("wall time, mean per step", f"{mean:.3f}", "s"),
        ]
        if failure is not None:
            rows.append(("error", f"{type(failure).__name__}: {failure}"))
        log.section(f"run {status}", *rows)
        if profiler is not None and profiler.enabled:
            log.report(profiler.report("FVM runtime profile"))
    log.close()


def _run_rows(solver: FVMSolver) -> list[log_style.Row]:
    """Return the case, the ranks and the back ends."""
    config = solver._configuration
    execution = config.numerics.execution
    return [
        ("case", str(config.case_name)),
        ("execution mode", execution.parallel_mode),
        ("mpi ranks", str(solver.parallel.size)),
        ("operator backend", execution.operator_backend),
        ("linear backend", execution.linear_backend),
    ]


def _mesh_rows(solver: FVMSolver) -> list[log_style.Row]:
    """Return the size of the mesh and of the part of rank 0."""
    mesh = solver.mesh_data
    partition = solver.parallel.partition
    if partition is None:
        return [
            ("cells", f"{mesh['n_cells']:,}"),
            ("faces", f"{mesh['n_faces']:,}"),
            ("faces, interior", f"{mesh['n_interior_faces']:,}"),
            ("boundary patches", str(len(mesh["boundary"]))),
        ]
    return [
        ("cells, global", f"{partition.n_global_cells:,}"),
        ("cells, rank 0 owned", f"{solver.parallel.n_owned:,}"),
        ("faces, rank 0 local", f"{mesh['n_faces']:,}"),
        ("patches, configured", str(len(solver._configuration.boundaries))),
    ]


def _numerics_rows(solver: FVMSolver) -> list[log_style.Row]:
    """Return the schemes, solvers and corrector counts."""
    config = solver._configuration
    numerics = config.numerics
    methods = _linear_methods(numerics.linear)
    # A run on several ranks replaces the direct solves of the case.
    chosen = _linear_methods(solver.case.numerics.linear)
    replaced = [equation for equation in methods if methods[equation] != chosen[equation]]
    rows: list[log_style.Row] = [
        ("time step", f"{numerics.time_step_size:.3e}", "s"),
        ("end time", f"{config.run.end_time:.3e}", "s"),
        ("time scheme", numerics.schemes.time_scheme),
        ("convection scheme", numerics.schemes.convection_scheme),
        ("gradient scheme", numerics.schemes.gradient_scheme),
        *((f"{equation} solver", method) for equation, method in methods.items()),
    ]
    if replaced:
        rows.append(
            (
                "direct solves",
                f"{' and '.join(replaced)} by BiCGSTAB or AMG to 1e-10 under MPI",
            )
        )
    rows += [
        ("correctors", str(numerics.pimple.n_correctors)),
        ("outer correctors", str(numerics.pimple.n_outer_correctors)),
    ]
    return rows


def _linear_methods(linear: LinearSolverConfig) -> dict[str, str]:
    """Return the linear solver of each equation."""
    return {
        "momentum": linear.linear_solver,
        "pressure": linear.pressure_solver or linear.linear_solver,
    }


def _physics_rows(solver: FVMSolver) -> list[log_style.Row]:
    """Return the fluid and the turbulence model."""
    numerics = solver._configuration.numerics
    return [
        ("density", f"{numerics.transport.density:.6g}", "kg/m^3"),
        ("kinematic viscosity", f"{numerics.transport.kinematic_viscosity:.6e}", "m^2/s"),
        ("turbulence model", numerics.turbulence.model),
    ]


def _boundary_rows(solver: FVMSolver) -> list[log_style.Row]:
    """Return the conditions of every patch."""
    return [
        row
        for boundary in solver._configuration.boundaries
        for row in (
            (f"{boundary.name}, velocity", str(boundary.velocity_type)),
            (f"{boundary.name}, pressure", str(boundary.pressure_type)),
            (f"{boundary.name}, value", str(boundary.velocity_value)),
        )
    ]


def _output_rows(solver: FVMSolver, initialization_seconds: float) -> list[log_style.Row]:
    """Return the files, their schedules and the construction time in s."""
    config = solver._configuration
    output, backup = config.output, config.backup
    in_background = output.asynchronous and not solver.parallel.is_partitioned
    return [
        ("solution directory", str(solver.solution_dir)),
        ("log file", str(solver.logger.path)),
        ("log mode", config.logging.mode),
        ("log interval", config.logging.schedule.describe()),
        ("visualization", "VTK XML, cell-centred, appended binary"),
        ("output compression", str(output.compression).upper()),
        ("output scheduling", "asynchronous" if in_background else "synchronous"),
        (
            "visualization cadence",
            "initial and final" if output.schedule is None else output.schedule.describe(),
        ),
        ("restart cadence", "disabled" if backup.schedule is None else backup.schedule.describe()),
        ("visualization ghost layers", str(output.ghost_layers)),
        ("initialization time", f"{initialization_seconds:.3e}", "s"),
    ]


def configuration_report(
    solver: FVMSolver, initialization_seconds: float
) -> log_style.FormattedText:
    """Return the report of the configuration, written once the solver is constructed.

    Parameters
    ----------
    solver : FVMSolver
        The constructed solver.
    initialization_seconds : float
        Wall time of the construction in s.
    """
    return log_style.block_report(
        "FVM SOLVER CONFIGURATION",
        [
            ("RUN", _run_rows(solver)),
            ("MESH", _mesh_rows(solver)),
            ("NUMERICS", _numerics_rows(solver)),
            ("PHYSICS", _physics_rows(solver)),
            ("BOUNDARY CONDITIONS", _boundary_rows(solver)),
            ("MONITORING AND OUTPUT", _output_rows(solver, initialization_seconds)),
        ],
    )
