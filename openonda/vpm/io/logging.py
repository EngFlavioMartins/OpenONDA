"""Log reports of the VPM solver: the diagnostics of a step and the reports of a run.

The solver writes through a :class:`~openonda.core.log_style.StepLog` held in
``solver.logger``. The functions here build its sections and reports.
"""

from typing import TYPE_CHECKING

import taichi as ti

from openonda.core import log_style

from ..config.stabilization import StabilizationConfig
from ..runtime.backend import active_precision

if TYPE_CHECKING:
    from ..core.solver import VPMSolver
    from ..vlm.solver import VLMSolver

# Vorticity equation of each flow model.
FLOW_MODEL_DESCRIPTIONS = {
    "dns": "DNS ::: (omega . grad) u + nu lap omega",
    "les": "LES ::: (omega . grad) u + (nu + nu_t) lap omega",
    "inviscid": "INV ::: (omega . grad) u",
}


def run_header(precision: str, backend: str) -> log_style.FormattedText:
    """Return the report that opens a VPM run."""
    return log_style.run_header(
        "VPM", precision, ("backend", backend), ("Taichi", str(ti.__version__))
    )


def flow_diagnostics(system: "VPMSolver") -> None:
    """Write the flow integrals of the present step."""
    log = system.logger
    if log.muted:
        return
    values = system.flow_integrals
    source = values["kinetic_energy_rate_source"]
    rate_label = (
        "viscous estimate / density" if source.endswith("viscous_rate") else "energy rate / density"
    )
    energy = (
        ("kinetic energy / density", values["total_kinetic_energy"], "m^5/s^2"),
        (rate_label, values["kinetic_energy_rate"], "m^5/s^3"),
        ("viscous contribution", values["viscous_kinetic_energy_rate"], "m^5/s^3"),
    )
    rows = (
        ("strength, magnitude sum", values["vortex_strength_magnitude_sum"], "m^3/s"),
        ("strength, net", tuple(values["net_vortex_strength"]), "m^3/s"),
        ("linear impulse / density", tuple(values["linear_impulse"]), "m^4/s"),
        ("angular impulse / density", tuple(values["angular_impulse"]), "m^5/s"),
        ("enstrophy", values["total_enstrophy"], "m^3/s^2"),
        ("helicity", values["total_helicity"], "m^4/s^2"),
        ("centroid", tuple(values["vortex_centroid"]), "m"),
    )
    log.publish(
        system.step,
        system.time,
        system.elapsed_wall_time,
        total_steps=None if system._external_clock else system._run_final_step,
        sections=(("energy", energy), ("flow integrals", rows)),
    )
    if system.vlm_solver is not None:
        vlm_forces(system)


def startup(system: "VPMSolver") -> None:
    """Write the settings of the run."""
    system.logger.report(solver_info(system))


def run_finished(system: "VPMSolver", status: str, failure: BaseException | None = None) -> None:
    """Report how the run ended, also with a muted log."""
    labels = {
        "resolution_lost": "Stopped (resolution limit)",
        "unstable": "Stopped (invalid particle state)",
    }
    label = labels.get(status, status.capitalize())
    rows = [
        ("status", label),
        ("invalid step" if status == "unstable" else "accepted step", system.step),
        ("physical time", system.time, "s"),
        ("elapsed", log_style.elapsed_time(system.elapsed_wall_time)),
    ]
    if failure is not None:
        rows.append((type(failure).__name__, str(failure)))
    system.logger.report(log_style.block_report("VPM run finished", [("run", rows)]))
    system.logger.abandon_step()


def _solver_rows(system: "VPMSolver") -> list[log_style.Row]:
    """Return the rows of the run section."""
    induction = system.induction
    rows: list[log_style.Row] = [
        ("flow model", FLOW_MODEL_DESCRIPTIONS[system.flow_model]),
        ("integrator", system.integrator.name),
        ("induction", type(induction).__name__.removesuffix("Induction")),
    ]
    # Only the slab induction runs its image fields on a mesh backend.
    mesh_backend = getattr(induction, "mesh_execution_backend", None)
    if mesh_backend is not None:
        rows.append(("  slab image fields", mesh_backend))
    rows.extend(
        (
            ("compute device", system.compute_device),
            ("time step", f"{system.time_step_size:.3e}", "s"),
        )
    )
    return rows


def _particle_system_rows(system: "VPMSolver") -> list[log_style.Row]:
    """Return the rows of the particle section."""
    capacity = f"{system.numerics.max_n_particles:,}"
    rows: list[log_style.Row] = [
        ("particles, maximum", capacity),
        ("precision", str(system.precision)),
    ]
    if system.induction_workspace_bytes:
        workspace = f"{system.induction_workspace_bytes / 1024**2:.3f}"
        rows.extend(
            (
                ("estimated induction workspace", workspace, "MiB"),
                ("selected device", str(system.compute_device)),
                ("particle kernel", str(system.particle_kernel)),
            )
        )
    return rows


def _diffusion_interval_rows(system: "VPMSolver") -> list[log_style.Row]:
    """Return the rows of the time step that the diffusion scheme needs.

    The random walk loses accuracy above it, GBD divides a longer step, and DVH waits until this
    time has passed.
    """
    config = system.numerics.viscous
    if config.kinematic_viscosity is None or config.kinematic_viscosity <= 0.0:
        return []
    if config.scheme == "rwm" and config.particle_spacing is not None:
        return [
            ("accuracy limit", config.rwm_accuracy_time_step_size(), "s"),
            ("criterion", "particle spacing squared / (4 * kinematic viscosity)"),
        ]
    if config.scheme == "gbd" and config.gbd_grid_spacing is not None:
        return [
            ("molecular explicit stage limit", config.gbd_max_time_step_size(), "s"),
            ("criterion", "GBD grid spacing squared / (6 * kinematic viscosity)"),
            ("molecular diffusion", "substepped within each macro-step when needed"),
        ]
    if config.scheme == "dvh" and config.dvh_grid_spacing is not None:
        return [("required diffusion interval", config.dvh_required_time_step_size(), "s")]
    return []


def _turbulence_rows(system: "VPMSolver") -> list[log_style.Row]:
    """Return the rows of the subgrid model."""
    if system.spectral_closure is not None:
        return system.spectral_closure.report_rows()
    if system.flow_model == "inviscid":
        return [("status", "not applicable, inviscid, stretching only")]
    return [("status", "not applicable, direct numerical simulation")]


def _output_rows(system: "VPMSolver") -> list[log_style.Row]:
    """Return the rows of the monitoring and output section."""
    case = system.case

    def cadence(schedule: object) -> str:
        return "none" if schedule is None else schedule.describe()

    return [
        ("particle frames", cadence(case.output.schedule)),
        ("backups", cadence(case.backup.schedule)),
        ("solution directory", system.solution_dir),
        ("sample directory", system.samples_dir),
    ]


def _vlm_mesh_rows(vlm: "VLMSolver") -> list[log_style.Row]:
    """Return the rows of the vortex lattice."""
    rows: list[log_style.Row] = [
        ("status", "active"),
        ("panels", f"{vlm.lattice.n_panels:,}"),
        ("surfaces", f"{len(vlm.surfaces):,}"),
        ("precision", active_precision()),
        ("density", f"{vlm.density:.3f}", "kg/m^3"),
        ("kinematic viscosity", f"{vlm.config.kinematic_viscosity:.3e}", "m^2/s"),
        ("surfaces:", ""),
    ]
    rows += [(f"  {name}", type(motion).__name__) for name, motion in vlm.motions.items()]
    return rows


def _stabilization_rows(system: "VPMSolver") -> list[log_style.Row]:
    """Return the rows of the state limit and of the stabilization mechanisms."""
    rows: list[log_style.Row] = []
    cfg = system.numerics.stabilization
    stability_limit = system.state_limits.lagrangian_cfl.maximum
    if stability_limit is None:
        rows.append(("solution stability check", "disabled"))
    else:
        rows.append(("solution stability check", "enabled"))
        rows.append(("  maximum strain increment, infinity norm", f"{stability_limit:.3f}"))
    if cfg.selective_eddy_viscosity_enabled:
        rows.append(("selective eddy viscosity", "enabled"))
        rows.append(("  c_stab", f"{cfg.selective_eddy_viscosity_coefficient:.3f}"))
    else:
        rows.append(("selective eddy viscosity", "disabled"))
    return rows + _regularization_rows(cfg) + _domain_rows(cfg)


def _regularization_rows(cfg: StabilizationConfig) -> list[log_style.Row]:
    """Return the rows of the conservative filter."""
    if cfg.regularization_interval_steps == 0:
        return [("conservative filter", "disabled")]
    rows: list[log_style.Row] = [
        ("conservative filter", "enabled"),
        ("  interval", f"{cfg.regularization_interval_steps:,}", "steps"),
        ("  grid spacing", f"{cfg.regularization_grid_spacing:.3e}", "m"),
    ]
    for label, value, style, unit in (
        ("  regenerated core", cfg.regularization_core_radius, ".3e", "m"),
        ("  trigger, core radius", cfg.regularization_core_radius_trigger, ".3e", "m"),
        ("  trigger, divergence", cfg.regularization_divergence_trigger, ".3f", None),
        ("  trigger, misalignment", cfg.regularization_misalignment_trigger, ".1f", "deg"),
    ):
        if value is not None:
            text = f"{value:{style}}"
            rows.append((label, text) if unit is None else (label, text, unit))
    return rows


def _domain_rows(cfg: StabilizationConfig) -> list[log_style.Row]:
    """Return the rows of the kept box and its outflow fringes."""
    bounds, depth = cfg.remove_particles_by_bounds, cfg.outflow_fringe_depth
    if bounds is None:
        return [("domain cutoff", "disabled")]
    rows: list[log_style.Row] = [("domain cutoff", "enabled")]
    for axis, lower, upper in zip("xyz", bounds[::2], bounds[1::2], strict=True):
        rows.append((f"  bounds, {axis}", f"[{lower:.3e}, {upper:.3e}]", "m"))
    if depth is not None:
        for face, width in zip(("x-", "x+", "y-", "y+", "z-", "z+"), depth, strict=True):
            if width > 0.0:
                rows.append((f"  outflow fringe, {face}", f"{width:.3e}", "m"))
        attenuation = f"{cfg.outflow_fringe_attenuation:.3g}"
        rows.append(("  outflow fringe attenuation", attenuation, "e-folds"))
    return rows


def solver_info(system: "VPMSolver") -> log_style.FormattedText:
    """Return the report of the settings that opens a run."""
    diffusion = [("scheme", system.viscous_scheme), *_diffusion_interval_rows(system)]
    if system.solenoidal_projection is not None:
        diffusion += system.solenoidal_projection.report_rows()
    sections: list[tuple[str, list[log_style.Row]]] = [
        ("RUN", _solver_rows(system)),
        ("PARTICLE SYSTEM", _particle_system_rows(system)),
        ("PHYSICS MODEL", system.physics.report_rows()),
        ("STABILIZATION", _stabilization_rows(system)),
        ("VISCOUS DIFFUSION", diffusion),
        ("TURBULENCE MODEL", _turbulence_rows(system)),
        ("OUTPUT AND MONITORING", _output_rows(system)),
    ]
    if system.vlm_solver is not None:
        sections.append(("VORTEX-LATTICE METHOD", _vlm_mesh_rows(system.vlm_solver)))
    return log_style.block_report("VPM SOLVER CONFIGURATION", sections)


def vlm_forces(system: "VPMSolver") -> None:
    """Write the VLM surface forces and coefficients of the last solve."""
    vlm = system.vlm_solver
    if vlm is None or vlm.last_forces is None:
        return
    forces = vlm.last_forces
    force_components = ", ".join(f"{forces[f'force_{axis}']:.4e}" for axis in "xyz")
    system.logger.section(
        "VORTEX-LATTICE LOADS",
        ("Force (x, y, z)", force_components, "N"),
        ("Lift coefficient", f"{forces['lift_coefficient']:.3e}"),
        ("Drag coefficient", f"{forces['drag_coefficient']:.3e}"),
        ("Coefficient reference pressure", f"{forces['dynamic_pressure']:.4e}", "Pa"),
        ("Coefficient reference area", f"{forces['reference_area']:.4e}", "m^2"),
        ("Active particles", f"{system.particles.n_particles_total:,}"),
        immediate=True,
    )


def step_timing(
    system: "VPMSolver", step_elapsed: float, detailed_timing: dict[str, float] | None
) -> None:
    """Record the evolution wall time in s and, when profiled, the time of each operation."""
    rows: list[log_style.Row] = [("Evolution wall time", step_elapsed, "s")]
    for operation, duration in (detailed_timing or {}).items():
        fraction = duration / step_elapsed if step_elapsed > 0 else 0.0
        rows.append((operation, f"{duration:.6f}", "s"))
        rows.append(("  Share of step", f"{100.0 * fraction:.1f}", "%"))
    system.logger.section("TIMING", *rows)
