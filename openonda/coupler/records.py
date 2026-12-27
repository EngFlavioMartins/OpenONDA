"""Records of a coupled run: step diagnostics and run metadata, in JSON types.

The records of an FVM domain stand at the top level of a one-domain run and
below ``domains.<name>`` with several domains.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, fields
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from openonda.core.metadata import write_run_metadata
from openonda.vpm.physics.induction import SlipSlabInduction

if TYPE_CHECKING:
    from openonda.core.status import RunStatus
    from openonda.vpm import VPMSolver

    from .domain import CoupledDomain
    from .solver import CoupledSolver
    from .transfer_result import TransferResult

_BOUNDS_NAMES = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")

# Entries of the slip-plane image report that a boundary query records when they are present.
_IMAGE_FIELD_ENTRIES = (
    "source_snapshot_seconds",
    "tail_bound_seconds",
    "field_build_seconds",
    "field_prepare_seconds",
    "field_close_seconds",
    "field_reused",
    "finite_images",
)
_IMAGE_QUERY_ENTRIES = ("query_seconds", "gather_seconds", "query_batches", "source_count")

# Budget of the M4' scatter next to walls, in m^3/s apart from the count.
_WALL_TRANSFER_ENTRIES = (
    "wall_adjacent_particles",
    "excluded_signed_weight_l1",
    "fluid_correction_l1",
    "expanded_support_particles",
    "fallback_particles",
    "fallback_strength_fraction",
)


def json_value(value: Any, name: str) -> Any:
    """Return a record in JSON types.

    Parameters
    ----------
    value : Any
        Number, flag, string, ``None``, NumPy array or a mapping or sequence of
        them.
    name : str
        Name of the record in an error message.

    Raises
    ------
    FloatingPointError
        If a number is not finite.
    TypeError
        If a value has another type.
    """
    if value is None or isinstance(value, str | bool):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        if not math.isfinite(value):
            raise FloatingPointError(f"non-finite diagnostic at {name}")
        return float(value)
    if isinstance(value, np.ndarray):
        return json_value(value.tolist(), name)
    if isinstance(value, Mapping):
        return {key: json_value(item, f"{name}[{key!r}]") for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [json_value(item, f"{name}[{index}]") for index, item in enumerate(value)]
    raise TypeError(f"unsupported diagnostic value {type(value).__name__} at {name}")


def domain_records(records: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Place the records of the domains, by name: at the top level for one, else below ``domains``."""
    if len(records) == 1:
        return dict(next(iter(records.values())))
    return {"domains": dict(records)}


def _components(name: str, vector: np.ndarray) -> dict[str, float]:
    """Return the components of a vector as ``name_x``, ``name_y`` and ``name_z``."""
    return {f"{name}_{axis}": value for axis, value in zip("xyz", vector, strict=True)}


def _image_report(vpm: VPMSolver) -> dict[str, Any] | None:
    """Return the report of the last slip-plane image query, ``None`` without one."""
    induction = vpm.physics.induction
    return induction.last_tail if isinstance(induction, SlipSlabInduction) else None


def boundary_induction_summary(
    vpm: VPMSolver, *, target_count: int, wall_seconds: float
) -> dict[str, Any]:
    """Return the cost of the boundary query just made, before another query replaces it.

    The times of the image fields are parts of ``wall_seconds``.

    Parameters
    ----------
    vpm : VPMSolver
        Particle solver that made the query.
    target_count : int
        Number of outer-boundary faces.
    wall_seconds : float
        Wall time of the query in s.
    """
    report = _image_report(vpm) or {}
    images = report.get("mesh", {})
    query = images.get("finite_evaluation") or {}
    summary = {
        "target_count": target_count,
        "wall_seconds": wall_seconds,
        "operator": type(vpm.physics.induction).__name__,
        "execution_backend": query.get("execution_backend"),
        "memory_fallback": query.get("memory_fallback"),
    }
    if "seconds" in report:
        summary["induction_seconds"] = report["seconds"]
    summary |= {name: images[name] for name in _IMAGE_FIELD_ENTRIES if name in images}
    summary |= {name: query[name] for name in _IMAGE_QUERY_ENTRIES if name in query}
    return json_value(summary, "boundary induction")


def _transfer_record(result: TransferResult) -> dict[str, Any]:
    """Return a transfer result with its vectors split into components."""
    record: dict[str, Any] = {}
    for item in fields(result):
        value = getattr(result, item.name)
        if isinstance(value, np.ndarray):
            record |= _components(item.name, value)
        else:
            record[item.name] = value
    return record


def _domain_diagnostics(domain: CoupledDomain, result: TransferResult) -> dict[str, Any]:
    """Return the boundary data, transfer and motion records of one FVM domain."""
    transfer = domain.vorticity_transfer
    return {
        "vpm_boundary_condition_flux": domain.boundary_flux_diagnostics,
        "fvm_boundary_data": domain.boundary_mismatch_diagnostics,
        "boundary_induction": domain.boundary_induction_diagnostics,
        "transfer": _transfer_record(result),
        "transfer_surface_normal_velocity": transfer.last_transfer_surface_flow,
        "transfer_surface_normal_vorticity": transfer.last_transfer_surface_vorticity,
        "n_transfer_particles": result.n_particles_after,
        # Added to a particle position it gives the inertial position; zero with several domains.
        "mesh_translation": domain.frame.translation(),
        # Displacement in m of the rotation centre of the mesh since the start.
        "mesh_offset": domain.frame.offset(),
        "domain_timing_seconds": domain.interval_seconds,
    }


def _particle_set_record(result: TransferResult) -> dict[str, Any]:
    """Return the whole particle set after the transfers of all domains, from the last transfer."""
    return {
        "particle_count": result.n_particles_after,
        "vortex_strength_l1": result.particle_set_vortex_strength_l1,
        "net_strength_fraction": result.particle_set_net_strength_fraction,
        **_components("vortex_strength_net", result.particle_set_vortex_strength_net),
        **_components("fringe_removed_vortex_strength", result.fringe_removed_vortex_strength),
    }


def step_diagnostics(
    coupler: CoupledSolver, results: Sequence[TransferResult], iterations: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Return the diagnostics of the last coupling step on the root rank.

    Parameters
    ----------
    coupler : CoupledSolver
        Coupled solver after the step.
    results : sequence of TransferResult
        Transfer result of each domain.
    iterations : mapping or None
        Record of the coupling iterations, ``None`` without iterations.

    Returns
    -------
    dict[str, object]
        Records of the domains, the particle set after all transfers and the
        particle solver. Strengths are in m^3/s, velocities in m/s and
        relative errors dimensionless; vectors are split into components.
    """
    vpm = coupler.vpm_solver
    lattice = vpm.physics.lattice
    diagnostics = {
        **domain_records(
            {
                domain.name: _domain_diagnostics(domain, result)
                for domain, result in zip(coupler.domains, results, strict=True)
            }
        ),
        "particle_set": _particle_set_record(results[-1]),
        "gbd_moment_correction": lattice.last_gbd_moment_correction,
        "gbd_wall_transfer": {
            name: lattice.last_gbd_wall_transfer[name] for name in _WALL_TRANSFER_ENTRIES
        },
        "solid_projection": vpm.physics.last_solid_projection,
        # Totals of the run: a reuse takes the stored induction of an unchanged particle state.
        "induction_reuse": asdict(vpm.stage_rhs.induction_reuse_statistics),
    }
    report = _image_report(vpm)
    if report is not None:
        # The most recent image query only, not all those of the coupling step.
        diagnostics["last_induction_image_call"] = report
    if iterations is not None:
        diagnostics["coupling_iteration"] = iterations
    return json_value(diagnostics, "coupled step diagnostic")


def _domain_metadata(domain: CoupledDomain) -> dict[str, Any]:
    """Return the step sizes and bounds of an FVM domain for the run metadata."""
    return {
        "fvm_time_step_size": domain.fvm_time_step_size,
        "fvm_substeps": domain.n_fvm_substeps,
        "maximum_fvm_time_step_size": domain.maximum_fvm_time_step_size,
        "nominal_fvm_substeps_per_vpm_step": domain.nominal_fvm_substeps_per_vpm_step,
        "fvm_domain_bounds": dict(zip(_BOUNDS_NAMES, domain.fvm_domain_bounds, strict=True)),
    }


def write_coupler_metadata(coupler: CoupledSolver, path: Path, status: RunStatus | str) -> None:
    """Write the configuration and state of a coupled run to its metadata file."""
    domains = coupler.domains
    one_domain = len(domains) == 1
    sections: dict[str, Any] = {
        "coupling": {
            "vpm_time_step_size": coupler.vpm_time_step_size,
            "maximum_time_step_size": coupler.maximum_coupling_time_step_size,
            "end_time": coupler.end_time,
            "kinematic_viscosity": coupler.kinematic_viscosity,
            "density": coupler.density,
            "particle_spacing": coupler.vpm_particle_spacing,
            "core_radius_ratio": coupler.vpm_core_radius_ratio,
            "diffusion_grid_spacing": coupler.vpm_diffusion_grid_spacing,
            "viscous_scheme": coupler.vpm_case.numerics.viscous.scheme,
            **domain_records({domain.name: _domain_metadata(domain) for domain in domains}),
        },
        "state": {"step": coupler.step, "time": coupler.time},
    }
    if not one_domain:
        sections["domain_settings"] = {domain.name: domain.config for domain in domains}
    write_run_metadata(
        path,
        solver="coupler",
        case_name=domains[0].name if one_domain else coupler.vpm_case.name,
        status=status,
        configuration=coupler.config,
        sections=sections,
    )


__all__ = [
    "boundary_induction_summary",
    "domain_records",
    "json_value",
    "step_diagnostics",
    "write_coupler_metadata",
]
