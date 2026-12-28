"""Backups of the VPM solver, ``solution/vpm/vpm_{step:06d}.h5``.

A backup holds the numerical configuration, the clock, the particles and the state of the wing and
of the particle control, all at the precision of the solver. A file is checked completely before
it changes a solver.
"""

from collections.abc import Collection, Mapping
from dataclasses import fields
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, NamedTuple

import h5py
import numpy as np

from openonda.core.clock import time_tolerance
from openonda.core.digest import canonical_json, configuration_digest
from openonda.core.file_output import atomic_path
from openonda.core.restart import select_backup
from openonda.core.solution_layout import vpm_backup_files
from openonda.core.vtk_output import rewind_collection

from ..config.configuration_values import numerical_configuration
from ..config.restart_changes import validate_configuration_changes
from ..diagnostics.particle_state import ParticleStateMetrics
from ..particles.container import FIELD_SHAPES
from ..vlm.restart import restore_vlm_restart, validate_vlm_restart, write_vlm_restart

if TYPE_CHECKING:
    from ..core.solver import VPMSolver

# Layout of the file; a change of the layout needs a new version, so that no older file is read.
_FORMAT_VERSION = "15.0"
_COMPRESSION = {"chunks": True, "compression": "gzip", "compression_opts": 4, "shuffle": True}

# The velocity gradient and the strain rate are evaluated again after loading.
_PARTICLE_FIELDS = {
    name: shape
    for name, shape in FIELD_SHAPES.items()
    if name not in {"velocity_gradient", "strain_rate"}
}
_LABEL_FIELDS = ("group_id", "zone_id")
_POSITIVE_FIELDS = ("core_radius", "particle_volume")
# References of the filament refinement, one value per particle: strength in m^3/s, length in m.
_REFERENCE_FIELDS = ("filament_reference_vortex_strength", "filament_reference_length")

_STABILIZATION_ATTRIBUTES = (
    *(
        f"pedrizzetti_cumulative_{quantity}_transfer_{axis}"
        for quantity in ("vortex_strength", "linear_impulse", "angular_impulse")
        for axis in "xyz"
    ),
    "n_stabilization_events",
    "n_regularization_events",
    "regularization_cumulative_total_kinetic_energy_transfer",
    "regularization_cumulative_total_enstrophy_transfer",
    "last_stabilization_mechanism",
    "stabilization_vortex_strength_error",
    "stabilization_vortex_strength_growth",
    "stabilization_vorticity_growth",
    "max_stabilization_vorticity_growth",
    "lagrangian_cfl",
)
_COUNT_ATTRIBUTES = ("step", "n_steps_since_dvh_diffusion", "n_particles_total")
_SOLVER_ATTRIBUTES = frozenset(
    {
        "format_version",
        "configuration",
        "configuration_sha256",
        "freestream_velocity",
        "time",
        "time_step_size",
        *_COUNT_ATTRIBUTES,
        *_STABILIZATION_ATTRIBUTES,
    }
)
_METRIC_NAMES = tuple(field.name for field in fields(ParticleStateMetrics))


class BackupSummary(NamedTuple):
    """Clock of a backup: ``time`` and ``time_step_size`` in s.

    ``configuration_changes`` lists the permitted differences between its settings and the present
    ones.
    """

    step: int
    time: float
    time_step_size: float
    n_particles: int
    configuration_changes: tuple[dict[str, Any], ...]


# Files of a run


def select_vpm_backup(start_from: str | Path | None, directory: str | Path) -> Path | None:
    """Select the backup from which a VPM run starts.

    ``start_from`` and the result are those of :func:`openonda.core.restart.select_backup`. For
    ``"latest"`` the step inside the file must equal the step in its name, so that a renamed file
    is not taken for the newest state.
    """
    latest = select_backup(start_from, vpm_backup_files(directory))
    if latest is None or start_from != "latest":
        return latest
    try:
        with h5py.File(latest, "r") as archive:
            recorded = int(archive["solver"].attrs["step"])
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid latest VPM backup {latest}: {error}") from error
    named = int(latest.stem.removeprefix("vpm_"))
    if recorded != named:
        raise ValueError(
            f"VPM backup {latest} records step {recorded}, but its filename says {named}"
        )
    return latest


def rewind_vpm_frames(directory: str | Path, step: int, time: float) -> None:
    """Delete the backups and frames after ``step``, and the list entries after ``time`` in s."""
    directory = Path(directory)
    for component in ("vpm", "vlm"):
        rewind_collection(directory / f"{component}.pvd", time)
        for path in (directory / component).glob(f"{component}_*"):
            match = re.fullmatch(rf"{component}_(\d+)\.(h5|vtu|vtp)(\.tmp)?", path.name)
            if match and int(match[1]) > step and path.is_file():
                path.unlink()


# Writing


def save_backup(solver: "VPMSolver", path: str | Path) -> Path:
    """Write the state of ``solver`` to the HDF5 file ``path`` and return its path.

    The file appears under its name only once it is complete.
    """
    path = Path(path)
    with atomic_path(path) as temporary, h5py.File(temporary, "w") as file:
        _write_solver_state(solver, file.create_group("solver"))
        _write_particles(solver, file.create_group("particles"))
    solver.logger.section(
        "backup written",
        ("step", f"{solver.step:,}"),
        ("time", f"{solver.time:.6e}", "s"),
        ("particles", f"{len(solver.particles):,}"),
        ("path", str(path)),
    )
    return path


def _write_solver_state(solver: "VPMSolver", group: h5py.Group) -> None:
    """Write the configuration, the clock, the diagnostics and the wing."""
    configuration = numerical_configuration(solver.numerics)
    group.attrs["format_version"] = _FORMAT_VERSION
    group.attrs["configuration"] = canonical_json(configuration)
    group.attrs["configuration_sha256"] = configuration_digest(configuration)
    group.attrs["freestream_velocity"] = solver.freestream_velocity
    group.attrs["time"] = float(solver.time)
    group.attrs["step"] = int(solver.step)
    group.attrs["time_step_size"] = float(solver.time_step_size)
    group.attrs["n_steps_since_dvh_diffusion"] = int(solver._n_steps_since_dvh_diffusion)
    group.attrs["n_particles_total"] = len(solver.particles)
    diagnostics = solver.stabilization.diagnostics
    for name in _STABILIZATION_ATTRIBUTES:
        group.attrs[name] = diagnostics[name]
    # The growth limits compare each state with the previous one
    metrics = solver._accepted_state_metrics
    if metrics is not None:
        metrics_group = group.create_group("accepted_state_metrics")
        for name in _METRIC_NAMES:
            metrics_group.attrs[name] = getattr(metrics, name)
    solver.field_diagnostics.write_restart(group.create_group("flow_integrals"))
    if solver.vlm_solver is not None:
        write_vlm_restart(solver.vlm_solver, group.create_group("vlm"))


def _write_particles(solver: "VPMSolver", group: h5py.Group) -> None:
    """Write the particle fields and the references of the filament refinement."""
    for name in _PARTICLE_FIELDS:
        values = getattr(solver.particles, f"{name}_cpu")()
        group.create_dataset(name, data=values, **_COMPRESSION)
    stabilization = solver.stabilization
    if stabilization.reference_vortex_strength is not None:
        references = (stabilization.reference_vortex_strength, stabilization.reference_lengths)
        for name, values in zip(_REFERENCE_FIELDS, references, strict=True):
            group.create_dataset(name, data=np.asarray(values, solver.np_dtype), **_COMPRESSION)


# Checks


def _text(value: str | bytes) -> str:
    """Return an HDF5 string attribute as text."""
    return value.decode() if isinstance(value, bytes) else str(value)


def _compare_names(found: Collection[str], required: Collection[str], kind: str) -> None:
    """Raise when names are missing from ``found`` or unknown."""
    missing, unknown = set(required) - set(found), set(found) - set(required)
    if missing or unknown:
        raise ValueError(f"{kind}: missing {sorted(missing)}, unknown {sorted(unknown)}")


def _stored_configuration(group: h5py.Group) -> dict[str, Any]:
    """Return the numerical configuration of a backup after a check of its digest."""
    configuration = json.loads(_text(group.attrs["configuration"]))
    if not isinstance(configuration, dict):
        raise ValueError("the numerical configuration must be a JSON object")
    if _text(group.attrs["configuration_sha256"]) != configuration_digest(configuration):
        raise ValueError("the numerical configuration does not match its digest")
    return configuration


def _check_solver_group(group: h5py.Group, dtype: np.dtype) -> None:
    """Check the format, the clock, the counts and the groups of the solver state."""
    version = _text(group.attrs.get("format_version", ""))
    if version != _FORMAT_VERSION:
        raise ValueError(f"backup format {version!r}; this version reads {_FORMAT_VERSION!r}")
    _compare_names(group.attrs, _SOLVER_ATTRIBUTES, "solver attributes")
    _compare_names(
        group.keys() - {"accepted_state_metrics", "vlm"}, {"flow_integrals"}, "solver groups"
    )
    if "accepted_state_metrics" in group:
        _compare_names(group["accepted_state_metrics"].attrs, _METRIC_NAMES, "particle metrics")
    freestream = np.asarray(group.attrs["freestream_velocity"])
    if freestream.shape != (3,) or freestream.dtype != dtype or not np.isfinite(freestream).all():
        raise ValueError(f"freestream_velocity must be three finite values of type {dtype}")
    if not np.isfinite(group.attrs["time"]):
        raise ValueError("time must be finite")
    if not 0.0 < group.attrs["time_step_size"] < np.inf:
        raise ValueError("time_step_size must be finite and positive")
    for name in _COUNT_ATTRIBUTES:
        value = group.attrs[name]
        if not isinstance(value, int | np.integer) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")


def _read_particles(
    group: h5py.Group, count: int, dtype: np.dtype, *, references_required: bool
) -> dict[str, np.ndarray]:
    """Return the particle fields of a backup after a check of their shapes, types and values."""
    shapes = dict(_PARTICLE_FIELDS)
    if references_required or any(name in group for name in _REFERENCE_FIELDS):
        shapes.update(dict.fromkeys(_REFERENCE_FIELDS, ()))
    _compare_names(group, shapes, "particle fields")
    particles = {}
    for name, entry_shape in shapes.items():
        values = particles[name] = group[name][:]
        if values.shape != (count, *entry_shape):
            raise ValueError(f"{name} has the shape {values.shape}, not {(count, *entry_shape)}")
        if name in _LABEL_FIELDS:
            if not np.issubdtype(values.dtype, np.integer):
                raise ValueError(f"{name} must hold integers")
            continue
        if values.dtype != dtype:
            raise ValueError(f"{name} has the type {values.dtype}; the solver uses {dtype}")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} holds values that are not finite")
        if name in _POSITIVE_FIELDS and np.any(values <= 0.0):
            raise ValueError(f"{name} must be positive")
    return particles


def _check_vlm_state(solver: "VPMSolver", group: h5py.Group, time: float) -> None:
    """Check that the backup and the case have the same wing at the same time."""
    state = group.get("vlm")
    if solver.vlm_solver is None:
        if state is not None:
            raise ValueError("the backup holds a VLM state, but the case has no VLM setup")
        return
    validate_vlm_restart(solver.vlm_solver, state)
    vlm_time = float(state.attrs["time"])
    if not abs(vlm_time - time) <= time_tolerance(time):
        raise ValueError(
            f"the VLM state is of time {vlm_time:.17g} s, the particles of {time:.17g} s"
        )


def _read_checked(
    solver: "VPMSolver",
    file: h5py.File,
    *,
    allow_time_step_size_mismatch: bool = False,
    allowed_config_differences: Collection[str] = (),
    expected_config_differences: Mapping[str, tuple[object, object]] | None = None,
) -> tuple[BackupSummary, dict[str, np.ndarray]]:
    """Check a backup against the case of ``solver``; return its clock and its particles."""
    try:
        _compare_names(file, ("solver", "particles"), "groups")
        group, dtype = file["solver"], np.dtype(solver.np_dtype)
        _check_solver_group(group, dtype)
        configuration = _stored_configuration(group)
        changes = validate_configuration_changes(
            numerical_configuration(solver.numerics),
            configuration,
            allowed_config_differences=allowed_config_differences,
            expected_config_differences=expected_config_differences,
            allow_time_step_size_mismatch=allow_time_step_size_mismatch,
        )
        count, time = int(group.attrs["n_particles_total"]), float(group.attrs["time"])
        refinement = configuration["stabilization"].get("filament_refinement", {})
        particles = _read_particles(
            file["particles"],
            count,
            dtype,
            references_required=count > 0 and refinement.get("interval_steps", 0) > 0,
        )
        _check_vlm_state(solver, group, time)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid VPM backup {file.filename}: {error}") from error
    step, time_step_size = int(group.attrs["step"]), float(group.attrs["time_step_size"])
    return BackupSummary(step, time, time_step_size, count, changes), particles


# Loading


def inspect_backup(solver: "VPMSolver", path: str | Path) -> BackupSummary:
    """Check that ``solver`` can continue from a backup, and return the clock of the backup."""
    with h5py.File(path, "r") as file:
        summary, _ = _read_checked(solver, file)
    return summary


def load_backup(
    solver: "VPMSolver",
    path: str | Path,
    *,
    time_step_size: float | None = None,
    allowed_config_differences: Collection[str] = (),
    expected_config_differences: Mapping[str, tuple[object, object]] | None = None,
) -> None:
    """Replace the state of ``solver`` by that of a backup.

    The arguments are those of :meth:`openonda.vpm.core.solver.VPMSolver.load_backup`. A backup
    that does not fit the case leaves the solver as it is.
    """
    with h5py.File(path, "r") as file:
        summary, particles = _read_checked(
            solver,
            file,
            allow_time_step_size_mismatch=time_step_size is not None,
            allowed_config_differences=allowed_config_differences,
            expected_config_differences=expected_config_differences,
        )
        _restore_solver_state(solver, file["solver"])
    _restore_particles(solver, particles)
    if time_step_size is not None:
        solver.time_step_size = time_step_size
    solver._restart_details = _restart_details(solver, Path(path), summary, time_step_size)


def _restore_solver_state(solver: "VPMSolver", group: h5py.Group) -> None:
    """Restore the clock, the diagnostics and the wing."""
    attributes = group.attrs
    solver.set_freestream_velocity(attributes["freestream_velocity"])
    solver.time = float(attributes["time"])
    solver.step = int(attributes["step"])
    solver.time_step_size = float(attributes["time_step_size"])
    solver._n_steps_since_dvh_diffusion = int(attributes["n_steps_since_dvh_diffusion"])
    solver.stabilization.restore_diagnostics(
        {name: attributes[name] for name in _STABILIZATION_ATTRIBUTES}
    )
    solver._accepted_state_metrics = None
    if "accepted_state_metrics" in group:
        metrics = group["accepted_state_metrics"].attrs
        solver._accepted_state_metrics = ParticleStateMetrics(
            **{name: metrics[name].item() for name in _METRIC_NAMES}
        )
    solver.field_diagnostics.restore_restart(group["flow_integrals"])
    if solver.vlm_solver is not None:
        restore_vlm_restart(solver.vlm_solver, group["vlm"])


def _restore_particles(solver: "VPMSolver", particles: dict[str, np.ndarray]) -> None:
    """Replace the particles and evaluate their velocity and its gradient."""
    fields = {name: particles[name] for name in _PARTICLE_FIELDS}
    vorticity, effective_viscosity = fields.pop("vorticity"), fields.pop("effective_viscosity")
    solver.particles.remove_all()
    if len(vorticity):
        solver.particles.add(**fields)
        solver.particles.set_field("vorticity", vorticity)
        solver.stepper.update_velocity(gradient=True)
        solver.particles.set_field("effective_viscosity", effective_viscosity)
    strength, length = (particles.get(name) for name in _REFERENCE_FIELDS)
    # Without stored references the refinement measures the stretching from this state on
    solver.stabilization.reference_vortex_strength = (
        None if strength is None else strength.astype(np.float64)
    )
    solver.stabilization.reference_lengths = None if length is None else length.astype(np.float64)


def _restart_details(
    solver: "VPMSolver", path: Path, summary: BackupSummary, time_step_size: float | None
) -> dict[str, Any] | None:
    """Return the metadata record of a restart with changed settings, else None."""
    if time_step_size is None and not summary.configuration_changes:
        return None
    details: dict[str, Any] = {
        "kind": (
            "explicit_changed_configuration_continuation"
            if time_step_size is None
            else "explicit_changed_time_step_continuation"
        ),
        "source_checkpoint": str(path.resolve()),
        "source": {
            "accepted_step": summary.step,
            "accepted_time": summary.time,
            "time_step_size": summary.time_step_size,
        },
        "continuation": {"accepted_step": solver.step, "accepted_time": solver.time},
    }
    if time_step_size is not None:
        details["continuation"]["requested_time_step_size"] = time_step_size
    if summary.configuration_changes:
        details["configuration_changes"] = list(summary.configuration_changes)
    return details


__all__ = [
    "BackupSummary",
    "inspect_backup",
    "load_backup",
    "rewind_vpm_frames",
    "save_backup",
    "select_vpm_backup",
]
