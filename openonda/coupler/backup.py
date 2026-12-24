"""Numbered restart backups of the coupled FVM--VPM state.

A coupled backup ``solution/coupled/coupled_{step:06d}/`` holds the FVM backup
and the boundary data of every FVM domain and the VPM backup of one coupling
step, described by ``checkpoint_info.json``. It is written to a hidden staging
directory and renamed into place once complete.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from datetime import UTC, datetime
import hashlib
import json
import logging
from pathlib import Path
import shutil
from typing import TYPE_CHECKING, Any

import numpy as np

from openonda.core.configuration_changes import check_configuration_changes
from openonda.core.digest import configuration_digest
from openonda.core.file_output import rewind_jsonl, write_json_atomic
from openonda.core.parallel import collective_phase
from openonda.fvm.io.state_encoding import decode_state, encode_state

from .boundary import BoundaryData
from .domain import BoundaryCorrection
from .particle_geometry import place_moving_geometry
from .reporting import format_coupler_log

if TYPE_CHECKING:
    from .domain import CoupledDomain
    from .solver import CoupledSolver

BACKUP_FORMAT_VERSION = 20
BOUNDARY_SCHEMA_VERSION = 6
_BOUNDARY_FIELDS = ("velocity", "normal_velocity", "normal_gradient")
_CORRECTIONS = ("boundary_data_correction", "previous_boundary_data_correction")
_BOUNDARY_KEYS = (
    *(key for name in _BOUNDARY_FIELDS for key in (f"has_{name}", name)),
    *(
        key
        for correction in _CORRECTIONS
        for key in (
            f"has_{correction}",
            f"{correction}_interval",
            *(f"{correction}_{name}" for name in _BOUNDARY_FIELDS),
        )
    ),
)
_INFO_KEYS = frozenset(
    (
        "format_version",
        "kind",
        "created_utc",
        "configuration_sha256",
        "configuration",
        "step",
        "time",
        "vpm_time_step_size",
        "vpm_step",
        "domains",
        "files",
        "file_sha256",
    )
)
_DOMAIN_KEYS = frozenset(("fvm_time_step_size", "fvm_step", "fvm", "boundary_condition"))

logger = logging.getLogger("openonda.coupler")


def coupled_backup_path(solution_directory: str | Path, step: int) -> Path:
    """Return the numbered coupled backup ``solution/coupled/coupled_{step:06d}``."""
    return Path(solution_directory) / "coupled" / f"coupled_{step:06d}"


def file_digest(path: Path) -> str:
    """Return the SHA-256 digest of a file, or of a directory with its relative names."""
    digest = hashlib.sha256()
    files = sorted(item for item in path.rglob("*") if item.is_file()) if path.is_dir() else [path]
    for item in files:
        if path.is_dir():
            digest.update(item.relative_to(path).as_posix().encode())
        with item.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def restart_configuration(coupler: CoupledSolver) -> dict[str, Any]:
    """Return the coupling settings a continued run must share with its backup.

    They are the settings, walls and transfer-lattice anchor of every domain, by
    name. The FVM and VPM backups validate their own configurations.
    """
    configuration: dict[str, Any] = {"domains": {}}
    for domain in coupler.domains:
        settings: dict[str, Any] = domain.config.to_dict()
        # Deforming walls change every interval; their walls at the set-up identify them.
        if domain.setup_wall_revisions:
            settings["solid_geometry"] = {"wall_revisions": list(domain.setup_wall_revisions)}
        anchor = domain.vorticity_transfer.lattice_anchor
        settings["transfer_lattice"] = {"anchor": anchor.tolist()}
        configuration["domains"][domain.name] = settings
    return configuration


def _boundary_state(domain: CoupledDomain) -> dict[str, np.ndarray]:
    """Return the boundary data of a domain and its last corrections, as stored arrays.

    The first estimate of the next interval extrapolates the corrections.
    """
    state = {"boundary_schema_version": np.asarray(BOUNDARY_SCHEMA_VERSION)}
    for name in _BOUNDARY_FIELDS:
        state[f"has_{name}"] = np.asarray(True)
        state[name] = getattr(domain.boundary_data, name)
    for key, correction in zip(
        _CORRECTIONS, (domain.correction, domain.previous_correction), strict=True
    ):
        change = BoundaryData.empty() if correction is None else correction.change
        state[f"has_{key}"] = np.asarray(correction is not None)
        state[f"{key}_interval"] = np.asarray(0.0 if correction is None else correction.interval)
        for name in _BOUNDARY_FIELDS:
            state[f"{key}_{name}"] = getattr(change, name)
    return state


def _check_clocks(coupler: CoupledSolver) -> None:
    """Refuse a backup in which the FVM and particle solvers stand at different times."""
    vpm, step = coupler.vpm_solver, coupler.step
    for domain in coupler.domains:
        fvm = domain.fvm_solver
        if vpm is None:
            if not _is_close(coupler.time, fvm.time, tolerance=1.0e-12):
                raise ValueError(f"The coupled clock differs from the FVM time of {domain.name!r}")
        elif (
            vpm.step != step
            or vpm.time != fvm.time
            or not _is_close(vpm.time_step_size, coupler.vpm_time_step_size)
            or not _is_close(fvm.solved_time_step_size, domain.fvm_time_step_size)
        ):
            raise ValueError(
                f"The FVM and VPM backup clocks of {domain.name!r} differ: "
                f"steps={fvm.step}/{vpm.step}/{step}, "
                f"times={fvm.time!r}/{vpm.time!r}, "
                f"time steps={fvm.solved_time_step_size!r}/{vpm.time_step_size!r} "
                f"(expected {domain.fvm_time_step_size!r}/{coupler.vpm_time_step_size!r})"
            )


def _is_close(first: float, second: float, *, tolerance: float = 1.0e-14) -> bool:
    """Return whether two times or step sizes in s agree within a tolerance in s."""
    return abs(first - second) <= tolerance


def save_coupled_backup(coupler: CoupledSolver, path: Path) -> None:
    """Write the FVM, VPM and boundary-data backup of the current coupling step (collective).

    Parameters
    ----------
    coupler : CoupledSolver
        Coupled solver between two coupling steps.
    path : pathlib.Path
        Backup directory; an earlier one is replaced.

    Raises
    ------
    ValueError
        If the solvers do not stand at the same time.
    """
    comm = coupler.comm
    step = coupler.step
    with collective_phase(comm, "coupled backup clock validation"):
        _check_clocks(coupler)
    staging = path.with_name(f".{path.name}.tmp")
    with collective_phase(comm, "coupled backup staging"):
        if coupler.is_root:
            shutil.rmtree(staging, ignore_errors=True)
            staging.mkdir(parents=True)
    fvm_files = {}
    for domain in coupler.domains:
        fvm = domain.fvm_solver
        stem = f"fvm_{domain.name}_{step:06d}"
        fvm_files[domain.name] = stem if fvm.parallel.is_partitioned else f"{stem}.npz"
        fvm.save_backup(staging / fvm_files[domain.name])
    with collective_phase(comm, "coupled backup commit"):
        if coupler.is_root:
            _write_particles_and_description(coupler, staging, fvm_files)
            if path.exists():
                shutil.rmtree(path)
            staging.rename(path)
            logger.info(
                format_coupler_log(
                    "coupled backup",
                    ("coupling step", step),
                    ("time", f"{coupler.time:.6g}", "s"),
                    ("directory", str(path)),
                )
            )


def _write_particles_and_description(
    coupler: CoupledSolver, directory: Path, fvm_files: Mapping[str, str]
) -> None:
    """Add the particles, the boundary data and ``checkpoint_info.json`` to the FVM backups.

    ``fvm_files`` holds the name of the FVM backup of each domain.
    """
    vpm, step = coupler.vpm_solver, coupler.step
    files = {"vpm": vpm.save_backup(directory / f"vpm_{step:06d}.h5").name}
    domains = {}
    for domain in coupler.domains:
        fvm = domain.fvm_solver
        boundary_file = f"boundary_condition_{domain.name}_{step:06d}.npz"
        np.savez_compressed(directory / boundary_file, **encode_state(_boundary_state(domain)))
        files[f"fvm.{domain.name}"] = fvm_files[domain.name]
        files[f"boundary_condition.{domain.name}"] = boundary_file
        domains[domain.name] = {
            "fvm_time_step_size": float(fvm.solved_time_step_size),
            "fvm_step": int(fvm.step),
            "fvm": f"fvm.{domain.name}",
            "boundary_condition": f"boundary_condition.{domain.name}",
        }
    configuration = restart_configuration(coupler)
    write_json_atomic(
        directory / "checkpoint_info.json",
        {
            "format_version": BACKUP_FORMAT_VERSION,
            "kind": "openonda.coupled_backup",
            "created_utc": datetime.now(UTC).isoformat(),
            "configuration_sha256": configuration_digest(configuration),
            "configuration": configuration,
            "step": step,
            "time": float(coupler.time),
            "vpm_time_step_size": float(vpm.time_step_size),
            "vpm_step": int(vpm.step),
            "domains": domains,
            "files": files,
            "file_sha256": {name: file_digest(directory / file) for name, file in files.items()},
        },
    )


def _read_checkpoint_info(path: Path) -> dict[str, Any]:
    """Return the description of a coupled backup once its content and files are checked."""
    info = json.loads((path / "checkpoint_info.json").read_text(encoding="utf-8"))
    if (
        not isinstance(info, dict)
        or info.get("format_version") != BACKUP_FORMAT_VERSION
        or info.get("kind") != "openonda.coupled_backup"
        or set(info) != _INFO_KEYS
        or not info["domains"]
        or any(set(entry) != _DOMAIN_KEYS for entry in info["domains"].values())
    ):
        raise ValueError(f"{path} is not a supported coupled backup")
    if info["configuration_sha256"] != configuration_digest(info["configuration"]):
        raise ValueError(f"The configuration digest of {path} does not match")
    if info["vpm_step"] != info["step"]:
        raise ValueError("The coupled backup steps do not match")
    files = info["files"]
    named = {"vpm"}
    for entry in info["domains"].values():
        named.update((entry["fvm"], entry["boundary_condition"]))
    if set(files) != named or set(info["file_sha256"]) != named:
        raise ValueError(f"Incomplete coupled backup {path}")
    for name, file in files.items():
        if Path(file).name != file:
            raise ValueError(f"Unsafe coupled backup file name {file!r}")
        if not (path / file).exists() or file_digest(path / file) != info["file_sha256"][name]:
            raise ValueError(f"Coupled backup file {path / file} is missing or changed")
    return info


def _load_boundary_data(domain: CoupledDomain, path: Path) -> None:
    """Restore the boundary data of a domain and its last corrections from a file."""
    with np.load(path, allow_pickle=False) as stored:
        state = decode_state({name: stored[name] for name in stored.files})
    if int(state.get("boundary_schema_version", -1)) != BOUNDARY_SCHEMA_VERSION or any(
        name not in state for name in _BOUNDARY_KEYS
    ):
        raise ValueError(f"Unsupported coupled boundary backup {path}")

    def boundary_data(prefix: str) -> BoundaryData:
        return BoundaryData(*(state[f"{prefix}{name}"] for name in _BOUNDARY_FIELDS))

    def correction(key: str) -> BoundaryCorrection | None:
        if not state[f"has_{key}"]:
            return None
        return BoundaryCorrection(boundary_data(f"{key}_"), float(state[f"{key}_interval"]))

    has_data = all(state[f"has_{name}"] for name in _BOUNDARY_FIELDS)
    domain.boundary_data = boundary_data("") if has_data else None
    domain.correction, domain.previous_correction = (correction(key) for key in _CORRECTIONS)


def _validated_info(
    coupler: CoupledSolver,
    path: Path,
    allowed: Collection[str],
    expected: Mapping[str, tuple[object, object]],
) -> dict[str, Any]:
    """Return the description of a backup that fits the FVM domains and settings of the run.

    ``allowed`` and ``expected`` are the arguments of :func:`load_coupled_backup`
    without the entries of the particle solver.
    """
    info = _read_checkpoint_info(path)
    names = sorted(domain.name for domain in coupler.domains)
    if sorted(info["domains"]) != names:
        raise ValueError(
            f"The coupled backup {path} holds the FVM domains {sorted(info['domains'])}, "
            f"the run {names}"
        )
    # The tolerances only decide when the coupling iterations stop.
    ignored = [
        f"domains.{name}.coupler.{tolerance}"
        for name in names
        for tolerance in ("normal_velocity_tolerance", "normal_gradient_tolerance")
    ]
    changes = check_configuration_changes(
        restart_configuration(coupler),
        info["configuration"],
        allowed_config_differences=allowed,
        expected_config_differences=expected,
        ignored=ignored,
    )
    if changes:
        logger.warning(
            "Loading a coupled backup with allowed configuration differences: "
            + ", ".join(sorted(change["path"] for change in changes))
        )
    return info


def _load_particles(
    coupler: CoupledSolver,
    path: Path,
    info: dict[str, Any],
    allowed: Collection[str],
    expected: Mapping[str, tuple[object, object]],
) -> None:
    """Restore the particle solver, which checks its particles against the walls of the FVM.

    ``allowed`` and ``expected`` are the entries of the particle solver, without
    their prefix.
    """
    vpm = coupler.vpm_solver
    time = float(info["time"])
    place_moving_geometry(
        vpm, coupler.domains, coupler.vpm_particle_spacing, time, at_interval_end=False
    )
    vpm.load_backup(
        path / info["files"]["vpm"],
        allowed_config_differences=allowed,
        expected_config_differences=expected,
    )
    if vpm.step != info["step"]:
        raise ValueError("The VPM backup step differs from the coupled backup")
    if not _is_close(vpm.time, time, tolerance=_time_tolerance(time)):
        raise ValueError("The VPM time differs from the coupled backup time")
    if not _is_close(vpm.time_step_size, info["vpm_time_step_size"]):
        raise ValueError("The VPM time-step size differs from the coupled backup")


def _time_tolerance(time: float) -> float:
    """Return the difference in s that round-off may cause between two clocks at ``time``."""
    return max(1.0e-12, 4.0 * abs(time) * np.finfo(np.float64).eps)


def _check_fvm_clock(domain: CoupledDomain, info: dict[str, Any]) -> None:
    """Refuse an FVM backup of another step, time or step size than the coupled backup."""
    fvm, entry, time = domain.fvm_solver, info["domains"][domain.name], float(info["time"])
    if fvm.step != entry["fvm_step"]:
        raise ValueError(f"The FVM backup step of {domain.name!r} differs from the coupled backup")
    if not _is_close(fvm.time, time, tolerance=_time_tolerance(time)):
        raise ValueError(
            f"Coupled backup time {time!r} s differs from the FVM time "
            f"{fvm.time!r} s of {domain.name!r}"
        )
    if not _is_close(fvm.time_step_size, entry["fvm_time_step_size"]):
        raise ValueError(
            f"The FVM time-step size of {domain.name!r} differs from the coupled backup"
        )


def load_coupled_backup(
    coupler: CoupledSolver,
    path: Path,
    *,
    allowed_config_differences: Collection[str] = (),
    expected_config_differences: Mapping[str, tuple[object, object]] | None = None,
) -> dict[str, Any]:
    """Restore the solvers and the boundary data of every domain (collective).

    The FVM domains are restored first: moving and deforming walls then take
    their restored poses and shapes before the particles are checked against
    them. The clock of the coupled solver itself is left to the caller.

    Parameters
    ----------
    coupler : CoupledSolver
        Coupled solver with the cases of the backup.
    path : pathlib.Path
        Backup directory.
    allowed_config_differences : collection of str, default=()
        Exact paths of the settings that may differ from the backup. Paths that
        start with ``vpm.`` belong to the particle solver.
    expected_config_differences : mapping or None, default=None
        ``path: (stored, current)`` values that an allowed difference must have.

    Returns
    -------
    dict[str, Any]
        Description of the backup, with its ``step``, ``time`` and
        ``vpm_time_step_size``.

    Raises
    ------
    ValueError
        If the backup is damaged or belongs to another case.
    """
    if isinstance(allowed_config_differences, str):
        raise TypeError("allowed_config_differences must be a collection of exact paths")
    allowed = set(allowed_config_differences)
    expected = dict(expected_config_differences or {})
    if set(expected) - allowed:
        raise ValueError("Configuration expectations require their exact allowed paths")
    vpm_allowed = {name.removeprefix("vpm.") for name in allowed if name.startswith("vpm.")}
    vpm_expected = {
        name.removeprefix("vpm."): expected.pop(name)
        for name in list(expected)
        if name.startswith("vpm.")
    }
    allowed = {name for name in allowed if not name.startswith("vpm.")}

    comm = coupler.comm
    info = None
    with collective_phase(comm, "coupled backup validation"):
        if coupler.is_root:
            info = _validated_info(coupler, path, allowed, expected)
    info = coupler.broadcast(info)
    for domain in coupler.domains:
        # With this condition set, the FVM takes the pressure on the outer boundary from its
        # backup; the first momentum predictor starts from it.
        domain.fvm_solver.set_flux_consistent_pressure_boundary_condition(
            domain.config.outer_boundary_patch
        )
        entry = info["domains"][domain.name]
        domain.fvm_solver.load_backup(path / info["files"][entry["fvm"]])
        domain.refresh_deforming_geometry()
    with collective_phase(comm, "VPM restore"):
        if coupler.is_root:
            _load_particles(coupler, path, info, vpm_allowed, vpm_expected)
    with collective_phase(comm, "coupled backup clock and boundary-data restore"):
        for domain in coupler.domains:
            _check_fvm_clock(domain, info)
            domain.fvm_time_step_size = domain.fvm_solver.time_step_size
            domain.boundary_data = BoundaryData.empty()
            domain.correction = domain.previous_correction = None
            if coupler.is_root:
                entry = info["domains"][domain.name]
                _load_boundary_data(domain, path / info["files"][entry["boundary_condition"]])
        if coupler.is_root:
            rewind_jsonl(coupler.solution_dir / "coupler_diagnostics.jsonl", float(info["time"]))
    return info


__all__ = [
    "BACKUP_FORMAT_VERSION",
    "coupled_backup_path",
    "load_coupled_backup",
    "save_coupled_backup",
]
