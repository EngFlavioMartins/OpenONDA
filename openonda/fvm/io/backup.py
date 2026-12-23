"""Restart state of the FVM solver and its single-file backup.

A backup holds the accepted fields, the time levels, the clock and the pose
of a moving mesh, so a continued run repeats the uninterrupted one bit for
bit. It carries the digests of the configuration and of the mesh; a solver
with another configuration or mesh refuses it. The backup of a partitioned
run is in :mod:`~openonda.fvm.io.partitioned_backup`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from openonda.core.clock import time_tolerance
from openonda.core.file_output import write_npz_atomic
from openonda.core.parallel import collective_phase

from .state_encoding import decode_state, encode_state

if TYPE_CHECKING:
    from ..core.parallel import ParallelContext
    from ..core.solver import FVMSolver

# Version of the single-file and of the partitioned backup.
FORMAT_VERSION = 14

# Solution fields of a restart: attributes of the solver with the same names.
STATE_FIELDS = (
    "velocity",
    "kinematic_pressure",
    "volumetric_face_flux",
    "volumetric_face_flux_old",
    "volumetric_face_flux_older",
    "velocity_old",
    "velocity_older",
)

# Clock values of a restart and the solver attributes that hold them.
_STEP_COUNTERS = {"step": "step", "n_committed_time_steps": "_n_committed_time_steps"}
_TIME_STEP_SIZES = {
    "time_step_size": "time_step_size",
    "accepted_time_step_size": "_accepted_time_step_size",
    "previous_time_step_size": "_previous_time_step_size",
    "courant_time_step_size": "_courant_time_step_size",
}
_CLOCK = {
    "time": "time",
    **_STEP_COUNTERS,
    **_TIME_STEP_SIZES,
    "max_courant_number": "max_courant_number",
}


@dataclass(frozen=True)
class FieldRestartState:
    """Accepted state of a solver, detached from it.

    Attributes
    ----------
    fields : dict[str, numpy.ndarray]
        Solution fields and time levels, named as in ``STATE_FIELDS``.
    eddy_viscosity : numpy.ndarray
        Eddy viscosity in m^2/s; empty without a turbulence model.
    clock : dict[str, float]
        Time, step counters, time-step sizes and maximum Courant number.
    n_consecutive_accepted_steps : dict[str, int]
        Steps in a row that each acceptance limit has been exceeded.
    mesh_pose : tuple of numpy.ndarray or None
        Rotation matrix and translation in m of a moving mesh.
    mesh_motion_state : dict[str, numpy.ndarray] or None
        State of an elastic mount; empty for a prescribed motion.
    """

    fields: dict[str, np.ndarray]
    eddy_viscosity: np.ndarray
    clock: dict[str, float]
    n_consecutive_accepted_steps: dict[str, int]
    mesh_pose: tuple[np.ndarray, np.ndarray] | None = None
    mesh_motion_state: dict[str, np.ndarray] | None = None


def state_arrays(solver: FVMSolver) -> dict[str, np.ndarray]:
    """Return every array of a backup under its stored name."""
    counters = solver._n_consecutive_accepted_steps
    arrays = {
        **{name: getattr(solver, name) for name in STATE_FIELDS},
        "eddy_viscosity": (
            np.asarray([]) if solver.eddy_viscosity is None else solver.eddy_viscosity
        ),
        **{name: np.asarray(getattr(solver, attribute)) for name, attribute in _CLOCK.items()},
        "n_consecutive_accepted_steps": np.asarray(
            [counters[name] for name in sorted(counters)], dtype=np.int64
        ),
    }
    motion = solver.mesh_motion
    if motion is not None:
        arrays["mesh_rotation"] = np.array(motion.accepted_pose.rotation)
        arrays["mesh_translation"] = np.array(motion.accepted_pose.translation)
        arrays.update(motion.state_arrays())
    return arrays


def capture_restart_state(solver: FVMSolver) -> FieldRestartState:
    """Copy the accepted state of this rank into memory, for coupling iterations."""
    if solver._step_phase != "accepted":
        raise RuntimeError("A coupling snapshot requires an accepted FVM state")
    motion = solver.mesh_motion
    return FieldRestartState(
        fields={name: getattr(solver, name).copy() for name in STATE_FIELDS},
        eddy_viscosity=(
            np.empty(0) if solver.eddy_viscosity is None else solver.eddy_viscosity.copy()
        ),
        clock={name: getattr(solver, attribute) for name, attribute in _CLOCK.items()},
        n_consecutive_accepted_steps=solver._n_consecutive_accepted_steps.copy(),
        mesh_pose=(
            None
            if motion is None
            else (motion.accepted_pose.rotation.copy(), motion.accepted_pose.translation.copy())
        ),
        mesh_motion_state=None if motion is None else motion.state_arrays(),
    )


def restore_restart_state(solver: FVMSolver, restart_state: FieldRestartState) -> None:
    """Put the solver into a captured or validated state."""
    motion = solver.mesh_motion
    if motion is not None:
        # The saved fields include the boundary values, so they come after the mesh.
        motion.restore(
            restart_state.clock["time"],
            *restart_state.mesh_pose,
            state=restart_state.mesh_motion_state,
        )
        motion.update_boundaries(solver)
    for name, values in restart_state.fields.items():
        getattr(solver, name)[:] = values
    _restore_fixed_flux_pressure(solver)
    solver.eddy_viscosity = (
        restart_state.eddy_viscosity.copy() if restart_state.eddy_viscosity.size else None
    )
    for name, attribute in _CLOCK.items():
        setattr(solver, attribute, restart_state.clock[name])
    solver._n_consecutive_accepted_steps.update(restart_state.n_consecutive_accepted_steps)
    solver._selected_courant_time_step_size = None
    solver._selected_landing_time = None
    solver.last_diagnostics = None
    solver._pending_step_size = None
    solver._pending_acceptance_counters = None
    solver._step_phase = "accepted"
    solver._evolution_failure = None
    solver._fields_changed()


def _restore_fixed_flux_pressure(solver: FVMSolver) -> None:
    """Take the pressure difference of ``fixed_flux_pressure`` patches from the saved ghosts.

    The momentum predictor of the next step starts from this difference between
    the boundary face and its owner cell, in m^2/s^2.
    """
    mesh = solver.mesh_data
    pressure = solver.kinematic_pressure
    for boundary in solver.boundaries:
        if boundary.get("pressure_type") == "fixed_flux_pressure":
            faces = np.arange(boundary["n_faces"]) + boundary["start_face"]
            ghosts = faces - mesh["n_interior_faces"] + mesh["n_cells"]
            boundary["fixed_flux_pressure_delta"] = (
                pressure[ghosts] - pressure[mesh["owners"][faces]]
            )


def _scalar(state: Mapping[str, np.ndarray], name: str, kind: type[np.number]) -> Any:
    """Return a finite scalar of a backup whose data type is of ``kind``."""
    value = np.asarray(state[name])
    if value.shape != () or not np.issubdtype(value.dtype, kind) or not np.isfinite(value):
        raise ValueError(
            f"Backup value {name} must be a finite {kind.__name__} scalar; "
            f"got {value.dtype} of shape {value.shape}"
        )
    return value.item()


def _validated_clock(solver: FVMSolver, state: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Return the clock of a backup; its time must lie in the interval of the run."""
    clock = {
        name: _scalar(state, name, np.integer if name in _STEP_COUNTERS else np.floating)
        for name in _CLOCK
    }
    if clock["step"] < 0 or clock["step"] != clock["n_committed_time_steps"]:
        raise ValueError(
            "Backup step counters must be equal and non-negative; got "
            f"{clock['step']} and {clock['n_committed_time_steps']}"
        )
    for name in _TIME_STEP_SIZES:
        if clock[name] <= 0.0:
            raise ValueError(f"Backup {name} must be positive; got {clock[name]}")
    if clock["max_courant_number"] < 0.0:
        raise ValueError("Backup max_courant_number must be non-negative")
    time, run = clock["time"], solver._configuration.run
    if time < run.start_time - time_tolerance(run.start_time):
        raise ValueError(f"Backup time {time} precedes the configured start time {run.start_time}")
    if time > run.end_time + time_tolerance(run.end_time):
        raise ValueError(f"Backup time {time} exceeds the configured end time {run.end_time}")
    return clock


def _validated_field(state: Mapping[str, np.ndarray], name: str, shape: tuple) -> np.ndarray:
    """Return a finite ``float64`` field of a backup with the given shape."""
    values = np.asarray(state[name])
    if values.shape != shape or values.dtype != np.float64:
        raise ValueError(
            f"Backup field {name} is {values.dtype} of shape {values.shape}; "
            f"expected float64 of shape {shape}"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Backup field {name} contains non-finite values")
    return np.ascontiguousarray(values)


def _validated_eddy_viscosity(
    solver: FVMSolver, state: Mapping[str, np.ndarray], step: int
) -> np.ndarray:
    """Return the eddy viscosity of a backup; it is empty before the first step."""
    if solver.turbulence is None or (step == 0 and not np.size(state["eddy_viscosity"])):
        shape = (0,)
    else:
        shape = (solver.mesh_data["n_cells"],)
    eddy_viscosity = _validated_field(state, "eddy_viscosity", shape)
    if np.any(eddy_viscosity < 0.0):
        raise ValueError("Backup field eddy_viscosity contains negative values")
    return eddy_viscosity


def _validated_counters(solver: FVMSolver, state: Mapping[str, np.ndarray]) -> dict[str, int]:
    """Return the counters of the acceptance limits, which are stored in name order."""
    values = np.asarray(state["n_consecutive_accepted_steps"])
    names = sorted(solver._n_consecutive_accepted_steps)
    if values.shape != (len(names),) or not np.issubdtype(values.dtype, np.integer):
        raise ValueError("Backup acceptance counters do not match the acceptance limits")
    if np.any(values < 0):
        raise ValueError("Backup acceptance counters must be non-negative")
    return dict(zip(names, values.tolist(), strict=True))


def _validated_mesh_pose(state: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return the rotation matrix and the translation in m of a moving mesh."""
    rotation = _validated_field(state, "mesh_rotation", (3, 3))
    translation = _validated_field(state, "mesh_translation", (3,))
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1.0e-10) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=1.0e-10
    ):
        raise ValueError("Backup mesh rotation is not a proper rotation")
    return rotation, translation


def validate_restart_state(solver: FVMSolver, state: Mapping[str, np.ndarray]) -> FieldRestartState:
    """Check the decoded arrays of a backup against ``solver``, which stays unchanged.

    Raises
    ------
    ValueError
        If an array has a wrong type or shape, is not finite, or if the clock
        does not fit the run.
    """
    clock = _validated_clock(solver, state)
    motion = solver.mesh_motion
    return FieldRestartState(
        fields={
            name: _validated_field(state, name, np.shape(getattr(solver, name)))
            for name in STATE_FIELDS
        },
        eddy_viscosity=_validated_eddy_viscosity(solver, state, clock["step"]),
        clock=clock,
        n_consecutive_accepted_steps=_validated_counters(solver, state),
        mesh_pose=None if motion is None else _validated_mesh_pose(state),
        mesh_motion_state=(
            None
            if motion is None
            else {
                name: _validated_field(state, name, np.shape(current))
                for name, current in motion.state_arrays().items()
            }
        ),
    )


def require_names(found: set[str], expected: set[str], description: str) -> None:
    """Raise ``ValueError`` unless two sets of entry names are equal."""
    if found != expected:
        raise ValueError(
            f"Invalid {description}; missing={sorted(expected - found)}, "
            f"unexpected={sorted(found - expected)}"
        )


def backup_identity(solver: FVMSolver) -> dict[str, Any]:
    """Return the format version and the digests that a backup must share with ``solver``."""
    return {
        "format_version": FORMAT_VERSION,
        "configuration_sha256": solver._configuration_sha256,
        "mesh_sha256": solver._mesh_sha256,
    }


def check_backup_identity(solver: FVMSolver, description: Mapping[str, Any]) -> None:
    """Refuse a backup of another format, mesh or configuration."""
    if description["format_version"] != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported FVM backup version {description['format_version']!r}; "
            f"expected {FORMAT_VERSION}"
        )
    if description["mesh_sha256"] != solver._mesh_sha256:
        raise ValueError("FVM backup mesh hash does not match the active mesh")
    if description["configuration_sha256"] != solver._configuration_sha256:
        raise ValueError("FVM backup configuration hash does not match the active case")


def check_equal_clocks(parallel: ParallelContext, restart_state: FieldRestartState) -> None:
    """Raise on every rank unless all ranks have read the same clock; collective."""
    clocks = parallel.comm.allgather(restart_state.clock)
    if any(clock != clocks[0] for clock in clocks[1:]):
        raise RuntimeError("The ranks have read FVM backups with different clocks")


def save_backup(solver: FVMSolver, path: Path | str) -> Path:
    """Write the accepted state into one file, which appears only when it is complete."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata = np.asarray(json.dumps(backup_identity(solver), sort_keys=True))
    write_npz_atomic(destination, encode_state({"metadata": metadata, **state_arrays(solver)}))
    return destination


def _read_backup(solver: FVMSolver, path: Path | str) -> FieldRestartState:
    """Read and validate one backup file without changing ``solver``."""
    with np.load(Path(path), allow_pickle=False) as archive:
        require_names(
            set(archive.files),
            {"metadata", "storage_layout", *state_arrays(solver)},
            "FVM backup fields",
        )
        description = json.loads(str(archive["metadata"]))
        require_names(set(description), set(backup_identity(solver)), "FVM backup metadata")
        check_backup_identity(solver, description)
        state = decode_state({name: archive[name] for name in archive.files})
    return validate_restart_state(solver, state)


def load_backup(solver: FVMSolver, path: Path | str) -> None:
    """Restore a backup file; collective when the mesh is replicated over MPI ranks.

    The solver changes only after every rank has read and accepted the file.
    """
    parallel = solver.parallel
    restart_state = None
    with collective_phase(parallel.comm, "FVM restart validation"):
        restart_state = _read_backup(solver, path)
    assert restart_state is not None
    if parallel.is_parallel:
        check_equal_clocks(parallel, restart_state)
    restore_restart_state(solver, restart_state)
