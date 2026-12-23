"""Backup of a partitioned FVM run: one file per MPI rank and a description.

Every rank writes the state of its cells into a file whose name carries the
identifier of the backup. The description ``checkpoint_info.json`` lists the
files and is replaced last, so a run that stops while writing keeps the
earlier backup. The backup before the current one stays on disk too.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np

from openonda.core.file_output import (
    npz_size_bound,
    require_free_space,
    write_json_atomic,
    write_npz_atomic,
)
from openonda.core.parallel import collective_phase

from .backup import (
    FieldRestartState,
    backup_identity,
    check_backup_identity,
    check_equal_clocks,
    require_names,
    restore_restart_state,
    state_arrays,
    validate_restart_state,
)
from .state_encoding import decode_state, encode_state

if TYPE_CHECKING:
    from ..core.solver import FVMSolver

_DESCRIPTION = "checkpoint_info.json"
_PREVIOUS_DESCRIPTION = "checkpoint_info.previous.json"
_RANK_FILE = re.compile(r"rank-[0-9]{5}-[0-9a-f]{32}\.npz")


def _rank_files(generation: str, n_ranks: int) -> list[str]:
    """Return the file name of every rank of the backup ``generation``."""
    return [f"rank-{rank:05d}-{generation}.npz" for rank in range(n_ranks)]


def _read_description(directory: Path) -> dict[str, Any]:
    """Read the description of the backup in ``directory`` and check its file names."""
    description = json.loads((directory / _DESCRIPTION).read_text(encoding="utf-8"))
    files = description.get("files") if isinstance(description, dict) else None
    if not isinstance(files, list) or not files:
        raise ValueError(f"{directory / _DESCRIPTION} does not list the files of a backup")
    if files != _rank_files(description.get("generation"), len(files)) or not all(
        _RANK_FILE.fullmatch(name) for name in files
    ):
        raise ValueError(f"{directory / _DESCRIPTION} lists files of mixed or unknown backups")
    return description


def _remove_older_backups(
    directory: Path, current: dict[str, Any], previous: dict[str, Any] | None
) -> None:
    """Delete the rank files that belong neither to ``current`` nor to ``previous``."""
    keep = set(current["files"])
    if previous is not None:
        keep.update(previous["files"])
        write_json_atomic(directory / _PREVIOUS_DESCRIPTION, previous)
    for path in directory.iterdir():
        if (
            _RANK_FILE.fullmatch(path.name)
            and path.name not in keep
            and path.is_file()
            and not path.is_symlink()
        ):
            path.unlink()


def _rank_arrays(solver: FVMSolver) -> dict[str, np.ndarray]:
    """Return the arrays of this rank's file: its cell and face numbers and its state."""
    return {
        "global_cell_id": solver.parallel.partition.local_global_ids,
        "global_face_id": solver.mesh_data["global_face_id"],
        **state_arrays(solver),
    }


def save_partitioned_backup(solver: FVMSolver, directory: str | Path) -> Path:
    """Write the accepted state of all ranks below ``directory``; collective."""
    directory = Path(directory)
    parallel = solver.parallel
    comm = parallel.comm
    arrays = _rank_arrays(solver)
    n_bytes = int(parallel.global_sum(npz_size_bound(arrays)))
    previous = None
    with collective_phase(comm, "partitioned backup preparation"):
        if parallel.is_root:
            directory.mkdir(parents=True, exist_ok=True)
            if (directory / _DESCRIPTION).is_file():
                previous = _read_description(directory)
            require_free_space(directory, n_bytes)
    generation = parallel.bcast(uuid4().hex if parallel.is_root else None)
    files = _rank_files(generation, parallel.size)
    with collective_phase(comm, "partitioned backup write"):
        write_npz_atomic(
            directory / files[parallel.rank], encode_state(arrays), check_free_space=False
        )
    with collective_phase(comm, "partitioned backup description"):
        if parallel.is_root:
            description = {
                **backup_identity(solver),
                "generation": generation,
                "n_global_cells": parallel.partition.n_global_cells,
                "n_ranks": parallel.size,
                "files": files,
            }
            write_json_atomic(directory / _DESCRIPTION, description)
            _remove_older_backups(directory, description, previous)
    return directory


def _read_rank_file(
    solver: FVMSolver, directory: Path, description: dict[str, Any]
) -> FieldRestartState:
    """Read and validate the file of this rank without changing ``solver``."""
    parallel = solver.parallel
    require_names(
        set(description),
        {*backup_identity(solver), "generation", "n_global_cells", "n_ranks", "files"},
        "partitioned backup description",
    )
    check_backup_identity(solver, description)
    if description["n_ranks"] != parallel.size or len(description["files"]) != parallel.size:
        raise ValueError(
            f"The backup holds {description['n_ranks']} ranks; the run has {parallel.size}"
        )
    with np.load(directory / description["files"][parallel.rank], allow_pickle=False) as archive:
        expected = _rank_arrays(solver)
        require_names(
            set(archive.files), {"storage_layout", *expected}, "partitioned backup fields"
        )
        state = decode_state({name: archive[name] for name in archive.files})
    for name in ("global_cell_id", "global_face_id"):
        if not np.array_equal(state[name], expected[name]):
            raise ValueError(f"The backup has another {name} than the partition of this rank")
    return validate_restart_state(solver, state)


def load_partitioned_backup(solver: FVMSolver, directory: str | Path) -> None:
    """Restore the backup in ``directory``; collective.

    The solver changes only after every rank has read and accepted its file.
    """
    directory = Path(directory)
    parallel = solver.parallel
    description = restart_state = None
    with collective_phase(parallel.comm, "partitioned backup description"):
        if parallel.is_root:
            description = _read_description(directory)
    description = parallel.bcast(description)
    with collective_phase(parallel.comm, "partitioned backup validation"):
        restart_state = _read_rank_file(solver, directory, description)
    assert restart_state is not None
    check_equal_clocks(parallel, restart_state)
    restore_restart_state(solver, restart_state)
    parallel.barrier()
