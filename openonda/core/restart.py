"""Selection of the backup that a run starts from, and removal of the output of an old run."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import csv
from pathlib import Path
import re
import shutil

from openonda.core.clock import time_tolerance
from openonda.core.vtk_output import read_collection

_COMPONENTS = {"fvm": ("fvm",), "vpm": ("vpm", "vlm"), "coupled": ()}
"""Solution folders with the frames and backups of each kind of run."""
_JOURNALS = {
    "fvm": ("diagnostics.jsonl", "performance.jsonl"),
    "vpm": (),
    "coupled": ("coupler_diagnostics.jsonl",),
}
"""Files that grow by one record in every step of each kind of run."""


def select_backup(start_from: str | Path | None, candidates: Sequence[Path]) -> Path | None:
    """Return the backup that a run starts from, ``None`` for a start without one.

    Parameters
    ----------
    start_from : str, pathlib.Path or None
        ``"latest"`` takes the last candidate if there is one, ``"initial"`` ignores all
        backups, and ``None`` keeps the present state of the solver. Anything else is the path
        of a backup.
    candidates : sequence of pathlib.Path
        Complete backups of the solver, sorted by step.
    """
    if start_from is None or start_from == "initial":
        return None
    if not isinstance(start_from, str | Path):
        raise TypeError("start_from must be 'latest', 'initial', a backup path, or None")
    if start_from == "latest":
        return candidates[-1] if candidates else None
    path = Path(start_from)
    if not path.exists():
        raise FileNotFoundError(
            f"start_from={str(start_from)!r} is not 'latest', 'initial' or an existing backup path"
        )
    return path


def _files_named(folder: Path, name: str, pattern: str) -> list[Path]:
    """Return the files ``<name>_...`` of a folder whose name matches the whole pattern."""
    expression = re.compile(pattern)
    return [
        path
        for path in folder.glob(f"{name}_*")
        if expression.fullmatch(path.name) and path.is_file()
    ]


def reset_run_outputs(
    directory: str | Path,
    *,
    kind: str,
    samples_dir: str | Path | None = None,
    sample_names: Iterable[str] = (),
) -> None:
    """Delete the output of an old run before a new one starts from the initial state.

    A backup of a longer old run would otherwise be the latest one. The metadata, the logs and
    all files that OpenONDA did not write stay. Only the rank that writes calls this function.

    Parameters
    ----------
    directory : str or pathlib.Path
        Solution folder.
    kind : {"fvm", "vpm", "coupled"}
        Solver whose frames, backups and step records are deleted.
    samples_dir : str or pathlib.Path or None, default=None
        Folder of the samples.
    sample_names : iterable of str, default=()
        Names of the samplers whose files are deleted.
    """
    if kind not in _COMPONENTS:
        raise ValueError(f"Unknown restart kind {kind!r}")
    directory = Path(directory).resolve()
    files = [directory / name for name in _JOURNALS[kind]]
    for component in _COMPONENTS[kind]:
        files.append(directory / f"{component}.pvd")
        files += _files_named(
            directory / component,
            component,
            rf"{component}_\d+(?:-rank-\d+|_particles)?\.(?:h5|npz|vtu|vtp|pvtu)(?:\.tmp)?",
        )
    if samples_dir is not None:
        samples = Path(samples_dir).resolve()
        for name in sample_names:
            files += [samples / f"{name}{suffix}" for suffix in (".csv", ".pvd")]
            files += _files_named(samples, name, rf"{re.escape(name)}_\d+\.(?:vts|vtu|vtp|csv)")
    for path in files:
        path.unlink(missing_ok=True)

    folders = []
    if kind == "coupled":
        folders = [directory / "coupled"]
    elif kind == "fvm":
        # A partitioned FVM backup is a folder.
        folders = [
            path
            for path in (directory / "fvm").glob("fvm_*")
            if re.fullmatch(r"fvm_\d{6,}", path.name)
        ]
    for path in folders:
        if path.is_dir():
            shutil.rmtree(path)


def output_has_time(directory: str | Path, name: str, time: float) -> bool:
    """Return whether the CSV table or the ParaView collection of a sampler holds a time in s."""
    directory = Path(directory)
    table = directory / f"{name}.csv"
    if table.is_file():
        with table.open(newline="", encoding="utf-8") as stream:
            rows = csv.DictReader(stream)
            if "time" not in (rows.fieldnames or ()):
                return False
            if any(abs(float(row["time"]) - time) <= time_tolerance(time) for row in rows):
                return True
    return any(
        abs(frame_time - time) <= time_tolerance(time)
        for frame_time, _ in read_collection(directory / f"{name}.pvd")
    )
