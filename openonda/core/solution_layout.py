"""Folders and file names of a solution, and the search for its backups.

The solution folder holds one ParaView collection per component; the frames and
numbered backups of a component lie in a folder of its name. Coupled backups have
their own folder ``coupled/``.
"""

from __future__ import annotations

from pathlib import Path
import re

_COMPONENTS = frozenset(("fvm", "vpm", "vlm", "walls"))


def component_directory(solution_directory: str | Path, component: str) -> Path:
    """Return the folder with the frames of one solution component.

    Parameters
    ----------
    solution_directory : str or pathlib.Path
        Solution folder of the case.
    component : {"fvm", "vpm", "vlm", "walls"}
        Component; ``"walls"`` holds the wall surfaces of a moving FVM mesh.

    Returns
    -------
    pathlib.Path
        ``<solution_directory>/<component>``. The folder is not created.

    Raises
    ------
    ValueError
        If ``component`` is unknown.
    """
    if component not in _COMPONENTS:
        raise ValueError(f"Unsupported solution component {component!r}")
    return Path(solution_directory) / component


def collection_path(solution_directory: str | Path, component: str) -> Path:
    """Return the path of the ParaView collection of one component."""
    return component_directory(solution_directory, component).with_suffix(".pvd")


def vpm_backup_files(directory: str | Path) -> list[Path]:
    """Return the particle backups ``vpm/vpm_{step:06d}.h5``, sorted by step."""
    pattern = re.compile(r"^vpm_(\d{6,})\.h5$")
    records = []
    for path in component_directory(directory, "vpm").glob("vpm_*.h5"):
        match = pattern.fullmatch(path.name)
        if match and path.is_file():
            records.append((int(match[1]), path))
    return [path for _, path in sorted(records)]


def fvm_backup_files(directory: str | Path) -> list[Path]:
    """Return the complete FVM backups in ``fvm/``, sorted by step.

    A serial backup is ``fvm_{step:06d}.npz``; a partitioned backup is a
    directory of that name holding ``checkpoint_info.json``.
    """
    pattern = re.compile(r"^fvm_(\d{6,})(\.npz)?$")
    records = []
    for path in component_directory(directory, "fvm").glob("fvm_*"):
        match = pattern.fullmatch(path.name)
        if match is None:
            continue
        complete = (
            path.is_file()
            if match[2]
            else path.is_dir() and (path / "checkpoint_info.json").is_file()
        )
        if complete:
            records.append((int(match[1]), path))
    return [path for _, path in sorted(records)]


def coupled_backup_directories(directory: str | Path) -> list[Path]:
    """Return the complete coupled backups in ``coupled/``, sorted by step."""
    pattern = re.compile(r"^coupled_(\d{6,})$")
    records = []
    for path in (Path(directory) / "coupled").glob("coupled_*"):
        match = pattern.fullmatch(path.name)
        if match and (path / "checkpoint_info.json").is_file():
            records.append((int(match[1]), path))
    return [path for _, path in sorted(records)]
