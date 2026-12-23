"""Fields of the whole mesh for the analysis functions of a case."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from openonda.core.parallel import collective_phase

from ..diagnostics.fields import compute_continuity_error

if TYPE_CHECKING:
    from ..core.solver import FVMSolver


@dataclass(frozen=True)
class BoundarySnapshot:
    """Values on the faces of one patch, in the face order of the whole mesh.

    Attributes
    ----------
    face_centre : numpy.ndarray
        Face centres in m, shape ``(n, 3)``.
    velocity : numpy.ndarray
        Velocity in m/s, shape ``(n, 3)``.
    kinematic_pressure : numpy.ndarray
        Pressure over density in m^2/s^2, shape ``(n,)``.
    """

    face_centre: np.ndarray
    velocity: np.ndarray
    kinematic_pressure: np.ndarray


@dataclass(frozen=True)
class AnalysisSnapshot:
    """Fields of all cells and patches, independent of the partition of the run.

    Attributes
    ----------
    step, time : int, float
        Accepted step and its time in s.
    cell_centre : numpy.ndarray
        Cell centres in m, shape ``(n_cells, 3)``.
    cell_volume : numpy.ndarray
        Cell volumes in m^3.
    velocity : numpy.ndarray
        Velocity in m/s, shape ``(n_cells, 3)``.
    kinematic_pressure : numpy.ndarray
        Pressure over density in m^2/s^2.
    vorticity : numpy.ndarray
        Vorticity in 1/s, shape ``(n_cells, 3)``.
    boundaries : dict[str, BoundarySnapshot]
        Values on every patch.
    max_courant_number : float
        Largest Courant number of the step.
    max_continuity_error : float
        Largest velocity divergence of a cell in 1/s.
    """

    step: int
    time: float
    cell_centre: np.ndarray
    cell_volume: np.ndarray
    velocity: np.ndarray
    kinematic_pressure: np.ndarray
    vorticity: np.ndarray
    boundaries: dict[str, BoundarySnapshot]
    max_courant_number: float
    max_continuity_error: float


# Global numbers of cells or faces, followed by fields with one row for each.
_NumberedFields = tuple[np.ndarray, ...]


def _owned_fields(solver: FVMSolver) -> tuple[_NumberedFields, dict[str, _NumberedFields], float]:
    """Return copies of the cell and patch fields of this rank and its largest divergence."""
    mesh, geometry, parallel = solver.mesh_data, solver.geo_data, solver.parallel
    n_cells = mesh["n_cells"]
    n_owned = parallel.n_owned if parallel.is_partitioned else n_cells
    boundaries = {}
    for patch in solver.boundaries:
        faces = np.arange(patch["n_faces"]) + patch["start_face"]
        ghosts = n_cells + faces - mesh["n_interior_faces"]
        boundaries[patch["name"]] = (
            mesh["global_face_id"][faces] if parallel.is_partitioned else faces,
            geometry["face_centre"][faces],
            solver.velocity[ghosts],
            solver.kinematic_pressure[ghosts],
        )
    volume = geometry["cell_volume"][:n_owned]
    imbalance = compute_continuity_error(solver.volumetric_face_flux, mesh)[:n_owned]
    cells = (
        parallel.partition.owned_global_ids if parallel.is_partitioned else np.arange(n_cells),
        geometry["cell_centre"][:n_owned].copy(),
        volume.copy(),
        solver.velocity[:n_owned].copy(),
        solver.kinematic_pressure[:n_owned].copy(),
        solver._vorticity_field()[:n_owned].copy(),
    )
    return cells, boundaries, float(np.max(np.abs(imbalance) / volume, initial=0.0))


def _joined(parts: Sequence[_NumberedFields], description: str) -> list[np.ndarray]:
    """Join the fields of all ranks in the order of their global numbers."""
    numbers, *fields = (np.concatenate(column) for column in zip(*parts, strict=True))
    order = np.argsort(numbers)
    if np.any(np.diff(numbers[order]) == 0):
        raise RuntimeError(f"Two ranks own the same {description}")
    return [values[order] for values in fields]


def evaluate(
    solver: FVMSolver, callback: Callable[..., object], *args: object, **kwargs: object
) -> object:
    """Call ``callback(snapshot, *args, **kwargs)`` on rank 0; collective.

    Returns
    -------
    object
        The result of ``callback`` on every rank. An error of one rank is
        raised on all of them.
    """
    parallel = solver.parallel
    local = result = None
    with collective_phase(parallel.comm, "analysis field preparation"):
        local = _owned_fields(solver)
    # Without a partition every rank holds the whole mesh.
    parts = parallel.comm.gather(local, root=0) if parallel.is_partitioned else [local]
    with collective_phase(parallel.comm, "application analysis"):
        if parallel.is_root:
            cells, boundaries, divergences = zip(*parts, strict=True)
            names = dict.fromkeys(name for patches in boundaries for name in patches)
            snapshot = AnalysisSnapshot(
                solver.step,
                solver.time,
                *_joined(cells, "cell"),
                {
                    name: BoundarySnapshot(
                        *_joined(
                            [patches[name] for patches in boundaries if name in patches],
                            f"face of patch {name!r}",
                        )
                    )
                    for name in names
                },
                solver.max_courant_number,
                max(divergences),
            )
            result = callback(snapshot, *args, **kwargs)
    return parallel.bcast(result)


def write_csv(
    solver: FVMSolver,
    filename: str | Path,
    rows: Iterable[Sequence[object]],
    *,
    columns: Sequence[str],
    append: bool = False,
) -> None:
    """Write a table of the case from rank 0; collective.

    Parameters
    ----------
    solver : FVMSolver
        Solver of the case.
    filename : str or pathlib.Path
        File, relative to the solution folder.
    rows : iterable of sequence
        Rows of the table.
    columns : sequence of str
        Header of a new file.
    append : bool, default=False
        Add the rows to an existing file instead of replacing it.
    """
    with collective_phase(solver.parallel.comm, "application CSV output"):
        if solver.parallel.is_root:
            path = Path(solver.solution_dir) / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            is_new = not append or not path.exists() or path.stat().st_size == 0
            with path.open("a" if append else "w", newline="") as stream:
                writer = csv.writer(stream)
                if is_new:
                    writer.writerow(columns)
                writer.writerows(rows)
