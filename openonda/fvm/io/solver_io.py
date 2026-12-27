"""Output of one FVM solver: diagnostics, visualization frames, run metadata and histories."""

from __future__ import annotations

from collections.abc import Mapping
import csv
from dataclasses import asdict
import errno
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

import numpy as np

from openonda.core.clock import time_tolerance
from openonda.core.file_output import append_jsonl, rewind_csv, rewind_jsonl
from openonda.core.metadata import write_run_metadata
from openonda.core.parallel import collective_phase
from openonda.core.solution_layout import collection_path, component_directory
from openonda.core.status import RunStatus
from openonda.core.vtk_output import add_frame, rewind_collection

from .async_output import BufferedVTKWriter
from .partitioned_frames import write_partition_vtu
from .vtk_exporter import VTKExporter, mesh_cell_fields
from .wall_surface import WallSurfaceWriter

if TYPE_CHECKING:
    from ..core.solver import FVMSolver
    from ..mesh.data import MeshData

# A time in s before every recorded one, to rewind a file completely.
_BEFORE_ALL_TIMES = -sys.float_info.max


def mesh_counts(mesh_data: Mapping[str, Any]) -> dict[str, int]:
    """Return the numbers of cells, faces and points of ``mesh_data``."""
    return {
        "n_cells": int(mesh_data["n_cells"]),
        "n_faces": int(mesh_data["n_faces"]),
        "n_points": len(mesh_data["vertex_position"]),
    }


class SolverIO:
    """Write the run's output files and rewind them on a restart.

    Rank 0 writes ``solution/diagnostics.jsonl``, the run metadata and the
    history files; the visualization frames are written by every rank of a
    partitioned run. A full disk stops the diagnostics with a warning; other
    file errors propagate.

    Attributes
    ----------
    vtk_exporter : VTKExporter or None
        Exporter of the visualization frames, created with the first frame.
    buffered_vtk_writer : BufferedVTKWriter or None
        Writer of asynchronous frames, created with the first frame.
    last_vtk_state : tuple or None
        ``(step, time, state revision)`` of the last frame written.
    run_metadata_written : bool
        Whether ``fvm_metadata.json`` holds the state of the closed run.
    initial_run_selected : bool
        Whether the run starts from the initial state, so a history is cleared.
    """

    def __init__(self, solver: FVMSolver) -> None:
        self.solver = solver
        self._diagnostics_stopped = False
        self.vtk_exporter: VTKExporter | None = None
        self.buffered_vtk_writer: BufferedVTKWriter | None = None
        self.wall_writer: WallSurfaceWriter | None = None
        self.last_vtk_state: tuple[int, float, int] | None = None
        self.run_metadata_written = False
        self.initial_run_selected = False
        self._cleared_histories: set[Path] = set()

    def write_step_diagnostics(self) -> None:
        """Append the diagnostics of the accepted step as one JSON line."""
        solver = self.solver
        record = solver.last_diagnostics
        if not solver.parallel.is_root or record is None or self._diagnostics_stopped:
            return
        path = solver.solution_dir / "diagnostics.jsonl"
        try:
            append_jsonl(path, asdict(record))
        except OSError as error:
            if error.errno != errno.ENOSPC:
                raise
            self._diagnostics_stopped = True
            solver.logger.warning(f"Diagnostic output stopped because the disk is full: {path}")

    def rewind_histories(self, time: float) -> None:
        """Delete the output recorded after the physical time ``time`` in s.

        The sampler CSV files and collections, the diagnostics and
        performance journals and the visualization collection with its frames
        are trimmed. Unrelated files in ``samples/`` are kept.
        """
        solver = self.solver
        if not solver.parallel.is_root:
            return
        samples = solver.samples_dir
        for name in {sampler.name for sampler in solver._samplers}:
            rewind_csv(samples / f"{name}.csv", time)
            rewind_collection(samples / f"{name}.pvd", time)
        solution = solver.solution_dir
        rewind_jsonl(solution / "diagnostics.jsonl", time)
        rewind_jsonl(solution / "performance.jsonl", time)
        rewind_collection(collection_path(solution, "fvm"), time)
        rewind_collection(collection_path(solution, "walls"), time)
        self.flush()

    def flush(self) -> None:
        """Wait for queued visualization frames and surface writer errors."""
        if self.buffered_vtk_writer is not None:
            self.buffered_vtk_writer.flush()

    def close(self) -> None:
        """Finish the queued visualization frames and stop the writer."""
        if self.buffered_vtk_writer is not None:
            self.buffered_vtk_writer.close()

    def write_run_metadata(self, status: RunStatus | str) -> Path:
        """Write ``solution/fvm_metadata.json`` with the configuration and state; return its path."""
        solver = self.solver
        destination = solver.solution_dir / "fvm_metadata.json"
        with collective_phase(solver.parallel.comm, "solver metadata"):
            if solver.parallel.is_root:
                mesh_data = solver.mesh_data
                # The mesh of a partitioned run holds the cells of rank 0 only.
                counts = mesh_data.get("_global_mesh_counts") or mesh_counts(mesh_data)
                write_run_metadata(
                    destination,
                    solver="fvm",
                    case_name=solver._configuration.case_name,
                    status=RunStatus(status),
                    configuration=solver._configuration,
                    sections={
                        "mesh": {
                            **counts,
                            "mesh_generation": mesh_data.get("mesh_generation"),
                        },
                        "state": {"step": int(solver.step), "time": float(solver.time)},
                    },
                )
        self.run_metadata_written = True
        return destination

    def write_vtk(self) -> None:
        """Write the accepted state as a visualization frame; collective under MPI."""
        solver = self.solver
        comm = solver.parallel.comm
        if solver.parallel.is_partitioned:
            self._write_partitioned_frame()
        else:
            with collective_phase(comm, "visualization output"):
                if solver.parallel.is_root:
                    self._write_serial_frame()
        self._write_walls()
        self.last_vtk_state = (solver.step, solver.time, solver._state_revision)

    def _write_serial_frame(self) -> None:
        """Write the frame of a mesh that this rank holds whole, or queue it for the writer."""
        solver = self.solver
        output = solver._configuration.output
        directory = component_directory(solver.solution_dir, "fvm")
        directory.mkdir(parents=True, exist_ok=True)
        filename = directory / f"fvm_{solver.step:06d}.vtu"
        collection = collection_path(solver.solution_dir, "fvm")
        fields = self._frame_fields()
        if output.asynchronous:
            if self.buffered_vtk_writer is None:
                self.buffered_vtk_writer = BufferedVTKWriter(solver.mesh_data, collection, output)
            self.buffered_vtk_writer.submit(filename, solver.time, fields)
        else:
            self._exporter(solver.mesh_data).export(filename, fields)
            add_frame(collection, solver.time, filename)
        action = "queued" if output.asynchronous else "written"
        solver.logger.event(f"Output {action}: {filename.name}", immediate=True)

    def _exporter(self, mesh_data: MeshData) -> VTKExporter:
        """Return the exporter of the synchronous frames, built with the first frame."""
        if self.vtk_exporter is None:
            self.vtk_exporter = VTKExporter(mesh_data, self.solver._configuration.output)
        return self.vtk_exporter

    def _frame_fields(self) -> dict[str, np.ndarray]:
        """Return the cell fields of a visualization frame."""
        solver = self.solver
        fields = {
            "velocity": solver.velocity,
            "kinematic_pressure": solver.kinematic_pressure,
            "courant_number": solver._courant_field(solver.solved_time_step_size),
            "vorticity": solver._vorticity_field(),
            **mesh_cell_fields(solver.mesh_data, solver.geo_data["cell_volume"]),
        }
        if solver.eddy_viscosity is not None:
            fields["eddy_viscosity"] = solver.eddy_viscosity
        return fields

    def _write_partitioned_frame(self) -> None:
        """Write the piece of this rank, and on rank 0 the files that list it; collective."""
        solver = self.solver
        comm = solver.parallel.comm
        fields = exporter = None
        with collective_phase(comm, "visualization fields"):
            n_local = solver.mesh_data["n_cells"]
            fields = {name: values[:n_local] for name, values in self._frame_fields().items()}
            exporter = self._exporter(solver.mesh_data["_visualization_mesh"])
        filename = write_partition_vtu(
            component_directory(solver.solution_dir, "fvm"),
            f"fvm_{solver.step:06d}",
            solver.mesh_data,
            solver.parallel.partition,
            fields,
            comm,
            output=solver._configuration.output,
            exporter=exporter,
        )
        with collective_phase(comm, "visualization collection"):
            if solver.parallel.is_root:
                add_frame(collection_path(solver.solution_dir, "fvm"), solver.time, filename)
                solver.logger.event(f"Output written: {filename.name}", immediate=True)

    def _write_walls(self) -> None:
        """Write the wall patches of a moving mesh where the frame shows them; collective."""
        solver = self.solver
        if solver.mesh_motion is None:
            return
        parallel = solver.parallel
        has_walls = parallel.is_root or parallel.is_partitioned
        with collective_phase(parallel.comm, "wall patches"):
            if has_walls and self.wall_writer is None:
                self.wall_writer = WallSurfaceWriter(
                    solver.mesh_data,
                    solver.solution_dir,
                    comm=parallel.comm if parallel.is_partitioned else None,
                )
        with collective_phase(parallel.comm, "wall output"):
            if has_walls and self.wall_writer.patch_names:
                self.wall_writer.write(solver.step, solver.time)

    def restore_history(self, filename: str | Path) -> bool:
        """Delete the rows of a case history after the accepted time; collective.

        A run that starts from the initial state clears the history once.

        Parameters
        ----------
        filename : str or pathlib.Path
            CSV file with a column ``time`` in s, relative to the solution folder.

        Returns
        -------
        bool
            Whether the history already holds a row at the accepted time.
        """
        solver = self.solver
        holds_time = False
        with collective_phase(solver.parallel.comm, "history time alignment"):
            if solver.parallel.is_root:
                path = solver.solution_dir / filename
                if not self.initial_run_selected:
                    rewind_csv(path, solver.time)
                elif path not in self._cleared_histories:
                    rewind_csv(path, _BEFORE_ALL_TIMES)
                    self._cleared_histories.add(path)
                if path.is_file():
                    with path.open(newline="", encoding="utf-8") as stream:
                        holds_time = any(
                            abs(float(row["time"]) - solver.time) <= time_tolerance(solver.time)
                            for row in csv.DictReader(stream)
                        )
        return solver.parallel.bcast(holds_time)
