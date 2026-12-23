"""Mesh of a run: its construction on rank 0 and its distribution over the ranks."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from openonda.core.cleanup import on_failure
from openonda.core.parallel import collective_phase

from ..io.mesh_storage import mesh_digest
from ..io.solver_io import mesh_counts
from ..mesh import geometry
from ..mesh.construction import build_or_load_mesh, save_mesh
from ..mesh.partition import localize_mesh_and_geometry
from ..mesh.progress import mesh_stage, mesher_log_session
from ..mesh.validation import enforce_quality_thresholds, validate_geometry, validate_topology

if TYPE_CHECKING:
    from ..config.case import FVMCase
    from ..config.configuration import FVMConfiguration
    from ..mesh.data import GeometryData, MeshData
    from ..mesh.partition import CellPartition
    from .parallel import ParallelContext

_PARTITION_TAG = 9131

_LocalMesh = tuple["MeshData", "GeometryData", "CellPartition"]


def _with_own_points(mesh_data: MeshData) -> MeshData:
    """Return the mesh with its own mapping and its own vertex coordinates.

    A solver adds entries to its mesh, and moves its vertices in place. The mesh
    that a case or its mesher holds stays as it is for another solver.
    """
    result = mesh_data.copy()
    result["vertex_position"] = np.array(mesh_data["vertex_position"])
    view = mesh_data.get("_visualization_mesh")
    if view is not None:
        result["_visualization_mesh"] = view.copy()
        result["_visualization_mesh"]["vertex_position"] = np.array(view["vertex_position"])
    return result


def construct_mesh(
    case: FVMCase, configuration: FVMConfiguration, parallel: ParallelContext
) -> MeshData | None:
    """Build the mesh of a case on rank 0, or load it from its file; collective.

    A new mesh is stored in ``mesh/<name>_mesh.npz`` with a view for ParaView,
    and the log of the mesher in ``solution/mesher.log``.

    Returns
    -------
    MeshData or None
        The whole mesh; ``None`` on the other ranks of a partitioned run.
    """
    source = case.mesh
    if isinstance(source, str | Path):
        source = case.directory.resolve() / source
    log = case.solution_directory.resolve() / "mesher.log" if parallel.is_root else None
    mesh_data = None
    with (
        collective_phase(parallel.comm, "FVM mesh construction"),
        mesher_log_session(log, announce=parallel.is_root),
    ):
        if parallel.is_root:
            with mesh_stage("mesh construction") as construction:
                mesh_data, is_stored = build_or_load_mesh(source, cache_path=case.mesh_path)
                mesh_data = _with_own_points(mesh_data)
                construction.details(
                    cells=mesh_data.get("n_cells"),
                    faces=mesh_data.get("n_faces"),
                    points=len(mesh_data["vertex_position"]),
                )
            # The file is written before the checks, so that a refused mesh can be looked at.
            if not is_stored or not case.mesh_path.with_suffix(".vtu").is_file():
                save_mesh(mesh_data, case.mesh_path, configuration.output)
    return mesh_data if parallel.is_partitioned else parallel.bcast(mesh_data)


def distribute_mesh(
    parallel: ParallelContext, global_mesh: MeshData | None, configuration: FVMConfiguration
) -> tuple[MeshData, GeometryData, ParallelContext]:
    """Check the mesh on rank 0 and give every rank its cells; collective.

    Parameters
    ----------
    parallel : ParallelContext
        Ranks of the run.
    global_mesh : MeshData or None
        The whole mesh; only that of rank 0 is read.
    configuration : FVMConfiguration
        Configuration of the case.

    Returns
    -------
    tuple
        Mesh and geometry of this rank, and the context that holds the partition.

    Raises
    ------
    NotImplementedError
        If the case has periodic patches.
    """
    comm = parallel.comm
    if any(boundary.velocity_type == "cyclic" for boundary in configuration.boundaries):
        raise NotImplementedError("Cyclic patches are not supported on a partitioned mesh")
    global_geometry = summary = local = None
    with collective_phase(comm, "partitioned mesh preparation"):
        if parallel.is_root:
            assert global_mesh is not None
            validate_topology(global_mesh)
            global_geometry = geometry.compute_mesh_geometry(global_mesh)
            quality = validate_geometry(global_mesh, global_geometry)
            enforce_quality_thresholds(quality, configuration.mesh_quality)
            summary = mesh_counts(global_mesh), mesh_digest(global_mesh)
    with collective_phase(comm, "mesh partition distribution"):
        if parallel.is_root:
            local = _send_partitions(
                parallel, global_mesh, global_geometry, configuration.output.ghost_layers == 1
            )
        else:
            # After a failure rank 0 sends None and its error is raised here too.
            local = comm.recv(source=0, tag=_PARTITION_TAG)
    assert local is not None
    mesh_data, geo_data, partition = local
    counts, digest = parallel.bcast(summary)
    parallel = parallel.with_partition(partition)
    mesh_data["global_mesh_hash"] = digest
    mesh_data["_global_mesh_counts"] = counts
    mesh_data["_parallel_context"] = parallel
    return mesh_data, geo_data, parallel


def _send_partitions(
    parallel: ParallelContext,
    global_mesh: MeshData,
    global_geometry: GeometryData,
    has_visualization_ghosts: bool,
) -> _LocalMesh:
    """Send every other rank its part of the mesh and return the part of rank 0.

    The parts are built one after the other, so that rank 0 holds one of them
    beside the whole mesh. A failure is reported to the ranks still waiting.
    """
    waiting = list(range(1, parallel.size))

    def refuse(_error: BaseException) -> None:
        for rank in waiting:
            parallel.comm.send(None, dest=rank, tag=_PARTITION_TAG)

    def part(rank: int) -> _LocalMesh:
        return localize_mesh_and_geometry(
            global_mesh,
            global_geometry,
            rank,
            parallel.size,
            include_visualization_ghosts=has_visualization_ghosts,
        )

    with on_failure(refuse):
        while waiting:
            parallel.comm.send(part(waiting[0]), dest=waiting[0], tag=_PARTITION_TAG)
            del waiting[0]
        return part(0)
