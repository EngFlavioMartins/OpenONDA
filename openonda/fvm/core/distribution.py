"""Distribution of the mesh over the ranks of a partitioned run."""

from __future__ import annotations

from typing import TYPE_CHECKING

from openonda.core.cleanup import on_failure
from openonda.core.parallel import collective_phase

from ..io.mesh_storage import mesh_digest
from ..io.solver_io import mesh_counts
from ..mesh import geometry
from ..mesh.partition import localize_mesh_and_geometry
from ..mesh.validation import enforce_quality_thresholds, validate_geometry, validate_topology

if TYPE_CHECKING:
    from ..config.configuration import FVMConfiguration
    from ..mesh.data import GeometryData, MeshData
    from ..mesh.partition import CellPartition
    from ..mesh.validation import MeshQualityReport
    from .parallel import ParallelContext

_PARTITION_TAG = 9131

_LocalMesh = tuple["MeshData", "GeometryData", "CellPartition"]


def distribute_mesh(
    parallel: ParallelContext, global_mesh: MeshData, configuration: FVMConfiguration
) -> tuple[MeshData, GeometryData, MeshQualityReport, ParallelContext]:
    """Check the mesh on rank 0 and give every rank its cells; collective.

    Parameters
    ----------
    parallel : ParallelContext
        Ranks of the run.
    global_mesh : dict
        The whole mesh, read on rank 0 only.
    configuration : FVMConfiguration
        Configuration of the case.

    Returns
    -------
    tuple
        Mesh and geometry of this rank, the quality of the whole mesh, and the
        context that holds the partition.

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
            validate_topology(global_mesh)
            global_geometry = geometry.compute_mesh_geometry(global_mesh)
            quality = validate_geometry(global_mesh, global_geometry)
            enforce_quality_thresholds(quality, configuration.mesh_quality)
            summary = quality, mesh_counts(global_mesh), mesh_digest(global_mesh)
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
    quality, counts, digest = parallel.bcast(summary)
    parallel = parallel.with_partition(partition)
    mesh_data["global_mesh_hash"] = digest
    mesh_data["_global_mesh_counts"] = counts
    mesh_data["_parallel_context"] = parallel
    return mesh_data, geo_data, quality, parallel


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
