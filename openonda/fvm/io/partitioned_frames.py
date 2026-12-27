"""Visualization frames of a partitioned FVM run: one VTU piece per MPI rank."""

from __future__ import annotations

from collections.abc import Mapping
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from openonda.core.file_output import write_text_atomic
from openonda.core.parallel import collective_phase
from openonda.core.write_precision import cast_for_write

if TYPE_CHECKING:
    from ..config.output import Output
    from ..mesh.data import MeshData
    from ..mesh.partition import CellPartition
    from .vtk_exporter import VTKExporter

# Value of ``vtkGhostType`` for a cell that another piece holds as its own.
_DUPLICATE_CELL = 1


def _vtk_type(values: np.ndarray) -> str:
    """Return the name of a data type in VTK XML files."""
    names = {"f": "Float", "i": "Int", "u": "UInt"}
    if values.dtype.kind not in names:
        raise TypeError(f"VTK output does not support field dtype {values.dtype}")
    return f"{names[values.dtype.kind]}{values.dtype.itemsize * 8}"


def _data_array(name: str, values: np.ndarray) -> str:
    """Return the ``PDataArray`` line that declares a cell field of the pieces."""
    n_components = 1 if values.ndim == 1 else values.shape[1]
    return (
        f'      <PDataArray type="{_vtk_type(values)}" Name="{escape(name)}" '
        f'NumberOfComponents="{n_components}"/>'
    )


def _collection_text(
    pieces: list[str], fields: Mapping[str, np.ndarray], n_ghost_layers: int
) -> str:
    """Return the ``.pvtu`` file that joins ``pieces``, which hold the same ``fields``."""
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="PUnstructuredGrid" version="0.1" byte_order="LittleEndian">',
        f'  <PUnstructuredGrid GhostLevel="{n_ghost_layers}">',
        "    <PCellData>",
        *(_data_array(name, values) for name, values in fields.items()),
        "    </PCellData>",
    ]
    if n_ghost_layers:
        lines += [
            "    <PPointData>",
            '      <PDataArray type="Int64" Name="global_point_id" NumberOfComponents="1"/>',
            "    </PPointData>",
        ]
    lines += [
        "    <PPoints>",
        '      <PDataArray type="Float64" NumberOfComponents="3"/>',
        "    </PPoints>",
        *(f'    <Piece Source="{escape(piece, quote=True)}"/>' for piece in pieces),
        "  </PUnstructuredGrid>",
        "</VTKFile>",
    ]
    return "\n".join(lines) + "\n"


def write_partition_vtu(
    directory: str | Path,
    stem: str,
    mesh_data: MeshData,
    partition: CellPartition,
    fields: Mapping[str, np.ndarray],
    comm: Any,
    *,
    output: Output,
    exporter: VTKExporter,
) -> Path:
    """Write one frame of all ranks and return its ``.pvtu`` file; collective.

    With a ghost layer each piece also holds the cells next to its own ones,
    marked in ``vtkGhostType``, so that point values interpolated by ParaView
    are smooth across the partitions.

    Parameters
    ----------
    directory, stem : str or pathlib.Path, str
        Folder and base name of the files.
    mesh_data : dict
        Local mesh with its ``_visualization_mesh``.
    partition : CellPartition
        Cells of this rank.
    fields : mapping
        Cell fields of the owned cells followed by the halo cells.
    comm : mpi4py.MPI.Comm
        Communicator of the run.
    output : Output
        Precision and number of ghost layers.
    exporter : VTKExporter
        Exporter built on the ``_visualization_mesh``.
    """
    directory = Path(directory)
    pieces = [f"{stem}-rank-{rank:05d}.vtu" for rank in range(partition.size)]
    n_owned, n_local = len(partition.owned_global_ids), len(partition.local_global_ids)
    has_ghosts = output.ghost_layers == 1
    n_cells = n_local if has_ghosts else n_owned
    with collective_phase(comm, "partition visualization fields"):
        directory.mkdir(parents=True, exist_ok=True)
        for name, values in fields.items():
            if len(values) != n_local or values.ndim > 2:
                raise ValueError(f"Field {name!r} does not match the local partition")
    if has_ghosts:
        fields = {name: np.array(values, order="C") for name, values in fields.items()}
        for values in fields.values():
            partition.exchange_halo(values, comm)
    with collective_phase(comm, "partition visualization piece"):
        piece_fields = {
            name: cast_for_write(values[:n_cells], output.precision)
            for name, values in fields.items()
        }
        point_fields = {}
        if has_ghosts:
            ghost_type = np.zeros(n_local, dtype=np.uint8)
            ghost_type[n_owned:] = _DUPLICATE_CELL
            piece_fields["vtkGhostType"] = ghost_type
            point_fields["global_point_id"] = np.asarray(
                mesh_data["_visualization_mesh"]["global_point_ids"], dtype=np.int64
            )
        piece_fields["global_cell_id"] = np.asarray(
            partition.local_global_ids[:n_cells], dtype=np.int64
        )
        exporter.export(
            str(directory / pieces[partition.rank]), piece_fields, point_fields=point_fields
        )

    collection = directory / f"{stem}.pvtu"
    with collective_phase(comm, "partition visualization collection"):
        if partition.rank == 0:
            write_text_atomic(
                collection, _collection_text(pieces, piece_fields, output.ghost_layers)
            )
    return collection
