"""Division of a mesh over MPI ranks and exchange of the values in halo cells.

Every rank owns a contiguous range of cells. Its local mesh holds them first and
then the halo cells: the cells of other ranks across an interior face. Local
faces are the interior faces of owned cells followed by their boundary faces.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .data import HEXAHEDRON_CODE, BoundaryPatchData, GeometryData, MeshData
from .subset import extract_cells, select_faces
from .topology import unpaired_boundary_cells

if TYPE_CHECKING:
    from mpi4py import MPI

_HALO_TAG = 9107
_CELL_DESCRIPTIONS = ("cell_type_code", "cell_sizes", "cell_levels", "boundary_layer_index")
_CELL_GEOMETRY = ("cell_centre", "cell_volume")


def cell_partition_offsets(n_cells: int, n_ranks: int) -> np.ndarray:
    """Return the first cell of each rank, and the number of cells, for ranges of equal length.

    The first ranks own one cell more when the cells do not divide evenly.
    """
    if n_cells < 1 or n_ranks < 1:
        raise ValueError("n_cells and n_ranks must be positive")
    counts = np.full(n_ranks, n_cells // n_ranks, dtype=np.int64)
    counts[: n_cells % n_ranks] += 1
    return np.concatenate(([0], np.cumsum(counts)))


@dataclass(frozen=True)
class HaloExchange:
    """The cells whose values two neighbouring ranks exchange.

    Both ranks list them in the order of their global numbers.

    Attributes
    ----------
    rank : int
        The other rank.
    sent : numpy.ndarray
        Local indices of the owned cells that are halo cells of the other rank.
    received : numpy.ndarray
        Local indices of the halo cells that the other rank owns.
    """

    rank: int
    sent: np.ndarray
    received: np.ndarray


@dataclass(frozen=True)
class CellPartition:
    """The cells and faces of one rank and its exchanges with other ranks.

    Attributes
    ----------
    rank, size : int
        This rank and the number of ranks.
    n_global_cells : int
        Number of cells of the whole mesh.
    n_owned : int
        Number of cells this rank owns.
    local_global_ids : numpy.ndarray
        Cells of the whole mesh in local order: the owned cells, then the halo cells.
    local_face_global_ids : numpy.ndarray
        Faces of the whole mesh in local order.
    exchanges : tuple of HaloExchange
        One exchange for each neighbouring rank.
    """

    rank: int
    size: int
    n_global_cells: int
    n_owned: int
    local_global_ids: np.ndarray
    local_face_global_ids: np.ndarray
    exchanges: tuple[HaloExchange, ...]

    @property
    def owned_global_ids(self) -> np.ndarray:
        """Cells of the whole mesh that this rank owns, in ascending order."""
        return self.local_global_ids[: self.n_owned]

    @classmethod
    def from_mesh_data(cls, mesh_data: MeshData, rank: int, size: int) -> CellPartition:
        """Return the partition of one rank from the whole mesh, without communication.

        Parameters
        ----------
        mesh_data : MeshData
            The whole mesh.
        rank : int
            Rank to describe, from 0.
        size : int
            Number of ranks.

        Raises
        ------
        ValueError
            If ``rank`` is not one of ``size`` ranks.
        OverflowError
            If the mesh has more cells or faces than 32-bit integers can number.
        """
        if not 0 <= rank < size:
            raise ValueError(f"rank {rank} outside communicator size {size}")
        n_cells, n_faces = mesh_data["n_cells"], mesh_data["n_faces"]
        limit = np.iinfo(np.int32).max
        if max(n_cells, n_faces) > limit:
            raise OverflowError(
                "Partitioned FVM topology exceeds 32-bit global indexing: "
                f"cells={n_cells}, faces={n_faces}, limit={limit}"
            )
        offsets = cell_partition_offsets(n_cells, size)
        first, last = offsets[rank], offsets[rank + 1]
        owners = np.asarray(mesh_data["owners"], dtype=np.int32)
        neighbours = np.asarray(mesh_data["neighbours"], dtype=np.int32)
        owner_is_owned = (owners >= first) & (owners < last)
        neighbour_is_owned = (neighbours >= first) & (neighbours < last)
        is_local = owner_is_owned.copy()
        is_local[: len(neighbours)] |= neighbour_is_owned

        # Faces between an owned cell and a cell of another rank.
        cut = np.flatnonzero(owner_is_owned[: len(neighbours)] != neighbour_is_owned)
        is_owner = owner_is_owned[cut]
        inside = np.where(is_owner, owners[cut], neighbours[cut])
        outside = np.where(is_owner, neighbours[cut], owners[cut])
        halo = np.unique(outside)
        outside_rank = np.searchsorted(offsets[1:], outside, side="right")
        exchanges = tuple(
            HaloExchange(
                int(other),
                sent=np.unique(inside[outside_rank == other]) - first,
                received=np.searchsorted(halo, np.unique(outside[outside_rank == other]))
                + (last - first),
            )
            for other in np.unique(outside_rank)
        )
        return cls(
            rank=rank,
            size=size,
            n_global_cells=n_cells,
            n_owned=int(last - first),
            local_global_ids=np.concatenate((np.arange(first, last, dtype=np.int32), halo)),
            local_face_global_ids=np.flatnonzero(is_local).astype(np.int32),
            exchanges=exchanges,
        )

    def exchange_halo(self, values: np.ndarray, comm: MPI.Comm) -> None:
        """Copy the values of the halo cells from the ranks that own them, in place; collective.

        Parameters
        ----------
        values : numpy.ndarray
            Contiguous array of numbers with one row per local cell.
        comm : mpi4py.MPI.Comm
            Communicator of the run.
        """
        if len(values) != len(self.local_global_ids):
            raise ValueError("Halo exchange needs one row per local cell")
        if values.dtype.kind not in "biufc" or not values.flags.c_contiguous:
            raise TypeError("Halo exchange needs a C-contiguous array of numbers")
        received = [
            np.empty((len(exchange.received), *values.shape[1:]), dtype=values.dtype)
            for exchange in self.exchanges
        ]
        # The buffers stay referenced until all messages have arrived.
        sent = [values[exchange.sent] for exchange in self.exchanges]
        requests = [
            comm.Irecv(buffer, source=exchange.rank, tag=_HALO_TAG)
            for exchange, buffer in zip(self.exchanges, received, strict=True)
        ]
        requests += [
            comm.Isend(buffer, dest=exchange.rank, tag=_HALO_TAG)
            for exchange, buffer in zip(self.exchanges, sent, strict=True)
        ]
        for request in requests:
            request.Wait()
        for exchange, buffer in zip(self.exchanges, received, strict=True):
            values[exchange.received] = buffer


def _visualization_mesh(mesh_data: MeshData, cells: np.ndarray) -> MeshData:
    """Return the mesh of ``cells`` for output files, with all faces of each cell.

    The local mesh of a rank lacks the faces of its halo cells that no owned
    cell shares.
    """
    corners, types = mesh_data.get("cell_vertex_indices"), mesh_data.get("cell_type_code")
    if (
        corners is not None
        and types is not None
        and np.shape(corners) == (mesh_data["n_cells"], 8)
        and np.all(np.asarray(types)[cells] == HEXAHEDRON_CODE)
    ):
        # Hexahedra are written from their corners, so they need no faces.
        points, compact = np.unique(corners[cells], return_inverse=True)
        return {
            "vertex_position": np.asarray(mesh_data["vertex_position"])[points],
            "faces": np.empty((0, 4), dtype=np.int32),
            "owners": np.empty(0, dtype=np.int32),
            "neighbours": np.empty(0, dtype=np.int32),
            "boundary": [],
            "n_cells": len(cells),
            "n_faces": 0,
            "n_interior_faces": 0,
            "cell_vertex_indices": compact.reshape(-1, 8).astype(np.int32),
            "cell_type_code": np.asarray(types)[cells],
            "global_point_ids": points,
        }
    mesh, mesh["global_point_ids"] = extract_cells(mesh_data, cells)
    return mesh


def _local_patches(
    patches: list[BoundaryPatchData], face_ids: np.ndarray
) -> list[BoundaryPatchData]:
    """Return the patches that have faces on this rank, with their local face ranges."""
    result = []
    for patch in patches:
        first = patch["start_face"]
        start, stop = np.searchsorted(face_ids, (first, first + patch["n_faces"]))
        if start < stop:
            local = deepcopy(patch)
            local["start_face"], local["n_faces"] = int(start), int(stop - start)
            result.append(local)
    return result


def localize_mesh_and_geometry(
    mesh_data: MeshData,
    geo_data: GeometryData,
    rank: int,
    size: int,
    *,
    include_visualization_ghosts: bool = True,
) -> tuple[MeshData, GeometryData, CellPartition]:
    """Return the mesh and geometry of the owned and halo cells of one rank.

    Parameters
    ----------
    mesh_data, geo_data : MeshData, GeometryData
        The whole mesh and its geometry.
    rank, size : int
        Rank to extract and number of ranks.
    include_visualization_ghosts : bool, default=True
        Whether the mesh for output files also holds the halo cells.
    """
    partition = CellPartition.from_mesh_data(mesh_data, rank, size)
    cells, face_ids = partition.local_global_ids, partition.local_face_global_ids
    n_interior = int(np.searchsorted(face_ids, mesh_data["n_interior_faces"]))
    local_cell = np.full(mesh_data["n_cells"], -1, dtype=np.int32)
    local_cell[cells] = np.arange(len(cells))
    # A halo cell keeps all its corners, also those on none of the local faces.
    corners = mesh_data.get("cell_vertex_indices")
    faces, points, local_point = select_faces(
        mesh_data["faces"],
        face_ids,
        len(mesh_data["vertex_position"]),
        None if corners is None else corners[cells],
    )
    ranges = {
        patch["name"]: (patch["start_face"], patch["n_faces"]) for patch in mesh_data["boundary"]
    }
    local_mesh: MeshData = {
        "vertex_position": np.asarray(mesh_data["vertex_position"])[points],
        "faces": faces,
        "owners": local_cell[np.asarray(mesh_data["owners"])[face_ids]],
        "neighbours": local_cell[np.asarray(mesh_data["neighbours"])[face_ids[:n_interior]]],
        "n_cells": len(cells),
        "n_faces": len(face_ids),
        "n_interior_faces": n_interior,
        "boundary": _local_patches(mesh_data["boundary"], face_ids),
        "boundary_neighbour_cell": unpaired_boundary_cells(len(face_ids)),
        "global_cell_id": cells,
        "global_face_id": face_ids,
        "global_boundary_names": tuple(ranges),
        "global_boundary_ranges": ranges,
        "partition": partition,
        "_n_owned": partition.n_owned,
        "_visualization_mesh": _visualization_mesh(
            mesh_data, cells if include_visualization_ghosts else partition.owned_global_ids
        ),
    }
    if corners is not None:
        local_mesh["cell_vertex_indices"] = local_point[corners[cells]]
    for name in _CELL_DESCRIPTIONS:
        if name in mesh_data:
            local_mesh[name] = np.asarray(mesh_data[name])[cells]
    local_geo: GeometryData = {
        name: values[cells if name in _CELL_GEOMETRY else face_ids]
        for name, values in geo_data.items()
    }
    return local_mesh, local_geo, partition
