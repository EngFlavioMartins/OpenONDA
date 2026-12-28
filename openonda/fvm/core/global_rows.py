"""Collection of the rows of a partitioned field on rank 0, and their distribution."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from mpi4py import MPI


class GlobalRows:
    """The rows of some fields of a partitioned run in the order of the whole mesh.

    The rows are its cells or the faces of one patch. Every row belongs to
    exactly one rank. All methods are collective.

    Parameters
    ----------
    comm : mpi4py.MPI.Comm
        Communicator of the run.
    global_ids : numpy.ndarray
        Numbers of the rows of this rank in the whole mesh.

    Attributes
    ----------
    count : int
        Number of rows of all ranks; zero on the other ranks than rank 0.
    """

    def __init__(self, comm: MPI.Comm, global_ids: np.ndarray) -> None:
        self._comm = comm
        ids_of_ranks = comm.gather(np.asarray(global_ids, dtype=np.int64), root=0)
        self._is_root = ids_of_ranks is not None
        ids = np.sort(np.concatenate(ids_of_ranks)) if self._is_root else np.empty(0)
        self.count = len(ids)
        self._places = [np.searchsorted(ids, numbers) for numbers in ids_of_ranks or ()]

    def gather(self, values: np.ndarray) -> np.ndarray:
        """Return the rows of all ranks as ``float64`` on rank 0, and no row elsewhere."""
        values = np.ascontiguousarray(values, dtype=np.float64)
        rows_of_ranks = self._comm.gather(values, root=0)
        result = np.empty((self.count, *values.shape[1:]))
        for places, rows in zip(self._places, rows_of_ranks or (), strict=True):
            result[places] = rows
        return result

    def scatter(self, values: np.ndarray | None) -> np.ndarray:
        """Return the rows of this rank from the rows of all ranks that rank 0 holds."""
        rows_of_ranks = [values[places] for places in self._places] if self._is_root else None
        return self._comm.scatter(rows_of_ranks, root=0)
