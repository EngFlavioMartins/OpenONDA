"""MPI ranks of an FVM run."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np

from openonda.runtime import detected_world_size

if TYPE_CHECKING:
    from ..config.numerics import ComputeConfig
    from ..mesh.partition import CellPartition

_Value = TypeVar("_Value")


@dataclass(frozen=True)
class ParallelContext:
    """MPI ranks of a run, with global reductions and the halo exchange.

    On one rank every method returns its input without a message. On several
    ranks the methods are collective: all ranks call them in the same order.

    Attributes
    ----------
    mode : {"serial", "petsc_replicated", "petsc_partitioned"}
        Every rank of a replicated run holds the whole mesh; in a partitioned
        run a rank holds its own cells and a layer of halo cells.
    comm : mpi4py.MPI.Comm or None
        Communicator.
    mpi : module or None
        ``mpi4py.MPI``, for its reduction operators.
    rank, size : int
        Number of this rank and of all ranks.
    partition : CellPartition or None
        Cells of this rank in a partitioned run.
    """

    mode: str = "serial"
    comm: Any = None
    mpi: Any = None
    rank: int = 0
    size: int = 1
    partition: CellPartition | None = None

    @classmethod
    def create(
        cls, execution: ComputeConfig, *, comm: Any = None, mpi: Any = None
    ) -> ParallelContext:
        """Return the context of the ranks that the launcher started.

        Parameters
        ----------
        execution : ComputeConfig
            Execution settings of the case.
        comm, mpi : object, optional
            Communicator and ``mpi4py.MPI`` module; ``MPI.COMM_WORLD`` when omitted.

        Raises
        ------
        RuntimeError
            If the number of ranks differs from that of the launcher, or
            ``mpi4py`` or ``petsc4py`` is missing in a parallel mode.
        """
        mode = execution.parallel_mode
        launcher_size = detected_world_size()
        if mode == "serial":
            if launcher_size > 1:
                raise RuntimeError(
                    f"FVM serial mode was launched with {launcher_size} MPI ranks. "
                    "Set FVMCase.cores to the number of MPI ranks."
                )
            return cls()

        if comm is None or mpi is None:
            try:
                from mpi4py import MPI
            except ImportError as error:
                raise RuntimeError(
                    "Parallel FVM requires mpi4py. Install OpenONDA's 'parallel' "
                    "optional dependencies in an MPI/PETSc environment."
                ) from error
            mpi = MPI
            comm = MPI.COMM_WORLD

        size = int(comm.Get_size())
        rank = int(comm.Get_rank())
        if launcher_size > 1 and size != launcher_size:
            raise RuntimeError(
                f"mpi4py communicator size {size} disagrees with launcher size {launcher_size}"
            )
        try:
            from petsc4py import PETSc  # noqa: F401
        except ImportError as error:
            raise RuntimeError(
                "Parallel FVM requires petsc4py linked to PETSc. Install OpenONDA's "
                "'parallel' optional dependencies using the same MPI implementation."
            ) from error
        return cls(mode=mode, comm=comm, mpi=mpi, rank=rank, size=size)

    def with_partition(self, partition: CellPartition) -> ParallelContext:
        """Return this context with the cells of its rank.

        Raises
        ------
        RuntimeError
            If the run is not partitioned.
        ValueError
            If ``partition`` belongs to another rank or number of ranks.
        """
        if not self.is_partitioned:
            raise RuntimeError("Cell partitions are valid only in petsc_partitioned mode")
        if (partition.rank, partition.size) != (self.rank, self.size):
            raise ValueError("Partition rank/size does not match the communicator")
        return replace(self, partition=partition)

    @property
    def is_root(self) -> bool:
        """Whether this rank writes the files of the run."""
        return self.rank == 0

    @property
    def is_parallel(self) -> bool:
        """Whether the run has more than one rank."""
        return self.size > 1

    @property
    def is_partitioned(self) -> bool:
        """Whether each rank holds a part of the mesh."""
        return self.mode == "petsc_partitioned"

    @property
    def n_owned(self) -> int | None:
        """Number of cells this rank owns, ``None`` without a partition."""
        return None if self.partition is None else len(self.partition.owned_global_ids)

    def exchange_halo(self, values: np.ndarray) -> None:
        """Copy the values of the owned cells into the halo rows of the other ranks, in place.

        Parameters
        ----------
        values : numpy.ndarray
            Field with a row for each owned cell, then for each halo cell.
        """
        if self.is_partitioned:
            if self.partition is None:
                raise RuntimeError("Partitioned context has no cell partition")
            self.partition.exchange_halo(values, self.comm)

    def barrier(self) -> None:
        """Wait until all ranks have made this call."""
        if self.is_parallel:
            self.comm.Barrier()

    def bcast(self, value: _Value, root: int = 0) -> _Value:
        """Return the ``value`` of the rank ``root`` on every rank."""
        return self.comm.bcast(value, root=root) if self.is_parallel else value

    def global_sum(self, value: float) -> float:
        """Return the sum of ``value`` over the ranks."""
        return self.comm.allreduce(value, op=self.mpi.SUM) if self.is_parallel else value

    def global_max(self, value: float) -> float:
        """Return the largest ``value`` of the ranks."""
        return self.comm.allreduce(value, op=self.mpi.MAX) if self.is_parallel else value

    def global_min(self, value: float) -> float:
        """Return the smallest ``value`` of the ranks."""
        return self.comm.allreduce(value, op=self.mpi.MIN) if self.is_parallel else value

    def global_all(self, value: bool) -> bool:
        """Return whether ``value`` is true on every rank."""
        value = bool(value)
        return bool(self.comm.allreduce(value, op=self.mpi.LAND)) if self.is_parallel else value

    def root_view(
        self, values: np.ndarray | None, *, trailing_shape: tuple[int, ...] = ()
    ) -> np.ndarray:
        """Return ``values`` as ``float64`` on rank 0 and an array without rows elsewhere.

        ``trailing_shape`` is the shape of one row.
        """
        if self.is_root:
            return np.ascontiguousarray(values, dtype=np.float64)
        return np.empty((0, *trailing_shape), dtype=np.float64)
