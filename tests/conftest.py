"""Shared fixtures: runs on several MPI ranks that threads of one process play.

A communicator with the mpi4py calls of the solvers replaces MPI, and a direct
solve of the gathered system replaces PETSc. Partitioning, halo exchange and
global decisions are those of the solvers.
"""

from __future__ import annotations

from collections import defaultdict
from functools import reduce
import pickle
import queue
import sys
import threading
import types

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import spsolve

from openonda import runtime
from openonda.fvm.solve import petsc_partitioned

# Longest time in s that a rank waits for the others, which may compile kernels meanwhile
TIMEOUT = 300.0


class _Request:
    """Handle of a non-blocking call; receiving happens in :meth:`Wait`."""

    def __init__(self, wait=lambda: None) -> None:
        self.Wait = wait

    def Test(self) -> bool:
        return True


class _World:
    """Memory shared by the threads."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.barrier = threading.Barrier(size)
        self.slots: list[bytes] = [b""] * size
        self.mismatch: str | None = None
        self.mail: dict[tuple, queue.Queue] = defaultdict(queue.Queue)


class _Communicator:
    """The calls of ``mpi4py.MPI.Comm`` that the solver uses; messages are copied."""

    def __init__(self, world: _World, rank: int) -> None:
        self.world, self.rank = world, rank

    def Get_rank(self) -> int:
        return self.rank

    def Get_size(self) -> int:
        return self.world.size

    def _meet(self, call: str, value=None) -> list:
        """Return the values of all ranks, which must be in the same call.

        MPI would wait for ever where the calls differ; here that and every later call fail.
        """
        if self.world.mismatch is None:
            self.world.slots[self.rank] = pickle.dumps((call, value))
            self.world.barrier.wait(TIMEOUT)
            calls, values = zip(*map(pickle.loads, self.world.slots), strict=True)
            self.world.barrier.wait(TIMEOUT)
            if len(set(calls)) == 1:
                return list(values)
            self.world.mismatch = f"The ranks wait for each other in different calls: {calls}"
        raise AssertionError(self.world.mismatch)

    def Barrier(self) -> None:
        self._meet("Barrier")

    def Ibarrier(self) -> _Request:
        self._meet("Ibarrier")
        return _Request()

    def allgather(self, value):
        return self._meet("allgather", value)

    def gather(self, value, root=0):
        values = self._meet("gather", value)
        return values if self.rank == root else None

    def bcast(self, value, root=0):
        return self._meet("bcast", value)[root]

    def scatter(self, values, root=0):
        return self._meet("scatter", values)[root][self.rank]

    def allreduce(self, value, op):
        return reduce(op, self._meet("allreduce", value))

    def send(self, value, dest, tag=0) -> None:
        self.world.mail[self.rank, dest, tag].put(pickle.dumps(value))

    def recv(self, source, tag=0):
        return pickle.loads(self.world.mail[source, self.rank, tag].get(timeout=TIMEOUT))

    def Isend(self, values, dest, tag=0) -> _Request:
        self.send(values, dest, tag)
        return _Request()

    def Irecv(self, values, source, tag=0) -> _Request:
        def wait() -> None:
            values[...] = self.recv(source, tag)

        return _Request(wait)


def _gathered_solve(self, system, *, method, constant_nullspace, **_):
    """Solve the global system of all ranks directly, in place of PETSc.

    With ``constant_nullspace`` the matrix is singular, so the first unknown is set to zero;
    the solver then subtracts the mean.
    """
    parts = self.context.comm.allgather((system.data, system.indices, system.indptr, system.rhs))
    blocks = [
        sparse.csr_matrix((data, columns, rows), shape=(len(rhs), system.global_size))
        for data, columns, rows, rhs in parts
    ]
    matrix = sparse.vstack(blocks).tocsc()
    rhs = np.concatenate([part[3] for part in parts])
    solution = np.zeros(system.global_size)
    if constant_nullspace:
        solution[1:] = spsolve(matrix[1:, 1:], rhs[1:] - rhs.mean())
    else:
        solution[:] = spsolve(matrix, rhs)
    result = petsc_partitioned.LinearSolveResult(
        backend="petsc-partitioned",
        method=method,
        preconditioner=None,
        nullspace=None,
        converged=True,
        reason="direct",
        iterations=1,
        initial_residual=1.0,
        final_residual=0.0,
        setup_seconds=0.0,
        solve_seconds=0.0,
    )
    return solution[system.row_start : system.row_end], result


@pytest.fixture
def run_on_ranks(monkeypatch):
    """Return a function that runs ``function()`` on every rank and lists the results."""
    local = threading.local()

    class CurrentCommunicator:
        def __getattr__(self, name):
            return getattr(local.communicator, name)

        def Dup(self):
            # The pretend ranks meet after a failure in the world of their other calls.
            return self

    mpi = types.SimpleNamespace(
        COMM_WORLD=CurrentCommunicator(),
        SUM=lambda a, b: a + b,
        MAX=max,
        MIN=min,
        LAND=lambda a, b: a and b,
    )
    monkeypatch.setitem(sys.modules, "mpi4py", types.SimpleNamespace(MPI=mpi))
    monkeypatch.setitem(sys.modules, "petsc4py", types.SimpleNamespace(PETSc=None))
    # Each test starts without a failure communicator and leaves the hook as it finds it.
    monkeypatch.setattr(runtime, "_FAILURE_COMM", None)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(petsc_partitioned.PartitionedLinearWorkspace, "solve", _gathered_solve)

    def run(size: int, function) -> list:
        monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", str(size))
        world = _World(size)
        results, errors = [None] * size, []

        def target(rank: int) -> None:
            local.communicator = _Communicator(world, rank)
            try:
                results[rank] = function()
            except Exception as error:
                errors.append(error)
                world.barrier.abort()

        threads = [threading.Thread(target=target, args=(rank,)) for rank in range(size)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            causes = [e for e in errors if not isinstance(e, threading.BrokenBarrierError)]
            raise (causes or errors)[0]
        return results

    return run
