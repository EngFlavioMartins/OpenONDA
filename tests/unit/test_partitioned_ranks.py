"""Partitioned FVM steps on ranks that are threads of this process.

A communicator with the mpi4py calls of the solver replaces MPI, and a direct
solve of the gathered system replaces PETSc. Partitioning, halo exchange and
global decisions are those of the solver.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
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

from openonda import fvm
from openonda.fvm.mesher import box_mesh_3d
from openonda.fvm.solve import petsc_partitioned

TIMEOUT = 60.0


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
        self.mail: dict[tuple, queue.Queue] = defaultdict(queue.Queue)


class _Communicator:
    """The calls of ``mpi4py.MPI.Comm`` that the solver uses; messages are copied."""

    def __init__(self, world: _World, rank: int) -> None:
        self.world, self.rank = world, rank

    def Get_rank(self) -> int:
        return self.rank

    def Get_size(self) -> int:
        return self.world.size

    def Barrier(self) -> None:
        self.world.barrier.wait(TIMEOUT)

    def Ibarrier(self) -> _Request:
        self.Barrier()
        return _Request()

    def allgather(self, value):
        self.world.slots[self.rank] = pickle.dumps(value)
        self.Barrier()
        values = [pickle.loads(slot) for slot in self.world.slots]
        self.Barrier()
        return values

    def gather(self, value, root=0):
        values = self.allgather(value)
        return values if self.rank == root else None

    def bcast(self, value, root=0):
        return self.allgather(value)[root]

    def allreduce(self, value, op):
        return reduce(op, self.allgather(value))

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


def _gathered_solve(self, system, *, method, **_):
    """Solve the global system of all ranks directly, in place of PETSc."""
    parts = self.context.comm.allgather((system.data, system.indices, system.indptr, system.rhs))
    blocks = [
        sparse.csr_matrix((data, columns, rows), shape=(len(rhs), system.global_size))
        for data, columns, rows, rhs in parts
    ]
    solution = spsolve(sparse.vstack(blocks).tocsc(), np.concatenate([part[3] for part in parts]))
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

    mpi = types.SimpleNamespace(
        COMM_WORLD=CurrentCommunicator(),
        SUM=lambda a, b: a + b,
        MAX=max,
        MIN=min,
        LAND=lambda a, b: a and b,
    )
    monkeypatch.setitem(sys.modules, "mpi4py", types.SimpleNamespace(MPI=mpi))
    monkeypatch.setitem(sys.modules, "petsc4py", types.SimpleNamespace(PETSc=None))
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


def _case(directory, side) -> fvm.FVMCase:
    """Return a duct along z with the ``side`` condition on its four sides.

    Consecutive cells fill the cross-section first, so a middle partition holds
    faces of the sides only.
    """
    boundary = fvm.BoundaryConfig
    across = np.linspace(0.0, 1.0, 4)
    return fvm.FVMCase(
        name="duct",
        directory=directory,
        mesh=box_mesh_3d(across, across, np.linspace(0.0, 4.0, 25)),
        boundaries=(
            *(side(name) for name in ("inlet", "outlet", "ymin", "ymax")),
            boundary.inlet("zmin", (0.0, 0.0, 1.0)),
            boundary.outlet("zmax"),
        ),
        numerics=fvm.Numerics(
            time_step_size=0.02,
            transport=fvm.TransportConfig(density=1.0, kinematic_viscosity=0.01),
        ),
        run=fvm.RunPlan(end_time=1.0, initial_output=False, final_output=False),
        backup=fvm.Backup(write_at_end=False),
        logging=fvm.LoggingConfig(console=False),
    )


def _advance(case: fvm.FVMCase) -> dict[str, np.ndarray]:
    """Advance an uneven flow three steps; return cell velocity and face flux by global index."""
    with fvm.FVMSolver(case) as solver:
        mesh = solver.mesh_data
        z = solver.geo_data["cell_centre"][: mesh["n_cells"], 2]
        velocity = np.zeros((len(z), 3))
        velocity[:, 2] = 1.0 + 0.3 * np.sin(4.0 * z)
        solver.set_initial_velocity(velocity)
        for _ in range(3):
            solver.advance()
        return {
            "cells": np.array(mesh.get("global_cell_id", np.arange(mesh["n_cells"]))),
            "faces": np.array(mesh.get("global_face_id", np.arange(mesh["n_faces"]))),
            "velocity": np.array(solver.velocity[: mesh["n_cells"]]),
            "face_flux": np.array(solver.volumetric_face_flux),
        }


@pytest.mark.parametrize("side", [fvm.BoundaryConfig.empty, fvm.BoundaryConfig.slip])
@pytest.mark.parametrize("n_ranks", [2, 3])
def test_partitioned_step_equals_the_serial_step(tmp_path, run_on_ranks, side, n_ranks):
    case = _case(tmp_path, side)
    linear = fvm.LinearSolverConfig(linear_solver="spsolve", pressure_solver="spsolve")
    serial = _advance(replace(case, numerics=replace(case.numerics, linear=linear)))
    # Owned and halo cells, and both copies of a face between two ranks, agree.
    for part in run_on_ranks(n_ranks, lambda: _advance(replace(case, cores=n_ranks))):
        expected = serial["velocity"][part["cells"]]
        np.testing.assert_allclose(part["velocity"], expected, atol=1e-11)
        expected = serial["face_flux"][part["faces"]]
        np.testing.assert_allclose(part["face_flux"], expected, atol=1e-11)
