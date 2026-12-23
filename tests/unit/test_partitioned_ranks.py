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
import re
import sys
import threading
import types

import numpy as np
import pytest
import pyvista as pv
from scipy import sparse
from scipy.sparse.linalg import spsolve

from openonda import fvm
from openonda.core.errors import NonFiniteSolutionError
from openonda.fvm.core.global_rows import GlobalRows
from openonda.fvm.mesh.partition import CellPartition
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

    def scatter(self, values, root=0):
        return self.bcast(values, root)[self.rank]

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


def _outlet_and_cells(snapshot) -> tuple[np.ndarray, np.ndarray]:
    """Return the velocity of all cells and the outlet pressure of an analysis snapshot."""
    return snapshot.velocity, snapshot.boundaries["zmax"].kinematic_pressure


def test_partitioned_backup_continues_the_run(tmp_path, run_on_ranks):
    case = replace(_case(tmp_path / "first", fvm.BoundaryConfig.slip), cores=3)

    def first():
        with fvm.FVMSolver(case) as solver:
            solver.advance()
            for _ in range(3):
                solver.save_backup(tmp_path / "backup")
            solver.advance()
            return solver.evaluate(_outlet_and_cells)

    def second():
        with fvm.FVMSolver(replace(case, directory=tmp_path / "second")) as solver:
            solver.load_backup(tmp_path / "backup")
            solver.advance()
            return solver.evaluate(_outlet_and_cells)

    expected, found = run_on_ranks(3, first), run_on_ranks(3, second)
    for (velocity, pressure), (velocity_again, pressure_again) in zip(expected, found, strict=True):
        np.testing.assert_array_equal(velocity, velocity_again)
        np.testing.assert_array_equal(pressure, pressure_again)
    # The current backup and the one before it stay on disk.
    assert len(list((tmp_path / "backup").glob("rank-*.npz"))) == 6


def test_damaged_rank_file_stops_every_rank(tmp_path, run_on_ranks):
    case = replace(_case(tmp_path, fvm.BoundaryConfig.slip), cores=2)

    def save():
        with fvm.FVMSolver(case) as solver:
            solver.save_backup(tmp_path / "backup")

    def load():
        with fvm.FVMSolver(case) as solver:
            with pytest.raises(Exception, match="rank-00001"):
                solver.load_backup(tmp_path / "backup")
            return solver.step

    run_on_ranks(2, save)
    next((tmp_path / "backup").glob("rank-00001-*.npz")).unlink()
    assert run_on_ranks(2, load) == [0, 0]


@pytest.mark.parametrize("ghost_layers", [0, 1])
def test_frame_index_declares_the_fields_of_its_pieces(tmp_path, run_on_ranks, ghost_layers):
    case = replace(
        _case(tmp_path, fvm.BoundaryConfig.slip),
        cores=2,
        output=fvm.Output(schedule=fvm.EverySteps(1), ghost_layers=ghost_layers),
    )

    def write():
        with fvm.FVMSolver(case) as solver:
            solver.advance()
            return solver.parallel.n_owned

    n_cells = sum(run_on_ranks(2, write))
    frame = tmp_path / "solution" / "fvm" / "fvm_000001.pvtu"
    declared = re.findall(r'type="(\w+)" Name="(\w+)"', frame.read_text())
    assert ("Float32", "velocity") in declared
    n_shown = 0
    for rank in range(2):
        piece = pv.read(frame.with_name(f"fvm_000001-rank-{rank:05d}.vtu"))
        for vtk_type, name in declared:
            data = piece.point_data if name == "global_point_id" else piece.cell_data
            assert data[name].dtype == np.dtype(vtk_type.lower())
        ghost = piece.cell_data["vtkGhostType"] if ghost_layers else np.zeros(piece.n_cells)
        n_shown += np.count_nonzero(ghost == 0)
    assert n_shown == n_cells


def test_field_error_on_one_rank_stops_every_rank(tmp_path, run_on_ranks):
    case = replace(_case(tmp_path, fvm.BoundaryConfig.slip), cores=2)

    def advance():
        with fvm.FVMSolver(case) as solver:
            solve = solver.algorithm.step

            def step(velocity, pressure, *args, **kwargs):
                result = solve(velocity, pressure, *args, **kwargs)
                if solver.parallel.rank == 1:
                    pressure[0] = np.nan
                return result

            solver.algorithm.step = step
            with pytest.raises(NonFiniteSolutionError):
                solver.advance()
            return solver.step

    assert run_on_ranks(2, advance) == [0, 0]


def _exchange(case: fvm.FVMCase) -> tuple:
    """Set the outlet of a duct and return what rank 0 gathers, with the field revision."""
    with fvm.FVMSolver(case) as solver:
        n_faces = len(solver.gather_boundary_face_area("zmax"))
        velocity = np.arange(3.0 * n_faces).reshape(-1, 3) if solver.parallel.is_root else None
        solver.set_dirichlet_velocity_boundary_condition(velocity, "zmax")
        gathered = (
            solver.gather_boundary_face_velocity("zmax"),
            solver.gather_boundary_face_centre_coordinates("ymin"),
            solver.gather_cell_centre_coordinates(),
            solver.gather_velocity_gradient_field(),
            # The wall triangles have no particular order.
            np.unique(solver.gather_wall_surface_triangles().round(12), axis=0),
        )
        return gathered, solver._state_revision


def test_boundary_exchange_with_rank_0_equals_the_serial_one(tmp_path, run_on_ranks):
    case = _case(tmp_path, fvm.BoundaryConfig.wall)
    expected, _ = _exchange(case)
    parts = run_on_ranks(3, lambda: _exchange(replace(case, cores=3)))
    for field, serial in zip(parts[0][0], expected, strict=True):
        np.testing.assert_allclose(field, serial, atol=1e-13)
    assert all(len(field) == 0 for gathered, _ in parts[1:] for field in gathered)
    # Ranks without faces of the outlet renew their derived fields as well.
    assert len({revision for _, revision in parts}) == 1


def test_wrong_boundary_values_and_patches_stop_every_rank(tmp_path, run_on_ranks):
    case = replace(_case(tmp_path, fvm.BoundaryConfig.slip), cores=2)

    def errors():
        messages = []
        with fvm.FVMSolver(case) as solver:
            for patch, rows in (("zmax", 1), ("hull", 9)):
                try:
                    solver.set_dirichlet_velocity_boundary_condition(np.zeros((rows, 3)), patch)
                except (ValueError, KeyError) as error:
                    messages.append(str(error))
        return messages

    for shape, patch in run_on_ranks(2, errors):
        assert "finite with shape (9, 3)" in shape
        assert "no boundary patch 'hull'" in patch


def test_rows_of_ranks_are_collected_in_global_order(run_on_ranks):
    def exchange():
        comm = sys.modules["mpi4py"].MPI.COMM_WORLD
        # The last rank has no row.
        ids = [np.array([7, 2]), np.array([3, 9, 1]), np.empty(0, dtype=np.int64)]
        rows = GlobalRows(comm, ids[comm.Get_rank()])
        gathered = rows.gather(10.0 * ids[comm.Get_rank()])
        return rows.count, gathered, rows.scatter(gathered if comm.Get_rank() == 0 else None)

    parts = run_on_ranks(3, exchange)
    assert [count for count, _, _ in parts] == [5, 0, 0]
    np.testing.assert_array_equal(parts[0][1], [10.0, 20.0, 30.0, 70.0, 90.0])
    assert [list(scattered) for _, _, scattered in parts] == [[70.0, 20.0], [30.0, 90.0, 10.0], []]


def _moving_box(directory, direction) -> fvm.FVMCase:
    """Return a box between empty planes that moves along ``direction``.

    With three ranks, the middle one holds no face of the empty planes.
    """
    boundary = fvm.BoundaryConfig
    across, along = np.linspace(0.0, 1.0, 5), np.linspace(0.0, 1.0, 13)
    walls = [boundary.wall(name) for name in ("inlet", "outlet", "ymin", "ymax")]
    return fvm.FVMCase(
        name="moving_box",
        directory=directory,
        mesh=box_mesh_3d(across, across, along),
        boundaries=(*walls, boundary.empty("zmin"), boundary.empty("zmax")),
        mesh_motion=fvm.MeshMotion(fvm.TranslatingMotion(velocity=direction)),
        numerics=fvm.Numerics(
            time_step_size=0.02,
            transport=fvm.TransportConfig(density=1.0, kinematic_viscosity=0.01),
        ),
        run=fvm.RunPlan(end_time=1.0, initial_output=False, final_output=False),
        backup=fvm.Backup(write_at_end=False),
        logging=fvm.LoggingConfig(console=False),
        cores=3,
    )


def test_motion_out_of_the_empty_planes_stops_every_rank(tmp_path, run_on_ranks):
    def start(case):
        try:
            with fvm.FVMSolver(case) as solver:
                solver.advance()
        except (RuntimeError, ValueError) as error:
            return str(error)
        return None

    messages = run_on_ranks(3, lambda: start(_moving_box(tmp_path, (0.0, 0.0, 0.1))))
    assert all(message and "empty patches" in message for message in messages), messages


@pytest.mark.parametrize("n_ranks", [1, 2, 5])
def test_partition_covers_every_cell_and_exchanges_the_halo(run_on_ranks, n_ranks):
    mesh = box_mesh_3d(*[np.linspace(0.0, 1.0, 5)] * 3)

    def exchange():
        comm = sys.modules["mpi4py"].MPI.COMM_WORLD
        part = CellPartition.from_mesh_data(mesh, comm.Get_rank(), comm.Get_size())
        values = np.full((len(part.local_global_ids), 2), -1.0)
        values[: part.n_owned] = part.owned_global_ids[:, np.newaxis] * [1.0, 10.0]
        part.exchange_halo(values, comm)
        return part.owned_global_ids, part.local_global_ids, values

    parts = run_on_ranks(n_ranks, exchange)
    owned = np.concatenate([part[0] for part in parts])
    np.testing.assert_array_equal(owned, np.arange(mesh["n_cells"]))
    for _, local, values in parts:
        np.testing.assert_array_equal(values, local[:, np.newaxis] * [1.0, 10.0])


def test_partition_rejects_a_rank_and_arrays_that_do_not_fit():
    mesh = box_mesh_3d(*[np.linspace(0.0, 1.0, 3)] * 3)
    with pytest.raises(ValueError, match="outside communicator size"):
        CellPartition.from_mesh_data(mesh, 2, 2)
    part = CellPartition.from_mesh_data(mesh, 0, 2)
    with pytest.raises(ValueError, match="one row per local cell"):
        part.exchange_halo(np.zeros(part.n_owned), None)
    with pytest.raises(TypeError, match="C-contiguous"):
        part.exchange_halo(np.zeros((3, len(part.local_global_ids))).T, None)
