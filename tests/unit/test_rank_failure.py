"""Tests of what an MPI rank does when it fails and the other ranks may not have failed."""

import sys
import types

import pytest

from openonda import runtime
from openonda.core.parallel import abort_unless_all_ranks_failed
from openonda.core.status import RunStatus
from openonda.coupler import solver as coupled_solver
from openonda.fvm.core import solver as flow_solver


class _AbortError(Exception):
    """Raised in place of the end of the process."""


class _Request:
    def __init__(self, complete: bool) -> None:
        self._complete = complete

    def Test(self) -> bool:
        return self._complete


class _Communicator:
    """The calls that a failed rank makes; ``others_fail`` says whether the barrier completes."""

    def __init__(self, rank: int, size: int = 4, *, others_fail: bool) -> None:
        self.rank, self.size, self.others_fail = rank, size, others_fail
        self.barriers = 0

    def Get_rank(self) -> int:
        return self.rank

    def Get_size(self) -> int:
        return self.size

    def Ibarrier(self) -> _Request:
        self.barriers += 1
        return _Request(self.others_fail)

    def Abort(self, code: int) -> None:
        raise _AbortError(code)

    def Dup(self) -> "_Communicator":
        return _Communicator(self.rank, self.size, others_fail=self.others_fail)


def _error() -> ValueError:
    try:
        raise ValueError("cells of this rank are missing")
    except ValueError as error:
        return error


def test_serial_run_does_not_wait(capsys):
    abort_unless_all_ranks_failed(None, _error())
    abort_unless_all_ranks_failed(_Communicator(0, size=1, others_fail=False), _error())
    assert capsys.readouterr().err == ""


def test_ranks_that_all_fail_meet_and_stay_silent(capsys):
    comm = _Communicator(2, others_fail=True)
    abort_unless_all_ranks_failed(comm, _error())
    assert comm.barriers == 1
    assert capsys.readouterr().err == ""


def test_rank_that_fails_alone_writes_its_error_and_aborts(capsys):
    comm = _Communicator(2, others_fail=False)
    with pytest.raises(_AbortError):
        abort_unless_all_ranks_failed(comm, _error(), notice_seconds=0.0, rendezvous_seconds=0.1)
    written = capsys.readouterr().err
    assert written.count("ValueError: cells of this rank are missing") == 1
    assert "Rank 2 failed alone; aborting the MPI job" in written


def test_rank_that_reported_its_error_does_not_repeat_it(capsys):
    comm = _Communicator(0, others_fail=False)
    with pytest.raises(_AbortError):
        abort_unless_all_ranks_failed(
            comm, _error(), reported=True, notice_seconds=0.0, rendezvous_seconds=0.1
        )
    written = capsys.readouterr().err
    assert "ValueError" not in written
    assert "Rank 0 failed alone; aborting the MPI job" in written


def _configure(monkeypatch, rank: int, *, others_fail: bool) -> _Communicator:
    """Install the report of uncaught exceptions with ``rank`` of a pretend MPI world."""
    world = _Communicator(rank, others_fail=others_fail)
    mpi4py = types.ModuleType("mpi4py")
    mpi4py.MPI = types.SimpleNamespace(COMM_WORLD=world)
    monkeypatch.setitem(sys.modules, "mpi4py", mpi4py)
    monkeypatch.setattr(runtime, "_FAILURE_COMM", None)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    runtime._configure_mpi_exception_reporting()
    return world


def test_failures_meet_on_a_communicator_of_their_own(monkeypatch):
    assert runtime.failure_communicator() is None
    assert runtime.failure_communicator("solver communicator") == "solver communicator"
    world = _configure(monkeypatch, 1, others_fail=True)
    assert runtime.failure_communicator("solver communicator") is not world
    assert isinstance(runtime.failure_communicator(), _Communicator)


@pytest.mark.parametrize("rank", [0, 3])
def test_failure_on_all_ranks_is_printed_by_rank_zero_only(monkeypatch, capsys, rank):
    _configure(monkeypatch, rank, others_fail=True)
    error = _error()
    sys.excepthook(type(error), error, error.__traceback__)
    written = capsys.readouterr().err
    assert ("cells of this rank are missing" in written) == (rank == 0)


@pytest.mark.parametrize("rank", [0, 3])
def test_uncaught_failure_of_one_rank_ends_the_job(monkeypatch, capsys, rank):
    _configure(monkeypatch, rank, others_fail=False)
    for name in ("notice_seconds", "rendezvous_seconds"):
        monkeypatch.setitem(abort_unless_all_ranks_failed.__kwdefaults__, name, 0.0)
    error = _error()
    with pytest.raises(_AbortError):
        sys.excepthook(type(error), error, error.__traceback__)
    written = capsys.readouterr().err
    assert written.count("ValueError: cells of this rank are missing") == 1
    assert f"Rank {rank} failed alone; aborting the MPI job" in written


def test_failed_construction_waits_for_the_other_ranks_before_its_release(monkeypatch):
    calls = []
    comm = _Communicator(1, others_fail=True)
    monkeypatch.setattr(
        coupled_solver,
        "abort_unless_all_ranks_failed",
        lambda comm, error: calls.append(("wait", comm, error)),
    )
    resources = types.SimpleNamespace(__exit__=lambda *error: calls.append(("release", error[1])))
    solver = types.SimpleNamespace(comm=comm, is_root=False, _resources=resources)
    error = _error()
    coupled_solver.CoupledSolver._abort_construction(solver, error)
    assert calls == [("wait", comm, error), ("release", error)]


def _recorded_wait(monkeypatch, module) -> list:
    """Replace the wait for the other ranks in ``module`` by a record of its call."""
    calls: list = []
    monkeypatch.setattr(
        module,
        "abort_unless_all_ranks_failed",
        lambda comm, error: calls.append(("wait", comm, error)),
        raising=False,
    )
    return calls


def test_failed_flow_run_waits_for_the_other_ranks_before_its_closing_phases(monkeypatch):
    calls = _recorded_wait(monkeypatch, flow_solver)
    comm = _Communicator(1, others_fail=True)
    error = _error()

    def run_to_end(_start_from):
        raise error

    solver = types.SimpleNamespace(
        _run_started=False,
        _run_to_end=run_to_end,
        _in_collective_phase=lambda name, _action: calls.append(("phase", name)),
        parallel=types.SimpleNamespace(comm=comm),
        flush_output=None,
        io=None,
        close=None,
    )
    with pytest.raises(ValueError, match="cells of this rank are missing"):
        flow_solver.FVMSolver.run(solver, start_from=None)
    assert calls == [
        ("wait", comm, error),
        ("phase", "final output flush"),
        ("phase", "solver metadata"),
        ("phase", "solver close"),
    ]
    assert solver.run_status == RunStatus.failed


def test_flow_run_that_succeeds_does_not_wait(monkeypatch):
    calls = _recorded_wait(monkeypatch, flow_solver)
    solver = types.SimpleNamespace(
        _run_started=False,
        _run_to_end=lambda _start_from: None,
        _in_collective_phase=lambda name, _action: calls.append(("phase", name)),
        parallel=types.SimpleNamespace(comm=_Communicator(1, others_fail=False)),
        flush_output=None,
        io=None,
        close=None,
    )
    flow_solver.FVMSolver.run(solver, start_from=None)
    assert [call[0] for call in calls] == ["phase", "phase", "phase"]


def _open_flow_solver(calls: list, comm: _Communicator) -> types.SimpleNamespace:
    """Stand for a flow solver that a script advances itself and has not closed."""
    return types.SimpleNamespace(
        _closed=False,
        run_status=RunStatus.running,
        parallel=types.SimpleNamespace(comm=comm),
        io=types.SimpleNamespace(
            close=lambda: calls.append(("writers",)),
            run_metadata_written=False,
            write_run_metadata=lambda status: calls.append(("metadata phase", status)),
        ),
        algorithm=types.SimpleNamespace(close=lambda: calls.append(("linear solvers",))),
        logger=None,
        profiler=None,
    )


def test_failed_flow_solver_waits_for_the_other_ranks_before_its_metadata_phase(monkeypatch):
    calls = _recorded_wait(monkeypatch, flow_solver)
    monkeypatch.setattr(flow_solver.step_log, "close_log", lambda *_, **__: calls.append(("log",)))
    comm = _Communicator(1, others_fail=True)
    solver = _open_flow_solver(calls, comm)
    error = _error()
    flow_solver.FVMSolver.close(solver, failure=error)
    assert calls == [
        ("writers",),
        ("linear solvers",),
        ("wait", comm, error),
        ("metadata phase", RunStatus.failed),
        ("log",),
    ]


def test_flow_solver_that_closes_without_failure_does_not_wait(monkeypatch):
    calls = _recorded_wait(monkeypatch, flow_solver)
    monkeypatch.setattr(flow_solver.step_log, "close_log", lambda *_, **__: calls.append(("log",)))
    solver = _open_flow_solver(calls, _Communicator(1, others_fail=False))
    flow_solver.FVMSolver.close(solver)
    assert [call[0] for call in calls] == ["writers", "linear solvers", "metadata phase", "log"]


def test_failed_coupled_solver_waits_for_the_other_ranks_before_its_closing_steps(monkeypatch):
    calls = _recorded_wait(monkeypatch, coupled_solver)
    comm = _Communicator(1, others_fail=True)
    resources = types.SimpleNamespace(__exit__=lambda *error: calls.append(("release", error[1])))
    solver = types.SimpleNamespace(
        _closed=False,
        _started=True,
        _run_started=False,
        comm=comm,
        is_root=False,
        _resources=resources,
        write_run_metadata=lambda status: calls.append(("metadata phase", status)),
    )
    error = _error()
    coupled_solver.CoupledSolver.close(solver, failure=error)
    assert calls == [
        ("wait", comm, error),
        ("metadata phase", RunStatus.failed),
        ("release", error),
    ]
    assert solver._closed
