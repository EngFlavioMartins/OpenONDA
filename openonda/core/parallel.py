"""Local work of MPI ranks that must fail on all of them together."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import sys
import time
import traceback
from typing import Any

FAILURE_NOTICE_SECONDS = 5.0
"""Time in s after which a failed rank that still waits alone writes its error."""

FAILURE_RENDEZVOUS_SECONDS = 300.0
"""Longest time in s that a failed rank waits for the others to fail before the job is aborted.
It covers the longest local work of a rank between two collective phases."""


def _wait_completion(request: Any) -> BaseException | None:
    """Wait for a non-blocking barrier and return the interruption that came meanwhile, if any.

    The first tests follow each other at once; then the rank sleeps 50 microseconds between
    two tests, rising to a millisecond, so that a waiting rank leaves its core free. An
    interruption is kept until the barrier completes, so every rank reaches the exchange of the
    errors. Errors of MPI itself are raised: nothing can restore the order of the collective
    calls after them.
    """
    failure = None
    delay = 5e-5
    tests = 0
    while True:
        try:
            if request.Test():
                return failure
            tests += 1
            if tests < 8:
                continue
            try:
                time.sleep(delay)
            except BaseException as error:
                if failure is None:
                    failure = error
            delay = min(2 * delay, 1e-3)
        except (KeyboardInterrupt, SystemExit) as error:
            if failure is None:
                failure = error


@contextmanager
def collective_phase(comm: Any, description: str) -> Iterator[None]:
    """Run local work on every rank and raise on all of them if it fails on one.

    All ranks enter the same phases in the same order. A block must not hold a collective call
    after work that can fail, since a rank that fails leaves the others waiting there; that work
    takes a phase of its own. The ranks exchange the text of the errors, because not every
    exception can be sent. A run on one rank makes no MPI call.

    Parameters
    ----------
    comm : mpi4py.MPI.Comm or None
        Communicator of the solver, ``None`` for a serial run.
    description : str
        Name of the work in the error message of the other ranks.

    Raises
    ------
    RuntimeError
        If the block failed on another rank. A rank whose own block failed raises that error.
    """
    failure = None
    try:
        yield
    except BaseException as error:
        failure = error
    if comm is not None and comm.Get_size() > 1:
        interruption = _wait_completion(comm.Ibarrier())
        if failure is None:
            failure = interruption
        summary = None if failure is None else f"{type(failure).__name__}: {failure}"
        summaries = comm.allgather(summary)
        first = next(((rank, value) for rank, value in enumerate(summaries) if value), None)
        if first is not None and failure is None:
            rank, message = first
            raise RuntimeError(f"{description} failed on rank {rank}: {message}")
    if failure is not None:
        raise failure


def abort_unless_all_ranks_failed(
    comm: Any,
    error: BaseException,
    *,
    reported: bool = False,
    notice_seconds: float = FAILURE_NOTICE_SECONDS,
    rendezvous_seconds: float = FAILURE_RENDEZVOUS_SECONDS,
) -> None:
    """Wait for the failure of the other ranks and abort the MPI job if they do not fail.

    A failure inside a collective phase reaches all ranks, which then meet here. A failure
    outside one leaves the other ranks in an exchange that never completes, and the job would
    wait there until its time limit. A rank that still waits alone after ``notice_seconds``
    writes its traceback to the standard error stream, and after ``rendezvous_seconds`` it
    aborts the job.

    Parameters
    ----------
    comm : mpi4py.MPI.Comm or None
        Communicator on which the failed ranks meet, ``None`` for a serial run.
    error : BaseException
        Failure of this rank.
    reported : bool, default=False
        Whether this rank has already written the traceback of ``error``.
    notice_seconds : float, default=FAILURE_NOTICE_SECONDS
        Time in s after which a rank that still waits alone writes its traceback.
    rendezvous_seconds : float, default=FAILURE_RENDEZVOUS_SECONDS
        Longest wait in s for the other ranks.
    """
    if comm is None or comm.Get_size() < 2:
        return
    rank = comm.Get_rank()
    request = comm.Ibarrier()
    start = time.monotonic()
    while not request.Test():
        waited = time.monotonic() - start
        if waited > notice_seconds and not reported:
            sys.stderr.write(
                f"Rank {rank} failed and waits for the other ranks, which have not failed:\n"
                + "".join(traceback.format_exception(error))
            )
            sys.stderr.flush()
            reported = True
        if waited > rendezvous_seconds:
            sys.stderr.write(f"Rank {rank} failed alone; aborting the MPI job\n")
            sys.stderr.flush()
            comm.Abort(1)
        time.sleep(0.05)
