"""Local work of MPI ranks that must fail on all of them together."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import time
from typing import Any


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
