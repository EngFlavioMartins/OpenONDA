"""Dispatch of the FVM samplers at the output events of a run."""

from __future__ import annotations

from typing import TYPE_CHECKING

from openonda.core.output_events import OutputEvent
from openonda.core.parallel import collective_phase
from openonda.core.restart import output_has_time
from openonda.core.schedules import FinalOnly

if TYPE_CHECKING:
    from ..core.solver import FVMSolver
    from .base import FVMSampler


def _is_due(sampler: FVMSampler, solver: FVMSolver, event: OutputEvent) -> bool:
    """Return whether ``sampler`` writes the accepted state at ``event``."""
    if event is OutputEvent.initial:
        return sampler.initial
    if event is OutputEvent.final:
        return isinstance(sampler.schedule, FinalOnly)
    return sampler.is_due(solver.step, solver.time, solver.solved_time_step_size)


def execute_samplers(solver: FVMSolver, event: OutputEvent) -> None:
    """Write the samplers that are due at ``event``; collective.

    Each sampler is a phase of its own: it collects the values of the ranks before rank 0
    writes them, so an error of the writing is raised on all ranks before the next sampler
    collects.
    """
    samplers = [sampler for sampler in solver._samplers if _is_due(sampler, solver, event)]
    if not samplers:
        return
    parallel = solver.parallel
    directory = solver.samples_dir
    with collective_phase(parallel.comm, f"{event} sampler folder"):
        if parallel.is_root:
            directory.mkdir(parents=True, exist_ok=True)
    for sampler in samplers:
        if event is OutputEvent.final and solver._restart_loaded:
            # A run restored at its end time already holds the final sample.
            is_written = False
            with collective_phase(parallel.comm, f"{event} sample selection"):
                if parallel.is_root:
                    is_written = output_has_time(directory, sampler.name, solver.time)
            if parallel.bcast(is_written):
                continue
        with collective_phase(parallel.comm, f"{event} output of sampler {sampler.name}"):
            if parallel.is_root or parallel.is_partitioned:
                sampler.write(solver, directory)
