"""Output events that trigger samplers, visualization frames and backups."""

from enum import StrEnum

__all__ = ["OutputEvent"]


class OutputEvent(StrEnum):
    """Solver state at which scheduled output is written.

    Attributes
    ----------
    initial
        The initial state, before the first time step, written when
        ``RunPlan.initial_output`` (or a sampler's ``initial`` switch) is set.
    accepted_step
        The state after a time step, written when a schedule is due.
    final
        The last state of a completed run, written once.
    """

    initial = "initial"
    accepted_step = "accepted_step"
    final = "final"
