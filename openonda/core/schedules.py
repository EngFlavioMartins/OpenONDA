"""Schedules of samples, visualization frames, backups and log lines.

A schedule selects states of a run. It is never due at step 0, since the initial state has
its own output event. Schedules are immutable and keep no history.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import math
from numbers import Real

from .clock import time_tolerance

__all__ = [
    "EverySteps",
    "EveryTime",
    "FinalOnly",
    "Schedule",
]


@dataclass(frozen=True, slots=True)
class EverySteps:
    """Select every n-th step.

    Parameters
    ----------
    interval : int
        Number of steps between two selected ones, at least one.
    first_step : int or None, default=None
        First step that can be selected.
    start_time : float or None, default=None
        Time in s before which no step is selected.
    """

    interval: int
    first_step: int | None = None
    start_time: float | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.interval, bool)
            or not isinstance(self.interval, int)
            or self.interval < 1
        ):
            raise ValueError("EverySteps.interval must be a positive integer")
        if self.first_step is not None and (
            isinstance(self.first_step, bool)
            or not isinstance(self.first_step, int)
            or self.first_step < 1
        ):
            raise ValueError("EverySteps.first_step must be a positive integer")
        if self.start_time is not None:
            if isinstance(self.start_time, bool) or not isinstance(self.start_time, Real):
                raise TypeError("EverySteps.start_time must be a real number or None")
            if not math.isfinite(self.start_time) or self.start_time < 0.0:
                raise ValueError("EverySteps.start_time must be finite and non-negative")
            object.__setattr__(self, "start_time", float(self.start_time))

    def next_time_after(self, time: float) -> float | None:
        """Return ``None``: the step size does not depend on this schedule."""
        return None

    def describe(self) -> str:
        """Return the schedule in words, for the log."""
        return f"every {self.interval} accepted step(s)"

    def to_dict(self) -> dict[str, object]:
        """Return the schedule as JSON values, for the metadata and the restart check."""
        return {
            "type": "EverySteps",
            "interval": self.interval,
            "first_step": self.first_step,
            "start_time": self.start_time,
        }

    def is_due(self, step: int, time: float, time_step_size: float) -> bool:
        """Return whether the state after ``step`` at ``time`` in s is selected."""
        return (
            step > 0
            and step % self.interval == 0
            and (self.first_step is None or step >= self.first_step)
            and (self.start_time is None or time + time_tolerance(time) >= self.start_time)
        )


@dataclass(frozen=True, slots=True)
class EveryTime:
    """Select the first state at or after each multiple of a time interval.

    Fields are not interpolated in time. Step 0 is never selected, also when ``start_time``
    is a multiple of ``interval``.

    Parameters
    ----------
    interval : float
        Interval in s, positive.
    start_time : float, default=0.0
        Time in s from which the intervals are counted.
    """

    interval: float
    start_time: float = 0.0

    def __post_init__(self) -> None:
        for name in ("interval", "start_time"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"EveryTime.{name} must be a real number")
            if not math.isfinite(value) or value < 0.0 or (name == "interval" and value == 0.0):
                raise ValueError(
                    f"EveryTime.{name} must be finite and "
                    + ("positive" if name == "interval" else "non-negative")
                )
            object.__setattr__(self, name, float(value))

    def next_time_after(self, time: float) -> float:
        """Return the next time of the schedule after ``time``, in s.

        Solvers with adaptive time steps shorten a step to end there.
        """
        epsilon = time_tolerance(time)
        if time + epsilon < self.start_time:
            return self.start_time
        bucket = math.floor((time - self.start_time + epsilon) / self.interval)
        return self._cadence_time(bucket + 1)

    def _cadence_time(self, index: int) -> float:
        """Return ``start_time + index * interval``, rounded once from exact decimals.

        An interval of 0.1 s so gives 0.3 rather than 0.30000000000000004.
        """
        start = Decimal(repr(self.start_time))
        return float(start + index * Decimal(repr(self.interval)))

    def describe(self) -> str:
        """Return the schedule in words, for the log."""
        return f"every {self.interval:g} s"

    def to_dict(self) -> dict[str, object]:
        """Return the schedule as JSON values, for the metadata and the restart check."""
        return {"type": "EveryTime", "interval": self.interval, "start_time": self.start_time}

    def is_due(self, step: int, time: float, time_step_size: float) -> bool:
        """Return whether the step of this size that ended at ``time`` in s is selected."""
        epsilon = time_tolerance(time)
        if step <= 0 or time + epsilon < self.start_time:
            return False
        previous_time = time - time_step_size
        current_bucket = int((time - self.start_time + epsilon) // self.interval)
        previous_bucket = int((previous_time - self.start_time + epsilon) // self.interval)
        return current_bucket >= 0 and current_bucket > previous_bucket


@dataclass(frozen=True, slots=True)
class FinalOnly:
    """Select the last state of a run only.

    :meth:`is_due` is always false, since the solver writes the last state as an output event
    of its own.
    """

    def next_time_after(self, time: float) -> None:
        """Return ``None``: the step size does not depend on this schedule."""
        return None

    def describe(self) -> str:
        """Return the schedule in words, for the log."""
        return "final state only"

    def to_dict(self) -> dict[str, object]:
        """Return the schedule as JSON values, for the metadata and the restart check."""
        return {"type": "FinalOnly"}

    def is_due(self, step: int, time: float, time_step_size: float) -> bool:
        """Return ``False``: the solver writes the last state by itself."""
        return False


Schedule = EverySteps | EveryTime | FinalOnly
"""Any of the three schedules."""
