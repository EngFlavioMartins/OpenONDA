"""Choice of the FVM time-step size from the Courant number and the next event."""

from __future__ import annotations

from collections.abc import Iterable
import math

from openonda.core.clock import time_tolerance
from openonda.core.schedules import Schedule

from ..config.numerics import MaximumCourantTimeStep

# Largest growth of the step size from one step to the next, and the part of the
# distance to the target Courant number that one step may close.
_MAXIMUM_GROWTH_FACTOR = 1.2
_GROWTH_DAMPING = 0.1

# Largest ratio between consecutive accepted steps. Variable-step BDF2 is
# zero-stable below 1 + sqrt(2).
MAXIMUM_STEP_RATIO = 2.0

# Relative excess over a whole number of steps that is round-off: the distance to
# an event is a difference of absolute times.
_ALIGNMENT_TOLERANCE = 1.0e-10


def maximum_courant_time_step_size(
    current_time_step_size: float,
    current_maximum_courant_number: float,
    control: MaximumCourantTimeStep,
) -> float:
    """Return the step size that brings the maximum Courant number to its target.

    The Courant number is proportional to the step size for a given flow. The
    step is reduced at once, but grows by at most the factor
    ``min(1 + 0.1 * target / current, 1.2)``.

    Parameters
    ----------
    current_time_step_size : float
        Step size in s at which the Courant number was measured.
    current_maximum_courant_number : float
        Largest Courant number of a cell; zero for a fluid at rest.
    control : MaximumCourantTimeStep
        Target Courant number and largest step size.

    Raises
    ------
    ValueError
        If the step size is not positive or the Courant number is negative or
        not finite.
    """
    if not math.isfinite(current_time_step_size) or current_time_step_size <= 0.0:
        raise ValueError("current_time_step_size must be finite and positive")
    if not math.isfinite(current_maximum_courant_number) or current_maximum_courant_number < 0.0:
        raise ValueError("current_maximum_courant_number must be finite and non-negative")
    factor = _MAXIMUM_GROWTH_FACTOR
    if current_maximum_courant_number > 0.0:
        target_factor = control.maximum / current_maximum_courant_number
        factor = min(target_factor, 1.0 + _GROWTH_DAMPING * target_factor, factor)
    selected = current_time_step_size * factor
    if control.maximum_time_step_size is not None:
        selected = min(selected, control.maximum_time_step_size)
    if selected <= 0.0:
        raise FloatingPointError("The Courant number asks for a time step of zero")
    return selected


def event_aligned_time_step_size(maximum_time_step_size: float, time_until_event: float) -> float:
    """Return the largest step size that reaches an event in a whole number of equal steps.

    Shortening only the last step would make it arbitrarily small, which
    disturbs the pressure and forces many growing steps afterwards.

    Parameters
    ----------
    maximum_time_step_size : float
        Largest step size in s. The result may exceed it by a relative 1e-10.
    time_until_event : float
        Time to the next sample, frame, backup or end of the run in s.
    """
    if not math.isfinite(maximum_time_step_size) or maximum_time_step_size <= 0.0:
        raise ValueError("maximum_time_step_size must be finite and positive")
    if not math.isfinite(time_until_event) or time_until_event <= 0.0:
        raise ValueError("time_until_event must be finite and positive")
    quotient = time_until_event / maximum_time_step_size
    if not math.isfinite(quotient):
        return maximum_time_step_size
    return time_until_event / max(1, math.ceil(quotient * (1.0 - _ALIGNMENT_TOLERANCE)))


def next_event_time(schedules: Iterable[Schedule], time: float, end_time: float) -> float | None:
    """Return the time in s of the first event after ``time``, ``None`` without one.

    The end of the run or of the interval of a driver, ``end_time``, is an event
    unless it has been reached.
    """
    times = [end_time] if end_time - time > time_tolerance(end_time) else []
    times += [
        float(event) for item in schedules if (event := item.next_time_after(time)) is not None
    ]
    return min(times, key=lambda event: event - time, default=None)


def step_to_event(
    maximum_time_step_size: float, time: float, event_time: float | None, *, is_adaptive: bool
) -> tuple[float, float | None]:
    """Return the size in s of the next step, and the event if the step reaches it.

    An adaptive step is one of the equal steps to the event; a fixed one is
    shortened only when it would pass the event. The step that reaches an event
    ends at its time itself, so that output times keep their decimal values.
    """
    if event_time is None:
        return maximum_time_step_size, None
    distance = event_time - time
    if is_adaptive:
        size = event_aligned_time_step_size(maximum_time_step_size, distance)
    else:
        size = min(maximum_time_step_size, distance)
    return size, event_time if size >= distance - time_tolerance(event_time) else None
