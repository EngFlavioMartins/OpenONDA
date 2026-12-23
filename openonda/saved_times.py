"""Match the saved times of different runs or samplers, without interpolation.

Two times are equal within ``max(1e-12 s, 1e-10 * max(|a|, |b|))``, which covers the
round-off of accumulated time steps and nothing more. ``core.clock.time_tolerance``
is tighter, because it compares times of one run.
"""

from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass
import math

CLOCK_RTOL = 1.0e-10
CLOCK_ATOL = 1.0e-12


def same_saved_time(left: float, right: float) -> bool:
    """Whether two saved times in s are equal within the clock round-off."""
    return math.isclose(left, right, rel_tol=CLOCK_RTOL, abs_tol=CLOCK_ATOL)


def _validated_times(values: Iterable[float]) -> tuple[float, ...]:
    """Return the times of one series, which must increase by more than the tolerance."""
    times = tuple(float(value) for value in values)
    if any(not math.isfinite(value) or value < 0 for value in times):
        raise ValueError("Saved times must be finite and not negative")
    for left, right in zip(times, times[1:], strict=False):
        if right <= left or same_saved_time(left, right):
            raise ValueError("Saved times must increase by more than the clock tolerance")
    return times


@dataclass(frozen=True)
class SavedTimeMatch:
    """Times that several series share.

    Parameters
    ----------
    times : tuple of float
        Common times in s, as written in the first series.
    indices : tuple of tuple of int
        For each series, the index of every common time.
    """

    times: tuple[float, ...]
    indices: tuple[tuple[int, ...], ...]


def _index_of(times: tuple[float, ...], time: float) -> int | None:
    """Return the index of ``time`` in an increasing series, or None if it is absent."""
    after = bisect_left(times, time)
    found = [
        index
        for index in (after - 1, after)
        if 0 <= index < len(times) and same_saved_time(time, times[index])
    ]
    if len(found) > 1:
        raise ValueError(f"Two saved states match t={time:g}")
    return found[0] if found else None


def match_saved_times(*series: Iterable[float]) -> SavedTimeMatch:
    """Find the times that every series contains.

    Parameters
    ----------
    *series : iterable of float
        Increasing times in s, one series per run or sampler.

    Returns
    -------
    SavedTimeMatch
        The common times and their indices in each series.

    Raises
    ------
    ValueError
        If a series is not increasing, or one saved state matches two times.
    """
    clocks = tuple(_validated_times(values) for values in series)
    if not clocks:
        return SavedTimeMatch((), ())
    common: list[float] = []
    rows: list[tuple[int, ...]] = []
    for first, time in enumerate(clocks[0]):
        row = (first, *(_index_of(other, time) for other in clocks[1:]))
        if None in row:
            continue
        if rows and any(index == last for index, last in zip(row, rows[-1], strict=True)):
            raise ValueError(f"One saved state matches two times near t={time:g}")
        common.append(time)
        rows.append(row)
    columns = tuple(zip(*rows, strict=True)) if rows else ((),) * len(clocks)
    return SavedTimeMatch(tuple(common), columns)
