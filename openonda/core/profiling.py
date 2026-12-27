"""Wall-clock time and memory of the solver steps and their named sections.

A :class:`Stopwatch` measures a time that a log or a record reports whether or not profiling
is enabled. A :class:`Profiler` times named sections of a time step. Kernels run on a GPU
while the program goes on, so a profiler with a ``synchronize`` function (for example
``taichi.sync``) waits for the device before and after each section. A disabled profiler
measures the time of whole steps only, without device synchronization, MPI communication or
file output.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
import errno
import logging
import os
from pathlib import Path
import resource
import sys
import time as clock
from typing import TYPE_CHECKING, Any

from . import log_style
from .file_output import append_jsonl
from .parallel import collective_phase

if TYPE_CHECKING:
    from openonda.fvm.core.parallel import ParallelContext

__all__ = [
    "Profiler",
    "Stopwatch",
]

_LOGGER = logging.getLogger("openonda")
_DISABLED_SECTION = nullcontext()
_UNTIMED = "untimed"


def peak_resident_memory_bytes() -> int:
    """Return the largest resident memory of this process so far, in bytes."""
    try:
        maximum = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (OSError, ValueError):
        return 0
    # Linux reports KiB, macOS bytes.
    return maximum if sys.platform == "darwin" else maximum * 1024


def resident_memory_bytes() -> int:
    """Return the current resident memory of this process, in bytes.

    Without ``/proc`` (macOS) the peak resident memory is returned.
    """
    try:
        with open("/proc/self/statm", encoding="ascii") as stream:
            resident_pages = int(stream.read().split()[1])
        return resident_pages * int(os.sysconf("SC_PAGE_SIZE"))
    except (OSError, ValueError, IndexError):
        return peak_resident_memory_bytes()


def _statistics(values: Iterable[float]) -> dict[str, float]:
    """Return the minimum, mean and maximum over the ranks."""
    samples = [float(value) for value in values]
    if not samples:
        return {"min": 0.0, "mean": 0.0, "max": 0.0}
    return {"min": min(samples), "mean": sum(samples) / len(samples), "max": max(samples)}


def _step_record(ranks: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the record of one step from the measurements of every rank."""
    step = _statistics(rank["step_seconds"] for rank in ranks)

    def statistics(group: str, name: str) -> dict[str, float]:
        return _statistics(rank[group].get(name, 0.0) for rank in ranks)

    seconds = {
        name: statistics("sections", name) for name in {n for r in ranks for n in r["sections"]}
    }
    sections: dict[str, dict[str, Any]] = {
        name: {
            "seconds": seconds[name],
            "calls": statistics("calls", name),
            "fraction_of_step": seconds[name]["max"] / step["max"] if step["max"] > 0.0 else 0.0,
        }
        for name in sorted(seconds, key=lambda name: (-seconds[name]["max"], name))
    }
    sections[_UNTIMED] = {
        "seconds": _statistics(
            max(0.0, rank["step_seconds"] - sum(rank["sections"].values())) for rank in ranks
        )
    }
    memory: dict[str, Any] = {
        name: statistics("memory", name) for name in sorted(ranks[0]["memory"])
    }
    memory["total_resident_end_bytes"] = float(
        sum(rank["memory"]["resident_end_bytes"] for rank in ranks)
    )
    return {
        "n_ranks": len(ranks),
        "step_seconds": step,
        "sections": sections,
        "details": {
            name: statistics("details", name)
            for name in sorted({name for rank in ranks for name in rank["details"]})
        },
        "memory": memory,
    }


class Stopwatch:
    """Wall-clock time since construction, or since the last lap.

    The time is measured with :func:`time.perf_counter`, whether or not any
    profiler is enabled. :meth:`stop` freezes :attr:`seconds`.
    """

    def __init__(self) -> None:
        self._start = clock.perf_counter()
        self._stop: float | None = None

    @property
    def seconds(self) -> float:
        """Seconds since construction or the last lap; frozen after :meth:`stop`."""
        end = clock.perf_counter() if self._stop is None else self._stop
        return end - self._start

    def lap(self) -> float:
        """Return :attr:`seconds` and restart the count from now."""
        now = clock.perf_counter()
        seconds = now - self._start
        self._start = now
        return seconds

    def stop(self) -> float:
        """Freeze :attr:`seconds` at the current time and return it."""
        self._stop = clock.perf_counter()
        return self.seconds


class Profiler:
    """Accumulate the wall-clock time of named solver sections.

    Parameters
    ----------
    enabled : bool
        Time sections. When false, :meth:`section` returns a no-op context
        and only the whole-step wall-clock time is measured.
    synchronize : callable or None, default=None
        Zero-argument function that waits for the compute device, called
        before and after every timed section and step when enabled.
    parallel : ParallelContext or None, default=None
        MPI ranks. When given and parallel, each step's section times and
        memory are gathered to rank 0.
    output_path : str or pathlib.Path or None, default=None
        JSON-lines file to which rank 0 appends one record per step when
        enabled, for example ``solution/performance.jsonl``.

    Notes
    -----
    Timed sections contain no MPI communication; the only collective call is
    the gather in :meth:`end_step`, which every rank must call when enabled.
    Sections may be nested; nested times are counted in both sections.
    """

    def __init__(
        self,
        *,
        enabled: bool,
        synchronize: Callable[[], None] | None = None,
        parallel: ParallelContext | None = None,
        output_path: str | Path | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self._synchronize = synchronize
        self._parallel = parallel
        self.output_path = None if output_path is None else Path(output_path)
        self._output_stopped = False
        self._step_metadata: dict[str, float | int] = {}
        self._step_start: float | None = None
        self._step_sections: dict[str, float] = {}
        self._step_calls: dict[str, int] = {}
        self._memory_start = 0
        self._memory_max = 0
        self._total_sections: dict[str, float] = {}
        self._total_calls: dict[str, int] = {}
        self.step_seconds = 0.0
        self.total_seconds = 0.0
        self.n_steps = 0

    @property
    def step_sections(self) -> dict[str, float]:
        """Section times of the current or last step, in s."""
        return dict(self._step_sections)

    def _wait_for_device(self) -> None:
        """Wait until the kernels started so far have finished."""
        if self._synchronize is not None:
            self._synchronize()

    @contextmanager
    def _timed_section(self, name: str) -> Iterator[None]:
        """Time the block and record it under ``name``."""
        self._wait_for_device()
        start = clock.perf_counter()
        try:
            yield
        finally:
            self._wait_for_device()
            self.record(name, clock.perf_counter() - start)

    def section(self, name: str) -> AbstractContextManager[None]:
        """Time a named section of the current step.

        Parameters
        ----------
        name : str
            Section name, for example ``"pressure solve"``.

        Returns
        -------
        contextlib.AbstractContextManager
            Context that records the elapsed wall-clock time on exit; a
            shared no-op context when the profiler is disabled.
        """
        if not self.enabled:
            return _DISABLED_SECTION
        return self._timed_section(name)

    def record(self, name: str, seconds: float) -> None:
        """Add an externally measured section time in s to the current step."""
        if not self.enabled:
            return
        self._step_sections[name] = self._step_sections.get(name, 0.0) + float(seconds)
        self._step_calls[name] = self._step_calls.get(name, 0) + 1
        self._total_sections[name] = self._total_sections.get(name, 0.0) + float(seconds)
        self._total_calls[name] = self._total_calls.get(name, 0) + 1
        if self._step_start is not None:
            self._memory_max = max(self._memory_max, resident_memory_bytes())

    def begin_step(self, step: int, time: float, time_step_size: float) -> None:
        """Start timing a time step.

        Parameters
        ----------
        step : int
            Index of the step being computed.
        time : float
            Solution time at the start of the step, in s.
        time_step_size : float
            Size of the step, in s.
        """
        self._step_metadata = {
            "step": int(step),
            "time": float(time),
            "time_step_size": float(time_step_size),
        }
        self._step_sections.clear()
        self._step_calls.clear()
        if self.enabled:
            self._wait_for_device()
            self._memory_start = resident_memory_bytes()
            self._memory_max = self._memory_start
        self._step_start = clock.perf_counter()

    def end_step(self, *, details: Mapping[str, float] | None = None) -> dict[str, Any] | None:
        """Finish timing the step and write its performance record.

        When enabled and parallel, every rank must call this method.

        Parameters
        ----------
        details : mapping of str to float or None, default=None
            Additional per-rank numbers of the step, for example linear
            solver iterations, reported as minimum, mean and maximum over the
            ranks.

        Returns
        -------
        dict or None
            On rank 0 of an enabled profiler, the step record: step, time,
            time-step size, number of ranks and the minimum, mean and maximum
            over the ranks of the step time, of each section time, of the
            details and of the resident memory. ``None`` otherwise.

        Raises
        ------
        RuntimeError
            If no step was started with :meth:`begin_step`.
        """
        if self._step_start is None:
            raise RuntimeError("end_step called without begin_step")
        if self.enabled:
            self._wait_for_device()
        self.step_seconds = clock.perf_counter() - self._step_start
        self._step_start = None
        self.total_seconds += self.step_seconds
        self.n_steps += 1
        if not self.enabled:
            return None

        memory_end = resident_memory_bytes()
        local = {
            "step_seconds": self.step_seconds,
            "sections": dict(self._step_sections),
            "calls": dict(self._step_calls),
            "details": {name: float(value) for name, value in (details or {}).items()},
            "memory": {
                "resident_start_bytes": self._memory_start,
                "resident_end_bytes": memory_end,
                "resident_max_bytes": max(self._memory_max, memory_end),
                "peak_resident_bytes": peak_resident_memory_bytes(),
            },
        }
        parallel = self._parallel
        comm = parallel.comm if parallel is not None and parallel.is_parallel else None
        ranks = [local] if comm is None else comm.gather(local, root=0)
        with collective_phase(comm, "performance record"):
            # Only rank 0 holds the values of all ranks.
            if ranks is None:
                return None
            record = {**self._step_metadata, **_step_record(ranks)}
            if self.output_path is not None and not self._output_stopped:
                self._append_record(record)
        return record

    def _append_record(self, record: dict[str, Any]) -> None:
        """Append a step to the performance journal; a full disk ends the journal, not the run."""
        try:
            append_jsonl(self.output_path, record)
        except OSError as error:
            if error.errno != errno.ENOSPC:
                raise
            self._output_stopped = True
            _LOGGER.warning(f"Performance output stopped, the disk is full: {self.output_path}")

    def report(self, title: str = "runtime profile") -> log_style.FormattedText:
        """Return the cumulative timing report of all completed steps.

        Parameters
        ----------
        title : str, default="runtime profile"
            Report title, for example ``"VPM runtime profile"``.

        Returns
        -------
        log_style.FormattedText
            Report with the step count, total and mean step time, and per
            section the calls, total and mean time and share of step time.
        """
        rows: list[log_style.Row] = [
            ("steps", self.n_steps),
            ("step time, total", self.total_seconds, "s"),
        ]
        if self.n_steps:
            rows.append(("step time, mean", self.total_seconds / self.n_steps, "s"))
        sections: list[tuple[str, list[log_style.Row]]] = [("timing", rows)]
        for name, total in sorted(self._total_sections.items(), key=lambda item: -item[1]):
            calls = self._total_calls[name]
            share = 100.0 * total / self.total_seconds if self.total_seconds > 0.0 else 0.0
            sections.append(
                (
                    name,
                    [
                        ("calls", calls),
                        ("total", total, "s"),
                        ("mean", total / calls, "s"),
                        ("share of step time", share, "%"),
                    ],
                )
            )
        return log_style.block_report(title, sections)
