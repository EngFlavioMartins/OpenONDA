"""Log of a coupled run: one report per accepted coupling step in ``solution/coupler.log``."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import logging
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any

from openonda.core import log_style
from openonda.core.clock import time_tolerance

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .solver import CoupledSolver

LOGGER_NAME = "openonda.coupler"

logger = logging.getLogger(LOGGER_NAME)


class PhaseSeconds(dict[str, float]):
    """Wall times in s of named phases, each summed over its calls."""

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Add the wall time of a block that ends without an error to a phase."""
        started = time.perf_counter()
        yield
        self[name] = self.get(name, 0.0) + time.perf_counter() - started


REPORT_INTERVAL_SECONDS = 30.0
"""Shortest wall time in s between two step reports in the log."""


class _StepReports(logging.Filter):
    """Holds the events of a coupling step until the step is accepted and its report is due.

    Only the last event of each topic is kept, and an event is formatted when
    its report is written. Warnings are written at once.
    """

    def __init__(self) -> None:
        super().__init__()
        self.started = time.perf_counter()
        self.last_report: float | None = None
        self.context: tuple[int, float] | None = None
        self.events: dict[str, log_style.Event] = {}

    def filter(self, record: logging.LogRecord) -> bool:
        """Hold an event of an open step; let every other record pass."""
        if (
            self.context is not None
            and record.levelno < logging.WARNING
            and isinstance(record.msg, log_style.Event)
        ):
            self.events[record.msg.topic] = record.msg
            return False
        return True

    def begin(self, step: int, time_end: float) -> None:
        """Hold the events of a step that ends at ``time_end`` in s."""
        self.context = (step, time_end)
        self.events.clear()

    def finish(self, *, is_last: bool) -> None:
        """Write the report of the accepted step if it is due or the last of the run."""
        if self.context is None:
            return
        (step, time_end), self.context = self.context, None
        now = time.perf_counter()
        if is_last or self.last_report is None or now - self.last_report >= REPORT_INTERVAL_SECONDS:
            header = log_style.step_header(step, time_end, now - self.started, scope="COUPLER")
            events = sorted(
                self.events.values(), key=lambda event: log_style.step_section_order(event.topic)
            )
            logger.info(log_style.FormattedText("\n".join([header, *map(str, events)])))
            self.last_report = now
        self.events.clear()


def _step_reports() -> list[_StepReports]:
    """Return the step reports of the coupler log: one while a run is logged, else none."""
    return [item for item in logger.filters if isinstance(item, _StepReports)]


def configure_coupler_logging(path: Path) -> None:
    """Send the coupler log to a file and to standard output, with one report per step."""
    close_coupler_logging()
    log_style.configure_logging(LOGGER_NAME, path)
    logger.addFilter(_StepReports())


def close_coupler_logging() -> None:
    """Close the coupler log and drop the events it holds."""
    for reports in _step_reports():
        logger.removeFilter(reports)
    log_style.close_logging(LOGGER_NAME)


def flush_log() -> None:
    """Flush the handlers of the coupler log."""
    for handler in logger.handlers:
        handler.flush()


def format_coupler_log(topic: str, *rows: log_style.Row) -> log_style.Event:
    """Return an event of the coupler log; its rows are formatted when it is written."""
    return log_style.Event(topic, rows)


def begin_coupling_step(step: int, time_end: float) -> None:
    """Hold the events of the coupling step that ends at ``time_end`` in s."""
    for reports in _step_reports():
        reports.begin(step, time_end)


def finish_coupling_step(coupler: CoupledSolver) -> None:
    """Report an accepted coupling step, on the root rank."""
    domains = coupler.domains
    for domain in domains:
        fvm = domain.fvm_solver
        logger.info(
            format_coupler_log(
                "FVM" if len(domains) == 1 else f"FVM, {domain.name}",
                ("accepted FVM step", fvm.step),
                ("physical time", fvm.time, "s"),
                ("Courant, max", fvm.max_courant_number),
            )
        )
    # The domains transfer one after the other, so the last one saw all particles.
    first, last = domains[0].last_transfer_result, domains[-1].last_transfer_result
    logger.info(
        format_coupler_log(
            "VPM",
            ("particles, before", log_style.count(first.n_particles_before)),
            ("particles, after", log_style.count(last.n_particles_after)),
            ("vortex strength, before", f"{first.input_vortex_strength_l1:.4e}", "m^3/s"),
            ("vortex strength, after", f"{last.particle_set_vortex_strength_l1:.4e}", "m^3/s"),
        )
    )
    end_time = coupler.end_time
    is_last = coupler.time >= end_time - time_tolerance(end_time)
    for reports in _step_reports():
        reports.finish(is_last=is_last)
    flush_log()


def log_step_seconds(seconds: Mapping[str, Any]) -> None:
    """Log the wall times in s of an accepted step, by the names of the diagnostics record."""
    rows = (
        ("wall time", "total"),
        ("  vpm", "vpm"),
        ("  boundary", "vpm_boundary_condition"),
        ("  fvm", "fvm"),
        ("  transfer", "transfer"),
        ("  state checks and samplers", "state_checks_and_samplers"),
        ("  reporting", "reporting"),
        ("  backup", "backup"),
        ("  control and wait", "coupling_control_and_wait"),
    )
    logger.info(
        format_coupler_log(
            "timing", *((label, f"{seconds[name]:.3f}", "s") for label, name in rows)
        )
    )
    flush_log()


def log_time_stepping(coupler: CoupledSolver) -> None:
    """Log the initial step sizes of the solvers and the backup schedule."""
    backup = coupler.config.backup.schedule
    for domain in coupler.domains:
        largest_step = domain.maximum_fvm_time_step_size
        logger.info(
            format_coupler_log(
                "time stepping" if len(coupler.domains) == 1 else f"time stepping, {domain.name}",
                ("initial fvm time step", f"{domain.fvm_time_step_size:.4e}", "s"),
                (
                    "maximum fvm time step",
                    "none" if largest_step is None else f"{largest_step:.4e}",
                    "s",
                ),
                (
                    "maximum vpm interval",
                    f"{coupler.maximum_coupling_time_step_size:.4e}",
                    "s",
                ),
                ("nominal fvm substeps per vpm step", domain.nominal_fvm_substeps_per_vpm_step),
                ("end time", f"{coupler.end_time:.6g}", "s"),
                ("coupled backups", "none" if backup is None else backup.describe()),
            )
        )


__all__ = [
    "PhaseSeconds",
    "begin_coupling_step",
    "close_coupler_logging",
    "configure_coupler_logging",
    "finish_coupling_step",
    "flush_log",
    "format_coupler_log",
    "log_step_seconds",
    "log_time_stepping",
]
