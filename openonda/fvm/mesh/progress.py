"""Progress log of the mesh generation, one record per stage."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from types import TracebackType
from typing import Any, TextIO

from openonda.core import log_style
from openonda.core.cleanup import on_failure


class MesherLog:
    """Log file of one mesh generation, readable while it runs.

    Parameters
    ----------
    path : str or pathlib.Path
        Text file, to which the records are appended.
    reporter : callable, optional
        Receives the text of each record too.
    """

    def __init__(self, path: str | Path, *, reporter: Callable[[str], None] | None = None) -> None:
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream: TextIO = self.path.open("a", encoding="utf-8", buffering=1)
        self._started = perf_counter()
        self._reporter = reporter
        if self._stream.tell():
            self._stream.write("\n")
        timestamp = datetime.now(UTC).isoformat(timespec="seconds")
        self.event("START", "meshing session", started_at=timestamp, log_file=self.path)

    def event(self, status: str, activity: str, **details: Any) -> None:
        """Append one record with its details; ``None`` values are left out."""
        elapsed = perf_counter() - self._started
        rows: list[log_style.Row] = [
            ("stage", activity),
            ("status", status.lower()),
            ("elapsed", elapsed, "s"),
        ]
        rows.extend(
            (key.replace("_", " "), value) for key, value in details.items() if value is not None
        )
        report = log_style.block_section("mesh", rows)
        self._stream.write(report + "\n")
        if self._reporter is not None:
            self._reporter(report)

    def close(self, *, failure: BaseException | None = None) -> None:
        """Record how the generation ended and close the file."""
        if self._stream.closed:
            return
        if failure is None:
            self.event("COMPLETE", "meshing session")
        else:
            self.event(
                "FAILED",
                "meshing session",
                error_type=type(failure).__name__,
                error=failure,
            )
        self._stream.close()


_ACTIVE_MESHER_LOG: ContextVar[MesherLog | None] = ContextVar(
    "openonda_active_mesher_log", default=None
)


class MeshStage:
    """Context manager that logs the start, the duration and a failure of one stage.

    It does nothing when no log is open.

    Parameters
    ----------
    activity : str
        Name of the stage.
    """

    def __init__(self, activity: str) -> None:
        self.activity = activity
        self._logger = _ACTIVE_MESHER_LOG.get()
        self._started = 0.0
        self._details: dict[str, Any] = {}

    def __enter__(self) -> MeshStage:
        self._started = perf_counter()
        if self._logger is not None:
            self._logger.event("START", self.activity)
        return self

    def details(self, **values: Any) -> None:
        """Add values to the record that ends the stage."""
        self._details.update(values)

    def __exit__(
        self,
        _error_type: type[BaseException] | None,
        error: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        if self._logger is not None:
            elapsed = perf_counter() - self._started
            if error is None:
                self._logger.event("DONE", self.activity, seconds=f"{elapsed:.3f}", **self._details)
            else:
                self._logger.event(
                    "FAILED",
                    self.activity,
                    seconds=f"{elapsed:.3f}",
                    error_type=type(error).__name__,
                    error=error,
                    **self._details,
                )


def mesh_stage(activity: str) -> MeshStage:
    """Return the context manager that logs one stage."""
    return MeshStage(activity)


def mesh_event(activity: str, **details: Any) -> None:
    """Log an event, if a log is open."""
    logger = _ACTIVE_MESHER_LOG.get()
    if logger is not None:
        logger.event("INFO", activity, **details)


@contextmanager
def mesher_log_session(
    path: str | Path | None,
    *,
    announce: bool = False,
    reporter: Callable[[str], None] | None = None,
) -> Iterator[MesherLog | None]:
    """Log the stages of all meshers called in this context to ``path``.

    Parameters
    ----------
    path : str or pathlib.Path or None
        Log file; ``None`` logs nothing.
    announce : bool, default=False
        Whether to print the path of the log.
    reporter : callable, optional
        Receives the text of each record too.
    """
    if path is None:
        yield None
        return

    logger = MesherLog(path, reporter=reporter)
    if announce:
        from ..io.logging import standalone_report

        standalone_report("mesh", ("log", str(logger.path)))
    token = _ACTIVE_MESHER_LOG.set(logger)
    try:
        with on_failure(lambda error: logger.close(failure=error)):
            yield logger
        logger.close()
    finally:
        _ACTIVE_MESHER_LOG.reset(token)


__all__ = ["MeshStage", "MesherLog", "mesh_event", "mesh_stage", "mesher_log_session"]
