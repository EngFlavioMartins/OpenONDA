"""Interface measures and cost of a finished or running coupled run, from its records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from openonda.signals import read_history

SIDES = ("x-", "x+", "y-", "y+", "z-", "z+")
"""Sides of the outer FVM boundary, as in the names of the recorded mismatch."""

# Wall-time entries of one coupling interval that together make up the interval.
_INTERVAL_PHASES = (
    "vpm",
    "fvm",
    "vpm_boundary_condition",
    "transfer",
    "state_checks_and_samplers",
    "backup",
    "reporting",
)


def read_records(path: str | Path) -> list[dict[str, Any]]:
    """Return the records of a JSON-lines file, such as ``solution/coupler_diagnostics.jsonl``.

    A missing file gives no records. A line that a running case has not finished is left out.
    """
    path = Path(path)
    records = []
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def read_forces(path: str | Path) -> np.ndarray | None:
    """Return a force history, or None while the file has fewer than two rows.

    The history is that of :func:`openonda.signals.read_history`.
    """
    path = Path(path)
    if not path.is_file():
        return None
    forces = read_history(path)
    return forces if len(forces) > 1 else None


def _column(records: Sequence[Mapping[str, Any]], section: str, name: str) -> np.ndarray:
    """Return one entry of every record, NaN where a record does not have it."""
    return np.array([record.get(section, {}).get(name, np.nan) for record in records], dtype=float)


def interface_measures(
    records: Sequence[Mapping[str, Any]], start: float, end: float, *, speed: float = 1.0
) -> dict[str, float]:
    """Return how well the two solvers agree at the outer FVM boundary and in the transfer.

    Parameters
    ----------
    records : sequence of dict
        Records of ``coupler_diagnostics.jsonl`` of a run with one FVM domain.
    start, end : float
        Averaging window in s.
    speed : float, default=1.0
        Speed in m/s on which the velocity mismatch is given.

    Returns
    -------
    dict of str to float
        ``mismatch_rms_<side>`` for each of :data:`SIDES`, the root mean square over the
        window; ``mismatch_maximum`` and ``budget_error_max``, the largest values of the run;
        ``wall_ratio_median``, ``_min`` and ``_max``, the near-wall circulation ratio in the
        window; and ``iterations_mean``, the FVM solves per interval over the run.
    """
    time = np.array([record["time"] for record in records])
    window = (time >= start) & (time <= end)

    def in_window(values: np.ndarray) -> np.ndarray:
        values = values[window]
        values = values[np.isfinite(values)]
        return values if values.size else np.array([np.nan])

    boundary = "fvm_boundary_data"
    measures = {}
    for side in SIDES:
        mismatch = _column(records, boundary, f"rms_velocity_mismatch_{side}") / speed
        measures[f"mismatch_rms_{side}"] = float(np.sqrt(np.mean(in_window(mismatch) ** 2)))
    largest = _column(records, boundary, "maximum_velocity_mismatch") / speed
    budget = _column(records, "transfer", "fvm_budget_relative_error")
    ratio = in_window(_column(records, "transfer", "fvm_budget_wall_circulation_ratio"))
    iterations = _column(records, "coupling_iteration", "iterations")
    return measures | {
        "mismatch_maximum": float(np.nanmax(largest)),
        "budget_error_max": float(np.nanmax(budget)),
        "wall_ratio_median": float(np.median(ratio)),
        "wall_ratio_min": float(ratio.min()),
        "wall_ratio_max": float(ratio.max()),
        "iterations_mean": float(np.nanmean(iterations)),
    }


def coupled_wall_time(records: Sequence[Mapping[str, Any]]) -> float:
    """Return the wall time in s per s of flow, from the records of ``coupler_diagnostics.jsonl``."""
    seconds = sum(
        record["timing_seconds"].get(phase, 0.0) for record in records for phase in _INTERVAL_PHASES
    )
    return seconds / records[-1]["time"]


def fvm_wall_time(records: Sequence[Mapping[str, Any]]) -> float:
    """Return the wall time in s per s of flow of an FVM run, NaN without a step.

    ``records`` are those of ``performance.jsonl``; the slowest rank counts at each step.
    """
    steps = [record for record in records if "step_seconds" in record]
    if not steps:
        return float("nan")
    return sum(step["step_seconds"]["max"] for step in steps) / steps[-1]["time"]


def write_summary(path: str | Path, summary: Mapping[str, float]) -> Path:
    """Write named values as a CSV table with the columns ``quantity`` and ``value``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["quantity", "value"])
        writer.writerows([name, f"{value:.6g}"] for name, value in summary.items())
    return path


__all__ = [
    "SIDES",
    "coupled_wall_time",
    "fvm_wall_time",
    "interface_measures",
    "read_forces",
    "read_records",
    "write_summary",
]
