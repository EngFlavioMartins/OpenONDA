"""Grid convergence of the forces and velocity profiles of completed FVM runs."""

from __future__ import annotations

from collections.abc import Sequence
import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.integrate import trapezoid

from openonda.core.parallel import collective_phase

if TYPE_CHECKING:
    from .core.solver import FVMSolver

_RUN_FILE = "grid_run.json"
_CONVERGENCE_METRICS = ("mean_drag", "rms_drag", "rms_lift", "rms_side", "lift_frequency")
_MIN_GRIDS = 3
_MIN_FORCE_SAMPLES = 8
# A spectrum of fewer samples has too few frequencies for a peak.
_MIN_SPECTRUM_SAMPLES = 16
# Safety factor of the grid convergence index for three grids, Roache (1997).
_GCI_SAFETY_FACTOR = 1.25
_SMALLEST_SCALE = 1.0e-30


# Samples of one run
def _read_window(path: Path, names: Sequence[str], start: float, end: float) -> list[np.ndarray]:
    """Return columns of a sample table between two times in s.

    Of a table that starts again at an earlier time, the last run counts.
    """
    table = np.atleast_1d(
        np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    )
    if not table.size or not table.dtype.names:
        raise ValueError(f"Empty or malformed grid-study sample: {path}")
    missing = {"time", *names} - set(table.dtype.names)
    if missing:
        raise ValueError(f"{path} has no column {', '.join(sorted(missing))}")
    time = np.asarray(table["time"], dtype=float)
    restarts = np.flatnonzero(np.diff(time) < -1.0e-12)
    first = restarts[-1] + 1 if restarts.size else 0
    rows = first + np.flatnonzero(
        (time[first:] >= start - 1.0e-10) & (time[first:] <= end + 1.0e-10)
    )
    return [np.asarray(table[name], dtype=float)[rows] for name in names]


def _time_mean(time: np.ndarray, values: np.ndarray) -> float:
    """Return the mean over time of samples at any distance from each other."""
    if time[-1] == time[0]:
        return float(values[-1])
    return float(trapezoid(values, time) / (time[-1] - time[0]))


def _lift_frequency(time: np.ndarray, lift: np.ndarray) -> float | None:
    """Return the frequency of the lift spectrum peak in Hz, or ``None`` without oscillation."""
    lift = lift - _time_mean(time, lift)
    if len(lift) < _MIN_SPECTRUM_SAMPLES or np.max(np.abs(lift)) < 1.0e-10:
        return None
    even_time = np.linspace(time[0], time[-1], len(time))
    signal = np.interp(even_time, time, lift) * np.hanning(len(time))
    frequencies = np.fft.rfftfreq(len(signal), even_time[1] - even_time[0])
    return float(frequencies[1 + np.argmax(np.abs(np.fft.rfft(signal))[1:])])


def _force_statistics(path: Path, start: float, end: float) -> dict[str, float | None]:
    """Return means and standard deviations of the force coefficients in a time window."""
    columns = ("time", "drag_coefficient", "lift_coefficient", "side_force_coefficient")
    time, drag, lift, side = _read_window(path, columns, start, end)
    if len(time) < _MIN_FORCE_SAMPLES:
        raise ValueError(f"Too few force samples in the common window for {path}")

    def deviation(values: np.ndarray) -> float:
        return _time_mean(time, (values - _time_mean(time, values)) ** 2) ** 0.5

    return {
        "mean_drag": _time_mean(time, drag),
        "rms_drag": deviation(drag),
        "rms_lift": deviation(lift),
        "rms_side": deviation(side),
        "lift_frequency": _lift_frequency(time, lift),
        "samples": len(time),
    }


def _mean_profile(path: Path, start: float, end: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the coordinate along a sampled line in m and the mean x velocity there in m/s."""
    columns = ("position_x", "position_y", "position_z", "velocity_x")
    *position, velocity = _read_window(path, columns, start, end)
    if not len(velocity):
        raise ValueError(f"No line samples in the common window for {path}")
    along = position[int(np.argmax([np.ptp(values) for values in position]))]
    points, indices = np.unique(along, return_inverse=True)
    return points, np.bincount(indices, weights=velocity) / np.bincount(indices)


# Comparison of the runs
def _convergence(values: Sequence[float], spacing: Sequence[float]) -> dict[str, Any]:
    """Return order, extrapolated value and grid convergence index of the three finest grids.

    They are ``None`` unless the values converge monotonically.
    """
    coarse, medium, fine = values[-3:]
    ratio = 0.5 * (spacing[-3] / spacing[-2] + spacing[-2] / spacing[-1])
    first_change, last_change = medium - coarse, fine - medium
    is_monotone = first_change * last_change > 0.0
    order = extrapolated = index = None
    if is_monotone and ratio > 1.0 and abs(first_change) > abs(last_change):
        order = float(np.log(abs(first_change / last_change)) / np.log(ratio))
        extrapolated = float(fine + last_change / (ratio**order - 1.0))
        scale = max(abs(extrapolated), _SMALLEST_SCALE)
        index = float(_GCI_SAFETY_FACTOR * abs(extrapolated - fine) / scale)
    largest = max(abs(fine), abs(medium), _SMALLEST_SCALE)
    return {
        "monotone": bool(is_monotone),
        "refinement_ratio": float(ratio),
        "observed_order": order,
        "richardson_extrapolated": extrapolated,
        "fine_grid_gci": index,
        "medium_to_fine_change": float(abs(fine - medium) / largest),
    }


def _profile_differences(curves: Sequence[tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    """Return the relative root-mean-square difference of two profiles from the finest one."""
    fine_points, fine_velocity = curves[-1]
    differences = []
    for points, velocity in curves[:-1]:
        in_both = (fine_points >= points[0]) & (fine_points <= points[-1])
        reference = fine_velocity[in_both]
        difference = np.interp(fine_points[in_both], points, velocity) - reference
        scale = max(np.linalg.norm(reference), _SMALLEST_SCALE)
        differences.append(float(np.linalg.norm(difference) / scale))
    return {"coarse_to_fine_l2": differences[0], "medium_to_fine_l2": differences[1]}


# Report files
def _write_table(grids: Sequence[dict[str, Any]], path: Path) -> None:
    """Write the main values of each grid as CSV."""
    run_columns = ("case", "cell_size", "cell_count")
    force_columns = ("mean_drag", "rms_lift", "lift_frequency")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(run_columns + force_columns)
        for grid in grids:
            forces = grid["forces"]
            writer.writerow(
                [grid[name] for name in run_columns] + [forces[name] for name in force_columns]
            )


def _write_summary(report: dict[str, Any], path: Path) -> None:
    """Write the main values of each grid and the convergence of the drag as Markdown."""
    window = report["analysis_window"]
    lines = [
        "# FVM grid-convergence study",
        "",
        f"Common statistics window: `{window['start']:g} <= t <= {window['end']:g}`.",
        "",
        "| Case | h/D | Cells | Mean Cd | RMS Cl | f [Hz] |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for grid in report["grids"]:
        forces = grid["forces"]
        frequency = forces["lift_frequency"]
        lines.append(
            f"| {grid['case']} | {grid['cell_size']:.8g} | {grid['cell_count']:,} | "
            f"{forces['mean_drag']:.8g} | {forces['rms_lift']:.8g} | "
            f"{'n/a' if frequency is None else f'{frequency:.6g}'} |"
        )
    drag = report["convergence"]["mean_drag"]
    lines += [
        "",
        f"Mean-drag observed order: `{drag['observed_order']}`.",
        f"Mean-drag fine-grid GCI: `{drag['fine_grid_gci']}`.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _plot(grids: Sequence[dict[str, Any]], path: Path) -> None:
    """Plot the force statistics and the number of cells against the cell size."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    spacing = [grid["cell_size"] for grid in grids]
    curves = {
        "Mean drag coefficient": [grid["forces"]["mean_drag"] for grid in grids],
        "Lift RMS": [grid["forces"]["rms_lift"] for grid in grids],
        "Lift frequency [Hz]": [grid["forces"]["lift_frequency"] for grid in grids],
        "Cells": [grid["cell_count"] for grid in grids],
    }
    # A figure without pyplot leaves the backend of the calling program alone.
    figure = Figure(figsize=(9.0, 6.5), constrained_layout=True)
    FigureCanvasAgg(figure)
    for axis, (label, values) in zip(figure.subplots(2, 2).flat, curves.items(), strict=True):
        if any(value is not None for value in values):
            axis.plot(spacing, values, "o-", linewidth=1.4)
        axis.set_xscale("log", base=2)
        axis.invert_xaxis()
        axis.set_xlabel("Wall cell size, h/D")
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
        if label == "Cells":
            axis.set_yscale("log")
    figure.suptitle("FVM grid-convergence study")
    figure.savefig(path, dpi=180)


def analyse_grid_study(samples_root: str | Path, output_root: str | Path) -> dict[str, Any]:
    """Compare at least three completed runs of one case on different grids.

    The statistics cover the second half of the shortest run. The order of
    convergence, the Richardson extrapolation and the grid convergence index
    follow from the three finest grids, Roache (1997).

    Parameters
    ----------
    samples_root : str or pathlib.Path
        Directory with one subdirectory per grid. Each holds the
        ``grid_run.json`` of :func:`update_grid_study` and
        ``forces_history.csv``.
    output_root : str or pathlib.Path
        Directory for ``grid_study.json``, ``.csv``, ``.md`` and ``.png``.

    Returns
    -------
    dict[str, Any]
        The report that ``grid_study.json`` holds: ``grids`` from coarse to
        fine with their ``forces``, ``convergence`` of each force statistic,
        and ``profiles`` with the relative differences of the common line
        samples from those of the finest grid.

    Raises
    ------
    ValueError
        If there are fewer than three runs, or a sample file is damaged or has
        too few rows in the common time window.
    """
    samples_root = Path(samples_root)
    runs = [
        (json.loads(path.read_text(encoding="utf-8")), path.parent)
        for path in samples_root.glob(f"*/{_RUN_FILE}")
    ]
    if len(runs) < _MIN_GRIDS:
        raise ValueError("A grid study requires at least three completed mesh sizes")
    runs.sort(key=lambda run: run[0]["cell_size"], reverse=True)
    end = min(float(run["end_time"]) for run, _ in runs)
    start = 0.5 * end
    grids = [
        {**run, "forces": _force_statistics(directory / "forces_history.csv", start, end)}
        for run, directory in runs
    ]

    spacing = [float(grid["cell_size"]) for grid in grids]
    convergence = {}
    for metric in _CONVERGENCE_METRICS:
        values = [grid["forces"][metric] for grid in grids]
        if None not in values[-_MIN_GRIDS:]:
            convergence[metric] = _convergence(values, spacing)

    common_profiles = set.intersection(*(set(grid.get("profiles", ())) for grid in grids))
    profiles = {
        name: _profile_differences(
            [
                _mean_profile(directory / f"{name}.csv", start, end)
                for _, directory in runs[-_MIN_GRIDS:]
            ]
        )
        for name in sorted(common_profiles)
    }

    report = {
        "schema": "openonda-fvm-grid-study/1",
        "analysis_window": {"start": start, "end": end},
        "grids": grids,
        "convergence": convergence,
        "profiles": profiles,
    }
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "grid_study.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _write_table(grids, output_root / "grid_study.csv")
    _write_summary(report, output_root / "grid_study.md")
    _plot(grids, output_root / "grid_study.png")
    return report


def update_grid_study(
    solver: FVMSolver, cell_size: float, *, profiles: Sequence[str] = ()
) -> dict[str, Any] | None:
    """Add a completed run to the grid study of its case.

    This writes ``grid_run.json`` to the samples directory of the run. Once the
    neighbouring directories hold three such files, it also analyses them (see
    :func:`analyse_grid_study`) and writes the report next to the solution
    directory of the run. All ranks call this function together.

    Parameters
    ----------
    solver : FVMSolver
        Completed solver. Its pending output is written first.
    cell_size : float
        Representative cell size, normally over the length of the body, ``h/D``.
    profiles : sequence of str, default=()
        Names of line samplers to compare where all runs have them.

    Returns
    -------
    dict[str, Any] or None
        The report on rank 0 once there are three runs, else ``None``.
    """
    solver.flush_output()
    n_cells = solver.n_owned_cells
    if solver.parallel.is_partitioned:
        n_cells = int(solver.parallel.global_sum(n_cells))
    report = None
    with collective_phase(solver.parallel.comm, "grid-study output"):
        if solver.parallel.is_root:
            samples_root = solver.samples_dir.parent
            solver.samples_dir.mkdir(parents=True, exist_ok=True)
            run = {
                "schema": "openonda-fvm-grid-run/1",
                "case": solver.case.name,
                "cell_size": float(cell_size),
                "cell_count": n_cells,
                "end_time": float(solver.time),
                "profiles": list(profiles),
            }
            (solver.samples_dir / _RUN_FILE).write_text(
                json.dumps(run, indent=2) + "\n", encoding="utf-8"
            )
            if len(list(samples_root.glob(f"*/{_RUN_FILE}"))) >= _MIN_GRIDS:
                report = analyse_grid_study(samples_root, solver.solution_dir.parent)
    return report


__all__ = ["analyse_grid_study", "update_grid_study"]
