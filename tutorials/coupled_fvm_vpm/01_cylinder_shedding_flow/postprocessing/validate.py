#!/usr/bin/env python3
"""Loads of the coupled cylinder runs against the FVM-only references.

Reads every run in solution/study/<name>/samples and the reference at the same Reynolds
number, cell size and closure in reference_flow/samples, and prints the mean drag, the lift
amplitude and the Strouhal number with their errors. analysis/study_errors.csv holds the same table.

The reference has slip walls 32 D apart and the coupled runs have none, so the reference is
corrected for blockage: Allen and Vincenti (1944) in the form of Sadeh and Saharon (1982).

Run from the case directory: python -m postprocessing.validate
"""

import csv
import math
from pathlib import Path

import numpy as np

from openonda.signals import read_history, upward_crossings

CASE_DIR = Path(__file__).absolute().parents[1]
STUDY_DIR = CASE_DIR / "solution/study"
REFERENCE_SAMPLES = CASE_DIR / "reference_flow/samples"
OUTPUT = CASE_DIR / "analysis/study_errors.csv"

DIAMETER = 1.0  # m
FREESTREAM_SPEED = 1.0  # m/s
REFERENCE_WIDTH = 32.0  # m, distance between the slip walls of the reference
WINDOW = (30.0, 60.0)  # s
RAMPED_WINDOW = (60.0, 120.0)  # s, series L, whose ramped start settles later
QUANTITIES = {"CD": "mean drag", "CL": "lift amplitude", "St": "Strouhal number"}


def reference_name(run: str) -> str:
    """Return the reference of a run, from the Reynolds number, closure and cell size in its name."""
    reynolds_number = next((re for re in (100, 300) if run.endswith(f"_{re}")), 150)
    model = "dns" if run.startswith("dns") else "les"
    cell_size = run[1:] if run.startswith("R") else "0.04"
    return f"{model}_Re{reynolds_number}_h{cell_size}"


def extremum(time: np.ndarray, values: np.ndarray, index: int) -> float:
    """Return the vertex of the parabola through a sampled extremum and its two neighbours."""
    if index in (0, len(values) - 1):
        return values[index]
    near = slice(index - 1, index + 2)
    fit = np.polyfit(time[near] - time[index], values[near], 2)
    return fit[2] - fit[1] ** 2 / (4.0 * fit[0])


def statistics(forces: np.ndarray, start: float, end: float) -> dict[str, float]:
    """Return mean drag, lift amplitude and Strouhal number over the whole periods in a window.

    The periods lie between the times at which the lift rises through its mean.
    """
    forces = forces[(forces["time"] >= start) & (forces["time"] <= end + 1.0e-6)]
    crossings = upward_crossings(forces["time"], forces["lift_coefficient"])
    if len(crossings) < 2:
        raise ValueError("fewer than two shedding periods in the window")
    first, last, periods = crossings[0], crossings[-1], len(crossings) - 1

    forces = forces[(forces["time"] >= first) & (forces["time"] <= last)]
    time, drag, lift = (forces[f] for f in ("time", "drag_coefficient", "lift_coefficient"))
    peak, trough = (extremum(time, lift, i) for i in (lift.argmax(), lift.argmin()))
    return {
        "CD": np.trapezoid(drag, time) / (time[-1] - time[0]),
        "CL": 0.5 * (peak - trough),
        "St": periods / (last - first) * DIAMETER / FREESTREAM_SPEED,
    }


def unbounded(stats: dict[str, float]) -> dict[str, float]:
    """Return reference statistics without the solid and wake blockage between the slip walls."""
    ratio = DIAMETER / REFERENCE_WIDTH
    speed_up = 1.0 + 0.25 * stats["CD"] * ratio + 0.82 * ratio**2
    return {
        "CD": stats["CD"] * (1.0 - 0.5 * stats["CD"] * ratio - 2.47 * ratio**2),
        "CL": stats["CL"] / speed_up**2,
        "St": stats["St"] / speed_up,
    }


def compare(history: Path) -> list[str | float] | None:
    """Print the loads of one run and return its row of the table, None while a run is missing."""
    run = history.parents[1].name
    start, end = RAMPED_WINDOW if run.startswith("L") else WINDOW
    name = reference_name(run)
    reference = REFERENCE_SAMPLES / name / "forces_history.csv"
    if not reference.is_file():
        print(f"{run}: wait for the reference {name}")
        return None
    histories = read_history(history), read_history(reference)
    if any(math.ceil(forces["time"][-1]) < end for forces in histories):
        print(f"{run}: wait until the run and {name} reach {end:g} s")
        return None

    measured = statistics(histories[0], start, end)
    expected = unbounded(statistics(histories[1], start, end))
    errors = {key: 100.0 * (measured[key] / expected[key] - 1.0) for key in QUANTITIES}
    loads = (f"{QUANTITIES[key]} {measured[key]:.4f} ({errors[key]:+.2f} %)" for key in QUANTITIES)
    print(f"{run:10s} {start:g}-{end:g} s: " + ", ".join(loads))
    values = (f"{value:.6g}" for key in QUANTITIES for value in (measured[key], errors[key]))
    return [run, name, start, end, *values]


def main() -> None:
    histories = sorted(STUDY_DIR.glob("*/samples/forces_history.csv"))
    rows = [row for row in map(compare, histories) if row is not None]
    if not rows:
        print("No finished run in solution/study")
        return
    OUTPUT.parent.mkdir(exist_ok=True)
    columns = (column for key in QUANTITIES for column in (key, f"{key}_error_percent"))
    with open(OUTPUT, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "reference", "start_s", "end_s", *columns])
        writer.writerows(rows)
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
