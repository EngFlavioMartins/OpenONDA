#!/usr/bin/env python3
"""Loads of the coupled cylinder runs against the FVM-only references.

Reads every run in solution/study_2026-12/<name>/samples and the reference at the same Reynolds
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

CASE_DIR = Path(__file__).absolute().parents[1]
STUDY_DIR = CASE_DIR / "solution/study_2026-12"
REFERENCE_SAMPLES = CASE_DIR / "reference_flow/samples"
OUTPUT_DIR = CASE_DIR / "analysis"

DIAMETER = 1.0  # m
FREESTREAM_SPEED = 1.0  # m/s
REFERENCE_WIDTH = 32.0  # m, distance between the slip walls of the reference
WINDOW = (30.0, 60.0)  # s
RAMPED_WINDOW = (60.0, 120.0)  # s, series L, whose ramped start settles later
QUANTITIES = {"CD": "mean drag", "CL": "lift amplitude", "St": "Strouhal number"}


def reference_name(run):
    """Reference of a run, from the Reynolds number, closure and cell size in its name."""
    reynolds_number = next((re for re in (100, 300) if run.endswith(f"_{re}")), 150)
    model = "dns" if run.startswith("dns") else "les"
    cell_size = run[1:] if run.startswith("R") else "0.04"
    return f"{model}_Re{reynolds_number}_h{cell_size}"


def read_forces(path):
    """Time, drag and lift coefficients of a force history."""
    data = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8")
    return data["time"], data["drag_coefficient"], data["lift_coefficient"]


def extremum(time, values, index):
    """Vertex of the parabola through a sampled extremum and its two neighbours."""
    if index in (0, len(values) - 1):
        return values[index]
    fit = np.polyfit(time[index - 1 : index + 2] - time[index], values[index - 1 : index + 2], 2)
    return fit[2] - fit[1] ** 2 / (4.0 * fit[0])


def statistics(time, drag, lift, start, end):
    """Mean drag, lift amplitude and Strouhal number over the whole shedding periods in a window.

    The periods lie between upward zero crossings of the lift about its mean.
    """
    inside = (time >= start) & (time <= end + 1.0e-6)
    time, drag, lift = time[inside], drag[inside], lift[inside]
    fluctuation = lift - lift.mean()
    before = np.flatnonzero((fluctuation[:-1] < 0.0) & (fluctuation[1:] >= 0.0))
    if len(before) < 2:
        raise ValueError("fewer than two shedding periods in the window")
    step = time[before + 1] - time[before]
    rise = fluctuation[before + 1] - fluctuation[before]
    crossings = time[before] - fluctuation[before] * step / rise
    first, last, periods = crossings[0], crossings[-1], len(crossings) - 1

    whole = (time >= first) & (time <= last)
    time, drag, lift = time[whole], drag[whole], lift[whole]
    peak, trough = (extremum(time, lift, i) for i in (lift.argmax(), lift.argmin()))
    return {
        "CD": np.trapezoid(drag, time) / (time[-1] - time[0]),
        "CL": 0.5 * (peak - trough),
        "St": periods / (last - first) * DIAMETER / FREESTREAM_SPEED,
    }


def unbounded(stats):
    """Reference statistics corrected for the solid and wake blockage between the slip walls."""
    ratio = DIAMETER / REFERENCE_WIDTH
    speed_up = 1.0 + 0.25 * stats["CD"] * ratio + 0.82 * ratio**2
    return {
        "CD": stats["CD"] * (1.0 - 0.5 * stats["CD"] * ratio - 2.47 * ratio**2),
        "CL": stats["CL"] / speed_up**2,
        "St": stats["St"] / speed_up,
    }


def main():
    rows = []
    for samples in sorted(STUDY_DIR.glob("*/samples/forces_history.csv")):
        run = samples.parents[1].name
        reference = REFERENCE_SAMPLES / reference_name(run) / "forces_history.csv"
        start, end = RAMPED_WINDOW if run.startswith("L") else WINDOW
        if not reference.is_file():
            print(f"{run}: wait for the reference {reference.parent.name}")
            continue
        histories = read_forces(samples), read_forces(reference)
        if any(math.ceil(history[0][-1]) < end for history in histories):
            print(f"{run}: wait until the run and {reference.parent.name} reach {end:g} s")
            continue
        measured = statistics(*histories[0], start, end)
        expected = unbounded(statistics(*histories[1], start, end))
        errors = {key: 100.0 * (measured[key] / expected[key] - 1.0) for key in QUANTITIES}
        print(
            f"{run:10s} {start:g}-{end:g} s: "
            + ", ".join(
                f"{name} {measured[key]:.4f} ({errors[key]:+.2f} %)"
                for key, name in QUANTITIES.items()
            )
        )
        rows.append(
            [run, reference.parent.name, start, end]
            + [f"{value:.6g}" for key in QUANTITIES for value in (measured[key], errors[key])]
        )

    if not rows:
        print("No finished run in solution/study_2026-12")
        return
    OUTPUT_DIR.mkdir(exist_ok=True)
    with open(OUTPUT_DIR / "study_errors.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["run", "reference", "start_s", "end_s"]
            + [column for key in QUANTITIES for column in (key, f"{key}_error_percent")]
        )
        writer.writerows(rows)
    print(f"Saved: {OUTPUT_DIR / 'study_errors.csv'}")


if __name__ == "__main__":
    main()
