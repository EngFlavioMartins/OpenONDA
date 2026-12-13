#!/usr/bin/env python3
"""Compare the run with table II of Verma and De (2022) over its latest whole cycles.

Reads samples/forces_history.csv and samples/motion_history.csv, finds the cycles of the cross-flow
displacement from its up-crossings, and over the last cycles after the start-up (at most twelve,
the statistics window of the finished run) gives the quantities the paper reports, with its
definitions: A_y* = [(y/D)_max + |(y/D)_min|]/2 and the rms lift coefficient, against the table,
and f_y/f_n, A_x* and the mean drag coefficient for context. Runs while the case is writing, so
the comparison can be followed as the run goes; the numbers settle once the response is periodic.

Usage, from the case directory:
    python -m postprocessing.validate [--case-dir DIR] [--start-periods N]
"""

import argparse
import csv
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
NATURAL_PERIOD = 6.0  # s, U_r D / U
DIAMETER = 1.0  # m
WINDOW_CYCLES = 12


def published(match):
    """Values of reference_data/published_values.csv by quantity, from the rows whose location holds
    ``match``."""
    with open(CASE_DIR / "reference_data" / "published_values.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {row["quantity"]: float(row["value"]) for row in rows if match in row["location"]}


def read(path):
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    _, keep = np.unique(data["time"][::-1], return_index=True)  # a time written again: the later row
    return data[len(data) - 1 - keep]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case-dir", type=Path, default=CASE_DIR)
    parser.add_argument(
        "--start-periods", type=float, default=4.0, help="natural periods left out as start-up"
    )
    arguments = parser.parse_args()
    samples = arguments.case_dir / "samples"
    forces, motion = read(samples / "forces_history.csv"), read(samples / "motion_history.csv")
    t, y, x = motion["time"], motion["displacement_y"] / DIAMETER, motion["displacement_x"] / DIAMETER
    print(f"record to t = {t[-1]:.2f} s = {t[-1] / NATURAL_PERIOD:.1f} natural periods")

    after = t >= arguments.start_periods * NATURAL_PERIOD
    centred = y - y[after].mean() if after.any() else y
    up = np.flatnonzero((centred[:-1] < 0.0) & (centred[1:] >= 0.0) & after[1:])
    crossings = t[up] - centred[up] * (t[up + 1] - t[up]) / (centred[up + 1] - centred[up])
    if len(crossings) < 2:
        print(f"no whole cross-flow cycle after {arguments.start_periods:g} natural periods yet")
        return
    cycles = min(len(crossings) - 1, WINDOW_CYCLES)
    start, end = crossings[-1 - cycles], crossings[-1]
    print(f"window {start:.2f}-{end:.2f} s, {cycles} cross-flow cycles")

    inside = (t >= start) & (t <= end)
    force_inside = (forces["time"] >= start) & (forces["time"] <= end)
    lift = forces["lift_coefficient"][force_inside]
    drag = forces["drag_coefficient"][force_inside]
    ours = {
        "A_y*": 0.5 * (y[inside].max() - y[inside].min()),
        "C_L,rms": float(np.sqrt(np.mean(lift**2))),
        "f_y/f_n": NATURAL_PERIOD / float(np.mean(np.diff(crossings[-1 - cycles :]))),
        "A_x*": 0.5 * (x[inside].max() - x[inside].min()),
        "C_D mean": float(drag.mean()),
    }
    # Table II, grid 3, the grid Verma and De selected
    reference_values = published("Table II, grid 3")
    print(f"{'quantity':10s} {'coupled':>9s} {'Verma & De':>12s} {'difference':>11s}")
    for name, value in ours.items():
        if name in reference_values:
            reference = reference_values[name]
            print(f"{name:10s} {value:9.4f} {reference:12.4f} {100.0 * (value / reference - 1.0):+10.1f}%")
        else:
            print(f"{name:10s} {value:9.4f} {'':>12s} {'(context)':>11s}")


if __name__ == "__main__":
    main()
