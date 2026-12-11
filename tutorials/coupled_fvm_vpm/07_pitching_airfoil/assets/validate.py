#!/usr/bin/env python3
"""Compare the run with case C090 of Moriche et al. (2017), table 1, over its latest double periods.

Reads samples/forces_history.csv and, over the last whole double periods after the start-up (the
flow of C090 repeats every two motion periods), gives the mean and the rms of the fluctuation
(standard deviation, their eq. 8) of the thrust coefficient c_t = -C_D and of the lift coefficient
c_l = C_L, against their table. Runs while the case is writing, so the comparison can be followed
as the run goes; the numbers settle once the flow is periodic.

Usage, from the case directory:
    python -m assets.validate [--case-dir DIR] [--start-periods N]
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
PERIOD = 2.0 * math.pi / 1.41  # s, k = 2 pi f c / U = 1.41
# Our names of the quantities of assets/published_values.csv
QUANTITIES = {
    "c_t mean": "mean thrust coefficient",
    "c_t rms": "rms thrust coefficient",
    "c_l mean": "mean lift coefficient",
    "c_l rms": "rms lift coefficient",
}


def published(match):
    """Values of assets/published_values.csv by quantity, from the rows whose location holds
    ``match``."""
    with open(Path(__file__).resolve().parent / "published_values.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {row["quantity"]: float(row["value"]) for row in rows if match in row["location"]}


def read(path):
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    _, keep = np.unique(data["time"][::-1], return_index=True)  # a time written again: the later row
    return data[len(data) - 1 - keep]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case-dir", type=Path, default=CASE_DIR)
    parser.add_argument("--start-periods", type=float, default=3.0, help="periods left out as start-up")
    arguments = parser.parse_args()
    forces = read(arguments.case_dir / "samples" / "forces_history.csv")
    t = forces["time"]
    print(f"record to t = {t[-1]:.2f} s = {t[-1] / PERIOD:.2f} motion periods")
    double_periods = math.floor((t[-1] / PERIOD - arguments.start_periods) / 2.0 + 1e-6)
    if double_periods < 1:
        print(f"no whole double period after {arguments.start_periods:g} periods yet")
        return
    # The window ends on the last whole period of the record and holds whole double periods
    end = math.floor(t[-1] / PERIOD + 1e-6) * PERIOD
    start = end - 2.0 * double_periods * PERIOD
    inside = (t >= start - 1e-9) & (t < end - 1e-9)
    thrust = -forces["drag_coefficient"][inside]
    lift = forces["lift_coefficient"][inside]
    ours = {
        "c_t mean": float(thrust.mean()),
        "c_t rms": float(thrust.std()),
        "c_l mean": float(lift.mean()),
        "c_l rms": float(lift.std()),
    }
    print(f"window {start:.2f}-{end:.2f} s, {double_periods} double periods ({inside.sum()} samples)")
    print(f"{'quantity':10s} {'coupled':>9s} {'Moriche':>9s} {'difference':>11s}")
    reference_values = published("Table 1")
    for name, value in ours.items():
        reference = reference_values[QUANTITIES[name]]
        print(f"{name:10s} {value:9.4f} {reference:9.4f} {value - reference:+11.4f}")


if __name__ == "__main__":
    main()
