#!/usr/bin/env python3
"""Compare the fixed tandem cylinders with Papaioannou et al. (2006), table 2, over the latest cycles.

Reads samples/fixed/<cylinder>/forces_history.csv and, over the whole cycles of the downstream lift
after the start-up, gives the mean drag coefficient of each cylinder and the Strouhal number f D/U
of each lift (from the mean period between up-crossings), against their table at Re = 500 and
P/D = 5 (N_z = 64). Runs while the case is writing, so the comparison can be followed as the run
goes; the numbers settle once the shedding is periodic.

Usage, from the case directory:
    python -m postprocessing.validate [--case-dir DIR] [--start-time T]
"""

import argparse
import csv
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
DIAMETER = 1.0  # m
SPEED = 1.0  # m/s
# Our names of the quantities of reference_data/published_values.csv
QUANTITIES = {
    "C_D upstream": "C_D,upstream",
    "C_D downstream": "C_D,downstream",
    "St upstream": "St",
    "St downstream": "St",
}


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


def crossings(t, signal):
    centred = signal - signal.mean()
    up = np.flatnonzero((centred[:-1] < 0.0) & (centred[1:] >= 0.0))
    return t[up] - centred[up] * (t[up + 1] - t[up]) / (centred[up + 1] - centred[up])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case-dir", type=Path, default=CASE_DIR)
    parser.add_argument("--start-time", type=float, default=48.0, help="start-up left out [s]")
    arguments = parser.parse_args()
    samples = arguments.case_dir / "samples" / "fixed"
    forces = {name: read(samples / name / "forces_history.csv") for name in ("upstream", "downstream")}
    t_down = forces["downstream"]["time"]
    print(f"record to t = {t_down[-1]:.2f} s")
    after = t_down >= arguments.start_time
    cycles = crossings(t_down[after], forces["downstream"]["lift_coefficient"][after])
    if len(cycles) < 2:
        print(f"no whole cycle of the downstream lift after {arguments.start_time:g} s yet")
        return
    start, end = cycles[0], cycles[-1]
    print(f"window {start:.2f}-{end:.2f} s, {len(cycles) - 1} cycles of the downstream lift")
    ours = {}
    for name, data in forces.items():
        inside = (data["time"] >= start) & (data["time"] <= end)
        ours[f"C_D {name}"] = float(data["drag_coefficient"][inside].mean())
        ups = crossings(data["time"][inside], data["lift_coefficient"][inside])
        ours[f"St {name}"] = DIAMETER / (SPEED * float(np.mean(np.diff(ups)))) if len(ups) > 1 else float("nan")
    print(f"{'quantity':15s} {'coupled':>9s} {'Papaioannou':>12s} {'difference':>11s}")
    # Table 2 with 64 Fourier planes, Re = 500, P/D = 5
    reference_values = published("N_z = 64")
    for name, value in ours.items():
        reference = reference_values[QUANTITIES[name]]
        print(f"{name:15s} {value:9.4f} {reference:12.4f} {100.0 * (value / reference - 1.0):+10.1f}%")


if __name__ == "__main__":
    main()
