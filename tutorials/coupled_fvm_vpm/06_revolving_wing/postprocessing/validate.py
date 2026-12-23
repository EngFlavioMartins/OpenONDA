#!/usr/bin/env python3
"""Compare the lift of the revolving wing with Chen et al. (2020).

Reads forces_history.csv and motion_history.csv of the run in samples/ that setup.py writes with the
same options, gives the lift coefficient C_L = 2 F_z / (rho U^2 b c), U the speed of the radius of
gyration, against the travel of that radius in chords, and compares the case that accelerates over
one chord with the simulation on their finest mesh (figure 2) and, after the acceleration, with the
band of their experiment (figure 7c). The other acceleration distances are printed without a
reference. Runs while the case is writing.

Usage, from the case directory:
    python -m postprocessing.validate [--case-dir DIR] [options of the run]
"""

import argparse
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
REFERENCE = CASE_DIR / "reference_data"
GYRATION_RADIUS = 2.5515  # chords
DEFAULT_SUBSTEPS = 5  # FVM steps in a coupling interval of setup.py
STEADY_START = 1.2  # chords of travel: after the acceleration and its added-mass peak
PEAK_RANGE = (0.5, 1.5)  # chords of travel, round the end of the acceleration
STATIONS = (0.5, 0.9, 1.0, 1.1, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)  # chords of travel


def read(path):
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    # A time written again: the later row
    _, keep = np.unique(data["time"][::-1], return_index=True)
    return data[len(data) - 1 - keep]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--case-dir", type=Path, default=CASE_DIR)
    parser.add_argument("--acceleration-distance", type=float, default=1.0, help="[c]")
    parser.add_argument("--abrupt-ramp", action="store_true", help="a run of that option")
    parser.add_argument("--fvm-substeps", type=int, default=DEFAULT_SUBSTEPS, help="of the run")
    arguments = parser.parse_args()
    distance = arguments.acceleration_distance
    folder = f"acceleration_{distance:g}c" + ("" if arguments.abrupt_ramp else "_rounded")
    if arguments.fvm_substeps != DEFAULT_SUBSTEPS:
        folder += f"_substeps_{arguments.fvm_substeps}"
    samples = arguments.case_dir / "samples" / folder
    forces, motion = read(samples / "forces_history.csv"), read(samples / "motion_history.csv")
    speed = motion["angular_velocity_z"] * GYRATION_RADIUS
    steps = 0.5 * (speed[1:] + speed[:-1]) * np.diff(motion["time"])
    travel = np.interp(forces["time"], motion["time"], np.concatenate(([0.0], np.cumsum(steps))))
    lift = forces["total_force_z"] / (0.5 * 3.0)  # rho = U = c = 1, b = 3
    print(f"record to {travel[-1]:.2f} chords of travel")

    reference = np.genfromtxt(REFERENCE / "chen_2020_fig2_lift.csv", delimiter=",", names=True)
    band = np.genfromtxt(REFERENCE / "chen_2020_fig7c_experiment.csv", delimiter=",", names=True)
    compare = distance == 1.0
    print(f"{'travel':>6s} {'coupled':>8s}" + (f" {'Chen CFD':>9s} {'difference':>11s}" * compare))
    for station in STATIONS:
        if station > travel[-1] + 1.0e-6:
            break
        value = np.interp(station, travel, lift)
        line = f"{station:6.2f} {value:8.3f}"
        if compare:
            published = np.interp(station, reference["travel"], reference["lift_coefficient"])
            line += f" {published:9.3f} {100.0 * (value / published - 1.0):+10.1f}%"
        print(line)
    if not compare or travel[-1] <= STEADY_START:
        return
    for name, distances, values in (
        ("coupled", travel, lift),
        ("Chen CFD", reference["travel"], reference["lift_coefficient"]),
    ):
        near = (distances > PEAK_RANGE[0]) & (distances < min(PEAK_RANGE[1], travel[-1]))
        peak = np.argmax(np.where(near, values, -np.inf))
        print(f"peak at the end of the ramp, {name}: {values[peak]:.3f} at {distances[peak]:.2f} c")
    last = min(travel[-1], reference["travel"][-1])
    grid = np.arange(STEADY_START, last, 0.05)
    ours = np.interp(grid, travel, lift)
    theirs = np.interp(grid, reference["travel"], reference["lift_coefficient"])
    print(
        f"mean over {STEADY_START:g}-{last:.2f} c: {ours.mean():.3f}, Chen CFD {theirs.mean():.3f}"
        f" ({100.0 * (ours.mean() / theirs.mean() - 1.0):+.1f} %), largest difference"
        f" {np.abs(ours - theirs).max():.3f}"
    )
    grid = grid[grid <= band["travel"][-1]]
    ours = np.interp(grid, travel, lift)
    inside = (ours >= np.interp(grid, band["travel"], band["circulatory_lift_low"])) & (
        ours <= np.interp(grid, band["travel"], band["circulatory_lift_high"])
    )
    print(
        f"inside the 3-sigma band of the experiment over {100.0 * inside.mean():.0f} % of"
        f" {STEADY_START:g}-{grid[-1]:.2f} c"
    )


if __name__ == "__main__":
    main()
