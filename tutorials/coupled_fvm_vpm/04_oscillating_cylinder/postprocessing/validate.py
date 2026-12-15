#!/usr/bin/env python3
"""Compare the cross-flow response with Zhao et al. (2014).

Reads forces_history.csv and motion_history.csv of samples/<run>/, finds the cycles of the cross-flow
displacement from its up-crossings, and over the last cycles after the start-up (at most twelve)
gives the mean amplitude of the cycles A_y, f_y/f_n and the rms lift against their table 1 and
figure 13, the largest amplitude against Mishra et al. (2024), whose cylinder is slightly heavier,
and the mean drag for context. The lift phase and the energy balance of the cycles check the load
that drives the structure. Runs while the case is writing, so the comparison can be followed as
the run goes; the numbers settle once the response is periodic.

Usage, from the case directory:
    python -m postprocessing.validate [--case-dir DIR] [--run span_9.6D] [--start-periods N]
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from postprocessing.energy import cycle_energy, lift_phase

CASE_DIR = Path(__file__).resolve().parents[1]
NATURAL_PERIOD = 7.0  # s, U_r D / U
DIAMETER = 1.0  # m
MASS_RATIO = 2.0  # 4 m / (rho pi D^2 L)
DAMPING_RATIO = 0.0
WINDOW_CYCLES = 12


def published():
    """Values and sources of reference_data/published_values.csv by quantity."""
    with open(CASE_DIR / "reference_data" / "published_values.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {row["quantity"]: (float(row["value"]), row["source"]) for row in rows}


def read(path):
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    _, keep = np.unique(
        data["time"][::-1], return_index=True
    )  # a time written again: the later row
    return data[len(data) - 1 - keep]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--case-dir", type=Path, default=CASE_DIR)
    parser.add_argument(
        "--start-periods", type=float, default=4.0, help="natural periods left out as start-up"
    )
    parser.add_argument("--run", default="span_9.6D", help="folder of samples/")
    arguments = parser.parse_args()
    samples = arguments.case_dir / "samples" / arguments.run
    forces, motion = read(samples / "forces_history.csv"), read(samples / "motion_history.csv")
    t, y = motion["time"], motion["displacement_y"] / DIAMETER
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
    edges = crossings[-1 - cycles :]
    spans = [y[(t >= a) & (t <= b)] for a, b in zip(edges[:-1], edges[1:], strict=True)]
    ours = {
        "A_y": float(np.mean([0.5 * (part.max() - part.min()) for part in spans])),
        "C_L,rms": float(np.sqrt(np.mean(lift**2))),
        "f_y/f_n": NATURAL_PERIOD / float(np.mean(np.diff(edges))),
        "A_max": float(np.abs(y[inside] - y[inside].mean()).max()),
        "C_D mean": float(drag.mean()),
    }
    reference_values = published()
    print(f"{'quantity':10s} {'coupled':>9s} {'published':>12s} {'difference':>11s}  source")
    for name, value in ours.items():
        if name in reference_values:
            reference, source = reference_values[name]
            print(
                f"{name:10s} {value:9.4f} {reference:12.4f} {100.0 * (value / reference - 1.0):+10.1f}%  {source}"
            )
        else:
            print(f"{name:10s} {value:9.4f} {'':>12s} {'(context)':>11s}")

    # Without damping a periodic response needs a lift in phase or antiphase with the displacement
    lift_at_motion = np.interp(t[inside], forces["time"], forces["lift_coefficient"])
    phase = lift_phase(t[inside], y[inside], lift_at_motion, 1.0 / float(np.mean(np.diff(edges))))
    energy = cycle_energy(motion, forces, edges, NATURAL_PERIOD, MASS_RATIO, DAMPING_RATIO)
    print(f"lift leads the displacement by {phase:.1f} deg")
    print(
        f"per cycle, in stored energies: work of the lift {energy[:, 0].mean():+.4f}, "
        f"largest residual {np.abs(energy[:, 1]).max():.4f}"
    )


if __name__ == "__main__":
    main()
