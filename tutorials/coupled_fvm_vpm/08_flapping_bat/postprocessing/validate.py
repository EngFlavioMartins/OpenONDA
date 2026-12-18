#!/usr/bin/env python3
"""Compare the lift and drag coefficients with Kumar, Seo and Mittal (2025).

Reads samples/forces_history.csv and averages over the last whole wing-beat periods after the
start-up: the lift coefficient C_L = F_z / (rho U^2 A / 2) and the drag coefficient
C_D = F_x / (rho U^2 A / 2) on the planform area A of both free wings, over the whole cycle, the
downstroke and the upstroke. The forces are those on the whole flyer, torso and head included.
The reference is a bat wing whose kinematics are not public, so the case is bat-like: the
force levels and their downstroke-upstroke split are the comparison, not a point-by-point match.
Runs while the case is writing.

Usage, from the case directory:
    python -m postprocessing.validate [--start-periods N]
"""

import argparse
import csv
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
FREESTREAM_SPEED = 1.0  # m/s
DENSITY = 1.0  # kg/m^3
WING_AREA = 2.66  # m^2, planform area of both free wings
STROUHAL_NUMBER = 0.25
TIP_EXCURSION = 1.04  # m
WINDOW_PERIODS = 4


def published():
    """Values of reference_data/kumar_seo_mittal_2025.csv."""
    path = CASE_DIR / "reference_data" / "kumar_seo_mittal_2025.csv"
    with open(path, newline="") as handle:
        return {row["quantity"]: float(row["value"]) for row in csv.DictReader(handle)}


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
        "--start-periods", type=float, default=2.0, help="wing-beat periods left out as start-up"
    )
    arguments = parser.parse_args()
    frequency = STROUHAL_NUMBER * FREESTREAM_SPEED / TIP_EXCURSION
    period = 1.0 / frequency
    forces = read(arguments.case_dir / "samples" / "forces_history.csv")
    t = forces["time"]
    print(f"period {period:.4f} s; record to t = {t[-1] / period:.1f} periods")

    whole = int(np.floor(t[-1] / period + 1.0e-9))
    first = max(arguments.start_periods, whole - WINDOW_PERIODS)
    if whole - first < 1:
        print(f"no whole period after {arguments.start_periods:g} periods of start-up yet")
        return
    window = (t >= first * period - 1.0e-9) & (t <= whole * period + 1.0e-9)
    tw = t[window]
    scale = 0.5 * DENSITY * FREESTREAM_SPEED**2 * WING_AREA
    lift = forces["total_force_z"][window] / scale
    drag = forces["total_force_x"][window] / scale
    # The flap angle follows sin(2 pi f t), so the wing moves down while its rate is negative.
    down = np.cos(2.0 * np.pi * frequency * tw) < 0.0

    def mean(values, mask):
        if mask.sum() < 2:
            return float("nan")
        return np.trapezoid(values[mask], tw[mask]) / (tw[mask][-1] - tw[mask][0])

    everything = np.ones_like(down)
    reference = published()
    print(f"window: periods {first:g} to {whole}")
    for label, mask, key in (
        ("cycle", everything, "mean"),
        ("downstroke", down, "downstroke"),
        ("upstroke", ~down, "upstroke"),
    ):
        print(
            f"{label:<11} C_L {mean(lift, mask):+.2f} (reference {reference[key + '_lift_coefficient']:.2f})"
            f"   C_D {mean(drag, mask):+.2f} (reference {reference[key + '_drag_coefficient']:.2f})"
        )


if __name__ == "__main__":
    main()
