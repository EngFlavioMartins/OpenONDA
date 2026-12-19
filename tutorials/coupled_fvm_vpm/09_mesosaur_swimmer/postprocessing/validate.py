#!/usr/bin/env python3
"""Compare the mean streamwise force and the swimming power with Tytell et al. (2010).

Reads samples/forces_history.csv and averages over the last whole tail-beat periods after the
start-up: the streamwise force coefficient C_x = F_x / (rho U^2 L^2 / 2), positive as drag, and
the power the body puts into the fluid, P = -(power done by the fluid on the wall), on
rho U^3 L^2. At the Strouhal number of self-propulsion St* the mean C_x vanishes; the reference
gives St* and the power coefficient of its lamprey-like swimmer, on the dynamic pressure and the
wetted area of that body, so the power comparison is of the order only. Runs while the case
is writing.

Usage, from the case directory:
    python -m postprocessing.validate [--strouhal ST] [--start-periods N]
"""

import argparse
import csv
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
BODY_LENGTH = 1.0  # m
FREESTREAM_SPEED = 1.0  # m/s
DENSITY = 1.0  # kg/m^3
TAIL_AMPLITUDE = 0.1  # m, a0 + a1 + a2 of the amplitude envelope times L
DEFAULT_STROUHAL = 1.1
REYNOLDS_NUMBER = "300"
WINDOW_PERIODS = 6


def published():
    """Values of reference_data/anguilliform_references.csv at the case Reynolds number."""
    path = CASE_DIR / "reference_data" / "anguilliform_references.csv"
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        row["quantity"]: float(row["value"])
        for row in rows
        if row["reynolds_number"] == REYNOLDS_NUMBER
    }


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
    parser.add_argument("--strouhal", type=float, default=DEFAULT_STROUHAL)
    parser.add_argument(
        "--start-periods", type=float, default=4.0, help="tail-beat periods left out as start-up"
    )
    arguments = parser.parse_args()
    samples = arguments.case_dir / "samples"
    if arguments.strouhal != DEFAULT_STROUHAL:
        samples = samples / f"st_{arguments.strouhal:g}"
    period = 2.0 * TAIL_AMPLITUDE / (arguments.strouhal * FREESTREAM_SPEED)
    forces = read(samples / "forces_history.csv")
    t = forces["time"]
    print(
        f"St = {arguments.strouhal:g}, period {period:.4f} s; record to t = {t[-1] / period:.1f} periods"
    )

    whole = int(np.floor(t[-1] / period + 1.0e-9))
    first = max(arguments.start_periods, whole - WINDOW_PERIODS)
    if whole - first < 1:
        print(f"no whole period after {arguments.start_periods:g} periods of start-up yet")
        return
    window = (t >= first * period - 1.0e-9) & (t <= whole * period + 1.0e-9)
    tw = t[window]

    def mean(values):
        return np.trapezoid(values[window], tw) / (tw[-1] - tw[0])

    force_scale = 0.5 * DENSITY * FREESTREAM_SPEED**2 * BODY_LENGTH**2
    power_scale = DENSITY * FREESTREAM_SPEED**3 * BODY_LENGTH**2
    streamwise = forces["total_force_x"] / force_scale
    lateral = forces["total_force_y"] / force_scale
    power = -forces["power"] / power_scale
    reference = published()
    print(f"window: periods {first:g} to {whole}")
    print(
        f"mean C_x            {mean(streamwise):+.3f}   (zero at St* = {reference['strouhal_zero_net_force']:g})"
    )
    print(f"rms C_y             {np.sqrt(mean(lateral**2)):.3f}")
    print(
        f"mean power P        {mean(power):.4f} rho U^3 L^2   "
        f"(reference power coefficient {reference['power_coefficient']:g} on the wetted area of its body)"
    )


if __name__ == "__main__":
    main()
