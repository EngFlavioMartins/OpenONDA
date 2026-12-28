"""Compare the mean streamwise force and the swimming power with published swimmers.

    python -m postprocessing.validate [--case-dir DIR] [--strouhal ST] [--start-periods N]

Averages over the last whole tail beats after the start-up: the streamwise force coefficient
C_x = F_x / (rho U^2 L^2 / 2), positive as drag, and the power the body puts into the fluid on
rho U^3 L^2. At the Strouhal number of self-propulsion St* the mean C_x vanishes. The references
give St* of lamprey-like swimmers at Reynolds numbers below and above that of the case, and a power
coefficient on the wetted area of that body, so the powers can only be compared in order of
magnitude. It also reads a run that is still writing.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from openonda.signals import read_history

from setup import (
    BODY_LENGTH,
    DENSITY,
    FREESTREAM_VELOCITY,
    REYNOLDS_NUMBER,
    STROUHAL_NUMBER,
    run_folder,
    tail_beat_period,
)

CASE_DIR = Path(__file__).resolve().parents[1]
WINDOW_PERIODS = 6


def published_values(quantity: str) -> str:
    """Return the published values of a quantity with their Reynolds numbers, as text."""
    with open(CASE_DIR / "reference_data/anguilliform_references.csv", newline="") as handle:
        return ", ".join(
            f"{float(row['value']):g} at Re {row['reynolds_number']}"
            for row in csv.DictReader(handle)
            if row["quantity"] == quantity
        )


def main() -> None:
    """Print the mean loads of a run beside the published values."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--case-dir", type=Path, default=CASE_DIR, help="folder with samples/")
    parser.add_argument("--strouhal", type=float, default=STROUHAL_NUMBER, help="of the run")
    parser.add_argument(
        "--start-periods", type=float, default=4.0, help="tail beats left out as start-up"
    )
    options = parser.parse_args()
    samples = options.case_dir / "samples" / (run_folder(options.strouhal) or "")
    forces = read_history(samples / "forces_history.csv")
    period = tail_beat_period(options.strouhal)
    beats = forces["time"] / period
    print(
        f"Re = {REYNOLDS_NUMBER:g}, St = {options.strouhal:g}, period {period:.4f} s;"
        f" record to t = {beats[-1]:.1f} periods"
    )

    last = int(beats[-1] + 1.0e-9)
    first = max(options.start_periods, last - WINDOW_PERIODS)
    if last - first < 1:
        print(f"no whole period after {options.start_periods:g} periods of start-up yet")
        return
    window = forces[(beats >= first - 1.0e-9) & (beats <= last + 1.0e-9)]

    def mean(values: np.ndarray) -> float:
        return np.trapezoid(values, window["time"]) / (window["time"][-1] - window["time"][0])

    speed = FREESTREAM_VELOCITY[0]
    force_scale = 0.5 * DENSITY * speed**2 * BODY_LENGTH**2
    streamwise = mean(window["total_force_x"] / force_scale)
    lateral = np.sqrt(mean((window["total_force_y"] / force_scale) ** 2))
    # The column holds the power that the fluid does on the wall
    power = mean(-window["power"] / (DENSITY * speed**3 * BODY_LENGTH**2))
    print(f"window: periods {first:g} to {last}")
    print(
        f"mean C_x            {streamwise:+.3f}"
        f"   (zero at St* = {published_values('strouhal_zero_net_force')})"
    )
    print(f"rms C_y             {lateral:.3f}")
    print(
        f"mean power P        {power:.4f} rho U^3 L^2"
        f"   (reference power coefficient {published_values('power_coefficient')},"
        " on the wetted area of its body)"
    )


if __name__ == "__main__":
    main()
