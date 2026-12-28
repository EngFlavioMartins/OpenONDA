"""Compare the mean drag and power of the trunk and of each fin with Khalid et al. (2021).

    python -m postprocessing.validate [--case-dir DIR] [--strouhal ST] [--start-periods N]

Averages over the last whole tail beats after the start-up. The drag coefficient is
F_x / (rho U^2 A / 2), negative for thrust, and the power coefficient is the power the part puts
into the fluid over rho U^3 A / 2, both with the published area A of the caudal fin. It also
reads a run that is still writing.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from openonda.signals import read_history

from geometry.fish_body import PARTS
from setup import (
    BODY_LENGTH,
    DENSITY,
    FREESTREAM_VELOCITY,
    STROUHAL_NUMBER,
    run_folder,
    tail_beat_period,
)

CASE_DIR = Path(__file__).resolve().parents[1]
WINDOW_PERIODS = 6


def published_values() -> dict[tuple[str, str], float]:
    """Return the published values by the name of the quantity and of the part."""
    with open(CASE_DIR / "reference_data/khalid_et_al_2021.csv", newline="") as handle:
        return {
            (row["quantity"], row["part"]): float(row["value"]) for row in csv.DictReader(handle)
        }


def read_part(path: Path, part: str) -> np.ndarray:
    """Return the force history of one part of the fish, in the order of time."""
    return read_history(path, patch=f"fish/{part}")


def main() -> None:
    """Print the mean loads of a run beside the published values."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--case-dir", type=Path, default=CASE_DIR, help="folder with samples/")
    parser.add_argument("--strouhal", type=float, default=STROUHAL_NUMBER, help="of the run")
    parser.add_argument(
        "--start-periods",
        type=float,
        default=4.0,
        help="tail beats left out as start-up",
    )
    options = parser.parse_args()
    path = options.case_dir / "samples" / (run_folder(options.strouhal) or "")
    histories = {part: read_part(path / "forces_of_parts.csv", part) for part in PARTS}
    period = tail_beat_period(options.strouhal)
    last = int(histories[PARTS[0]]["time"][-1] / period + 1.0e-9)
    first = max(options.start_periods, last - WINDOW_PERIODS)
    if last - first < 1:
        print(f"no whole period after {options.start_periods:g} periods of start-up yet")
        return

    reference = published_values()
    speed = FREESTREAM_VELOCITY[0]
    area = reference["caudal_fin_area", "caudal_fin"] * BODY_LENGTH**2
    force_scale = 0.5 * DENSITY * speed**2 * area
    print(f"St = {options.strouhal:g}, means over the periods {first:g} to {last}")
    print(f"{'part':<12}{'C_D':>9}{'published':>11}{'C_P':>9}{'published':>11}")
    totals = np.zeros(4)
    for part, history in histories.items():
        beats = history["time"] / period
        window = history[(beats >= first - 1.0e-9) & (beats <= last + 1.0e-9)]
        time = window["time"]
        # The column holds the power that the fluid does on the wall
        drag, power = (
            np.trapezoid(values, time) / (time[-1] - time[0]) / force_scale
            for values in (window["total_force_x"], -window["power"] / speed)
        )
        row = (
            drag,
            reference["drag_coefficient", part],
            power,
            reference["power_coefficient", part],
        )
        totals += row
        print(f"{part:<12}{row[0]:>+9.4f}{row[1]:>+11.4f}{row[2]:>9.4f}{row[3]:>11.4f}")
    print(f"{'fish':<12}{totals[0]:>+9.4f}{totals[1]:>+11.4f}{totals[2]:>9.4f}{totals[3]:>11.4f}")


if __name__ == "__main__":
    main()
