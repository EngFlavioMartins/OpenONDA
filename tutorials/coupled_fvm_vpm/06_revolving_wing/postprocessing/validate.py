"""Compare the lift of the revolving wing with Chen et al. (2020).

    python -m postprocessing.validate [--case-dir DIR] [options of the run]

The run in samples/ is the one that setup.py writes with the same options. The lift coefficient is
C_L = 2 F_z / (rho U^2 b c), U the speed of the radius of gyration, against the travel of that
radius in chords. The case that accelerates over one chord is compared with the simulation on
their finest mesh (figure 2) and, after the acceleration, with the band of their experiment
(figure 7c). The other acceleration distances are printed without a reference. It also reads a run
that is still writing.
"""

import argparse
from pathlib import Path

import numpy as np

from openonda.signals import read_history

from setup import FVM_SUBSTEPS, variant_name

CASE_DIR = Path(__file__).resolve().parents[1]
REFERENCE = CASE_DIR / "reference_data"
GYRATION_RADIUS = 2.5515  # chords
STEADY_START = 1.2  # chords of travel: after the acceleration and its added-mass peak
PEAK_RANGE = (0.5, 1.5)  # chords of travel, round the end of the acceleration
STATIONS = (0.5, 0.9, 1.0, 1.1, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)  # chords of travel


def lift_history(samples: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return the travel in chords and the lift coefficient of a run."""
    forces = read_history(samples / "forces_history.csv")
    motion = read_history(samples / "motion_history.csv")
    speed = motion["angular_velocity_z"] * GYRATION_RADIUS
    steps = 0.5 * (speed[1:] + speed[:-1]) * np.diff(motion["time"])
    travelled = np.concatenate(([0.0], np.cumsum(steps)))
    travel = np.interp(forces["time"], motion["time"], travelled)
    return travel, forces["total_force_z"] / (0.5 * 3.0)  # rho = U = c = 1, b = 3


def print_stations(travel: np.ndarray, lift: np.ndarray, reference: np.ndarray | None) -> None:
    """Print the lift at STATIONS, beside the published one where ``reference`` is given."""
    print(f"{'travel':>6s} {'coupled':>8s}", end="")
    print("" if reference is None else f" {'Chen CFD':>9s} {'difference':>11s}")
    for station in STATIONS:
        if station > travel[-1] + 1.0e-6:
            break
        value = np.interp(station, travel, lift)
        line = f"{station:6.2f} {value:8.3f}"
        if reference is not None:
            published = np.interp(station, reference["travel"], reference["lift_coefficient"])
            line += f" {published:9.3f} {100.0 * (value / published - 1.0):+10.1f}%"
        print(line)


def print_peak(name: str, travel: np.ndarray, lift: np.ndarray, end: float) -> None:
    """Print the largest lift near the end of the acceleration."""
    near = (travel > PEAK_RANGE[0]) & (travel < min(PEAK_RANGE[1], end))
    peak = np.argmax(np.where(near, lift, -np.inf))
    print(f"peak at the end of the ramp, {name}: {lift[peak]:.3f} at {travel[peak]:.2f} c")


def print_steady_lift(travel: np.ndarray, lift: np.ndarray, reference: np.ndarray) -> None:
    """Compare the lift at constant speed with the published simulation and experiment."""
    band = read_reference("chen_2020_fig7c_experiment.csv")
    end = min(travel[-1], reference["travel"][-1])
    grid = np.arange(STEADY_START, end, 0.05)
    ours = np.interp(grid, travel, lift)
    theirs = np.interp(grid, reference["travel"], reference["lift_coefficient"])
    print(
        f"mean over {STEADY_START:g}-{end:.2f} c: {ours.mean():.3f}, Chen CFD {theirs.mean():.3f}"
        f" ({100.0 * (ours.mean() / theirs.mean() - 1.0):+.1f} %), largest difference"
        f" {np.abs(ours - theirs).max():.3f}"
    )
    measured = grid <= band["travel"][-1]
    grid, ours = grid[measured], ours[measured]
    low = np.interp(grid, band["travel"], band["circulatory_lift_low"])
    high = np.interp(grid, band["travel"], band["circulatory_lift_high"])
    share = 100.0 * np.mean((ours >= low) & (ours <= high))
    print(
        f"inside the 3-sigma band of the experiment over {share:.0f} % of"
        f" {STEADY_START:g}-{grid[-1]:.2f} c"
    )


def read_reference(name: str) -> np.ndarray:
    """Return a table of reference_data/."""
    return np.genfromtxt(REFERENCE / name, delimiter=",", names=True)


def main() -> None:
    """Print the lift of the run that the command line describes."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--case-dir", type=Path, default=CASE_DIR, help="folder with samples/")
    parser.add_argument("--acceleration-distance", type=float, default=1.0, help="[c]")
    parser.add_argument("--abrupt-ramp", action="store_true", help="a run of that option")
    parser.add_argument("--fvm-substeps", type=int, default=FVM_SUBSTEPS, help="of the run")
    options = parser.parse_args()
    folder = variant_name(options.acceleration_distance, options.abrupt_ramp, options.fvm_substeps)
    travel, lift = lift_history(options.case_dir / "samples" / folder)
    print(f"record to {travel[-1]:.2f} chords of travel")

    if options.acceleration_distance != 1.0:
        print_stations(travel, lift, None)
        return
    reference = read_reference("chen_2020_fig2_lift.csv")
    print_stations(travel, lift, reference)
    if travel[-1] > STEADY_START:
        print_peak("coupled", travel, lift, travel[-1])
        print_peak("Chen CFD", reference["travel"], reference["lift_coefficient"], travel[-1])
        print_steady_lift(travel, lift, reference)


if __name__ == "__main__":
    main()
