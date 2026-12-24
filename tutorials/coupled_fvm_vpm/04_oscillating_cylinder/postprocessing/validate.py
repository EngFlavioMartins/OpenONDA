"""Compare the cross-flow response with Zhao et al. (2014).

    python -m postprocessing.validate [--case-dir DIR] [--run span_9.6D] [--start-periods N]

The cycles of the cross-flow displacement start where it rises through its mean. Over the whole
cycles after the start-up this gives the mean amplitude of the cycles A_y, f_y/f_n and the rms lift
against their table 1 and figure 13, the largest amplitude against Mishra et al. (2024), whose
cylinder is slightly heavier, and the mean drag for context. The lift phase and the energy balance
of the cycles check the load that drives the structure. It also reads a run that is still writing;
the numbers settle once the response is periodic.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from openonda.signals import read_history, upward_crossings
from openonda.vibration import cycle_amplitudes, cycle_energy, lift_phase

CASE_DIR = Path(__file__).resolve().parents[1]
NATURAL_PERIOD = 7.0  # s, U_r D / U
DIAMETER = 1.0  # m
MASS_RATIO = 2.0  # 4 m / (rho pi D^2 L)
DAMPING_RATIO = 0.0  # b / (2 sqrt(k m))


def published() -> dict[str, tuple[float, str]]:
    """Return the value and the source of each quantity in published_values.csv."""
    with open(CASE_DIR / "reference_data/published_values.csv", newline="") as handle:
        return {
            row["quantity"]: (float(row["value"]), row["source"]) for row in csv.DictReader(handle)
        }


def response(motion: np.ndarray, forces: np.ndarray, edges: np.ndarray) -> dict[str, float]:
    """Return the amplitudes, the frequency and the loads over the cycles between ``edges``."""
    y = motion["displacement_y"] / DIAMETER
    moving = (motion["time"] >= edges[0]) & (motion["time"] <= edges[-1])
    loaded = (forces["time"] >= edges[0]) & (forces["time"] <= edges[-1])
    return {
        "A_y": np.mean(cycle_amplitudes(motion["time"], y, edges)),
        "C_L,rms": np.sqrt(np.mean(forces["lift_coefficient"][loaded] ** 2)),
        "f_y/f_n": NATURAL_PERIOD / np.mean(np.diff(edges)),
        "A_max": np.abs(y[moving] - y[moving].mean()).max(),
        "C_D mean": forces["drag_coefficient"][loaded].mean(),
    }


def print_comparison(computed: dict[str, float]) -> None:
    """Print the computed quantities beside the published ones."""
    reference_values = published()
    print(f"{'quantity':10s} {'coupled':>9s} {'published':>12s} {'difference':>11s}  source")
    for name, value in computed.items():
        if name in reference_values:
            reference, source = reference_values[name]
            difference = 100.0 * (value / reference - 1.0)
            print(f"{name:10s} {value:9.4f} {reference:12.4f} {difference:+10.1f}%  {source}")
        else:
            print(f"{name:10s} {value:9.4f} {'':>12s} {'(context)':>11s}")


def print_load_check(motion: np.ndarray, forces: np.ndarray, edges: np.ndarray) -> None:
    """Print the phase of the lift and the energy balance of the cycles.

    Without damping a periodic response needs a lift in phase or in antiphase with the motion.
    """
    time = motion["time"]
    inside = (time >= edges[0]) & (time <= edges[-1])
    lift = np.interp(time[inside], forces["time"], forces["lift_coefficient"])
    displacement = motion["displacement_y"][inside] / DIAMETER
    phase = lift_phase(time[inside], displacement, lift, 1.0 / np.mean(np.diff(edges)))
    energy = cycle_energy(
        motion,
        forces,
        edges,
        natural_period=NATURAL_PERIOD,
        mass_ratio=MASS_RATIO,
        damping_ratio=DAMPING_RATIO,
    )
    print(f"lift leads the displacement by {phase:.1f} deg")
    print(
        f"per cycle, in stored energies: work of the lift {energy[:, 0].mean():+.4f}, "
        f"largest residual {np.abs(energy[:, 1]).max():.4f}"
    )


def main() -> None:
    """Print the response of the run named on the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--case-dir", type=Path, default=CASE_DIR, help="folder with samples/")
    parser.add_argument(
        "--start-periods", type=float, default=8.0, help="natural periods left out as start-up"
    )
    parser.add_argument("--run", default="span_9.6D", help="folder of samples/")
    options = parser.parse_args()
    samples = options.case_dir / "samples" / options.run
    forces = read_history(samples / "forces_history.csv")
    motion = read_history(samples / "motion_history.csv")
    end = motion["time"][-1]
    print(f"record to t = {end:.2f} s = {end / NATURAL_PERIOD:.1f} natural periods")

    edges = upward_crossings(
        motion["time"], motion["displacement_y"], start=options.start_periods * NATURAL_PERIOD
    )
    if len(edges) < 2:
        print(f"no whole cross-flow cycle after {options.start_periods:g} natural periods yet")
        return
    print(f"window {edges[0]:.2f}-{edges[-1]:.2f} s, {len(edges) - 1} cross-flow cycles")
    print_comparison(response(motion, forces, edges))
    print_load_check(motion, forces, edges)


if __name__ == "__main__":
    main()
