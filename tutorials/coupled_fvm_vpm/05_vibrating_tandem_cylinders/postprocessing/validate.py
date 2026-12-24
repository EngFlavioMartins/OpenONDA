"""Compare the amplitude of the downstream cylinder with Carmo et al. (2011), figure 18(a).

    python -m postprocessing.validate [--case-dir DIR] [--run span_12D/ur_6] [--start-periods N]

The cycles of the displacement start where it rises through its mean. Over the whole cycles after
the start-up this gives the mean amplitude A_y against the figure and, for context, the largest
amplitude, f_y/f_n, the rms lift of the downstream cylinder and the mean drag of both, which the
paper does not report in three dimensions. The lift phase and the energy balance of the cycles
check the load that drives the structure. It also reads a run that is still writing.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from openonda.signals import read_history, upward_crossings
from openonda.vibration import cycle_amplitudes, cycle_energy, lift_phase

CASE_DIR = Path(__file__).resolve().parents[1]
MASS_RATIO = 2.0  # 4 m / (rho pi D^2 L)
DAMPING_RATIO = 0.007  # b / (2 sqrt(k m))


def published_amplitude(reduced_velocity: float) -> float | None:
    """Return the published amplitude in D at a reduced velocity, or None."""
    name = "A_y" if reduced_velocity == 6.0 else f"A_y,U_r={reduced_velocity:g}"
    with open(CASE_DIR / "reference_data/published_values.csv", newline="") as handle:
        values = {row["quantity"]: float(row["value"]) for row in csv.DictReader(handle)}
    return values.get(name)


def print_amplitudes(amplitudes: np.ndarray, reduced_velocity: float) -> None:
    """Print the mean amplitude of the cycles beside the published one."""
    amplitude, reference = np.mean(amplitudes), published_amplitude(reduced_velocity)
    if reference is None:
        print(f"A_y          {amplitude:8.4f}   (no published value at this reduced velocity)")
    else:
        difference = 100.0 * (amplitude / reference - 1.0)
        print(f"A_y          {amplitude:8.4f}   Carmo et al. {reference:.2f}   {difference:+.1f}%")
    print(f"{'A_max':12s} {np.max(amplitudes):8.4f}   (context)")


def print_loads(
    upstream: np.ndarray, downstream: np.ndarray, edges: np.ndarray, natural_period: float
) -> None:
    """Print the frequency and the loads of both cylinders over the cycles."""
    up, down = (
        forces[(forces["time"] >= edges[0]) & (forces["time"] <= edges[-1])]
        for forces in (upstream, downstream)
    )
    context = {
        "f_y/f_n": natural_period / np.mean(np.diff(edges)),
        "C_L,rms down": np.std(down["lift_coefficient"]),
        "C_D up": up["drag_coefficient"].mean(),
        "C_D down": down["drag_coefficient"].mean(),
    }
    for name, value in context.items():
        print(f"{name:12s} {value:8.4f}   (context)")


def print_load_check(
    motion: np.ndarray, forces: np.ndarray, edges: np.ndarray, natural_period: float
) -> None:
    """Print the phase of the lift and the energy balance of the cycles."""
    time = motion["time"]
    inside = (time >= edges[0]) & (time <= edges[-1])
    lift = np.interp(time[inside], forces["time"], forces["lift_coefficient"])
    phase = lift_phase(
        time[inside], motion["displacement_y"][inside], lift, 1.0 / np.mean(np.diff(edges))
    )
    energy = cycle_energy(
        motion,
        forces,
        edges,
        natural_period=natural_period,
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
    parser.add_argument("--run", default="span_12D/ur_6", help="folder of samples/")
    parser.add_argument(
        "--start-periods", type=float, default=8.0, help="natural periods left out as start-up"
    )
    options = parser.parse_args()
    samples = options.case_dir / "samples" / options.run
    natural_period = float(options.run.rsplit("ur_", 1)[1])  # s, U_r D / U with D = U = 1
    motion = read_history(samples / "downstream/motion_history.csv")
    upstream, downstream = (
        read_history(samples / name / "forces_history.csv") for name in ("upstream", "downstream")
    )
    time, displacement = motion["time"], motion["displacement_y"]
    print(f"record to t = {time[-1]:.2f} s = {time[-1] / natural_period:.1f} natural periods")

    edges = upward_crossings(time, displacement, start=options.start_periods * natural_period)
    if len(edges) < 2:
        print(f"no whole cycle after {options.start_periods:g} natural periods yet")
        return
    print(f"window {edges[0]:.2f}-{edges[-1]:.2f} s, {len(edges) - 1} cycles")
    print_amplitudes(cycle_amplitudes(time, displacement, edges), natural_period)
    print_loads(upstream, downstream, edges, natural_period)
    print_load_check(motion, downstream, edges, natural_period)


if __name__ == "__main__":
    main()
