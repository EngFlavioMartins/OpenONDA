#!/usr/bin/env python3
"""Compare the amplitude of the downstream cylinder with Carmo et al. (2011), figure 18(a).

Reads samples/<run>/<cylinder>/forces_history.csv and samples/<run>/downstream/motion_history.csv,
finds the cycles of the displacement from its up-crossings and gives, over the latest cycles after
the start-up (at most twelve), the mean amplitude A_y against the figure, and for context the
largest amplitude, f_y/f_n, the rms lift of the downstream cylinder and the mean drag of both,
which the paper does not report in three dimensions. The lift phase and the energy balance of the
cycles check the load that drives the structure. Runs while the case is writing.

Usage, from the case directory:
    python -m postprocessing.validate [--run span_12D/ur_6] [--start-periods N]
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from postprocessing.energy import cycle_energy, lift_phase

CASE_DIR = Path(__file__).resolve().parents[1]
WINDOW_CYCLES = 12
MASS_RATIO = 2.0  # 4 m / (rho pi D^2 L)
DAMPING_RATIO = 0.007


def published(reduced_velocity):
    """The published amplitude at ``reduced_velocity``, or None."""
    name = "A_y" if reduced_velocity == 6.0 else f"A_y,U_r={reduced_velocity:g}"
    with open(CASE_DIR / "reference_data" / "published_values.csv", newline="") as handle:
        return next(
            (float(r["value"]) for r in csv.DictReader(handle) if r["quantity"] == name), None
        )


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
    parser.add_argument("--run", default="span_12D/ur_6", help="folder of samples/")
    parser.add_argument(
        "--start-periods", type=float, default=8.0, help="natural periods left out as start-up"
    )
    arguments = parser.parse_args()
    samples = arguments.case_dir / "samples" / arguments.run
    period = float(arguments.run.rsplit("ur_", 1)[1])  # s, U_r D / U with D = U = 1
    motion = read(samples / "downstream" / "motion_history.csv")
    forces = {
        name: read(samples / name / "forces_history.csv") for name in ("upstream", "downstream")
    }
    t, y = motion["time"], motion["displacement_y"]
    print(f"record to t = {t[-1]:.2f} s = {t[-1] / period:.1f} natural periods")

    after = t >= arguments.start_periods * period
    centred = y - y[after].mean() if after.any() else y
    up = np.flatnonzero((centred[:-1] < 0.0) & (centred[1:] >= 0.0) & after[1:])
    crossings = t[up] - centred[up] * (t[up + 1] - t[up]) / (centred[up + 1] - centred[up])
    if len(crossings) < 2:
        print(f"no whole cycle after {arguments.start_periods:g} natural periods yet")
        return
    edges = crossings[-1 - min(len(crossings) - 1, WINDOW_CYCLES) :]
    print(f"window {edges[0]:.2f}-{edges[-1]:.2f} s, {len(edges) - 1} cycles")
    cycles = [y[(t >= a) & (t <= b)] for a, b in zip(edges[:-1], edges[1:], strict=True)]
    amplitude = float(np.mean([0.5 * (part.max() - part.min()) for part in cycles]))
    reference = published(period)
    if reference is None:
        print(f"A_y          {amplitude:8.4f}   (no published value at this reduced velocity)")
    else:
        difference = 100.0 * (amplitude / reference - 1.0)
        print(f"A_y          {amplitude:8.4f}   Carmo et al. {reference:.2f}   {difference:+.1f}%")
    inside = {k: f[(f["time"] >= edges[0]) & (f["time"] <= edges[-1])] for k, f in forces.items()}
    context = {
        "A_max": max(0.5 * (part.max() - part.min()) for part in cycles),
        "f_y/f_n": period / float(np.mean(np.diff(edges))),
        "C_L,rms down": float(np.std(inside["downstream"]["lift_coefficient"])),
        "C_D up": float(inside["upstream"]["drag_coefficient"].mean()),
        "C_D down": float(inside["downstream"]["drag_coefficient"].mean()),
    }
    for name, value in context.items():
        print(f"{name:12s} {value:8.4f}   (context)")

    window = (t >= edges[0]) & (t <= edges[-1])
    down = forces["downstream"]
    lift = np.interp(t[window], down["time"], down["lift_coefficient"])
    phase = lift_phase(t[window], y[window], lift, 1.0 / float(np.mean(np.diff(edges))))
    energy = cycle_energy(motion, down, edges, period, MASS_RATIO, DAMPING_RATIO)
    print(f"lift leads the displacement by {phase:.1f} deg")
    print(
        f"per cycle, in stored energies: work of the lift {energy[:, 0].mean():+.4f}, "
        f"largest residual {np.abs(energy[:, 1]).max():.4f}"
    )


if __name__ == "__main__":
    main()
