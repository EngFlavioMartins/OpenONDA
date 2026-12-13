#!/usr/bin/env python3
"""Velocity profiles and skin friction of the run against the Blasius solution.

Reads solution/profiles.csv and solution/cf.csv, written at the end of the run, and prints the
largest difference |u/U - f'(eta)| inside the layer (eta <= 6) at each station and the deviation
of the friction from 0.664/sqrt(Re_x) on 0.2 < x/L < 0.95.

Run from the case directory: python -m postprocessing.blasius [--Re 1e4]
"""

import argparse
from pathlib import Path

import numpy as np

from postprocessing.output_files import read_csv_columns

SOLUTION_DIR = Path(__file__).resolve().parents[1] / "solution"
FREESTREAM_SPEED = 1.0  # m/s
PLATE_LENGTH = 1.0  # m


def blasius_solution(eta_max=10.0, n_steps=2000):
    """u/U = f'(eta) of f''' + f f''/2 = 0, f(0) = f'(0) = 0, f''(0) = 0.332057, by RK4."""

    def rhs(state):
        f, fp, fpp = state
        return np.array([fp, fpp, -0.5 * f * fpp])

    h = eta_max / n_steps
    state = np.array([0.0, 0.0, 0.332057])
    eta = np.linspace(0.0, eta_max, n_steps + 1)
    fprime = np.zeros(n_steps + 1)
    for i in range(n_steps):
        k1 = rhs(state)
        k2 = rhs(state + 0.5 * h * k1)
        k3 = rhs(state + 0.5 * h * k2)
        k4 = rhs(state + h * k3)
        state = state + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        fprime[i + 1] = state[1]
    return eta, fprime


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--Re", type=float, default=1e4, help="Reynolds number U L / nu")
    viscosity = FREESTREAM_SPEED * PLATE_LENGTH / parser.parse_args().Re

    profiles = read_csv_columns(SOLUTION_DIR / "profiles.csv")
    eta_reference, fprime_reference = blasius_solution()
    largest = 0.0
    for station in sorted(set(profiles["station"])):
        selected = profiles["station"] == station
        y, u = profiles["position_y"][selected], profiles["velocity_x"][selected]
        x = float(profiles["position_x"][selected][0])
        eta = y * np.sqrt(FREESTREAM_SPEED / (viscosity * x))
        inside = eta <= 6.0
        error = float(np.max(np.abs(u[inside] / FREESTREAM_SPEED
                                    - np.interp(eta[inside], eta_reference, fprime_reference))))
        largest = max(largest, error)
        print(f"x/L = {x:.3g}: max |u/U - f'(eta)| = {error:.4f} (eta <= 6)")
    print(f"largest profile difference {largest:.4f} U")

    friction = read_csv_columns(SOLUTION_DIR / "cf.csv")
    x = friction["position_x"]
    ratio = friction["skin_friction_coefficient"] / friction["skin_friction_coefficient_blasius"]
    away = (x > 0.2) & (x < 0.95)  # the leading-edge cell is singular
    deviation = ratio[away] - 1.0
    print(f"C_f against 0.664/sqrt(Re_x) on 0.2 < x/L < 0.95: mean {100 * deviation.mean():+.1f} %, "
          f"largest {100 * np.abs(deviation).max():.1f} %")


if __name__ == "__main__":
    main()
