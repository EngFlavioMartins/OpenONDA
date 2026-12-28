#!/usr/bin/env python3
"""Velocity profiles and skin friction of the run against the Blasius solution.

Reads solution/profiles.csv and solution/cf.csv, written at the end of the run, and prints the
largest difference |u/U - f'(eta)| inside the layer (eta <= 6) at each station and the deviation
of the friction from 0.664/sqrt(Re_x) on 0.2 < x/L < 0.95.

Run from the case directory: python -m postprocessing.blasius
"""

from pathlib import Path

import numpy as np
import pandas as pd

from setup import FREESTREAM_VELOCITY, PLATE_LENGTH, REYNOLDS_NUMBER

SOLUTION_DIR = Path(__file__).resolve().parents[1] / "solution"


def blasius_solution(eta_max: float = 10.0, n_steps: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """Return eta and u/U = f'(eta) of f''' + f f''/2 = 0 with f(0) = f'(0) = 0.

    The curvature f''(0) = 0.332057 gives f' = 1 far from the wall. The equation
    is integrated with the fourth-order Runge-Kutta scheme.
    """

    def rate(state: np.ndarray) -> np.ndarray:
        f, slope, curvature = state
        return np.array([slope, curvature, -0.5 * f * curvature])

    h = eta_max / n_steps
    states = np.zeros((n_steps + 1, 3))
    states[0, 2] = 0.332057
    for i, state in enumerate(states[:-1]):
        k1 = rate(state)
        k2 = rate(state + 0.5 * h * k1)
        k3 = rate(state + 0.5 * h * k2)
        k4 = rate(state + h * k3)
        states[i + 1] = state + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.linspace(0.0, eta_max, n_steps + 1), states[:, 1]


def main() -> None:
    viscosity = FREESTREAM_VELOCITY * PLATE_LENGTH / REYNOLDS_NUMBER

    largest = 0.0
    eta_exact, velocity_exact = blasius_solution()
    for _, profile in pd.read_csv(SOLUTION_DIR / "profiles.csv").groupby("station"):
        x = profile.position_x.iloc[0]
        eta = profile.position_y * np.sqrt(FREESTREAM_VELOCITY / (viscosity * x))
        difference = profile.velocity_x / FREESTREAM_VELOCITY - np.interp(
            eta, eta_exact, velocity_exact
        )
        error = difference[eta <= 6.0].abs().max()
        largest = max(largest, error)
        print(f"x/L = {x / PLATE_LENGTH:.3g}: max |u/U - f'(eta)| = {error:.4f} (eta <= 6)")
    print(f"largest profile difference {largest:.4f} U")

    # The leading edge is singular, and the outlet acts on the last cells.
    friction = pd.read_csv(SOLUTION_DIR / "cf.csv")
    friction = friction[(friction.position_x / PLATE_LENGTH).between(0.2, 0.95, "neither")]
    deviation = 100.0 * (
        friction.skin_friction_coefficient / friction.skin_friction_coefficient_blasius - 1.0
    )
    print(
        f"C_f against 0.664/sqrt(Re_x) on 0.2 < x/L < 0.95: mean {deviation.mean():+.1f} %, "
        f"largest {deviation.abs().max():.1f} %"
    )


if __name__ == "__main__":
    main()
