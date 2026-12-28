#!/usr/bin/env python3
"""Mean drag, r.m.s. lift and Strouhal number of the square cylinder against published values.

The statistics cover the last third of the run. reference_data/square_cylinder_re100.csv holds the
values at Re = 100 of Okajima (1982), Sohankar et al. (1998) and Sen et al. (2011).

Run from the case directory: python -m postprocessing.statistics
"""

from pathlib import Path

import pandas as pd

from openonda.signals import upward_crossings

from setup import FREESTREAM_VELOCITY, REYNOLDS_NUMBER, SIDE

CASE_DIR = Path(__file__).resolve().parents[1]
REFERENCE_REYNOLDS_NUMBER = 100.0


def compare(quantity: str, value: float) -> str:
    """Return whether a value lies in the range of the published ones."""
    if REYNOLDS_NUMBER != REFERENCE_REYNOLDS_NUMBER:
        return ""
    table = pd.read_csv(CASE_DIR / "reference_data/square_cylinder_re100.csv")
    published = table.value[table.quantity == quantity]
    low, high = published.min(), published.max()
    verdict = "inside" if low <= value <= high else "outside"
    return f"  (published {low:.3g} to {high:.3g}: {verdict})"


def main() -> None:
    forces = pd.read_csv(CASE_DIR / "samples/forces_history.csv")
    forces = forces[forces.patch == "cube"]
    forces = forces[2 * len(forces) // 3 :]

    drag = forces.drag_coefficient.mean()
    print(f"mean drag coefficient  {drag:.4f}{compare('drag_coefficient', drag)}")
    print(f"rms lift coefficient   {forces.lift_coefficient.std(ddof=0):.4f}")
    crossings = upward_crossings(forces.time, forces.lift_coefficient)
    if len(crossings) < 3:
        print("Strouhal number        needs two shedding periods in the last third of the run")
        return
    frequency = (len(crossings) - 1) / (crossings[-1] - crossings[0])
    strouhal = frequency * SIDE / FREESTREAM_VELOCITY
    print(f"Strouhal number        {strouhal:.4f}{compare('strouhal_number', strouhal)}")


if __name__ == "__main__":
    main()
