#!/usr/bin/env python3
"""Drag, lift and lift frequency of the heaving cylinder over the second half of the run.

Inside the lock-in region the wake sheds at the forcing frequency instead of its natural
frequency, so the lift frequency over the forcing frequency is close to 1.

Run from the case directory: python -m postprocessing.statistics
"""

from pathlib import Path

import pandas as pd

from openonda.signals import upward_crossings

from setup import DIAMETER, FREESTREAM_VELOCITY, FREQUENCY, NATURAL_STROUHAL_NUMBER

FORCES = Path(__file__).resolve().parents[1] / "samples/forces_history.csv"


def main() -> None:
    forces = pd.read_csv(FORCES)
    forces = forces[forces.patch == "cylinder"]
    forces = forces[forces.time >= 0.5 * forces.time.iloc[-1]]
    crossings = upward_crossings(forces.time, forces.lift_coefficient)
    lift_frequency = (len(crossings) - 1) / (crossings[-1] - crossings[0])
    natural_frequency = NATURAL_STROUHAL_NUMBER * FREESTREAM_VELOCITY / DIAMETER
    print(f"mean drag coefficient        {forces.drag_coefficient.mean():.3f}")
    print(f"rms lift coefficient         {forces.lift_coefficient.std(ddof=0):.3f}")
    print(f"lift frequency               {lift_frequency:.4f} Hz")
    print(f"forcing frequency            {FREQUENCY:.4f} Hz")
    print(f"fixed-cylinder frequency     {natural_frequency:.4f} Hz")
    print(f"lift / forcing frequency     {lift_frequency / FREQUENCY:.3f}")


if __name__ == "__main__":
    main()
