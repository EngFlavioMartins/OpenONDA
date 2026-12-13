#!/usr/bin/env python3
"""Drag, lift and lift frequency of the heaving cylinder over the second half of the run.

Inside the lock-in region the wake sheds at the forcing frequency instead of its natural
frequency, so the lift frequency over the forcing frequency is close to 1.

Run from the case directory: python -m postprocessing.statistics
"""

import numpy as np

from postprocessing._common import read_force_history
from setup import DIAMETER, FREESTREAM_VELOCITY, FREQUENCY, NATURAL_STROUHAL_NUMBER


def main():
    history = read_force_history("cylinder")
    time, drag, lift = history["time"], history["drag_coefficient"], history["lift_coefficient"]
    late = time >= 0.5 * time[-1]
    # Lift frequency from its upward zero crossings
    fluctuation = lift[late] - lift[late].mean()
    rising = np.flatnonzero((fluctuation[:-1] < 0.0) & (fluctuation[1:] >= 0.0))
    crossing = time[late][rising] - fluctuation[rising] * np.diff(time[late])[rising] / np.diff(fluctuation)[rising]
    lift_frequency = (len(crossing) - 1) / (crossing[-1] - crossing[0])
    natural_frequency = NATURAL_STROUHAL_NUMBER * FREESTREAM_VELOCITY / DIAMETER
    print(f"mean drag coefficient        {np.mean(drag[late]):.3f}")
    print(f"rms lift coefficient         {np.std(lift[late]):.3f}")
    print(f"lift frequency               {lift_frequency:.4f} Hz")
    print(f"forcing frequency            {FREQUENCY:.4f} Hz")
    print(f"fixed-cylinder frequency     {natural_frequency:.4f} Hz")
    print(f"lift / forcing frequency     {lift_frequency / FREQUENCY:.3f}")


if __name__ == "__main__":
    main()
