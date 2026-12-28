#!/usr/bin/env python3
"""Mean power and thrust coefficients of the rotor against the measurement.

    python -m postprocessing.validate [--start 0.95]

C_P and C_T are averaged over the whole revolutions from the start of the statistics; the standard
error comes from the means of the single revolutions. They are printed and written to
``analysis/validation_coefficients.csv`` beside the values of Bartl et al. (2018), and the range of
free-stream values that ``postprocessing/blockage_correction.py`` derives from them.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from postprocessing.blockage_correction import free_stream_estimates
from setup import AIR_DENSITY, FREESTREAM_SPEED, REVOLUTION, ROTOR_RADIUS, STATISTICS_START

CASE_DIR = Path(__file__).resolve().parents[1]
FORCES = CASE_DIR / "samples" / "rotor" / "vlm_forces.csv"
PUBLISHED = CASE_DIR / "reference_data" / "published_values.csv"
OUTPUT = CASE_DIR / "analysis" / "validation_coefficients.csv"
DISK_FORCE = 0.5 * AIR_DENSITY * FREESTREAM_SPEED**2 * math.pi * ROTOR_RADIUS**2  # N


def revolution_means(time: np.ndarray, values: np.ndarray, start: float) -> np.ndarray:
    """Return the mean of each whole revolution from a time in s."""
    count = max(math.floor((time[-1] - start) / REVOLUTION + 1e-9), 0)
    edges = start + REVOLUTION * np.arange(count + 1)
    return np.array(
        [
            values[(time >= first) & (time < last)].mean()
            for first, last in zip(edges[:-1], edges[1:], strict=True)
        ]
    )


def main() -> None:
    """Compare the coefficients and write the table."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--start", type=float, default=STATISTICS_START, help="start of the statistics [s]"
    )
    start = parser.parse_args().start
    loads = pd.read_csv(FORCES)
    time = loads["time"].to_numpy()
    measured = pd.read_csv(PUBLISHED, index_col="quantity")["value"]
    published = measured["power coefficient"], measured["thrust coefficient"]
    free_stream = np.array(list(free_stream_estimates(*published).values()))
    lowest, highest = free_stream.min(axis=0), free_stream.max(axis=0)

    histories = {
        "C_P": loads["rotational_power"].to_numpy() / (DISK_FORCE * FREESTREAM_SPEED),
        "C_T": loads["force_x"].to_numpy() / DISK_FORCE,
    }
    rows = []
    for index, (name, history) in enumerate(histories.items()):
        means = revolution_means(time, history, start)
        count = len(means)
        if count == 0:
            print(f"no whole revolution after t = {start:g} s; the run is at {time[-1]:.4f} s")
            return
        error = np.std(means, ddof=1) / math.sqrt(count) if count > 1 else math.nan
        rows.append(
            {
                "quantity": name,
                "mean": np.mean(means),
                "standard_error": error,
                "revolutions": count,
                "measured": published[index],
                "free_stream_min": lowest[index],
                "free_stream_max": highest[index],
            }
        )
        print(
            f"{name}: {np.mean(means):.4f} +- {error:.4f} over {count} revolutions; "
            f"measured {published[index]:g}, "
            f"free stream {lowest[index]:.3f} to {highest[index]:.3f}"
        )
    OUTPUT.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT, index=False, float_format="%.6f")
    print(f"  Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
