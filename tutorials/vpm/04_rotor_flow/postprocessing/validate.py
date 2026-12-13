#!/usr/bin/env python3
"""Mean power and thrust coefficients of the VLM rotor against the measurements and the coupled rotor.

Averages C_P and C_T over the whole revolutions after the statistics start (0.95 s, as the coupled
rotor), with the standard error of the revolution means, and prints them beside the measured
values of Bartl et al. (2018) Table 2, the free-stream band of postprocessing/blockage_correction.py and,
when its analysis is there, the coupled rotor (analysis/validation_coefficients.csv of
tutorials/coupled_fvm_vpm/06_rotor_flow). Writes analysis/validation_coefficients.csv.

Run from the case directory: python -m postprocessing.validate [--start 0.95]
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from postprocessing import blockage_correction
from setup import AIR_DENSITY, FREESTREAM_SPEED, REVOLUTION, ROTOR_RADIUS, STATISTICS_START

CASE_DIR = Path(__file__).resolve().parents[1]
FORCES = CASE_DIR / "samples" / "rotor" / "vlm_forces.csv"
COUPLED = CASE_DIR.parents[1] / "coupled_fvm_vpm" / "06_rotor_flow" / "analysis" / "validation_coefficients.csv"
DISK_FORCE = 0.5 * AIR_DENSITY * FREESTREAM_SPEED**2 * math.pi * ROTOR_RADIUS**2  # N


def revolution_means(time, values, start):
    n = math.floor((time[-1] - start) / REVOLUTION + 1e-9)
    if n < 1:
        return None
    means = [values[(time >= start + k * REVOLUTION) & (time < start + (k + 1) * REVOLUTION)].mean() for k in range(n)]
    error = np.std(means, ddof=1) / math.sqrt(n) if n > 1 else float("nan")
    return float(np.mean(means)), float(error), n


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=float, default=STATISTICS_START, help="start of the statistics [s]")
    start = parser.parse_args().start
    data = np.genfromtxt(FORCES, delimiter=",", names=True)
    time = data["time"]
    coefficients = {"C_P": data["rotational_power"] / (DISK_FORCE * FREESTREAM_SPEED), "C_T": data["force_x"] / DISK_FORCE}
    with open(CASE_DIR / "reference_data" / "published_values.csv", newline="") as handle:
        measured = {row["quantity"]: float(row["value"]) for row in csv.DictReader(handle)}
    free_stream = blockage_correction.corrected(measured["power coefficient"], measured["thrust coefficient"])
    coupled = {}
    if COUPLED.is_file():
        with open(COUPLED, newline="") as handle:
            coupled = {row["quantity"]: float(row["mean"]) for row in csv.DictReader(handle)}
    rows = []
    for index, (name, key) in enumerate((("C_P", "power coefficient"), ("C_T", "thrust coefficient"))):
        result = revolution_means(time, coefficients[name], start)
        if result is None:
            print(f"{name}: no whole revolution after t = {start:g} s yet (record to {time[-1]:.4f} s)")
            return
        mean, error, n = result
        estimates = [values[index] for values in free_stream.values()]
        line = (f"{name}: {mean:.4f} +- {error:.4f} over {n} revolutions; measured {measured[key]:g}, "
                f"free stream {min(estimates):.3f}-{max(estimates):.3f}")
        if name in coupled:
            line += f", coupled rotor {coupled[name]:.4f}"
        print(line)
        rows.append([name, f"{mean:.6f}", f"{error:.6f}", n, measured[key], f"{min(estimates):.4f}", f"{max(estimates):.4f}"])
    (CASE_DIR / "analysis").mkdir(exist_ok=True)
    with open(CASE_DIR / "analysis" / "validation_coefficients.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["quantity", "mean", "standard_error", "revolutions", "measured", "free_stream_min", "free_stream_max"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
