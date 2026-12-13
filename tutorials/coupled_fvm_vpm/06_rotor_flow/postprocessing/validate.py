#!/usr/bin/env python3
"""The coupled NTNU Blind Test rotor against the measured power and thrust (Bartl et al. 2018) and
the measured wake.

Prints, and writes to analysis/:

    validation_coefficients.csv  mean C_P and C_T over the statistics window, with the standard
                                 error of the revolution means, the measured values and the
                                 free-stream range of postprocessing/blockage_correction.py
    wake_x<N>D_<line>.csv        mean velocity deficit (U - u)/U and k/U^2 along the wake lines
                                 1, 3, 5 and 6 D downstream (horizontal and vertical through the
                                 axis), columns r_over_R,velocity_deficit,tke as the measured
                                 profiles in reference_data/

Usage, from the case directory:
    python -m postprocessing.validate [--case-dir DIR] [--output DIR] [--start TIME]
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

try:
    from . import blockage_correction  # python -m postprocessing.validate
except ImportError:
    import blockage_correction  # noqa: E402  python postprocessing/validate.py


CASE_DIR = Path(__file__).resolve().parents[1]
REFERENCE_DATA = Path(__file__).resolve().parents[1] / "reference_data"
ROTOR_RADIUS = 0.447  # m
FREESTREAM_SPEED = 10.0  # m/s
AIR_DENSITY = 1.2  # kg/m^3
ANGULAR_VELOCITY = 6.0 * FREESTREAM_SPEED / ROTOR_RADIUS  # rad/s
REVOLUTION = 2.0 * math.pi / ANGULAR_VELOCITY  # s
STATISTICS_START = 0.95  # s, as setup.py
DISK_FORCE = 0.5 * AIR_DENSITY * FREESTREAM_SPEED**2 * math.pi * ROTOR_RADIUS**2  # N
STATIONS = (1, 3, 5, 6)
LINES = ("horizontal", "vertical")


def read_table(path):
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    return data


def published():
    with open(REFERENCE_DATA / "published_values.csv", newline="") as handle:
        return {row["quantity"]: float(row["value"]) for row in csv.DictReader(handle)}


def rotor_coefficients(samples):
    """Times and rotor C_T and C_P from samples/blade_forces.csv, summed over the blades."""
    path = samples / "blade_forces.csv"
    if not path.is_file():
        return None
    data = read_table(path)
    names = data.dtype.names
    patch_column = "patch" if "patch" in names else ("patch_name" if "patch_name" in names else None)
    if patch_column is None:
        time = data["time"]
        return time, data["total_force_x"] / DISK_FORCE, data["rotational_power"] / (DISK_FORCE * FREESTREAM_SPEED)
    times, thrust, power = None, 0.0, 0.0
    for patch in np.unique(data[patch_column]):
        rows = data[data[patch_column] == patch]
        _, keep = np.unique(rows["time"][::-1], return_index=True)
        rows = rows[len(rows) - 1 - keep]
        if times is None:
            times = rows["time"]
        thrust = thrust + np.interp(times, rows["time"], rows["total_force_x"])
        power = power + np.interp(times, rows["time"], rows["rotational_power"])
    return times, thrust / DISK_FORCE, power / (DISK_FORCE * FREESTREAM_SPEED)


def revolution_means(time, values, start):
    """Means over the whole revolutions after ``start``, and the standard error of their mean."""
    n = math.floor((time[-1] - start) / REVOLUTION + 1e-9)
    if n < 1:
        return None
    means = [
        values[(time >= start + k * REVOLUTION) & (time < start + (k + 1) * REVOLUTION)].mean()
        for k in range(n)
    ]
    error = np.std(means, ddof=1) / math.sqrt(n) if n > 1 else float("nan")
    return float(np.mean(means)), float(error), n


def line_statistics(path, start):
    """Signed position along the line in R, mean deficit and k/U^2 over the samples after ``start``."""
    data = read_table(path)
    names = data.dtype.names
    data = data[data["time"] >= start]
    if len(data) == 0:
        return None
    points = np.stack([data[c] for c in ("x", "y", "z")], axis=1)
    time = np.unique(data["time"])
    n_points = len(data) // len(time)
    points = points[:n_points]
    velocity = np.stack([data[f"velocity_{c}"] for c in "xyz"], axis=1).reshape(len(time), n_points, 3)
    radial = points[:, 1:]
    direction = radial[-1] - radial[0]
    direction /= np.linalg.norm(direction)
    position = radial @ direction / ROTOR_RADIUS
    mean = velocity.mean(axis=0)
    fluctuation = velocity - mean
    tke = 0.5 * (fluctuation**2).sum(axis=2).mean(axis=0) / FREESTREAM_SPEED**2
    deficit = (FREESTREAM_SPEED - mean[:, 0]) / FREESTREAM_SPEED
    del names
    return position, deficit, tke, len(time)


def coefficients(samples, output, start):
    history = rotor_coefficients(samples)
    if history is None:
        return f"waits for {samples / 'blade_forces.csv'}"
    time, thrust, power = history
    reference = published()
    free_stream = blockage_correction.corrected(reference["power coefficient"], reference["thrust coefficient"])
    results = {name: revolution_means(time, values, start) for name, values in (("C_P", power), ("C_T", thrust))}
    if any(value is None for value in results.values()):
        return f"no whole revolution after t = {start:g} s yet (record to {time[-1]:.4f} s)"
    output.mkdir(parents=True, exist_ok=True)
    with open(output / "validation_coefficients.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["quantity", "mean", "standard_error", "revolutions", "measured",
                         "free_stream_min", "free_stream_max"])
        for index, (name, key) in enumerate((("C_P", "power coefficient"), ("C_T", "thrust coefficient"))):
            mean, error, n = results[name]
            estimates = [values[index] for values in free_stream.values()]
            bounds = (min(estimates), max(estimates))
            writer.writerow([name, f"{mean:.6f}", f"{error:.6f}", n, reference[key],
                             f"{bounds[0]:.4f}", f"{bounds[1]:.4f}"])
            print(f"{name}: {mean:.4f} +- {error:.4f} over {n} revolutions; measured {reference[key]:g}, "
                  f"free stream {bounds[0]:.3f}-{bounds[1]:.3f}")
    return None


def wake(samples, output, start):
    written = 0
    for station in STATIONS:
        for line in LINES:
            path = samples / f"wake_x{station}D_{line}.csv"
            result = line_statistics(path, start) if path.is_file() else None
            if result is None:
                continue
            position, deficit, tke, _ = result
            output.mkdir(parents=True, exist_ok=True)
            np.savetxt(output / path.name, np.column_stack([position, deficit, tke]), delimiter=",",
                       header="r_over_R,velocity_deficit,tke", comments="", fmt="%.6g")
            written += 1
    return None if written else f"waits for wake lines after t = {start:g} s in {samples}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case-dir", type=Path, default=CASE_DIR)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--start", type=float, default=STATISTICS_START, help="start of the statistics [s]")
    arguments = parser.parse_args()
    samples = arguments.case_dir / "samples"
    output = arguments.output or arguments.case_dir / "analysis"
    for name, message in (("coefficients", coefficients(samples, output, arguments.start)),
                          ("wake profiles", wake(samples, output, arguments.start))):
        print(f"{name}: {message}" if message else f"{name}: written to {output}")


if __name__ == "__main__":
    main()
