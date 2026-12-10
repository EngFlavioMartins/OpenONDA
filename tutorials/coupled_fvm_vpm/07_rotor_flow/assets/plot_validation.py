#!/usr/bin/env python3
"""The coupled NTNU Blind Test rotor against the measured power and thrust (Bartl et al. 2018) and
the Blind Test 1 wake traverses.

Writes to figures/:

    validation_coefficients  mean C_P and C_T over the statistics window, with the standard
                             error of the revolution means, against assets/published_values.csv
    validation_wake          mean velocity deficit (U - u)/U and turbulent kinetic energy k/U^2
                             along the Blind Test traverses 1, 3 and 5 D downstream (horizontal
                             and diagonal lines through the axis), against the measured profiles
                             when assets/references/bt1_wake_x<N>D_<line>.csv are there

The measured wake profiles are not tabulated in the Blind Test reports: give them as
``assets/references/bt1_wake_x1D_horizontal.csv`` etc., columns ``r_over_R,velocity_deficit,tke`` (r signed
along the line, tke = k/U^2), with their source in the README. Without them the computed
profiles are drawn alone.

Usage, from the case directory:
    python -m assets.plot_validation [--case-dir DIR] [--figures DIR] [--start TIME]
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

try:
    from . import blockage_correction  # python -m assets.plot_validation
except ImportError:
    import blockage_correction  # noqa: E402  python assets/plot_validation.py

CASE_DIR = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).resolve().parent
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
    with open(ASSETS / "published_values.csv", newline="") as handle:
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


def figure_coefficients(samples, figures, start):
    history = rotor_coefficients(samples)
    if history is None:
        return f"waits for {samples / 'blade_forces.csv'}"
    time, thrust, power = history
    reference = published()
    free_stream = blockage_correction.corrected(reference["power coefficient"], reference["thrust coefficient"])
    results = {name: revolution_means(time, values, start) for name, values in (("C_P", power), ("C_T", thrust))}
    if any(value is None for value in results.values()):
        return f"no whole revolution after t = {start:g} s yet (record to {time[-1]:.4f} s)"
    figure, axes = plt.subplots(1, 2, figsize=(16 / 2.54, 9 / 2.54), layout="constrained")
    for axis, (name, key) in zip(axes, (("C_P", "power coefficient"), ("C_T", "thrust coefficient"))):
        mean, error, n = results[name]
        axis.bar([0], [mean], yerr=[error], color="C0", label=f"FVM-VPM, {n} revolutions")
        axis.bar([1], [reference[key]], color="0.6", label="measured in the tunnel, Bartl et al. (2018) Table 2")
        # The same measurement corrected to free stream (assets/blockage_correction.py): the bar spans
        # the three corrections, the markers show each
        index = 0 if name == "C_P" else 1
        estimates = [values[index] for values in free_stream.values()]
        bounds = (min(estimates), max(estimates))
        axis.bar([2], [bounds[1] - bounds[0]], bottom=[bounds[0]], color="0.85", edgecolor="0.4",
                 label="corrected to free stream: range of the three corrections")
        for marker, (label, values) in zip("v^o", free_stream.items()):
            axis.plot([2], [values[index]], "k" + marker, markersize=4, fillstyle="none", label=label)
        axis.set_xticks([0, 1, 2], ["FVM-VPM", "tunnel", "free stream"])
        axis.set_ylabel(f"${name[0]}_{name[2]}$")
        print(f"{name}: {mean:.4f} +- {error:.4f} over {n} revolutions; measured {reference[key]:g}, "
              f"free stream {bounds[0]:.3f}-{bounds[1]:.3f}")
    figure.legend(*axes[0].get_legend_handles_labels(), fontsize=7, loc="outside lower center")
    figures.mkdir(parents=True, exist_ok=True)
    figure.savefig(figures / "validation_coefficients.png", dpi=200)
    plt.close(figure)
    return None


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


def measured_profile(station, line):
    """Measured profile at x/D = station along a line: the Blind Test 1 traverses (bt1_*) when
    they are added, or the open plane of Bartl et al. 2018 at 6 D (bartl2018_*)."""
    for prefix in ("bt1", "bartl2018"):
        path = ASSETS / "references" / f"{prefix}_wake_x{station}D_{line}.csv"
        if path.is_file():
            return path
    return None


def figure_wake(samples, figures, start):
    figure, axes = plt.subplots(2, len(STATIONS), figsize=(18 / 2.54, 10 / 2.54), sharey="row",
                                constrained_layout=True)
    drawn = False
    for column, station in enumerate(STATIONS):
        for style, line in zip(("-", "--"), LINES):
            path = samples / f"wake_x{station}D_{line}.csv"
            if path.is_file():
                result = line_statistics(path, start)
                if result is not None:
                    position, deficit, tke, n = result
                    axes[0, column].plot(position, deficit, "C0" + style, label=f"FVM-VPM {line}")
                    axes[1, column].plot(position, tke, "C0" + style)
                    drawn = True
            measured = measured_profile(station, line)
            if measured is not None:
                data = read_table(measured)
                marker = "o" if line == "horizontal" else "s"
                # Deficit against the measured bypass speed (mean of u for |r| >= 1.5 R), so that the
                # acceleration of the tunnel bypass (1.03-1.13 U_ref at 6 D) does not count as a
                # deficit error of the free-stream run; k stays over U_ref
                speed = 1.0 - data["velocity_deficit"]
                outside = np.abs(data["r_over_R"]) >= 1.5
                bypass = speed[outside].mean() if outside.any() else 1.0
                axes[0, column].plot(data["r_over_R"], 1.0 - speed / bypass, "k" + marker,
                                     markersize=2.5, fillstyle="none", label=f"measured {line}")
                axes[1, column].plot(data["r_over_R"], data["tke"], "k" + marker, markersize=2.5,
                                     fillstyle="none")
        axes[0, column].set_title(f"$x/D={station}$")
        axes[1, column].set_xlabel(r"$r/R$ along the traverse")
    if not drawn:
        plt.close(figure)
        return f"waits for wake lines after t = {start:g} s in {samples}"
    axes[0, 0].set_ylabel(r"$1-\overline{u}/U_\mathrm{bypass}$")
    axes[1, 0].set_ylabel(r"$k/U_\infty^2$")
    axes[0, 0].legend(fontsize=6)
    missing = [s for s in STATIONS if all(measured_profile(s, line) is None for line in LINES)]
    if missing:
        print(f"validation_wake: no measured profiles at x/D = {missing} in assets/references/")
    figures.mkdir(parents=True, exist_ok=True)
    figure.savefig(figures / "validation_wake.png", dpi=200)
    plt.close(figure)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case-dir", type=Path, default=CASE_DIR)
    parser.add_argument("--figures", type=Path, default=None)
    parser.add_argument("--start", type=float, default=STATISTICS_START, help="start of the statistics [s]")
    arguments = parser.parse_args()
    samples = arguments.case_dir / "samples"
    figures = arguments.figures or arguments.case_dir / "figures"
    for name, message in (
        ("validation_coefficients", figure_coefficients(samples, figures, arguments.start)),
        ("validation_wake", figure_wake(samples, figures, arguments.start)),
    ):
        print(f"{name}: {message}" if message else f"{name}: written")


if __name__ == "__main__":
    main()
