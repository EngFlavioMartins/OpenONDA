#!/usr/bin/env python3
"""Compare the lift and drag coefficients with Kumar, Seo and Mittal (2025).

Reads samples/forces_history.csv and averages over the last whole wing-beat periods after the
start-up: the lift coefficient C_L = F_z / (rho U^2 A / 2) and the drag coefficient
C_D = F_x / (rho U^2 A / 2) on the planform area A of both free wings, over the whole cycle, the
downstroke and the upstroke. The forces are those on the whole flyer, torso and head included.
The reference is a bat wing whose kinematics are not public, so the case is bat-like: the
force levels and their downstroke-upstroke split are the comparison, not a point-by-point match.
Runs while the case is writing. With --plot it also draws both coefficients over the wing beats
beside the published means of the stroke, in media/bat_forces.png.

Usage, from the case directory:
    python -m postprocessing.validate [--start-periods N] [--plot]
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from openonda.plotting import PALETTE, save_validation_figure, validation_subplots

CASE_DIR = Path(__file__).resolve().parents[1]
FREESTREAM_SPEED = 1.0  # m/s
DENSITY = 1.0  # kg/m^3
WING_AREA = 2.66  # m^2, planform area of both free wings
STROUHAL_NUMBER = 0.25
TIP_EXCURSION = 1.04  # m
WINDOW_PERIODS = 4


def published():
    """Values of reference_data/kumar_seo_mittal_2025.csv."""
    path = CASE_DIR / "reference_data" / "kumar_seo_mittal_2025.csv"
    with open(path, newline="") as handle:
        return {row["quantity"]: float(row["value"]) for row in csv.DictReader(handle)}


def read(path):
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    _, keep = np.unique(
        data["time"][::-1], return_index=True
    )  # a time written again: the later row
    return data[len(data) - 1 - keep]


def strokes(beats):
    """Return (first, last, is_downstroke) index ranges of the strokes in `beats` (wing beats).

    The flap angle follows sin(2 pi f t), so the wing moves down while cos(2 pi beats) is negative.
    """
    down = np.cos(2.0 * np.pi * beats) < 0.0
    edges = np.flatnonzero(np.diff(down.astype(int)) != 0) + 1
    return [
        (stretch[0], stretch[-1], bool(down[stretch[0]]))
        for stretch in np.split(np.arange(len(beats)), edges)
        if len(stretch) > 1
    ]


def plot_forces(forces, frequency, window, reference, path):
    """Draw C_L and C_D over the wing beats with the published stroke means.

    The downstrokes are shaded, the published means of each stroke are drawn over it, and the dotted
    vertical lines mark the averaging window.
    """
    scale = 0.5 * DENSITY * FREESTREAM_SPEED**2 * WING_AREA
    beats = forces["time"] * frequency
    fig, axes = validation_subplots(2, sharex=True, top_padding_cm=1.4)
    quantities = (
        ("total_force_z", "lift", "Lift coefficient, $C_L$"),
        ("total_force_x", "drag", "Drag coefficient, $C_D$"),
    )
    for tag, axis, (column, name, label) in zip("ab", axes, quantities, strict=True):
        axis.plot(beats, forces[column] / scale, color=PALETTE["teal"], label="Computed")
        for number, (start, end, down) in enumerate(strokes(beats)):
            key = "downstroke" if down else "upstroke"
            if down:
                axis.axvspan(beats[start], beats[end], color="0.92", zorder=0)
            axis.plot(
                beats[[start, end]],
                [reference[f"{key}_{name}_coefficient"]] * 2,
                color=PALETTE["red"],
                label="Published" if number < 2 and down else None,
            )
        for edge in window:
            axis.axvline(edge, color="0.5", linestyle=":", linewidth=0.8)
        axis.set_ylabel(label)
        axis.text(0.02, 0.92, f"({tag})", transform=axis.transAxes, ha="left", va="top")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    axes[1].set_xlabel("Time, $t/T$")
    save_validation_figure(fig, path)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--case-dir", type=Path, default=CASE_DIR)
    parser.add_argument(
        "--start-periods", type=float, default=2.0, help="wing-beat periods left out as start-up"
    )
    parser.add_argument("--plot", action="store_true", help="draw the coefficients over the beats")
    arguments = parser.parse_args()
    frequency = STROUHAL_NUMBER * FREESTREAM_SPEED / TIP_EXCURSION
    period = 1.0 / frequency
    forces = read(arguments.case_dir / "samples" / "forces_history.csv")
    t = forces["time"]
    print(f"period {period:.4f} s; record to t = {t[-1] / period:.1f} periods")

    whole = int(np.floor(t[-1] / period + 1.0e-9))
    first = max(arguments.start_periods, whole - WINDOW_PERIODS)
    reference = published()
    enough = whole - first >= 1
    if arguments.plot:
        edges = (first, whole) if enough else ()
        plot_forces(
            forces, frequency, edges, reference, arguments.case_dir / "media" / "bat_forces"
        )
    if not enough:
        print(f"no whole period after {arguments.start_periods:g} periods of start-up yet")
        return
    window = (t >= first * period - 1.0e-9) & (t <= whole * period + 1.0e-9)
    tw = t[window]
    scale = 0.5 * DENSITY * FREESTREAM_SPEED**2 * WING_AREA
    lift = forces["total_force_z"][window] / scale
    drag = forces["total_force_x"][window] / scale
    # The flap angle follows sin(2 pi f t), so the wing moves down while its rate is negative.
    down = np.cos(2.0 * np.pi * frequency * tw) < 0.0

    def mean(values, mask):
        if mask.sum() < 2:
            return float("nan")
        return np.trapezoid(values[mask], tw[mask]) / (tw[mask][-1] - tw[mask][0])

    everything = np.ones_like(down)
    print(f"window: periods {first:g} to {whole}")
    for label, mask, key in (
        ("cycle", everything, "mean"),
        ("downstroke", down, "downstroke"),
        ("upstroke", ~down, "upstroke"),
    ):
        print(
            f"{label:<11} C_L {mean(lift, mask):+.2f} (reference {reference[key + '_lift_coefficient']:.2f})"
            f"   C_D {mean(drag, mask):+.2f} (reference {reference[key + '_drag_coefficient']:.2f})"
        )


if __name__ == "__main__":
    main()
