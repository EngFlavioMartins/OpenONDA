"""Compare the lift and drag coefficients with Kumar, Seo and Mittal (2025).

    python -m postprocessing.validate [--case-dir DIR] [--start-periods N] [--plot]

Averages over the last whole wing beats after the start-up: the lift coefficient
C_L = F_z / (rho U^2 A / 2) and the drag coefficient C_D = F_x / (rho U^2 A / 2) of the wings
alone, on the membrane area A of both wings, over the whole cycle, the downstroke and the
upstroke. With --plot it also draws both coefficients over the wing beats in
media/bat_forces.png. It also reads a run that is still writing.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from openonda.plotting import PALETTE, save_validation_figure, validation_subplots
from openonda.signals import read_history

from geometry.wing_skeleton import MEAN_POSE, SHOULDER_OFFSET, displacement
from setup import DENSITY, FREESTREAM_VELOCITY, PERIOD, WING_AREA

CASE_DIR = Path(__file__).resolve().parents[1]
WINDOW_PERIODS = 4
FORCE_SCALE = 0.5 * DENSITY * FREESTREAM_VELOCITY[0] ** 2 * WING_AREA  # N


def published_values() -> dict[str, float]:
    """Return the published values by their names."""
    with open(CASE_DIR / "reference_data/kumar_seo_mittal_2025.csv", newline="") as handle:
        return {row["quantity"]: float(row["value"]) for row in csv.DictReader(handle)}


def is_downstroke(beats: np.ndarray) -> np.ndarray:
    """Return where the wing tip moves down."""
    x, outwards, z = MEAN_POSE["digit3_tip"]
    tip = np.array([[x, SHOULDER_OFFSET + outwards, z]])
    phases = np.linspace(0.0, 1.0, 201)
    height = np.array([displacement(tip, phase)[0, 2] for phase in phases])
    return np.interp(beats % 1.0, phases, np.gradient(height)) < 0.0


def strokes(beats: np.ndarray) -> list[tuple[int, int, bool]]:
    """Return the first and the last sample of each stroke and whether it is a downstroke."""
    down = is_downstroke(beats)
    changes = np.flatnonzero(np.diff(down)) + 1
    samples = np.split(np.arange(len(beats)), changes)
    return [(part[0], part[-1], down[part[0]]) for part in samples if len(part) > 1]


def stroke_mean(beats: np.ndarray, values: np.ndarray, downstroke: bool) -> float:
    """Return the mean of ``values`` over the downstrokes or the upstrokes of a record."""
    parts = [slice(a, b + 1) for a, b, down in strokes(beats) if down == downstroke]
    integral = sum(np.trapezoid(values[part], beats[part]) for part in parts)
    duration = sum(np.ptp(beats[part]) for part in parts)
    return integral / duration if parts else np.nan


def plot_forces(
    beats: np.ndarray,
    lift: np.ndarray,
    drag: np.ndarray,
    window: tuple[float, ...],
    reference: dict[str, float],
    path: Path,
) -> None:
    """Draw both coefficients over the wing beats with the published means of the strokes.

    The downstrokes are shaded; dotted lines mark the averaging ``window``.
    """
    fig, axes = validation_subplots(2, sharex=True, top_padding_cm=1.4)
    curves = (
        ("a", lift, "lift", "Lift, $C_L$"),
        ("b", drag, "drag", "Drag, $C_D$"),
    )
    for axis, (tag, coefficient, name, label) in zip(axes, curves, strict=True):
        axis.plot(beats, coefficient, color=PALETTE["teal"], label="Computed")
        legend = "Published"
        for start, end, down in strokes(beats):
            if down:
                axis.axvspan(beats[start], beats[end], color="0.92", zorder=0)
            mean = reference[f"{'downstroke' if down else 'upstroke'}_{name}_coefficient"]
            axis.plot(beats[[start, end]], [mean, mean], color=PALETTE["red"], label=legend)
            legend = None
        for edge in window:
            axis.axvline(edge, color="0.5", linestyle=":", linewidth=0.8)
        axis.set_ylabel(label)
        axis.text(0.02, 0.92, f"({tag})", transform=axis.transAxes, ha="left", va="top")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    axes[1].set_xlabel("Time, $t/T$")
    save_validation_figure(fig, path)


def print_means(label: str, means: list[float], reference: dict[str, float], key: str) -> None:
    """Print the mean lift and drag coefficients beside the published ones."""
    lift, drag = means
    print(
        f"{label:<11} C_L {lift:+.2f} (reference {reference[key + '_lift_coefficient']:.2f})"
        f"   C_D {drag:+.2f} (reference {reference[key + '_drag_coefficient']:.2f})"
    )


def main() -> None:
    """Print the mean coefficients of a run beside the published values."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--case-dir", type=Path, default=CASE_DIR, help="folder with samples/")
    parser.add_argument(
        "--start-periods", type=float, default=2.0, help="wing beats left out as start-up"
    )
    parser.add_argument("--plot", action="store_true", help="draw the coefficients over the beats")
    options = parser.parse_args()
    forces = read_history(options.case_dir / "samples/forces_of_parts.csv", patch="bat/wings")
    beats = forces["time"] / PERIOD
    lift, drag = forces["total_force_z"] / FORCE_SCALE, forces["total_force_x"] / FORCE_SCALE
    print(f"period {PERIOD:.4f} s; record to t = {beats[-1]:.1f} periods")

    last = int(beats[-1] + 1.0e-9)
    first = max(options.start_periods, last - WINDOW_PERIODS)
    enough = last - first >= 1
    reference = published_values()
    if options.plot:
        window = (first, last) if enough else ()
        plot_forces(beats, lift, drag, window, reference, options.case_dir / "media/bat_forces")
    if not enough:
        print(f"no whole period after {options.start_periods:g} periods of start-up yet")
        return

    inside = (beats >= first - 1.0e-9) & (beats <= last + 1.0e-9)
    beats, lift, drag = beats[inside], lift[inside], drag[inside]
    print(f"window: periods {first:g} to {last}")
    print_means(
        "cycle", [np.trapezoid(c, beats) / np.ptp(beats) for c in (lift, drag)], reference, "mean"
    )
    for down, name in ((True, "downstroke"), (False, "upstroke")):
        print_means(name, [stroke_mean(beats, c, down) for c in (lift, drag)], reference, name)


if __name__ == "__main__":
    main()
