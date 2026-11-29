#!/usr/bin/env python3
"""Elastically mounted cylinder against published values.

validation          the laminar point of Dorogi and Baranyi (2018), Re = 150, U* = 5.8837,
                    m* = 10, zeta = 0, natural frequency in vacuum, run with
                    python setup.py --reynolds-number 150 --reduced-velocity 5.8837
                        --mass-ratio 10 --damping-ratio 0 --frequency-in-vacuum --end-time 147.12
                    into solution/re_150_vstar_5.8837_mstar_10_zeta_0_vacuum: rms of the streamwise
                    and cross-flow displacement and of the drag and lift coefficients, each about
                    its mean, against their Table 1 (and Tables 2-3, which print C_L,rms
                    otherwise for the same run)
validation_b1_b2    B1 and B2 in context: cross-flow amplitude A_y* = [(y/D)_max + |(y/D)_min|]/2
                    and frequency ratio f_y/f_n against the reduced velocity, with the 2-DOF
                    experiment of Jauvtis and Williamson (2004) and the 2D and 3D simulations at
                    Re = 1000 of Verma and De (2022), both read from Fig. 11 of Verma and De

The published values are in assets/published_values.csv, with their reading uncertainty as error
bars. Our values come from the analysis of each run (summary.json in analysis/S2_B1/,
analysis/S2_B2/ or analysis/<run>/), over the last ten natural periods, with their standard errors
from the cycle scatter; a run without an analysis is analysed here from its samples the same way.
A_y* uses the extremes of the cross-flow displacement over that window, the definition of Verma and
De, from the samples. Our reduced velocity of B1 and B2 uses the natural frequency in water
(C_A = 1); which natural frequency the published U_r uses was not checked. A run that has not been
made is left out with a message.

Usage, from the case directory:
    python -m assets.plot_validation [--case-dir DIR] [--comparison-dir DIR] [--figures DIR]
"""

import argparse
from dataclasses import replace
from pathlib import Path
import sys

from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "part2_analysis"))

import analyse  # noqa: E402
from assets.plot_results import (  # noqa: E402
    ANALYSES,
    BODY,
    DIAMETER,
    FREESTREAM_SPEED,
    natural_period,
)
import plots  # noqa: E402

CASE_DIR = Path(__file__).resolve().parents[1]
PUBLISHED = CASE_DIR / "assets/published_values.csv"
POINT_RUN = "re_150_vstar_5.8837_mstar_10_zeta_0_vacuum"  # Dorogi and Baranyi (2018)
CONTEXT_RUNS = ("re_6400_vstar_7.68", "re_8300_vstar_9.96")  # B1, B2
END_PERIODS = 25  # natural periods of a run, as setup.py
# Dorogi and Baranyi's quantities: our statistic (the standard deviation over the window is the
# rms about the mean), its symbol and the scale of the axis
POINT_QUANTITIES = {
    "x0_rms/D": (f"{BODY}.displacement_x_over_D.std", r"$10^3\,x_{0,\mathrm{rms}}/D$", 1e3),
    "y0_rms/D": (f"{BODY}.displacement_y_over_D.std", r"$y_{0,\mathrm{rms}}/D$", 1.0),
    "C_D,rms": (f"{BODY}.drag_coefficient.std", r"$C_{D,\mathrm{rms}}$", 1.0),
    "C_L,rms": (f"{BODY}.lift_coefficient.std", r"$C_{L,\mathrm{rms}}$", 1.0),
}
POSITIONS = {"published": 0.0, "comparison": 1.0, "coupled": 2.0}
OFFSETS = {"coupled": 0.1, "comparison": -0.1}  # of our markers along the reduced velocity
JAUVTIS = "Jauvtis & Williamson (2004), re-plotted by Verma & De (2022)"
VERMA = "Verma & De (2022)"
STYLES = {
    "Dorogi & Baranyi (2018)": {"marker": "D", "color": plots.COLORS["text"]},
    JAUVTIS: {"marker": "D", "color": plots.COLORS["text"]},
    "2D": {"marker": "v", "color": plots.COLORS["teal"]},
    "3D": {"marker": "^", "color": plots.COLORS["green"]},
}


def definition(run):
    """The analysis of B1 for the folders and natural period of another operating point."""
    period = natural_period(run)
    return replace(
        analyse.runs()["S2_B1"],
        name=run,
        samples=f"samples/{run}",
        comparison_samples=f"reference_flow/samples/{run}",
        natural_period=period,
        end_time=END_PERIODS * period,
    )


def statistics(case_dir, comparison_dir, run):
    """Summaries of the coupled run and its reference, and their sample folders."""
    folders = {
        "coupled": case_dir / "samples" / run,
        "comparison": comparison_dir / "reference_flow/samples" / run,
    }
    analysis = plots.Analysis(case_dir / "analysis" / ANALYSES.get(run, run))
    summaries = plots.run_statistics(analysis, definition(run), folders)
    for side, summary in summaries.items():
        if summary is None:
            print(f"validation: waits for the {side} statistics of {run}")
    return summaries, folders


def half_range_amplitude(samples, summary):
    """A_y* = [(y/D)_max + |(y/D)_min|]/2 over the statistics window, the definition of Verma and
    De (2022), with no standard error; the summary holds only the mean per-cycle extremes."""
    motion = plots.read_history(samples / "motion_history.csv")
    window = summary["window"]
    inside = (motion["time"] >= window["start_s"]) & (motion["time"] <= window["end_s"])
    y = motion["displacement_y"][inside].to_numpy() / DIAMETER
    return 0.5 * (y.max() + abs(y.min())), float("nan")


def kind(row):
    """The legend entry of a published row: the experiment, or the 2D or the 3D simulations of
    Verma and De."""
    if row["source"] == JAUVTIS:
        return JAUVTIS
    return "3D" if "3D DNS" in row["conditions"] else "2D"


def figure_point(rows, summaries, path):
    """Dorogi and Baranyi's rms values against ours, one panel per quantity."""
    figure, axes = plots.subplots(
        2,
        2,
        height_cm=10.0,
        sharex=False,
        wspace=0.55,
        hspace=0.25,
        top_cm=plots.legend_height(3, 3) + 0.2,
    )
    for axis, (quantity, (key, symbol, scale)) in zip(
        axes.flat, POINT_QUANTITIES.items(), strict=True
    ):
        chosen = plots.published(rows, quantity)
        for index, row in enumerate(chosen):
            offset = 0.12 * (index - 0.5 * (len(chosen) - 1))
            plots.published_marker(
                axis,
                POSITIONS["published"] + offset,
                row,
                STYLES[row["source"]],
                plots.source_label(row),
                scale=scale,
            )
        for side, summary in summaries.items():
            entry = plots.value(summary, key)
            if entry is not None:
                entry = (entry[0] * scale, entry[1] * scale)
            plots.our_marker(axis, POSITIONS[side], entry, side, plots.SIDE_LABELS[side])
        axis.set_xlim(-0.6, 2.6)
        axis.set_xticks([])
        axis.minorticks_off()
        # From zero, so that the panels compare sizes
        axis.set_ylim(0.0, 1.25 * axis.get_ylim()[1])
        axis.set_ylabel(symbol)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    plots.top_legend(figure, handles, ncol=3)
    plots.save(figure, path)


def figure_context(rows, runs, path):
    """B1 and B2 against the experiment and the simulations of Verma and De, against U_r."""
    figure, axes = plots.subplots(2, height_cm=12.5, top_cm=plots.legend_height(5, 1))
    amplitude, frequency = axes[:, 0]
    entries = {}
    for row in plots.published(rows, "A_y*") + plots.published(rows, "f_y/f_ny"):
        axis = amplitude if row["quantity"] == "A_y*" else frequency
        entry = kind(row)
        label = (
            plots.source_label(row)
            if entry == JAUVTIS
            else plots.plain(f"{VERMA}, {entry}, Re 1000")
        )
        x, half_width = plots.position(row, "U_r")
        plots.published_marker(axis, x, row, STYLES[entry], None, xerr=half_width)
        entries.setdefault(label, STYLES[entry])
    for run, (summaries, folders) in runs.items():
        for side, summary in summaries.items():
            if summary is None:
                continue
            x = natural_period(run) * FREESTREAM_SPEED / DIAMETER + OFFSETS[side]
            plots.our_marker(amplitude, x, half_range_amplitude(folders[side], summary), side)
            plots.our_marker(
                frequency, x, plots.value(summary, "frequency_ratio_y_from_cycles"), side
            )
    amplitude.set_ylabel(r"$A_y^*$")
    frequency.set_ylabel(r"$f_y/f_n$")
    for axis in axes[:, 0]:
        axis.margins(y=0.15)
    frequency.set_xlim(6.5, 10.5)
    frequency.set_xlabel(r"$U^*=U_\infty/(f_nD)$")
    handles = [
        Line2D([], [], linestyle="none", label=label, **style) for label, style in entries.items()
    ]
    handles += [
        Line2D([], [], linestyle="none", label=plots.SIDE_LABELS[side], **plots.SIDE_MARKERS[side])
        for side in ("comparison", "coupled")
    ]
    plots.top_legend(figure, handles, ncol=1)
    plots.save(figure, path)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--case-dir",
        type=Path,
        default=CASE_DIR,
        help="case folder of the coupled runs (default: this case)",
    )
    parser.add_argument(
        "--comparison-dir", type=Path, help="case folder of the FVM-only runs (default: --case-dir)"
    )
    parser.add_argument("--figures", type=Path, default=CASE_DIR / "figures", help="output folder")
    arguments = parser.parse_args()
    case_dir = arguments.case_dir.resolve()
    comparison_dir = (arguments.comparison_dir or case_dir).resolve()
    rows = plots.read_published(PUBLISHED)

    summaries, _ = statistics(case_dir, comparison_dir, POINT_RUN)
    figure_point(rows, summaries, arguments.figures / "validation")
    runs = {run: statistics(case_dir, comparison_dir, run) for run in CONTEXT_RUNS}
    figure_context(rows, runs, arguments.figures / "validation_b1_b2")


if __name__ == "__main__":
    main()
