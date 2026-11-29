#!/usr/bin/env python3
"""Pitching NACA 0012 against published values, written to figures/validation.png.

(a) Mean thrust coefficient C_T = -mean C_D at Re = 500, 13.5 deg about the quarter chord,
    omega c/U = 4 and 6, against Table 2 of Zaman et al. (2012). The runs are
    python setup.py --reynolds-number 500 --pitch-amplitude 13.5 --frequency 0.6366197723675814
    and --frequency 0.954929658551372, in solution/re_500_pitch_13.5_f_0.63662 and
    solution/re_500_pitch_13.5_f_0.95493, with their FVM-only runs in reference_flow/.
(b) Mean drag coefficient of the default motion (Re = 1000, 10 deg, omega c/U = 1.26) against
    that of the airfoil at rest at Re = 1000, about 0.12 (Kurtulus 2015).

The published values are in assets/published_values.csv; Zaman et al. give no uncertainty. Our
values are the window means of the analysis of each run (summary.json in analysis/S1/ and
analysis/<run>/), with their standard errors from the cycle scatter as error bars. A run without
an analysis is analysed here from its samples, over its last 15 pitch periods (Zaman et al.
average the last 20 of 25 cycles). A run that has not been made is left out with a message.

Usage, from the case directory:
    python -m assets.plot_validation [--case-dir DIR] [--comparison-dir DIR] [--figures DIR]
"""

import argparse
from dataclasses import replace
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "part2_analysis"))

import analyse  # noqa: E402
import plots  # noqa: E402

CASE_DIR = Path(__file__).resolve().parents[1]
PUBLISHED = CASE_DIR / "assets/published_values.csv"
CHORD = 1.0  # m
FREESTREAM_SPEED = 1.0  # m/s
DEFAULT_FREQUENCY = 0.2  # Hz, the default motion
# Runs of the points of Zaman et al. (2012): pitch frequency in Hz, from omega c/U = 4 and 6
THRUST_RUNS = {
    "re_500_pitch_13.5_f_0.63662": 0.6366197723675814,
    "re_500_pitch_13.5_f_0.95493": 0.954929658551372,
}
VALIDATION_PERIODS = 15  # last pitch periods of a run analysed here, of the 20 it runs
OFFSETS = {"coupled": 0.1, "comparison": -0.1}  # of the markers along omega c/U
PUBLISHED_STYLES = {
    "Zaman et al. (2012)": {"marker": "D", "color": plots.COLORS["text"]},
    "Kurtulus (2015)": {"marker": "^", "color": plots.COLORS["text"]},
}


def reduced_frequency(frequency):
    """omega c / U of a pitch frequency in Hz."""
    return 2.0 * math.pi * frequency * CHORD / FREESTREAM_SPEED


def mean_drag(case_dir, comparison_dir, run, frequency):
    """Mean drag coefficient (value, standard error) of the coupled run and its reference."""
    folder = Path(run) if run else Path()
    analysis = plots.Analysis(case_dir / "analysis" / (run or "S1"))
    definition = analyse.runs()["S1"]
    if run:
        definition = replace(
            definition,
            name=run,
            frequency=frequency,
            end_time=math.inf,
            window_periods=VALIDATION_PERIODS,
        )
    summaries = plots.run_statistics(
        analysis,
        definition,
        {
            "coupled": case_dir / "samples" / folder,
            "comparison": comparison_dir / "reference_flow/samples" / folder,
        },
    )
    return {
        side: plots.value(summary, "airfoil.drag_coefficient.mean")
        for side, summary in summaries.items()
    }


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

    figure, axes = plots.subplots(
        1, 2, height_cm=7.5, sharex=False, wspace=0.5, top_cm=plots.legend_height(4, 2) + 0.5
    )
    thrust, drag = axes[0]
    labelled = set()

    def label(text):
        """A legend entry once per figure."""
        if text in labelled:
            return None
        labelled.add(text)
        return plots.plain(text)

    for row in plots.published(rows, "mean thrust coefficient"):
        plots.published_marker(
            thrust, row["at"]["k"], row, PUBLISHED_STYLES[row["source"]], label(row["source"])
        )
    for run, frequency in THRUST_RUNS.items():
        means = mean_drag(case_dir, comparison_dir, run, frequency)
        for side, entry in means.items():
            if entry is None:
                print(f"validation: waits for the {side} run {run}")
                continue
            # Thrust is the drag with the opposite sign
            plots.our_marker(
                thrust,
                reduced_frequency(frequency) + OFFSETS[side],
                (-entry[0], entry[1]),
                side,
                label(plots.SIDE_LABELS[side]),
            )
    for row in plots.published(rows, "mean drag coefficient, fixed airfoil"):
        plots.published_marker(
            drag, 0.0, row, PUBLISHED_STYLES[row["source"]], label(row["source"])
        )
    for side, entry in mean_drag(case_dir, comparison_dir, None, DEFAULT_FREQUENCY).items():
        plots.our_marker(
            drag,
            reduced_frequency(DEFAULT_FREQUENCY) + OFFSETS[side],
            entry,
            side,
            label(plots.SIDE_LABELS[side]),
        )

    thrust.set_xlim(3.0, 7.0)
    thrust.set_ylabel(r"mean $C_T$")
    thrust.set_title(r"$\mathrm{Re}=500$, $13.5^\circ$")
    drag.set_xlim(-0.5, 1.75)
    drag.set_ylabel(r"mean $C_D$")
    drag.set_title(r"$\mathrm{Re}=1000$, $10^\circ$")
    for axis in axes[0]:
        axis.margins(y=0.15)
        axis.set_xlabel(r"$\omega c/U_\infty$")
    handles = [handle for axis in axes[0] for handle in axis.get_legend_handles_labels()[0]]
    plots.top_legend(figure, handles, ncol=2)
    plots.save(figure, arguments.figures / "validation")


if __name__ == "__main__":
    main()
