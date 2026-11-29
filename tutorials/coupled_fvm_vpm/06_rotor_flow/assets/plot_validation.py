#!/usr/bin/env python3
"""Rotor with meshed blades against the ideal rotor, written to figures/validation.png.

This rotor has no measurements; the figure sets the mean thrust and power coefficients of the
coupled run and of the VLM rotor beside two theoretical bounds, drawn as lines and labelled as
theory:

    Betz limit          one-dimensional momentum theory: C_P = 16/27 at C_T = 8/9
    Glauert optimum     the ideal rotor with wake rotation at the tip-speed ratio of the case,
                        lambda = 7, without the annuli inside the hub radius, r/R < 1/6: at each
                        local speed ratio x = lambda r/R the axial induction a solves
                        x^2 = (1 - a)(4a - 1)^2/(1 - 3a), the tangential one is
                        a' = (1 - 3a)/(4a - 1), and C_P = (8/lambda^2) int a'(1 - a) x^3 dx,
                        C_T = (8/lambda^2) int a(1 - a) x dx (Glauert 1935)

Both bounds are for infinitely many blades without profile drag; three blades with drag stay below
them. Our values are the window means of the analysis (summary.json in analysis/S3/) with their
standard errors from the cycle scatter; without an analysis they are computed here from the samples
the same way.

Usage, from the case directory:
    python -m assets.plot_validation [--case-dir DIR] [--comparison-dir DIR] [--figures DIR]
"""

import argparse
from pathlib import Path
import sys

from matplotlib.lines import Line2D
import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "part2_analysis"))

import analyse  # noqa: E402
from assets.plot_results import ANALYSIS, LABELS, ROTOR_RADIUS, VLM_DIR  # noqa: E402
import plots  # noqa: E402

CASE_DIR = Path(__file__).resolve().parents[1]
TIP_SPEED_RATIO = 7.0
HUB_RADIUS = 1.0  # m
BETZ = {"thrust": 8.0 / 9.0, "power": 16.0 / 27.0}
POSITIONS = {"comparison": 0.0, "coupled": 1.0}
THEORY_LABELS = {
    "Betz limit": "Betz limit (theory)",
    "Glauert optimum": r"Glauert optimum, $\lambda=7$ (theory)",
}
THEORY_STYLES = {
    "Betz limit": {"color": plots.COLORS["text"], "linestyle": "--"},
    "Glauert optimum": {"color": plots.COLORS["text"], "linestyle": ":"},
}


def glauert_optimum(tip_speed_ratio, hub_fraction, points=2001):
    """Thrust and power coefficients of Glauert's optimum rotor from the hub to the tip."""
    x = np.linspace(hub_fraction * tip_speed_ratio, tip_speed_ratio, points)
    # The optimum axial induction lies between 1/4 (x -> 0) and 1/3 (x -> infinity)
    a = np.array(
        [
            brentq(
                lambda a, x=x: (1 - a) * (4 * a - 1) ** 2 / (1 - 3 * a) - x**2,
                0.25 + 1e-12,
                1.0 / 3.0 - 1e-12,
            )
            for x in x
        ]
    )
    tangential = (1 - 3 * a) / (4 * a - 1)
    scale = 8.0 / tip_speed_ratio**2
    return {
        "thrust": scale * np.trapezoid(a * (1 - a) * x, x),
        "power": scale * np.trapezoid(tangential * (1 - a) * x**3, x),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--case-dir",
        type=Path,
        default=CASE_DIR,
        help="case folder of the coupled run (default: this case)",
    )
    parser.add_argument(
        "--comparison-dir",
        type=Path,
        default=VLM_DIR,
        help="case folder of the VLM rotor (default: ../../vpm/06_rotor_flow)",
    )
    parser.add_argument("--figures", type=Path, default=CASE_DIR / "figures", help="output folder")
    arguments = parser.parse_args()
    case_dir = arguments.case_dir.resolve()
    analysis = plots.Analysis(case_dir / "analysis" / ANALYSIS)
    summaries = plots.run_statistics(
        analysis,
        analyse.runs()["S3"],
        {
            "coupled": case_dir / "samples",
            "comparison": arguments.comparison_dir.resolve() / "samples/rotor",
        },
    )
    theory = {
        "Betz limit": BETZ,
        "Glauert optimum": glauert_optimum(TIP_SPEED_RATIO, HUB_RADIUS / ROTOR_RADIUS),
    }
    for name, values in theory.items():
        print(f"{name}: C_T = {values['thrust']:.3f}, C_P = {values['power']:.3f}")
    for side, summary in summaries.items():
        if summary is None:
            print(f"validation: waits for the {side} statistics")

    figure, axes = plots.subplots(
        1, 2, height_cm=7.5, sharex=False, wspace=0.5, top_cm=plots.legend_height(4, 2)
    )
    for axis, (name, symbol) in zip(
        axes[0], (("thrust", r"$C_T$"), ("power", r"$C_P$")), strict=True
    ):
        for bound, values in theory.items():
            axis.axhline(values[name], linewidth=plots.LINE_WIDTH, **THEORY_STYLES[bound])
        for side, summary in summaries.items():
            plots.our_marker(
                axis, POSITIONS[side], plots.value(summary, f"rotor.{name}_coefficient.mean"), side
            )
        axis.set_xlim(-0.6, 1.6)
        axis.set_xticks([])
        axis.minorticks_off()
        axis.set_ylim(0.0, 1.0)
        axis.set_ylabel(f"mean {symbol}")
    handles = [
        Line2D([], [], linewidth=plots.LINE_WIDTH, label=THEORY_LABELS[bound], **style)
        for bound, style in THEORY_STYLES.items()
    ]
    handles += [
        Line2D([], [], linestyle="none", label=LABELS[side], **plots.SIDE_MARKERS[side])
        for side in ("comparison", "coupled")
    ]
    plots.top_legend(figure, handles, ncol=2)
    plots.save(figure, arguments.figures / "validation")


if __name__ == "__main__":
    main()
