#!/usr/bin/env python3
"""Tandem cylinders against published values, written to figures/validation.png.

Left column, Re = 100 and L/D = 8: the run python setup.py --reynolds-number 100 (solution/
fixed_re100, with its FVM-only run reference_flow/solution/fixed_re100) against Didier (2007) and
Sharman et al. (2005) as Didier re-plots them. Right column, Re = 150: the run of allrun.sh
(solution/fixed) against the tandem simulations of Liu and An (2018) at L/D = 5, 10 and 20, which
bracket L/D = 8, and the single cylinder of Qu et al. (2013). Rows: the Strouhal number, the lag of
the downstream lift behind the upstream lift, the mean drag and the rms lift; filled markers are the
upstream cylinder, open ones the downstream cylinder.

The published values are in assets/published_values.csv, with their reading uncertainty as error
bars. Liu and An give St/St_single at L/D = 10; it is plotted times their single-cylinder
St = 0.184. Didier's lag, 3.8 pi from the cross-correlation of the lifts, is plotted wrapped to [-pi, pi).
Our values come from the analysis of each run (summary.json in analysis/S4a/ or
analysis/fixed_re100/) over the whole cycles after 100 s, with their standard errors from the cycle
scatter; a run without an analysis is analysed here from its samples the same way. Our Strouhal
number is that of the upstream cylinder (both cylinders shed at one frequency) and our lag is the
negative of the phase of the downstream lift relative to the upstream one at the peak of their
cross-spectrum, wrapped the same way. A run that has not been made is left out with a message.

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
from assets.plot_results import ANALYSES, window_lag, wrapped  # noqa: E402
import plots  # noqa: E402

CASE_DIR = Path(__file__).resolve().parents[1]
PUBLISHED = CASE_DIR / "assets/published_values.csv"
RUNS = {100.0: "fixed_re100", 150.0: "fixed"}  # Reynolds number: run folder
SPACING = 8.0  # L/D of the case
SINGLE_DOMAIN = {"H": 160.0}  # the wider of the two domains of Qu et al. (2013)
DIDIER = "Didier (2007)"
SHARMAN = "Sharman et al. (2005), re-plotted by Didier (2007)"
LIU = "Liu & An (2018)"
QU = "Qu et al. (2013)"
SOURCE_MARKERS = {DIDIER: "D", SHARMAN: "v", LIU: "^"}
# Left column: one position per source and side; right column: L/D, ours beside L/D = 8
CATEGORIES = {DIDIER: 0.0, SHARMAN: 1.0, "comparison": 2.0, "coupled": 3.0}
OFFSETS = {"comparison": -0.45, "coupled": 0.45}
ROWS = ("St", "lag", "drag", "lift")
LABELS = {
    "St": r"$St$",
    "lag": r"lag$/\pi$",
    "drag": r"$\overline{C_D}$",
    "lift": r"$C_{L,\mathrm{rms}}$",
}
# Published quantity of each row and cylinder
QUANTITIES = {
    ("St", None): "St",
    ("lag", None): "lift phase lag between the cylinders, in units of pi",
    ("drag", "upstream"): "mean C_D, upstream cylinder",
    ("drag", "downstream"): "mean C_D, downstream cylinder",
    ("lift", "upstream"): "rms C_L, upstream cylinder",
    ("lift", "downstream"): "rms C_L, downstream cylinder",
}
SINGLE = {
    "St": "St, single cylinder",
    "drag": "mean C_D, single cylinder",
    "lift": "rms C_L, single cylinder",
}
DARK = plots.COLORS["text"]


def definition(run):
    """The analysis of the fixed cylinders for the folders of another run."""
    return replace(
        analyse.runs()["S4a"],
        name=run,
        samples=f"samples/{run}",
        solution=f"solution/{run}",
        comparison_samples=f"reference_flow/samples/{run}",
        comparison_solution=f"reference_flow/solution/{run}",
    )


def ours(summary, row, cylinder):
    """One of our values (value, standard error), or None; ``cylinder`` is None for the Strouhal
    number and the lag, which belong to both."""
    if row == "St":
        return plots.value(summary, "upstream.strouhal_number_from_cycles")
    if row == "lag":
        lag = window_lag(summary)
        return None if lag is None else (lag, float("nan"))
    column = "drag_coefficient.mean" if row == "drag" else "lift_coefficient.std"
    return plots.value(summary, f"{cylinder}.{column}")


def marker(style, cylinder):
    """Filled for the upstream cylinder (and for a value of both), open for the downstream one."""
    return {**style, "markerfacecolor": "white"} if cylinder == "downstream" else style


def as_plotted(row, rows):
    """A published row as plotted: St/St_single times the single-cylinder St of the same paper,
    and a lag wrapped to [-pi, pi)."""
    if row["quantity"] == "St/St_single":
        single = plots.published(rows, "St, single cylinder", {"Re": 150.0}, source=row["source"])
        scale = single[0]["value"]
        return {**row, "value": row["value"] * scale, "uncertainty": row["uncertainty"] * scale}
    if row["quantity"] == QUANTITIES[("lag", None)]:
        return {**row, "value": float(wrapped(row["value"]))}
    return row


def statistics(case_dir, comparison_dir):
    """Summaries of the coupled run and its reference at each Reynolds number."""
    summaries = {}
    for reynolds, run in RUNS.items():
        analysis = plots.Analysis(case_dir / "analysis" / ANALYSES.get(run, run))
        summaries[reynolds] = plots.run_statistics(
            analysis,
            definition(run),
            {
                "coupled": case_dir / "samples" / run,
                "comparison": comparison_dir / "reference_flow/samples" / run,
            },
        )
        for side, summary in summaries[reynolds].items():
            if summary is None:
                print(f"validation: waits for the {side} statistics of {run}")
    return summaries


def legend_handles():
    dark = {"linestyle": "none", "color": DARK}
    return [
        Line2D([], [], marker="D", label=plots.plain(DIDIER), **dark),
        Line2D([], [], marker="v", label=plots.source_label({"source": SHARMAN}), **dark),
        Line2D([], [], marker="^", label=plots.plain(LIU), **dark),
        Line2D(
            [],
            [],
            linestyle=":",
            color=DARK,
            linewidth=plots.LINE_WIDTH,
            label=plots.plain(f"{QU}, single cylinder"),
        ),
        *(
            Line2D(
                [], [], linestyle="none", label=plots.SIDE_LABELS[side], **plots.SIDE_MARKERS[side]
            )
            for side in ("comparison", "coupled")
        ),
        Line2D([], [], marker="o", label="upstream", **dark),
        Line2D([], [], marker="o", markerfacecolor="white", label="downstream", **dark),
    ]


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
    rows = plots.read_published(PUBLISHED)
    summaries = statistics(case_dir, (arguments.comparison_dir or case_dir).resolve())

    figure, axes = plots.subplots(
        4,
        2,
        height_cm=16.0,
        sharex="col",
        sharey="row",
        wspace=0.08,
        top_cm=plots.legend_height(8, 2) + 0.6,
    )
    for (name, cylinder), quantity in QUANTITIES.items():
        left, right = axes[ROWS.index(name)]
        for row in plots.published(rows, quantity, {"Re": 100.0, "L/D": SPACING}):
            style = marker({"marker": SOURCE_MARKERS[row["source"]], "color": DARK}, cylinder)
            plots.published_marker(
                left, CATEGORIES[row["source"]], as_plotted(row, rows), style, None
            )
        for wanted in (quantity, "St/St_single") if name == "St" else (quantity,):
            for row in plots.published(rows, wanted, {"Re": 150.0}, source=LIU):
                style = marker({"marker": SOURCE_MARKERS[LIU], "color": DARK}, cylinder)
                plots.published_marker(right, row["at"]["L/D"], as_plotted(row, rows), style, None)
        for side in ("comparison", "coupled"):
            style = marker({}, cylinder)
            plots.our_marker(
                left, CATEGORIES[side], ours(summaries[100.0][side], name, cylinder), side, **style
            )
            plots.our_marker(
                right,
                SPACING + OFFSETS[side],
                ours(summaries[150.0][side], name, cylinder),
                side,
                **style,
            )
    for name, axis_row in zip(ROWS, axes, strict=True):
        if name in SINGLE:
            for row in plots.published(
                rows, SINGLE[name], {"Re": 150.0, **SINGLE_DOMAIN}, source=QU
            ):
                axis_row[1].axhline(
                    row["value"], color=DARK, linestyle=":", linewidth=plots.LINE_WIDTH
                )
        axis_row[0].set_ylabel(LABELS[name])
        axis_row[0].margins(y=0.2)
    axes[ROWS.index("lag"), 0].set_ylim(-1.0, 1.0)
    axes[ROWS.index("lag"), 0].set_yticks((-0.5, 0.0, 0.5))
    axes[-1, 0].set_xlim(-0.6, 3.6)
    axes[-1, 0].set_xticks([])
    for axis in axes[:, 0]:
        axis.tick_params(axis="x", which="both", bottom=False, top=False)
    axes[-1, 0].set_xlabel(r"$L/D=8$")
    axes[-1, 1].set_xlim(4.0, 21.0)
    axes[-1, 1].set_xlabel(r"$L/D$")
    axes[0, 0].set_title(r"$\mathrm{Re}=100$")
    axes[0, 1].set_title(r"$\mathrm{Re}=150$")
    plots.top_legend(figure, legend_handles(), ncol=2)
    plots.save(figure, arguments.figures / "validation")


if __name__ == "__main__":
    main()
