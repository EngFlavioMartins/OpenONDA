#!/usr/bin/env python3
"""Elastically mounted cylinder: the coupled run against the published values of Verma and De (2022).

Reads the run in samples/ and solution/, the analysis of the run in analysis/S2/ and the published
values in assets/published_values.csv, and writes PNG figures to figures/:

    forces                drag and lift coefficients against time, the statistics window shaded
    displacement          streamwise and cross-flow displacement against time
    path                  x-y path of the cylinder axis over the statistics window
    response              A_y* = [(y/D)_max + |(y/D)_min|]/2 and the rms lift coefficient over the
                          window against table II of Verma and De (2022); A_x* and A_y* as the mean
                          of the highest 20 % of the peaks; the frequency ratios f_x/f_n and f_y/f_n
    phase_average         displacements, drag and lift over the cycle of the cross-flow
                          displacement in 64 bins, with the cycle-to-cycle band
    spectra               power spectral densities of the same over the window
    wake_profiles         mean and rms of u and omega_z on the lines 2 D and 4 D behind the axis
    circulation_budget    net circulation of the particles and its residual
    coupling_diagnostics  residuals, coupling iterations, near-wall circulation ratio and boundary
                          mismatch per coupling interval

f_n is the natural frequency of the springs, U/(U_r D). A figure whose data are missing is
skipped with a message.

Usage, from the case directory:
    python -m assets.plot_results [--run ur_<U_r>] [--case-dir DIR] [--analysis DIR] [--figures DIR]
"""

from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "part2_analysis"))

import plots  # noqa: E402
from plots import panel  # noqa: E402

CASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ""  # the run of setup.py; ur_<U_r> for another reduced velocity
ANALYSES = {"": "S2"}
PUBLISHED = CASE_DIR / "assets/published_values.csv"

DIAMETER = 1.0  # m
FREESTREAM_SPEED = 1.0  # m/s
TIME_SCALE = FREESTREAM_SPEED / DIAMETER
TIME_LABEL = r"$tU_\infty/D$"
BODY = "cylinder"

FORCES = [
    panel(r"$C_D$", f"{BODY}.drag_coefficient"),
    panel(r"$C_L$", f"{BODY}.lift_coefficient"),
]
DISPLACEMENTS = [
    panel(r"$x/D$", f"{BODY}.displacement_x_over_D"),
    panel(r"$y/D$", f"{BODY}.displacement_y_over_D"),
]
CYCLE = [*DISPLACEMENTS[::-1], *FORCES[::-1]]
SPECTRA = [
    panel(rf"PSD of {item.ylabel}", *(curve.signal for curve in item.curves)) for item in CYCLE
]
LINES = {"x2D": "$x=2D$", "x4D": "$x=4D$"}
QUANTITIES = {
    "velocity_x": (r"$\overline{u}/U_\infty$", r"$u'/U_\infty$", FREESTREAM_SPEED),
    "vorticity_z": (
        r"$\overline{\omega}_z D/U_\infty$",
        r"$\omega_z' D/U_\infty$",
        FREESTREAM_SPEED / DIAMETER,
    ),
}
OFFSETS = {"coupled": -0.08, "comparison": 0.08}
MARKERS = {"coupled": "o", "comparison": "s"}


def natural_period(run):
    """Natural period U_r D / U in s: 6 for the run of setup.py, else from ur_<U_r>."""
    match = re.search(r"ur_([\d.]+)", run)
    return (float(match.group(1)) if match else 6.0) * DIAMETER / FREESTREAM_SPEED


def histories(samples):
    """Force coefficients and displacements of one side, by their names in the analysis."""
    forces = plots.read_history(samples / "forces_history.csv")
    motion = plots.read_history(samples / "motion_history.csv")
    series = {}
    if forces is not None:
        time = forces["time"].to_numpy()
        for column in ("drag_coefficient", "lift_coefficient"):
            series[f"{BODY}.{column}"] = (time, forces[column].to_numpy())
    if motion is not None:
        time = motion["time"].to_numpy()
        for axis in "xy":
            series[f"{BODY}.displacement_{axis}_over_D"] = (
                time,
                motion[f"displacement_{axis}"].to_numpy() / DIAMETER,
            )
    return series


def figure_path(series, analysis, path, labels):
    """Path of the cylinder axis in the x-y plane over the statistics window of each side, or
    over the whole record without one."""
    figure, axes = plots.subplots(1, height_cm=9.0, sharex=False)
    axis = axes[0, 0]
    for side in plots.SIDES:
        if f"{BODY}.displacement_x_over_D" not in series.get(side, {}):
            continue
        time, x = series[side][f"{BODY}.displacement_x_over_D"]
        _, y = series[side][f"{BODY}.displacement_y_over_D"]
        window = analysis.window(side)
        inside = (time >= window[0]) & (time <= window[1]) if window else np.ones_like(time, bool)
        axis.plot(x[inside], y[inside], **plots.line_style(side))
    axis.set_aspect("equal", adjustable="datalim")
    axis.set_xlabel(r"$x/D$")
    axis.set_ylabel(r"$y/D$")
    plots.top_legend(figure, plots.legend_handles([], [s for s in plots.SIDES if series.get(s)], labels))
    plots.save(figure, path)


def response_values(summary):
    """Amplitudes and frequency ratios of one side with their error bars: the standard error from
    the cycle scatter; half the frequency resolution for the spectral peak of f_x/f_n."""
    amplitude = {
        axis: plots.value(summary, f"{BODY}.amplitude_{axis}_over_D.top_20_percent_peak_mean")
        for axis in "xy"
    }
    frequency_x = (summary or {}).get("frequency_ratio_x")
    return {
        "amplitude": [amplitude["x"], amplitude["y"]],
        "frequency": [
            None
            if frequency_x is None
            else (frequency_x["value"], 0.5 * frequency_x["frequency_resolution_ratio"]),
            plots.value(summary, "frequency_ratio_y_from_cycles"),
        ],
    }


def peak_to_peak(series, analysis):
    """A_y* = [(y/D)_max + |(y/D)_min|]/2 and the rms lift coefficient over the window, the
    definitions of Verma and De (2022); None without a window."""
    window = analysis.window()
    if window is None or f"{BODY}.displacement_y_over_D" not in series:
        return None
    time, y = series[f"{BODY}.displacement_y_over_D"]
    inside = (time >= window[0]) & (time <= window[1])
    lift_time, lift = series[f"{BODY}.lift_coefficient"]
    lift = lift[(lift_time >= window[0]) & (lift_time <= window[1])]
    return 0.5 * (y[inside].max() - y[inside].min()), float(np.sqrt(np.mean(lift**2)))


def figure_published(series, analysis, path, labels):
    """A_y* and the rms lift coefficient against table II of Verma and De (2022)."""
    ours = peak_to_peak(series, analysis)
    if ours is None:
        return "waits for the statistics window"
    rows = plots.read_published(PUBLISHED)
    figure, axes = plots.subplots(1, 2, height_cm=7.0, sharex=False, wspace=0.45)
    for axis, (quantity, label, value) in zip(
        axes[0], (("A_y*", r"$A_y^*$", ours[0]), ("C_L,rms", r"$C_{L,\mathrm{rms}}$", ours[1]))
    ):
        for index, row in enumerate(plots.published(rows, quantity, {"m*": 2.0})):
            plots.published_marker(
                axis,
                0.15 * index,
                row,
                {"marker": "s", "color": "0.35", "markersize": 4.0},
                f"{plots.source_label(row)}, {row['location'].split(', ')[-1]}",
            )
        axis.plot(-0.2, value, marker="o", linestyle="none", **plots.line_style("coupled"),
                  label=labels["coupled"])
        axis.set_xlim(-0.6, 0.8)
        axis.set_xticks(())
        axis.set_ylabel(label)
    plots.top_legend(figure, axes[0, 0].get_legend_handles_labels()[0])
    plots.save(figure, path)
    return None


def figure_response(analysis, path, labels):
    """Amplitudes and frequency ratios of the coupled run."""
    figure, axes = plots.subplots(1, 2, height_cm=7.0, sharex=False, wspace=0.45)
    names = {"amplitude": (r"$A_x^*$", r"$A_y^*$"), "frequency": (r"$f_x/f_n$", r"$f_y/f_n$")}
    for side in ("coupled",):
        values = response_values(analysis.side(side))
        for axis, entries in zip(axes[0], values.values(), strict=True):
            for index, entry in enumerate(entries):
                if entry is None:
                    continue
                axis.errorbar(
                    index + OFFSETS[side],
                    entry[0],
                    yerr=entry[1],
                    marker=MARKERS[side],
                    linestyle="none",
                    capsize=2.0,
                    color=plots.line_style(side)["color"],
                    label=labels[side] if index == 0 else None,
                )
    for axis, (kind, ticks) in zip(axes[0], names.items(), strict=True):
        axis.set_xlim(-0.5, 1.5)
        axis.set_xticks((0, 1), ticks)
        axis.minorticks_off()
        axis.set_ylabel("amplitude" if kind == "amplitude" else "frequency ratio")
    plots.top_legend(figure, axes[0, 0].get_legend_handles_labels()[0])
    plots.save(figure, path)


def main():
    parser = plots.run_parser(
        __doc__,
        CASE_DIR,
        "reduced velocity, ur_<U_r> as setup.py names it; empty for the run of setup.py",
        DEFAULT_RUN,
    )
    arguments = parser.parse_args()
    run = arguments.run
    case_dir = arguments.case_dir.resolve()
    analysis = plots.Analysis(arguments.analysis or case_dir / "analysis" / ANALYSES.get(run, run))
    figures = arguments.figures or CASE_DIR / "figures" / run
    solution = case_dir / "solution" / run
    labels = plots.SIDE_LABELS
    period = natural_period(run)

    series = {"coupled": histories(case_dir / "samples" / run)}
    if not series["coupled"]:
        print(f"forces: waits for {case_dir / 'samples' / run / 'forces_history.csv'}")
        return
    print(f"Coupled run in {case_dir / 'samples' / run}; analysis {analysis.folder}")
    window = analysis.window()
    for name, panels in (("forces", FORCES), ("displacement", DISPLACEMENTS)):
        plots.figure_histories(
            series,
            panels,
            figures / name,
            time_scale=TIME_SCALE,
            time_label=TIME_LABEL,
            window=window,
            labels=labels,
        )
    figure_path(series, analysis, figures / "path", labels)
    if analysis.has_statistics():
        print(f"Statistics window {window[0]:g}-{window[1]:g} s")
        figure_response(analysis, figures / "response", labels)
        plots.report(
            "published", figure_published(series["coupled"], analysis, figures / "published", labels)
        )
        plots.report(
            "phase_average",
            plots.figure_phase_average(
                analysis,
                CYCLE,
                figures / "phase_average",
                phase_label=r"phase of the cross-flow cycle $t/T$",
                labels=labels,
            ),
        )
        plots.report(
            "spectra",
            plots.figure_spectra(
                analysis,
                SPECTRA,
                figures / "spectra",
                frequency_scale=period,
                frequency_label=r"$f/f_n$",
                maximum=5.0,
                labels=labels,
            ),
        )
        plots.report(
            "wake_profiles",
            plots.figure_wake_profiles(
                analysis,
                LINES,
                QUANTITIES,
                figures / "wake_profiles",
                position_label="$y/D$",
                labels=labels,
                length=DIAMETER,
            ),
        )
    else:
        print(
            "response, phase_average, spectra, wake_profiles: wait for the statistics: "
            + analysis.reason()
        )
    plots.report(
        "circulation_budget",
        plots.figure_circulation(
            analysis, figures / "circulation_budget", time_scale=TIME_SCALE, time_label=TIME_LABEL
        ),
    )
    plots.report(
        "coupling_diagnostics",
        plots.figure_diagnostics(
            plots.read_diagnostics(solution),
            plots.coupler_configuration(solution),
            figures / "coupling_diagnostics",
            time_scale=TIME_SCALE,
            time_label=TIME_LABEL,
            window=window,
            speed=FREESTREAM_SPEED,
        ),
    )


if __name__ == "__main__":
    main()
