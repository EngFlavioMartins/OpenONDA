#!/usr/bin/env python3
"""Tandem cylinders: one coupled run against its FVM-only reference.

Reads the coupled run in samples/<run>/ and solution/<run>/, its reference in
reference_flow/samples/<run>/ (none for a heaving run) and the analysis of the run in
analysis/S4a/ (fixed), analysis/S4b/ (heaving) or analysis/<run>/, and writes PNG figures to
figures/<run>/:

    forces                drag and lift coefficients of both cylinders against time, the
                          statistics window shaded
    phase_average         the same over the cycle of the downstream lift (fixed) or of the heave
                          in 64 bins, with the cycle-to-cycle band
    spectra               power spectral densities of lift and drag over the window, against the
                          Strouhal number f D/U
    lift_phase            lift of both cylinders over the last three cycles, and the lag of the
                          downstream lift behind the upstream lift per cycle and over the window
    heave                 heave displacement and lift of the downstream cylinder (heaving runs)
    wake_profiles         mean and rms of u and omega_z on the lines 2 D and 4 D behind each
                          cylinder
    circulation_budget    net circulation of the particles and its residual
    coupling_diagnostics  residuals, coupling iterations, near-wall circulation ratio and the
                          largest boundary mismatch of each domain per coupling interval

A figure whose data are missing is skipped with a message.

Usage, from the case directory:
    python -m assets.plot_results [--run fixed|heaving|fixed_re100] [--case-dir DIR]
        [--comparison-dir DIR] [--analysis DIR] [--figures DIR]
"""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "part2_analysis"))

import plots  # noqa: E402
from plots import Curve, Panel, panel  # noqa: E402
import signals  # noqa: E402

CASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RUN = "fixed"
ANALYSES = {"fixed": "S4a", "heaving": "S4b"}

DIAMETER = 1.0  # m
FREESTREAM_SPEED = 1.0  # m/s
TIME_SCALE = FREESTREAM_SPEED / DIAMETER
TIME_LABEL = r"$tU_\infty/D$"
CYLINDERS = ("upstream", "downstream")
START_AFTER = 100.0  # s, the statistics of the analysis start after the transient
LAST_CYCLES = 3  # of the downstream lift, shown in lift_phase


def both(ylabel, column, scale=1.0):
    return Panel(ylabel, tuple(Curve(f"{name}.{column}", name, scale) for name in CYLINDERS))


FORCES = [both(r"$C_D$", "drag_coefficient"), both(r"$C_L$", "lift_coefficient")]
SPECTRA = [both(r"PSD of $C_L$", "lift_coefficient"), both(r"PSD of $C_D$", "drag_coefficient")]
HEAVE = [
    panel(r"$y/D$", "downstream.displacement_y_over_D"),
    panel(r"$C_L$", "downstream.lift_coefficient"),
]
# Lines 2 D and 4 D behind each cylinder, the upstream one at x = 0 and the downstream one at 8 D
LINES = {
    "upstream_x2D": "$x=2D$",
    "upstream_x4D": "$x=4D$",
    "downstream_x2D": "$x=10D$",
    "downstream_x4D": "$x=12D$",
}
QUANTITIES = {
    "velocity_x": (r"$\overline{u}/U_\infty$", r"$u'/U_\infty$", FREESTREAM_SPEED),
    "vorticity_z": (
        r"$\overline{\omega}_z D/U_\infty$",
        r"$\omega_z' D/U_\infty$",
        FREESTREAM_SPEED / DIAMETER,
    ),
}


def histories(forces, motion=None):
    """Drag and lift of both cylinders, and the heave of the downstream one, by their names in
    the analysis; ``forces`` maps each cylinder to its force file."""
    series = {}
    for name, path in forces.items():
        frame = plots.read_history(path)
        if frame is None:
            continue
        time = frame["time"].to_numpy()
        for column in ("drag_coefficient", "lift_coefficient"):
            series[f"{name}.{column}"] = (time, frame[column].to_numpy())
    frame = plots.read_history(motion) if motion else None
    if frame is not None:
        series["downstream.displacement_y_over_D"] = (
            frame["time"].to_numpy(),
            frame["displacement_y"].to_numpy() / DIAMETER,
        )
    return series


def wrapped(lag):
    """A lag in units of pi, wrapped to [-1, 1): a lag of 2 pi is in phase, so a lead plots
    beside a lag of the same size."""
    return (np.asarray(lag) + 1.0) % 2.0 - 1.0


def cycle_lags(series, start):
    """Lag of the downstream lift behind the upstream lift in each cycle after ``start``, in
    units of pi and wrapped to [-1, 1): the time from an up-crossing of the upstream lift to the next
    up-crossing of the downstream lift (each with its mean over the span removed, crossings
    interpolated linearly, as the analysis finds its cycles), over the upstream period."""
    crossings = {}
    for name in CYLINDERS:
        time, lift = series[f"{name}.lift_coefficient"]
        crossings[name] = signals.upcrossing_window(time, lift, start).edges
    upstream, downstream = crossings["upstream"], crossings["downstream"]
    index = np.searchsorted(upstream, downstream, side="right") - 1
    valid = (index >= 0) & (index < len(upstream) - 1)
    begin = upstream[index[valid]]
    period = upstream[index[valid] + 1] - begin
    return downstream[valid], wrapped(2.0 * (downstream[valid] - begin) / period)


def window_lag(summary):
    """Lag over the window from the cross-spectrum of the analysis, in units of pi in [-1, 1).

    The analysis gives the phase of the downstream lift relative to the upstream one at the peak
    of their cross-spectrum; a lag is its negative."""
    phase = plots.value(summary, "lift_phase_downstream_vs_upstream_deg")
    return None if phase is None else float(wrapped(-phase[0] / 180.0))


def figure_lift_phase(series, analysis, path, labels):
    """Lift of both cylinders over the last cycles of the coupled run, and the lag of the
    downstream lift behind the upstream lift per cycle (markers) and over the window (lines)."""
    sides = [side for side in plots.SIDES if "downstream.lift_coefficient" in series[side]]
    figure, axes = plots.subplots(2, height_cm=10.0, sharex=False, hspace=0.5)
    time, lift = series["coupled"]["downstream.lift_coefficient"]
    if time[-1] <= START_AFTER:
        raise signals.NoWholeCycle(f"the run ends at {time[-1]:g} s")
    edges = signals.upcrossing_window(time, lift, START_AFTER).edges
    end = time[-1]
    if len(edges) <= LAST_CYCLES:
        raise signals.NoWholeCycle(f"{len(edges) - 1} cycles after {START_AFTER:g} s")
    shown = (edges[-LAST_CYCLES - 1], edges[-1])
    for side in sides:
        for index, name in enumerate(CYLINDERS):
            time, lift = series[side][f"{name}.lift_coefficient"]
            inside = (time >= shown[0]) & (time <= shown[1])
            axes[0, 0].plot(
                time[inside] * TIME_SCALE, lift[inside], **plots.line_style(side, index)
            )
        times, lags = cycle_lags(series[side], START_AFTER)
        colour = plots.line_style(side)["color"]
        axes[1, 0].plot(
            times * TIME_SCALE,
            lags,
            marker="o" if side == "coupled" else "s",
            markersize=2.5,
            linestyle="none",
            color=colour,
        )
        lag = window_lag(analysis.side(side))
        if lag is not None:
            axes[1, 0].axhline(
                lag,
                color=colour,
                linestyle="-" if side == "coupled" else "--",
                linewidth=plots.LINE_WIDTH,
            )
    plots.time_axis(axes[0, 0], shown[0] * TIME_SCALE, shown[1] * TIME_SCALE)
    axes[0, 0].set_xlabel(TIME_LABEL)
    axes[0, 0].set_ylabel(r"$C_L$")
    plots.time_axis(axes[1, 0], START_AFTER * TIME_SCALE, end * TIME_SCALE)
    axes[1, 0].set_ylim(-1.0, 1.0)
    axes[1, 0].set_xlabel(TIME_LABEL)
    axes[1, 0].set_ylabel(r"lag$/\pi$")
    lift_panels = [both("", "lift_coefficient")]
    plots.top_legend(figure, plots.legend_handles(lift_panels, sides, labels))
    plots.save(figure, path)


def main():
    parser = plots.run_parser(
        __doc__,
        CASE_DIR,
        "run folder: fixed, heaving or fixed_re100, as setup.py names it",
        DEFAULT_RUN,
    )
    arguments = parser.parse_args()
    run = arguments.run
    case_dir = arguments.case_dir.resolve()
    comparison_dir = (arguments.comparison_dir or case_dir).resolve()
    analysis = plots.Analysis(arguments.analysis or case_dir / "analysis" / ANALYSES.get(run, run))
    figures = arguments.figures or CASE_DIR / "figures" / run
    samples = case_dir / "samples" / run
    reference = comparison_dir / "reference_flow/samples" / run
    solution = case_dir / "solution" / run
    labels = plots.SIDE_LABELS

    series = {
        "coupled": histories(
            {name: samples / name / "forces_history.csv" for name in CYLINDERS},
            samples / "downstream/motion_history.csv",
        ),
        "comparison": histories({name: reference / f"forces_{name}.csv" for name in CYLINDERS}),
    }
    if not series["coupled"]:
        print(f"forces: waits for {samples}/<cylinder>/forces_history.csv")
        return
    print(f"Coupled run in {samples}, reference in {reference}; analysis {analysis.folder}")
    window = analysis.window()
    plots.figure_histories(
        series,
        FORCES,
        figures / "forces",
        time_scale=TIME_SCALE,
        time_label=TIME_LABEL,
        window=window,
        labels=labels,
    )
    if "downstream.displacement_y_over_D" in series["coupled"]:
        plots.figure_histories(
            series,
            HEAVE,
            figures / "heave",
            time_scale=TIME_SCALE,
            time_label=TIME_LABEL,
            window=window,
            labels=labels,
        )
    try:
        figure_lift_phase(series, analysis, figures / "lift_phase", labels)
    except signals.NoWholeCycle as error:
        print(f"lift_phase: waits for {LAST_CYCLES} cycles after {START_AFTER:g} s: {error}")
    if analysis.has_statistics():
        print(f"Statistics window {window[0]:g}-{window[1]:g} s")
        cycle = (
            "heave"
            if "downstream.displacement_y_over_D" in series["coupled"]
            else "downstream lift"
        )
        plots.report(
            "phase_average",
            plots.figure_phase_average(
                analysis,
                FORCES,
                figures / "phase_average",
                phase_label=rf"phase of the {cycle} $t/T$",
                labels=labels,
            ),
        )
        plots.report(
            "spectra",
            plots.figure_spectra(
                analysis,
                SPECTRA,
                figures / "spectra",
                frequency_scale=DIAMETER / FREESTREAM_SPEED,
                frequency_label=r"$fD/U_\infty$",
                maximum=1.0,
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
            "phase_average, spectra, wake_profiles: wait for the statistics: " + analysis.reason()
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
            order=CYLINDERS,
        ),
    )


if __name__ == "__main__":
    main()
