#!/usr/bin/env python3
"""Pitching NACA 0012: the coupled run against its FVM-only reference.

Reads the coupled run in samples/ and solution/ (samples/<run>/ and solution/<run>/ for another
motion), its reference in reference_flow/samples/, and the analysis of the run in analysis/S1/
(analysis/<run>/), and writes PNG figures to figures/ (figures/<run>/):

    forces                pitch angle, drag, lift and quarter-chord moment coefficients against
                          time, the statistics window shaded
    phase_average         the same over the pitch cycle in 64 bins, with the cycle-to-cycle band
    harmonics             amplitude and phase of harmonics 1 to 5 of the pitch frequency in drag,
                          lift and moment, with their standard errors
    spectra               power spectral densities of drag, lift and moment over the window
    wake_profiles         mean and rms of u and omega_z on the lines x = 2c and 4c
    circulation_budget    net circulation of the particles against -2 Omega A of the turning
                          section, and its residual
    coupling_diagnostics  residuals, coupling iterations, near-wall circulation ratio and boundary
                          mismatch per coupling interval

A figure whose data are missing is skipped with a message.

Usage, from the case directory:
    python -m assets.plot_results [--run re_<Re>_pitch_<deg>_f_<Hz>] [--case-dir DIR]
        [--comparison-dir DIR] [--analysis DIR] [--figures DIR]
"""

from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "part2_analysis"))

import plots  # noqa: E402
from plots import panel  # noqa: E402

CASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ANALYSIS = "S1"  # the analysis of the default motion, Re = 1000, 10 deg, 0.2 Hz

CHORD = 1.0  # m
FREESTREAM_SPEED = 1.0  # m/s
FREQUENCY = 0.2  # Hz, the default pitch frequency; another run gives its own in its name
TIME_SCALE = FREESTREAM_SPEED / CHORD
TIME_LABEL = r"$tU_\infty/c$"
HARMONICS = 5
BODY = "airfoil"

COEFFICIENTS = {
    "drag_coefficient": r"$C_D$",
    "lift_coefficient": r"$C_L$",
    "pitching_moment_coefficient": r"$C_M$",
}
PANELS = [
    panel(r"$\alpha$ ($^\circ$)", f"{BODY}.pitch_angle_deg"),
    *(panel(label, f"{BODY}.{column}") for column, label in COEFFICIENTS.items()),
]
SPECTRA = [panel(rf"PSD of {label}", f"{BODY}.{column}") for column, label in COEFFICIENTS.items()]
LINES = {"x2": "$x=2c$", "x4": "$x=4c$"}
QUANTITIES = {
    "velocity_x": (r"$\overline{u}/U_\infty$", r"$u'/U_\infty$", FREESTREAM_SPEED),
    "vorticity_z": (
        r"$\overline{\omega}_z c/U_\infty$",
        r"$\omega_z' c/U_\infty$",
        FREESTREAM_SPEED / CHORD,
    ),
}


def pitch_frequency(run):
    """Pitch frequency in Hz: that of the default motion, or the one in the run name."""
    match = re.search(r"_f_([\d.]+)$", run or "")
    return float(match.group(1)) if match else FREQUENCY


def histories(samples):
    """Pitch angle and force coefficients of one side, by their names in the analysis."""
    forces = plots.read_history(samples / "forces_history.csv")
    motion = plots.read_history(samples / "motion_history.csv")
    if forces is None:
        return {}
    time = forces["time"].to_numpy()
    series = {f"{BODY}.{column}": (time, forces[column].to_numpy()) for column in COEFFICIENTS}
    if motion is not None:
        series[f"{BODY}.pitch_angle_deg"] = (
            motion["time"].to_numpy(),
            plots.pitch_angle_deg(motion),
        )
    return series


def figure_harmonics(analysis, path, labels):
    """Amplitude and phase of harmonics 1 to 5 of the pitch frequency, the coupled run against the
    reference; the error bars are the standard errors from the cycle scatter."""
    table = analysis.table("harmonics")
    if table.empty:
        return f"no harmonics in {analysis.folder}"
    figure, axes = plots.subplots(len(COEFFICIENTS), 2, height_cm=12.0, sharex=True, wspace=0.45)
    offsets = {"coupled": -0.12, "comparison": 0.12}
    markers = {"coupled": "o", "comparison": "s"}
    for row, (column, label) in enumerate(COEFFICIENTS.items()):
        for side in plots.SIDES:
            rows = table[(table["side"] == side) & (table["signal"] == f"{BODY}.{column}")]
            if rows.empty:
                continue
            style = plots.line_style(side)
            harmonic = rows["harmonic"].to_numpy() + offsets[side]
            axes[row, 0].errorbar(
                harmonic,
                rows["amplitude"],
                yerr=rows["amplitude_standard_error"],
                marker=markers[side],
                linestyle="none",
                color=style["color"],
                capsize=2.0,
                label=labels[side],
            )
            axes[row, 1].plot(
                harmonic,
                rows["phase_deg"],
                marker=markers[side],
                linestyle="none",
                color=style["color"],
            )
        plots.log_axis(axes[row, 0])
        axes[row, 0].set_ylabel(f"amplitude of {label}")
        axes[row, 1].set_ylabel(f"phase of {label} ($^\\circ$)")
        axes[row, 1].set_ylim(-180.0, 180.0)
        axes[row, 1].set_yticks((-90, 0, 90))
    for axis in axes[-1]:
        axis.set_xlim(0.5, HARMONICS + 0.5)
        axis.set_xticks(range(1, HARMONICS + 1))
        axis.set_xlabel("harmonic $k$")
    plots.top_legend(figure, axes[0, 0].get_legend_handles_labels()[0])
    plots.save(figure, path)
    return None


def main():
    parser = plots.run_parser(
        __doc__, CASE_DIR, "another motion, re_<Re>_pitch_<deg>_f_<Hz> as setup.py names it", None
    )
    arguments = parser.parse_args()
    run = arguments.run
    case_dir = arguments.case_dir.resolve()
    comparison_dir = (arguments.comparison_dir or case_dir).resolve()
    folder = Path(run) if run else Path()
    analysis = plots.Analysis(
        arguments.analysis or case_dir / "analysis" / (run or DEFAULT_ANALYSIS)
    )
    figures = arguments.figures or CASE_DIR / "figures" / folder
    solution = case_dir / "solution" / folder
    labels = plots.SIDE_LABELS
    period = 1.0 / pitch_frequency(run)

    series = {
        "coupled": histories(case_dir / "samples" / folder),
        "comparison": histories(comparison_dir / "reference_flow/samples" / folder),
    }
    if not series["coupled"]:
        print(f"forces: waits for {case_dir / 'samples' / folder / 'forces_history.csv'}")
        return
    print(
        f"Coupled run in {case_dir / 'samples' / folder}, reference in "
        f"{comparison_dir / 'reference_flow/samples' / folder}; analysis {analysis.folder}"
    )
    window = analysis.window()
    plots.figure_histories(
        series,
        PANELS,
        figures / "forces",
        time_scale=TIME_SCALE,
        time_label=TIME_LABEL,
        window=window,
        labels=labels,
    )
    if analysis.has_statistics():
        print(f"Statistics window {window[0]:g}-{window[1]:g} s")
        plots.report(
            "phase_average",
            plots.figure_phase_average(
                analysis,
                PANELS,
                figures / "phase_average",
                phase_label=r"pitch phase $t/T$",
                labels=labels,
            ),
        )
        plots.report("harmonics", figure_harmonics(analysis, figures / "harmonics", labels))
        plots.report(
            "spectra",
            plots.figure_spectra(
                analysis,
                SPECTRA,
                figures / "spectra",
                frequency_scale=period,
                frequency_label=r"$f/f_\mathrm{pitch}$",
                maximum=HARMONICS + 1.0,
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
                position_label="$y/c$",
                labels=labels,
                length=CHORD,
            ),
        )
    else:
        print(
            "phase_average, harmonics, spectra, wake_profiles: wait for the statistics: "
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
