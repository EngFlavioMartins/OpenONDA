#!/usr/bin/env python3
"""Rotor with meshed blades: the coupled run against the VLM rotor of the same planform.

Reads the coupled run in samples/ and solution/, the VLM rotor in
../../vpm/06_rotor_flow/samples/rotor/ and the analysis of the run in analysis/S3/, and writes
PNG figures to figures/:

    forces                thrust and power coefficients of the rotor against time, the statistics
                          window shaded
    blade_forces          thrust and power coefficients of each blade against time
    phase_average         rotor thrust and power over one revolution in 64 bins, with the
                          cycle-to-cycle band
    blade_azimuth         thrust and power of each blade against its azimuth over the window
    spectra               power spectral densities of rotor thrust and power over the window
    wake_profiles         mean and rms of the axial and swirl velocity on the streamwise lines at
                          r/R = 0.25 and 0.65
    circulation_budget    net circulation of the particles and its residual
    coupling_diagnostics  residuals, coupling iterations, near-wall circulation ratio and boundary
                          mismatch per coupling interval

The coefficients use the rotor disk, C_T = T/(rho U^2 pi R^2 / 2) and C_P = P/(rho U^3 pi R^2 / 2),
with P the shaft power the fluid delivers, as the VLM rotor. A figure whose data are missing is
skipped with a message.

Usage, from the case directory:
    python -m assets.plot_results [--case-dir DIR] [--comparison-dir DIR] [--analysis DIR]
        [--figures DIR]
"""

import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "part2_analysis"))

import plots  # noqa: E402
from plots import Curve, Panel, panel  # noqa: E402

CASE_DIR = Path(__file__).resolve().parents[1]
VLM_DIR = CASE_DIR.parents[1] / "vpm/06_rotor_flow"
ANALYSIS = "S3"

ROTOR_RADIUS = 6.0  # m
FREESTREAM_SPEED = 7.0  # m/s
AIR_DENSITY = 1.225  # kg/m^3
ANGULAR_VELOCITY = 7.0 * FREESTREAM_SPEED / ROTOR_RADIUS  # rad/s, tip-speed ratio 7
PERIOD = 2.0 * math.pi / ANGULAR_VELOCITY  # s, one revolution
THRUST_SCALE = 1.0 / (0.5 * AIR_DENSITY * FREESTREAM_SPEED**2 * math.pi * ROTOR_RADIUS**2)
POWER_SCALE = THRUST_SCALE / FREESTREAM_SPEED
TIME_LABEL = "revolutions $t/T$"
BLADES = ("blade_0", "blade_1", "blade_2")
# Blade b starts at 120 b degrees about +x and the rotor turns about -x, so in the sense of
# rotation it trails blade 0 by 120 b degrees
BLADE_OFFSETS = {blade: -120.0 * index for index, blade in enumerate(BLADES)}
LABELS = {"coupled": "FVM-VPM", "comparison": "VLM"}

ROTOR = [
    panel(r"$C_T$", "rotor.thrust_coefficient"),
    panel(r"$C_P$", "rotor.power_coefficient"),
]
BLADE_PANELS = [
    Panel(
        r"blade $C_T$",
        tuple(
            Curve(f"{blade}.total_force_x", blade.replace("_", " "), THRUST_SCALE)
            for blade in BLADES
        ),
    ),
    Panel(
        r"blade $C_P$",
        tuple(
            Curve(f"{blade}.rotational_power", blade.replace("_", " "), POWER_SCALE)
            for blade in BLADES
        ),
    ),
]
SPECTRA = [panel(rf"PSD of {item.ylabel}", item.curves[0].signal) for item in ROTOR]
LINES = {"streamwise_r025": "$r/R=0.25$", "streamwise_r065": "$r/R=0.65$"}
# The lines lie at z = 0 and y = r, where the swirl is the z velocity
QUANTITIES = {
    "velocity_x": (r"$\overline{u}/U_\infty$", r"$u'/U_\infty$", FREESTREAM_SPEED),
    "velocity_z": (r"$\overline{w}/U_\infty$", r"$w'/U_\infty$", FREESTREAM_SPEED),
}


def histories(path, columns):
    """Axial force and shaft power of each blade and the coefficients of the rotor, by their
    names in the analysis; ``columns`` names the force and power columns of the file."""
    force, power = columns
    series = {}
    for blade in BLADES:
        rows = plots.read_history(path, blade)
        if rows is None:
            continue
        time = rows["time"].to_numpy()
        series[f"{blade}.total_force_x"] = (time, rows[force].to_numpy())
        series[f"{blade}.rotational_power"] = (time, rows[power].to_numpy())
    # The rotor at the times all three blades share
    times = [
        series[f"{blade}.total_force_x"][0]
        for blade in BLADES
        if f"{blade}.total_force_x" in series
    ]
    if len(times) == len(BLADES):
        common = times[0][np.isin(times[0], times[1]) & np.isin(times[0], times[2])]
        for name, key, scale in (
            ("thrust", "total_force_x", THRUST_SCALE),
            ("power", "rotational_power", POWER_SCALE),
        ):
            total = sum(np.interp(common, *series[f"{blade}.{key}"]) for blade in BLADES)
            series[f"rotor.{name}_coefficient"] = (common, total * scale)
    return series


def figure_blade_azimuth(analysis, path):
    """Thrust and power of each blade over the window against its azimuth, phase averages in
    64 bins with the cycle-to-cycle band: the azimuth of the rotor at the window start, from the
    analysis, plus the phase of the revolution and the offset of the blade."""
    table = analysis.table("phase_average")
    if table.empty:
        return f"no phase averages in {analysis.folder}"
    sides = [side for side in plots.SIDES if (table["side"] == side).any()]
    figure, axes = plots.subplots(len(BLADE_PANELS), height_cm=8.0)
    for side in sides:
        start = plots.value(analysis.side(side), "rotor.azimuth_at_window_start_deg")
        if start is None:
            print(f"blade_azimuth: no rotor azimuth for the {side} side")
            continue
        for axis, item in zip(axes[:, 0], BLADE_PANELS, strict=True):
            for index, curve in enumerate(item.curves):
                blade = curve.signal.split(".")[0]
                rows = table[(table["side"] == side) & (table["signal"] == curve.signal)]
                azimuth = (
                    start[0] + 360.0 * rows["phase"].to_numpy() + BLADE_OFFSETS[blade]
                ) % 360.0
                order = np.argsort(azimuth)
                mean = rows["mean"].to_numpy()[order] * curve.scale
                spread = rows["cycle_std"].to_numpy()[order] * curve.scale
                style = plots.line_style(side, index)
                axis.fill_between(
                    azimuth[order],
                    mean - spread,
                    mean + spread,
                    color=style["color"],
                    alpha=plots.BAND_ALPHA,
                    linewidth=0,
                )
                axis.plot(azimuth[order], mean, **style)
    for axis, item in zip(axes[:, 0], BLADE_PANELS, strict=True):
        axis.set_ylabel(item.ylabel)
    axes[-1, 0].set_xlim(0.0, 360.0)
    axes[-1, 0].set_xticks(range(0, 361, 90), [f"{angle}" for angle in range(0, 361, 90)])
    axes[-1, 0].set_xlabel(r"blade azimuth ($^\circ$)")
    plots.top_legend(figure, plots.legend_handles(BLADE_PANELS, sides, LABELS))
    plots.save(figure, path)
    return None


def main():
    parser = plots.run_parser(
        __doc__,
        CASE_DIR,
        None,
        None,
        comparison_help="case folder of the VLM rotor (default: ../../vpm/06_rotor_flow)",
    )
    arguments = parser.parse_args()
    case_dir = arguments.case_dir.resolve()
    vlm_dir = (arguments.comparison_dir or VLM_DIR).resolve()
    analysis = plots.Analysis(arguments.analysis or case_dir / "analysis" / ANALYSIS)
    figures = arguments.figures or CASE_DIR / "figures"
    solution = case_dir / "solution"
    time_scale = 1.0 / PERIOD

    series = {
        "coupled": histories(
            case_dir / "samples/blade_forces.csv", ("total_force_x", "rotational_power")
        ),
        "comparison": histories(
            vlm_dir / "samples/rotor/vlm_surface_forces.csv", ("force_x", "rotational_power")
        ),
    }
    if not series["coupled"]:
        print(f"forces: waits for {case_dir / 'samples/blade_forces.csv'}")
        return
    print(
        f"Coupled run in {case_dir / 'samples'}, VLM rotor in {vlm_dir / 'samples/rotor'}; "
        f"analysis {analysis.folder}"
    )
    window = analysis.window()
    for name, panels in (("forces", ROTOR), ("blade_forces", BLADE_PANELS)):
        plots.figure_histories(
            series,
            panels,
            figures / name,
            time_scale=time_scale,
            time_label=TIME_LABEL,
            window=window,
            labels=LABELS,
        )
    if analysis.has_statistics():
        print(f"Statistics window {window[0]:g}-{window[1]:g} s")
        plots.report(
            "phase_average",
            plots.figure_phase_average(
                analysis,
                ROTOR,
                figures / "phase_average",
                phase_label=r"phase of the revolution $t/T$",
                labels=LABELS,
            ),
        )
        plots.report("blade_azimuth", figure_blade_azimuth(analysis, figures / "blade_azimuth"))
        plots.report(
            "spectra",
            plots.figure_spectra(
                analysis,
                SPECTRA,
                figures / "spectra",
                frequency_scale=PERIOD,
                frequency_label=r"$f/f_\mathrm{rotor}$",
                maximum=10.0,
                labels=LABELS,
            ),
        )
        plots.report(
            "wake_profiles",
            plots.figure_wake_profiles(
                analysis,
                LINES,
                QUANTITIES,
                figures / "wake_profiles",
                position_label="$x/D$",
                labels=LABELS,
                length=2.0 * ROTOR_RADIUS,
                streamwise=True,
            ),
        )
    else:
        print(
            "phase_average, blade_azimuth, spectra, wake_profiles: wait for the statistics: "
            + analysis.reason()
        )
    plots.report(
        "circulation_budget",
        plots.figure_circulation(
            analysis, figures / "circulation_budget", time_scale=time_scale, time_label=TIME_LABEL
        ),
    )
    plots.report(
        "coupling_diagnostics",
        plots.figure_diagnostics(
            plots.read_diagnostics(solution),
            plots.coupler_configuration(solution),
            figures / "coupling_diagnostics",
            time_scale=time_scale,
            time_label=TIME_LABEL,
            window=window,
            speed=FREESTREAM_SPEED,
        ),
    )


if __name__ == "__main__":
    main()
