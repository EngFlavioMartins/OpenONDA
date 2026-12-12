#!/usr/bin/env python3
"""Calibration study of the coupled cylinder at Re = 150: statistics and errors of every run.

Reads every coupled run in solution/sensitivity_analysis/<name> and the FVM-only references in
reference_flow/samples/h<cell>_dt<step>, prints the state and error of each run, and writes
analysis/study_summary.csv: one row per run with its settings, C_D, St, C_L amplitude and rms,
their errors and window uncertainty, the interface measures and the cost.

A run belongs to the study when it uses the current wall transfer: its coupler configuration has
the near-wall circulation bounds (0.97, 1.03) of 37d7d7e3. Older runs in the same folder are
listed and skipped. The settings of a run are read from its metadata, not from its name; a run
enters the group of the one setting in which it differs from run D3 (the paper labels and roles
are in assets/cases.json; the study baseline is A).

The error of a run is Q_coupled / Q_FVM - 1 against the FVM-only run with the same cells and FVM
step, over the whole shedding periods in the study window. The FVM domain is bounded by slip
walls 32 D apart and the coupled one is not, so every FVM value is corrected for blockage
(Allen and Vincenti): drag by 1 - 2 eps_w - 3 eps_s (Sadeh and Saharon 1982, eq. 3.5), lift by
(U'/U)^2, St by U'/U.

Usage, from the case directory:
    python -m assets.study [--runs DIR] [--output DIR] [--window START END]
"""

import argparse
import csv
import functools
import json
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
RUNS_DIR = CASE_DIR / "solution/sensitivity_analysis"
REFERENCE_DIR = CASE_DIR / "reference_flow/samples"
# Paper label of each run folder: the one label map of the study, beside the run data
# (~/openonda_runs/coupled_fvm_vpm/01_cylinder_shedding_flow/assets/cases.json; folder = <label>_<settings>).
CASES_FILE = RUNS_DIR.resolve().parents[1] / "assets/cases.json"
PAPER_LABEL = ({c["folder"]: c["label"] for c in json.loads(CASES_FILE.read_text())["cases"]}
               if CASES_FILE.exists() else {})
REFERENCE_SOLUTION_DIR = CASE_DIR / "reference_flow/solution"
OUTPUT_DIR = CASE_DIR / "analysis"

DIAMETER = 1.0  # m
FREESTREAM_SPEED = 1.0  # m/s
REFERENCE_HEIGHT = 32.0  # m, distance between the slip walls of the FVM-only domain
CURRENT_TRANSFER_BOUNDS = [0.97, 1.03]  # near-wall ratio bounds of the current wall transfer

# Settings of run D3 (allrun.sh): h = 0.04 m, dt_FVM = 0.008 s, N = 5, box margin 2.4 D,
# inset 8.75 particle spacings, particle spacing h, iterations to 1e-5 with linear extrapolation.
D3_SETTINGS = {
    "N": 5,
    "cell": 0.04,
    "fvm_step": 0.008,
    "margin": 2.4,
    "inset": 8.75,
    "particle_spacing": 0.04,
    "max_iterations": 6,
    "tolerance": 1e-5,
    "extrapolation": "linear",
}
ITERATION_KEYS = ("max_iterations", "tolerance", "extrapolation")
FIXED_INTERVAL = 0.048  # s, coupling interval of the cell-size series

# Every study run reaches 55 s, so runs are compared over 40-55 s. Run D3 continues to
# 100 s; its forces and profiles use the whole periods from 55 s on.
STUDY_WINDOW = (40.0, 55.0)
STEADY_START = 55.0
MINIMUM_STEADY_LENGTH = 12.0  # s, two periods: the D3 figures wait for this much past 55 s

STATISTICS = ("CD", "St", "CL_rms")
ALL_STATISTICS = ("CD", "CL", "St", "CL_rms")
STATISTIC_NAMES = {"CD": "mean drag", "CL": "lift amplitude", "St": "Strouhal number",
                   "CL_rms": "rms lift"}
STATISTIC_SYMBOLS = {"CD": r"$C_D$", "CL": r"$\hat C_L$", "St": r"$St$",
                     "CL_rms": r"$C_{L,\mathrm{rms}}$"}
SIDES = ("x-", "x+", "y-", "y+")
SIDE_NAMES = {"x-": "upstream", "x+": "downstream", "y-": "lower", "y+": "upper"}




# ------------------------------------------------------------------------------------------------
# Statistics (also used by ~/openonda_runs/f0/metrics/f0_metrics.py and the paper evidence)
# ------------------------------------------------------------------------------------------------


def read_columns(path, columns):
    data = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8")
    return {column: np.atleast_1d(data[column]) for column in columns}


@functools.lru_cache(maxsize=None)
def _read_forces_file(path):
    return read_columns(path, ("time", "drag_coefficient", "lift_coefficient"))


def read_forces(directory):
    """Force-coefficient history of a coupled run or an FVM-only reference."""
    path = next(Path(directory).glob("samples/forces_history.csv"), Path(directory) / "forces_history.csv")
    return _read_forces_file(path.resolve())


def blockage_factor(drag):
    """Freestream speed-up U'/U between slip walls (Allen and Vincenti)."""
    ratio = DIAMETER / REFERENCE_HEIGHT
    return 1 + 0.25 * drag * ratio + 0.82 * ratio**2


def drag_factor(drag):
    """Corrected over measured drag between slip walls, Allen and Vincenti, 1 - 2 eps_w - 3 eps_s,
    in the form of Sadeh and Saharon (1982), eq. (3.5)."""
    ratio = DIAMETER / REFERENCE_HEIGHT
    return 1 - 0.5 * drag * ratio - 2.467 * ratio**2


def corrected(stats):
    """Unbounded-flow statistics of an FVM-only run: drag by the Allen-Vincenti drag correction, lift
    with U^2, St with U."""
    factor = blockage_factor(stats["CD"])
    out = {"CD": stats["CD"] * drag_factor(stats["CD"]), "CL": stats["CL"] / factor**2, "St": stats["St"] / factor}
    if "CL_rms" in stats:
        out["CL_rms"] = stats["CL_rms"] / factor**2
    return out


def upward_crossings(time, lift):
    """Upward zero crossings of the lift fluctuation: the bounds of the shedding periods."""
    fluctuation = lift - lift.mean()
    up = np.flatnonzero((fluctuation[:-1] < 0) & (fluctuation[1:] >= 0))
    return time[up] - fluctuation[up] * np.diff(time)[up] / np.diff(fluctuation)[up]


def whole_periods(forces, start, end=np.inf):
    """First and last upward lift crossing in [start, end], and the number of periods between."""
    inside = (forces["time"] >= start) & (forces["time"] <= end)
    crossings = upward_crossings(forces["time"][inside], forces["lift_coefficient"][inside])
    return crossings[0], crossings[-1], len(crossings) - 1


def vertex(time, values, index):
    """Extremum at the vertex of the parabola through three samples."""
    if index in (0, len(values) - 1):
        return values[index]
    t, v = time[index - 1 : index + 2] - time[index], values[index - 1 : index + 2]
    a, b, c = np.linalg.solve(np.vander(t, 3), v)
    return c - b * b / (4 * a) if a else v[1]


def shedding_statistics(forces, start, end=np.inf):
    """Mean drag, lift amplitude, Strouhal number and rms lift over the whole periods in [start, end]."""
    first, last, periods = whole_periods(forces, start, end)
    if periods < 1:
        raise ValueError("no whole shedding period in the window")
    inside = (forces["time"] >= first) & (forces["time"] <= last)
    time, drag, lift = (
        forces[key][inside] for key in ("time", "drag_coefficient", "lift_coefficient")
    )
    return {
        "CD": np.trapezoid(drag, time) / (time[-1] - time[0]),
        "CL": 0.5 * (vertex(time, lift, np.argmax(lift)) - vertex(time, lift, np.argmin(lift))),
        "St": DIAMETER * periods / ((last - first) * FREESTREAM_SPEED),
        "CL_rms": float(np.sqrt(np.mean((lift - lift.mean()) ** 2))),
    }


# ------------------------------------------------------------------------------------------------
# Runs, references, diagnostics
# ------------------------------------------------------------------------------------------------


def jsonl(path):
    records = []
    for line in Path(path).read_text(errors="ignore").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def run_settings(directory):
    """Settings of a coupled run from its coupler and FVM metadata."""
    coupler = json.loads((directory / "solution/coupler_metadata.json").read_text())
    fvm = json.loads((directory / "solution/fvm_metadata.json").read_text())
    configuration, coupling = coupler["configuration"], coupler["coupling"]
    cell = fvm["mesh"]["mesh_generation"]["resolved_background_cell_size"]
    return {
        "N": int(coupling["nominal_fvm_substeps_per_vpm_step"]),
        "cell": round(float(cell), 6),
        "fvm_step": round(float(coupling["fvm_time_step_size"]), 6),
        "interval": round(float(coupling["vpm_time_step_size"]), 6),
        "margin": round(-float(coupling["fvm_domain_bounds"]["xmin"]), 6),
        # Read from the transfer region: the metadata transfer_inset_spacings keeps the coupler default.
        "inset": round((float(configuration["transfer_region_bounds"][0])
                        - float(coupling["fvm_domain_bounds"]["xmin"])) / float(cell), 4),
        "particle_spacing": round(float(coupling["particle_spacing"]), 6),
        "max_iterations": int(configuration["max_coupling_iterations"]),
        "tolerance": float(configuration["normal_velocity_tolerance"]),
        "extrapolation": configuration.get("boundary_data_extrapolation", "linear"),
        "current": configuration.get("wall_circulation_ratio_bounds") == CURRENT_TRANSFER_BOUNDS,
    }


def differences(settings):
    """Settings in which a run differs from run D3. The box margin is snapped to the cells of
    the run's mesh, so it and the transfer inset count as unchanged within one cell."""
    changed = set()
    for key, value in D3_SETTINGS.items():
        if isinstance(value, str):
            same = settings[key] == value
        elif key == "margin":
            same = abs(settings[key] - value) <= settings["cell"] + 1e-9
        elif key == "inset":  # in cells; the snapped box can move the region by up to one cell
            same = abs(settings[key] - value) <= 1.0 + 1e-9
        else:
            same = np.isclose(settings[key], value)
        if not same:
            changed.add(key)
    return changed


def group_of(settings):
    """Study group of a run: the one setting in which it differs from run D3."""
    changed = differences(settings)
    if not changed:
        return "D3"
    if changed == {"N"}:
        return "N"
    if changed <= set(ITERATION_KEYS):
        return "B"
    if changed == {"margin"}:
        return "D"
    if changed == {"inset"}:
        return "I"
    if np.isclose(settings["interval"], FIXED_INTERVAL) and "cell" in changed and changed <= {
        "cell", "fvm_step", "N", "particle_spacing"
    }:
        return "H"
    if changed == {"particle_spacing"}:
        return "P"
    return "other"


def label_of(run):
    """Paper label of the run (cases.json), followed by the setting that its group changes."""
    text = setting_label(run)
    label = PAPER_LABEL.get(run["run"])
    return f"{label} {text}" if label and text != run["run"] else (label or text)


def setting_label(run):
    s = run["settings"]
    group = run["group"]
    if group == "D3":
        return run["run"]  # label_of then shows the paper label alone
    if group == "N":
        return rf"$N={s['N']}$"
    if group == "B":
        if s["max_iterations"] == 1:
            return "one pass"
        text = rf"tol. $10^{{{int(round(np.log10(s['tolerance'])))}}}$"
        if s["extrapolation"] != D3_SETTINGS["extrapolation"]:
            return f"{s['extrapolation']} first estimate"
        return text
    if group == "D":
        return rf"margin ${s['margin']:g}D$"
    if group == "I":
        return rf"inset ${s['inset']:g}h$"
    if group == "H":
        return rf"$h={s['cell']:g}$ m"
    if group == "P":
        return rf"$h_p={s['particle_spacing']:g}$ m"
    return run["run"]


def reference_name(settings):
    """FVM-only reference on the run's cells and step: h<cell>_dt<step>, or h<cell>_dt<step>_fb<margin>
    when a reference with the run's fine box (box margins beyond the default fine box) exists."""
    name = f"h{settings['cell']:.2f}_dt{settings['fvm_step']:.3f}"
    for margin in (f"{settings['margin']:.1f}", f"{settings['margin']:g}"):  # fb4.0 and fb3.2
        path = REFERENCE_DIR / f"{name}_fb{margin}"
        if path.exists() or path.is_symlink():
            return path.name
    return name


def reference_cost(name):
    """Wall seconds per flow second of an FVM-only reference, from its performance log."""
    path = REFERENCE_SOLUTION_DIR / name / "performance.jsonl"
    if not path.exists():
        return np.nan
    records = jsonl(path)
    seconds = sum(r["step_seconds"]["mean"] for r in records if "step_seconds" in r)
    return seconds / records[-1]["time"] if records else np.nan


def read_references(window):
    references = {}
    for directory in sorted(REFERENCE_DIR.glob("h*_dt*")):
        if not (directory / "forces_history.csv").exists():
            references[directory.name] = {"name": directory.name, "directory": directory, "stats": None,
                                          "end": 0.0, "cost": np.nan, "waiting": "no samples yet"}
            continue
        forces = read_forces(directory)
        row = {"name": directory.name, "directory": directory, "forces": forces,
               "end": float(forces["time"][-1]), "cost": reference_cost(directory.name)}
        try:
            row["stats"] = corrected(shedding_statistics(forces, *window))
        except (IndexError, ValueError):
            row["stats"] = None
        references[directory.name] = row
    return references


def window_records(records, window):
    return [r for r in records if window[0] <= r["time"] <= window[1]]


def interface_measures(directory, window):
    """Coupling measures over the statistics window and the cost over the whole run."""
    path = directory / "solution/coupler_diagnostics.jsonl"
    out = {"iterations": np.nan, "cost": np.nan, "budget_error_median": np.nan,
           "budget_error_max": np.nan, "wall_ratio_median": np.nan, "wall_ratio_p01": np.nan,
           "wall_ratio_p99": np.nan, **{f"mismatch_rms_{side}": np.nan for side in SIDES}}
    if not path.exists():
        return out
    records = jsonl(path)
    if not records:
        return out
    total = sum(r.get("timing_seconds", {}).get("total", 0.0) for r in records)
    out["cost"] = total / records[-1]["time"]
    inside = window_records(records, window)
    if not inside:
        return out
    out["iterations"] = float(np.mean([r["coupling_iteration"]["iterations"] for r in inside
                                       if "coupling_iteration" in r]))
    for side in SIDES:
        values = [r["fvm_boundary_data"].get(f"rms_velocity_mismatch_{side}") for r in inside]
        values = np.array([v for v in values if v is not None], float)
        if values.size:
            out[f"mismatch_rms_{side}"] = float(np.sqrt(np.mean(values**2)) / FREESTREAM_SPEED)
    budget = np.array([r["transfer"]["fvm_budget_relative_error"] for r in inside
                       if "fvm_budget_relative_error" in r.get("transfer", {})])
    if budget.size:
        out["budget_error_median"], out["budget_error_max"] = float(np.median(budget)), float(budget.max())
    ratio = np.array([r["transfer"]["fvm_budget_wall_circulation_ratio"] for r in inside
                      if "fvm_budget_wall_circulation_ratio" in r.get("transfer", {})])
    if ratio.size:
        out["wall_ratio_median"] = float(np.median(ratio))
        out["wall_ratio_p01"], out["wall_ratio_p99"] = (float(v) for v in np.percentile(ratio, (1, 99)))
    return out


def read_runs(runs_dir, references, window):
    """Every run of the current transfer with its settings, statistics, errors and measures."""
    runs, skipped = [], []
    for directory in sorted(p for p in Path(runs_dir).iterdir() if p.is_dir()):
        forces_path = directory / "samples/forces_history.csv"
        if not forces_path.exists() or not (directory / "solution/coupler_metadata.json").exists():
            skipped.append((directory.name, "no samples or metadata yet"))
            continue
        settings = run_settings(directory)
        if not settings["current"]:
            skipped.append((directory.name, "older wall transfer"))
            continue
        forces = read_forces(directory)
        run = {"run": directory.name, "directory": directory, "settings": settings,
               "forces": forces, "end": float(forces["time"][-1])}
        run["group"] = group_of(settings)
        run["label"] = label_of(run)
        run["reference"] = references.get(reference_name(settings))
        run["stats"] = run["error"] = None
        if run["end"] < window[1] - 1e-6:
            run["waiting"] = f"t = {run['end']:.1f} s of {window[1]:g} s"
        elif run["reference"] is None or run["reference"]["stats"] is None:
            run["waiting"] = f"FVM-only reference {reference_name(settings)} not ready"
        else:
            run["stats"] = shedding_statistics(forces, *window)
            run["error"] = {key: run["stats"][key] / run["reference"]["stats"][key] - 1
                            for key in ALL_STATISTICS}
        run.update(interface_measures(directory, window))
        runs.append(run)
    return runs, skipped


def long_runs(runs_dir=RUNS_DIR):
    """Force histories of the references and the coupled run D3 (the window uncertainty)."""
    out = {f"FVM {d.name}": read_forces(d) for d in sorted(REFERENCE_DIR.glob("h*_dt*"))
           if (d / "forces_history.csv").exists()}
    for directory in sorted(p for p in Path(runs_dir).glob("*/") if (p / "samples").exists()):
        try:
            settings = run_settings(directory)
        except (FileNotFoundError, KeyError):
            continue
        if settings["current"] and group_of(settings) == "D3":
            out[directory.name] = read_forces(directory)
    return out


# ------------------------------------------------------------------------------------------------
# Summary table
# ------------------------------------------------------------------------------------------------


def write_summary(runs, references, uncertainty, window, figure_dir):
    figure_dir.mkdir(parents=True, exist_ok=True)
    settings_keys = ("N", "cell", "fvm_step", "interval", "margin", "inset", "particle_spacing",
                     "max_iterations", "tolerance", "extrapolation")
    measure_keys = ("iterations", *(f"mismatch_rms_{side}" for side in SIDES), "budget_error_median",
                    "budget_error_max", "wall_ratio_median", "wall_ratio_p01", "wall_ratio_p99", "cost")
    with open(figure_dir / "study_summary.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([f"# statistics over the whole shedding periods in {window[0]:g}-{window[1]:g} s; "
                         "FVM-only values corrected for blockage (Allen-Vincenti, D/H = 1/32)"])
        writer.writerow(["# error = coupled / FVM-only (same cells and FVM step) - 1; uncertainty = 2 sigma "
                         "of the window (assets/window_uncertainty.py), from: "
                         + (", ".join(uncertainty["runs"]) or "no run reaching 95 s")])
        writer.writerow(["# interface measures over the window; cost = wall seconds per flow second, "
                         "whole run; reference_cost of the matched FVM-only run"])
        writer.writerow(["run", "group", "end_time", *settings_keys, "reference",
                         *ALL_STATISTICS, *(f"error_{k}_%" for k in ALL_STATISTICS),
                         *(f"uncertainty_{k}_%" for k in ALL_STATISTICS),
                         *(f"resolved_{k}" for k in ALL_STATISTICS), *measure_keys, "reference_cost"])
        for run in runs:
            s = run["settings"]
            reference = run["reference"]
            writer.writerow(
                [run["run"], run["group"], f"{run['end']:.2f}", *(s[k] for k in settings_keys),
                 reference["name"] if reference else ""]
                + [f"{run['stats'][k]:.6f}" if run["stats"] else "" for k in ALL_STATISTICS]
                + [f"{100 * run['error'][k]:.3f}" if run["error"] else "" for k in ALL_STATISTICS]
                + [f"{200 * uncertainty['sigma'][k]:.3f}" for k in ALL_STATISTICS]
                + [resolved(run, k, uncertainty) if run["error"] else "" for k in ALL_STATISTICS]
                + [f"{run[k]:.4g}" if k == "cost" or run["end"] >= window[1] - 1e-6 else ""
                   for k in measure_keys]
                + [f"{reference['cost']:.4g}" if reference else ""]
            )
        for name, reference in references.items():
            if reference["stats"] is None:
                continue
            writer.writerow([f"FVM {name}", "reference", f"{reference['end']:.2f}"]
                            + [""] * (len(settings_keys) + 1)
                            + [f"{reference['stats'][k]:.6f}" for k in ALL_STATISTICS]
                            + [""] * (3 * len(ALL_STATISTICS) + len(measure_keys))
                            + [f"{reference['cost']:.4g}"])


def resolved(run, key, uncertainty):
    bar = 2 * uncertainty["sigma"][key]
    return "" if np.isnan(bar) else str(bool(abs(run["error"][key]) > bar))


# ------------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------------



GROUP_ORDER = ("D3", "N", "B", "D", "I", "H", "P", "other")


def ordered(runs):
    def key(run):
        s = run["settings"]
        return (GROUP_ORDER.index(run["group"]), s["interval"], s["max_iterations"], -s["tolerance"],
                s["extrapolation"], s["margin"], s["inset"], s["cell"], s["particle_spacing"])
    return sorted(runs, key=key)




def main():
    from assets.window_uncertainty import window_uncertainty

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=RUNS_DIR, help="folder of the coupled runs")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR, help="folder of study_summary.csv")
    parser.add_argument("--window", type=float, nargs=2, default=STUDY_WINDOW, help="statistics window [s]")
    parser.add_argument("--steady-start", type=float, default=STEADY_START,
                        help="start of the long-run statistics of the window uncertainty [s]")
    arguments = parser.parse_args()
    window, steady_start = tuple(arguments.window), arguments.steady_start

    references = read_references(window)
    runs, skipped = read_runs(arguments.runs, references, window)
    uncertainty = window_uncertainty(long_runs(arguments.runs), window, steady_start,
                                     shedding_statistics, ALL_STATISTICS)

    print(f"Statistics window {window[0]:g}-{window[1]:g} s; runs in {arguments.runs}")
    for name, reason in skipped:
        print(f"  skipped {name}: {reason}")
    for run in ordered(runs):
        state = run.get("waiting") or ", ".join(
            f"{key} {100 * run['error'][key]:+.2f} %" for key in STATISTICS)
        print(f"  {run['group']:8s} {run['run']:40s} t = {run['end']:6.1f} s  {state}")
    print("Window uncertainty (2 sigma) from " + (", ".join(uncertainty["runs"]) or "no run reaching 95 s")
          + ": " + ", ".join(f"{key} {200 * uncertainty['sigma'][key]:.2f} %" for key in STATISTICS))
    if not uncertainty["runs"] or np.isnan(uncertainty["s_d"]["CD"]):
        print("  (drift term s_d needs two runs reaching 95 s)")

    write_summary(runs, references, uncertainty, window, arguments.output)
    print(f"Saved: {arguments.output / 'study_summary.csv'}")


if __name__ == "__main__":
    main()
