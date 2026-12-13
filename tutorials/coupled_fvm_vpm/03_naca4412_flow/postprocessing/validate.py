#!/usr/bin/env python3
"""Coupled wing against the FVM-only reference: forces, errors, interface measures and cost.

Reads the coupled run in solution/ and samples/ and the FVM-only reference in
reference_flow/{samples,solution}, prints the statistics, their errors, the interface measures and the cost, and writes them to
analysis/comparison_summary.csv.

The forces are compared without a blockage correction (see the README). A quantity whose data
are missing is skipped with a message.

Run from the case directory: python -m postprocessing.validate
"""

import csv
import json
from pathlib import Path

import numpy as np


CASE_DIR = Path(__file__).absolute().parents[1]
OUTPUT_DIR = CASE_DIR / "analysis"
REFERENCE_NAME = "reference_flow"
REFERENCE_SAMPLES = CASE_DIR / "reference_flow/samples"
REFERENCE_SOLUTION = CASE_DIR / "reference_flow/solution"
REFERENCE_RANKS = 4  # MPI processes of the reference run
COUPLED_RANKS = 8  # FVM MPI processes of the coupled run, with the particles on one GPU

CHORD = 1.0  # m
FREESTREAM_SPEED = 1.0  # m/s
TIME_SCALE = FREESTREAM_SPEED / CHORD  # 1/s, convective-time scale
STATISTICS_WINDOW = (36.0, 48.0)  # s
MINIMUM_STATISTICS_LENGTH = 4.0  # s of the window that both runs must cover
FORCE_WINDOW = 2.0  # s, windows of the mean-force errors
START_UP = 0.0  # s, the error windows start here
TOLERANCE = 0.02  # acceptance: mean lift and drag within 2 % of the reference in every window
RATIO_SCALE_START = 1.0  # s
RATIO_BOUNDS = (0.97, 1.03)  # acceptance: near-wall circulation ratio of the wall transfer
SIDES = ("x-", "x+", "y-", "y+", "z-", "z+")
COEFFICIENTS = {"drag_coefficient": "drag coefficient", "lift_coefficient": "lift coefficient"}
STATISTIC_NAMES = {"CD": "mean drag", "CL": "mean lift", "CD_rms": "drag rms", "CL_rms": "lift rms"}
PHASES = {  # wall-time keys of each solver part
    "VPM": (("vpm",)),
    "FVM": (("fvm",)),
    "coupling": (("vpm_boundary_condition", "transfer")),
    "output": (("state_checks_and_samplers", "backup", "reporting")),
}


# ------------------------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------------------------


def read_forces(path):
    """Force-coefficient history, or None if the file is missing or empty."""
    if not path.exists():
        return None
    data = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8")
    if data.size < 2:
        return None
    return {key: np.atleast_1d(data[key]) for key in ("time", *COEFFICIENTS)}


def jsonl(path):
    records = []
    if path.exists():
        for line in path.read_text(errors="ignore").splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def statistics(forces, start, end):
    """Mean and rms fluctuation of drag and lift over [start, end]."""
    inside = (forces["time"] >= start) & (forces["time"] <= end)
    time = forces["time"][inside]
    if time.size < 4:
        raise ValueError("fewer than four samples in the window")
    drag, lift = (forces[key][inside] for key in COEFFICIENTS)
    duration = time[-1] - time[0]
    return {"CD": np.trapezoid(drag, time) / duration, "CL": np.trapezoid(lift, time) / duration,
            "CD_rms": drag.std(), "CL_rms": lift.std()}


def errors(coupled, reference, start, end):
    """Relative errors of the coupled statistics against the reference over [start, end]."""
    expected = statistics(reference, start, end)
    measured = statistics(coupled, start, end)
    return {key: measured[key] / expected[key] - 1.0 for key in expected}, measured, expected


def window_errors(coupled, reference, length, end, key):
    """Error of one statistic in consecutive windows of the given length from START_UP to end."""
    centres, values = [], []
    for start in np.arange(START_UP, end - length + 1e-9, length):
        try:
            values.append(errors(coupled, reference, start, start + length)[0][key])
        except ValueError:
            continue
        centres.append(start + 0.5 * length)
    return np.array(centres), np.array(values)


def reference_cost():
    """Wall seconds per flow second of the reference run, from its performance log."""
    records = [r for r in jsonl(REFERENCE_SOLUTION / "performance.jsonl") if "step_seconds" in r]
    if not records:
        return np.nan
    return sum(r["step_seconds"]["max"] for r in records) / records[-1]["time"]


def interface_series(records):
    """Time series of the interface measures, one value per coupling interval."""
    time = np.array([r["time"] for r in records])
    boundary = [r.get("fvm_boundary_data", {}) for r in records]
    transfer = [r.get("transfer", {}) for r in records]

    def column(rows, key):
        return np.array([row.get(key, np.nan) for row in rows], float)

    return {
        "time": time,
        **{side: column(boundary, f"rms_velocity_mismatch_{side}") / FREESTREAM_SPEED for side in SIDES},
        "maximum": column(boundary, "maximum_velocity_mismatch") / FREESTREAM_SPEED,
        "budget": column(transfer, "fvm_budget_relative_error"),
        "ratio": column(transfer, "fvm_budget_wall_circulation_ratio"),
        "particles": column(transfer, "n_particles_after"),
        "iterations": np.array([r.get("coupling_iteration", {}).get("iterations", np.nan)
                                for r in records], float),
    }


# ------------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------------


# ------------------------------------------------------------------------------------------------


def coupling_cost(records, series):
    """Wall seconds per flow second of the whole coupled run."""
    wall = [np.array([sum(r["timing_seconds"].get(key, 0.0) for key in keys) for r in records])
            for keys in PHASES.values()]
    return sum(np.sum(phase) for phase in wall) / series["time"][-1]


def window_mean(series, key, start, end):
    inside = (series["time"] >= start) & (series["time"] <= end)
    values = series[key][inside]
    values = values[np.isfinite(values)]
    return values if values.size else np.array([np.nan])


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    coupled = read_forces(CASE_DIR / "samples/forces_history.csv")
    reference = read_forces(REFERENCE_SAMPLES / "forces_history.csv")
    records = jsonl(CASE_DIR / "solution/coupler_diagnostics.jsonl")
    cost_reference = reference_cost()
    summary = {"coupled_end_s": np.nan, "reference_end_s": np.nan}

    if coupled is None or reference is None:
        print("comparison: wait for "
              + " and ".join(name for name, data in (("the coupled forces", coupled),
                                                     (f"the reference {REFERENCE_NAME}", reference))
                             if data is None))
    else:
        end = min(coupled["time"][-1], reference["time"][-1], STATISTICS_WINDOW[1])
        summary.update(coupled_end_s=coupled["time"][-1], reference_end_s=reference["time"][-1])
        print(f"Coupled run to t = {coupled['time'][-1]:.2f} s, reference {REFERENCE_NAME} to "
              f"t = {reference['time'][-1]:.2f} s; compared to t = {end:.2f} s")
        statistics_end = min(end, STATISTICS_WINDOW[1])
        if statistics_end - STATISTICS_WINDOW[0] >= MINIMUM_STATISTICS_LENGTH:
            error, measured, expected = errors(coupled, reference, STATISTICS_WINDOW[0], statistics_end)
            print(f"Statistics over {STATISTICS_WINDOW[0]:g}-{statistics_end:.1f} s:")
            for key in error:
                print(f"  {STATISTIC_NAMES[key]:16s} FVM {expected[key]:.4f}  FVM-VPM {measured[key]:.4f}"
                      f"  ({100 * error[key]:+.2f} %)")
                summary.update({f"{key}_reference": expected[key], f"{key}_coupled": measured[key],
                                f"{key}_error_percent": 100 * error[key]})
            summary["statistics_end_s"] = statistics_end
            for key in ("CD", "CL"):
                verdict = "within" if abs(error[key]) <= TOLERANCE else "outside"
                print(f"  {STATISTIC_NAMES[key]} {verdict} the {100 * TOLERANCE:g} % acceptance")
        else:
            print(f"statistics: wait until both runs pass t = "
                  f"{STATISTICS_WINDOW[0] + MINIMUM_STATISTICS_LENGTH:g} s")

    if not records:
        print("interface measures and cost: wait for solution/coupler_diagnostics.jsonl")
    else:
        series = interface_series(records)
        total = coupling_cost(records, series)
        start, end = STATISTICS_WINDOW[0], series["time"][-1]
        if end <= start:
            start = RATIO_SCALE_START
        for side in SIDES:
            summary[f"mismatch_rms_{side}"] = float(np.sqrt(np.mean(window_mean(series, side, start, end) ** 2)))
        summary["mismatch_maximum"] = float(np.nanmax(series["maximum"]))
        summary["budget_error_max"] = float(np.nanmax(series["budget"]))
        ratio = window_mean(series, "ratio", start, end)
        summary.update(wall_ratio_median=float(np.median(ratio)), wall_ratio_min=float(ratio.min()),
                       wall_ratio_max=float(ratio.max()),
                       iterations_mean=float(np.nanmean(series["iterations"])))
        summary.update(cost_coupled=total, cost_reference=cost_reference)
        print(f"Interface measures over {start:g}-{end:.1f} s: rms mismatch "
              + ", ".join(f"{side} {summary[f'mismatch_rms_{side}']:.2e}" for side in SIDES)
              + f" U; maximum over the run {summary['mismatch_maximum']:.3f} U; "
              f"near-wall ratio {ratio.min():.3f}-{ratio.max():.3f} (acceptance "
              f"{RATIO_BOUNDS[0]:g}-{RATIO_BOUNDS[1]:g})")
        print(f"Wall time per flow time: FVM-VPM {total:.0f} s/s ({COUPLED_RANKS} FVM ranks and a GPU), "
              f"FVM only {cost_reference:.0f} s/s ({REFERENCE_RANKS} ranks)")

    with open(OUTPUT_DIR / "comparison_summary.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["quantity", "value"])
        for key, value in summary.items():
            writer.writerow([key, f"{value:.6g}"])
    print(f"Saved: {OUTPUT_DIR / 'comparison_summary.csv'}")


if __name__ == "__main__":
    main()
