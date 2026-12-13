#!/usr/bin/env python3
"""Coupled cube flow against the FVM-only reference: forces, errors, interface measures and cost.

Reads the coupled run in solution/ and samples/ and the FVM-only reference
reference_flow/{samples,solution}/grid_h0045_dt0.02 (same cells and FVM step as the coupled box),
prints the statistics, their errors, the interface measures and the cost, and writes them to
analysis/comparison_summary.csv.

The reference domain is bounded by slip walls and the coupled one is not. The reference forces
are divided by (U'/U)^2 and its Strouhal number by U'/U, with Maskell's wake-blockage speed-up
(U'/U)^2 = 1 + 2.5 C_D S/C. A quantity whose data are missing is skipped with a message.

Run from the case directory: python -m postprocessing.validate
"""

import csv
import json
from pathlib import Path

import numpy as np


CASE_DIR = Path(__file__).absolute().parents[1]
OUTPUT_DIR = CASE_DIR / "analysis"
REFERENCE_NAME = "grid_h0045_dt0.02"
REFERENCE_SAMPLES = CASE_DIR / "reference_flow/samples" / REFERENCE_NAME
REFERENCE_SOLUTION = CASE_DIR / "reference_flow/solution" / REFERENCE_NAME
REFERENCE_RANKS = 4  # MPI processes of the reference run
COUPLED_RANKS = 8  # FVM MPI processes of the coupled run, with the particles on one GPU

CUBE_SIDE = 1.0  # m
FREESTREAM_SPEED = 1.0  # m/s
TIME_SCALE = FREESTREAM_SPEED / CUBE_SIDE  # 1/s, convective-time scale
REFERENCE_WIDTH = 12.96  # m, distance between opposite slip walls of the reference domain
WAKE_BLOCKAGE_FACTOR = 2.5  # Maskell's factor for a bluff body with a separated wake
STATISTICS_WINDOW = (30.0, 98.0)  # s
MINIMUM_STATISTICS_LENGTH = 10.0  # s of the window that both runs must cover
DRAG_WINDOW = 5.0  # s, windows of the mean-drag error
FLUCTUATION_WINDOW = 10.0  # s, windows of the rms side-force and lift errors
MINIMUM_COUPLED_TIME = 1.0  # s, the comparison waits for this much of the coupled run
START_UP = 5.0  # s, the error windows start after the impulsive start
TOLERANCE = 0.02  # acceptance: mean drag within 2 % of the reference
RATIO_SCALE_START = 2.0  # s
RATIO_BOUNDS = (0.97, 1.03)  # near-wall circulation ratio of the current wall transfer
MISMATCH_LIMIT = 0.1  # acceptance: boundary velocity mismatch below 0.1 U
SIDES = ("x-", "x+", "y-", "y+", "z-", "z+")
COEFFICIENTS = {
    "drag_coefficient": "drag coefficient",
    "side_force_coefficient": "side-force coefficient",
    "lift_coefficient": "lift coefficient",
}
STATISTIC_NAMES = {"CD": "mean drag", "CS_rms": "side force rms", "CL_rms": "lift rms",
                   "St": "Strouhal number"}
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


def blockage_speed_up(drag):
    """Freestream speed-up U'/U at the cube between the reference's slip walls (Maskell)."""
    return np.sqrt(1.0 + WAKE_BLOCKAGE_FACTOR * drag * CUBE_SIDE**2 / REFERENCE_WIDTH**2)


def statistics(forces, start, end):
    """Mean drag, rms side force and lift, and Strouhal number over [start, end]."""
    inside = (forces["time"] >= start) & (forces["time"] <= end)
    time = forces["time"][inside]
    if time.size < 4:
        raise ValueError("fewer than four samples in the window")
    drag, side, lift = (forces[key][inside] for key in COEFFICIENTS)
    # The dominant transverse force sets the shedding frequency.
    transverse = side if side.std() >= lift.std() else lift
    spectrum = np.abs(np.fft.rfft(transverse - transverse.mean()))
    frequency = np.fft.rfftfreq(transverse.size, np.diff(time).mean())
    return {
        "CD": np.trapezoid(drag, time) / (time[-1] - time[0]),
        "CS_rms": side.std(),
        "CL_rms": lift.std(),
        "St": frequency[1:][spectrum[1:].argmax()] * CUBE_SIDE / FREESTREAM_SPEED,
    }


def unbounded(stats):
    """Reference statistics corrected for blockage: forces scale with U^2, St with U."""
    factor = blockage_speed_up(stats["CD"])
    return {key: value / (factor if key == "St" else factor**2) for key, value in stats.items()}


def errors(coupled, reference, start, end):
    """Relative errors of the coupled statistics against the corrected reference over [start, end]."""
    expected = unbounded(statistics(reference, start, end))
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

    if coupled is not None and coupled["time"][-1] < MINIMUM_COUPLED_TIME:
        print(f"comparison: wait until the coupled run passes t = {MINIMUM_COUPLED_TIME:g} s "
              f"(at {coupled['time'][-1]:.2f} s)")
    elif coupled is None or reference is None:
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
            print(f"Statistics over {STATISTICS_WINDOW[0]:g}-{statistics_end:.1f} s "
                  "(reference corrected for blockage):")
            for key in error:
                print(f"  {STATISTIC_NAMES[key]:16s} FVM {expected[key]:.4f}  FVM-VPM {measured[key]:.4f}"
                      f"  ({100 * error[key]:+.2f} %)")
                summary.update({f"{key}_reference": expected[key], f"{key}_coupled": measured[key],
                                f"{key}_error_percent": 100 * error[key]})
            summary["statistics_end_s"] = statistics_end
            verdict = "within" if abs(error["CD"]) <= TOLERANCE else "outside"
            print(f"  mean drag {verdict} the {100 * TOLERANCE:g} % acceptance")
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
            start = 0.0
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
              + f" U; maximum over the run {summary['mismatch_maximum']:.3f} U "
              f"(limit {MISMATCH_LIMIT:g} U); near-wall ratio {ratio.min():.3f}-{ratio.max():.3f}")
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
