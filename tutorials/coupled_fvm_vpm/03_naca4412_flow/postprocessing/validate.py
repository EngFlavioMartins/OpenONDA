#!/usr/bin/env python3
"""Coupled wing against the FVM-only reference: forces, errors, interface measures and cost.

Reads the coupled run in solution/ and samples/ and the FVM-only reference in
reference_flow/{samples,solution}, prints the statistics, their errors, the interface measures and
the cost, and writes them to analysis/comparison_summary.csv.

The forces are compared without a blockage correction (see the README). A quantity whose data
are missing is skipped with a message.

Run from the case directory: python -m postprocessing.validate
"""

from pathlib import Path

import numpy as np

from openonda.coupler.postprocess import (
    SIDES,
    coupled_wall_time,
    fvm_wall_time,
    interface_measures,
    read_forces,
    read_records,
    write_summary,
)

CASE_DIR = Path(__file__).absolute().parents[1]
REFERENCE_DIR = CASE_DIR / "reference_flow"
REFERENCE_RANKS = 4  # MPI processes of the reference run
COUPLED_RANKS = 8  # FVM MPI processes of the coupled run, with the particles on one GPU

FREESTREAM_SPEED = 1.0  # m/s
STATISTICS_WINDOW = (36.0, 48.0)  # s
MINIMUM_STATISTICS_LENGTH = 4.0  # s of the window that both runs must cover
START_UP = 1.0  # s, left out of the interface measures of a run that ends before the window
TOLERANCE = 0.02  # acceptance: mean lift and drag within 2 % of the reference
RATIO_BOUNDS = (0.97, 1.03)  # acceptance: near-wall circulation ratio of the wall transfer
STATISTICS = {"CD": "mean drag", "CL": "mean lift", "CD_rms": "drag rms", "CL_rms": "lift rms"}


def statistics(forces: np.ndarray, start: float, end: float) -> dict[str, float]:
    """Return the mean and the rms fluctuation of drag and lift between two times."""
    forces = forces[(forces["time"] >= start) & (forces["time"] <= end)]
    time, drag, lift = (forces[f] for f in ("time", "drag_coefficient", "lift_coefficient"))
    duration = time[-1] - time[0]
    return {
        "CD": np.trapezoid(drag, time) / duration,
        "CL": np.trapezoid(lift, time) / duration,
        "CD_rms": drag.std(),
        "CL_rms": lift.std(),
    }


def compare_forces() -> dict[str, float]:
    """Print the force statistics of both runs and return them with their errors."""
    coupled = read_forces(CASE_DIR / "samples/forces_history.csv")
    reference = read_forces(REFERENCE_DIR / "samples/forces_history.csv")
    if coupled is None or reference is None:
        print("comparison: wait for the forces of the coupled run and of the reference")
        return {"coupled_end_s": np.nan, "reference_end_s": np.nan}

    ends = coupled["time"][-1], reference["time"][-1]
    summary = {"coupled_end_s": ends[0], "reference_end_s": ends[1]}
    print(f"Coupled run to t = {ends[0]:.2f} s, reference to t = {ends[1]:.2f} s")
    start, end = STATISTICS_WINDOW[0], min(*ends, STATISTICS_WINDOW[1])
    if end - start < MINIMUM_STATISTICS_LENGTH:
        print(f"statistics: wait until both runs pass t = {start + MINIMUM_STATISTICS_LENGTH:g} s")
        return summary

    measured = statistics(coupled, start, end)
    expected = statistics(reference, start, end)
    print(f"Statistics over {start:g}-{end:.1f} s:")
    for key, name in STATISTICS.items():
        error = 100.0 * (measured[key] / expected[key] - 1.0)
        print(
            f"  {name:16s} FVM {expected[key]:.4f}  FVM-VPM {measured[key]:.4f}  ({error:+.2f} %)"
        )
        summary[f"{key}_reference"] = expected[key]
        summary[f"{key}_coupled"] = measured[key]
        summary[f"{key}_error_percent"] = error
    summary["statistics_end_s"] = end
    for key in ("CD", "CL"):
        verdict = (
            "within" if abs(summary[f"{key}_error_percent"]) <= 100.0 * TOLERANCE else "outside"
        )
        print(f"  {STATISTICS[key]} {verdict} the {100.0 * TOLERANCE:g} % acceptance")
    return summary


def compare_interface() -> dict[str, float]:
    """Print the interface measures and the cost of the coupled run and return them."""
    records = read_records(CASE_DIR / "solution/coupler_diagnostics.jsonl")
    if not records:
        print("interface measures and cost: wait for solution/coupler_diagnostics.jsonl")
        return {}
    end = records[-1]["time"]
    start = STATISTICS_WINDOW[0] if end > STATISTICS_WINDOW[0] else START_UP
    summary = interface_measures(records, start, end, speed=FREESTREAM_SPEED)
    mismatch = ", ".join(f"{side} {summary[f'mismatch_rms_{side}']:.2e}" for side in SIDES)
    print(
        f"Interface measures over {start:g}-{end:.1f} s: rms mismatch {mismatch} U; "
        f"maximum over the run {summary['mismatch_maximum']:.3f} U; "
        f"near-wall ratio {summary['wall_ratio_min']:.3f}-{summary['wall_ratio_max']:.3f} "
        f"(acceptance {RATIO_BOUNDS[0]:g}-{RATIO_BOUNDS[1]:g})"
    )
    summary["cost_coupled"] = coupled_wall_time(records)
    summary["cost_reference"] = fvm_wall_time(
        read_records(REFERENCE_DIR / "solution/performance.jsonl")
    )
    print(
        f"Wall time per flow time: FVM-VPM {summary['cost_coupled']:.0f} s/s ({COUPLED_RANKS} FVM "
        f"ranks and a GPU), FVM only {summary['cost_reference']:.0f} s/s ({REFERENCE_RANKS} ranks)"
    )
    return summary


if __name__ == "__main__":
    comparison = compare_forces() | compare_interface()
    print("Saved:", write_summary(CASE_DIR / "analysis/comparison_summary.csv", comparison))
