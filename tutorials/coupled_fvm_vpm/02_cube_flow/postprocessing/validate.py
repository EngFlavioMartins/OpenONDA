#!/usr/bin/env python3
"""Coupled cube flow against the FVM-only reference: forces, errors, interface measures and cost.

Reads the coupled run in solution/ and samples/ and the FVM-only reference
reference_flow/{samples,solution}/grid_h0045_dt0.0025 (same cells and FVM step as the coupled box),
prints the statistics, their errors, the interface measures and the cost, and writes them to
analysis/comparison_summary.csv.

The reference domain is bounded by slip walls and the coupled one is not. The reference forces
are divided by (U'/U)^2 and its Strouhal number by U'/U, with Maskell's wake-blockage speed-up
(U'/U)^2 = 1 + 2.5 C_D S/C. A quantity whose data are missing is skipped with a message.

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
REFERENCE_NAME = "grid_h0045_dt0.0025"
REFERENCE_SAMPLES = CASE_DIR / "reference_flow/samples" / REFERENCE_NAME
REFERENCE_SOLUTION = CASE_DIR / "reference_flow/solution" / REFERENCE_NAME
REFERENCE_RANKS = 4  # MPI processes of the reference run
COUPLED_RANKS = 8  # FVM MPI processes of the coupled run, with the particles on one GPU

CUBE_SIDE = 1.0  # m
FREESTREAM_SPEED = 1.0  # m/s
REFERENCE_WIDTH = 12.96  # m, distance between opposite slip walls of the reference domain
WAKE_BLOCKAGE_FACTOR = 2.5  # Maskell's factor for a bluff body with a separated wake
STATISTICS_WINDOW = (60.0, 140.0)  # s
MINIMUM_STATISTICS_LENGTH = 10.0  # s of the window that both runs must cover
TOLERANCE = 0.02  # acceptance: mean drag within 2 % of the reference
MISMATCH_LIMIT = 0.1  # acceptance: boundary velocity mismatch below 0.1 U
STATISTICS = {
    "CD": "mean drag",
    "CS_rms": "side force rms",
    "CL_rms": "lift rms",
    "St": "Strouhal number",
}


def statistics(forces: np.ndarray, start: float, end: float) -> dict[str, float]:
    """Return mean drag, rms side force and lift, and Strouhal number between two times."""
    forces = forces[(forces["time"] >= start) & (forces["time"] <= end)]
    time, side, lift = (
        forces[name] for name in ("time", "side_force_coefficient", "lift_coefficient")
    )
    # The dominant transverse force sets the shedding frequency.
    transverse = side if side.std() >= lift.std() else lift
    spectrum = np.abs(np.fft.rfft(transverse - transverse.mean()))
    frequency = np.fft.rfftfreq(transverse.size, np.diff(time).mean())
    return {
        "CD": np.trapezoid(forces["drag_coefficient"], time) / (time[-1] - time[0]),
        "CS_rms": side.std(),
        "CL_rms": lift.std(),
        "St": frequency[1:][spectrum[1:].argmax()] * CUBE_SIDE / FREESTREAM_SPEED,
    }


def unbounded(stats: dict[str, float]) -> dict[str, float]:
    """Return the reference statistics without blockage: forces scale with U^2, St with U."""
    blockage = CUBE_SIDE**2 / REFERENCE_WIDTH**2
    speed_up = np.sqrt(1.0 + WAKE_BLOCKAGE_FACTOR * stats["CD"] * blockage)
    return {key: value / (speed_up if key == "St" else speed_up**2) for key, value in stats.items()}


def compare_forces() -> dict[str, float]:
    """Print the force statistics of both runs and return them with their errors."""
    coupled = read_forces(CASE_DIR / "samples/forces_history.csv")
    reference = read_forces(REFERENCE_SAMPLES / "forces_history.csv")
    if coupled is None or reference is None:
        print(f"comparison: wait for the forces of the coupled run and of {REFERENCE_NAME}")
        return {"coupled_end_s": np.nan, "reference_end_s": np.nan}

    ends = coupled["time"][-1], reference["time"][-1]
    summary = {"coupled_end_s": ends[0], "reference_end_s": ends[1]}
    print(f"Coupled run to t = {ends[0]:.2f} s, reference {REFERENCE_NAME} to t = {ends[1]:.2f} s")
    start, end = STATISTICS_WINDOW[0], min(*ends, STATISTICS_WINDOW[1])
    if end - start < MINIMUM_STATISTICS_LENGTH:
        print(f"statistics: wait until both runs pass t = {start + MINIMUM_STATISTICS_LENGTH:g} s")
        return summary

    measured = statistics(coupled, start, end)
    expected = unbounded(statistics(reference, start, end))
    print(f"Statistics over {start:g}-{end:.1f} s (reference corrected for blockage):")
    for key, name in STATISTICS.items():
        error = 100.0 * (measured[key] / expected[key] - 1.0)
        print(
            f"  {name:16s} FVM {expected[key]:.4f}  FVM-VPM {measured[key]:.4f}  ({error:+.2f} %)"
        )
        summary[f"{key}_reference"] = expected[key]
        summary[f"{key}_coupled"] = measured[key]
        summary[f"{key}_error_percent"] = error
    summary["statistics_end_s"] = end
    verdict = "within" if abs(summary["CD_error_percent"]) <= 100.0 * TOLERANCE else "outside"
    print(f"  mean drag {verdict} the {100.0 * TOLERANCE:g} % acceptance")
    return summary


def compare_interface() -> dict[str, float]:
    """Print the interface measures and the cost of the coupled run and return them."""
    records = read_records(CASE_DIR / "solution/coupler_diagnostics.jsonl")
    if not records:
        print("interface measures and cost: wait for solution/coupler_diagnostics.jsonl")
        return {}
    end = records[-1]["time"]
    start = STATISTICS_WINDOW[0] if end > STATISTICS_WINDOW[0] else 0.0
    summary = interface_measures(records, start, end, speed=FREESTREAM_SPEED)
    mismatch = ", ".join(f"{side} {summary[f'mismatch_rms_{side}']:.2e}" for side in SIDES)
    print(
        f"Interface measures over {start:g}-{end:.1f} s: rms mismatch {mismatch} U; "
        f"maximum over the run {summary['mismatch_maximum']:.3f} U (limit {MISMATCH_LIMIT:g} U); "
        f"near-wall ratio {summary['wall_ratio_min']:.3f}-{summary['wall_ratio_max']:.3f}"
    )
    summary["cost_coupled"] = coupled_wall_time(records)
    summary["cost_reference"] = fvm_wall_time(
        read_records(REFERENCE_SOLUTION / "performance.jsonl")
    )
    print(
        f"Wall time per flow time: FVM-VPM {summary['cost_coupled']:.0f} s/s ({COUPLED_RANKS} FVM "
        f"ranks and a GPU), FVM only {summary['cost_reference']:.0f} s/s ({REFERENCE_RANKS} ranks)"
    )
    return summary


if __name__ == "__main__":
    comparison = compare_forces() | compare_interface()
    print("Saved:", write_summary(CASE_DIR / "analysis/comparison_summary.csv", comparison))
