"""Histories and loss budgets of the isolation study: projection and spectral cusp, alone and combined.

The study runs each flow with and without the solenoidal projection (P) and the spectral cusp (C) at
R_0/20, and with both at R_0/40 as the resolved reference. A run folder is
``<flow>_<dns|les_cusp>_<tag>``, with the tags ``_r20_<noP|P>_<noC|C>`` and ``_r40_P_C`` that ``setup.py --tag`` writes.

``python -m postprocessing.isolation_summary`` reads ``samples/*_r*_*/flow_integrals.csv`` and writes

- ``samples/isolation/<flow>_<arm>.csv``: time, particle count, kinetic energy relative to its initial
  value, enstrophy, peak vorticity, divergence error, CFL and the loss rates of the energy
  (total, molecular, closure and the lattice remainder, per unit density, positive when energy is lost);
- ``samples/isolation/summary.csv``: per run the end time, the reason it ended, and the energy at fixed times;
- ``samples/isolation/dissipation_vs_reference.csv``: the loss rate of each R/20 arm divided by that of the R/40 run
  at the same time, which shows over- and under-dissipation against the resolved reference.

An arm "fails" when its energy rises between samples, its divergence error passes 0.5, its CFL passes 1 or an
integral is not finite; the first such time is the failure time.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
SAMPLES = CASE_DIR / "samples"
OUT = SAMPLES / "isolation"
PATTERN = re.compile(r"^(collision|leapfrog)_(?:dns|les_cusp)_(r20|r40)_(.+)$")
COMPARE_TIMES = (3.0, 5.0, 7.0, 9.0, 12.0, 15.0, 20.0)
RISE_TOLERANCE = 1.0e-4  # relative; a sampled energy that grows by more than this counts as creation


def column(rows, name):
    return np.array([float(row.get(name) or "nan") for row in rows])


def smooth_rate(time, energy, window=5):
    """Loss rate -dE/dt from a least-squares line over ``window`` samples."""
    rate = np.full_like(energy, np.nan)
    half = window // 2
    for i in range(half, len(time) - half):
        t, e = time[i - half : i + half + 1], energy[i - half : i + half + 1]
        rate[i] = -np.polyfit(t, e, 1)[0]
    return rate


def load(folder):
    with open(folder / "flow_integrals.csv") as handle:
        rows = list(csv.DictReader(handle))
    time = column(rows, "time")
    energy = column(rows, "total_kinetic_energy")
    total = smooth_rate(time, energy)
    molecular = -column(rows, "viscous_kinetic_energy_rate")
    closure = -np.nan_to_num(column(rows, "subgrid_kinetic_energy_rate"))
    return {
        "time": time,
        "n_particles": column(rows, "n_particles"),
        "energy_ratio": energy / energy[0],
        "enstrophy": column(rows, "total_enstrophy"),
        "peak_vorticity": column(rows, "maximum_particle_vorticity"),
        "divergence_error": column(rows, "vorticity_divergence_error"),
        "lagrangian_cfl": column(rows, "lagrangian_cfl"),
        "total_loss": total,
        "molecular_loss": molecular,
        "closure_loss": closure,
        "lattice_loss": total - molecular - closure,
    }


def failure(run):
    """Return (time, reason) of the first sign of failure, or (nan, "")."""
    for i in range(1, len(run["time"])):
        if not np.isfinite(run["energy_ratio"][i] + run["enstrophy"][i]):
            return run["time"][i], "non-finite integral"
        if run["energy_ratio"][i] > run["energy_ratio"][i - 1] * (1 + RISE_TOLERANCE):
            return run["time"][i], "energy rises"
        if run["divergence_error"][i] > 0.5:
            return run["time"][i], "divergence error above 0.5"
        if run["lagrangian_cfl"][i] > 1.0:
            return run["time"][i], "CFL above 1"
    return np.nan, ""


def main():
    OUT.mkdir(exist_ok=True)
    runs = {}
    for folder in sorted(SAMPLES.glob("*_r[24]0_*")):
        match = PATTERN.match(folder.name)
        if not match or not (folder / "flow_integrals.csv").exists():
            continue
        flow, resolution, arm = match.groups()
        runs[(flow, f"{resolution}_{arm}")] = load(folder)
    for (flow, arm), run in runs.items():
        with open(OUT / f"{flow}_{arm}.csv", "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(run)
            writer.writerows(zip(*run.values()))
    with open(OUT / "summary.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["flow", "arm", "end_time", "failure_time", "failure_reason", "max_particles"]
            + [f"energy_ratio_t{t:g}" for t in COMPARE_TIMES]
        )
        for (flow, arm), run in sorted(runs.items()):
            t_fail, reason = failure(run)
            at = [
                float(np.interp(t, run["time"], run["energy_ratio"])) if t <= run["time"][-1] else np.nan
                for t in COMPARE_TIMES
            ]
            writer.writerow(
                [flow, arm, run["time"][-1], t_fail, reason, int(np.nanmax(run["n_particles"]))] + at
            )
    with open(OUT / "dissipation_vs_reference.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["flow", "arm", "time", "total_loss", "reference_loss", "ratio"])
        for (flow, arm), run in sorted(runs.items()):
            reference = runs.get((flow, "r40_P_C"))
            if arm.startswith("r40") or reference is None:
                continue
            ok = np.isfinite(run["total_loss"])
            for t, loss in zip(run["time"][ok], run["total_loss"][ok]):
                if t > reference["time"][-1]:
                    break
                ref = float(np.interp(t, reference["time"], np.nan_to_num(reference["total_loss"])))
                writer.writerow([flow, arm, t, loss, ref, loss / ref if ref > 0 else np.nan])
    print(f"{len(runs)} runs summarised in {OUT}")


if __name__ == "__main__":
    main()
