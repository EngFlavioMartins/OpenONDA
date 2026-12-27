"""The numbers the README quotes, from the samples of the runs.

``python -m postprocessing.summary`` writes ``media/summary.json``; run
``postprocessing.turbulence_statistics`` and ``postprocessing.energy_transfer`` first. It covers
every run in ``solution/`` with the solenoidal projection, at any spacing. Times are in s, energies
in m^5/s^2, viscosities as multiples of nu.

- ``runs``: end time, E/E_0 at REPORT_TIMES, the time and value of the lowest energy, and the
  time from which the run holds more than the ``MAX_N_PARTICLES`` of ``setup.py``;
- ``spectra``: at COMPARE_TIME, E(k) at kR_0 = 10, where the rings hold their energy, and at
  0.95 k_c, with the cut-off k_c = pi/h;
- ``closures``: at BUDGET_TIME, the plateau of the closure's effective viscosity nu_t(k)/nu and
  its ratio to the plateau at 0.95 k_c, against the Chollet & Lesieur shape;
- ``budgets``: at each time of ``energy_transfer.csv``, the energy loss rate in m^5/s^3 and the
  parts of the molecular viscosity, the closure and the discretisation, which is the remainder.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from openonda.vpm.turbulence.spectral_cusp import CUSP_AMPLITUDE, CUSP_RATE, PLATEAU
from postprocessing.postprocess import CASE_DIR, FLOWS, cases, particle_spacing, read_table
import setup

REPORT_TIMES = {"collision": (8.0, 10.0, 12.0, 15.0), "leapfrog": (10.0, 15.0, 20.0)}
COMPARE_TIME = {"collision": 8.0, "leapfrog": 20.0}
BUDGET_TIME = {"collision": 8.0, "leapfrog": 19.5}
ENERGY_WAVENUMBER = 10.0  # [1/m], kR_0 with R_0 = 1 m
CUTOFF_FRACTION = 0.95
RATE_INTERVAL = 0.5  # [s] before and after a budget time


def shells(case: str, name: str, time: float) -> pd.DataFrame:
    """Return the rows of a spectral table up to the cut-off, at the saved time nearest to it."""
    table = read_table(case, name)
    saved = table["time"].unique()
    rows = table[table["time"] == saved[np.argmin(np.abs(saved - time))]]
    cutoff = np.pi / particle_spacing(case)
    return rows[(rows["wavenumber"] > 0) & (rows["wavenumber"] <= cutoff)]


def energy_history(case: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the times and kinetic energies, without the samples that could not measure it."""
    table = read_table(case, "flow_integrals").dropna(subset="total_kinetic_energy")
    return table["time"].to_numpy(), table["total_kinetic_energy"].to_numpy()


def run_entry(case: str, flow: str) -> dict[str, Any]:
    """Return how far a run went, its energy ratios and its largest particle count and error."""
    table = read_table(case, "flow_integrals")
    crowded = table["time"][table["n_particles"] > setup.MAX_N_PARTICLES]
    time, energy = energy_history(case)
    ratio = energy / energy[0]
    lowest = int(np.argmin(ratio))
    return {
        "end_time": float(table["time"].iloc[-1]),
        "energy_ratio": {
            f"{target:g}": float(np.interp(target, time, ratio))
            for target in REPORT_TIMES[flow]
            if target <= time[-1] + 1.0e-6
        },
        "lowest_energy_time": float(time[lowest]),
        "lowest_energy_ratio": float(ratio[lowest]),
        "largest_particle_count": int(table["n_particles"].max()),
        "time_above_default_particle_limit": float(crowded.iloc[0]) if len(crowded) else None,
        "largest_divergence_error": float(table["vorticity_divergence_error"].max()),
    }


def spectrum_entry(case: str, flow: str) -> dict[str, float]:
    """Return the energy spectrum where the rings hold their energy and near the cut-off."""
    rows = shells(case, "spectra", COMPARE_TIME[flow])
    k, energy = rows["wavenumber"].to_numpy(), rows["energy"].to_numpy()
    near_cutoff = CUTOFF_FRACTION * np.pi / particle_spacing(case)
    return {
        "time": float(rows["time"].iloc[0]),
        "E_at_k10": float(np.exp(np.interp(ENERGY_WAVENUMBER, k, np.log(energy)))),
        "k_near_cutoff": float(near_cutoff),
        "E_near_cutoff": float(np.exp(np.interp(near_cutoff, k, np.log(energy)))),
    }


def closure_entry(case: str, flow: str) -> dict[str, float]:
    """Return the effective viscosity of the closure and its rise towards the cut-off."""
    rows = shells(case, "energy_transfer", BUDGET_TIME[flow])
    cutoff = np.pi / particle_spacing(case)
    k = rows["wavenumber"].to_numpy()
    ratio = rows["subgrid_dissipation"].to_numpy() / (
        2.0 * setup.KINEMATIC_VISCOSITY * k**2 * rows["energy"].to_numpy()
    )
    plateau = float(np.median(ratio[k < 0.25 * cutoff]))
    shape = CUSP_AMPLITUDE / PLATEAU * np.exp(-CUSP_RATE / CUTOFF_FRACTION)
    return {
        "time": float(rows["time"].iloc[0]),
        "plateau_nu_t_over_nu": plateau,
        "shape_measured": float(np.interp(CUTOFF_FRACTION * cutoff, k, ratio) / plateau),
        "shape_chollet_lesieur": float(1.0 + shape),
    }


def budget_entries(case: str) -> list[dict[str, float]]:
    """Return the totals over k, with the loss rate of the flow integrals.

    Those see unbounded space; the periodic box of ``energy_transfer.py`` changes the energy of
    the largest scales.
    """
    clock, energy = energy_history(case)
    table = read_table(case, "energy_transfer")
    entries = []
    for time, rows in table.groupby("time"):
        half = min(RATE_INTERVAL, clock[-1] - time)
        if half <= 0.0:
            continue
        before, after = np.interp((time - half, time + half), clock, energy)
        loss = float(before - after) / (2.0 * half)
        width = rows["wavenumber"].iloc[1]
        molecular = float(rows["molecular_dissipation"].sum() * width)
        closure = float(rows["subgrid_dissipation"].sum() * width)
        entries.append(
            {
                "time": float(time),
                "energy_loss_rate": loss,
                "molecular": molecular,
                "closure": closure,
                "numerical": loss - molecular - closure,
                "closure_over_molecular": closure / molecular,
            }
        )
    return entries


def collect() -> dict[str, dict[str, Any]]:
    """Return the four groups of numbers for every run."""
    summary = {"runs": {}, "spectra": {}, "closures": {}, "budgets": {}}
    for flow in FLOWS:
        for case, closure in cases(flow):
            summary["runs"][case] = run_entry(case, flow)
            summary["spectra"][case] = spectrum_entry(case, flow)
            if closure == "les_cusp":
                summary["closures"][case] = closure_entry(case, flow)
            summary["budgets"][case] = budget_entries(case)
    return summary


if __name__ == "__main__":
    output = CASE_DIR / "media" / "summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(collect(), indent=2, allow_nan=False) + "\n")
    print(f"Saved: {output}")
