"""Spectral energy budget of the particle field: where in wavenumber each term moves energy.

For the field of Gaussian particles on a lattice of the particle spacing,

    dE(k)/dt = T(k) - D_mol(k) - D_sgs(k) - D_num(k),

with every term a shell density in k, whose integral over k is the total rate:

- ``dE(k)/dt`` from the backups before and after;
- ``T(k) = Re(conj(u) . (u x w))``, the resolved non-linear transfer, which integrates to zero;
- ``D_mol(k)``, the energy that the grid diffusion removes with the molecular viscosity: its
  7-point stencil applied to the deposit of the particles and seen through their cores;
- ``D_sgs(k)``, the sink of the closure, from the multiplier of the spectral cusp model;
- ``D_num(k)``, the remainder: what the discretisation removes, mostly the regeneration of the
  particles on the lattice every step. ``nu_num(k) = D_num(k) / (2 k^2 E(k))`` is its effective
  viscosity.

``python -m postprocessing.energy_transfer collision_les_cusp --times 2 4`` writes
``samples/<case>/energy_transfer.csv``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from openonda.vpm.turbulence.spectral_cusp import (
    CUSP_AMPLITUDE,
    CUSP_RATE,
    PLATEAU,
    SpectralCuspClosure,
)
from postprocessing.lattice_spectra import LatticeSpectra, cross
from postprocessing.postprocess import CASE_DIR, backups, read_particles

RATE_INTERVAL = 0.5  # s, from a budget time to the backups before and after
LATTICE_MARGIN = 4  # nodes around the particles
RATES = (
    "energy_rate",
    "transfer",
    "molecular_dissipation",
    "subgrid_dissipation",
    "numerical_dissipation",
)
COLUMNS = ("time", "wavenumber", "energy", *RATES, "numerical_viscosity")


def stencil_laplacian(field: np.ndarray, spacing: float) -> np.ndarray:
    """Return the 7-point Laplacian of a vector field that vanishes on the outermost nodes."""
    laplacian = np.zeros_like(field)
    for axis in range(3):
        jump = np.diff(field, axis=axis)
        lower = [slice(None)] * 4
        upper = [slice(None)] * 4
        lower[axis], upper[axis] = slice(None, -1), slice(1, None)
        laplacian[tuple(lower)] += jump
        laplacian[tuple(upper)] -= jump
    return laplacian / spacing**2


def solver_configuration(path: Path) -> dict[str, Any]:
    """Return the solver configuration that a backup holds."""
    with h5py.File(path, "r") as handle:
        return json.loads(handle["solver"].attrs["configuration"])


def molecular_dissipation(
    spectra: LatticeSpectra, lattice_vorticity: np.ndarray, vorticity: Sequence[np.ndarray]
) -> np.ndarray:
    """Return the energy that the viscosity removes per wavenumber and unit time."""
    tendency = spectra.transform(
        spectra.kinematic_viscosity * stencil_laplacian(lattice_vorticity, spectra.grid.spacing)
    )
    # Only the transverse part of the tendency changes the velocity
    pairs = zip(cross(spectra.k, vorticity), cross(spectra.k, tendency), strict=True)
    rate = sum(np.real(np.conj(a) * b) for a, b in pairs) * spectra.inverse_k_squared**2
    return -spectra.shell_density(rate)


def closure_dissipation(
    spectra: LatticeSpectra,
    lattice_vorticity: np.ndarray,
    velocity: Sequence[np.ndarray],
    configuration: dict[str, Any],
) -> np.ndarray:
    """Return the energy that the spectral cusp removes per wavenumber and unit time."""
    turbulence = configuration["turbulence"]
    if turbulence["model"] != "spectral_cusp":
        return np.zeros_like(spectra.wavenumbers)
    spacing = spectra.grid.spacing
    closure = SpectralCuspClosure(
        turbulence["kolmogorov_constant"], turbulence["cutoff_wavenumber"]
    )
    # The closure takes the energy at the cut-off from this lattice
    applied = closure.apply((lattice_vorticity * spacing**3).astype(np.float32), spacing, 1.0)
    wavenumber = np.maximum(np.sqrt(spectra.k_squared), 1.0e-30)
    shape = PLATEAU + CUSP_AMPLITUDE * np.exp(-CUSP_RATE * applied.cutoff_wavenumber / wavenumber)
    eddy_viscosity = applied.plateau_eddy_viscosity / PLATEAU * shape
    time_step = float(configuration["time_step_size"])
    lost_fraction = -np.expm1(-2.0 * eddy_viscosity * spectra.k_squared * time_step)
    energy = 0.5 * sum(np.abs(u) ** 2 for u in velocity)
    return spectra.shell_density(lost_fraction / time_step * energy)


def nonlinear_transfer(
    spectra: LatticeSpectra, velocity: Sequence[np.ndarray], vorticity: Sequence[np.ndarray]
) -> np.ndarray:
    """Return the energy that the resolved motion brings to each wavenumber per unit time."""
    product = cross(
        [spectra.on_lattice(u) for u in velocity], [spectra.on_lattice(w) for w in vorticity]
    )
    rate = sum(
        np.real(np.conj(u) * spectra.box_transform(lamb))
        for u, lamb in zip(velocity, product, strict=True)
    )
    return spectra.shell_density(rate)


def budget(case: str, time: float) -> pd.DataFrame:
    """Return the budget of a run at a time in s that has backups RATE_INTERVAL around it."""
    paths = {round(saved, 6): path for saved, path in backups(case)}
    before, now, after = (
        paths[round(time + shift, 6)] for shift in (-RATE_INTERVAL, 0.0, RATE_INTERVAL)
    )
    earlier, state, later = (read_particles(path) for path in (before, now, after))
    spectra = LatticeSpectra([earlier, state, later], state, margin=LATTICE_MARGIN)
    energy_before, energy_after = (
        spectra.energy(spectra.transform(spectra.lattice_vorticity(other)))
        for other in (earlier, later)
    )
    lattice_vorticity = spectra.lattice_vorticity(state)
    vorticity = spectra.transform(lattice_vorticity)
    velocity = spectra.velocity(vorticity)
    table = pd.DataFrame(
        {
            "time": time,
            "wavenumber": spectra.wavenumbers,
            "energy": spectra.energy(vorticity),
            "energy_rate": (energy_after - energy_before) / (2.0 * RATE_INTERVAL),
            "transfer": nonlinear_transfer(spectra, velocity, vorticity),
            "molecular_dissipation": molecular_dissipation(spectra, lattice_vorticity, vorticity),
            "subgrid_dissipation": closure_dissipation(
                spectra, lattice_vorticity, velocity, solver_configuration(now)
            ),
        }
    )
    table["numerical_dissipation"] = (
        table["transfer"]
        - table["molecular_dissipation"]
        - table["subgrid_dissipation"]
        - table["energy_rate"]
    )
    # The mean, k = 0, has no viscosity
    rate = 2.0 * table["wavenumber"] ** 2 * table["energy"]
    table["numerical_viscosity"] = table["numerical_dissipation"] / rate.where(rate != 0.0)
    return table


def available_times(case: str, times: Sequence[float]) -> list[float]:
    """Return the times whose three backups exist; a run that stopped early lacks the later ones."""
    saved = {round(time, 6) for time, _ in backups(case)}
    needed = (-RATE_INTERVAL, 0.0, RATE_INTERVAL)
    return [time for time in times if all(round(time + shift, 6) in saved for shift in needed)]


def print_totals(table: pd.DataFrame) -> None:
    """Print the integrals over the wavenumber at each time."""
    for time, rows in table.groupby("time"):
        width = rows["wavenumber"].iloc[1]
        totals = [f"{name} {rows[name].sum() * width:.4g}" for name in ("energy", *RATES)]
        print(f"t = {time:g}: " + ", ".join(totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case")
    parser.add_argument("--times", type=float, nargs="+", required=True, help="budget times [s]")
    arguments = parser.parse_args()
    budgets = [
        budget(arguments.case, time) for time in available_times(arguments.case, arguments.times)
    ]
    result = pd.concat(budgets) if budgets else pd.DataFrame(columns=COLUMNS)
    result.to_csv(CASE_DIR / "samples" / arguments.case / "energy_transfer.csv", index=False)
    print_totals(result)
