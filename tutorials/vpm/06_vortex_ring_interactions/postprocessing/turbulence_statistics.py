"""Energy and enstrophy spectra and velocity-gradient statistics of the saved particle fields.

``python -m postprocessing.turbulence_statistics`` writes for every case

- ``samples/<case>/spectra.csv``: the kinetic-energy spectrum ``E(k)``, the enstrophy spectrum
  ``Omega(k)`` (without the factor 1/2, as ``total_enstrophy``) and the molecular dissipation
  ``nu Omega(k)``, every SPECTRUM_INTERVAL and at the end of the run;
- ``samples/<case>/gradient_invariants.npz``: the joint PDF of ``Q = -tr(A^2)/2`` and
  ``R = -tr(A^3)/3`` of the velocity gradient ``A``, over the nodes where ``|w|`` exceeds a tenth
  of its maximum, normalised by ``Q_w = <|w|^2>/4`` there.

The sinks of the closure are in ``postprocessing/energy_transfer.py``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd

from postprocessing.lattice_spectra import LatticeSpectra
from postprocessing.postprocess import CASE_DIR, CLOSURE_LABELS, FLOWS, backups, read_particles

CASES = tuple(f"{flow}_{closure}" for flow in FLOWS for closure in CLOSURE_LABELS)
SPECTRUM_INTERVAL = 2.0  # s, between analysed backups
LATTICE_MARGIN = 3  # nodes around the particles
INVARIANT_BINS = 101
INVARIANT_RANGE = 3.0  # Q / Q_w and R / Q_w^(3/2) span [-3, 3]
VORTICAL_FRACTION = 0.1  # nodes with |w| above this fraction of the maximum
TIME_TOLERANCE = 1.0e-6  # s


class GradientInvariants(NamedTuple):
    """Joint PDF of ``R / Q_w^(3/2)`` (rows) and ``Q / Q_w`` over the vortical nodes."""

    histogram: np.ndarray
    q_w: float  # 1/s^2
    nodes: int


def gradient_invariants(
    spectra: LatticeSpectra, vorticity: Sequence[np.ndarray]
) -> GradientInvariants:
    """Return the :class:`GradientInvariants` of the field with this vorticity transform."""
    velocity = spectra.velocity(vorticity)
    gradient = np.empty((*spectra.grid.shape, 3, 3))  # A_ij = du_i/dx_j
    for i in range(3):
        for j in range(3):
            gradient[..., i, j] = spectra.on_lattice(1j * spectra.k[j] * velocity[i])
    magnitude = np.sqrt(
        (gradient[..., 2, 1] - gradient[..., 1, 2]) ** 2
        + (gradient[..., 0, 2] - gradient[..., 2, 0]) ** 2
        + (gradient[..., 1, 0] - gradient[..., 0, 1]) ** 2
    )
    vortical = magnitude > VORTICAL_FRACTION * magnitude.max()
    a = gradient[vortical]
    a_squared = a @ a
    q = -0.5 * np.trace(a_squared, axis1=1, axis2=2)
    r = -np.trace(a_squared @ a, axis1=1, axis2=2) / 3.0
    q_w = 0.25 * float(np.mean(magnitude[vortical] ** 2))
    edges = invariant_edges()
    histogram, _, _ = np.histogram2d(r / q_w**1.5, q / q_w, bins=(edges, edges), density=True)
    return GradientInvariants(histogram, q_w, int(vortical.sum()))


def invariant_edges() -> np.ndarray:
    """Return the edges of the bins of both invariants."""
    return np.linspace(-INVARIANT_RANGE, INVARIANT_RANGE, INVARIANT_BINS + 1)


def analyse(case: str, *, invariant_times: Sequence[float] = ()) -> None:
    """Write the spectra of a run, and the PDFs at the ``invariant_times`` in s that it saved."""
    tables, invariants = [], {}
    next_time = 0.0
    timed = backups(case)
    for time, path in timed:
        with_invariants = any(abs(time - wanted) < TIME_TOLERANCE for wanted in invariant_times)
        # A time that only the invariants need does not shift the regular times
        regular = time >= next_time - TIME_TOLERANCE
        if regular:
            next_time = time + SPECTRUM_INTERVAL
        if not (regular or with_invariants or path == timed[-1][1]):
            continue
        state = read_particles(path)
        spectra = LatticeSpectra([state], state, margin=LATTICE_MARGIN)
        vorticity = spectra.transform(spectra.lattice_vorticity(state))
        enstrophy = spectra.enstrophy(vorticity)
        tables.append(
            pd.DataFrame(
                {
                    "time": time,
                    "wavenumber": spectra.wavenumbers,
                    "energy": spectra.energy(vorticity),
                    "enstrophy": enstrophy,
                    "molecular_dissipation": spectra.kinematic_viscosity * enstrophy,
                }
            )
        )
        if with_invariants:
            invariants[time] = gradient_invariants(spectra, vorticity)
        print(f"{case}: t = {time:.2f} s", flush=True)
    samples = CASE_DIR / "samples" / case
    samples.mkdir(parents=True, exist_ok=True)
    pd.concat(tables).to_csv(samples / "spectra.csv", index=False)
    if invariants:
        np.savez_compressed(
            samples / "gradient_invariants.npz",
            edges=invariant_edges(),
            times=np.array(list(invariants)),
            histograms=np.array([value.histogram for value in invariants.values()]),
            q_w=np.array([value.q_w for value in invariants.values()]),
            nodes=np.array([value.nodes for value in invariants.values()]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", nargs="*", default=list(CASES))
    parser.add_argument(
        "--invariant-times",
        type=float,
        nargs="*",
        default=(),
        help="backup times [s] that also get a Q-R joint PDF",
    )
    arguments = parser.parse_args()
    for name in arguments.cases:
        analyse(name, invariant_times=arguments.invariant_times)
