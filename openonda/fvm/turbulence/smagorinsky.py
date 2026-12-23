r"""Smagorinsky eddy-viscosity models.

:class:`SmagorinskyModel` is the classical form ``nu_t = (C_s Delta)^2 |S|`` with
``|S| = sqrt(2 S:S)``. :class:`EquilibriumSmagorinskyModel` solves the balance of
production and dissipation of the subgrid kinetic energy ``k``:

.. math::

   a &= C_e / \Delta, \qquad
   b = \tfrac{2}{3}\,\mathrm{tr}(S), \qquad
   c = 2 C_k \Delta\,[\mathrm{dev}(S):S], \\
   \sqrt{k} &= \frac{-b + \sqrt{b^2 + 4ac}}{2a}, \qquad
   \nu_t = C_k \Delta \sqrt{k}.

In a divergence-free flow this is the classical form with
``C_s = C_k^(3/4) / C_e^(1/4)``; the balance also holds for the small divergence
of a discrete velocity.
"""

from __future__ import annotations

import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..mesh.data import GeometryData, MeshData
from .eddy_viscosity import EddyViscosityModel, non_negative_coefficient

EQUILIBRIUM_CK = 0.094
"""Default coefficient ``C_k`` of the subgrid kinetic energy."""

EQUILIBRIUM_CE = 1.048
"""Default coefficient ``C_e`` of the subgrid dissipation."""


@njit(cache=True)
def _strain_invariants(velocity_gradient: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the trace in 1/s and the contraction ``S:S`` in 1/s^2 of the strain rate."""
    n_cells = len(velocity_gradient)
    trace = np.empty(n_cells)
    contraction = np.empty(n_cells)
    for cell in range(n_cells):
        g = velocity_gradient[cell]
        trace[cell] = g[0, 0] + g[1, 1] + g[2, 2]
        total = 0.0
        for i in range(3):
            total += g[i, i] ** 2
            for j in range(i):
                total += 0.5 * (g[i, j] + g[j, i]) ** 2
        contraction[cell] = total
    return trace, contraction


class SmagorinskyModel(EddyViscosityModel):
    """Classical Smagorinsky closure ``nu_t = (C_s Delta)^2 |S|``.

    Parameters
    ----------
    mesh_data, geo_data : dict
        Mesh and geometry of the solver.
    smagorinsky_coefficient : float, default=0.17
        Non-negative coefficient ``C_s``.
    """

    def __init__(
        self,
        mesh_data: MeshData,
        geo_data: GeometryData,
        smagorinsky_coefficient: float = 0.17,
    ) -> None:
        super().__init__(mesh_data, geo_data)
        self.smagorinsky_coefficient = non_negative_coefficient(
            "smagorinsky_coefficient", smagorinsky_coefficient
        )

    def _evaluate(self, velocity_gradient: np.ndarray) -> np.ndarray:
        """Return the eddy viscosity in m^2/s of the cells of ``velocity_gradient``."""
        _, contraction = _strain_invariants(velocity_gradient)
        return (self.smagorinsky_coefficient * self.filter_width) ** 2 * np.sqrt(2.0 * contraction)


class EquilibriumSmagorinskyModel(EddyViscosityModel):
    """Smagorinsky closure from the local balance of the subgrid kinetic energy.

    Parameters
    ----------
    mesh_data, geo_data : dict
        Mesh and geometry of the solver.
    subgrid_kinetic_energy_coefficient : float, default=0.094
        Non-negative coefficient ``C_k``.
    subgrid_dissipation_coefficient : float, default=1.048
        Positive coefficient ``C_e``.
    """

    def __init__(
        self,
        mesh_data: MeshData,
        geo_data: GeometryData,
        subgrid_kinetic_energy_coefficient: float = EQUILIBRIUM_CK,
        subgrid_dissipation_coefficient: float = EQUILIBRIUM_CE,
    ) -> None:
        super().__init__(mesh_data, geo_data)
        self.subgrid_kinetic_energy_coefficient = non_negative_coefficient(
            "subgrid_kinetic_energy_coefficient", subgrid_kinetic_energy_coefficient
        )
        self.subgrid_dissipation_coefficient = non_negative_coefficient(
            "subgrid_dissipation_coefficient", subgrid_dissipation_coefficient
        )
        if self.subgrid_dissipation_coefficient == 0.0:
            raise ValueError("subgrid_dissipation_coefficient must be positive")

    def _evaluate(self, velocity_gradient: np.ndarray) -> np.ndarray:
        """Return the eddy viscosity in m^2/s of the cells of ``velocity_gradient``."""
        trace, contraction = _strain_invariants(velocity_gradient)
        width, energy_coefficient = self.filter_width, self.subgrid_kinetic_energy_coefficient
        a = self.subgrid_dissipation_coefficient / width
        b = (2.0 / 3.0) * trace
        c = 2.0 * energy_coefficient * width * (contraction - trace * trace / 3.0)
        # Round-off can make the deviatoric part of a pure expansion slightly negative.
        root_energy = (-b + np.sqrt(np.maximum(b * b + 4.0 * a * c, 0.0))) / (2.0 * a)
        return energy_coefficient * width * np.abs(root_energy)
