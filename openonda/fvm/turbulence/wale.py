r"""Wall-adapting local eddy-viscosity (WALE) model of Nicoud and Ducros (1999).

.. math::

   \nu_t = (C_w \Delta)^2
   \frac{(S^d_{ij} S^d_{ij})^{3/2}}{(S_{ij} S_{ij})^{5/2} + (S^d_{ij} S^d_{ij})^{5/4}},

with :math:`S_{ij}` the strain rate, :math:`g_{ij}` the velocity gradient and
:math:`S^d_{ij} = \tfrac12(g^2_{ij} + g^2_{ji}) - \tfrac13 \delta_{ij} g^2_{kk}`
the traceless symmetric part of its square. :math:`S^d` vanishes in pure shear, so
the eddy viscosity falls as the cube of the distance to a no-slip wall. In a
solid-body rotation :math:`S = 0` and
:math:`\nu_t = (C_w\Delta)^2 (S^d_{ij}S^d_{ij})^{1/4}`.

The default ``C_w = 0.325`` is that of OpenFOAM's ``WALE`` model, whose ``C_k``
cancels from ``nu_t`` at equilibrium. Nicoud and Ducros calibrate
``C_w = 0.55-0.60`` on decaying isotropic turbulence against ``C_s = 0.18``.
"""

from __future__ import annotations

import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..mesh.data import GeometryData, MeshData
from .eddy_viscosity import EddyViscosityModel, non_negative_coefficient

WALE_COEFFICIENT = 0.325
"""Default WALE coefficient ``C_w``, as in OpenFOAM."""


@njit(cache=True)
def wale_operator(velocity_gradient: np.ndarray) -> np.ndarray:
    """Return ``(Sd:Sd)^(3/2) / ((S:S)^(5/2) + (Sd:Sd)^(5/4))`` in 1/s for each ``(3, 3)`` gradient.

    A gradient and its transpose give the same value; a zero gradient gives zero.
    """
    n_cells = len(velocity_gradient)
    result = np.empty(n_cells)
    square = np.empty((3, 3))
    for cell in range(n_cells):
        g = velocity_gradient[cell]
        for i in range(3):
            for j in range(3):
                square[i, j] = g[i, 0] * g[0, j] + g[i, 1] * g[1, j] + g[i, 2] * g[2, j]
        third_of_trace = (square[0, 0] + square[1, 1] + square[2, 2]) / 3.0
        strain_squared = 0.0
        deviator_squared = 0.0
        for i in range(3):
            strain_squared += g[i, i] ** 2
            deviator_squared += (square[i, i] - third_of_trace) ** 2
            for j in range(i):
                strain_squared += 0.5 * (g[i, j] + g[j, i]) ** 2
                deviator_squared += 0.5 * (square[i, j] + square[j, i]) ** 2
        denominator = strain_squared**2.5 + deviator_squared**1.25
        # A NaN is not equal to zero and passes through to the caller's check.
        result[cell] = 0.0 if denominator == 0.0 else deviator_squared**1.5 / denominator
    return result


class WALEModel(EddyViscosityModel):
    """WALE closure ``nu_t = (C_w Delta)^2 OP``, with ``OP`` of :func:`wale_operator`.

    Parameters
    ----------
    mesh_data, geo_data : dict
        Mesh and geometry of the solver.
    wale_coefficient : float, default=0.325
        Non-negative coefficient ``C_w``.
    """

    def __init__(
        self,
        mesh_data: MeshData,
        geo_data: GeometryData,
        wale_coefficient: float = WALE_COEFFICIENT,
    ) -> None:
        super().__init__(mesh_data, geo_data)
        self.wale_coefficient = non_negative_coefficient("wale_coefficient", wale_coefficient)

    def _evaluate(self, velocity_gradient: np.ndarray) -> np.ndarray:
        """Return the eddy viscosity in m^2/s of the cells of ``velocity_gradient``."""
        return (self.wale_coefficient * self.filter_width) ** 2 * wale_operator(velocity_gradient)
