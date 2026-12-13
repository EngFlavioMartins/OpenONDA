"""Wall-adapting local eddy-viscosity (WALE) model of the FVM solver.

Nicoud and Ducros (1999), Flow, Turbulence and Combustion 62, 183-200:

.. math::

   \\nu_t = (C_w \\Delta)^2
   \\frac{(S^d_{ij} S^d_{ij})^{3/2}}{(S_{ij} S_{ij})^{5/2} + (S^d_{ij} S^d_{ij})^{5/4}},

with :math:`S_{ij}` the strain rate, :math:`g_{ij}` the velocity gradient and
:math:`S^d_{ij} = \\tfrac12(g^2_{ij} + g^2_{ji}) - \\tfrac13 \\delta_{ij} g^2_{kk}`
the traceless symmetric part of its square. :math:`S^d` vanishes in pure shear, so
next to a no-slip wall, where the flow is a shear with corrections, the eddy viscosity
falls as the cube of the wall distance without damping functions or a wall model. It
does not vanish in a solid-body rotation, where :math:`S = 0` and
:math:`\\nu_t = (C_w\\Delta)^2 (S^d_{ij}S^d_{ij})^{1/4}`.

The filter width is the ``cubeRootVol`` width ``Delta = V^(1/3)`` of the Smagorinsky
models. The default ``C_w = 0.325`` is that of OpenFOAM's ``WALE`` model (whose
``C_k`` cancels from ``nu_t`` at equilibrium); Nicoud and Ducros calibrate
``C_w = 0.55-0.60`` on decaying isotropic turbulence against ``C_s = 0.18``.
"""

from __future__ import annotations

import numpy as np

from openonda.core.errors import NonFiniteSolutionError

from ..fields import gradients
from .smagorinsky import _filter_width

WALE_COEFFICIENT = 0.325
"""Default WALE coefficient ``C_w`` (OpenFOAM's default)."""


def wale_operator(velocity_gradient: np.ndarray) -> np.ndarray:
    """Return ``(Sd:Sd)^(3/2) / ((S:S)^(5/2) + (Sd:Sd)^(5/4))`` (1/s) of each ``(3, 3)`` gradient.

    The operator is the same for a gradient and its transpose, so the index order of
    the gradient does not matter. Cells with a zero velocity gradient give zero.
    """
    gradient = np.asarray(velocity_gradient, dtype=np.float64)
    strain = 0.5 * (gradient + np.transpose(gradient, (0, 2, 1)))
    # g.g written out: a stacked ``gradient @ gradient`` makes one tiny BLAS call per cell
    square = np.empty_like(gradient)
    for i in range(3):
        for j in range(3):
            square[:, i, j] = (
                gradient[:, i, 0] * gradient[:, 0, j]
                + gradient[:, i, 1] * gradient[:, 1, j]
                + gradient[:, i, 2] * gradient[:, 2, j]
            )
    trace = np.einsum("fii->f", square)
    deviator = 0.5 * (square + np.transpose(square, (0, 2, 1)))
    deviator[:, 0, 0] -= trace / 3.0
    deviator[:, 1, 1] -= trace / 3.0
    deviator[:, 2, 2] -= trace / 3.0
    strain_contraction = np.sum(strain * strain, axis=(1, 2))
    deviator_contraction = np.sum(deviator * deviator, axis=(1, 2))
    numerator = deviator_contraction**1.5
    denominator = strain_contraction**2.5 + deviator_contraction**1.25
    out = np.zeros_like(numerator)
    np.divide(numerator, denominator, out=out, where=denominator > 0.0)
    return out


class WALEModel:
    """WALE LES eddy-viscosity model, ``nu_t = (C_w Delta)^2 OP_WALE``.

    Args:
        mesh_data: Mesh dictionary.
        geo_data: Geometry dictionary (needs ``cell_volume``).
        wale_coefficient: WALE coefficient ``C_w`` (default 0.325).
    """

    def __init__(
        self,
        mesh_data: dict[str, object],
        geo_data: dict[str, object],
        wale_coefficient: float = WALE_COEFFICIENT,
    ) -> None:
        """Bind the WALE model to FVM mesh geometry.

        Raises
        ------
        ValueError
            If ``wale_coefficient`` is non-finite or negative, or the mesh has an
            ``empty`` patch.
        """
        if not np.isfinite(wale_coefficient) or wale_coefficient < 0.0:
            raise ValueError("WALE coefficient wale_coefficient must be finite and non-negative")
        self.wale_coefficient = float(wale_coefficient)
        self.mesh_data = mesh_data
        self.geo_data = geo_data
        self.filter_width = _filter_width(mesh_data, geo_data)

    def get_filter_info(self) -> dict[str, object]:
        """Return the model coefficient and ``cubeRootVol`` filter statistics."""
        delta = self.filter_width
        return {
            "model": "wale",
            "wale_coefficient": self.wale_coefficient,
            "min_filter_width": float(np.min(delta)),
            "max_filter_width": float(np.max(delta)),
            "mean_filter_width": float(np.mean(delta)),
        }

    def compute_eddy_viscosity(
        self, velocity: np.ndarray, velocity_gradient: np.ndarray | None = None
    ) -> np.ndarray:
        """Compute the eddy viscosity of every cell, shape ``(n_cells,)``, in m^2/s.

        ``velocity_gradient`` is the gradient of ``velocity`` if the caller has it;
        ``None`` computes it here.
        """
        n_cells = int(self.mesh_data["n_cells"])
        if velocity_gradient is None:
            velocity_gradient = gradients.gradient(velocity, self.mesh_data, self.geo_data)
        velocity_gradient = np.asarray(velocity_gradient, dtype=np.float64)
        if velocity_gradient.shape[1:] != (3, 3) or velocity_gradient.shape[0] < n_cells:
            raise ValueError(
                f"Velocity gradient has shape {velocity_gradient.shape}; expected at least ({n_cells}, 3, 3)"
            )
        if not np.all(np.isfinite(velocity_gradient[:n_cells])):
            raise NonFiniteSolutionError("WALE velocity gradient contains non-finite values")
        eddy_viscosity = np.empty(n_cells, dtype=np.float64)
        chunk_size = 100_000
        for start in range(0, n_cells, chunk_size):
            stop = min(start + chunk_size, n_cells)
            width = self.wale_coefficient * self.filter_width[start:stop]
            eddy_viscosity[start:stop] = (
                width * width * wale_operator(velocity_gradient[start:stop])
            )
        if not np.all(np.isfinite(eddy_viscosity)) or np.any(eddy_viscosity < 0.0):
            raise FloatingPointError("WALE model produced invalid eddy viscosity")
        return eddy_viscosity
