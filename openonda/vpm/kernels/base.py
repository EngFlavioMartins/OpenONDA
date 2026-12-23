"""Host and device functions of the particle kernel that the induction backends share."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from .definition import ArrayFunction
from .registry import kernel_definition


@dataclass(frozen=True, slots=True)
class RadialVortexKernel:
    """Regularized Biot-Savart kernel with a radial core, evaluated in NumPy.

    The kernel is a function of ``rho = r / sigma``. Two particles interact with their mean
    core ``(sigma_target + sigma_source) / 2``; a target without a core uses that of the
    source.

    Attributes
    ----------
    name : str
        Registered name of the kernel.
    q_function : callable
        Enclosed circulation factor ``q(rho)``, with the ``1 / (4 pi)`` of Biot-Savart.
    zeta_function : callable
        Normalized vorticity density ``zeta(rho)``, with ``dq/drho = rho^2 zeta``.
    q_infinity : float
        Limit of ``q`` far from the core, ``1 / (4 pi)``.
    """

    name: str
    q_function: ArrayFunction
    zeta_function: ArrayFunction
    q_infinity: float = 1.0 / (4.0 * math.pi)

    def q(self, rho: np.ndarray | float) -> np.ndarray:
        """Return the enclosed circulation factor at ``rho = r / sigma``."""
        return self.q_function(np.asarray(rho, dtype=np.float64))

    def zeta(self, rho: np.ndarray | float) -> np.ndarray:
        """Return the normalized vorticity density at ``rho = r / sigma``."""
        return self.zeta_function(np.asarray(rho, dtype=np.float64))

    def velocity_pair(
        self,
        displacement: np.ndarray,
        source_strength: np.ndarray,
        target_core: np.ndarray | float,
        source_core: np.ndarray | float,
    ) -> np.ndarray:
        """Return the velocity ``q(r / sigma) Gamma x r / r^3`` that sources induce.

        Parameters
        ----------
        displacement : numpy.ndarray
            Target minus source position, shape ``(..., 3)``, in m.
        source_strength : numpy.ndarray
            Vortex strength of the sources, shape ``(..., 3)``, in m^3/s.
        target_core, source_core : float or numpy.ndarray
            Core radii in m, broadcastable to the displacements; the pair uses their mean.

        Returns
        -------
        numpy.ndarray
            Velocity of every pair, shape ``(..., 3)``, in m/s; zero for coincident points.
        """
        displacement = np.asarray(displacement, dtype=np.float64)
        source_strength = np.asarray(source_strength, dtype=np.float64)
        radius = np.linalg.norm(displacement, axis=-1)
        core = 0.5 * (np.asarray(target_core) + np.asarray(source_core))
        safe_radius = np.where(radius > 0.0, radius, 1.0)
        rho = np.divide(radius, core, out=np.zeros_like(radius), where=core > 0.0)
        scale = np.divide(
            self.q(rho), safe_radius**3, out=np.zeros_like(radius), where=radius > 0.0
        )
        return scale[..., None] * np.cross(source_strength, displacement)

    def dimensionless_tail_cutoffs(
        self, velocity_relative_tolerance: float, gradient_relative_tolerance: float
    ) -> tuple[float, float]:
        """Return the radii, in cores, beyond which the core can be neglected.

        Parameters
        ----------
        velocity_relative_tolerance, gradient_relative_tolerance : float
            Accepted deviation of the velocity and gradient factors from those of a
            singular vortex, relative to the latter, in ``(0, 1)``.

        Returns
        -------
        tuple[float, float]
            ``r / sigma`` for the velocity and for the gradient.

        Raises
        ------
        ValueError
            If a tolerance is not between zero and one.
        """
        return (
            _tail_cutoff(self, float(velocity_relative_tolerance), gradient=False),
            _tail_cutoff(self, float(gradient_relative_tolerance), gradient=True),
        )


@lru_cache(maxsize=128)
def _tail_cutoff(kernel: RadialVortexKernel, tolerance: float, *, gradient: bool) -> float:
    """Return the radius in cores where the relative deviation falls to ``tolerance``."""
    if not 0.0 < tolerance < 1.0:
        raise ValueError(f"tail tolerance must lie in (0, 1) (got {tolerance})")

    def deviation(rho: float) -> float:
        if gradient:
            factor = 3.0 * kernel.q(rho) - kernel.zeta(rho) * rho**3
            limit = 3.0 * kernel.q_infinity
        else:
            factor, limit = kernel.q(rho), kernel.q_infinity
        return float(np.abs(limit - factor)) / limit

    low, high = 0.0, 1.0
    while deviation(high) > tolerance and high < 1.0e6:
        high *= 2.0
    for _ in range(64):
        middle = 0.5 * (low + high)
        if deviation(middle) > tolerance:
            low = middle
        else:
            high = middle
    return high


def make_vortex_kernel(name: str) -> RadialVortexKernel:
    """Return the NumPy functions of a registered kernel; upper and lower case are equal."""
    definition = kernel_definition(name)
    return RadialVortexKernel(definition.name, definition.q, definition.zeta)


def make_device_vortex_kernels(name: str, dtype: object) -> dict[str, Callable]:
    """Return the Taichi functions of a registered kernel in precision ``dtype``."""
    return kernel_definition(name).device_factory(dtype)


__all__ = ["RadialVortexKernel", "make_device_vortex_kernels", "make_vortex_kernel"]
