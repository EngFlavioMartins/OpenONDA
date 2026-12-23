"""Resolution of the auxiliary mesh, in units of the particle core.

The mesh carries Gaussian particles of a larger width ``tau``; a local correction restores
the actual cores. These parameters set the resolution of that split. The error of the
omitted image rows and of the omitted part of the correction is bounded separately.
"""

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np


def _ratio(value: object, name: str) -> float:
    """Return ``value`` as a float after checking that it is a positive finite number."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a positive finite real number (got {value!r})")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite real number (got {value})")
    return value


@dataclass(frozen=True, slots=True)
class ResolvedGaussianMesh:
    """Lengths of the auxiliary mesh in m for one set of particle cores."""

    tau: float
    spacing: float
    correction_cutoff: float
    order: int


@dataclass(frozen=True, slots=True)
class GaussianMeshParameters:
    """Dimensionless parameters of the auxiliary mesh.

    They set the accuracy of the image field together: a larger ``spacing_over_tau``, a
    smaller ``correction_radius_over_tau`` or a lower ``order`` is cheaper and less accurate.

    Parameters
    ----------
    broadening_ratio : float, default=3.0
        Broadened Gaussian width ``tau`` divided by the largest particle core;
        at least 1, and at least the kernel's Gaussian partner width.
    spacing_over_tau : float, default=0.25
        Auxiliary mesh spacing divided by ``tau`` (four cells per ``tau``).
    correction_radius_over_tau : float, default=5.0
        Radius of the local core correction divided by ``tau``.
    order : {4, 6, 8, 10}, default=10
        Number of mesh nodes per direction of the interpolation.
    """

    broadening_ratio: float = 3.0
    spacing_over_tau: float = 0.25
    correction_radius_over_tau: float = 5.0
    order: int = 10

    def __post_init__(self) -> None:
        for name in ("broadening_ratio", "spacing_over_tau", "correction_radius_over_tau"):
            object.__setattr__(self, name, _ratio(getattr(self, name), name))
        if self.broadening_ratio < 1:
            raise ValueError(
                "broadening_ratio must be at least 1 to cover every source core "
                f"(got {self.broadening_ratio})"
            )
        if (
            isinstance(self.order, bool)
            or not isinstance(self.order, Integral)
            or self.order not in (4, 6, 8, 10)
        ):
            raise ValueError(f"order must be 4, 6, 8 or 10 (got {self.order!r})")
        object.__setattr__(self, "order", int(self.order))

    def resolve(self, source_core: np.ndarray) -> "ResolvedGaussianMesh":
        """Return the mesh lengths for these particle cores.

        The lengths follow the largest core, so they are resolved again when the cores
        change. At least one particle is required.
        """
        original = np.asarray(source_core)
        if original.ndim != 1 or not len(original) or original.dtype.kind not in "fiu":
            raise ValueError("a nonempty vector of positive finite source cores is required")
        core = np.asarray(original, dtype=np.float64)
        if not np.isfinite(core).all() or np.any(core <= 0):
            raise ValueError("a nonempty vector of positive finite source cores is required")
        largest = float(core.max())
        tau = largest * self.broadening_ratio
        spacing = tau * self.spacing_over_tau
        cutoff = tau * self.correction_radius_over_tau
        if not all(math.isfinite(value) and value > 0 for value in (tau, spacing, cutoff)):
            raise ValueError("resolved auxiliary lengths are not finite and positive")
        return ResolvedGaussianMesh(tau, spacing, cutoff, self.order)
