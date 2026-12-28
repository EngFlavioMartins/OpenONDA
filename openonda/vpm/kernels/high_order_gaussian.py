"""High-order Gaussian kernel: a Gaussian with a polynomial that cancels its second moment.

The vorticity density is zeta(rho) = (5/2 - rho^2) exp(-rho^2) / pi^(3/2), the fourth-order
kernel of Beale & Majda (1985). It is negative beyond rho = 1.58, and the velocity near the
core exceeds that of the Gaussian.
"""

from collections.abc import Callable
import math

import numpy as np
import taichi as ti

from openonda.core._numba import cacheable_njit as njit

from .definition import GaussianDefectEnvelope, KernelDefinition, SlabImageSplit
from .gaussian import create_gaussian_kernels
from .gaussian import q_host as gaussian_q_host

# The (2.5 - rho^2) correction cancels the second moment of the Gaussian.
SECOND_MOMENT = 0.0
# Weight of rho^3 exp(-rho^2) by which q exceeds the Gaussian q.
CORRECTION_SCALE = 0.5 * math.pi**-1.5


def create_high_order_gaussian_kernels(dtype: object = ti.f32) -> dict[str, Callable]:
    """Return the Taichi functions of the kernel; see ``create_gaussian_kernels``."""
    gaussian = create_gaussian_kernels(dtype)
    gaussian_q, gaussian_g, gaussian_zeta = gaussian["q_"], gaussian["g_"], gaussian["zeta_"]
    gaussian_radial_factors = gaussian["radial_factors_"]
    coefficient = CORRECTION_SCALE

    @ti.func
    def zeta_(rho: ti.template()) -> ti.template():
        """Return the normalized vorticity density."""
        return ti.cast((2.5 - rho * rho) * gaussian_zeta(rho), dtype)

    @ti.func
    def q_(rho: ti.template()) -> ti.template():
        """Return the enclosed circulation factor, without cancellation near the centre."""
        rho_squared = rho * rho
        return ti.cast(
            gaussian_q(rho) + coefficient * rho * rho_squared * ti.exp(-rho_squared), dtype
        )

    @ti.func
    def radial_factors_(rho: ti.template(), sigma: ti.template(), with_gradient: ti.template()):
        """Return the velocity and gradient factors in m^-3 and m^-5."""
        factors = gaussian_radial_factors(rho, sigma, with_gradient)
        correction = coefficient * ti.exp(-rho * rho)
        first = factors[0] + correction / sigma**3
        second = ti.cast(0.0, dtype)
        if ti.static(with_gradient):
            second = factors[1] + 2.0 * correction / sigma**5
        return ti.Vector([first, second])

    @ti.func
    def g_(rho: ti.template()) -> ti.template():
        """Return the energy factor g, with -g' = q / rho^2 and g = 0 at infinity."""
        return ti.cast(gaussian_g(rho) + 0.5 * coefficient * ti.exp(-rho * rho), dtype)

    @ti.func
    def diffusivity_constant_():
        """Return the core growth rate d(sigma^2)/dt divided by the viscosity."""
        return ti.cast(4.0, dtype)

    return {
        "q_": q_,
        "zeta_": zeta_,
        "radial_factors_": radial_factors_,
        "g_": g_,
        "diffusivity_constant_": diffusivity_constant_,
    }


def q_host(rho: np.ndarray | float) -> np.ndarray:
    """Return the enclosed circulation factor in float64."""
    rho = np.asarray(rho, dtype=np.float64)
    return gaussian_q_host(rho) + CORRECTION_SCALE * rho**3 * np.exp(-rho * rho)


def zeta_host(rho: np.ndarray | float) -> np.ndarray:
    """Return the normalized vorticity density in float64."""
    rho = np.asarray(rho, dtype=np.float64)
    return (2.5 - rho * rho) * np.exp(-rho * rho) / math.pi**1.5


@njit(cache=True)
def corrected_gaussian_residual(radius: float, width: float) -> tuple[float, float]:
    """Return the radial factors of this kernel minus those of a Gaussian of equal width.

    q - q_G = c rho^3 exp(-rho^2) gives a = c exp(-rho^2)/s^3 and
    b = 2 c exp(-rho^2)/s^5, with c = 1/(2 pi^1.5).
    """
    e = math.exp(-((radius / width) ** 2))
    return CORRECTION_SCALE * e / width**3, 2.0 * CORRECTION_SCALE * e / width**5


CORRECTED_GAUSSIAN_RESIDUAL_CUDA = r"""
__device__ inline void residual(Real r, Real s, Real &a, Real &b) {
    const Real scale = (Real)0.0897935610625832808445;
    Real inverse = 1 / s, rho = r * inverse;
    Real e = rr_exp(-rho * rho) * scale * inverse * inverse * inverse;
    a = e;
    b = 2 * e * inverse * inverse;
}
"""

# With x = r/s, T = T_G - c x^3 exp(-x^2) and erfc(x) <= exp(-x^2)/(sqrt(pi) x):
#   |T| <= pi^-1.5 exp(-x^2) (1/(4x) + x/2 + x^3/2),
# and for x^2 >= 2.5, |3T + x^3 zeta| <= 3|T| + pi^-1.5 exp(-x^2) x^5.
CORRECTED_GAUSSIAN_DEFECT = GaussianDefectEnvelope(
    velocity=((-1, 0.25), (1, 0.5), (3, 0.5)),
    gradient=((-1, 0.75), (1, 1.5), (3, 1.5), (5, 1.0)),
    minimum_ratio=3.0,
)

DEFINITION = KernelDefinition(
    name="high_order_gaussian",
    q=q_host,
    zeta=zeta_host,
    device_factory=create_high_order_gaussian_kernels,
    second_moment=SECOND_MOMENT,
    slab_split=SlabImageSplit(
        partner_ratio=1.0,
        residual=corrected_gaussian_residual,
        residual_cuda=CORRECTED_GAUSSIAN_RESIDUAL_CUDA,
        defect_envelope=CORRECTED_GAUSSIAN_DEFECT,
    ),
)
