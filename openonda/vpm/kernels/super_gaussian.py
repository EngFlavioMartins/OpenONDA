"""Super-Gaussian kernel: the corrected Gaussian of ``high_order_gaussian`` with wider cores.

A core sigma gives the density of a corrected Gaussian with core sqrt(2) sigma, so its
exponential is exp(-rho^2 / 2).
"""

from collections.abc import Callable
import math

import numpy as np
import taichi as ti

from .definition import KernelDefinition, SlabImageSplit
from .high_order_gaussian import (
    CORRECTED_GAUSSIAN_DEFECT,
    CORRECTED_GAUSSIAN_RESIDUAL_CUDA,
    corrected_gaussian_residual,
    create_high_order_gaussian_kernels,
)
from .high_order_gaussian import q_host as corrected_q_host

# The corrected Gaussian at width sqrt(2) sigma; its second moment still vanishes.
SECOND_MOMENT = 0.0
WIDTH_RATIO = math.sqrt(2.0)


def create_super_gaussian_kernels(dtype: object = ti.f32) -> dict[str, Callable]:
    """Return the Taichi functions of the kernel; see ``create_gaussian_kernels``."""
    corrected = create_high_order_gaussian_kernels(dtype)
    corrected_q, corrected_g, corrected_zeta = corrected["q_"], corrected["g_"], corrected["zeta_"]
    corrected_radial_factors = corrected["radial_factors_"]
    inverse_sqrt_two = 1.0 / WIDTH_RATIO

    @ti.func
    def zeta_(rho: ti.template()) -> ti.template():
        """Return the normalized vorticity density."""
        return ti.cast(corrected_zeta(rho * inverse_sqrt_two) * 0.5 * inverse_sqrt_two, dtype)

    @ti.func
    def q_(rho: ti.template()) -> ti.template():
        """Return the enclosed circulation factor, equal at equal r."""
        return ti.cast(corrected_q(rho * inverse_sqrt_two), dtype)

    @ti.func
    def radial_factors_(rho: ti.template(), sigma: ti.template(), with_gradient: ti.template()):
        """Return the velocity and gradient factors in m^-3 and m^-5."""
        factors = corrected_radial_factors(rho * inverse_sqrt_two, sigma, with_gradient)
        first = factors[0] * 0.5 * inverse_sqrt_two
        second = ti.cast(0.0, dtype)
        if ti.static(with_gradient):
            second = factors[1] * 0.25 * inverse_sqrt_two
        return ti.Vector([first, second])

    @ti.func
    def g_(rho: ti.template()) -> ti.template():
        """Return the energy factor, an inverse length in units of the core."""
        return ti.cast(corrected_g(rho * inverse_sqrt_two) * inverse_sqrt_two, dtype)

    @ti.func
    def diffusivity_constant_():
        """Return the core growth rate d(sigma^2)/dt divided by the viscosity."""
        return ti.cast(2.0, dtype)

    return {
        "q_": q_,
        "zeta_": zeta_,
        "radial_factors_": radial_factors_,
        "g_": g_,
        "diffusivity_constant_": diffusivity_constant_,
    }


def q_host(rho: np.ndarray | float) -> np.ndarray:
    """Return the enclosed circulation factor in float64."""
    return corrected_q_host(np.asarray(rho, dtype=np.float64) / WIDTH_RATIO)


def zeta_host(rho: np.ndarray | float) -> np.ndarray:
    """Return the normalized vorticity density in float64."""
    rho = np.asarray(rho, dtype=np.float64)
    return (
        math.sqrt(2.0 / math.pi)
        * (2.5 - rho * rho / 2.0)
        * np.exp(-rho * rho / 2.0)
        / (4.0 * math.pi)
    )


DEFINITION = KernelDefinition(
    name="super_gaussian",
    q=q_host,
    zeta=zeta_host,
    device_factory=create_super_gaussian_kernels,
    second_moment=SECOND_MOMENT,
    # A super-Gaussian of core sigma is the corrected Gaussian of core
    # sqrt(2) sigma, so it shares that residual in the partner width.
    slab_split=SlabImageSplit(
        partner_ratio=WIDTH_RATIO,
        residual=corrected_gaussian_residual,
        residual_cuda=CORRECTED_GAUSSIAN_RESIDUAL_CUDA,
        defect_envelope=CORRECTED_GAUSSIAN_DEFECT,
    ),
)
