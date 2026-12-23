"""Gaussian kernel, with vorticity density zeta(rho) = exp(-rho^2) / pi^(3/2)."""

from collections.abc import Callable
import math

import numpy as np
from scipy.special import erf
import taichi as ti

from openonda.core._numba import cacheable_njit as njit

from .definition import KernelDefinition, SlabImageSplit

# Second moment m2 = int |x|^2 zeta d^3x of exp(-|x|^2)/pi^1.5.
SECOND_MOMENT = 1.5

# Below this radius q is a series, because the two terms of its closed form cancel. The
# number of terms depends on the precision.
GAUSSIAN_Q_SERIES_CROSSOVER = 1.0

# Integrating q'(rho) = rho**2 exp(-rho**2) / pi**1.5 gives these
# coefficients. See DLMF 7.6.1, https://dlmf.nist.gov/7.6.E1.
GAUSSIAN_Q_SERIES_COEFFICIENTS = tuple(
    (-1.0) ** n / (math.factorial(n) * (2 * n + 3)) for n in range(18)
)
_ERF_SERIES_COEFFICIENTS = tuple((-1.0) ** n / (math.factorial(n) * (2 * n + 1)) for n in range(18))

# Cephes erfc rational approximation, used only for 1 <= rho < 6.
# Coefficients from SciPy 1.14.1 special/cephes/ndtr.h (P and Q).
# Copyright 1984, 1987, 1988, 1992 Stephen L. Moshier; SciPy developers.
# Attribution and redistribution terms: THIRD_PARTY_NOTICES.md.
_ERFC_NUMERATOR = (
    2.46196981473530512524e-10,
    5.64189564831068821977e-1,
    7.46321056442269912687,
    4.86371970985681366614e1,
    1.96520832956077098242e2,
    5.26445194995477358631e2,
    9.34528527171957607540e2,
    1.02755188689515710272e3,
    5.57535335369399327526e2,
)
_ERFC_DENOMINATOR = (
    1.0,
    1.32281951154744992508e1,
    8.67072140885989742329e1,
    3.54937778887819891062e2,
    9.75708501743205489753e2,
    1.82390916687909736289e3,
    2.24633760818710981792e3,
    1.65666309194161350182e3,
    5.57535340817727675546e2,
)


def create_gaussian_kernels(dtype: object = ti.f32) -> dict[str, Callable]:
    """Return the Taichi functions of the kernel.

    Parameters
    ----------
    dtype : Taichi data type, default=ti.f32
        ``ti.f32`` or ``ti.f64``.

    Returns
    -------
    dict[str, Callable]
        Functions of ``rho = r / sigma``: ``q_``, the enclosed circulation factor with the
        1/(4 pi) of Biot-Savart; ``zeta_``, the normalized vorticity density; ``g_``, the
        energy factor, with -g' = q / rho^2; ``radial_factors_``, the factors q / r^3 in
        m^-3 and (3 q - rho^3 zeta) / r^5 in m^-5 of velocity and gradient, finite at the
        centre. ``diffusivity_constant_`` is d(sigma^2)/dt divided by the viscosity. Kernels
        for the treecode add the first two derivatives of ``zeta_``.
    """
    ONE_OVER_PI_15 = math.pi**-1.5
    TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)
    ONE_OVER_FOUR_PI = 1.0 / (4.0 * math.pi)
    # At rho <= 1 the first omitted terms are below the selected precision:
    # q: < 1.8e-10 (f32), < 7.3e-19 (f64), before rounding.
    series_terms = 11 if dtype == ti.f32 else 18

    @ti.func
    def err_func(x):
        """Return erf(x) to the selected precision."""
        radius = ti.abs(x)
        result = ti.cast(1.0, dtype)
        if radius < 1.0:
            polynomial = ti.cast(_ERF_SERIES_COEFFICIENTS[series_terms - 1], dtype)
            for n in ti.static(range(series_terms - 2, -1, -1)):
                polynomial = polynomial * radius * radius + _ERF_SERIES_COEFFICIENTS[n]
            result = TWO_OVER_SQRT_PI * radius * polynomial
        elif radius < 6.0:
            numerator = ti.cast(_ERFC_NUMERATOR[0], dtype)
            denominator = ti.cast(_ERFC_DENOMINATOR[0], dtype)
            for n in ti.static(range(1, len(_ERFC_NUMERATOR))):
                numerator = numerator * radius + _ERFC_NUMERATOR[n]
                denominator = denominator * radius + _ERFC_DENOMINATOR[n]
            result = 1.0 - ti.exp(-radius * radius) * numerator / denominator
        # erfc(6) < 2.2e-17: erf rounds to one in both supported precisions.
        if x < 0:
            result = -result
        return result

    @ti.func
    def zeta_(rho: ti.template()) -> ti.template():
        """Return the normalized vorticity density."""
        return ti.cast(ONE_OVER_PI_15 * ti.exp(-rho * rho), dtype)

    @ti.func
    def zeta_prime_(rho: ti.template()) -> ti.template():
        """Return the first derivative of the vorticity density."""
        return -2.0 * rho * zeta_(rho)

    @ti.func
    def zeta_double_prime_(rho: ti.template()) -> ti.template():
        """Return the second derivative of the vorticity density."""
        d2 = rho * rho
        return (4.0 * d2 - 2.0) * zeta_(rho)

    @ti.func
    def q_(rho: ti.template()) -> ti.template():
        """Return q = [erf(rho) - 2 rho exp(-rho^2) / sqrt(pi)] / (4 pi)."""
        # Near the centre two terms of order rho leave a difference of order rho^3, so the
        # integrated series of the density is used there.
        result = ti.cast(0.0, dtype)
        if rho < GAUSSIAN_Q_SERIES_CROSSOVER:
            d2 = rho * rho
            polynomial = ti.cast(GAUSSIAN_Q_SERIES_COEFFICIENTS[series_terms - 1], dtype)
            for n in ti.static(range(series_terms - 2, -1, -1)):
                polynomial = polynomial * d2 + GAUSSIAN_Q_SERIES_COEFFICIENTS[n]
            result = ONE_OVER_PI_15 * rho * d2 * polynomial
        else:
            erf_term = err_func(rho)
            exp_term = TWO_OVER_SQRT_PI * rho * ti.exp(-rho * rho)
            result = (erf_term - exp_term) * ONE_OVER_FOUR_PI
        return ti.cast(result, dtype)

    @ti.func
    def radial_factors_(rho: ti.template(), sigma: ti.template(), with_gradient: ti.template()):
        """Return the velocity and gradient factors in m^-3 and m^-5.

        The second is zero without ``with_gradient``. Near the centre the series avoids
        dividing by r^5, which single precision cannot represent.
        """
        first = ti.cast(0.0, dtype)
        second = ti.cast(0.0, dtype)
        if rho < 1.0:
            d2 = rho * rho
            polynomial = ti.cast(GAUSSIAN_Q_SERIES_COEFFICIENTS[series_terms - 1], dtype)
            for n in ti.static(range(series_terms - 2, -1, -1)):
                polynomial = polynomial * d2 + GAUSSIAN_Q_SERIES_COEFFICIENTS[n]
            first = ONE_OVER_PI_15 * polynomial / (sigma * sigma * sigma)
            if ti.static(with_gradient):
                derivative = ti.cast(
                    -2.0 * (series_terms - 1) * GAUSSIAN_Q_SERIES_COEFFICIENTS[series_terms - 1],
                    dtype,
                )
                for n in ti.static(range(series_terms - 2, 0, -1)):
                    derivative = derivative * d2 - 2.0 * n * GAUSSIAN_Q_SERIES_COEFFICIENTS[n]
                second = ONE_OVER_PI_15 * derivative / (sigma**5)
        else:
            q_value = q_(rho)
            first = q_value / (sigma**3 * rho**3)
            if ti.static(with_gradient):
                second = (3.0 * q_value / rho**5 - zeta_(rho) / rho**2) / sigma**5
        return ti.Vector([first, second])

    @ti.func
    def g_(rho: ti.template()) -> ti.template():
        """Return the energy factor erf(rho) / (4 pi rho)."""
        result = ti.cast(0.0, dtype)
        if rho < 1e-4:
            result = ONE_OVER_PI_15 * (0.5 - rho * rho / 6.0)
        else:
            safe_rho = ti.max(rho, 1e-12)
            result = err_func(rho) / safe_rho * ONE_OVER_FOUR_PI
        return ti.cast(result, dtype)

    @ti.func
    def diffusivity_constant_():
        """Return the core growth rate d(sigma^2)/dt divided by the viscosity."""
        return ti.cast(4.0, dtype)

    return {
        "q_": q_,
        "zeta_": zeta_,
        "zeta_prime_": zeta_prime_,
        "zeta_double_prime_": zeta_double_prime_,
        "radial_factors_": radial_factors_,
        "g_": g_,
        "diffusivity_constant_": diffusivity_constant_,
    }


def q_host(rho: np.ndarray | float) -> np.ndarray:
    """Return the enclosed circulation factor in float64."""
    rho = np.asarray(rho, dtype=np.float64)
    result = (erf(rho) - 2.0 / math.sqrt(math.pi) * rho * np.exp(-rho * rho)) / (4.0 * math.pi)
    small = rho < GAUSSIAN_Q_SERIES_CROSSOVER
    d2 = rho * rho
    series = (
        math.pi**-1.5
        * rho
        * d2
        * np.polynomial.polynomial.polyval(d2, GAUSSIAN_Q_SERIES_COEFFICIENTS)
    )
    return np.where(small, series, result)


def zeta_host(rho: np.ndarray | float) -> np.ndarray:
    """Return the normalized vorticity density in float64."""
    rho = np.asarray(rho, dtype=np.float64)
    return np.exp(-rho * rho) / math.pi**1.5


@njit(cache=True)
def radial_factors_host(radius: float, width: float) -> tuple[float, float]:
    """Return the velocity and gradient factors in m^-3 and m^-5, in float64.

    The branches are those of the Taichi function ``radial_factors_``.
    """
    rho = radius / width
    pi15 = math.pi**-1.5
    if rho < 1.0:
        # a s^3 = pi^-1.5 sum c_n rho^2n and b s^5 = -pi^-1.5 sum 2n c_n rho^(2n-2)
        d2 = rho * rho
        first = 0.0
        second = 0.0
        for n in range(len(GAUSSIAN_Q_SERIES_COEFFICIENTS) - 1, -1, -1):
            first = first * d2 + GAUSSIAN_Q_SERIES_COEFFICIENTS[n]
            if n > 0:
                second = second * d2 - 2.0 * n * GAUSSIAN_Q_SERIES_COEFFICIENTS[n]
        return pi15 * first / width**3, pi15 * second / width**5
    e = math.exp(-rho * rho)
    q = (math.erf(rho) - 2.0 / math.sqrt(math.pi) * rho * e) / (4.0 * math.pi)
    r3 = radius * radius * radius
    return q / r3, (3.0 * q - rho**3 * pi15 * e) / (r3 * radius * radius)


DEFINITION = KernelDefinition(
    name="gaussian",
    q=q_host,
    zeta=zeta_host,
    device_factory=create_gaussian_kernels,
    second_moment=SECOND_MOMENT,
    # The slab image mesh is itself Gaussian, so there is no residual.
    slab_split=SlabImageSplit(),
    supports_treecode=True,
)
