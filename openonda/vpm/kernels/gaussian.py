"""
Factory for the Gaussian vortex-blob regularization kernel set.
"""

from collections.abc import Callable
import math

import numpy as np
from scipy.special import erf
import taichi as ti

from openonda.core._numba import cacheable_njit as njit

from .definition import KernelDefinition, SlabImageSplit

# Second moment m2 = int |x|^2 zeta d^3x of exp(-|x|^2)/pi^1.5.
SECOND_MOMENT = 1.5

# Gaussian q uses its integrated series below this radius to avoid
# small-radius cancellation. Host, direct/FMM and LBVH share the coefficients
# below; the number of terms depends on precision.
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
    """Create Gaussian kernel functions with specified precision.

    Convention: exp(-r^2 / sigma^2)
    Normalization: 1 / (pi^1.5 * sigma^3)

    Parameters
    ----------
    dtype
        Taichi data type (ti.f32 or ti.f64)

    Returns
    -------
    dict[str, Callable]
        Dictionary containing q, density, energy and diffusion functions, plus ``radial_factors_``
        for finite velocity/Jacobian coefficients.
    """

    ONE_OVER_PI_15 = math.pi**-1.5
    TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)
    ONE_OVER_FOUR_PI = 1.0 / (4.0 * math.pi)
    # At rho <= 1 the first omitted terms are below the selected precision:
    # q: < 1.8e-10 (f32), < 7.3e-19 (f64), before rounding.
    series_terms = 11 if dtype == ti.f32 else 18

    @ti.func
    def err_func(x):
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
    def zeta_(density: ti.template()) -> ti.template():
        # Gaussian distribution zeta = (1/pi^1.5) * exp(-density^2)
        return ti.cast(ONE_OVER_PI_15 * ti.exp(-density * density), dtype)

    @ti.func
    def zeta_prime_(density: ti.template()) -> ti.template():
        return -2.0 * density * zeta_(density)

    @ti.func
    def zeta_double_prime_(density: ti.template()) -> ti.template():
        d2 = density * density
        return (4.0 * d2 - 2.0) * zeta_(density)

    @ti.func
    def q_(density: ti.template()) -> ti.template():
        # Enclosed-circulation fraction of the Gaussian blob, with the 1/4pi of
        # the Biot-Savart law folded in:
        #     q(r) = [erf(r) - (2/sqrt(pi)) r exp(-r^2)] / (4 pi)
        #
        # Avoid the cancellation of two O(r) terms to obtain an O(r^3)
        # difference. The integrated Gaussian series and accurate erf agree
        # to the selected precision at the crossover. LBVH uses this factory.
        res = ti.cast(0.0, dtype)
        if density < GAUSSIAN_Q_SERIES_CROSSOVER:
            d2 = density * density
            polynomial = ti.cast(GAUSSIAN_Q_SERIES_COEFFICIENTS[series_terms - 1], dtype)
            for n in ti.static(range(series_terms - 2, -1, -1)):
                polynomial = polynomial * d2 + GAUSSIAN_Q_SERIES_COEFFICIENTS[n]
            res = ONE_OVER_PI_15 * density * d2 * polynomial
        else:
            erf_term = err_func(density)
            exp_term = TWO_OVER_SQRT_PI * density * ti.exp(-density * density)
            res = (erf_term - exp_term) * ONE_OVER_FOUR_PI
        return ti.cast(res, dtype)

    @ti.func
    def radial_factors_(density: ti.template(), sigma: ti.template(), with_gradient: ti.template()):
        """Return Gaussian ``q/r^3`` [m^-3] and ``3q/r^5-zeta/(sigma^3r^2)`` [m^-5].

        ``density=r/sigma`` is dimensionless. The integrated-density series
        evaluates both finite core limits without an f32 inverse fifth power.
        The second entry is zero for velocity-only calls.
        """
        first = ti.cast(0.0, dtype)
        second = ti.cast(0.0, dtype)
        if density < 1.0:
            d2 = density * density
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
            q_value = q_(density)
            first = q_value / (sigma**3 * density**3)
            if ti.static(with_gradient):
                second = (3.0 * q_value / density**5 - zeta_(density) / density**2) / sigma**5
        return ti.Vector([first, second])

    @ti.func
    def g_(density: ti.template()) -> ti.template():
        # Energy kernel g = int _density^inf q(s)/s^2 ds
        #                 = erf(density)/(4*pi*density).
        # The explicit origin limit is the finite vortex-blob self energy.
        res = ti.cast(0.0, dtype)
        if density < 1e-4:
            res = ONE_OVER_PI_15 * (0.5 - density * density / 6.0)
        else:
            safe_density = ti.max(density, 1e-12)
            res = err_func(density) / safe_density * ONE_OVER_FOUR_PI
        return ti.cast(res, dtype)

    @ti.func
    def diffusivity_constant_():
        # d(sigma^2)/dt = 4.0 * kinematic_viscosity for exp(-r^2/sigma^2)
        return ti.cast(4.0, dtype)

    @ti.func
    def angular_impulse_correction_constant_():
        """Second moment m2 = int |q|^2 zeta(|q|) d^3q of the regularization kernel.

        Used in: A = (1/3) Sigma x x (x x Gamma) - (2/9) m2 sigma^2 Gamma, which follows from
        int x x (x x omega) dV = d x (d x Gamma) - (2/3) m2 sigma^2 Gamma for a blob at d.
        """
        return ti.cast(SECOND_MOMENT, dtype)

    return {
        "q_": q_,
        "zeta_": zeta_,
        "zeta_prime_": zeta_prime_,
        "zeta_double_prime_": zeta_double_prime_,
        "radial_factors_": radial_factors_,
        "g_": g_,
        "diffusivity_constant_": diffusivity_constant_,
        "angular_impulse_correction_constant_": angular_impulse_correction_constant_,
    }


def q_host(rho: np.ndarray | float) -> np.ndarray:
    """Enclosed circulation factor in float64, with the 1/(4 pi) included."""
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
    """Normalized radial vorticity density exp(-rho^2)/pi^1.5 in float64."""
    rho = np.asarray(rho, dtype=np.float64)
    return np.exp(-rho * rho) / math.pi**1.5


@njit(cache=True)
def radial_factors_host(radius: float, width: float) -> tuple[float, float]:
    """Float64 Gaussian factors q/r^3 [m^-3] and (3q - rho^3 zeta)/r^5 [m^-5].

    The same branches as the Taichi ``radial_factors_``: the integrated
    density series below rho = 1 keeps both finite core limits exact.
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
