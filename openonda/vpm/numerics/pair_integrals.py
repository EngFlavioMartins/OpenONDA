"""Energy, enstrophy and helicity of a particle cloud, summed over all pairs of particles."""

from collections.abc import Callable

import taichi as ti

from .pair_sums import TaichiKernel

# Pairs closer than this distance in m add no helicity, whose term divides by its cube.
_MINIMUM_SEPARATION = 1e-12
# Value of the Gaussian blob at its center, times sigma^3.
_CENTER = 1.0 / (ti.math.pi**1.5)
# Taylor coefficients in (r / sigma)^2 of the pair tensors below r = 0.5 sigma, where the closed
# forms cancel.
_ENERGY_ISOTROPIC = (
    1.0 / 3.0,
    -2.0 / 15.0,
    3.0 / 70.0,
    -2.0 / 189.0,
    5.0 / 2376.0,
    -1.0 / 2860.0,
    7.0 / 140400.0,
    -4307.0 / 691891200.0,
)
_ENERGY_RADIAL = (
    1.0 / 15.0,
    -1.0 / 35.0,
    1.0 / 126.0,
    -1.0 / 594.0,
    1.0 / 3432.0,
    -1.0 / 23400.0,
    3769.0 / 691891200.0,
)
_LOSS_ISOTROPIC = (
    2.0 / 3.0,
    -4.0 / 5.0,
    3.0 / 7.0,
    -4.0 / 27.0,
    5.0 / 132.0,
    -1.0 / 130.0,
    7.0 / 5400.0,
    -1.0 / 5355.0,
)
_LOSS_RADIAL = (
    2.0 / 5.0,
    -2.0 / 7.0,
    1.0 / 9.0,
    -1.0 / 33.0,
    1.0 / 156.0,
    -1.0 / 900.0,
    1.0 / 6120.0,
)


@ti.func
def _series(x, coefficients: ti.template()):
    """Evaluate ``sum_k c_k x^k`` by Horner's rule."""
    value = coefficients[ti.static(len(coefficients) - 1)] * x
    for k in ti.static(range(len(coefficients) - 2, 0, -1)):
        value = x * (coefficients[k] + value)
    return coefficients[0] + value


@ti.func
def _energy_tensor(rho, sigma, green, vorticity):
    """Return a and b of the tensor ``a I + b r r`` of the energy of two Gaussian blobs.

    ``rho`` is their distance over the convolved width ``sigma`` in m, ``green`` and ``vorticity``
    the Green function in 1/m and the blob in 1/m^3 at this distance.
    """
    rho_sq = rho * rho
    isotropic = _CENTER / sigma * _series(rho_sq, _ENERGY_ISOTROPIC)
    radial = _CENTER / (sigma**3) * _series(rho_sq, _ENERGY_RADIAL)
    if rho >= 0.5:
        g, zeta = green * sigma, vorticity * sigma**3
        part = ((2.0 * rho_sq - 1.0) * g + 0.5 * zeta) / (4.0 * rho_sq)
        isotropic = (g - part) / sigma
        radial = (-g / rho_sq + 3.0 * part / rho_sq) / (sigma * sigma * sigma)
    return isotropic, radial


@ti.func
def _loss_tensor(rho, sigma, vorticity, enclosed):
    """Return a and b of the tensor of the viscous energy loss of two Gaussian blobs.

    ``enclosed`` is the fraction q of the strength inside their distance, over 4 pi.
    """
    rho_sq = rho * rho
    isotropic = _CENTER / (sigma**3) * _series(rho_sq, _LOSS_ISOTROPIC)
    radial = _CENTER / (sigma**5) * _series(rho_sq, _LOSS_RADIAL)
    if rho >= 0.5:
        zeta = vorticity * sigma**3
        isotropic = (zeta - enclosed / rho_sq / rho) / (sigma**3)
        radial = (-zeta + 3.0 * enclosed / (rho_sq * rho)) / (sigma**5 * rho_sq)
    return isotropic, radial


def create_pair_integrals(
    radial_functions: dict[str, Callable], *, gaussian: bool, dtype: object
) -> TaichiKernel:
    """Create the kernel that sums the flow integrals of a cloud over all pairs of particles.

    The integral of the product of two blobs is a blob of the convolved width
    ``sqrt(sigma_i^2 + sigma_j^2)``: exactly for Gaussian particles, approximately for others.

    Parameters
    ----------
    radial_functions : dict[str, callable]
        Device functions ``g_``, ``q_`` and ``zeta_`` of the particle kernel.
    gaussian : bool
        Use the exact tensors of Gaussian particles for the energy and its viscous loss. They leave
        out the part of the particle vorticity that has a divergence.
    dtype : taichi data type
        Precision of the sums.

    Returns
    -------
    callable
        ``kernel(position, vortex_strength, core_radius, particle_volume, effective_viscosity,
        count)``. It returns the kinetic energy in m^5/s^2, the helicity in m^4/s^2, the enstrophy
        and the test-filtered enstrophy in m^3/s^2 and the viscous energy rate in m^5/s^3.
    """
    g_, q_, zeta_ = (radial_functions[name] for name in ("g_", "q_", "zeta_"))
    vec5 = ti.types.vector(5, dtype)

    @ti.func
    def pair(separation, strength_i, strength_j, sigma, test_width, viscosity):
        distance = separation.norm()
        rho = distance / sigma
        vorticity = zeta_(rho) / sigma**3
        green = g_(rho) / sigma
        enclosed = q_(rho)
        aligned = strength_i.dot(strength_j)
        along = strength_i.dot(separation) * strength_j.dot(separation)
        energy = 0.5 * green * aligned
        loss = vorticity * aligned
        if ti.static(gaussian):
            isotropic, radial = _energy_tensor(rho, sigma, green, vorticity)
            energy = 0.5 * (isotropic * aligned + radial * along)
            isotropic, radial = _loss_tensor(rho, sigma, vorticity, enclosed)
            loss = isotropic * aligned + radial * along
        helicity = 0.0 * energy
        if distance > _MINIMUM_SEPARATION:
            triple = separation.dot(strength_i.cross(strength_j))
            helicity = enclosed * triple / distance**3
        sigma_test = ti.sqrt(sigma * sigma + test_width * test_width)
        filtered = zeta_(distance / sigma_test) / sigma_test**3
        return vec5(energy, helicity, vorticity * aligned, filtered * aligned, -viscosity * loss)

    @ti.kernel
    def pair_integrals(
        position: ti.template(),
        vortex_strength: ti.template(),
        core_radius: ti.template(),
        particle_volume: ti.template(),
        effective_viscosity: ti.template(),
        count: ti.i32,
    ) -> vec5:
        total = vec5(0.0)
        for i in range(count):
            partial = vec5(0.0)
            for j in range(count):
                # The test filter has twice the width of the subgrid filter, 2 V^(1/3)
                test_width = particle_volume[i] ** (1.0 / 3.0) + particle_volume[j] ** (1.0 / 3.0)
                partial += pair(
                    position[i] - position[j],
                    vortex_strength[i],
                    vortex_strength[j],
                    ti.sqrt(core_radius[i] ** 2 + core_radius[j] ** 2),
                    test_width,
                    0.5 * (effective_viscosity[i] + effective_viscosity[j]),
                )
            total += partial
        return total

    return pair_integrals


__all__ = ["create_pair_integrals"]
