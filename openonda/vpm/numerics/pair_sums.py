"""Sums over all pairs of a target and a particle, as Taichi kernels."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import taichi as ti

from ..config.constants import DEFAULT_CUTOFF_RADIUS_FACTOR
from .tensors import skew

# A compiled Taichi kernel; its arguments are Taichi fields and scalars.
TaichiKernel = Callable[..., Any]


@dataclass(frozen=True)
class PairSums:
    """Kernels that sum the field of every particle at the particles or at other points.

    The core radius of a pair of particles is the mean of the two. At other points it is that
    of the source particle.

    Attributes
    ----------
    velocity, vorticity, velocity_gradient : callable
        Fields at the particles: m/s, 1/s and ``du_i/dx_j`` in 1/s.
    velocity_and_stretching_rate : callable
        Velocity in m/s and rate of the vortex strength in m^3/s^2 from one pass.
    target_velocity, target_vorticity, target_velocity_gradient : callable
        The same fields at arbitrary points.
    """

    velocity: TaichiKernel
    vorticity: TaichiKernel
    velocity_gradient: TaichiKernel
    velocity_and_stretching_rate: TaichiKernel
    target_velocity: TaichiKernel
    target_vorticity: TaichiKernel
    target_velocity_gradient: TaichiKernel


@ti.func
def _stretching_rate(strength_i, strength_j, separation, factors, mode):
    """Contract the velocity gradient of particle ``j`` with the strength of ``i``, in m^3/s^2.

    ``mode`` selects the direct (0), transposed (1) or mixed (2) formulation.
    """
    along = strength_i.dot(separation)
    moment = separation.cross(strength_j)
    triple = strength_i.dot(moment)
    rate = 0.5 * factors[1] * (along * moment + triple * separation)
    if mode == 0:
        rate = -factors[0] * strength_i.cross(strength_j) + factors[1] * along * moment
    elif mode == 1:
        rate = factors[0] * strength_i.cross(strength_j) + factors[1] * triple * separation
    return rate


def create_pair_sums(radial_functions: dict[str, Callable]) -> PairSums:
    """Create the pair sums of one particle kernel.

    Parameters
    ----------
    radial_functions : dict[str, callable]
        Device functions of the particle kernel: ``radial_factors_(r / sigma, sigma, gradient)``
        returns the two factors of the velocity and of its gradient, ``zeta_(r / sigma)`` the
        vorticity shape.
    """
    radial_factors_ = radial_functions["radial_factors_"]
    zeta_ = radial_functions["zeta_"]

    @ti.func
    def pair_velocity(separation, strength, core_radius):
        """Return the velocity of one particle with the sign reversed."""
        distance = ti.sqrt(separation.dot(separation))
        factors = radial_factors_(distance / core_radius, core_radius, False)
        return factors[0] * separation.cross(strength)

    @ti.func
    def pair_gradient(separation, strength, core_radius):
        distance = ti.sqrt(separation.dot(separation))
        factors = radial_factors_(distance / core_radius, core_radius, True)
        moment = separation.cross(strength)
        return factors[0] * skew(strength) + factors[1] * moment.outer_product(separation)

    @ti.kernel
    def velocity(
        position: ti.template(),
        vortex_strength: ti.template(),
        core_radius: ti.template(),
        velocity_out: ti.template(),
        background_velocity: ti.template(),
        count: ti.i32,
    ):
        background = background_velocity[None]
        for i in range(count):
            position_i, radius_i = position[i], core_radius[i]
            total = position_i * 0.0
            for j in range(count):
                total += pair_velocity(
                    position_i - position[j], vortex_strength[j], 0.5 * (radius_i + core_radius[j])
                )
            velocity_out[i] = -total + background

    @ti.kernel
    def vorticity(
        position: ti.template(),
        vortex_strength: ti.template(),
        core_radius: ti.template(),
        vorticity_out: ti.template(),
        count: ti.i32,
    ):
        for i in range(count):
            position_i, radius_i = position[i], core_radius[i]
            total = position_i * 0.0
            for j in range(count):
                separation = position_i - position[j]
                sigma = 0.5 * (radius_i + core_radius[j])
                ratio = ti.sqrt(separation.dot(separation)) / sigma
                # The particle itself contributes: its vorticity is finite at the center.
                if ratio < DEFAULT_CUTOFF_RADIUS_FACTOR:
                    total += zeta_(ratio) / (sigma * sigma * sigma) * vortex_strength[j]
            vorticity_out[i] = total

    @ti.kernel
    def velocity_gradient(
        position: ti.template(),
        vortex_strength: ti.template(),
        core_radius: ti.template(),
        gradient_out: ti.template(),
        count: ti.i32,
    ):
        for i in range(count):
            position_i, radius_i = position[i], core_radius[i]
            total = position_i.outer_product(position_i) * 0.0
            for j in range(count):
                total += pair_gradient(
                    position_i - position[j], vortex_strength[j], 0.5 * (radius_i + core_radius[j])
                )
            gradient_out[i] = total

    @ti.kernel
    def velocity_and_stretching_rate(
        position: ti.template(),
        vortex_strength: ti.template(),
        core_radius: ti.template(),
        velocity_out: ti.template(),
        strength_rate_out: ti.template(),
        background_velocity: ti.template(),
        stretching_mode: ti.i32,
        count: ti.i32,
    ):
        for i in range(count):
            position_i, strength_i, radius_i = position[i], vortex_strength[i], core_radius[i]
            total = position_i * 0.0
            rate = strength_i * 0.0
            for j in range(count):
                separation = position_i - position[j]
                sigma = 0.5 * (radius_i + core_radius[j])
                distance = ti.sqrt(separation.dot(separation))
                factors = radial_factors_(distance / sigma, sigma, True)
                total += factors[0] * separation.cross(vortex_strength[j])
                rate += _stretching_rate(
                    strength_i, vortex_strength[j], separation, factors, stretching_mode
                )
            velocity_out[i] = -total + background_velocity[None]
            strength_rate_out[i] = rate

    @ti.kernel
    def target_velocity(
        target_position: ti.template(),
        position: ti.template(),
        vortex_strength: ti.template(),
        core_radius: ti.template(),
        velocity_out: ti.template(),
        background_velocity: ti.template(),
        target_count: ti.i32,
        count: ti.i32,
    ):
        background = background_velocity[None]
        for i in range(target_count):
            target = target_position[i]
            total = target * 0.0
            for j in range(count):
                total += pair_velocity(target - position[j], vortex_strength[j], core_radius[j])
            velocity_out[i] = -total + background

    @ti.kernel
    def target_vorticity(
        target_position: ti.template(),
        position: ti.template(),
        vortex_strength: ti.template(),
        core_radius: ti.template(),
        vorticity_out: ti.template(),
        target_count: ti.i32,
        count: ti.i32,
    ):
        for i in range(target_count):
            target = target_position[i]
            total = target * 0.0
            for j in range(count):
                separation = target - position[j]
                sigma = core_radius[j]
                ratio = ti.sqrt(separation.dot(separation)) / sigma
                total += zeta_(ratio) / (sigma * sigma * sigma) * vortex_strength[j]
            vorticity_out[i] = total

    @ti.kernel
    def target_velocity_gradient(
        target_position: ti.template(),
        position: ti.template(),
        vortex_strength: ti.template(),
        core_radius: ti.template(),
        gradient_out: ti.template(),
        target_count: ti.i32,
        count: ti.i32,
    ):
        for i in range(target_count):
            target = target_position[i]
            total = target.outer_product(target) * 0.0
            for j in range(count):
                total += pair_gradient(target - position[j], vortex_strength[j], core_radius[j])
            gradient_out[i] = total

    return PairSums(
        velocity=velocity,
        vorticity=vorticity,
        velocity_gradient=velocity_gradient,
        velocity_and_stretching_rate=velocity_and_stretching_rate,
        target_velocity=target_velocity,
        target_vorticity=target_vorticity,
        target_velocity_gradient=target_velocity_gradient,
    )


__all__ = ["PairSums", "TaichiKernel", "create_pair_sums"]
