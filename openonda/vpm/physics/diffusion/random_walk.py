"""Random Walk Method: diffusion by Gaussian displacements of the particles.

Every step moves each particle by ``eta sqrt(2 nu dt)`` in each direction, with ``eta`` a
standard normal variate. The method is stochastic and converges with the number of
particles and the step size.

A walk that crosses a free-slip plane continues as the walk of the particle's image: the
particle is folded back into the slab, and an odd number of reflections reverses its
in-plane strength. This is the reflected Brownian motion of the heat equation in the slab.
"""

from collections.abc import Callable
import functools
from typing import TYPE_CHECKING

import numpy as np
import taichi as ti

from ...runtime.device_fields import TaichiDataType

if TYPE_CHECKING:
    from ...particles.container import Particles
    from ..engine import PhysicsEngine


@functools.cache
def _fold_into_slab_kernel(dtype: TaichiDataType) -> Callable:
    """Device fold of particles into the slab, for particle fields of ``dtype``.

    The reference definition is :func:`openonda.core.slip_slab_images.fold_into_slab`.
    """

    @ti.kernel
    def fold(
        position: ti.template(),
        vortex_strength: ti.template(),
        count: ti.i32,
        z_min: dtype,
        z_max: dtype,
    ):
        period = 2.0 * (z_max - z_min)
        for i in range(count):
            z = position[i][2]
            if z < z_min or z > z_max:
                phase = (z - z_min) - period * ti.floor((z - z_min) / period)
                if phase > 0.5 * period:
                    position[i][2] = z_min + period - phase
                    vortex_strength[i][0] = -vortex_strength[i][0]
                    vortex_strength[i][1] = -vortex_strength[i][1]
                else:
                    position[i][2] = z_min + phase

    return fold


def apply_random_walk(
    physics: "PhysicsEngine",
    particles: "Particles",
    time_step_size: float,
    *,
    random_seed: int,
    accepted_step: int,
) -> None:
    """Displace the particles by the diffusion over ``time_step_size`` seconds.

    ``random_seed`` and ``accepted_step`` determine every variate, so a continued run
    repeats the walk of an uninterrupted one.
    """
    count = len(particles)
    if count == 0 or time_step_size <= 0.0:
        return

    # A viscosity that varies in space makes a walk without drift advance
    # laplacian(nu omega), while the grid schemes advance div(nu grad(omega)).
    stored_viscosity = particles.effective_viscosity_cpu()[:count]
    effective_viscosity = np.asarray(stored_viscosity, dtype=np.float64)
    if not np.all(np.isfinite(effective_viscosity)) or np.any(effective_viscosity < 0.0):
        raise ValueError("RWM requires finite, non-negative effective viscosity")
    reference = effective_viscosity[0]
    tolerance = 8.0 * float(np.finfo(stored_viscosity.dtype).eps) * np.max(effective_viscosity)
    if np.any(np.abs(effective_viscosity - reference) > tolerance):
        raise ValueError(
            "RWM requires spatially uniform effective viscosity; "
            "use DVH or GBD for variable-viscosity diffusion"
        )

    physics.update_position_rwm_kernel(
        particles.position,
        particles.effective_viscosity,
        time_step_size,
        count,
        random_seed,
        accepted_step,
    )
    slab = physics.lattice.slip_slab_bounds
    if slab is not None:
        _fold_into_slab_kernel(physics.accumulator_dtype)(
            particles.position, particles.vortex_strength, count, *slab
        )
    # The kernels write the particle fields, so the host copies are out of date
    particles.touch_state()


def make_random_walk_kernel(dtype: TaichiDataType) -> Callable:
    """Create the Random Walk Method kernel for particle fields of precision ``dtype``.

    The variates are a hash of the seed, the accepted step, the particle index and the draw,
    so they do not depend on the state of a random generator.
    """

    @ti.func
    def hash_u32(value: ti.u32) -> ti.u32:
        value ^= value >> 16
        value *= ti.u32(0x7FEB352D)
        value ^= value >> 15
        value *= ti.u32(0x846CA68B)
        value ^= value >> 16
        return value

    @ti.func
    def uniform_01(random_seed: ti.i32, accepted_step: ti.i32, particle: ti.i32, draw: ti.i32):
        key = ti.cast(random_seed, ti.u32)
        key ^= ti.cast(accepted_step, ti.u32) * ti.u32(0x9E3779B9)
        key ^= ti.cast(particle + 1, ti.u32) * ti.u32(0x85EBCA6B)
        key ^= ti.cast(draw + 1, ti.u32) * ti.u32(0xC2B2AE35)
        # The half offset keeps the sample off zero, where the logarithm is infinite
        return (ti.cast(hash_u32(key), ti.f32) + 0.5) * ti.f32(1.0 / 4294967296.0)

    @ti.kernel
    def update_position_rwm_kernel(
        position: ti.template(),
        effective_viscosity: ti.template(),
        time_step_size: dtype,
        count: ti.i32,
        random_seed: ti.i32,
        accepted_step: ti.i32,
    ):
        two_pi: ti.f32 = 6.28318530717959
        for i in range(count):
            displacement_factor = ti.sqrt(2.0 * effective_viscosity[i] * time_step_size)
            # The Box-Muller transform turns two uniform samples into two standard normals
            u1 = uniform_01(random_seed, accepted_step, i, 0)
            u2 = uniform_01(random_seed, accepted_step, i, 1)
            u3 = uniform_01(random_seed, accepted_step, i, 2)
            u4 = uniform_01(random_seed, accepted_step, i, 3)
            mag1 = ti.sqrt(-2.0 * ti.log(u1))
            mag2 = ti.sqrt(-2.0 * ti.log(u3))
            dx = displacement_factor * mag1 * ti.cos(two_pi * u2)
            dy = displacement_factor * mag1 * ti.sin(two_pi * u2)
            dz = displacement_factor * mag2 * ti.cos(two_pi * u4)
            position[i] += ti.Vector([dx, dy, dz])

    return update_position_rwm_kernel
