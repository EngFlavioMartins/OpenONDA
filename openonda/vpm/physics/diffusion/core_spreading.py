"""Core Spreading Method: diffusion by growth of the particle cores.

The core of a Gaussian particle grows as ``d(sigma^2)/dt = 4 nu``, the exact solution of the
heat equation for one blob. The coefficient of another kernel follows from its second moment.
The method has no stability limit; the cores overlap more and more until a remesh.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

import taichi as ti

if TYPE_CHECKING:
    from ...particles.container import Particles
    from ...runtime.device_fields import TaichiDataType
    from ..engine import PhysicsEngine


def apply_core_spreading(
    physics: "PhysicsEngine", particles: "Particles", time_step_size: float
) -> None:
    """Grow the particle cores by the diffusion over ``time_step_size`` seconds."""
    count = len(particles)
    if count == 0 or time_step_size <= 0.0:
        return
    physics.update_radius_csm_kernel(
        particles.core_radius, particles.effective_viscosity, time_step_size, count
    )
    # The kernel writes a particle field, so the host copies of the state are out of date
    particles.touch_state()


def make_core_spreading_kernel(
    diffusivity_constant_: Callable, dtype: "TaichiDataType"
) -> Callable:
    """Create the kernel that sets ``sigma^2 += C nu dt``.

    ``diffusivity_constant_`` returns the coefficient ``C`` of the particle kernel, 4 for a
    Gaussian; ``dtype`` is the precision of the particle fields.
    """

    @ti.kernel
    def update_radius_csm_kernel(
        core_radius: ti.template(),
        effective_viscosity: ti.template(),
        time_step_size: dtype,
        count: ti.i32,
    ):
        for i in range(count):
            growth = diffusivity_constant_() * effective_viscosity[i] * time_step_size
            core_radius[i] = ti.sqrt(core_radius[i] * core_radius[i] + growth)

    return update_radius_csm_kernel
