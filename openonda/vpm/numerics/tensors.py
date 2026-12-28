"""Vector and tensor operations shared by the Taichi kernels of the particle solver."""

import taichi as ti


@ti.func
def skew(v):
    """Return the matrix ``S`` with ``S @ x = v x x``."""
    return ti.Matrix([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


@ti.func
def stretching_rate(gradient, strength, mode):
    """Contract a velocity gradient and a vortex strength to the stretching rate.

    ``mode`` selects the direct (0), transposed (1) or mixed (2) formulation.
    """
    rate = gradient @ strength
    if mode == 1:
        rate = gradient.transpose() @ strength
    elif mode == 2:
        rate = 0.5 * (gradient + gradient.transpose()) @ strength
    return rate


@ti.kernel
def compute_stretching_rates(
    gradient: ti.template(),
    strength: ti.template(),
    rate: ti.template(),
    mode: ti.i32,
    count: ti.i32,
):
    """Write the stretching rate of the first ``count`` particles, in m^3/s^2."""
    for i in range(count):
        rate[i] = stretching_rate(gradient[i], strength[i], mode)
