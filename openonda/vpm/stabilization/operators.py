"""Stabilization kernels that act on every particle by itself.

They read only the velocity gradient or strain rate that the induction has already evaluated at the
particles, so they cost O(N) and need no lattice, neighbour search or linear solve.
"""

import taichi as ti


@ti.kernel
def add_selective_eddy_viscosity(
    vortex_strength_field: ti.template(),
    strain_rate: ti.template(),
    particle_volume: ti.template(),
    kinematic_viscosity: ti.template(),
    eddy_viscosity: ti.template(),
    effective_viscosity: ti.template(),
    coefficient: float,
    count: ti.i32,
):
    """Set ``effective_viscosity`` to nu + nu_t + C h^2 max(e . S . e, 0), all in m^2/s.

    ``e`` is the direction of the particle strength, ``S`` the strain rate and ``h`` the cube root
    of the particle volume: the term acts only where the flow stretches the vorticity. The strain
    rate has to belong to the present strengths.
    """
    for i in range(count):
        vortex_strength = vortex_strength_field[i]
        magnitude_sq = vortex_strength.dot(vortex_strength)
        stretching_rate = 0.0
        if magnitude_sq > 1.0e-30:
            stretching_rate = ti.max(
                vortex_strength.dot(strain_rate[i] @ vortex_strength) / magnitude_sq, 0.0
            )
        spacing_sq = ti.pow(ti.max(particle_volume[i], 0.0), 2.0 / 3.0)
        effective_viscosity[i] = (
            kinematic_viscosity[i] + eddy_viscosity[i] + coefficient * spacing_sq * stretching_rate
        )


@ti.kernel
def align_with_vorticity(
    vortex_strength_field: ti.template(),
    velocity_gradient: ti.template(),
    factor: float,
    preserve_magnitude: ti.i32,
    count: ti.i32,
) -> ti.types.vector(2, float):
    """Blend every strength with a vector of its magnitude along the local vorticity.

    The vorticity is the curl of ``velocity_gradient``, which has to belong to the present
    strengths. ``factor`` is the blend per call, so a relaxation rate in 1/s has to be multiplied by
    the time step. With ``preserve_magnitude`` the blend is scaled back to the length of the
    strength. The sum of the strengths and the impulses change.

    Returns the angle in rad between strength and vorticity before the blend, times the strength
    magnitude in m^3/s and summed over the particles, and the sum of the magnitudes.
    """
    angle_sum = 0.0
    magnitude_sum = 0.0
    for i in range(count):
        vortex_strength = vortex_strength_field[i]
        gradient = velocity_gradient[i]
        vorticity = ti.Vector(
            [
                gradient[2, 1] - gradient[1, 2],
                gradient[0, 2] - gradient[2, 0],
                gradient[1, 0] - gradient[0, 1],
            ]
        )
        magnitude = vortex_strength.norm()
        vorticity_magnitude = vorticity.norm()
        if magnitude > 1.0e-30 and vorticity_magnitude > 1.0e-30:
            cosine = vortex_strength.dot(vorticity) / (magnitude * vorticity_magnitude)
            angle_sum += ti.acos(ti.min(ti.max(cosine, -1.0), 1.0)) * magnitude
            magnitude_sum += magnitude
            relaxed = (1.0 - factor) * vortex_strength + (
                factor * magnitude / vorticity_magnitude
            ) * vorticity
            relaxed_magnitude = relaxed.norm()
            if preserve_magnitude == 1 and relaxed_magnitude > 1.0e-30:
                relaxed *= magnitude / relaxed_magnitude
            vortex_strength_field[i] = relaxed
    return ti.Vector([angle_sum, magnitude_sum])
