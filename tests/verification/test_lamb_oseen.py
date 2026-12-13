"""Velocity of a planar Lamb-Oseen vortex induced by one layer of particles.

The layer lies between two slip planes one spacing apart, so the vortex is a straight,
infinite column. The induced swirl converges to the exact profile
u_theta = Gamma / (2 pi r) (1 - exp(-r^2 / sigma^2)) as the spacing falls.
"""

from __future__ import annotations

import numpy as np

from openonda import vpm

CIRCULATION = 1.0  # m^2/s
CORE_RADIUS = 1.0  # m, Gaussian 1/e radius sigma of the vorticity
TIME_STEP = 1e-4  # s, one short step turns the displacement into the velocity


def _swirl_error(spacing: float, directory) -> float:
    """Return the largest swirl error between 0.3 and 3 sigma, relative to the peak swirl."""
    axis = np.arange(-4.0 * CORE_RADIUS, 4.0 * CORE_RADIUS + 1e-9, spacing)
    x, y = (a.ravel() for a in np.meshgrid(axis, axis, indexing="ij"))
    vorticity = CIRCULATION / (np.pi * CORE_RADIUS**2) * np.exp(-(x**2 + y**2) / CORE_RADIUS**2)
    keep = vorticity > 1e-6 * vorticity.max()
    x, y, vorticity = x[keep], y[keep], vorticity[keep]
    n = x.size
    position = np.column_stack((x, y, np.zeros(n)))
    volume = spacing**3
    strength = np.zeros((n, 3))
    strength[:, 2] = vorticity * volume

    case = vpm.VPMCase(
        name="lamb_oseen",
        directory=directory,
        numerics=vpm.Numerics(
            compute_device="cpu",
            max_n_particles=n,
            time_step_size=TIME_STEP,
            induction=vpm.SlipSlabInduction(
                vpm.DirectInduction(), z_min=-0.5 * spacing, z_max=0.5 * spacing
            ),
            viscous=vpm.ViscousConfig.cs(kinematic_viscosity=0.0, particle_spacing=spacing),
        ),
        run=vpm.RunPlan(end_time=TIME_STEP, initial_output=False),
        logging=vpm.LoggingConfig(console=False),
    )
    solver = vpm.VPMSolver(case)
    try:
        solver.add_vortex_particles(
            position=position,
            velocity=np.zeros((n, 3)),
            vortex_strength=strength,
            core_radius=np.full(n, spacing),
            particle_volume=np.full(n, volume),
            kinematic_viscosity=np.zeros(n),
        )
        solver.advance()
        velocity = (solver.particle_position - position) / TIME_STEP
    finally:
        solver.close()

    radius = np.hypot(x, y)
    ring = (radius > 0.3 * CORE_RADIUS) & (radius < 3.0 * CORE_RADIUS)
    swirl = (-y * velocity[:, 0] + x * velocity[:, 1]) / radius
    exact = CIRCULATION / (2 * np.pi * radius) * (1 - np.exp(-(radius**2) / CORE_RADIUS**2))
    return float(np.abs(swirl - exact)[ring].max() / exact[ring].max())


def test_swirl_converges_with_spacing(tmp_path):
    coarse = _swirl_error(CORE_RADIUS / 3.0, tmp_path / "coarse")
    fine = _swirl_error(CORE_RADIUS / 6.0, tmp_path / "fine")
    assert fine < 0.03
    assert coarse / fine > 3.0
