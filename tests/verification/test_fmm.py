"""The FMM particle velocity against direct summation."""

from __future__ import annotations

import numpy as np

from openonda import vpm

N_PARTICLES = 3000
CORE_RADIUS = 0.05  # m


def _displacement(induction, directory) -> np.ndarray:
    rng = np.random.default_rng(0)
    position = rng.uniform(-1.0, 1.0, (N_PARTICLES, 3))
    strength = rng.normal(0.0, 1e-3, (N_PARTICLES, 3))
    case = vpm.VPMCase(
        name="fmm",
        directory=directory,
        numerics=vpm.Numerics(
            compute_device="cpu",
            max_n_particles=N_PARTICLES,
            time_step_size=1e-3,
            induction=induction,
            viscous=vpm.ViscousConfig.cs(kinematic_viscosity=0.0, particle_spacing=CORE_RADIUS),
        ),
        run=vpm.RunPlan(end_time=1e-3, initial_output=False),
        logging=vpm.LoggingConfig(console=False),
    )
    solver = vpm.VPMSolver(case)
    try:
        solver.add_vortex_particles(
            position=position,
            velocity=np.zeros((N_PARTICLES, 3)),
            vortex_strength=strength,
            core_radius=np.full(N_PARTICLES, CORE_RADIUS),
            particle_volume=np.full(N_PARTICLES, CORE_RADIUS**3),
            kinematic_viscosity=np.zeros(N_PARTICLES),
        )
        solver.advance()
        return solver.particle_position - position
    finally:
        solver.close()


def test_fmm_matches_direct_summation(tmp_path):
    direct = _displacement(vpm.DirectInduction(), tmp_path / "direct")
    fmm = _displacement(vpm.FMMInduction(), tmp_path / "fmm")
    assert np.linalg.norm(fmm - direct) / np.linalg.norm(direct) < 1e-3
