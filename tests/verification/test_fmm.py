"""The FMM particle velocity against direct summation, also after its storage had to grow."""

from __future__ import annotations

import numpy as np
import pytest

from openonda import vpm
from openonda.vpm.physics.induction.fmm.device import _initial_list_capacities

N_PARTICLES = 3000
CORE_RADIUS = 0.05  # m


def _displacement(induction, directory, *, small_storage=False) -> np.ndarray:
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
        if small_storage:
            capacities = _initial_list_capacities(N_PARTICLES)._replace(m2l=100, near=100)
            solver.physics.induction._replace_workspace(
                N_PARTICLES, capacities, active_cells=N_PARTICLES
            )
        solver.advance()
        return solver.particle_position - position
    finally:
        solver.close()


@pytest.fixture(scope="module")
def fmm_displacement(tmp_path_factory):
    return _displacement(vpm.FMMInduction(), tmp_path_factory.mktemp("fmm"))


def test_fmm_matches_direct_summation(tmp_path, fmm_displacement):
    direct = _displacement(vpm.DirectInduction(), tmp_path)
    assert np.linalg.norm(fmm_displacement - direct) / np.linalg.norm(direct) < 1e-3


def test_fmm_repeats_an_evaluation_with_larger_storage(tmp_path, fmm_displacement):
    with pytest.warns(RuntimeWarning, match="Growing FMM interaction-list"):
        grown = _displacement(vpm.FMMInduction(), tmp_path, small_storage=True)
    # The float32 positions round off a few thousandths of a displacement.
    error = np.linalg.norm(grown - fmm_displacement)
    assert error < 1.0e-3 * np.linalg.norm(fmm_displacement)
