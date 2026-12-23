"""Particle storage: adding, removing, snapshots, and backups that do not fit the case."""

import numpy as np
import pytest

from openonda import vpm

COUNT = 40


def particle_fields(count=COUNT, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "position": rng.uniform(-1.0, 1.0, (count, 3)),
        "velocity": rng.normal(size=(count, 3)),
        "vortex_strength": rng.normal(size=(count, 3)),
        "core_radius": np.full(count, 0.1),
        "particle_volume": np.full(count, 1.0e-3),
    }


def vpm_case(directory, **numerics):
    settings = {
        "compute_device": "cpu",
        "time_step_size": 0.01,
        "max_n_particles": 100,
        "viscous": vpm.ViscousConfig.cs(kinematic_viscosity=1.0e-3, particle_spacing=0.1),
        "induction": vpm.DirectInduction(),
    }
    return vpm.VPMCase(
        name="particles",
        directory=directory,
        numerics=vpm.Numerics(**(settings | numerics)),
        run=vpm.RunPlan(end_time=0.05),
        logging=vpm.LoggingConfig(console=False),
    )


@pytest.fixture
def solver(tmp_path):
    with vpm.VPMSolver(vpm_case(tmp_path)) as solver:
        solver.add_vortex_particles(**particle_fields())
        yield solver


def test_added_particles_get_the_derived_fields(solver):
    particles, fields = solver.particles, particle_fields()
    assert len(particles) == COUNT
    np.testing.assert_allclose(particles.position_cpu(), fields["position"], rtol=1.0e-6)
    np.testing.assert_allclose(
        particles.vorticity_cpu(), 1.0e3 * fields["vortex_strength"], rtol=1.0e-6
    )
    np.testing.assert_allclose(particles.effective_viscosity_cpu(), 1.0e-3, rtol=1.0e-6)
    assert not particles.group_id_cpu().any()


def test_invalid_particles_change_nothing(solver):
    fields = particle_fields()
    revision = solver.state_revision
    with pytest.raises(ValueError, match="capacity"):
        solver.add_vortex_particles(**particle_fields(61))
    with pytest.raises(ValueError, match="core_radius must have shape"):
        solver.add_vortex_particles(**(fields | {"core_radius": np.ones(3)}))
    fields["position"][3, 1] = np.nan
    with pytest.raises(ValueError, match="1 NaN"):
        solver.replace_vortex_particles(**fields)
    assert (len(solver.particles), solver.state_revision) == (COUNT, revision)


@pytest.mark.parametrize("outside", [False, True])
def test_removal_by_bounds_keeps_the_order(solver, outside):
    position = solver.particle_position.copy()
    # A bound that single precision cannot hold exactly: the particle on it is inside
    bounds = [float(np.sort(position[:, 0])[COUNT // 2]), np.inf, -np.inf, np.inf, -np.inf, 0.3]
    inside = (position[:, 0] >= position[:, 0].dtype.type(bounds[0])) & (position[:, 2] <= 0.3)
    keep = inside if outside else ~inside
    assert solver.remove_particles_by_bounds(bounds, invert_selection=outside) == (~keep).sum()
    np.testing.assert_array_equal(solver.particle_position, position[keep])


def test_snapshot_restores_the_particles_until_the_next_one(solver):
    position, strength = solver.particle_position.copy(), solver.particle_vortex_strength.copy()
    snapshot = solver.capture_particle_snapshot(slot="trial")
    solver.advance()
    solver.remove_particles_by_bounds([0.0, np.inf, -np.inf, np.inf, -np.inf, np.inf])
    solver.restore_particle_snapshot(snapshot)
    np.testing.assert_array_equal(solver.particle_position, position)
    np.testing.assert_array_equal(solver.particle_vortex_strength, strength)
    np.testing.assert_allclose(solver.particles.vorticity_cpu(), 1.0e3 * strength, rtol=1.0e-6)
    solver.capture_particle_snapshot(slot="trial")
    with pytest.raises(RuntimeError, match="replaced"):
        solver.restore_particle_snapshot(snapshot)


def test_backup_continues_only_the_same_case(solver, tmp_path):
    solver.advance()
    backup = solver.save_backup()
    solver.advance()
    position = solver.particle_position.copy()
    solver.load_backup(backup)
    assert solver.step == 1
    solver.advance()
    np.testing.assert_array_equal(solver.particle_position, position)
    solver.load_backup(backup, time_step_size=0.005)
    solver.advance()
    assert solver.time == pytest.approx(0.015)
    solver.close()

    other = vpm_case(tmp_path / "other", integrator=vpm.RK2())
    with vpm.VPMSolver(other) as different:
        with pytest.raises(ValueError, match="numerical configuration mismatch at integrator"):
            different.load_backup(backup)
        assert (different.step, len(different.particles)) == (0, 0)
