"""Vorticity and target velocity of the source tree at the particles of an FMM run."""

from __future__ import annotations

import numpy as np
import pytest

from openonda import vpm
from openonda.vpm.physics.induction.treecode import lbvh

N_PARTICLES = 3000
SPACING = 0.05  # m


@pytest.fixture
def particle_cloud():
    """Positions, strengths and unequal core radii that overlap many neighbours."""
    rng = np.random.default_rng(1)
    position = rng.uniform(-0.6, 0.6, (N_PARTICLES, 3)).astype(np.float32)
    strength = rng.normal(0.0, 1e-3, (N_PARTICLES, 3)).astype(np.float32)
    core_radius = (SPACING * rng.uniform(0.9, 1.3, N_PARTICLES)).astype(np.float32)
    return position, strength, core_radius


def _tree_fields(cloud, directory, induction=None) -> tuple[np.ndarray, np.ndarray]:
    position, strength, core_radius = cloud
    case = vpm.VPMCase(
        name="vorticity",
        directory=directory,
        numerics=vpm.Numerics(
            compute_device="cpu",
            max_n_particles=N_PARTICLES,
            time_step_size=1e-3,
            induction=induction or vpm.FMMInduction(),
            viscous=vpm.ViscousConfig.cs(kinematic_viscosity=0.0, particle_spacing=SPACING),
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
            core_radius=core_radius,
            particle_volume=np.full(N_PARTICLES, SPACING**3),
            kinematic_viscosity=np.zeros(N_PARTICLES),
        )
        solver.physics.compute_vorticities(solver.particles)
        vorticity = solver.particles.vorticity_cpu().copy()
        velocity = solver.physics.compute_target_velocity(solver.particles, 0.99 * position)
        return vorticity, np.array(velocity)
    finally:
        solver.close()


def _direct_vorticity(target, source, strength, core_radius) -> np.ndarray:
    """Sum of every Gaussian source at the targets, with pair-mean core radii."""
    result = np.empty_like(target)
    for row in range(len(target)):
        sigma = 0.5 * (core_radius[row] + core_radius)
        density = np.sum((target[row] - source) ** 2, axis=1) / sigma**2
        result[row] = (np.exp(-density) / (np.pi**1.5 * sigma**3)) @ strength
    return result


def test_vorticity_equals_the_sum_over_all_particles(particle_cloud, tmp_path):
    vorticity, _ = _tree_fields(particle_cloud, tmp_path)
    position, strength, core_radius = (values.astype(float) for values in particle_cloud)
    expected = _direct_vorticity(position, position, strength, core_radius)
    assert np.abs(vorticity - expected).max() < 1e-6 * np.abs(expected).max()


@pytest.mark.parametrize("half_span", [0.6, 0.04])
def test_vorticity_between_slip_planes_adds_every_image(particle_cloud, tmp_path, half_span):
    position, strength, core_radius = particle_cloud
    position = position * np.float32([1.0, 1.0, half_span / 0.6001])
    core_radius = np.full_like(core_radius, 1.05 * SPACING)
    slab = vpm.SlipSlabInduction(vpm.FMMInduction(), z_min=-half_span, z_max=half_span)
    vorticity, _ = _tree_fields((position, strength, core_radius), tmp_path, slab)
    source, strength, core_radius = (v.astype(float) for v in (position, strength, core_radius))
    expected = np.zeros_like(source)
    for shift in np.arange(-6, 7) * 4.0 * half_span:
        for mirror, offset in ((1.0, 0.0), (-1.0, 2.0 * half_span)):
            image = source * (1.0, 1.0, mirror) + (0.0, 0.0, shift + offset)
            parity = (mirror, mirror, 1.0)
            expected += _direct_vorticity(source, image, strength * parity, core_radius)
    assert np.abs(vorticity - expected).max() < 2e-6 * np.abs(expected).max()


def test_batch_size_does_not_change_the_fields(particle_cloud, tmp_path, monkeypatch):
    single = _tree_fields(particle_cloud, tmp_path / "single")
    monkeypatch.setattr(lbvh, "_TRAVERSAL_BATCH_SIZE", 700)
    batches = _tree_fields(particle_cloud, tmp_path / "batches")
    for one, many in zip(single, batches, strict=True):
        assert np.array_equal(one, many)
