"""The stabilization mechanisms keep the moments of the particles and improve what they are for."""

import numpy as np
import pytest

from openonda import vpm
from openonda.vpm.config.divergence_relaxation import DivergenceRelaxationConfig
from openonda.vpm.config.filament_refinement import FilamentRefinementConfig
from openonda.vpm.config.stabilization import StabilizationConfig
from openonda.vpm.numerics.fourier_integrals import gaussian_fourier_integrals
from openonda.vpm.numerics.moments import impulse_scales, particle_moments, restore_moments
from openonda.vpm.stabilization.divergence_relaxation import (
    DivergenceRelaxationError,
    GaussianParticleGridOperator,
    constrained_divergence_relaxation,
)
from openonda.vpm.stabilization.filament_refinement import (
    FilamentRefinementError,
    split_stretched_filaments,
)
from openonda.vpm.stabilization.manager import outflow_fringe_damping_rate
from openonda.vpm.stabilization.remeshing import gaussian_core_remesh

SPACING = 0.08
CORE_RADIUS = 1.1 * SPACING


def vortex_ring(noise=0.0):
    """Particles of a ring of radius 0.5 m on a lattice: position, strength, core radius, volume."""
    axis = SPACING * np.arange(-9, 10)
    position = np.stack(np.meshgrid(axis, axis, axis[6:13], indexing="ij"), axis=-1).reshape(-1, 3)
    radius = np.hypot(position[:, 0], position[:, 1])
    vorticity = np.exp(-((radius - 0.5) ** 2 + position[:, 2] ** 2) / 0.12**2)
    position, radius, vorticity = (a[vorticity > 1.0e-3] for a in (position, radius, vorticity))
    tangent = np.column_stack((-position[:, 1], position[:, 0], 0.0 * radius)) / radius[:, None]
    strength = SPACING**3 * vorticity[:, None] * tangent
    strength += noise * SPACING**3 * np.random.default_rng(1).normal(size=strength.shape)
    count = len(position)
    return position, strength, np.full(count, CORE_RADIUS), np.full(count, SPACING**3)


def assert_same_moments(before, after, *, rel, slip_slab=False):
    """Compare the moments of two clouds, relative to the sums of the magnitudes of their terms."""
    old, new = (particle_moments(*cloud[:3], slip_slab=slip_slab) for cloud in (before, after))
    impulse_scale, angular_scale = impulse_scales(*before[:3])
    assert new.vortex_strength == pytest.approx(old.vortex_strength, abs=rel * old.magnitude_sum)
    assert new.linear_impulse == pytest.approx(old.linear_impulse, abs=rel * impulse_scale)
    assert new.angular_impulse == pytest.approx(old.angular_impulse, abs=rel * angular_scale)


@pytest.mark.parametrize("slip_slab", [False, True])
def test_restored_moments_with_the_smallest_change(slip_slab):
    position, strength, core_radius, volume = vortex_ring(noise=0.1)
    disturbed = strength + 0.05 * np.abs(strength).max() * np.random.default_rng(2).normal(
        size=strength.shape
    )
    target = particle_moments(position, strength, core_radius, slip_slab=slip_slab)
    change = restore_moments(position, disturbed, core_radius, volume, target, slip_slab=slip_slab)
    assert_same_moments(
        (position, strength, core_radius),
        (position, disturbed + change, core_radius),
        rel=1.0e-13,
        slip_slab=slip_slab,
    )
    assert np.linalg.norm(change) < np.linalg.norm(disturbed - strength)


def test_filament_refinement_splits_only_the_stretched_particles():
    position, strength, core_radius, volume = vortex_ring()
    reference = np.linalg.norm(strength, axis=1)
    stretched = np.zeros(len(position), dtype=bool)
    stretched[::7] = True
    strength = np.where(stretched[:, None], 2.5 * strength, strength)
    arguments = (position, strength, core_radius, volume, reference, np.cbrt(volume))
    config = FilamentRefinementConfig(interval_steps=1, max_vortex_strength_factor=2.0)
    count = len(position) + stretched.sum()

    result = split_stretched_filaments(*arguments, config, max_n_particles=count)
    assert len(result.position) == count
    assert result.refined_particles == stretched.sum()
    assert result.max_stretch_ratio == pytest.approx(2.5)
    assert result.particle_volume.sum() == pytest.approx(volume.sum())
    assert_same_moments(
        (position, strength, core_radius),
        (result.position, result.vortex_strength, result.core_radius),
        rel=1.0e-14,
    )
    with pytest.raises(FilamentRefinementError, match="capacity"):
        split_stretched_filaments(*arguments, config, max_n_particles=count - 1)
    unstretched = (position, strength / 2.5, *arguments[2:])
    assert split_stretched_filaments(*unstretched, config, max_n_particles=count) is None


def test_divergence_relaxation_reduces_the_divergence_and_keeps_the_moments():
    position, strength, core_radius, volume = vortex_ring(noise=0.05)
    limits = {
        "grid_spacing": SPACING,
        "max_correction_norm": 0.3,
        "total_kinetic_energy_tolerance": 1.0e-3,
        "total_enstrophy_tolerance": 0.2,
        "total_helicity_tolerance": 0.2,
        "variation_tolerance": 0.2,
    }
    result = constrained_divergence_relaxation(
        position,
        strength,
        core_radius,
        volume,
        DivergenceRelaxationConfig(max_residual_ratio=0.5, max_projection_sweeps=4, **limits),
    )
    operator = GaussianParticleGridOperator(
        position, core_radius, np.linalg.norm(strength, axis=1), spacing=SPACING
    )
    before, after = (
        np.linalg.norm(operator.relaxation_residual(field))
        for field in (strength, result.vortex_strength)
    )
    assert after < 0.5 * before
    assert result.final_residual_ratio == pytest.approx(after / before)
    assert_same_moments(
        (position, strength, core_radius),
        (position, result.vortex_strength, core_radius),
        rel=1.0e-12,
    )
    with pytest.raises(DivergenceRelaxationError) as rejected:
        constrained_divergence_relaxation(
            position,
            strength,
            core_radius,
            volume,
            DivergenceRelaxationConfig(max_residual_ratio=1.0e-3, **limits),
        )
    assert rejected.value.check == "residual ratio"


@pytest.mark.parametrize("preserve_groups", [False, True])
def test_remesh_narrows_the_cores_and_keeps_the_field(preserve_groups):
    position, strength, core_radius, _ = vortex_ring()
    count = len(position)
    particles = {
        "position": position + 0.3 * SPACING,
        "vortex_strength": strength,
        "core_radius": np.linspace(1.0, 1.3, count) * core_radius,
        "kinematic_viscosity": np.full(count, 1.0e-3),
        "eddy_viscosity": np.zeros(count),
        "group_id": np.arange(count) % 2,
        "zone_id": np.zeros(count, dtype=int),
    }
    options = {"spacing": SPACING, "core_radius": CORE_RADIUS, "preserve_groups": preserve_groups}
    new = gaussian_core_remesh(particles, tail_budget=1.0e-4, max_particles=100_000, **options)
    assert np.all(new["core_radius"] == CORE_RADIUS)
    names = ("position", "vortex_strength", "core_radius")
    assert_same_moments(
        [particles[name] for name in names], [new[name] for name in names], rel=1.0e-3
    )
    if preserve_groups:
        for group in (0, 1):
            old_total, new_total = (
                cloud["vortex_strength"][cloud["group_id"] == group].sum(axis=0)
                for cloud in (particles, new)
            )
            scale = np.abs(strength).sum()
            assert new_total == pytest.approx(old_total, abs=1.0e-4 * scale)
    with pytest.raises(ValueError, match="capacity"):
        gaussian_core_remesh(particles, tail_budget=1.0e-4, max_particles=50, **options)


def test_outflow_fringe_damps_by_its_attenuation():
    bounds, depth = (-1.0, 3.0, -1.0, 1.0, -1.0, 1.0), (0.0, 2.0, 0.0, 0.0, 0.0, 0.0)
    x = np.linspace(-1.0, 3.0, 4001)
    position = np.column_stack((x, np.zeros((len(x), 2))))
    rate = outflow_fringe_damping_rate(position, bounds, depth, speed=2.0, attenuation=8.0)
    assert np.all(rate[x <= 1.0] == 0.0)
    assert np.all(np.diff(rate) >= 0.0)
    assert np.trapezoid(rate, x / 2.0) == pytest.approx(8.0, rel=1.0e-5)


@pytest.mark.parametrize(
    "setting",
    [
        {"pedrizzetti_relaxation_factor": 1.5},
        {"regularization_interval_steps": 5},
        {"regularization_tail_budget": 0.0},
        {"regularization_preserve_groups": True},
        {"outflow_fringe_depth": (0.0,) * 6},
        {"max_vorticity_growth": float("nan")},
        {"remove_particles_by_bounds": (0.0, 1.0), "outflow_fringe_depth": None},
    ],
)
def test_invalid_settings_are_rejected(setting):
    with pytest.raises(ValueError):
        StabilizationConfig(**setting)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"core_radius": 0.95 * CORE_RADIUS},  # grows until the remesh adds no energy
        {"projection_trigger": 1.0e-3},  # relaxes the divergence after the remesh
    ],
    ids=["old core radius", "growing core radius", "projected"],
)
def test_conservative_filter_remeshes_a_distorted_ring(tmp_path, options):
    position, strength, core_radius, volume = vortex_ring(noise=0.05)
    count = len(position)
    step = 1.0e-6  # s, too short for the flow to change the ring
    case = vpm.VPMCase(
        name="filtered",
        directory=tmp_path,
        numerics=vpm.Numerics(
            compute_device="cpu",
            max_n_particles=2 * count,
            time_step_size=step,
            induction=vpm.DirectInduction(),
            viscous=vpm.ViscousConfig.cs(kinematic_viscosity=0.0, particle_spacing=SPACING),
            stabilization=StabilizationConfig.conservative_filter(
                coefficient=0.0,
                interval_steps=1,
                start_step=1,
                grid_spacing=SPACING,
                divergence_trigger=1.0e-3,
                **options,
            ),
        ),
        run=vpm.RunPlan(end_time=step, initial_output=False),
        logging=vpm.LoggingConfig(console=False),
    )
    with vpm.VPMSolver(case) as solver:
        solver.add_vortex_particles(
            position=position,
            velocity=np.zeros_like(position),
            vortex_strength=strength,
            core_radius=core_radius,
            particle_volume=volume,
            kinematic_viscosity=np.zeros(count),
        )
        solver.advance()
        particles = solver.particles
        remeshed = tuple(
            values.astype(np.float64)
            for values in (
                particles.position_cpu(),
                particles.vortex_strength_cpu(),
                particles.core_radius_cpu(),
            )
        )
    assert len(remeshed[0]) != count
    assert np.ptp(remeshed[2]) == 0.0
    assert (remeshed[2][0] > 1.01 * CORE_RADIUS) == ("core_radius" in options)
    assert_same_moments((position, strength, core_radius), remeshed, rel=1.0e-5)
    before, after = (
        gaussian_fourier_integrals(
            *cloud, np.full(len(cloud[0]), SPACING**3), np.zeros(len(cloud[0])), free_space=True
        )
        for cloud in ((position, strength, core_radius), remeshed)
    )
    for name in ("total_kinetic_energy", "total_enstrophy"):
        ratio = getattr(after, name) / getattr(before, name)
        assert 0.95 < ratio < 1.0 + 1.0e-6
