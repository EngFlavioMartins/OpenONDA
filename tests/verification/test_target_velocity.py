"""Velocity at the particles and at other points, against plain sums over every pair."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import pyvista as pv
from scipy.special import erf

from openonda import vpm

N_PARTICLES = 300
SPACING = 0.1  # m
CORE_RADIUS = 0.12  # m
PLANES = (-0.3, 0.3)  # m, slip planes
IMAGE_PERIODS = 100


@pytest.fixture(scope="module")
def cloud():
    """Return positions and strengths of particles between the planes, and target points."""
    rng = np.random.default_rng(4)
    box = np.array([0.6, 0.6, 0.29])
    return (
        rng.uniform(-box, box, (N_PARTICLES, 3)),
        rng.normal(0.0, 1.0e-3, (N_PARTICLES, 3)),
        rng.uniform(-1.5 * box, 1.5 * box, (40, 3)) * (1.0, 1.0, 0.6),
    )


def _induced_velocity(points, position, strength):
    """Sum the velocity of Gaussian particles at ``points``, all in float64."""
    velocity = np.zeros_like(points)
    for target, point in enumerate(points):
        offset = point - position
        distance = np.maximum(np.linalg.norm(offset, axis=1), 1.0e-9)
        ratio = distance / CORE_RADIUS
        enclosed = erf(ratio) - 2.0 / np.sqrt(np.pi) * ratio * np.exp(-(ratio**2))
        weight = enclosed / (4.0 * np.pi * distance**3)
        velocity[target] = weight @ np.cross(strength, offset)
    return velocity


def _with_images(position, strength):
    """Return the particles and their images in the slip planes."""
    period = 2.0 * (PLANES[1] - PLANES[0])
    shift = np.arange(-IMAGE_PERIODS, IMAGE_PERIODS + 1)[:, None, None] * (0.0, 0.0, period)
    mirrored = position * (1.0, 1.0, -1.0) + (0.0, 0.0, 2.0 * PLANES[1])
    rows = len(shift)
    return (
        np.concatenate([(position + shift).reshape(-1, 3), (mirrored + shift).reshape(-1, 3)]),
        np.concatenate([np.tile(strength, (rows, 1)), np.tile(strength * (-1, -1, 1), (rows, 1))]),
    )


def _case(directory, induction, *, freestream=(0.0, 0.0, 0.0)):
    return vpm.VPMCase(
        name="induction",
        directory=directory,
        numerics=vpm.Numerics(
            compute_device="cpu",
            max_n_particles=N_PARTICLES,
            time_step_size=1.0e-3,
            freestream_velocity=freestream,
            induction=induction,
            viscous=vpm.ViscousConfig.cs(kinematic_viscosity=0.0, particle_spacing=SPACING),
        ),
        run=vpm.RunPlan(end_time=1.0e-3, initial_output=False),
        logging=vpm.LoggingConfig(console=False),
    )


def _add_particles(solver, position, strength):
    solver.add_vortex_particles(
        position=position,
        velocity=np.zeros_like(position),
        vortex_strength=strength,
        core_radius=np.full(N_PARTICLES, CORE_RADIUS),
        particle_volume=np.full(N_PARTICLES, SPACING**3),
        kinematic_viscosity=np.zeros(N_PARTICLES),
    )


def _exact(points, position, strength):
    """Return the velocity and its gradient from centred differences of the sum."""
    step = 1.0e-4
    gradient = np.empty((len(points), 3, 3))
    for axis in range(3):
        offset = step * np.eye(3)[axis]
        gradient[:, :, axis] = (
            _induced_velocity(points + offset, position, strength)
            - _induced_velocity(points - offset, position, strength)
        ) / (2.0 * step)
    return _induced_velocity(points, position, strength), gradient


@pytest.mark.parametrize(
    ("induction", "between_planes", "tolerance"),
    [
        (vpm.DirectInduction(), False, 1.0e-6),
        (vpm.TreecodeInduction(), False, 1.0e-2),
        (vpm.DirectInduction(), True, 1.0e-4),
        (vpm.FMMInduction(), True, 1.0e-4),
    ],
    ids=["direct", "treecode", "direct between planes", "fmm between planes"],
)
def test_velocity_and_gradient_equal_the_sum_over_pairs(
    tmp_path, cloud, induction, between_planes, tolerance
):
    position, strength, points = cloud
    source = (position, strength)
    if between_planes:
        induction = vpm.SlipSlabInduction(induction, z_min=PLANES[0], z_max=PLANES[1])
        source = _with_images(position, strength)
    velocity, gradient = _exact(points, *source)
    with vpm.VPMSolver(_case(tmp_path, induction)) as solver:
        _add_particles(solver, position, strength)
        alone = solver.physics.compute_target_velocity(solver.particles, points)
        joint, joint_gradient = solver.physics.compute_target_velocity_and_gradient(
            solver.particles, points
        )
        particles = solver.particles
        solver.physics.induction.evaluate_stage(
            position=particles.position,
            vortex_strength=particles.vortex_strength,
            core_radius=particles.core_radius,
            count=N_PARTICLES,
            velocity_out=particles.velocity,
            vortex_strength_rate_out=solver.physics.discarded_strength_rate,
        )
        at_particles = particles.velocity_cpu().copy()
    exact = _induced_velocity(position, *source)
    assert np.linalg.norm(at_particles - exact) < tolerance * np.linalg.norm(exact)
    for result in (alone, joint):
        assert np.linalg.norm(result - velocity) < tolerance * np.linalg.norm(velocity)
    assert np.linalg.norm(joint_gradient - gradient) < 5.0 * tolerance * np.linalg.norm(gradient)


def test_line_and_surface_samples_hold_velocity_and_its_derivatives(tmp_path, cloud):
    position, strength, _ = cloud
    freestream = np.array([0.5, 0.0, 0.1])  # m/s
    line = vpm.LineSampler(
        (-1.0, 0.1, 0.0), (1.0, 0.1, 0.2), n_points=9, include_derivatives=True, file_name="line"
    )
    surface = vpm.SurfaceSampler(
        (0.05, 0.0, 0.0), (1.0, 0.0, 0.0), (-0.5, 0.5, -0.4, 0.4), 0.25, file_name="surface"
    )
    case = _case(tmp_path, vpm.DirectInduction(), freestream=tuple(freestream))
    with vpm.VPMSolver(case) as solver:
        _add_particles(solver, position, strength)
        table = pd.read_csv(line.write_csv(solver, tmp_path / "line.csv", time=2.5))
        frame = pv.read(surface.write_vtk(solver, tmp_path / "surface.vts", time=2.5))

    velocity, gradient = _exact(line.line_points, position, strength)
    symmetric = 0.5 * (gradient + gradient.swapaxes(1, 2))
    expected = {"time": np.full(9, 2.5)}
    for i, first in enumerate("xyz"):
        j, k = (i + 1) % 3, (i + 2) % 3
        expected[f"position_{first}"] = line.line_points[:, i]
        expected[f"velocity_{first}"] = velocity[:, i] + freestream[i]
        expected[f"vorticity_{first}"] = gradient[:, k, j] - gradient[:, j, k]
        for m, second in enumerate("xyz"):
            expected[f"velocity_gradient_{first}{second}"] = gradient[:, i, m]
            if m >= i:
                expected[f"strain_rate_{first}{second}"] = symmetric[:, i, m]
    assert set(table.columns) == set(expected)
    for name, values in expected.items():
        assert table[name].to_numpy() == pytest.approx(values, abs=1.0e-5), name

    points = np.asarray(frame.points)
    assert len(points) == 5 * 5
    velocity, gradient = _exact(points, position, strength)
    vorticity = np.column_stack(
        [gradient[:, k, j] - gradient[:, j, k] for j, k in ((1, 2), (2, 0), (0, 1))]
    )
    assert frame["velocity"] == pytest.approx(velocity + freestream, abs=1.0e-5)
    assert frame["vorticity"] == pytest.approx(vorticity, abs=1.0e-5)
    assert frame.field_data["TimeValue"][0] == 2.5
