"""Particle kernels: their equations, their device functions and the direct sum over particles."""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from openonda import vpm
from openonda.vpm.kernels import KERNELS, make_device_vortex_kernels, make_vortex_kernel

NAMES = sorted(KERNELS)
RADII = np.concatenate((np.linspace(0.02, 6.0, 300), [0.999, 1.001, 1.999, 2.001]))


@pytest.mark.parametrize("name", NAMES)
def test_circulation_is_the_integral_of_the_density(name):
    kernel = make_vortex_kernel(name)
    step = 1e-5
    slope = (kernel.q(RADII + step) - kernel.q(RADII - step)) / (2.0 * step)
    np.testing.assert_allclose(slope, RADII**2 * kernel.zeta(RADII), atol=1e-9)
    assert kernel.q(1e4) == pytest.approx(1.0 / (4.0 * np.pi), rel=1e-7)


@pytest.mark.parametrize("name", NAMES)
def test_second_moment(name):
    # x = rho / (1 + rho) maps the radius to (0, 1).
    nodes, weights = np.polynomial.legendre.leggauss(4000)
    x = 0.5 * (nodes + 1.0)
    rho = x / (1.0 - x)
    density = 4.0 * np.pi * rho**4 * KERNELS[name].zeta(rho) / (1.0 - x) ** 2
    assert 0.5 * np.sum(weights * density) == pytest.approx(KERNELS[name].second_moment, abs=1e-5)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(("gradient", "tolerance"), [(False, 1e-3), (True, 1e-5)])
def test_tail_cutoff_is_where_the_core_becomes_negligible(name, gradient, tolerance):
    kernel = make_vortex_kernel(name)
    cutoff = kernel.dimensionless_tail_cutoffs(tolerance, tolerance)[int(gradient)]
    rho = cutoff * np.linspace(1.0 + 1e-9, 3.0, 50)
    factor = 3.0 * kernel.q(rho) - rho**3 * kernel.zeta(rho) if gradient else kernel.q(rho)
    limit = (3.0 if gradient else 1.0) / (4.0 * np.pi)
    assert np.max(np.abs(factor / limit - 1.0)) <= tolerance


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(("dtype", "tolerance"), [(ti.f32, 2e-6), (ti.f64, 1e-13)])
def test_device_functions_match_the_host(name, dtype, tolerance):
    ti.init(arch=ti.cpu, default_fp=dtype, log_level=ti.ERROR, offline_cache=False)
    try:
        functions = make_device_vortex_kernels(name, dtype)
        count, core = len(RADII), 0.7
        rho = ti.field(dtype, shape=count)
        result = ti.Vector.field(4, dtype, shape=count)
        rho.from_numpy(RADII)

        @ti.kernel
        def evaluate():
            for i in rho:
                factors = functions["radial_factors_"](rho[i], ti.cast(core, dtype), True)
                result[i] = ti.Vector(
                    [functions["q_"](rho[i]), functions["zeta_"](rho[i]), factors[0], factors[1]]
                )

        evaluate()
        values = result.to_numpy()
        kernel, exact = make_vortex_kernel(name), rho.to_numpy().astype(np.float64)
        q, zeta, radius = kernel.q(exact), kernel.zeta(exact), exact * core
        velocity_factor = q / radius**3
        gradient_factor = (3.0 * q - exact**3 * zeta) / radius**5
        for column, reference in enumerate((q, zeta, velocity_factor, gradient_factor)):
            resolved = exact > (0.3 if column > 1 else 0.0)
            error = np.abs(values[:, column] - reference)[resolved]
            assert np.max(error) <= 10.0 * tolerance * np.max(np.abs(reference[resolved]))
    finally:
        ti.reset()


@pytest.mark.parametrize("name", NAMES)
def test_direct_sum_matches_the_pair_sum(name, tmp_path):
    rng = np.random.default_rng(1)
    count, spacing = 40, 0.2
    position = rng.uniform(-0.5, 0.5, (count, 3))
    strength = rng.normal(0.0, 1e-2, (count, 3))
    core = rng.uniform(0.2, 0.3, count)
    case = vpm.VPMCase(
        name="kernels",
        directory=tmp_path,
        numerics=vpm.Numerics(
            compute_device="cpu",
            precision="f64",
            max_n_particles=count,
            time_step_size=1e-3,
            particle_kernel=name,
            induction=vpm.DirectInduction(),
            viscous=vpm.ViscousConfig.inviscid(),
        ),
        run=vpm.RunPlan(end_time=1e-3, initial_output=False),
        logging=vpm.LoggingConfig(console=False),
    )
    solver = vpm.VPMSolver(case)
    try:
        solver.add_vortex_particles(
            position=position,
            velocity=np.zeros((count, 3)),
            vortex_strength=strength,
            core_radius=core,
            particle_volume=np.full(count, spacing**3),
            kinematic_viscosity=np.zeros(count),
        )
        targets = rng.uniform(-0.8, 0.8, (25, 3))
        velocity, gradient = solver.physics.compute_target_velocity_and_gradient(
            solver.particles, targets
        )
    finally:
        solver.close()

    kernel = make_vortex_kernel(name)

    def reference(points):
        displacement = points[:, None] - position[None]
        return kernel.velocity_pair(displacement, strength[None], core, core).sum(axis=1)

    step = 1e-5
    exact = np.stack(
        [
            (reference(targets + step * e) - reference(targets - step * e)) / (2 * step)
            for e in np.eye(3)
        ],
        axis=-1,
    )
    np.testing.assert_allclose(velocity, reference(targets), rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(np.reshape(gradient, (-1, 3, 3)), exact, atol=1e-6)
