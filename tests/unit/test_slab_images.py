"""Slip-plane images of lattice deposits against the sum over every image."""

import numpy as np
import pytest

from openonda.core.slip_slab_images import (
    add_slab_images,
    even_slab_field,
    fold_into_slab,
    onto_slab_planes,
)
import openonda.vpm as vpm

SPACING = 0.1


@pytest.mark.parametrize("layers", [1, 2, 5, 40])
def test_images_equal_the_sum_over_reflections_and_translations(layers):
    ghosts = 4
    planes = (0.0, layers * SPACING)
    count = layers + 2 * ghosts
    origin = (0.5 - ghosts) * SPACING
    deposit = np.random.default_rng(layers).normal(size=(3, 2, count, 3))
    expected = np.zeros_like(deposit)
    node = np.arange(count) - ghosts
    for target, k in enumerate(node):
        for source, m in enumerate(node):
            if (k - m) % (2 * layers) == 0:
                expected[:, :, target] += deposit[:, :, source]
            if (k + m + 1) % (2 * layers) == 0:
                expected[:, :, target] += deposit[:, :, source] * (-1.0, -1.0, 1.0)
    images = add_slab_images(deposit, origin, SPACING, planes)
    assert np.allclose(images, expected, rtol=0.0, atol=1.0e-13)


def test_even_field_mirrors_the_physical_layers():
    layers, ghosts = 6, 3
    values = np.random.default_rng(5).normal(size=(2, layers + 2 * ghosts))
    field = even_slab_field(values, (0.5 - ghosts) * SPACING, SPACING, (0.0, layers * SPACING))
    physical = values[:, ghosts:-ghosts]
    assert np.array_equal(field[:, ghosts:-ghosts], physical)
    assert np.array_equal(field[:, :ghosts], physical[:, :ghosts][:, ::-1])
    assert np.array_equal(field[:, -ghosts:], physical[:, -ghosts:][:, ::-1])


def test_round_off_past_a_plane_is_removed():
    planes = (-0.15, 0.15)
    # The nearest single-precision number to 0.15 is larger than it
    position = np.zeros((5, 3), dtype=np.float32)
    position[:, 2] = (-0.15, 0.15, 0.15 + 3.0e-8, 0.1, 0.16)
    moved = onto_slab_planes(position, planes)
    z = moved[:, 2].astype(np.float64)
    assert np.all(np.abs(z[:3]) < 0.15) and np.allclose(np.abs(z[:3]), 0.15, atol=2.0e-8)
    assert np.array_equal(moved[3:], position[3:])
    inside = position[3:4]
    assert onto_slab_planes(inside, planes) is inside


def test_particles_stored_on_a_plane_are_accepted(tmp_path):
    spacing, planes = 0.1, (-0.15, 0.15)
    rng = np.random.default_rng(0)
    count = 40
    position = rng.uniform(-0.3, 0.3, (count, 3))
    position[:, 2] = np.resize((*np.float32(planes), 0.0), count)
    solver = vpm.VPMSolver(
        vpm.VPMCase(
            name="slab",
            directory=tmp_path,
            numerics=vpm.Numerics(
                compute_device="cpu",
                max_n_particles=count,
                time_step_size=0.02,
                induction=vpm.SlipSlabInduction(
                    vpm.DirectInduction(), z_min=planes[0], z_max=planes[1]
                ),
                viscous=vpm.ViscousConfig.cs(kinematic_viscosity=0.0, particle_spacing=spacing),
            ),
            run=vpm.RunPlan(end_time=0.02, initial_output=False),
            logging=vpm.LoggingConfig(console=False),
        )
    )
    try:
        solver.add_vortex_particles(
            position=position,
            velocity=np.zeros((count, 3)),
            vortex_strength=rng.normal(scale=1.0e-2, size=(count, 3)),
            core_radius=np.full(count, 1.2 * spacing),
            particle_volume=np.full(count, spacing**3),
            kinematic_viscosity=np.zeros(count),
        )
        solver.advance()
        assert np.abs(solver.particle_position[:, 2]).max() < planes[1] + 1.0e-6
    finally:
        solver.close()


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_a_random_walk_across_a_slip_plane_continues_as_that_of_the_image(tmp_path, precision):
    planes = (-0.05, 0.05)
    count = 200
    rng = np.random.default_rng(1)
    position = np.column_stack((rng.uniform(-1.0, 1.0, (count, 2)), rng.uniform(*planes, count)))
    # Weak particles leave the walk as the only displacement
    vortex_strength = 1.0e-12 * rng.normal(size=(count, 3))
    end = {}
    for name, induction in (
        ("free", vpm.DirectInduction()),
        ("slab", vpm.SlipSlabInduction(vpm.DirectInduction(), z_min=planes[0], z_max=planes[1])),
    ):
        solver = vpm.VPMSolver(
            vpm.VPMCase(
                name=name,
                directory=tmp_path,
                numerics=vpm.Numerics(
                    compute_device="cpu",
                    precision=precision,
                    max_n_particles=count,
                    time_step_size=0.1,
                    induction=induction,
                    viscous=vpm.ViscousConfig.rwm(
                        kinematic_viscosity=0.1, particle_spacing=SPACING
                    ),
                ),
                run=vpm.RunPlan(end_time=0.1, initial_output=False),
                logging=vpm.LoggingConfig(console=False),
            )
        )
        solver.add_vortex_particles(
            position=position,
            velocity=np.zeros((count, 3)),
            vortex_strength=vortex_strength,
            core_radius=np.full(count, SPACING),
            particle_volume=np.full(count, SPACING**3),
            kinematic_viscosity=np.full(count, 0.1),
        )
        solver.advance()
        end[name] = solver.particle_position, solver.particle_vortex_strength
        solver.close()
    folded_position, folded_strength = fold_into_slab(*end["free"], planes)
    assert np.count_nonzero(np.abs(end["free"][0][:, 2]) > planes[1]) > count / 2
    assert np.allclose(end["slab"][0], folded_position, rtol=0.0, atol=1.0e-6)
    assert np.allclose(end["slab"][1], folded_strength, rtol=1.0e-6)
