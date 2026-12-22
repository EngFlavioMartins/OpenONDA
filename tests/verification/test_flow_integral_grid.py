"""Flow integrals of lattice particles do not depend on where the lattice lies."""

import numpy as np
import pytest

from openonda.vpm.numerics.fourier_integrals import CartesianGrid, gaussian_fourier_integrals
from openonda.vpm.physics.evaluation import ParticleFieldEvaluation

SPACING = 0.05
SHAPE = (14, 11, 9)


def lattice_particles(offset, one_sided):
    """Random particle strengths on a lattice whose first node lies at ``offset`` cells."""
    nodes = np.argwhere(np.ones(SHAPE, dtype=bool))
    strength = np.random.default_rng(3).normal(size=(len(nodes), 3)) * SPACING**3
    if one_sided:
        # The strength-weighted centre then lies near one end of the particles
        strength *= np.exp(-2.0 * nodes[:, :1])
    return SPACING * (nodes + np.asarray(offset)), strength


def integrals(position, strength, grid):
    count = len(position)
    result = gaussian_fourier_integrals(
        position,
        strength,
        np.full(count, 1.05 * SPACING),
        np.full(count, SPACING**3),
        effective_viscosity=np.full(count, 1.0e-3),
        grid=grid,
        free_space=True,
    )
    return result.total_kinetic_energy, result.total_enstrophy


@pytest.mark.parametrize("one_sided", [False, True])
@pytest.mark.parametrize("offset", [(0.5, 0.5, 0.5), (0.3, -0.2, 7.45)])
def test_integrals_equal_those_with_the_particles_on_the_nodes(offset, one_sided):
    position, strength = lattice_particles(offset, one_sided)
    grid = ParticleFieldEvaluation._fit_fourier_grid(position, SPACING, vortex_strength=strength)
    first_node = position[0] - 6 * SPACING
    on_nodes = CartesianGrid(first_node, SPACING, tuple(n + 12 for n in SHAPE))
    # The two boxes differ in size, which moves the periodic enstrophy a little
    assert integrals(position, strength, grid) == pytest.approx(
        integrals(position, strength, on_nodes), rel=2.0e-3
    )
    # The deposit of every particle lies inside the grid
    index = (position - grid.origin) / SPACING
    assert index.min() > 1.0 - 1.0e-6
    assert np.all(index.max(axis=0) < np.array(grid.shape) - 2.0 + 1.0e-6)


def test_grid_follows_particles_off_a_lattice():
    position, strength = lattice_particles((0.0, 0.0, 0.0), False)
    position = position + np.random.default_rng(4).uniform(-0.4, 0.4, position.shape) * SPACING
    grid = ParticleFieldEvaluation._fit_fourier_grid(position, SPACING, vortex_strength=strength)
    moved = ParticleFieldEvaluation._fit_fourier_grid(
        position + 0.37 * SPACING, SPACING, None, strength
    )
    assert moved.origin - grid.origin == pytest.approx(np.full(3, 0.37 * SPACING), abs=1.0e-12)
