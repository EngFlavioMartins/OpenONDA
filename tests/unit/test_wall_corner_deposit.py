"""Deposit of a particle in a corner between two walls, a full spacing from the open nodes."""

import numpy as np
import pytest

from openonda.core.lattice_box import LatticeBox
from openonda.core.m4_kernel import m4_prime
from openonda.vpm.physics.diffusion.wall import BodyWall

SPACING = 0.1
CEILING, SIDE = -0.02, 0.05  # m, the walls: solid above in z and below in y
STRENGTH = np.array([[1.0, -2.0, 0.5]])


class _Lattice:
    slip_slab_bounds = None


@pytest.fixture
def corner():
    wall = BodyWall(_Lattice())
    wall.configure_body_classifier(
        lambda points: (points[:, 2] > CEILING) | (points[:, 1] < SIDE),
        segments_cross_wall=lambda starts, ends: np.zeros(len(starts), dtype=bool),
    )
    return wall


@pytest.mark.parametrize("height", [0.001, 0.01, 0.05])
def test_a_particle_in_a_corner_keeps_its_strength_and_first_moments(corner, height):
    box = LatticeBox(np.full(3, -1.0), SPACING, (21, 21, 21))
    point = np.array([[0.02, SIDE + height, CEILING - 0.001]])
    nodes, values, budget = corner.compute_m4_wall_corrections(point, STRENGTH, box)

    positions = box.positions(box.indices(np.arange(np.prod(box.shape))))
    weight = np.prod(m4_prime((positions - point) / SPACING), axis=1)
    deposit = weight[:, None] * STRENGTH
    np.add.at(deposit, nodes, values)
    deposit[corner.contains(positions)] = 0.0

    assert budget["expanded_support_particles"] == 1 and budget["fallback_particles"] == 0
    np.testing.assert_allclose(deposit.sum(axis=0), STRENGTH[0], rtol=1e-6)
    np.testing.assert_allclose((positions - point).T @ deposit, 0.0, atol=1e-6 * SPACING)
    assert np.abs(deposit[:, 0]).sum() <= 2.0


def test_one_log_line_counts_the_particles_that_need_their_near_nodes(corner, caplog):
    box = LatticeBox(np.full(3, -1.0), SPACING, (21, 21, 21))
    points = np.array([[x, SIDE + 0.001, CEILING - 0.001] for x in (0.02, 0.33, 0.47)])
    with caplog.at_level("INFO", logger="openonda.vpm"):
        corner.compute_m4_wall_corrections(points, np.repeat(STRENGTH, 3, axis=0), box)
    (message,) = caplog.messages
    assert "3, the first at (0.0200, 0.0510, -0.0210) m" in message
