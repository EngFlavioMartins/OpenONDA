"""Unit test of the weak-strength removal of the vorticity transfer."""

import numpy as np

from openonda.core.grid_connectivity import connected_grid_components
from openonda.coupler.transfer_lattice import redistribute_removed_strength, remove_weak_strengths


def test_removed_strength_moves_to_kept_nodes_of_its_fluid_region():
    """Each region keeps its total strength and no weak node becomes a particle."""
    shape = (20, 12, 10)
    strength = 1.0e-4 * np.random.default_rng(0).normal(size=(*shape, 3))
    strength[2:5, 3:6, 4] += 1.0
    strength[14:17, 3:6, 4] += 1.0
    links = np.zeros(shape, dtype=np.int64)
    links[9] = 1  # a wall between the x planes 9 and 10
    labels = connected_grid_components(
        np.linalg.norm(strength, axis=-1), np.zeros(shape, dtype=np.int8), links
    )
    flat = strength.reshape(-1, 3)
    retained, removed = remove_weak_strengths(flat, 1.0e-2)

    output = redistribute_removed_strength(
        removed, retained, shape, labels=labels, wall_crossing_links=links
    )

    kept = np.any(retained != 0.0, axis=1)
    assert not np.any(output[~kept])
    for region in (slice(None, 10), slice(10, None)):
        np.testing.assert_allclose(
            output.reshape(*shape, 3)[region].sum(axis=(0, 1, 2)),
            strength[region].sum(axis=(0, 1, 2)),
            rtol=1.0e-12,
        )


def test_removed_strength_stays_on_its_side_of_the_near_wall_layer():
    """Strength away from the wall passes the nearer near-wall node for one on its own side."""
    shape = (12, 1, 1)
    retained = np.zeros((12, 3))
    retained[1, 2] = retained[11, 2] = 1.0
    removed = np.zeros((12, 3))
    removed[4, 2] = 0.25
    near_wall = np.arange(12) < 3

    output = redistribute_removed_strength(removed, retained, shape, near_wall=near_wall)

    np.testing.assert_array_equal(output[[1, 4, 11], 2], [1.0, 0.0, 1.25])
