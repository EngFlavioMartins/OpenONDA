"""Slip-plane images of lattice deposits against the sum over every image."""

import numpy as np
import pytest

from openonda.core.slip_slab_images import add_slab_images, even_slab_field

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
