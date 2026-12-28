"""Closed-form image rows and FFT blocks of the slab image field on the CPU."""

import math

import numpy as np
import pytest

from openonda.vpm.physics.induction.gaussian_mesh.host_fields import (
    GaussianHostImageFields,
    _image_tail_completion,
)
from openonda.vpm.physics.induction.gaussian_mesh.planning import CHANNEL_DERIVATIVES


def _point_kernel(points):
    """Return the nine kernel channels of a source without a core, summed over ``points``."""
    r = np.linalg.norm(points, axis=1)
    channels = []
    for (axis, derivative), *_ in CHANNEL_DERIVATIVES:
        if derivative < 0:
            value = -points[:, axis] / r**3
        else:
            value = 3.0 * points[:, axis] * points[:, derivative] / r**5
            value -= (axis == derivative) / r**3
        channels.append(math.fsum(value) / (4.0 * math.pi))
    return np.array(channels)


@pytest.mark.parametrize("gap", [1.5, 4.0])
def test_closed_form_rows_stay_within_their_bound(gap):
    rx, ry, period, rows = 0.4, -0.3, 2.0, 4000
    above, below = gap, -1.3 * gap
    closed = np.zeros(9)
    _image_tail_completion(closed, rx, ry, above, below, period)
    # Rows summed one by one, and the closed form for the far rest.
    j = np.arange(rows) + 0.5
    z = np.concatenate((above + period * j, below - period * j))
    summed = _point_kernel(np.column_stack((np.full_like(z, rx), np.full_like(z, ry), z)))
    _image_tail_completion(summed, rx, ry, above + rows * period, below - rows * period, period)
    error = np.abs(closed - summed)
    bound = period**3 / (64.0 * math.pi) * (1.0 / above**5 + 1.0 / abs(below) ** 5)
    gradient_bound = (
        5.0 * math.sqrt(2.0) * period**3 / (64.0 * math.pi) * (above**-6 + abs(below) ** -6)
    )
    assert np.linalg.norm(error[:3]) <= bound
    assert np.linalg.norm(error[3:]) <= gradient_bound
    assert np.linalg.norm(error) > 0.0


def test_small_blocks_give_the_field_of_one_block():
    rng = np.random.default_rng(3)
    position = rng.uniform(-1.0, 1.0, (120, 3)) * (0.6, 0.6, 0.5)
    strength, core = rng.normal(0.0, 1.0e-3, (120, 3)), rng.uniform(0.05, 0.08, 120)
    targets = rng.uniform(-1.0, 1.0, (50, 3)) * (0.7, 0.7, 0.5)
    images = [(k, odd) for k in range(-2, 3) for odd in (False, True) if (k, odd) != (0, False)]

    def evaluate(scratch_bytes, correction_bytes):
        field = GaussianHostImageFields(
            position,
            strength,
            core,
            targets,
            zmin=-0.5,
            zmax=0.5,
            tau=0.16,
            spacing=0.05,
            cutoff=0.9,
            order=8,
            dtype="float64",
            correction_dtype="float64",
            max_scratch_bytes=scratch_bytes,
            max_correction_bytes=correction_bytes,
            max_plan_bytes=2**20,
            complete_image_tail=True,
        )
        field.prepare(images)
        assert field.can_evaluate_targets(targets)
        velocity, gradient, _ = field.evaluate_prepared(targets)
        field.close()
        return velocity, gradient

    whole, parts = evaluate(2**31, 2**28), evaluate(24 * 2**20, 2**14)
    for one, blocks in zip(whole, parts, strict=True):
        assert np.allclose(one, blocks, rtol=0.0, atol=1.0e-12 * np.abs(one).max())
