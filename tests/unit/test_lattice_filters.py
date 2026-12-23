"""Spectral closure and solenoidal projection of the vorticity lattice."""

import logging

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from openonda.core.slip_slab_images import add_slab_images
from openonda.vpm.numerics.lattice_transform import FourierArrays, LatticeTransform
from openonda.vpm.physics.diffusion.solenoidal_projection import SolenoidalLatticeProjection
from openonda.vpm.turbulence.spectral_cusp import SpectralCuspClosure

SPACING = 0.05
TIME_STEP = 0.02


def smooth_lattice(centre=(0.0, 0.0, 0.0), nodes=40):
    """Strength in m^3/s of a Gaussian swirl plus a gradient field, and the swirl alone."""
    axis = SPACING * (np.arange(nodes) - 0.5 * (nodes - 1))
    x, y, z = np.meshgrid(*(axis - c for c in centre), indexing="ij")
    envelope = np.exp(-(x**2 + y**2 + z**2) / (2.0 * (3.0 * SPACING) ** 2)) * SPACING**3
    swirl = np.stack([-y, x, 0.0 * z], axis=-1) * envelope[..., None]
    gradient = np.stack([x, y, z], axis=-1) * envelope[..., None]
    return (swirl + gradient).astype(np.float32), swirl


def slab_lattice(layers=6, ghosts=12):
    """Smooth random strengths between slip planes with all their images."""
    deposit = np.zeros((32, 32, layers + 2 * ghosts, 3))
    deposit[12:20, 12:20, ghosts:-ghosts] = np.random.default_rng(4).normal(size=(8, 8, layers, 3))
    deposit = SPACING**3 * gaussian_filter(deposit, (1.5, 1.5, 1.5, 0.0), mode="constant")
    origin = np.array([0.0, 0.0, (0.5 - ghosts) * SPACING])
    planes = (0.0, layers * SPACING)
    grid = add_slab_images(deposit, origin[2], SPACING, planes).astype(np.float32)
    return grid, origin, planes, ghosts


def test_projection_removes_the_gradient_part():
    grid, swirl = smooth_lattice()
    statistics = SolenoidalLatticeProjection().apply(grid, SPACING)
    assert 0.0 < statistics.longitudinal_fraction < 1.0
    assert np.abs(grid - swirl).max() < 0.02 * np.abs(swirl).max()


def test_projection_changes_only_the_support():
    grid, _ = smooth_lattice()
    before = grid.copy()
    support = np.linalg.norm(grid, axis=-1) > 0.1 * np.linalg.norm(grid, axis=-1).max()
    SolenoidalLatticeProjection().apply(grid, SPACING, support=support)
    assert np.array_equal(grid[~support], before[~support])
    assert not np.array_equal(grid[support], before[support])


def test_closure_leaves_a_resolved_field_and_keeps_the_total_strength():
    grid, swirl = smooth_lattice()
    grid = swirl.astype(np.float32)
    before = grid.copy()
    SpectralCuspClosure().apply(grid, SPACING, TIME_STEP)
    assert np.abs(grid - before).max() < 1.0e-5 * np.abs(before).max()

    rough = np.zeros_like(grid)
    rough[12:28, 12:28, 12:28] = SPACING**3 * np.random.default_rng(3).normal(size=(16, 16, 16, 3))
    total, energy = rough.sum(axis=(0, 1, 2), dtype=float), np.sum(rough**2)
    SpectralCuspClosure().apply(rough, SPACING, TIME_STEP)
    assert np.sum(rough**2) < 0.99 * energy
    scale = np.abs(rough).sum(dtype=float)
    assert np.allclose(rough.sum(axis=(0, 1, 2), dtype=float), total, atol=1.0e-5 * scale)


@pytest.mark.parametrize("name", ["closure", "projection"])
def test_filters_keep_the_images_between_slip_planes(name):
    grid, origin, planes, ghosts = slab_lattice()
    before = grid.copy()
    if name == "closure":
        SpectralCuspClosure().apply(grid, SPACING, TIME_STEP, origin=origin, slab_bounds=planes)
    else:
        SolenoidalLatticeProjection().apply(grid, SPACING, origin_z=origin[2], slab_bounds=planes)
    assert not np.allclose(grid, before, rtol=1.0e-3, atol=0.0)
    mirrored = grid[:, :, 2 * ghosts - 1 : ghosts - 1 : -1] * (-1.0, -1.0, 1.0)
    assert np.abs(grid[:, :, :ghosts] - mirrored).max() < 1.0e-5 * np.abs(grid).max()


def test_solid_nodes_stay_empty_and_leave_the_estimate():
    grid, _ = smooth_lattice()
    solid = np.zeros(grid.shape[:3], dtype=bool)
    solid[:20] = True
    grid[solid] = 0.0
    SpectralCuspClosure().apply(grid, SPACING, TIME_STEP, solid=solid)
    assert not grid[solid].any()
    assert grid[~solid].any()


def test_a_full_gpu_moves_the_filter_to_the_host(monkeypatch, caplog):
    def no_memory(*_, **__):
        raise MemoryError("out of memory")

    transform = LatticeTransform(use_cuda=False)
    transform._cuda = FourierArrays(np, no_memory, no_memory, np.asarray)
    transform._memory_errors = (MemoryError,)
    released = []
    monkeypatch.setattr(transform, "_release_device_memory", lambda: released.append(True))
    monkeypatch.setattr(logging.getLogger("openonda.vpm"), "propagate", True)
    expected, _ = smooth_lattice()
    grid = expected.copy()
    SpectralCuspClosure().apply(expected, SPACING, TIME_STEP)
    closure = SpectralCuspClosure()
    closure.transform = transform
    with caplog.at_level(logging.WARNING, logger="openonda.vpm"):
        closure.apply(grid, SPACING, TIME_STEP)
        closure.apply(grid.copy(), SPACING, TIME_STEP)
    assert np.array_equal(grid, expected)
    assert transform.host_fallbacks == len(released) == 2
    assert len(caplog.records) == 1
