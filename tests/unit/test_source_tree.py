"""Shape of the cells of the particle tree."""

import numpy as np
import pytest
import taichi as ti

from openonda.vpm.physics.induction.treecode.lbvh import TaichiTreecode

N_PARTICLES = 8000


@pytest.fixture
def tree():
    ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR, offline_cache=False)
    yield TaichiTreecode(N_PARTICLES, "gaussian", hierarchy_only=True)
    ti.reset()


@pytest.mark.parametrize(
    "sides",
    [(2.0, 2.0, 2.0), (16.0, 0.7, 0.7), (0.7, 0.7, 16.0), (4.0, 4.0, 0.5)],
    ids=["cube", "wake along x", "wake along z", "sheet"],
)
def test_cells_are_close_to_cubes_in_a_box_of_any_shape(tree, sides):
    """The FMM needs several times more cell pairs when its cells are long and thin."""
    rng = np.random.default_rng(1)
    position = ti.Vector.field(3, ti.f32, N_PARTICLES)
    position.from_numpy((rng.uniform(0.0, 1.0, (N_PARTICLES, 3)) * sides).astype(np.float32))
    vortex_strength = ti.Vector.field(3, ti.f32, N_PARTICLES)
    vortex_strength.fill(1.0)
    core_radius = ti.field(ti.f32, N_PARTICLES)
    core_radius.fill(0.05)
    tree.build(position, vortex_strength, core_radius, N_PARTICLES)
    # Cells with fewer particles have a random shape, larger ones that of the box
    count = tree.node_particle_count.to_numpy()
    small = (count > 32) & (count <= 128)
    cell_sides = (tree._node_aabb_max.to_numpy() - tree._node_aabb_min.to_numpy())[small]
    assert np.median(cell_sides.max(axis=1) / cell_sides.min(axis=1)) < 3.0
