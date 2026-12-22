"""Wall mask, links and M4' corrections with and without the test for clear regions."""

import numpy as np
import pytest

from openonda.coupler.geometry import SolidBoundary, TriangulatedWall
from openonda.vpm.physics.diffusion import wall as wall_module

SPACING = 0.1
SHAPE = (30, 29, 28)
BOUNDS = np.array([-1.5, 1.5] * 3)
QUADS = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 4, 7, 3))


class _Lattice:
    """The parts of the diffusion lattice that the wall uses, with NumPy grids."""

    slip_slab_bounds = None
    TRANSFER_CHUNK = 1000

    def __init__(self):
        self.body_mask_grid = np.full(SHAPE, 7, dtype=np.int32)
        self.body_link_grid = np.full(SHAPE, 7, dtype=np.int32)
        self._buffer = np.empty(self.TRANSFER_CHUNK, dtype=np.int32)

    def grid_transfer_buffer(self, *_):
        return self._buffer

    def upload_scalar_chunk_kernel(self, field, buffer, start, count, _ny, _nz):
        field.reshape(-1)[start : start + count] = buffer[:count]


def _box_wall(half_size, tilt=0.0, *, solid_inside=True):
    signs = np.array([[x, y, z] for z in (-1, 1) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    rotation = np.array(
        [[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]]
    )
    corners = signs * np.asarray(half_size) @ rotation.T
    triangles = np.array(
        [corners[list(part)] for a, b, c, d in QUADS for part in ((a, b, c), (a, c, d))]
    )
    triangles = triangles[:, ::-1] if solid_inside else triangles
    return SolidBoundary((TriangulatedWall(triangles, BOUNDS),))


def _open_cylinder():
    angle = np.linspace(0.0, 2.0 * np.pi, 33)
    ring = 0.4 * np.column_stack((np.cos(angle), np.sin(angle)))
    ring[-1] = ring[0]
    triangles = []
    for start, end in zip(ring[:-1], ring[1:], strict=True):
        a, b = (*start, BOUNDS[4]), (*end, BOUNDS[4])
        c, d = (*end, BOUNDS[5]), (*start, BOUNDS[5])
        triangles += [[a, c, b], [a, d, c]]
    return SolidBoundary((TriangulatedWall(np.array(triangles), BOUNDS),))


WALLS = {
    "thin plate": lambda: _box_wall((0.7, 0.5, 0.02), 0.6),
    "box": lambda: _box_wall((0.5, 0.4, 0.3), 0.2),
    "walls around the fluid": lambda: _box_wall((1.1, 1.0, 0.9), solid_inside=False),
    "cylinder between two bounds": _open_cylinder,
}


def _wall_data(boundary, clear_of_solid):
    lattice = _Lattice()
    wall = wall_module.BodyWall(lattice)
    wall.configure_body_classifier(
        boundary.contains,
        revision=boundary.revision,
        segments_cross_wall=boundary.segments_cross_wall,
        clear_of_solid=clear_of_solid,
    )
    origin = np.array([-1.43, -1.41, -1.38], dtype=np.float32)
    wall.prepare_mask(origin, SPACING, *SHAPE)
    position = np.random.default_rng(2).uniform(-1.1, 1.1, size=(4000, 3)).astype(np.float32)
    position = position[~wall.interior_at_particles(position)]
    strength = np.random.default_rng(3).normal(size=position.shape).astype(np.float32)
    nodes, values, _ = wall.compute_m4_wall_corrections(
        position, strength, origin, SPACING, SHAPE, 1.0
    )
    return lattice.body_mask_grid, lattice.body_link_grid, nodes, values


@pytest.mark.parametrize("name", WALLS)
def test_skipping_clear_regions_changes_nothing(name, monkeypatch):
    monkeypatch.setattr(wall_module.ti, "sync", lambda: None)
    boundary = WALLS[name]()
    reduced = _wall_data(boundary, boundary.clear_of_solid)
    complete = _wall_data(boundary, None)
    assert np.any(complete[0]) or np.any(complete[1])
    for fast, full in zip(reduced, complete, strict=True):
        assert np.array_equal(fast, full)


@pytest.mark.parametrize("name", WALLS)
def test_no_solid_within_the_distance_of_a_clear_point(name):
    boundary = WALLS[name]()
    rng = np.random.default_rng(4)
    points = rng.uniform(-1.5, 1.5, size=(5000, 3))
    distance = 0.2
    clear = points[boundary.clear_of_solid(points, distance)]
    step = rng.normal(size=clear.shape)
    step *= distance * rng.uniform(size=(len(clear), 1)) / np.linalg.norm(step, axis=1)[:, None]
    assert not np.any(boundary.contains(clear + step))
    if name != "walls around the fluid":
        assert len(clear) > 0.5 * len(points)
