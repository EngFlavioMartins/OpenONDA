"""Unit tests of the vorticity transfer on the lattice: moments, blending, walls and budget."""

from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from openonda.coupler.config import CouplerConfig
from openonda.coupler.fvm_budget import check_fvm_budget, fvm_budget
from openonda.coupler.fvm_target import FVMTargetStrength
from openonda.coupler.geometry import SolidBoundary, TriangulatedWall
from openonda.coupler.interpolation import FVMVelocityInterpolator
from openonda.coupler.lattice_transfer import blend_lattice_strength, transfer_on_lattice
from openonda.coupler.transfer_lattice import (
    BlendingProfile,
    blending_weight,
    build_transfer_lattice,
    scatter_m4_prime_to_lattice,
)
from openonda.coupler.transfer_result import ParticleSetBalance, TransferResult
from openonda.coupler.vortex_moments import correct_vortex_moments, cross, vortex_moments
from openonda.vpm.physics.diffusion.wall import BodyWall

SPACING = 0.1
FVM_BOUNDS = np.array([-1.2, 1.2, -1.2, 1.2, -1.2, 1.2])
REGION = np.array([-0.9, 0.9, -0.9, 0.9, -0.9, 0.9])
PROFILE = BlendingProfile(start_depth=0.1, end_depth=0.3)
FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 4, 7, 3))
CORNERS = np.array([[x, y, z] for z in (-1, 1) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def _box_wall(half_size):
    """Return the walls of a box about the origin, seen from the fluid outside it."""
    corners = CORNERS * np.asarray(half_size)
    triangles = [corners[list(t)] for a, b, c, d in FACES for t in ((c, b, a), (d, c, a))]
    return SolidBoundary((TriangulatedWall(np.array(triangles), FVM_BOUNDS),))


def _wall_correction(walls, slip_planes=None):
    """Return the correction of the M4' deposits next to walls, as the solver makes it."""
    lattice = SimpleNamespace(slip_slab_bounds=slip_planes, particle_spacing=SPACING)
    body_wall = BodyWall(lattice)
    body_wall.configure_body_classifier(
        walls.contains,
        query_bounds=walls.bounds,
        segments_cross_wall=walls.segments_cross_wall,
        clear_of_solid=walls.clear_of_solid,
    )
    return partial(body_wall.compute_m4_wall_corrections, wall_fallback_limit=1.0)


def _lattice(walls=None, *, slip_planes=False, bounds=REGION, profile=PROFILE):
    return build_transfer_lattice(
        bounds,
        FVM_BOUNDS,
        SPACING,
        anchor=np.array([0.05, 0.05, 0.05]),
        remeshing_extension_length=0.2,
        profile=profile,
        slip_planes=slip_planes,
        walls=walls,
        wall_scatter_correction=None if walls is None else _wall_correction(walls),
    )


def _transfer(lattice, position, strength, fvm_strength, *, threshold=0.0, in_solid=None):
    return transfer_on_lattice(
        position,
        strength,
        lattice,
        fvm_strength,
        in_solid=np.zeros(len(position), dtype=bool) if in_solid is None else in_solid,
        position_dtype=np.dtype(np.float64),
        replacement_threshold=threshold,
        surface_threshold=threshold,
    )


def _swirl(points):
    """Return the velocity of a smooth vortex along z at points, and its gradient."""
    x, y = points[:, 0], points[:, 1]
    decay = np.exp(-4.0 * (x**2 + y**2))
    velocity = np.column_stack((-y * decay, x * decay, np.zeros(len(points))))
    gradient = np.zeros((len(points), 3, 3))
    gradient[:, 0, 0] = 8.0 * x * y * decay
    gradient[:, 1, 0] = (8.0 * y**2 - 1.0) * decay
    gradient[:, 0, 1] = (1.0 - 8.0 * x**2) * decay
    gradient[:, 1, 1] = -8.0 * x * y * decay
    return velocity, gradient


def _cells(walls=None):
    axis = np.arange(-1.16, 1.2, 0.08)
    cells = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    return cells if walls is None else cells[~walls.contains(cells, include_boundary=True)]


def _target(lattice, cells, walls=None):
    interpolator = FVMVelocityInterpolator(
        cells, cKDTree(cells), neighbour_count=4, solid_boundary=walls
    )
    return FVMTargetStrength(lattice, interpolator, walls)


@pytest.fixture
def particles():
    """Particles on both sides of the transfer surface, off the nodes."""
    generator = np.random.default_rng(1)
    return generator.uniform(-1.09, 1.09, (400, 3)), generator.normal(size=(400, 3))


def test_moments_are_those_of_a_vortex_ring():
    """A ring of circulation C and radius R has the impulse ``C pi R^2`` along its axis."""
    circulation, radius = 2.0, 0.5
    angle = np.linspace(0.0, 2.0 * np.pi, 400, endpoint=False)
    ring = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(400)))
    tangent = np.column_stack((-np.sin(angle), np.cos(angle), np.zeros(400)))
    strength = circulation * radius * (2.0 * np.pi / 400) * tangent
    moments = vortex_moments(radius * ring, strength)
    np.testing.assert_allclose(moments.total_vortex_strength, 0.0, atol=1.0e-14)
    np.testing.assert_allclose(
        moments.linear_impulse, [0.0, 0.0, circulation * np.pi * radius**2], atol=1.0e-13
    )
    np.testing.assert_allclose((moments - moments + moments).norms(), moments.norms())


def test_cross_equals_numpy_with_broadcasting(particles):
    position, strength = particles
    np.testing.assert_array_equal(cross(position, strength), np.cross(position, strength))
    np.testing.assert_array_equal(cross(position[0], strength), np.cross(position[0], strength))


@pytest.mark.parametrize("offset", [0.0, 100.0])
def test_moment_correction_restores_both_moments(particles, offset):
    position, strength = particles[0] + offset, particles[1]
    target = vortex_moments(position, strength)
    disturbed = strength * 0.97
    volume = np.full(len(position), SPACING**3)
    corrected = correct_vortex_moments(position, disturbed, target, volume)
    left = (target - vortex_moments(position, corrected)).norms()
    before = (target - vortex_moments(position, disturbed)).norms()
    scale = np.linalg.norm(strength, axis=1).sum()
    assert left[0] <= 1.0e-14 * scale
    assert left[1] <= 1.0e-14 * scale * (1.0 + offset)
    assert before[0] > 1.0e-4 * scale


def test_moment_correction_leaves_exact_strengths_alone(particles):
    volume = np.full(len(particles[0]), SPACING**3)
    corrected = correct_vortex_moments(*particles, vortex_moments(*particles), volume)
    assert corrected is particles[1]


def test_moment_correction_needs_particles_that_span_a_plane():
    line = np.column_stack((np.arange(4.0), np.zeros(4), np.zeros(4)))
    target = vortex_moments(line, np.ones((4, 3)))
    with pytest.raises(np.linalg.LinAlgError, match="ill-conditioned"):
        correct_vortex_moments(line, np.zeros((4, 3)), target, np.ones(4))
    with pytest.raises(ValueError, match="at least two"):
        correct_vortex_moments(line[:1], np.zeros((1, 3)), target, np.ones(1))


def test_blending_weight_rises_below_the_transfer_surface():
    depth = np.array([-0.1, 0.0, 0.1, 0.2, 0.3, 0.8])
    np.testing.assert_allclose(PROFILE.weight(depth), [0.0, 0.0, 0.0, 0.5, 1.0, 1.0])
    np.testing.assert_array_equal(BlendingProfile(0.0, 0.0).weight(depth), depth > 0.0)
    band = BlendingProfile(0.1, 0.3, band_weight=0.4, band_depth=0.5)
    np.testing.assert_allclose(
        band.weight(np.array([0.1, 0.2, 0.3, 0.5, 0.6, 0.7])), [0.0, 0.2, 0.4, 0.4, 0.7, 1.0]
    )


def test_slip_planes_do_not_lower_the_weight():
    points = np.array([[0.0, 0.0, 0.89], [0.0, 0.0, 0.91], [0.85, 0.0, 0.0]])
    np.testing.assert_array_equal(blending_weight(points, REGION, PROFILE), [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(
        blending_weight(points, REGION, PROFILE, slip_planes=True), [1.0, 0.0, 0.0]
    )


def test_lattice_covers_the_support_of_every_remeshed_particle():
    lattice = _lattice()
    box = lattice.box
    offset = (box.origin - 0.05) / SPACING
    np.testing.assert_allclose(offset, np.rint(offset), atol=1.0e-12)
    first, last = lattice.positions.min(axis=0), lattice.positions.max(axis=0)
    assert np.all(first <= lattice.remeshing_region_bounds[::2] - 2.0 * SPACING + 1.0e-12)
    assert np.all(last >= lattice.remeshing_region_bounds[1::2] + 2.0 * SPACING - 1.0e-12)
    assert np.all(lattice.in_fluid)
    assert not np.any(lattice.blending_weight[~lattice.in_fvm_domain])


def test_nodes_beyond_slip_planes_hold_no_particle():
    lattice = _lattice(slip_planes=True)
    beyond = np.abs(lattice.positions[:, 2]) > 0.9
    assert np.any(beyond)
    np.testing.assert_array_equal(lattice.in_fluid, ~beyond)
    assert not np.any(lattice.fluid_weight[beyond])
    assert lattice.slip_planes == (-0.9, 0.9)


def test_links_and_shell_moves_do_not_cross_a_thin_plate():
    """A plate thinner than the spacing holds no node; each of its sides keeps its strength."""
    walls = _box_wall((0.02, 0.6, 0.6))
    lattice = _lattice(walls)
    assert not np.any(lattice.in_solid)
    links = lattice.wall_crossing_links.reshape(-1)
    beside = np.abs(lattice.positions[:, 0] + 0.05) < 1.0e-9
    over_plate = beside & np.all(np.abs(lattice.positions[:, 1:]) < 0.6, axis=1)
    assert np.all(links[over_plate] & 1)
    clear = beside & np.any(np.abs(lattice.positions[:, 1:]) > 0.7, axis=1)
    assert not np.any(links[clear])


def test_shell_strength_moves_to_the_nearest_fluid_nodes():
    walls = _box_wall((0.38, 0.38, 0.38))
    lattice = _lattice(walls)
    strength = np.zeros_like(lattice.positions)
    strength[lattice.in_shell, 2] = 1.0
    moved, relocated, dropped = lattice.move_shell_strength(strength)
    assert (relocated, dropped) == (np.count_nonzero(lattice.in_shell), 0.0)
    assert not np.any(moved[lattice.in_solid])
    np.testing.assert_allclose(moved.sum(axis=0), strength.sum(axis=0), rtol=1.0e-13)
    receivers = np.flatnonzero(moved[:, 2])
    distance = walls.signed_distance_near(lattice.positions[receivers], 1.0)
    assert np.all((distance > 0.0) & (distance < SPACING))
    # The cube and the lattice have the same symmetry planes.
    grid = moved[:, 2].reshape(lattice.box.shape)
    for mirrored in (grid[::-1], grid[:, ::-1], grid.transpose(2, 1, 0)):
        np.testing.assert_allclose(grid, mirrored, atol=1.0e-12)


def test_scatter_keeps_particles_on_nodes_and_the_moments_of_the_others(particles):
    lattice = _lattice()
    nodes = np.flatnonzero(np.all(np.abs(lattice.positions) < 0.5, axis=1))[[0, 300]]
    on_nodes = scatter_m4_prime_to_lattice(
        lattice.positions[nodes], np.eye(3)[:2], lattice, position_dtype=np.dtype(np.float32)
    )
    np.testing.assert_array_equal(np.flatnonzero(on_nodes.any(axis=1)), nodes)
    np.testing.assert_array_equal(on_nodes[nodes], np.eye(3)[:2])

    position, strength = particles
    spread = scatter_m4_prime_to_lattice(
        position, strength, lattice, position_dtype=np.dtype(np.float64)
    )
    error = vortex_moments(lattice.positions, spread) - vortex_moments(position, strength)
    np.testing.assert_allclose(error.norms(), 0.0, atol=1.0e-10)


def test_scatter_refuses_particles_that_the_lattice_cannot_take():
    outside = np.array([[1.2, 0.0, 0.0]])
    with pytest.raises(ValueError, match="inside the remeshing region"):
        scatter_m4_prime_to_lattice(
            outside, np.ones((1, 3)), _lattice(), position_dtype=np.dtype(np.float64)
        )
    lattice = replace(_lattice(_box_wall((0.38, 0.38, 0.38))), wall_scatter_correction=None)
    with pytest.raises(ValueError, match="need a wall correction"):
        scatter_m4_prime_to_lattice(
            np.array([[0.7, 0.0, 0.0]]),
            np.ones((1, 3)),
            lattice,
            position_dtype=np.dtype(np.float64),
        )
    with pytest.raises(ValueError, match="cannot resolve"):
        scatter_m4_prime_to_lattice(
            np.array([[0.7, 0.0, 0.0]]), np.ones((1, 3)), lattice, position_dtype=np.dtype("f2")
        )


def test_blend_is_exact_where_one_side_has_the_whole_weight(particles):
    first, second = particles[1][:3] * 1.0e8, particles[1][3:6] * 1.0e-8
    blended = blend_lattice_strength(first, second, np.array([0.0, 0.25, 1.0]))
    np.testing.assert_array_equal(blended[0], first[0])
    np.testing.assert_allclose(blended[1], 0.75 * first[1] + 0.25 * second[1])
    np.testing.assert_array_equal(blended[2], second[2])


def test_transfer_replaces_the_inner_vorticity_and_keeps_the_outer_wake(particles):
    lattice = _lattice()
    position, strength = particles
    position = np.concatenate((position, [[2.0, 0.0, 0.0]]))
    strength = np.concatenate((strength, [[1.0, 2.0, 3.0]]))
    fvm_strength = np.random.default_rng(2).normal(size=lattice.positions.shape)
    result = _transfer(lattice, position, strength, fvm_strength)

    np.testing.assert_array_equal(result.kept_rows, [400])
    assert (result.remeshed_count, result.merged_count) == (400, 0)
    new = np.zeros_like(lattice.positions)
    nodes = lattice.box.flat(np.rint(lattice.box.coordinates(result.position)).astype(int))
    new[nodes] = result.vortex_strength
    spread = scatter_m4_prime_to_lattice(
        position[:-1], strength[:-1], lattice, position_dtype=np.dtype(np.float64)
    )
    inner, outer = lattice.blending_weight == 1.0, lattice.blending_weight == 0.0
    np.testing.assert_allclose(new[inner], fvm_strength[inner], atol=1.0e-12)
    np.testing.assert_allclose(new[outer], spread[outer], atol=1.0e-12)
    assert result.dropped_particle_fraction == 0.0
    assert result.budget.relative_error < 1.0e-12


def test_transfer_conserves_strength_and_impulse_after_removing_weak_nodes(particles):
    lattice = _lattice()
    fvm_strength = np.random.default_rng(2).normal(size=lattice.positions.shape)
    result = _transfer(lattice, *particles, fvm_strength, threshold=1.0)
    assert result.removed_node_count > 100
    assert 0.0 < result.removed_fraction < 1.0
    error = result.moments - vortex_moments(result.position, result.vortex_strength)
    np.testing.assert_allclose(error.norms()[:2], 0.0, atol=1.0e-9)
    uncorrected = result.moments - result.uncorrected_moments
    assert uncorrected.norms()[1] > 1.0e-6


def test_kept_particles_on_a_transferred_node_are_merged():
    """The M4' support reaches two nodes beyond the remeshing region."""
    lattice = _lattice()
    beyond = np.array([1.15, 0.05, 0.05])
    position = np.array([[1.08, 0.05, 0.05], beyond, beyond + [0.0, 0.5, 0.0]])
    strength = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 5.0], [0.0, 0.0, 7.0]])
    result = _transfer(lattice, position, strength, np.zeros_like(lattice.positions))
    np.testing.assert_array_equal(result.kept_rows, [2])
    assert result.merged_count == 1
    assert result.vortex_strength.sum(axis=0)[2] == pytest.approx(6.0)
    on_node = np.all(np.isclose(result.position, beyond), axis=1)
    assert result.vortex_strength[on_node, 2] > 5.0


def test_particles_in_the_solid_are_dropped_and_those_beyond_a_slip_plane_are_an_error():
    walls = _box_wall((0.38, 0.38, 0.38))
    lattice = _lattice(walls)
    position = np.array([[0.0, 0.0, 0.0], [0.7, 0.0, 0.0]])
    result = _transfer(
        lattice,
        position,
        np.ones((2, 3)),
        np.zeros_like(lattice.positions),
        in_solid=walls.contains(position),
    )
    assert result.solid_particle_l1 == pytest.approx(np.sqrt(3.0))
    assert not np.any(walls.contains(result.position))
    planar = _lattice(slip_planes=True)
    with pytest.raises(RuntimeError, match="beyond a slip plane"):
        _transfer(
            planar, np.array([[0.0, 0.0, 0.95]]), np.ones((1, 3)), np.zeros_like(planar.positions)
        )


def test_slip_planes_keep_the_strength_of_a_columnar_vortex():
    """Deposits beyond a plane come back as those of the mirrored particles."""
    lattice = _lattice(slip_planes=True)
    z = np.arange(-0.885, 0.9, 0.01)
    position = np.column_stack((np.full(len(z), 0.02), np.full(len(z), 0.97), z))
    strength = np.column_stack((np.zeros((len(z), 2)), np.full(len(z), 0.1)))
    result = _transfer(lattice, position, strength, np.zeros_like(lattice.positions))
    outer = result.position[:, 1] > 0.8
    assert np.all(np.abs(result.position[:, 2]) <= 0.9)
    total = result.vortex_strength[outer].sum(axis=0)
    np.testing.assert_allclose(total, strength.sum(axis=0), atol=1.0e-12)


def test_fvm_target_of_a_uniform_stream_is_zero():
    lattice, cells = _lattice(), _cells()
    velocity = np.tile([1.0, 2.0, -3.0], (len(cells), 1))
    strength = _target(lattice, cells).evaluate(velocity, np.zeros((len(cells), 3, 3)))
    np.testing.assert_allclose(strength, 0.0, atol=1.0e-14)


def test_fvm_target_holds_the_vorticity_of_each_lattice_cube():
    lattice, cells = _lattice(), _cells()
    strength = _target(lattice, cells).evaluate(*_swirl(cells))
    squared = np.sum(lattice.positions[:, :2] ** 2, axis=1)
    expected = np.zeros_like(strength)
    expected[:, 2] = 2.0 * (1.0 - 4.0 * squared) * np.exp(-4.0 * squared) * lattice.particle_volume
    inner = lattice.blending_weight == 1.0
    np.testing.assert_allclose(strength[inner], expected[inner], atol=0.04 * SPACING**3)


def test_fvm_target_of_a_moving_solid_equals_its_own_vorticity():
    """The cubes in a body that turns with the rate W hold the strength ``2 W h^3``."""
    walls = _box_wall((0.45, 0.45, 0.45))
    lattice, cells = _lattice(walls), _cells(walls)
    rate = np.array([0.0, 0.0, 1.5])

    def solid_velocity(points):
        return np.cross(rate, points)

    gradient = np.zeros((len(cells), 3, 3))
    gradient[:, 0, 1], gradient[:, 1, 0] = rate[2], -rate[2]
    strength = _target(lattice, cells, walls).evaluate(
        solid_velocity(cells), gradient, solid_velocity
    )
    inside = np.all(np.abs(lattice.positions) < 0.3, axis=1)
    expected = np.tile(2.0 * rate * lattice.particle_volume, (inside.sum(), 1))
    np.testing.assert_allclose(strength[inside], expected, atol=1.0e-15)
    at_rest = _target(lattice, cells, walls).evaluate(solid_velocity(cells), gradient)
    np.testing.assert_allclose(at_rest[inside], 0.0, atol=1.0e-15)


def test_budget_sees_lost_circulation():
    walls = _box_wall((0.38, 0.38, 0.38))
    lattice = _lattice(walls)
    fvm_strength = np.zeros_like(lattice.positions)
    fvm_strength[lattice.in_fluid & lattice.near_wall, 2] = 1.0
    emitted, _, _ = lattice.move_shell_strength(fvm_strength)
    full = fvm_budget(lattice, fvm_strength, emitted)
    assert (full.relative_error, full.wall_circulation_ratio) == (0.0, 1.0)
    check_fvm_budget(full, relative_limit=0.0, wall_ratio_bounds=(1.0, 1.0))

    weak = fvm_budget(lattice, fvm_strength, 0.9 * emitted)
    assert weak.relative_error == pytest.approx(0.1)
    assert weak.wall_circulation_ratio == pytest.approx(0.9)
    check_fvm_budget(weak, relative_limit=None, wall_ratio_bounds=None)
    with pytest.raises(RuntimeError, match="replacement region"):
        check_fvm_budget(weak, relative_limit=0.05, wall_ratio_bounds=None)
    with pytest.raises(RuntimeError, match="next to the wall"):
        check_fvm_budget(weak, relative_limit=None, wall_ratio_bounds=(0.95, 1.05))


def test_particle_set_balance_counts_from_the_first_transfer(caplog):
    config = CouplerConfig(
        freestream_velocity=(1.0, 0.0, 0.0),
        outer_boundary_patch="outer",
        particle_net_strength_warning=0.05,
        particle_net_strength_limit=0.2,
        transfer_diagnostic_interval_steps=10,
    )
    balance = ParticleSetBalance(config)

    def update(net, step, removed=0.0):
        result = SimpleNamespace(
            particle_set_vortex_strength_net=np.array([net, 0.0, 0.0]),
            fringe_removed_vortex_strength=np.array([removed, 0.0, 0.0]),
            particle_set_vortex_strength_l1=1.0,
        )
        fields = dict.fromkeys(TransferResult.__dataclass_fields__, 0) | vars(result)
        return balance.update(TransferResult(**fields), step).particle_set_net_strength_fraction

    assert update(0.3, 0) == 0.0
    assert update(0.1, 1, removed=0.2) == pytest.approx(0.0)
    assert not caplog.records
    assert update(0.4, 2) == pytest.approx(0.1)
    assert update(0.4, 3) == pytest.approx(0.1)
    assert len(caplog.records) == 1
    update(0.4, 10)
    assert len(caplog.records) == 2
    with pytest.raises(RuntimeError, match="strength balance"):
        update(0.6, 11)
