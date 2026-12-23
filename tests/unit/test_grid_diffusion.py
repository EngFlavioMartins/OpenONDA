"""Moments, growth, limits and walls of the grid diffusion schemes."""

import numpy as np
import pytest

from openonda import vpm
from openonda.vpm.physics.diffusion.dvh import dvh_diffusion
from openonda.vpm.physics.diffusion.gbd import gbd_diffusion, gbd_diffusion_substep_count

SPACING = 0.1
VISCOSITY = 1.0e-3
SLAB = (-0.2, 0.2)
PLATE = 0.02  # half thickness in m of a plate across the x axis


@pytest.fixture
def make_solver(tmp_path):
    """Return a function that builds a solver with a random cloud and closes it after the test."""
    solvers = []

    def make(*, slab=False, capacity=20_000, groups=1, side=None):
        rng = np.random.default_rng(3)
        count = 150
        position = rng.normal(scale=0.2, size=(count, 3))
        if side is not None:
            position[:, 0] = side * (PLATE + np.abs(position[:, 0]) + 0.01)
        induction, bounds = vpm.DirectInduction(), None
        if slab:
            position[:, 2] = rng.uniform(*SLAB, count)
            induction = vpm.SlipSlabInduction(vpm.FMMInduction(), z_min=SLAB[0], z_max=SLAB[1])
            bounds = (-1.5, 1.5, -1.5, 1.5, *SLAB)
        case = vpm.VPMCase(
            name="diffusion",
            directory=tmp_path,
            numerics=vpm.Numerics(
                compute_device="cpu",
                time_step_size=0.1,
                induction=induction,
                viscous=vpm.ViscousConfig.gbd(
                    particle_spacing=SPACING, kinematic_viscosity=VISCOSITY, padding=5.0
                ),
                domain_bounds=bounds,
                max_n_particles=capacity,
            ),
            run=vpm.RunPlan(end_time=0.1, initial_output=False),
            logging=vpm.LoggingConfig(console=False),
        )
        solver = vpm.VPMSolver(case)
        solvers.append(solver)
        solver.add_vortex_particles(
            position=position,
            velocity=np.zeros((count, 3)),
            vortex_strength=(rng.normal(size=(count, 3)) + 0.5) * SPACING**3,
            core_radius=np.full(count, SPACING),
            particle_volume=np.full(count, SPACING**3),
            kinematic_viscosity=np.full(count, VISCOSITY),
            group_id=np.arange(count) % groups,
        )
        return solver

    yield make
    for solver in solvers:
        solver.close()


def moments(fields):
    """Return the strength, linear impulse and angular impulse of a cloud."""
    position, strength = (
        fields[name].astype(np.float64) for name in ("position", "vortex_strength")
    )
    impulse = np.cross(position, strength)
    return np.array([part.sum(axis=0) for part in (strength, impulse, np.cross(position, impulse))])


def spread(fields):
    """Return the sum of the strengths times the squared distance to the origin."""
    position, strength = (
        fields[name].astype(np.float64) for name in ("position", "vortex_strength")
    )
    return np.sum(strength * np.sum(position**2, axis=1)[:, None], axis=0)


def old_fields(solver):
    """Return the fields of the particles before a diffusion step."""
    particles = solver.particles
    return {
        "position": particles.position_cpu(),
        "vortex_strength": particles.vortex_strength_cpu(),
        "group_id": particles.group_id_cpu(),
    }


def diffuse(solver, scheme=gbd_diffusion, **options):
    """Return the particles after one diffusion step."""
    options = {
        "time_step_size": 1.0,
        "domain_padding": 5.0,
        "regen_threshold": 1.0e-6,
        "regen_threshold_mode": "relative_max",
    } | options
    return scheme(
        solver.physics.lattice,
        solver.particles,
        particle_spacing=SPACING,
        kinematic_viscosity=VISCOSITY,
        **options,
    )


@pytest.mark.parametrize(
    "scheme, options, tolerance",
    [
        (gbd_diffusion, {"time_step_size": 1.0}, 1e-5),
        (gbd_diffusion, {"time_step_size": 1.0, "remeshing_kernel": "lagrange6"}, 1e-5),
        (gbd_diffusion, {"time_step_size": 5.0, "domain_padding": 9.0}, 1e-5),
        (dvh_diffusion, {"time_step_size": 10.0}, 0.02),
    ],
)
def test_strength_stays_and_spreads_at_the_rate_of_the_viscosity(
    make_solver, scheme, options, tolerance
):
    solver = make_solver()
    before = old_fields(solver)
    after = diffuse(solver, scheme, **options)
    strength = moments(before)[0]
    assert moments(after)[0] == pytest.approx(strength, rel=1e-5)
    growth = 6.0 * VISCOSITY * options["time_step_size"] * strength
    assert spread(after) - spread(before) == pytest.approx(growth, rel=tolerance, abs=1e-8)


@pytest.mark.parametrize("groups", [1, 3])
def test_removal_of_weak_nodes_keeps_the_moments_of_each_group(make_solver, groups):
    solver = make_solver(groups=groups)
    before = moments(old_fields(solver))
    after = diffuse(solver, regen_threshold=0.05)
    record = solver.physics.lattice.last_gbd_moment_correction
    assert record["removed_node_count"] > record["retained_node_count"] == len(after["position"])
    assert moments(after)[:2] == pytest.approx(before[:2], abs=1e-4 * np.abs(before[0]).max())
    assert set(after["group_id"]) == set(range(groups))


def test_the_strength_stays_when_few_nodes_reach_the_threshold(make_solver):
    solver = make_solver(groups=3)
    before = moments(old_fields(solver))[0]
    after = diffuse(solver, regen_threshold=0.9)
    assert len(after["position"]) < 50
    assert moments(after)[0] == pytest.approx(before, rel=1e-4)


def test_more_nodes_than_particles_allowed_raises(make_solver):
    solver = make_solver(capacity=200)
    with pytest.raises(RuntimeError, match="increase the declared particle capacity"):
        diffuse(solver)


def test_slip_planes_keep_the_spanwise_strength_between_them(make_solver):
    solver = make_solver(slab=True)
    before = moments(old_fields(solver))[0]
    after = diffuse(solver, time_step_size=2.0)
    z = after["position"][:, 2]
    assert SLAB[0] < z.min() and z.max() < SLAB[1]
    assert moments(after)[0][2] == pytest.approx(before[2], rel=1e-5)


@pytest.mark.parametrize("side", [1, -1])
def test_no_strength_passes_a_plate_thinner_than_the_spacing(make_solver, side):
    solver = make_solver(side=side)
    solver.physics.lattice.wall.configure_body_classifier(
        lambda points: np.abs(points[:, 0]) < PLATE,
        segments_cross_wall=lambda starts, ends: starts[:, 0] * ends[:, 0] <= 0.0,
    )
    before = moments(old_fields(solver))[0]
    after = diffuse(solver, time_step_size=5.0)
    behind = np.abs(after["vortex_strength"][side * after["position"][:, 0] < PLATE])
    assert behind.max(initial=0.0) < 1e-6 * np.abs(after["vortex_strength"]).max()
    assert moments(after)[0] == pytest.approx(before, rel=1e-4)
    budget = solver.physics.lattice.last_gbd_wall_transfer
    assert budget["wall_adjacent_particles"] > 0 and budget["fallback_particles"] == 0


@pytest.mark.parametrize("time_step_size, stages", [(0.0, 1), (0.8, 1), (1.0 / 1.2, 2), (5.0, 7)])
def test_explicit_stages_keep_the_diffusion_number_below_a_twelfth(time_step_size, stages):
    assert gbd_diffusion_substep_count(1.0e-3, time_step_size, 0.1) == stages
