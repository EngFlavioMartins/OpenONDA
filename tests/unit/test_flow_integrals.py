"""Energy, enstrophy and helicity: sums over pairs, lattice, and energy rates after a restart."""

import h5py
import numpy as np
import pytest

from openonda import vpm
from openonda.vpm.numerics.fourier_integrals import (
    _grid_for_particles,
    _scatter_vortex_strength_m4,
    gaussian_fourier_integrals,
)

SPACING = 0.1
CORE_RADIUS = 0.2
VISCOSITY = 1.0e-3


def ring(radius=0.5, shift=0.0):
    """Return a smooth vortex ring on a lattice, as fields of new particles."""
    axis = SPACING * np.arange(-9, 10)
    position = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    x, y, z = position.T
    rho = np.hypot(x, y)
    vorticity = np.exp(-((rho - radius) ** 2 + z**2) / 0.15**2)
    strength = np.stack((-y, x, 0.2 * rho), axis=1) * (vorticity * SPACING**3)[:, None]
    kept = np.linalg.norm(strength, axis=1) > 1.0e-4 * np.linalg.norm(strength, axis=1).max()
    count = int(kept.sum())
    return {
        "position": position[kept] + [shift, 0.0, 0.0],
        "velocity": np.zeros((count, 3)),
        "vortex_strength": strength[kept],
        "core_radius": np.full(count, CORE_RADIUS),
        "particle_volume": np.full(count, SPACING**3),
    }


@pytest.fixture
def solver(tmp_path):
    case = vpm.VPMCase(
        name="flow-integrals",
        directory=tmp_path,
        numerics=vpm.Numerics(
            compute_device="cpu",
            time_step_size=0.01,
            max_n_particles=5000,
            viscous=vpm.ViscousConfig.cs(kinematic_viscosity=VISCOSITY, particle_spacing=SPACING),
            induction=vpm.DirectInduction(),
        ),
        run=vpm.RunPlan(end_time=0.05),
        logging=vpm.LoggingConfig(console=False),
    )
    with vpm.VPMSolver(case) as solver:
        solver.add_vortex_particles(**ring())
        yield solver


def test_deposit_keeps_strength_and_impulse():
    fields = ring(shift=0.034)
    position, strength = fields["position"], fields["vortex_strength"]
    grid = _grid_for_particles(position, SPACING)
    nodes = _scatter_vortex_strength_m4(position, strength, grid)
    axes = [grid.origin[a] + SPACING * np.arange(grid.shape[a]) for a in range(3)]
    node = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    np.testing.assert_allclose(nodes.sum(axis=(0, 1, 2)), strength.sum(axis=0), atol=1.0e-15)
    np.testing.assert_allclose(
        np.cross(node, nodes).sum(axis=(0, 1, 2)),
        np.cross(position, strength).sum(axis=0),
        atol=1.0e-15,
    )


def test_pair_sum_equals_the_unbounded_lattice_integrals(solver):
    pairs = solver.field_diagnostics.compute_flow_integrals(solver.particles, 0.0)
    fields = ring()
    lattice = gaussian_fourier_integrals(
        fields["position"],
        fields["vortex_strength"],
        fields["core_radius"],
        fields["particle_volume"],
        np.full(len(fields["position"]), VISCOSITY),
        free_space=True,
    )
    assert pairs["energy_measurement"] == lattice.energy_measurement == "unbounded_energy"
    for name in ("total_kinetic_energy", "total_enstrophy", "viscous_kinetic_energy_rate"):
        assert pairs[name] == pytest.approx(getattr(lattice, name), rel=1.0e-3), name
    assert pairs["total_kinetic_energy"] > 0.0 > pairs["viscous_kinetic_energy_rate"]


def test_expansion_of_the_core_radii_converges():
    fields = ring()
    radius = np.linspace(0.9, 1.1, len(fields["position"])) * CORE_RADIUS
    cloud = (fields["position"], fields["vortex_strength"], radius, fields["particle_volume"])
    low, high = (gaussian_fourier_integrals(*cloud, radius_expansion_order=n) for n in (3, 8))
    assert low.total_kinetic_energy == pytest.approx(high.total_kinetic_energy, rel=1.0e-5)
    assert high.previous_order_total_enstrophy == pytest.approx(high.total_enstrophy, rel=1.0e-9)


def test_energy_rate_continues_after_a_restart(solver, tmp_path):
    evaluation, particles = solver.field_diagnostics, solver.particles
    first = evaluation.compute_flow_integrals(particles, 0.0)
    assert first["kinetic_energy_rate"] == 0.0
    with h5py.File(tmp_path / "state.h5", "w") as file:
        evaluation.write_restart(file)
    solver.replace_vortex_particles(**ring(radius=0.52))
    second = evaluation.compute_flow_integrals(particles, 0.1)
    change = second["total_kinetic_energy"] - first["total_kinetic_energy"]
    assert second["kinetic_energy_rate"] == pytest.approx(change / 0.1)
    with h5py.File(tmp_path / "state.h5") as file:
        evaluation.restore_restart(file)
    repeated = evaluation.compute_flow_integrals(particles, 0.1)
    # The order of a parallel sum, and with it the last digits, changes between evaluations.
    assert repeated["kinetic_energy_rate"] == pytest.approx(second["kinetic_energy_rate"], rel=1e-4)


def test_empty_field_and_empty_restart(solver, tmp_path):
    with h5py.File(tmp_path / "state.h5", "w") as file:
        solver.field_diagnostics.write_restart(file)
        solver.field_diagnostics.restore_restart(file)
    solver.remove_all_particles()
    integrals = solver.field_diagnostics.compute_flow_integrals(solver.particles, 0.0)
    assert integrals["energy_measurement"] == "empty_particle_field"
    assert integrals["total_kinetic_energy"] == 0.0
    assert not integrals["linear_impulse"].any()
