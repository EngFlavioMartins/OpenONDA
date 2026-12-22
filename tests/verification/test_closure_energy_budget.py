"""Energy sink of the spectral closure against the loss of the recorded kinetic energy."""

import csv

import numpy as np
import pytest

from openonda import vpm
from openonda.vpm.numerics.fourier_integrals import gaussian_fourier_integrals
from openonda.vpm.turbulence.spectral_cusp import SpectralCuspClosure

SPACING = 0.05
TIME_STEP = 0.02
MARGIN = 12


def particle_energy(grid, core_radius, origin=(0.0, 0.0, 0.0), slip_slab=None) -> float:
    """Kinetic energy per density of Gaussian particles on the nodes of ``grid``.

    ``origin`` lies on a node of the transform grid, so the deposit does not smooth the field.
    """
    nodes = np.argwhere(np.ones(grid.shape[:3], dtype=bool))
    count = len(nodes)
    return gaussian_fourier_integrals(
        np.asarray(origin) + SPACING * nodes,
        grid.reshape(-1, 3).astype(np.float64),
        np.full(count, core_radius),
        np.full(count, SPACING**3),
        effective_viscosity=np.zeros(count),
        spacing=SPACING,
        free_space=slip_slab is None,
        slip_slab=slip_slab,
    ).total_kinetic_energy


def rough_lattice(shape, margin) -> np.ndarray:
    """Random node strengths in m^3/s, with energy up to the cut-off, inside empty nodes."""
    grid = np.zeros((*(n + 2 * m for n, m in zip(shape, margin, strict=True)), 3), np.float32)
    inner = tuple(slice(m, m + n) for n, m in zip(shape, margin, strict=True))
    strength = np.random.default_rng(2).normal(size=(*shape, 3))
    grid[inner] = 20.0 * SPACING**3 * strength
    return grid


# Cores below one spacing carry energy beyond the lattice cut-off, which the closure cannot damp
@pytest.mark.parametrize("core_radius_ratio", [1.05, 1.5])
def test_sink_equals_the_loss_of_particle_energy(core_radius_ratio):
    grid = rough_lattice((20, 18, 16), (MARGIN,) * 3)
    core_radius = core_radius_ratio * SPACING
    before = particle_energy(grid, core_radius)
    sink = (
        SpectralCuspClosure()
        .apply(grid, SPACING, TIME_STEP, core_radius=core_radius)
        .subgrid_kinetic_energy_rate
    )
    loss = (before - particle_energy(grid, core_radius)) / TIME_STEP
    assert sink > 0.0
    assert sink == pytest.approx(loss, rel=0.01)


def test_sink_between_slip_planes_equals_the_loss_of_particle_energy():
    layers = 8
    grid = rough_lattice((20, 18, layers), (MARGIN, MARGIN, 0))
    origin = np.array([0.0, 0.0, 0.5 * SPACING])
    planes = (0.0, layers * SPACING)
    core_radius = 1.05 * SPACING
    before = particle_energy(grid, core_radius, origin, planes)
    sink = (
        SpectralCuspClosure()
        .apply(grid, SPACING, TIME_STEP, core_radius=core_radius, origin=origin, slab_bounds=planes)
        .subgrid_kinetic_energy_rate
    )
    loss = (before - particle_energy(grid, core_radius, origin, planes)) / TIME_STEP
    assert sink > 0.0
    assert sink == pytest.approx(loss, rel=0.01)


def test_recorded_sink_and_kinetic_energy_include_the_same_cores(tmp_path, monkeypatch):
    fields = []
    apply = SpectralCuspClosure.apply

    def recording_apply(closure, grid, *args, **options):
        before = grid.copy()
        statistics = apply(closure, grid, *args, **options)
        fields.append((before, grid.copy()))
        return statistics

    monkeypatch.setattr(SpectralCuspClosure, "apply", recording_apply)
    strength = rough_lattice((13, 13, 13), (0, 0, 0)).reshape(-1, 3)
    count = len(strength)
    case = vpm.VPMCase(
        name="rough_box",
        directory=tmp_path,
        numerics=vpm.Numerics(
            compute_device="cpu",
            max_n_particles=30_000,
            time_step_size=TIME_STEP,
            induction=vpm.DirectInduction(),
            viscous=vpm.ViscousConfig.gbd(
                particle_spacing=SPACING,
                padding=5.0,
                kinematic_viscosity=1.0e-4,
                threshold_mode="absolute",
                threshold=1.0e-3 * SPACING**3,
                core_radius_ratio=1.05,
                # The projection would change the random field after the closure
                solenoidal_projection=False,
            ),
            turbulence=vpm.TurbulenceConfig.spectral_cusp(),
        ),
        run=vpm.RunPlan(end_time=TIME_STEP, initial_output=False),
        samplers=vpm.Samplers(samples=(vpm.FlowIntegralsSampler(schedule=vpm.EverySteps(1)),)),
        logging=vpm.LoggingConfig(console=False),
    )
    solver = vpm.VPMSolver(case)
    try:
        solver.add_vortex_particles(
            position=SPACING * np.argwhere(np.ones((13, 13, 13), dtype=bool)),
            velocity=np.zeros((count, 3)),
            vortex_strength=strength,
            core_radius=np.full(count, 1.05 * SPACING),
            particle_volume=np.full(count, SPACING**3),
            kinematic_viscosity=np.full(count, 1.0e-4),
        )
        solver.run()
    finally:
        solver.close()
    with open(next(tmp_path.rglob("flow_integrals.csv"))) as handle:
        row = list(csv.DictReader(handle))[-1]

    assert len(fields) == 1
    energies = [particle_energy(g, 1.05 * SPACING) for g in fields[0]]
    loss = (energies[0] - energies[1]) / TIME_STEP
    assert loss > 0.0
    assert float(row["total_kinetic_energy"]) == pytest.approx(energies[1], rel=0.01)
    assert -float(row["subgrid_kinetic_energy_rate"]) == pytest.approx(loss, rel=0.01)
