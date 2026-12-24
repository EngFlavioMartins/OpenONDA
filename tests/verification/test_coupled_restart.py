"""A coupled run that continues from a backup, or runs on two ranks, equals the plain run."""

from functools import partial

import numpy as np
import pytest

from openonda import coupler, fvm, vpm
from openonda.fvm.mesher import coupling_box_mesh

STREAM = (1.0, 0.0, 0.0)
VISCOSITY = 0.01
SPACING = 0.125
HEAVE = fvm.MeshMotion(fvm.HeavingMotion(0.1, 1.0, direction=(0.0, 1.0, 0.0)))


def _solver(directory, mesh_motion, *, cores=1) -> coupler.CoupledSolver:
    """Return a cube of half a metre in a stream, in an FVM box of 1.5 m."""
    boundary = fvm.BoundaryConfig
    mesh = coupling_box_mesh(
        (-0.75, 0.75) * 3, SPACING, hole_box=(-0.25, 0.25) * 3, wall_patch_name="body"
    )
    fvm_case = fvm.FVMCase(
        name="cube",
        directory=directory,
        mesh=mesh,
        boundaries=(boundary.inlet("numericalBoundary", STREAM), boundary.wall("body")),
        initial_conditions=fvm.InitialFields(velocity=STREAM),
        mesh_motion=mesh_motion,
        cores=cores,
        numerics=fvm.Numerics(
            time_step_size=0.01, transport=fvm.TransportConfig(kinematic_viscosity=VISCOSITY)
        ),
        run=fvm.RunPlan(end_time=1.0, initial_output=False),
        logging=fvm.LoggingConfig(console=False),
    )
    vpm_case = vpm.VPMCase(
        name="cube",
        directory=directory,
        numerics=vpm.Numerics(
            compute_device="cpu",
            time_step_size=0.02,
            max_n_particles=20_000,
            domain_bounds=(-1.5, 2.0, -1.5, 1.5, -1.5, 1.5),
            freestream_velocity=STREAM,
            induction=vpm.TreecodeInduction(),
            viscous=vpm.ViscousConfig.gbd(
                kinematic_viscosity=VISCOSITY,
                particle_spacing=SPACING,
                threshold=1.0e-6,
                threshold_mode="absolute",
            ),
        ),
        run=vpm.RunPlan(end_time=1.0, initial_output=False),
        logging=vpm.LoggingConfig(console=False),
    )
    config = coupler.CouplerConfig(
        freestream_velocity=STREAM, transfer_inset_spacings=0.0, blend_end_depth=0.0
    )
    return coupler.CoupledSolver(fvm_case, vpm_case, config)


def _state(solver) -> dict[str, np.ndarray]:
    """Return the fields of the FVM, and those of the particles on the root rank (collective)."""
    fvm_solver, particles = solver.fvm_solver, solver.vpm_solver
    state = {
        "velocity": fvm_solver.gather_velocity_field(),
        "boundary velocity": fvm_solver.gather_boundary_face_velocity("numericalBoundary"),
        "velocity gradient": fvm_solver.gather_velocity_gradient_field(),
    }
    if particles is not None:
        state["particles"] = np.array(particles.particle_position)
        state["strength"] = np.array(particles.particle_vortex_strength)
    return state


def _two_steps(directory, mesh_motion, **settings) -> dict[str, np.ndarray]:
    """Return the state after two steps, with a backup after the first."""
    with _solver(directory, mesh_motion, **settings) as solver:
        solver.start_from("initial")
        solver.advance()
        solver.save_backup()
        solver.advance()
        return _state(solver)


def _continued_step(directory, mesh_motion, **settings) -> dict[str, np.ndarray]:
    """Return the state after the second step, continued from the backup of the first."""
    with _solver(directory, mesh_motion, **settings) as solver:
        assert solver.start_from("latest")
        assert solver.step == 1
        solver.advance()
        return _state(solver)


def _assert_equal(state, expected):
    """Compare two states; the particles are stored in single precision, and their sums
    depend on the threads."""
    for name, values in expected.items():
        np.testing.assert_allclose(state[name], values, atol=1.0e-6, err_msg=name)


@pytest.mark.parametrize("mesh_motion", [None, HEAVE], ids=["fixed", "heaving"])
def test_continued_run_equals_the_uninterrupted_run(tmp_path, mesh_motion):
    expected = _two_steps(tmp_path, mesh_motion)
    _assert_equal(_continued_step(tmp_path, mesh_motion), expected)


def test_run_on_two_ranks_equals_the_serial_run(tmp_path, run_on_ranks):
    expected = _two_steps(tmp_path / "serial", HEAVE)
    directory = tmp_path / "ranks"
    runs = [
        partial(advance, directory, HEAVE, cores=2) for advance in (_two_steps, _continued_step)
    ]
    for run in runs:
        root, other = run_on_ranks(2, run)
        _assert_equal(root, expected)
        assert "particles" not in other
