"""A coupled run that continues from a backup equals the uninterrupted run."""

import numpy as np
import pytest

from openonda import coupler, fvm, vpm
from openonda.fvm.mesher import coupling_box_mesh

STREAM = (1.0, 0.0, 0.0)
VISCOSITY = 0.01
SPACING = 0.125
HEAVE = fvm.MeshMotion(fvm.HeavingMotion(0.1, 1.0, direction=(0.0, 1.0, 0.0)))


def _solver(directory, mesh_motion) -> coupler.CoupledSolver:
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


@pytest.mark.parametrize("mesh_motion", [None, HEAVE], ids=["fixed", "heaving"])
def test_continued_run_equals_the_uninterrupted_run(tmp_path, mesh_motion):
    results = []
    for from_backup in (False, True):
        with _solver(tmp_path, mesh_motion) as solver:
            if from_backup:
                assert solver.start_from("latest")
            else:
                solver.start_from("initial")
                solver.advance()
                solver.save_backup()
            solver.advance()
            particles = solver.vpm_solver
            results.append(
                {
                    "velocity": np.array(solver.fvm_solver.velocity),
                    "pressure": np.array(solver.fvm_solver.kinematic_pressure),
                    "face_flux": np.array(solver.fvm_solver.volumetric_face_flux),
                    "particles": np.array(particles.particle_position),
                    "strength": np.array(particles.particle_vortex_strength),
                }
            )
    # The particles are stored in single precision, and their sums depend on the threads.
    for name, expected in results[0].items():
        np.testing.assert_allclose(results[1][name], expected, atol=1.0e-6, err_msg=name)
