"""Lift of a finite wing, and continuation of a wing in motion that sheds a particle wake."""

from __future__ import annotations

import csv
import math
import shutil

import numpy as np
import pytest

from openonda import vpm
from openonda.vpm.vlm.geometry import Aircraft, Wing, WingSegment

CHORD, HALF_SPAN = 1.0, 4.0  # m
SPEED = 2.0  # m/s
TIME_STEP_SIZE = 0.1  # s


def _rectangular_wing(n_chordwise: int, n_spanwise: int) -> Aircraft:
    """Return a flat rectangular wing with its image in the plane y = 0."""
    corners = {
        "a": np.array([0.0, 0.0, 0.0]),
        "b": np.array([0.0, HALF_SPAN, 0.0]),
        "c": np.array([CHORD, HALF_SPAN, 0.0]),
        "d": np.array([CHORD, 0.0, 0.0]),
    }
    wing = Wing("wing", symmetry=2)
    wing.add_segment(WingSegment("half", corners, n_chordwise, n_spanwise))
    aircraft = Aircraft("rectangular")
    aircraft.add_wing(wing)
    return aircraft


def _solver(
    directory, surface: vpm.VLMSurface, n_steps: int, unsteady: bool = True
) -> vpm.VPMSolver:
    return vpm.VPMSolver(
        vpm.VPMCase(
            name="wing",
            directory=directory,
            numerics=vpm.Numerics(
                compute_device="cpu",
                time_step_size=TIME_STEP_SIZE,
                max_n_particles=2000,
                induction=vpm.DirectInduction(),
                viscous=vpm.ViscousConfig.cs(kinematic_viscosity=1e-3, particle_spacing=0.2),
                vlm=vpm.VLMConfig(
                    surfaces=(surface,),
                    kinematic_viscosity=1e-3,
                    force=vpm.ForceConfig(unsteady=unsteady),
                ),
            ),
            run=vpm.RunPlan(end_time=n_steps * TIME_STEP_SIZE),
            backup=vpm.Backup(schedule=vpm.EverySteps(3)),
            logging=vpm.LoggingConfig(console=False),
        )
    )


def test_lift_and_induced_drag_of_a_finite_wing(tmp_path):
    """The standalone lattice gives the loads of a wing of aspect ratio 8 with an elliptic span load.

    A rectangular wing stays a few percent below the lift slope of the elliptic one.
    """
    solver = _solver(tmp_path, vpm.VLMSurface(_rectangular_wing(4, 16)), 1, unsteady=False)
    try:
        angle = math.radians(3.0)
        velocity = SPEED * np.array([math.cos(angle), 0.0, math.sin(angle)])
        wing = solver.vlm_solver
        wing.solve(velocity)
        wing.compute_postprocess(velocity, velocity, density=1.0)
        loads = wing.compute_forces(1.0, velocity)
    finally:
        solver.close()
    aspect_ratio = 2.0 * HALF_SPAN / CHORD
    lift, drag = loads["lift_coefficient"], loads["drag_coefficient"]
    # Helmbold's equation: the slope of an elliptic lifting line, corrected for the chord
    slope = 2.0 * math.pi * aspect_ratio / (2.0 + math.sqrt(aspect_ratio**2 + 4.0))
    assert 0.94 * slope < lift / angle < slope
    assert drag == pytest.approx(lift**2 / (math.pi * aspect_ratio), rel=0.05)


def _loads(directory) -> dict[str, np.ndarray]:
    """Return the columns of the load history."""
    with (directory / "samples" / "vlm_forces.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    return {name: np.array([float(row[name]) for row in rows]) for name in ("time", "lift", "drag")}


def test_continued_wing_equals_uninterrupted_run(tmp_path):
    """A pitching wing with its wake continues from a backup with the same loads."""
    motion = vpm.RotatingMotion(angular_speed=0.5, rotation_axis=(0.0, 1.0, 0.0))
    surface = vpm.VLMSurface(_rectangular_wing(2, 4), kinematics=motion)
    whole_run, continued_run = tmp_path / "whole", tmp_path / "continued"
    whole_run.mkdir()
    _solver(whole_run, surface, n_steps=6).run()
    last_backup = whole_run / "solution" / "vpm" / "vpm_000006.h5"
    assert last_backup.is_file()
    shutil.copytree(whole_run, continued_run, ignore=shutil.ignore_patterns(last_backup.name))
    _solver(continued_run, surface, n_steps=6).run()
    whole, continued = _loads(whole_run), _loads(continued_run)
    assert whole["time"][-1] == pytest.approx(6 * TIME_STEP_SIZE)
    for name, values in whole.items():
        np.testing.assert_allclose(continued[name], values, rtol=1e-5, err_msg=name)
