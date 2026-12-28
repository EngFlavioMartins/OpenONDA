"""The mesh motion check passes a gentle deformation and stops one that folds the mesh."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from openonda import fvm
from openonda.fvm.mesher import box_mesh_3d

FREQUENCY = 2.0  # Hz


def _wall_wave(amplitude):
    """Return a standing wave that is largest at mid-height and leaves the walls in place."""

    def displacement(points, time):
        result = np.zeros_like(points)
        scale = amplitude * math.sin(2.0 * math.pi * FREQUENCY * time)
        result[:, 1] = scale * np.sin(np.pi * points[:, 0]) * np.sin(np.pi * points[:, 1])
        return result

    def velocity(points, time):
        result = np.zeros_like(points)
        rate = amplitude * 2.0 * math.pi * FREQUENCY * math.cos(2.0 * math.pi * FREQUENCY * time)
        result[:, 1] = rate * np.sin(np.pi * points[:, 0]) * np.sin(np.pi * points[:, 1])
        return result

    return fvm.FunctionDeformation(displacement, velocity)


def _case(directory, amplitude, blend_distance):
    axis = np.linspace(0.0, 1.0, 17)
    return fvm.FVMCase(
        name="motion_check",
        directory=directory,
        numerics=fvm.Numerics(
            time_step_size=0.01,
            transport=fvm.TransportConfig(density=1.0, kinematic_viscosity=0.01),
        ),
        initial_conditions=fvm.InitialFields(velocity=(1.0, 0.0, 0.0)),
        run=fvm.RunPlan(end_time=0.1),
        mesh=box_mesh_3d(axis, axis, np.array([0.0, 0.1])),
        boundaries=(
            fvm.BoundaryConfig.inlet("inlet", (1.0, 0.0, 0.0)),
            fvm.BoundaryConfig.outlet("outlet"),
            fvm.BoundaryConfig.slip("ymin"),
            fvm.BoundaryConfig.slip("ymax"),
            fvm.BoundaryConfig.empty("zmin"),
            fvm.BoundaryConfig.empty("zmax"),
        ),
        mesh_motion=fvm.MeshMotion(
            fvm.StaticMotion(),
            deformation=fvm.MeshDeformation(
                _wall_wave(amplitude),
                patches=("ymin",),
                rigid_distance=0.1,
                blend_distance=blend_distance,
            ),
        ),
    )


def test_gentle_motion_passes_with_exact_conservation(tmp_path):
    report = fvm.check_mesh_motion(_case(tmp_path, 0.02, 0.6), period=0.5, quiet=True)
    assert report.status == "pass", report.findings
    assert report.worst["gcl_error"].value < 1.0e-12
    assert report.worst["negative_volumes"].value == 0.0
    assert report.worst["volume_ratio"].value > 0.5


def test_folding_motion_fails_and_names_the_worst_cell(tmp_path):
    report = fvm.check_mesh_motion(_case(tmp_path, 0.35, 0.12), period=0.5, quiet=True)
    assert report.status == "fail"
    assert report.worst["volume_ratio"].value < 0.1
    assert report.worst["volume_ratio"].position is not None
    with pytest.raises(RuntimeError, match="breaks the mesh"):
        report.raise_if_failed()


def test_unchanged_case_reuses_its_stored_report(tmp_path):
    case = _case(tmp_path, 0.02, 0.6)
    wave = fvm.TravellingWaveDeformation(
        length=1.0,
        amplitude_coefficients=(0.0, 0.02, 0.0),
        wavelength=1.0,
        frequency=FREQUENCY,
        ramp_time=0.1,
        head=(0.0, 0.0, 0.0),
    )
    deformation = replace(case.mesh_motion.deformation, kinematics=wave)
    case = replace(case, mesh_motion=replace(case.mesh_motion, deformation=deformation))
    first = fvm.check_mesh_motion(case, quiet=True)
    assert (tmp_path / "mesh" / "motion_check_motion_check.json").is_file()
    second = fvm.check_mesh_motion(case, quiet=True)
    assert second.to_dict() == first.to_dict()
    assert fvm.check_mesh_motion(case, quiet=True, reuse=False).seconds != first.seconds


def test_motion_given_by_functions_is_always_checked_again(tmp_path):
    gentle = fvm.check_mesh_motion(_case(tmp_path, 0.02, 0.6), period=0.5, quiet=True)
    larger = fvm.check_mesh_motion(_case(tmp_path, 0.04, 0.6), period=0.5, quiet=True)
    assert larger.worst["volume_ratio"].value < gentle.worst["volume_ratio"].value


def test_report_of_a_rigid_motion_is_stored(tmp_path):
    case = replace(
        _case(tmp_path, 0.02, 0.6),
        mesh_motion=fvm.MeshMotion(fvm.TranslatingMotion(velocity=(0.1, 0.0, 0.0))),
    )
    report = fvm.check_mesh_motion(case, period=0.5, quiet=True)
    assert report.status == "pass", report.findings
    assert (tmp_path / "mesh" / "motion_check_motion_check.json").is_file()
