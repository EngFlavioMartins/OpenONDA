"""Unit test of the boundary mismatch report on a turning FVM box."""

from types import SimpleNamespace

import numpy as np
import pytest

from openonda.core.kinematics import RigidPose
from openonda.coupler.boundary import _record_root_boundary_data
from openonda.coupler.frame import MeshFrame

SIDE_NORMALS = np.vstack([-np.eye(3), np.eye(3)])


def _turned_box(angle, **limits):
    """Return a coupled domain with one face on each side of a unit box turned about z."""
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
    kinematics = SimpleNamespace(
        rotation_centre=np.zeros(3), get_angular_velocity=lambda time: np.array([0.0, 0.0, 1.0])
    )
    motion = SimpleNamespace(kinematics=kinematics, pose=RigidPose(rotation=rotation))
    frame = MeshFrame(SimpleNamespace(mesh_motion=motion))
    frame.rotates = True
    config = {
        "boundary_mismatch_limit": None,
        "boundary_mismatch_warning": None,
        "boundary_mismatch_rms_limit": None,
        "boundary_mismatch_rms_warning": None,
    }
    return SimpleNamespace(
        config=SimpleNamespace(**(config | limits)),
        frame=frame,
        face_centre_body=SIDE_NORMALS,
        _face_normal_body=SIDE_NORMALS,
        fvm_domain_bounds=np.array([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]),
        freestream_velocity=np.zeros(3),
        absolute_freestream_velocity=np.zeros(3),
        coupling_time=float,
        step=0,
        time=0.0,
    )


@pytest.mark.parametrize("degrees", [0.0, 60.0, 150.0])
def test_sides_of_a_turning_box_keep_their_names(degrees):
    """A mismatch on the rear side is reported there, in body axes, at every angle of the box."""
    domain = _turned_box(np.radians(degrees), boundary_mismatch_limit=0.1)
    normal = domain.frame.vectors_from_body(SIDE_NORMALS)
    mismatch = np.zeros((6, 3))
    mismatch[1] = [0.5, 0.0, 0.0]  # tangential, on the y- side

    failure = _record_root_boundary_data(
        domain, normal, normal, np.zeros((6, 3)), domain.frame.vectors_from_body(mismatch)
    )

    diagnostics = domain._last_fvm_boundary_data_diagnostics
    on_side = {side: diagnostics[f"rms_velocity_mismatch_{side}"] for side in ("x-", "x+", "y-")}
    assert on_side["y-"] > 0.1
    assert on_side["x-"] == on_side["x+"] == 0.0
    assert diagnostics["maximum_normal_velocity_mismatch"] < 1.0e-12
    assert "ymin side" in failure
    reported = failure.split("velocity difference [")[1].split("]")[0]
    np.testing.assert_allclose(np.fromstring(reported, sep=" "), mismatch[1], atol=1.0e-4)
