"""Unit test of the boundary mismatch report on a turning FVM box."""

from types import SimpleNamespace

import numpy as np
import pytest

from openonda.core.kinematics import RigidPose
from openonda.coupler.boundary import BoundaryFaces
from openonda.coupler.boundary_mismatch import BoundaryMismatchError, check_boundary_mismatch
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
    coupler = SimpleNamespace(absolute_freestream_velocity=np.zeros(3), coupling_time=float, step=0)
    area = np.ones(6)
    return SimpleNamespace(
        coupler=coupler,
        config=SimpleNamespace(**(config | limits)),
        frame=frame,
        body_faces=BoundaryFaces(SIDE_NORMALS, SIDE_NORMALS, area),
        faces=BoundaryFaces(*(frame.vectors_from_body(SIDE_NORMALS),) * 2, area),
        fvm_domain_bounds=np.array([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]),
        freestream_velocity=np.zeros(3),
        boundary_mismatch_warning_level=-1,
        time=0.0,
    )


@pytest.mark.parametrize("degrees", [0.0, 60.0, 150.0])
def test_sides_of_a_turning_box_keep_their_names(degrees):
    """A mismatch on the rear side is reported there, in body axes, at every angle of the box."""
    domain = _turned_box(np.radians(degrees), boundary_mismatch_limit=0.1)
    mismatch = np.zeros((6, 3))
    mismatch[1] = [0.5, 0.0, 0.0]  # tangential, on the y- side

    with pytest.raises(BoundaryMismatchError, match="ymin side") as failure:
        check_boundary_mismatch(domain, domain.frame.vectors_from_body(mismatch), np.zeros((6, 3)))

    diagnostics = domain.boundary_mismatch_diagnostics
    on_side = {side: diagnostics[f"rms_velocity_mismatch_{side}"] for side in ("x-", "x+", "y-")}
    assert on_side["y-"] > 0.1
    assert on_side["x-"] == on_side["x+"] == 0.0
    assert diagnostics["maximum_normal_velocity_mismatch"] < 1.0e-12
    reported = str(failure.value).split("velocity difference [")[1].split("]")[0]
    np.testing.assert_allclose(np.fromstring(reported, sep=" "), mismatch[1], atol=1.0e-4)


def test_rms_limit_names_the_side():
    """A mismatch over a whole side stops the run below the limit of a single face."""
    domain = _turned_box(0.0, boundary_mismatch_rms_limit=0.1, boundary_mismatch_limit=10.0)
    mismatch = np.zeros((6, 3))
    mismatch[4] = [0.0, 0.0, 0.5]  # on the y+ side
    with pytest.raises(BoundaryMismatchError, match=r"on the y\+ side"):
        check_boundary_mismatch(domain, mismatch, np.zeros((6, 3)))


def test_warnings_repeat_only_when_the_mismatch_doubles(caplog):
    """A slowly growing mismatch gives one warning per doubling."""
    domain = _turned_box(0.0, boundary_mismatch_warning=0.2)
    domain.freestream_velocity = np.array([1.0, 0.0, 0.0])
    domain.coupler.absolute_freestream_velocity = domain.freestream_velocity
    domain.frame.rotates = False
    stream = np.tile(domain.freestream_velocity, (6, 1))
    counts = []
    for size in (0.1, 0.25, 0.3, 0.45, 0.5):
        caplog.clear()
        mismatch = np.zeros((6, 3))
        mismatch[5, 1] = size
        check_boundary_mismatch(domain, stream + mismatch, stream)
        counts.append(sum(record.levelname == "WARNING" for record in caplog.records))
    assert counts == [0, 1, 0, 1, 0]
