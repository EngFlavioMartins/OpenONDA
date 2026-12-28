"""The particle frame of the coupled VPM and the body axes of each FVM mesh.

A uniform frame translation leaves the vorticity equation unchanged: particle
strengths, induced velocities and diffusion are identical, and only the
particle drift changes by the frame velocity. With one FVM domain the coupled
VPM therefore runs in the frame translating with the rotation centre of the
FVM mesh, with the freestream ``U(t) - V(t)``. With several domains, which may
move relative to each other, the VPM runs in the inertial frame. The frame
never rotates, so the particles keep the inertial axes and their absolute
vorticity.

The coupling geometry built from an FVM mesh (transfer lattice, interpolation
stencils, walls) is kept in its body coordinates, the mesh coordinates at the
start of the run. In the particle frame, body coordinates are a rotation
``R^T`` about the rotation centre and, in the inertial frame, a translation by
the displacement of that centre; a translating mesh followed by the frame has
body and frame coordinates that coincide. Boundary data and transferred
velocities are converted when they pass between the solvers.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from openonda.core.kinematics import RigidPose, advance_pose
from openonda.fvm.motion.elastic import MountedBody

if TYPE_CHECKING:
    from openonda.fvm import FVMSolver

# Pose samples per time step in the checks over the whole run.
_SAMPLES_PER_STEP = 4


def _sample_times(start_time: float, end_time: float, time_step_size: float) -> np.ndarray:
    """Return the times in s at which a motion is sampled over the run."""
    n_steps = max(1, round((end_time - start_time) / time_step_size))
    return np.linspace(start_time, end_time, _SAMPLES_PER_STEP * n_steps + 1)


def box_corners(box: np.ndarray) -> np.ndarray:
    """Return the eight corners, shape ``(8, 3)``, of a box ``(xmin, xmax, ymin, ...)``."""
    ranges = np.asarray(box, dtype=np.float64).reshape(3, 2)
    return np.array(np.meshgrid(*ranges, indexing="ij")).reshape(3, -1).T


def points_bounds(points: np.ndarray) -> np.ndarray:
    """Return the bounds ``(xmin, xmax, ymin, ...)`` of points of shape ``(n, 3)``."""
    return np.ravel(np.column_stack((points.min(axis=0), points.max(axis=0))))


class MeshFrame:
    """Translation and rotation of one FVM mesh seen from the particle frame.

    Parameters
    ----------
    fvm_solver : FVMSolver
        Solver whose ``mesh_motion`` moves the mesh; a static mesh gives
        body coordinates equal to inertial coordinates.
    follows_mesh : bool, default=True
        Whether the particle frame translates with the rotation centre of
        this mesh (one domain) or is the inertial frame (several domains).

    Notes
    -----
    Frame coordinates are inertial coordinates less the displacement of the
    frame since the start of the run. Body coordinates are the placed mesh
    coordinates at the start of the run. Methods taking ``pose`` default to
    the current mesh pose. :meth:`examine_motion` finds out how the mesh moves and
    has to run before the coordinates are mapped.

    Attributes
    ----------
    follows_mesh : bool
        Whether the particle frame translates with this mesh.
    rotates, translates : bool
        Whether the body axes turn, and whether the body coordinates translate,
        in the particle frame during the run.
    """

    def __init__(self, fvm_solver: FVMSolver, *, follows_mesh: bool = True) -> None:
        self._motion = fvm_solver.mesh_motion
        self.follows_mesh = bool(follows_mesh)
        self.rotates = False
        self.translates = False
        self._centre = (
            np.zeros(3)
            if self._motion is None
            else np.asarray(self._motion.kinematics.rotation_centre, dtype=np.float64)
        )
        self._sampled: tuple[tuple[float, float, float], np.ndarray, list[RigidPose]] | None = None

    @property
    def moving(self) -> bool:
        """Whether the FVM mesh moves."""
        return self._motion is not None

    @property
    def moves(self) -> bool:
        """Whether the body coordinates move in the particle frame."""
        return self.rotates or self.translates

    @property
    def flow_driven(self) -> bool:
        """Whether the fluid force drives the motion, so its poses are known only as it runs."""
        return self._motion is not None and isinstance(self._motion.kinematics, MountedBody)

    def _pose(self, pose: RigidPose | None) -> RigidPose:
        if pose is not None:
            return pose
        return RigidPose() if self._motion is None else self._motion.pose

    def offset(self, pose: RigidPose | None = None) -> np.ndarray:
        """Displacement in m of the rotation centre from its start position."""
        pose = self._pose(pose)
        return pose.rotation @ self._centre + pose.translation - self._centre

    def translation(self) -> np.ndarray:
        """Current translation in m of the particle frame from its start position."""
        if not self.follows_mesh:
            return np.zeros(3)
        return np.array(self.offset(), dtype=np.float64)

    def rotation(self, pose: RigidPose | None = None) -> np.ndarray:
        """Rotation from body axes to the frame (inertial) axes."""
        return np.array(self._pose(pose).rotation, dtype=np.float64)

    @property
    def centre(self) -> np.ndarray:
        """Rotation centre in m at its start position."""
        return self._centre

    def mesh_velocity(self, time: float) -> np.ndarray:
        """Velocity of the rotation centre in m/s at ``time``."""
        if self._motion is None:
            return np.zeros(3)
        return np.array(self._motion.kinematics.get_velocity(time), dtype=np.float64)

    def angular_velocity(self, time: float) -> np.ndarray:
        """Mesh angular velocity in rad/s at ``time``."""
        if self._motion is None:
            return np.zeros(3)
        return np.array(self._motion.kinematics.get_angular_velocity(time), dtype=np.float64)

    @property
    def accepted_pose(self) -> RigidPose:
        """Mesh pose at the start of the coming FVM step."""
        return RigidPose() if self._motion is None else self._motion.accepted_pose

    def pose_at(self, time_end: float) -> RigidPose:
        """Return the mesh pose at ``time_end`` in s, reached in one step from the accepted pose."""
        if self._motion is None:
            return RigidPose()
        time = self._motion.accepted_time
        return advance_pose(
            self._motion.kinematics, self._motion.accepted_pose, time, time_end - time
        )

    def mean_mesh_velocity(self, time_end: float) -> np.ndarray:
        """Return the mean velocity in m/s of the rotation centre from the accepted time on.

        Particles that drift with ``U`` less this velocity until ``time_end``
        keep their exact position relative to the rotation centre at that time.
        """
        if self._motion is None:
            return np.zeros(3)
        displacement = self.offset(self.pose_at(time_end)) - self.offset(self.accepted_pose)
        return displacement / (time_end - self._motion.accepted_time)

    def to_frame(self, points: np.ndarray) -> np.ndarray:
        """Map current FVM coordinates to frame coordinates."""
        return np.asarray(points, dtype=np.float64) - self.translation()

    def to_body(self, points: np.ndarray, pose: RigidPose | None = None) -> np.ndarray:
        """Map frame coordinates, shape ``(n, 3)``, to body coordinates."""
        points = np.asarray(points, dtype=np.float64)
        if not self.moves:
            return points
        if self.translates:
            points = points - self.offset(pose)
        if not self.rotates:
            return points
        return (points - self._centre) @ self.rotation(pose) + self._centre

    def mesh_to_body(self, points: np.ndarray) -> np.ndarray:
        """Map current FVM coordinates, shape ``(n, 3)``, to body coordinates."""
        return self.to_body(self.to_frame(points))

    def from_body(self, points: np.ndarray, pose: RigidPose | None = None) -> np.ndarray:
        """Map body coordinates, shape ``(n, 3)``, to frame coordinates."""
        points = np.asarray(points, dtype=np.float64)
        if not self.moves:
            return points
        if self.rotates:
            points = (points - self._centre) @ self.rotation(pose).T + self._centre
        if self.translates:
            points = points + self.offset(pose)
        return points

    def vectors_to_body(self, vectors: np.ndarray, pose: RigidPose | None = None) -> np.ndarray:
        """Express frame-axis vectors, shape ``(n, 3)``, in body axes."""
        vectors = np.asarray(vectors, dtype=np.float64)
        return vectors @ self.rotation(pose) if self.rotates else vectors

    def vectors_from_body(self, vectors: np.ndarray, pose: RigidPose | None = None) -> np.ndarray:
        """Express body-axis vectors, shape ``(n, 3)``, in frame axes."""
        vectors = np.asarray(vectors, dtype=np.float64)
        return vectors @ self.rotation(pose).T if self.rotates else vectors

    def sample_poses(
        self, start_time: float, end_time: float, time_step_size: float
    ) -> tuple[np.ndarray, list[RigidPose]]:
        """Return times in s and mesh poses over the coupled run, four per time step.

        A static mesh has the start pose at every time. A flow-driven motion
        gives its free response without fluid force.
        """
        run = (start_time, end_time, time_step_size)
        if self._sampled is not None and self._sampled[0] == run:
            return self._sampled[1:]
        times = _sample_times(*run)
        if self._motion is None:
            return times, [RigidPose()] * len(times)
        pose = self._motion.accepted_pose
        poses = [pose]
        for begin, end in zip(times[:-1], times[1:], strict=True):
            pose = advance_pose(self._motion.kinematics, pose, float(begin), float(end - begin))
            poses.append(pose)
        self._sampled = (run, times, poses)
        return times, poses

    def examine_motion(
        self, start_time: float, end_time: float, time_step_size: float, *, planar: bool
    ) -> None:
        """Find out how the mesh moves and reject rotations a planar flow cannot take.

        Parameters
        ----------
        start_time, end_time : float
            Times of the coupled run in s.
        time_step_size : float
            FVM time step in s, which sets the sampling of the motion.
        planar : bool
            Whether the particles lie in one layer between slip planes normal
            to z; the mesh may then only rotate about z.

        Raises
        ------
        ValueError
            If the mesh of a planar flow tilts out of the plane.
        """
        if self._motion is None:
            return
        times, poses = self.sample_poses(start_time, end_time, time_step_size)
        identity = np.eye(3)
        self.rotates = any(
            not np.allclose(pose.rotation, identity, rtol=0.0, atol=1.0e-12) for pose in poses
        ) or any(np.any(self.angular_velocity(float(time)) != 0.0) for time in times)
        self.translates = not self.follows_mesh and (
            self.flow_driven
            or any(np.any(self.offset(pose) != 0.0) for pose in poses)
            or any(np.any(self.mesh_velocity(float(time)) != 0.0) for time in times)
        )
        if not planar:
            return
        for time, pose in zip(times, poses, strict=True):
            tilted = np.abs(pose.rotation[:, 2] - identity[:, 2]).max() > 1.0e-12
            if tilted or np.any(self.angular_velocity(float(time))[:2] != 0.0):
                raise ValueError(
                    "The particles of a planar coupled flow lie between slip planes "
                    f"normal to z; the FVM mesh may only rotate about z (t = {time:.6g} s)"
                )

    def swept_bounds(
        self, box: np.ndarray, start_time: float, end_time: float, time_step_size: float
    ) -> np.ndarray:
        """Frame bounds of a body-coordinate box over all poses of the coupled run."""
        box = np.asarray(box, dtype=np.float64).reshape(6)
        if not self.moves:
            return box
        _, poses = self.sample_poses(start_time, end_time, time_step_size)
        corners = box_corners(box)
        return points_bounds(np.concatenate([self.from_body(corners, pose) for pose in poses]))

    def maximum_relative_speed(
        self,
        freestream: Callable[[float], np.ndarray],
        start_time: float,
        end_time: float,
        time_step_size: float,
        box: np.ndarray,
    ) -> float:
        """Largest freestream speed relative to the mesh in ``box`` over the coupled run.

        ``freestream`` maps a time in s to the absolute freestream in m/s;
        ``box`` holds body coordinates in m.
        """
        arm = float(np.max(np.linalg.norm(box_corners(box) - self._centre, axis=1)))
        return float(
            max(
                np.linalg.norm(freestream(time) - self.mesh_velocity(time))
                + arm * np.linalg.norm(self.angular_velocity(time))
                for time in _sample_times(start_time, end_time, time_step_size).tolist()
            )
        )


__all__ = ["MeshFrame", "box_corners", "points_bounds"]
