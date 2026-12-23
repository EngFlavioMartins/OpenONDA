"""Rigid motion of a finite-volume mesh in arbitrary Lagrangian-Eulerian (ALE) form.

The mesh moves as one rigid body with the velocity ``u_mesh = V + Omega x (x - c)``,
which is divergence free. The mesh flux ``phi_mesh = u_mesh(x_f) . S_f`` then sums
to zero in every cell with planar faces, which is the geometric conservation law
of a mesh whose cells keep their volume.

Momentum is convected by the relative flux ``phi - phi_mesh``; continuity keeps
the absolute flux ``phi``. Velocity and pressure are those of the inertial frame.

The geometry is mapped, not recomputed: points follow the pose, vectors and the
least-squares gradient operator are rotated, and volumes, areas, weights and wall
distances do not change.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse

from openonda.core.kinematics import RigidPose, advance_pose

from ..fields.mixed_velocity_boundary import update_mixed_velocity_boundary
from ..mesh.data import patch_slices
from ..schemes.boundaries import BoundaryStrategy, boundary_strategy
from .elastic import ElasticMount, MountedBody
from .mesh_motion import MeshMotion

if TYPE_CHECKING:
    from ..core.solver import FVMSolver
    from ..mesh.data import BoundaryPatchData

_VECTORS = ("face_area_vector", "cell_connection_vector", "boundary_translation")
_OPERATOR = "least_squares_gradient_operator"
_MOVING_PLANE_KEYS = (
    "normal_velocity_field",
    "tangential_velocity_normal_gradient_field",
    "max_removed_normal_gradient_normal_component",
)


def _rotated_operator(operator: sparse.csr_matrix, rotation: np.ndarray) -> sparse.csr_matrix:
    """Rotate the three rows of each cell in a gradient operator."""
    cells = sparse.identity(operator.shape[0] // 3, format="csr")
    return sparse.csr_matrix(sparse.kron(cells, sparse.csr_matrix(rotation)) @ operator)


class RigidMeshMotion:
    """Moves the mesh of a solver as a rigid body.

    Parameters
    ----------
    motion : MeshMotion
        Initial placement and kinematics of the mesh.
    solver : FVMSolver
        Solver whose mesh and geometry arrays are changed in place.

    Attributes
    ----------
    kinematics : RigidMotion
        The motion of the case, or for an
        :class:`~openonda.fvm.motion.elastic.ElasticMount` the
        :class:`~openonda.fvm.motion.elastic.MountedBody` that the fluid force
        drives.
    pose : RigidPose
        Current placement relative to the placed mesh.
    time : float
        Time in s of the current placement.
    accepted_pose, accepted_time : RigidPose, float
        Placement at the last accepted time of the solver.
    mesh_face_flux : numpy.ndarray
        Volume flux in m^3/s that the motion of each face sweeps.
    deformation : MeshDeformation or None
        Deformation of the walls, ``None`` for a rigid mesh.
    carries_absolute_flux : bool
        Whether a step starts from the absolute face flux on the moved faces
        instead of the flux relative to the mesh.
    """

    deformation = None
    carries_absolute_flux = False

    def __init__(self, motion: MeshMotion, solver: FVMSolver) -> None:
        self._solver = solver
        self._parallel = solver.parallel
        self._mesh_data = mesh_data = solver.mesh_data
        self._geo_data = solver.geo_data
        self._boundaries: list[BoundaryPatchData] = solver.boundaries
        self._n_cells: int = mesh_data["n_cells"]
        self._n_faces: int = mesh_data["n_faces"]
        self._n_interior: int = mesh_data["n_interior_faces"]

        self.time = self.accepted_time = float(solver.time)
        self.pose = self.accepted_pose = RigidPose()
        self.kinematics = (
            MountedBody(motion.kinematics, self.time)
            if isinstance(motion.kinematics, ElasticMount)
            else motion.kinematics
        )
        self.mesh_face_flux = np.zeros(self._n_faces)

        # The digest of a backup uses the points of the mesh as constructed.
        mesh_data["reference_vertex_position"] = np.array(mesh_data["vertex_position"])
        placement = motion.placement()
        self._reference = {
            name: placement.apply(points) for name, points in self._moving_points().items()
        }
        for name in _VECTORS:
            self._reference[name] = self._geo_data[name] @ placement.rotation.T
        if _OPERATOR in self._geo_data:
            self._reference_operator = _rotated_operator(
                self._geo_data[_OPERATOR], placement.rotation
            )
        self._written_rotation: np.ndarray | None = None

        # Velocity of each wall relative to the mesh, in the axes of the placed mesh.
        self._wall_velocity = {
            boundary["name"]: np.array(
                boundary.get("velocity_value_field", boundary.get("velocity_value", np.zeros(3)))
            )
            for boundary in self._boundaries
            if boundary["type"] == "wall"
            and boundary_strategy(boundary["velocity_type"], "velocity")
            is BoundaryStrategy.FIXED_VALUE
        }
        # Every rank lists the planes of the case, also those it has no faces of.
        planes = {
            item.name: (item.velocity_type, boundary_strategy(item.velocity_type, "velocity"))
            for item in sorted(solver.case.boundaries, key=lambda item: item.name)
        }
        self._slip_types = {
            name: kind for name, (kind, rule) in planes.items() if rule is BoundaryStrategy.SLIP
        }
        self._empty_planes = [
            name for name, (_, rule) in planes.items() if rule is BoundaryStrategy.EMPTY
        ]

        self._prepare()
        self._write_geometry()
        self._update_mesh_flux()

    def _prepare(self) -> None:
        """Set up what a subclass needs before the mesh is placed for the first time."""

    # Geometry
    def _moving_points(self) -> dict[str, np.ndarray]:
        """Return the point arrays that follow the pose."""
        points = {
            "vertex_position": self._mesh_data["vertex_position"],
            "face_centre": self._geo_data["face_centre"],
            "cell_centre": self._geo_data["cell_centre"],
        }
        if "_visualization_mesh" in self._mesh_data:
            points["visualization"] = self._mesh_data["_visualization_mesh"]["vertex_position"]
        return points

    def _write_geometry(self) -> None:
        """Write the geometry of the current placement into the arrays of the solver."""
        for name, points in self._moving_points().items():
            points[...] = self.pose.apply(self._reference[name])
        # Vectors and gradients depend on the rotation alone.
        rotation = self.pose.rotation
        if np.array_equal(rotation, self._written_rotation):
            return
        for name in _VECTORS:
            self._geo_data[name][...] = self._reference[name] @ rotation.T
        if _OPERATOR in self._geo_data:
            self._geo_data[_OPERATOR] = _rotated_operator(self._reference_operator, rotation)
        self._geo_data.pop("_boundary_stencils", None)
        self._written_rotation = rotation

    def pose_at(self, time: float) -> RigidPose:
        """Return the accepted placement advanced to ``time``."""
        step = time - self.accepted_time
        if step == 0.0:
            return self.accepted_pose
        return advance_pose(self.kinematics, self.accepted_pose, self.accepted_time, step)

    def rotation_centre(self) -> np.ndarray:
        """Return the current position in m of the rotation centre."""
        return self.current_position(np.asarray(self.kinematics.rotation_centre))

    def current_position(self, points: np.ndarray) -> np.ndarray:
        """Return where points given on the placed mesh are now."""
        points = np.asarray(points, dtype=np.float64)
        return self.pose.apply(points.reshape(-1, 3)).reshape(points.shape)

    def mesh_velocity(self, points: np.ndarray) -> np.ndarray:
        """Return the rigid mesh velocity in m/s at current ``points``."""
        arm = np.asarray(points, dtype=np.float64) - self.rotation_centre()
        angular_velocity = self.kinematics.get_angular_velocity(self.time)
        return self.kinematics.get_velocity(self.time) + np.cross(angular_velocity, arm)

    def _update_mesh_flux(self) -> None:
        """Recompute the mesh flux ``u_mesh(x_f) . S_f`` of the current placement."""
        surface = self._geo_data["face_area_vector"]
        arm = self._geo_data["face_centre"] - self.rotation_centre()
        self.mesh_face_flux[:] = surface @ self.kinematics.get_velocity(self.time) + np.cross(
            arm, surface
        ) @ self.kinematics.get_angular_velocity(self.time)

    def move_to(self, time: float, pose: RigidPose | None = None) -> np.ndarray:
        """Place the mesh at ``time`` and return the face area vectors before the move.

        ``pose`` defaults to the accepted placement advanced to ``time``.
        Collective in a partitioned run.
        """
        previous_surface = np.array(self._geo_data["face_area_vector"])
        self.pose = self.pose_at(time) if pose is None else pose
        self.time = float(time)
        self._write_geometry()
        self._update_mesh_flux()
        self._check_empty_planes()
        return previous_surface

    def accept(self, time: float) -> None:
        """Accept the current placement as that of the solver time ``time``.

        The fluid force on the walls of an elastically mounted body then drives
        its next interval. Collective in a partitioned run.
        """
        placed_time = self.time
        self.time = self.accepted_time = float(time)
        self.accepted_pose = self.pose
        if isinstance(self.kinematics, MountedBody):
            from ..sampling.forces import wall_loads

            loads = wall_loads(self._solver, self.kinematics.mount.patch_names)
            force = sum((load.total_force for load in loads.values()), np.zeros(3))
            self.kinematics.accept(self.time, force, placed_time)

    # Restart
    def state_arrays(self) -> dict[str, np.ndarray]:
        """Return the arrays a backup needs beside the pose."""
        if isinstance(self.kinematics, MountedBody):
            return self.kinematics.state_arrays()
        return {}

    def restore(
        self,
        time: float,
        rotation: np.ndarray,
        translation: np.ndarray,
        state: dict[str, np.ndarray] | None = None,
    ) -> None:
        """Place the mesh at the accepted time of a backup.

        Parameters
        ----------
        time : float
            Accepted time in s.
        rotation, translation : numpy.ndarray
            Accepted pose.
        state : dict of str to numpy.ndarray, optional
            Arrays of :meth:`state_arrays`.
        """
        self.accepted_time = float(time)
        self.accepted_pose = RigidPose(np.array(rotation), np.array(translation))
        if isinstance(self.kinematics, MountedBody):
            if state is None:
                raise ValueError("The backup lacks the state of the elastically mounted body")
            self.kinematics.restore(self.accepted_time, state)
        self.move_to(self.accepted_time, self.accepted_pose)

    # Boundaries
    def _crosses_plane(self, boundary: BoundaryPatchData, tolerance: float, floor: float) -> bool:
        """Return whether faces of a patch move along their normal.

        The normal speed counts above ``tolerance`` times the mesh speed, or
        times ``floor`` in m/s when that is larger.
        """
        faces, _ = patch_slices(boundary, self._mesh_data)
        area = np.linalg.norm(self._geo_data["face_area_vector"][faces], axis=1)
        speed = np.linalg.norm(self.mesh_velocity(self._geo_data["face_centre"][faces]), axis=1)
        limit = tolerance * max(float(np.max(speed, initial=0.0)), floor)
        return bool(np.any(np.abs(self.mesh_face_flux[faces]) > limit * area))

    def _check_empty_planes(self) -> None:
        """Stop when a two-dimensional mesh leaves its plane; collective."""
        if not self._empty_planes:
            return
        crossed = any(
            self._crosses_plane(boundary, 1.0e-9, 1.0)
            for boundary in self._boundaries
            if boundary["name"] in self._empty_planes
        )
        if not self._parallel.global_all(not crossed):
            raise ValueError(
                f"Mesh motion moves the empty patches {self._empty_planes} out of their plane; "
                "a two-dimensional mesh may only translate in its plane and rotate about the "
                "span axis"
            )

    def update_boundaries(self) -> None:
        """Give walls and slip planes the velocity of the current placement.

        Collective: a slip plane that moves along its normal changes the
        momentum operator on all ranks.
        """
        patches = {boundary["name"]: boundary for boundary in self._boundaries}
        moving = {}
        for name in self._slip_types:
            crosses = name in patches and self._crosses_plane(patches[name], 1.0e-12, 1.0e-300)
            moving[name] = not self._parallel.global_all(not crosses)
        solver = self._solver
        for name, boundary in patches.items():
            faces, ghosts = patch_slices(boundary, self._mesh_data)
            if name in self._wall_velocity:
                velocity, solver.volumetric_face_flux[faces] = self._wall_motion(name, faces)
                boundary["velocity_value_field"] = solver.velocity[ghosts] = velocity
            elif name in self._slip_types:
                if moving[name]:
                    self._move_slip_plane(boundary, faces)
                elif boundary["velocity_type"] != self._slip_types[name]:
                    boundary["velocity_type"] = self._slip_types[name]
                    for key in _MOVING_PLANE_KEYS:
                        boundary.pop(key, None)
                solver.volumetric_face_flux[faces] = self.mesh_face_flux[faces]

    def _wall_motion(self, name: str, faces: slice) -> tuple[np.ndarray, np.ndarray]:
        """Return the velocity in m/s and the flux in m^3/s of the faces of a wall."""
        relative = self._wall_velocity[name] @ self.pose.rotation.T
        velocity = self.mesh_velocity(self._geo_data["face_centre"][faces]) + relative
        return velocity, np.einsum("ij,ij->i", velocity, self._geo_data["face_area_vector"][faces])

    def _move_slip_plane(self, boundary: BoundaryPatchData, faces: slice) -> None:
        """Give a slip plane the normal velocity of the mesh and no shear."""
        area = np.linalg.norm(self._geo_data["face_area_vector"][faces], axis=1)
        boundary["velocity_type"] = "mixed_velocity"
        boundary["normal_velocity_field"] = self.mesh_face_flux[faces] / area
        boundary["tangential_velocity_normal_gradient_field"] = np.zeros((len(area), 3))
        boundary["max_removed_normal_gradient_normal_component"] = 0.0
        update_mixed_velocity_boundary(
            self._solver.velocity, boundary, self._mesh_data, self._geo_data
        )

    # Fluxes
    def reexpress_flux(
        self, flux: np.ndarray, velocity: np.ndarray, previous_surface: np.ndarray
    ) -> None:
        """Carry a stored face flux onto the turned faces, in place.

        The interpolated part ``U_f . S_f`` follows the new face; the
        Rhie-Chow part ``phi - U_f . S_f`` is a scalar of the face and stays.

        Parameters
        ----------
        flux : numpy.ndarray
            Face flux in m^3/s.
        velocity : numpy.ndarray
            Velocity in m/s of the cells and boundary ghosts at the same time level.
        previous_surface : numpy.ndarray
            Face area vectors in m^2 before the move.
        """
        n_interior = self._n_interior
        owners = self._mesh_data["owners"][:n_interior]
        weight = self._geo_data["face_interpolation_weight"][:n_interior, np.newaxis]
        face_velocity = np.concatenate(
            (
                weight * velocity[self._mesh_data["neighbours"]]
                + (1.0 - weight) * velocity[owners],
                velocity[self._n_cells : self._n_cells + self._n_faces - n_interior],
            )
        )
        flux += np.einsum(
            "ij,ij->i", face_velocity, self._geo_data["face_area_vector"] - previous_surface
        )
