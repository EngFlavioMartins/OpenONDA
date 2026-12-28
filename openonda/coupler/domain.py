"""One FVM domain of a coupled run.

A coupled run holds one particle set and one or more FVM domains, each with its
own mesh, mesh motion, outer boundary and transfer region. A
:class:`CoupledDomain` carries what belongs to one domain: its FVM solver, the
frame of its mesh, its vorticity transfer and the boundary data of its outer
boundary. The particle set, the coupling clock and the free stream belong to the
:class:`~openonda.coupler.solver.CoupledSolver`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from openonda.core.clock import time_tolerance
from openonda.core.parallel import collective_phase
from openonda.runtime import threads_of_waiting_ranks

from .boundary import (
    BoundaryData,
    BoundaryFaces,
    evaluate_boundary_data,
    reference_speed,
    report_coupling_patch_quality,
)
from .boundary_mismatch import compare_boundary_velocity
from .frame import MeshFrame, points_bounds
from .geometry import SolidBoundary, TriangulatedWall
from .reporting import PhaseSeconds, format_coupler_log
from .sheet_velocity import sheet_velocity
from .solid import PlacedSolidBoundary
from .transfer_result import TransferResult
from .vorticity_transfer import VorticityTransfer

if TYPE_CHECKING:
    from openonda.core.kinematics import RigidPose
    from openonda.fvm import FVMCase, FVMSolver
    from openonda.vpm import VPMSolver

    from .config import CouplerConfig
    from .solver import CoupledSolver

logger = logging.getLogger("openonda.coupler")

INTERVAL_PHASES = ("boundary", "fvm", "transfer")
"""Phases of one domain whose wall time each coupling interval records."""


@dataclass(frozen=True, slots=True)
class BoundaryCorrection:
    """Change of the boundary data from the particle predictor to the accepted ones.

    Attributes
    ----------
    change : BoundaryData
        Accepted boundary data at the end of a coupling interval less those of
        the predictor.
    interval : float
        Length of that coupling interval in s.
    """

    change: BoundaryData
    interval: float

    def rates(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the mean rates of change of the velocity in m/s^2 and the gradient in 1/s^2."""
        return self.change.velocity / self.interval, self.change.normal_gradient / self.interval


def _rotate_tensors_to_body(tensors: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Return ``rotation.T @ tensor @ rotation`` for tensors of shape ``(n, 3, 3)``.

    Two flat ``(3 n, 3) @ (3, 3)`` products replace the stacked product, which
    calls one 3 x 3 matrix product per tensor.
    """
    n = len(tensors)
    # (R^T G)^T = G^T R, row by row
    left = (tensors.transpose(0, 2, 1).reshape(3 * n, 3) @ rotation).reshape(n, 3, 3)
    left = np.ascontiguousarray(left.transpose(0, 2, 1))
    return (left.reshape(3 * n, 3) @ rotation).reshape(n, 3, 3)


def _largest_fvm_step(fvm_case: FVMCase) -> float | None:
    """Return the largest FVM step size in s a case allows, ``None`` without a limit."""
    control = fvm_case.numerics.time_step_control
    limit = fvm_case.numerics.time_step_size if control is None else control.maximum_time_step_size
    return None if limit is None else float(limit)


class CoupledDomain:
    """One FVM domain of a coupled run: its solver, frame, transfer and boundary data.

    Parameters
    ----------
    coupler : CoupledSolver
        The coupled solver that holds the particle set and the clock.
    fvm_case : FVMCase
        Mesh, mesh motion, flow settings and output of this domain.
    config : CouplerConfig
        Coupling settings; those of
        :data:`~openonda.coupler.config.types.DOMAIN_SETTINGS` belong to this
        domain, the others equal those of every domain.
    fvm_solver : FVMSolver
        The constructed FVM solver of ``fvm_case``.
    follows_mesh : bool
        Whether the particle frame translates with this mesh (one domain).

    Attributes
    ----------
    name : str
        The FVM case name, which names the domain in diagnostics and backups.
    frame : MeshFrame
        Translation and rotation of the mesh seen from the particle frame.
    freestream_velocity : numpy.ndarray
        Free stream in m/s relative to this mesh.
    fvm_domain_bounds : numpy.ndarray
        Bounds (xmin, xmax, ymin, ymax, zmin, zmax) of the FVM domain in m, in
        body coordinates.
    vorticity_transfer : VorticityTransfer
        Transfer of the FVM vorticity to the particles.
    body_faces, faces : BoundaryFaces
        Faces of the outer boundary in body coordinates, and in the particle
        frame at the end of the interval.
    interval_pose : RigidPose or None
        Mesh pose at the end of the interval; ``None`` for a mesh at rest in
        the particle frame.
    boundary_data : BoundaryData or None
        Boundary data at the start of the coming interval.
    correction, previous_correction : BoundaryCorrection or None
        Corrections of the last two converged coupling intervals.
    fvm_time_step_size : float
        Current FVM step size in s.
    maximum_fvm_time_step_size : float or None
        Largest FVM step size in s, ``None`` without a limit.
    n_fvm_substeps : int
        FVM steps of the last coupling interval.
    nominal_fvm_substeps_per_vpm_step : int
        FVM steps of one coupling interval at the initial step sizes.
    last_transfer_result : TransferResult or None
        Result of the last transfer on the root rank.
    interval_seconds : PhaseSeconds
        Wall time in s of the ``INTERVAL_PHASES`` in the current interval.
    """

    fvm_domain_bounds: np.ndarray
    vorticity_transfer: VorticityTransfer
    body_faces: BoundaryFaces
    faces: BoundaryFaces

    def __init__(
        self,
        coupler: CoupledSolver,
        fvm_case: FVMCase,
        config: CouplerConfig,
        fvm_solver: FVMSolver,
        *,
        follows_mesh: bool,
    ) -> None:
        self.coupler = coupler
        self.name = fvm_case.name
        self.fvm_case = fvm_case
        self.config = config
        self.fvm_solver = fvm_solver
        self.frame = MeshFrame(fvm_solver, follows_mesh=follows_mesh)
        self.freestream_velocity = config.freestream_velocity_vector
        self.interval_pose: RigidPose | None = None

        self.boundary_data: BoundaryData | None = None
        self.correction: BoundaryCorrection | None = None
        self.previous_correction: BoundaryCorrection | None = None

        self.fvm_time_step_size = float(fvm_case.numerics.time_step_size)
        self.maximum_fvm_time_step_size = _largest_fvm_step(fvm_case)
        self.n_fvm_substeps = 1
        self.nominal_fvm_substeps_per_vpm_step = 1

        # Wall revisions at the set-up, which identify deforming walls in a backup.
        self.setup_wall_revisions: tuple[str, ...] = ()
        # FVM time in s of the mesh the transfer geometry was built from.
        self._transfer_geometry_time: float | None = None
        self._corners: tuple[np.ndarray, np.ndarray] | None = None

        self.last_transfer_result: TransferResult | None = None
        self.fvm_gather_seconds = 0.0
        self.interval_seconds = PhaseSeconds()
        self.boundary_flux_diagnostics: dict[str, float] = {}
        self.boundary_mismatch_diagnostics: dict[str, float] = {}
        self.boundary_induction_diagnostics: dict[str, Any] = {}
        # Doublings of the mismatch above its warning level that have been reported.
        self.boundary_mismatch_warning_level = -1

    # Shared state of the coupled solver

    @property
    def vpm_solver(self) -> VPMSolver | None:
        """The particle solver on the root rank, ``None`` elsewhere."""
        return self.coupler.vpm_solver

    @property
    def comm(self) -> Any:
        """MPI communicator of the run, ``None`` in a serial run."""
        return self.coupler.comm

    @property
    def is_root(self) -> bool:
        """Whether this rank holds the particles."""
        return self.coupler.is_root

    @property
    def time(self) -> float:
        """Physical time in s of the FVM solver."""
        return self.fvm_solver.time

    # Set-up

    def read_bounds(self) -> None:
        """Read the bounds of the FVM domain from its patches other than walls (collective)."""
        fvm = self.fvm_solver
        patch = self.config.outer_boundary_patch
        names = [patch] + [
            boundary.name
            for boundary in self.fvm_case.boundaries
            if boundary.name != patch and boundary.mesh_type != "wall"
        ]
        centres = [
            self.frame.mesh_to_body(fvm.gather_boundary_face_centre_coordinates(name))
            for name in names
        ]
        bounds = None
        with collective_phase(self.comm, "FVM domain bounds"):
            if self.is_root:
                if len(centres[0]) == 0:
                    raise ValueError(f"The coupling patch {patch!r} of {self.name!r} has no faces")
                bounds = points_bounds(np.concatenate(centres))
        self.fvm_domain_bounds = fvm.parallel.bcast(bounds)

    def create_transfer(self) -> None:
        """Create the vorticity transfer and read the FVM cells and walls (collective)."""
        coupler = self.coupler
        speed = self.config.maximum_freestream_speed
        if self.frame.moving:
            speed = self.frame.maximum_relative_speed(
                coupler.absolute_freestream,
                self.fvm_solver.time,
                coupler.end_time,
                coupler.maximum_coupling_time_step_size,
                self.fvm_domain_bounds,
            )
        self.vorticity_transfer = VorticityTransfer(self, maximum_speed=speed)
        self.vorticity_transfer.read_mesh(self.fvm_solver)

    def build_transfer(self, lattice_anchor: np.ndarray | None) -> None:
        """Build the transfer lattice on a node in m, ``None`` off the root rank (collective)."""
        transfer = self.vorticity_transfer
        transfer.build(self.fvm_solver, lattice_anchor)
        self._transfer_geometry_time = self.fvm_solver.time
        self.setup_wall_revisions = transfer.wall_revisions
        if self.deforming:
            self._check_rigid_outer_boundary()

    def read_outer_boundary(self) -> None:
        """Read the faces of the outer boundary and report their cells (collective)."""
        fvm = self.fvm_solver
        patch = self.config.outer_boundary_patch
        self.body_faces = BoundaryFaces(
            centre=self.frame.mesh_to_body(fvm.gather_boundary_face_centre_coordinates(patch)),
            normal=self.frame.vectors_to_body(fvm.gather_boundary_face_normal(patch)),
            area=fvm.gather_boundary_face_area(patch),
        )
        self.faces = self._faces_at(None)
        owner_offset = fvm.gather_boundary_face_owner_offset(patch)
        if self.is_root:
            report_coupling_patch_quality(self.faces, owner_offset)

    def _faces_at(self, pose: RigidPose | None) -> BoundaryFaces:
        """Return the faces of the outer boundary in the particle frame at a mesh pose."""
        return BoundaryFaces(
            centre=self.frame.from_body(self.body_faces.centre, pose),
            normal=self.frame.vectors_from_body(self.body_faces.normal, pose),
            area=self.body_faces.area,
        )

    # Moving and deforming walls

    @property
    def deforming(self) -> bool:
        """Whether the walls of the mesh deform."""
        motion = self.fvm_solver.mesh_motion
        return motion is not None and motion.deformation is not None

    @property
    def walls_move(self) -> bool:
        """Whether the domain has walls that move or deform in the particle frame."""
        has_walls = self.vorticity_transfer.solid_boundary is not None
        return has_walls and (self.frame.moves or self.deforming)

    def _check_rigid_outer_boundary(self) -> None:
        """Refuse a deformation that reaches the outer boundary (collective)."""
        patch = self.config.outer_boundary_patch
        weight = self.fvm_solver.mesh_motion.maximum_patch_weight(patch)
        if weight > 0.0:
            raise ValueError(
                f"The deformation of {self.name!r} moves the coupling patch {patch!r} "
                f"(blending weight {weight:.3g}); reduce rigid_distance + blend_distance "
                "below the distance from the walls to the outer boundary"
            )

    def _solid_velocity(self, points: np.ndarray) -> np.ndarray:
        """Return the velocity in m/s of body points in the deforming solid at the FVM time."""
        return self.fvm_solver.mesh_motion.solid_velocity(points, self.fvm_solver.time)

    def outer_flux_target(self, time: float) -> float:
        """Return the net outflow in m^3/s that the outer boundary carries at ``time`` in s.

        It is the rate at which the volume of deforming bodies grows, zero otherwise.
        """
        if not self.deforming:
            return 0.0
        with threads_of_waiting_ranks():
            return -self.fvm_solver.mesh_motion.wall_volume_rate(time)

    def outer_source_velocity(self, points: np.ndarray, time: float) -> np.ndarray | None:
        """Return the velocity in m/s that the deforming solid induces; ``None`` without one.

        The particles carry the vorticity of the fluid only. The motion of a
        deforming solid adds the flow of its divergence and curl, which the
        particles inside the walls cannot hold. Outside the solid that flow
        equals the one of a source sheet ``n.v`` and a vortex sheet ``n x v``
        on its walls (``n`` out of the solid, ``v`` the wall velocity), summed
        here over the wall triangles: line elements between the slip planes of
        a particle slab, point elements otherwise.

        Parameters
        ----------
        points : numpy.ndarray
            Points in frame coordinates in m, shape ``(n, 3)``.
        time : float
            Time in s of the wall motion.

        Notes
        -----
        The root rank calls it while the other ranks wait, and uses their cores.
        """
        if not self.deforming:
            return None
        motion = self.fvm_solver.mesh_motion
        with threads_of_waiting_ranks():
            centre, area, velocity = motion.wall_elements(time)
        # The area vectors point into the solid.
        source = -np.einsum("ij,ij->i", area, velocity)
        vortex = -np.cross(area, velocity)
        if self.frame.moves:
            centre = self.frame.from_body(centre, self.interval_pose)
            vortex = self.frame.vectors_from_body(vortex, self.interval_pose)
        planar = self.coupler.is_planar
        if planar:
            # Line elements per unit span of the walls, about the z axis only.
            span = motion.wall_span()
            source = source / span
            vortex = np.column_stack((np.zeros((len(vortex), 2)), vortex[:, 2] / span))
        with threads_of_waiting_ranks():
            return sheet_velocity(points, centre, source, vortex, planar)

    def _shared_corners(self, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the first corner at each distinct point and the point of each corner.

        A deformation keeps shared corners together, so the result of an earlier
        time is used again after a check.
        """
        if self._corners is not None and len(self._corners[1]) == len(triangles):
            first, corners = self._corners
            if np.array_equal(triangles[first][corners], triangles):
                return self._corners
        _, first, corners = np.unique(triangles, axis=0, return_index=True, return_inverse=True)
        self._corners = first, corners.ravel()
        return self._corners

    def _deformed_walls_at(
        self, time_end: float
    ) -> tuple[SolidBoundary, Callable[[np.ndarray], np.ndarray], float]:
        """Return the walls deformed on to ``time_end``, the map there and their largest travel.

        The particles of an interval see the walls where the FVM walls will be
        at its end. The map moves body points next to the walls from the current
        time to ``time_end``; the travel is in m.
        """
        triangles = self.vorticity_transfer.wall_triangles.reshape(-1, 3)
        # The triangles share their corners, so the motion is evaluated once for each point.
        first, corners = self._shared_corners(triangles)
        motion, time = self.fvm_solver.mesh_motion, self.fvm_solver.time

        def advance(points: np.ndarray) -> np.ndarray:
            return motion.advance_wall_points(points, time, time_end)

        points = triangles[first]
        moved = advance(points)
        travel = float(np.max(np.linalg.norm(moved - points, axis=1)))
        wall = TriangulatedWall(moved[corners].reshape(-1, 3, 3), self.fvm_domain_bounds)
        return SolidBoundary((wall,)), advance, travel

    def walls_in_frame(
        self, time: float, *, at_interval_end: bool
    ) -> SolidBoundary | PlacedSolidBoundary | None:
        """Return the walls as the particles see them, ``None`` for a domain without walls.

        Parameters
        ----------
        time : float
            Time in s of the walls: that of the FVM mesh, or the interval end.
        at_interval_end : bool
            Whether to place the walls where they will be at the interval end.
        """
        walls = self.vorticity_transfer.solid_boundary
        if not self.walls_move:
            return walls
        pose = self.frame.accepted_pose
        if not at_interval_end:
            return PlacedSolidBoundary(walls, self.frame, pose, time)
        advance, travel = None, 0.0
        if self.deforming:
            walls, advance, travel = self._deformed_walls_at(time)
        return PlacedSolidBoundary(
            walls,
            self.frame,
            self.interval_pose,
            time,
            start_pose=pose,
            advance=advance,
            travel=travel,
        )

    def refresh_deforming_geometry(self) -> bool:
        """Rebuild the transfer from the deformed mesh if it has moved on (collective).

        Returns whether the geometry was rebuilt.
        """
        if not self.deforming or self._transfer_geometry_time == self.fvm_solver.time:
            return False
        transfer = self.vorticity_transfer
        transfer.read_mesh(self.fvm_solver)
        transfer.build(self.fvm_solver, transfer.lattice_anchor, log=False)
        self._transfer_geometry_time = self.fvm_solver.time
        return True

    def place_for_interval(self, time_end: float) -> None:
        """Begin an interval: move the outer-boundary faces to the mesh pose at its end in s."""
        self.interval_seconds = PhaseSeconds.fromkeys(INTERVAL_PHASES, 0.0)
        if self.frame.moves:
            self.interval_pose = self.frame.pose_at(time_end)
            self.faces = self._faces_at(self.interval_pose)

    def remeshing_region_in_frame(self, *, at_interval_end: bool) -> tuple[float, ...]:
        """Return the bounds in m of the remeshing region in the particle frame.

        The region moves with a translating mesh but keeps its body axes on a
        rotating one, which is enough to select the particles whose strain does
        not limit the interval.
        """
        box = self.vorticity_transfer.lattice.remeshing_region_bounds
        if self.frame.translates:
            pose = self.interval_pose if at_interval_end else None
            box = box + np.repeat(self.frame.offset(pose), 2)
        return tuple(float(value) for value in box)

    # Phases of a coupling interval

    def _evaluate_boundary_data(self, *, predictor: bool) -> BoundaryData:
        """Return the boundary data from the present particles (collective)."""
        with collective_phase(self.comm, "VPM boundary evaluation"):
            if self.is_root:
                return evaluate_boundary_data(self, predictor=predictor)
        return BoundaryData.empty()

    def initialize_boundary_data(self) -> None:
        """Evaluate the boundary data of the first interval (collective).

        The root rank of a continued run already holds those of the backup.
        """
        with collective_phase(self.comm, "initial boundary data"):
            if self.boundary_data is not None:
                return
            if not self.is_root:
                self.boundary_data = BoundaryData.empty()
                return
            self.boundary_data = evaluate_boundary_data(self, predictor=True)
            logger.info(format_coupler_log("coupling history, initial time level stored"))

    def predict_boundary_data(self) -> BoundaryData:
        """Return the end-of-interval boundary data from the particle predictor (collective)."""
        with self.interval_seconds.phase("boundary"):
            return self._evaluate_boundary_data(predictor=True)

    def renew_boundary_data(self) -> None:
        """Take the start data of the next interval from the particles after the transfers.

        The FVM is not solved again. Collective.
        """
        with self.interval_seconds.phase("boundary"):
            imposed = self.boundary_data
            self.boundary_data = self._evaluate_boundary_data(predictor=False)
            if self.is_root:
                velocity = self.boundary_data.velocity
                change = np.linalg.norm(velocity - imposed.velocity, axis=1)
                largest = float(np.max(change)) / reference_speed(self, velocity)
                logger.info(
                    format_coupler_log(
                        "boundary update, post transfer",
                        ("velocity difference, max", f"{largest:.3e}", "U_ref"),
                    )
                )

    def advance_fvm(self, end_data: BoundaryData) -> None:
        """Advance the FVM to the interval end with boundary data interpolated in time.

        ``end_data`` are the boundary data at the interval end; they become the
        start data of the next interval. Collective.
        """
        with self.interval_seconds.phase("fvm"):
            self._advance_fvm_substeps(end_data)
            compare_boundary_velocity(self, end_data.velocity)
            self.boundary_data = end_data

    def _advance_fvm_substeps(self, end_data: BoundaryData) -> None:
        """Advance the FVM steps of the interval from ``boundary_data`` to ``end_data``."""
        fvm, frame, start_data = self.fvm_solver, self.frame, self.boundary_data
        patch = self.config.outer_boundary_patch
        time_start = fvm.time
        time_end = self.coupler.coupling_time(self.coupler.step + 1)
        tolerance = time_tolerance(time_end)
        # The normal gradients turn with their faces and are interpolated in body axes.
        start_gradient = frame.vectors_to_body(start_data.normal_gradient, frame.accepted_pose)
        end_gradient = frame.vectors_to_body(end_data.normal_gradient, frame.pose_at(time_end))
        self.n_fvm_substeps = 0
        while time_end - fvm.time > tolerance:
            step_size = fvm.select_next_time_step_size(
                additional_event_schedules=self.coupler.event_schedules(), stop_time=time_end
            )
            is_last = time_end - fvm.time <= step_size + tolerance
            step_end = time_end if is_last else fvm.time + step_size
            self.fvm_time_step_size = step_end - fvm.time
            fraction = (step_end - time_start) / (time_end - time_start)
            normal_velocity = (
                1.0 - fraction
            ) * start_data.normal_velocity + fraction * end_data.normal_velocity
            normal_gradient = (1.0 - fraction) * start_gradient + fraction * end_gradient
            fvm.set_mixed_velocity_boundary_condition(
                normal_velocity,
                frame.vectors_from_body(normal_gradient, frame.pose_at(step_end)),
                patch,
            )
            fvm.set_flux_consistent_pressure_boundary_condition(patch)
            # The coupling iterations write the output once they accept the interval.
            fvm.advance(
                defer_output=self.config.max_coupling_iterations > 1,
                time=step_end,
                time_step_size=self.fvm_time_step_size,
            )
            self.n_fvm_substeps += 1

    def transfer_vorticity(self) -> TransferResult | None:
        """Replace the particles of the remeshing region by the FVM vorticity (collective).

        Returns the result on the root rank and ``None`` elsewhere.
        """
        with self.interval_seconds.phase("transfer"):
            started = time.perf_counter()
            self.refresh_deforming_geometry()
            velocity, gradient = self._flow_in_body_axes()
            self.fvm_gather_seconds = time.perf_counter() - started
            self.last_transfer_result = None
            with collective_phase(self.comm, "vorticity transfer"):
                if self.is_root:
                    # The first transfer at the start precedes any boundary data.
                    data = (
                        BoundaryData.empty() if self.boundary_data is None else self.boundary_data
                    )
                    with threads_of_waiting_ranks():
                        self.last_transfer_result = self.vorticity_transfer.transfer(
                            self.vpm_solver,
                            velocity,
                            gradient,
                            interval=self.coupler.vpm_time_step_size,
                            freestream_speed=float(np.linalg.norm(self.freestream_velocity)),
                            reference_speed=reference_speed(self, data.velocity),
                            solid_velocity=self._solid_velocity if self.deforming else None,
                        )
        return self.last_transfer_result

    def _flow_in_body_axes(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the cell velocities and velocity gradients the transfer reads (collective).

        On a moving mesh the velocity is taken relative to the rotation centre of
        the mesh, in body axes, so that the walls of a translating mesh are at
        rest; the gradient ``G[i, j] = d(u_j)/d(x_i)`` is turned to body axes.
        """
        frame = self.frame
        velocity = self.fvm_solver.gather_velocity_field()
        gradient = self.fvm_solver.gather_velocity_gradient_field()
        if frame.moving:
            velocity = frame.vectors_to_body(velocity - frame.mesh_velocity(self.fvm_solver.time))
            if frame.rotates:
                gradient = _rotate_tensors_to_body(gradient, frame.rotation())
        return velocity, gradient

    # Output

    def frame_is_due(self) -> bool:
        """Return whether the FVM writes a frame of the current step by its own schedule."""
        schedule = self.fvm_case.output.schedule
        fvm = self.fvm_solver
        return schedule is not None and schedule.is_due(
            fvm.step, fvm.time, fvm.solved_time_step_size
        )


__all__ = ["INTERVAL_PHASES", "BoundaryCorrection", "CoupledDomain"]
