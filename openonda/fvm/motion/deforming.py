"""Motion of a finite-volume mesh whose walls deform, in ALE form.

On top of the rigid motion of :class:`~.rigid.RigidMeshMotion` every point ``X``
of the placed mesh moves to ``pose(X + w(X) d(X, t))``: the deformation ``d`` of
the walls, blended to zero away from them.

The cells change shape and volume, so the geometry of the deforming zone is
recomputed at every placement such that the geometric conservation law holds:

* A cell is bounded by the fan triangles of its faces, each split about the mean
  of its vertices, so its volume changes exactly by what its faces sweep.
* Between two placements, with vertices on straight lines, a fan triangle sweeps
  ``d_c . (S_0 + 4 S_1/2 + S_1) / 6``, with ``d_c`` the mean displacement of its
  corners and ``S`` its area vector at the start, the middle and the end.
* The mesh flux takes the coefficients of the time scheme, ``dV_f / dt`` for
  implicit Euler and ``(a0 dV_f^n - a2 dV_f^(n-1)) / dt`` for BDF2, so its sum
  over a cell is the volume change of the momentum time term and a uniform flow
  stays uniform.

A wall moves with the mean velocity of its vertices, with the normal component
corrected so that no fluid crosses it. In a partitioned run the halo cells take
their centres and volumes from their owners. The deformation must be periodic
across cyclic patches, which keep their pairing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

from openonda.core._numba import cacheable_njit as njit
from openonda.core.kinematics import RigidPose

from ..assemble.time_integration import backward_coefficients
from ..fields.least_squares import least_squares_geometry
from ..mesh.coupled import connect_cyclic_cells
from ..mesh.data import patch_slices
from ..mesh.geometry import (
    between,
    compute_cells,
    compute_faces,
    compute_interpolation,
    cross,
    dot,
    row,
)
from ..mesh.topology import build_cell_face_csr, pack_face_nodes
from .elastic import ElasticMount
from .mesh_motion import MeshMotion
from .rigid import RigidMeshMotion

if TYPE_CHECKING:
    from ..core.solver import FVMSolver

MINIMUM_VOLUME_RATIO = 0.1
"""Smallest volume a cell may deform to, as a fraction of its initial volume."""
CELL_VOLUME_OLD = "_cell_volume_old"
"""``geo_data`` key of the cell volumes at the last accepted time, ``V^n``."""
CELL_VOLUME_OLDER = "_cell_volume_older"
"""``geo_data`` key of the cell volumes one accepted step earlier, ``V^(n-1)``."""


@dataclass(frozen=True)
class DeformingZone:
    """The part of a mesh that a deformation changes, as sorted indices.

    Attributes
    ----------
    points : numpy.ndarray
        Vertices that move relative to the rigid mesh.
    faces : numpy.ndarray
        Faces with such a vertex.
    cells : numpy.ndarray
        Cells with such a face.
    cell_faces : numpy.ndarray
        All faces of those cells.
    """

    points: np.ndarray
    faces: np.ndarray
    cells: np.ndarray
    cell_faces: np.ndarray


@njit(cache=True)
def _swept_volumes(
    selected: np.ndarray,
    nodes: np.ndarray,
    offsets: np.ndarray,
    old: np.ndarray,
    new: np.ndarray,
    swept: np.ndarray,
) -> None:
    """Write the volume that the ``selected`` faces sweep between two placements of the vertices.

    It is positive along the area vector of the face, out of its owner cell.
    """
    mean = np.empty((2, 3))
    for face in selected:
        first, last = offsets[face], offsets[face + 1]
        mean[:] = 0.0
        for position in range(first, last):
            for axis in range(3):
                mean[0, axis] += old[nodes[position], axis]
                mean[1, axis] += new[nodes[position], axis]
        mean /= last - first
        total = 0.0
        for position in range(first, last):
            start = nodes[position]
            end = nodes[first if position + 1 == last else position + 1]
            a0, b0 = between(mean, 0, old, start), between(mean, 0, old, end)
            a1, b1 = between(mean, 1, new, start), between(mean, 1, new, end)
            a = 0.5 * (a0[0] + a1[0]), 0.5 * (a0[1] + a1[1]), 0.5 * (a0[2] + a1[2])
            b = 0.5 * (b0[0] + b1[0]), 0.5 * (b0[1] + b1[1]), 0.5 * (b0[2] + b1[2])
            # Twice the area vector of the triangle at the start, the middle and the end.
            surface0, surface, surface1 = cross(a0, b0), cross(a, b), cross(a1, b1)
            sweep = 0.0
            for axis in range(3):
                travel = (
                    (mean[1, axis] - mean[0, axis])
                    + (new[start, axis] - old[start, axis])
                    + (new[end, axis] - old[end, axis])
                ) / 3.0
                sweep += travel * (surface0[axis] + 4.0 * surface[axis] + surface1[axis])
            total += sweep / 12.0
        swept[face] = total


@njit(cache=True)
def _fan_volumes(
    selected: np.ndarray,
    cell_faces: np.ndarray,
    cell_offset: np.ndarray,
    owners: np.ndarray,
    face_mean: np.ndarray,
    area_vector: np.ndarray,
    cell_centre: np.ndarray,
    volume: np.ndarray,
) -> None:
    """Write the volume bounded by the fan triangles of the faces of the ``selected`` cells.

    The area vector of a fan triangle is normal to its edges at the face mean,
    so the divergence theorem gives ``V = sum_f S_f . (m_f - x_P) / 3`` with the
    face mean ``m_f``. A cell with plane faces keeps the volume of its pyramids.
    """
    for cell in selected:
        total = 0.0
        for face in cell_faces[cell_offset[cell] : cell_offset[cell + 1]]:
            height = between(cell_centre, cell, face_mean, face)
            flux = dot(row(area_vector, face), height)
            total += flux if owners[face] == cell else -flux
        volume[cell] = total / 3.0


@njit(cache=True)
def _vertex_means(
    first: int, last: int, nodes: np.ndarray, offsets: np.ndarray, values: np.ndarray
) -> np.ndarray:
    """Return the mean of a vertex vector over each of the faces ``first`` to ``last``."""
    result = np.zeros((last - first, 3))
    for face in range(first, last):
        for node in nodes[offsets[face] : offsets[face + 1]]:
            for axis in range(3):
                result[face - first, axis] += values[node, axis]
        result[face - first] /= offsets[face + 1] - offsets[face]
    return result


def _same_pose(first: RigidPose | None, second: RigidPose) -> bool:
    return (
        first is not None
        and np.array_equal(first.rotation, second.rotation)
        and np.array_equal(first.translation, second.translation)
    )


class DeformingMeshMotion(RigidMeshMotion):
    """Moves the mesh of a solver rigidly and deforms its walls and the cells around them.

    Parameters
    ----------
    motion : MeshMotion
        Initial placement, kinematics and deformation of the mesh.
    solver : FVMSolver
        Solver whose mesh and geometry arrays are changed in place.

    Attributes
    ----------
    zone : DeformingZone
        Vertices, faces and cells that the deformation changes.
    face_nodes, face_offset : numpy.ndarray
        Vertices of all faces and the position of each face among them.
    wall_triangles : numpy.ndarray
        Corners in m of the triangles of the deforming walls on all ranks, in
        the placed undeformed mesh, shape ``(n, 3, 3)``.
    reference_volume : numpy.ndarray
        Cell volumes in m^3 at the first placement.
    swept_volume : numpy.ndarray
        Volume in m^3 that each face swept since the accepted placement.
    enforce_quality : bool
        Whether a placement that folds a cell stops the run.
    """

    carries_absolute_flux = True

    def __init__(self, motion: MeshMotion, solver: FVMSolver) -> None:
        if motion.deformation is None:
            raise ValueError("DeformingMeshMotion needs a MeshMotion with a deformation")
        if isinstance(motion.kinematics, ElasticMount):
            raise ValueError("A deforming mesh cannot be elastically mounted")
        self.deformation = motion.deformation
        self.enforce_quality = True
        super().__init__(motion, solver)

    # Setup
    def _prepare(self) -> None:
        """Find the deforming zone and allocate the geometry of the deformed mesh."""
        mesh_data, geo_data = self._mesh_data, self._geo_data
        self._owners = np.asarray(mesh_data["owners"])
        self._neighbours = np.asarray(mesh_data["neighbours"])
        self._cell_faces = build_cell_face_csr(
            self._owners, self._neighbours, self._n_cells, self._n_faces
        )
        self.face_nodes, self.face_offset = pack_face_nodes(mesh_data["faces"])
        self.wall_triangles = self._deforming_wall_triangles()
        # The triangles share their corners, so the motion is evaluated once for each point.
        self._wall_points, self._wall_corners = np.unique(
            self.wall_triangles.reshape(-1, 3), axis=0, return_inverse=True
        )

        wall = cKDTree(self.wall_triangles.reshape(-1, 3))
        weight = self._blending_weight(wall, self._reference["vertex_position"])
        self.zone = self._deforming_zone(weight > 0.0)
        self._weight = weight[self.zone.points, np.newaxis]
        self._visualization_zone: np.ndarray | None = None
        if "visualization" in self._reference:
            weight = self._blending_weight(wall, self._reference["visualization"])
            self._visualization_zone = np.flatnonzero(weight > 0.0)
            self._visualization_weight = weight[self._visualization_zone, np.newaxis]

        self._coupled_faces = np.flatnonzero(np.asarray(mesh_data["boundary_neighbour_cell"]) >= 0)
        # Geometry of the deformed mesh before the rigid motion; the first
        # placement fills all of it, later ones change the zone.
        self._body = {
            name: np.zeros_like(geo_data[name])
            for name in (
                "face_centre",
                "face_area_vector",
                "face_area",
                "cell_centre",
                "cell_volume",
                "face_interpolation_weight",
                "cell_connection_vector",
                "wall_distance",
            )
        }
        self._face_mean = np.zeros((self._n_faces, 3))
        self._written_pose: RigidPose | None = None
        self.swept_volume = np.zeros(self._n_faces)
        self._previous_swept_volume = np.zeros(self._n_faces)

    def _deforming_wall_triangles(self) -> np.ndarray:
        """Return the triangles of the deforming walls of all ranks, collectively."""
        patches = {boundary["name"]: boundary for boundary in self._boundaries}
        names = self._mesh_data.get("global_boundary_names", tuple(patches))
        missing = [name for name in self.deformation.patches if name not in names]
        if missing:
            raise ValueError(f"MeshDeformation names unknown patches {missing}")
        corners = [np.empty(0, dtype=np.int64)]
        for name in self.deformation.patches:
            # A partition holds only the patches with faces on it.
            if name not in patches:
                continue
            first = patches[name]["start_face"]
            for face in range(first, first + patches[name]["n_faces"]):
                nodes = self.face_nodes[self.face_offset[face] : self.face_offset[face + 1]]
                fan = np.column_stack((np.full(len(nodes) - 2, nodes[0]), nodes[1:-1], nodes[2:]))
                corners.append(fan.ravel())
        triangles = self._reference["vertex_position"][np.concatenate(corners)].reshape(-1, 3, 3)
        if self._parallel.is_partitioned:
            triangles = np.concatenate(self._parallel.comm.allgather(triangles))
        if not len(triangles):
            raise ValueError(f"MeshDeformation patches {self.deformation.patches} have no faces")
        return triangles

    def _blending_weight(self, wall: cKDTree, points: np.ndarray) -> np.ndarray:
        """Return the weight of the deformation at points of the placed mesh."""
        distance, _ = wall.query(points, distance_upper_bound=self.deformation.outer_distance)
        return self.deformation.weight(distance)

    def _deforming_zone(self, moves: np.ndarray) -> DeformingZone:
        """Return the zone of the vertices where ``moves`` is true."""
        face_of_node = np.repeat(np.arange(self._n_faces), np.diff(self.face_offset))
        faces = np.unique(face_of_node[moves[self.face_nodes]])
        inner = faces[faces < self._n_interior]
        cells = np.unique(np.concatenate((self._owners[faces], self._neighbours[inner])))
        changes = np.zeros(self._n_cells, dtype=bool)
        changes[cells] = True
        bounds = changes[self._owners]
        bounds[: self._n_interior] |= changes[self._neighbours]
        return DeformingZone(np.flatnonzero(moves), faces, cells, np.flatnonzero(bounds))

    # Geometry
    def deformed_reference(self, time: float) -> np.ndarray:
        """Return the vertices in m, deformed to ``time``, before the rigid motion."""
        points = np.array(self._reference["vertex_position"])
        zone = self.zone.points
        points[zone] += self._weight * self.deformation.kinematics.displacement(points[zone], time)
        return points

    def _update_body(self, points: np.ndarray, zone: DeformingZone) -> None:
        """Recompute the geometry of the deformed mesh in ``zone`` from its vertices."""
        body = self._body
        compute_faces(
            zone.faces,
            self.face_nodes,
            self.face_offset,
            points,
            self._face_mean,
            body["face_centre"],
            body["face_area_vector"],
            body["face_area"],
        )
        compute_cells(
            zone.cells,
            *self._cell_faces,
            self._owners,
            body["face_centre"],
            body["face_area_vector"],
            body["cell_centre"],
            body["cell_volume"],
        )
        _fan_volumes(
            zone.cells,
            *self._cell_faces,
            self._owners,
            self._face_mean,
            body["face_area_vector"],
            body["cell_centre"],
            body["cell_volume"],
        )
        self._update_interpolation(body, zone.cell_faces)

    def _update_interpolation(self, geometry: dict[str, np.ndarray], faces: np.ndarray) -> None:
        """Recompute the quantities of ``faces`` that use cell centres."""
        compute_interpolation(
            faces,
            self._owners,
            self._neighbours,
            geometry["face_centre"],
            geometry["face_area_vector"],
            geometry["face_area"],
            geometry["cell_centre"],
            geometry["face_interpolation_weight"],
            geometry["cell_connection_vector"],
            geometry["wall_distance"],
        )

    def _write_geometry(self) -> None:
        """Write the geometry of the deformed mesh into the arrays of the solver; collective."""
        geo_data, body, pose = self._geo_data, self._body, self.pose
        is_first = self._written_pose is None
        all_faces = np.arange(self._n_faces)
        everything = DeformingZone(self.zone.points, all_faces, np.arange(self._n_cells), all_faces)
        points = self.deformed_reference(self.time)
        self._mesh_data["vertex_position"][...] = pose.apply(points)
        self._write_visualization_points()
        self._update_body(points, everything if is_first else self.zone)

        # A new pose moves all faces and cells, the deformation only those of the zone.
        zone = self.zone if _same_pose(self._written_pose, pose) else everything
        faces, cells, rotation = zone.cell_faces, zone.cells, pose.rotation.T
        for name in ("face_area", "face_interpolation_weight", "wall_distance"):
            geo_data[name][faces] = body[name][faces]
        geo_data["cell_volume"][cells] = body["cell_volume"][cells]
        geo_data["face_centre"][faces] = pose.apply(body["face_centre"][faces])
        geo_data["cell_centre"][cells] = pose.apply(body["cell_centre"][cells])
        for name in ("face_area_vector", "cell_connection_vector"):
            geo_data[name][faces] = body[name][faces] @ rotation
        geo_data["boundary_translation"][...] = self._reference["boundary_translation"] @ rotation
        self._written_pose = pose

        if self._parallel.is_partitioned:
            # A halo cell lacks faces here, so it takes its values from its owner.
            for name in ("cell_centre", "cell_volume"):
                self._parallel.exchange_halo(geo_data[name])
            self._update_interpolation(geo_data, all_faces)
        if len(self._coupled_faces):
            self._check_cyclic_pairs()
            connect_cyclic_cells(self._mesh_data, geo_data, self._coupled_faces)
        if geo_data["gradient_scheme"] == "lsq":
            geo_data.update(least_squares_geometry(self._mesh_data, geo_data))
        geo_data.pop("_boundary_stencils", None)
        if self._solver.turbulence is not None:
            self._solver.turbulence.update_filter_width(geo_data)
        if is_first:
            self._start_history()
        if self.enforce_quality:
            self._check_quality()

    def _start_history(self) -> None:
        """Take the first placement as the accepted one, before any volume was swept."""
        self.reference_volume = np.array(self._geo_data["cell_volume"])
        self._volume_old = self._volume_older = self.reference_volume
        self._accepted_points = np.array(self._mesh_data["vertex_position"])
        self._geo_data[CELL_VOLUME_OLD] = self._volume_old
        self._geo_data[CELL_VOLUME_OLDER] = self._volume_older

    def _write_visualization_points(self) -> None:
        """Move the vertices of the cells written to visualization files."""
        zone = self._visualization_zone
        if zone is None:
            return
        points = np.array(self._reference["visualization"])
        points[zone] += self._visualization_weight * self.deformation.kinematics.displacement(
            points[zone], self.time
        )
        self._mesh_data["_visualization_mesh"]["vertex_position"][...] = self.pose.apply(points)

    def _check_cyclic_pairs(self) -> None:
        """Stop when the deformation moves paired cyclic faces apart."""
        geo_data, faces = self._geo_data, self._coupled_faces
        centre, translation = geo_data["face_centre"], geo_data["boundary_translation"][faces]
        gap = centre[self._mesh_data["boundary_pair_face"][faces]] + translation - centre[faces]
        distance = float(np.linalg.norm(gap, axis=1).max())
        if distance > 1.0e-8 * max(float(np.linalg.norm(translation, axis=1).max()), 1.0):
            raise RuntimeError(
                f"The mesh deformation at t = {self.time:.6g} s moves paired cyclic faces apart "
                f"by {distance:.3g} m; it must be periodic across cyclic patches"
            )

    def _check_quality(self) -> None:
        """Stop when the deformation folds a cell or squeezes it too far; collective."""
        geo_data, parallel, n_interior = self._geo_data, self._parallel, self._n_interior
        n_owned = self._mesh_data.get("_n_owned", self._n_cells)
        volume = geo_data["cell_volume"][:n_owned]
        orientation = np.einsum(
            "ij,ij->i",
            geo_data["cell_connection_vector"][:n_interior],
            geo_data["face_area_vector"][:n_interior],
        )
        counts = {
            "cells with non-positive volume": volume <= 0.0,
            "inverted interior faces": orientation <= 0.0,
            "boundary faces crossed by their cell centre": geo_data["wall_distance"][n_interior:]
            <= 0.0,
        }
        problems = []
        for problem, failures in counts.items():
            count = parallel.global_sum(int(np.count_nonzero(failures)))
            if count:
                problems.append(f"{count} {problem}")
        ratio = parallel.global_min(
            float(np.min(volume / self.reference_volume[:n_owned], initial=np.inf))
        )
        if ratio < MINIMUM_VOLUME_RATIO:
            problems.append(f"cells compressed to {ratio:.3g} of their volume")
        if problems:
            raise RuntimeError(
                f"The mesh deformation at t = {self.time:.6g} s breaks the mesh: "
                + "; ".join(problems)
                + ". Reduce the deformation or widen MeshDeformation.blend_distance."
            )

    # Mesh flux and time levels
    def uses_bdf2(self) -> bool:
        """Return whether the next step uses the volumes of two earlier times."""
        schemes = self._solver.case.numerics.schemes
        return schemes.time_scheme == "backward" and self._solver.n_committed_time_steps >= 1

    def _update_mesh_flux(self) -> None:
        """Recompute the swept volumes and the mesh flux of the current placement."""
        time_step_size = self.time - self.accepted_time
        self.swept_volume[:] = 0.0
        if time_step_size <= 0.0:
            self.mesh_face_flux[:] = np.einsum(
                "ij,ij->i",
                self._face_mesh_velocity(slice(0, self._n_faces)),
                self._geo_data["face_area_vector"],
            )
            return
        # Without rigid motion only the faces of the zone sweep a volume.
        is_placed = _same_pose(self.accepted_pose, self.pose)
        _swept_volumes(
            self.zone.faces if is_placed else np.arange(self._n_faces),
            self.face_nodes,
            self.face_offset,
            self._accepted_points,
            self._mesh_data["vertex_position"],
            self.swept_volume,
        )
        self.mesh_face_flux[:] = self.swept_volume
        if self.uses_bdf2():
            new, _, older = backward_coefficients(
                time_step_size, self._solver.previous_time_step_size
            )
            self.mesh_face_flux *= new
            self.mesh_face_flux -= older * self._previous_swept_volume
        self.mesh_face_flux /= time_step_size

    def _face_mesh_velocity(self, faces: slice) -> np.ndarray:
        """Return the mean velocity in m/s of the vertices of each face."""
        points = self._mesh_data["vertex_position"]
        needed = np.zeros(len(points), dtype=bool)
        needed[self.face_nodes[self.face_offset[faces.start] : self.face_offset[faces.stop]]] = True
        selected = needed[self.zone.points]
        moving = self.zone.points[selected]
        velocity = np.zeros_like(points)
        velocity[moving] = self._weight[selected] * self.deformation.kinematics.velocity(
            self._reference["vertex_position"][moving], self.time
        )
        velocity = velocity @ self.pose.rotation.T + self.mesh_velocity(points)
        return _vertex_means(faces.start, faces.stop, self.face_nodes, self.face_offset, velocity)

    def _wall_motion(self, name: str, faces: slice) -> tuple[np.ndarray, np.ndarray]:
        """Return the velocity in m/s and the flux in m^3/s of the faces of a wall.

        The normal velocity follows from the mesh flux, so no fluid crosses the wall.
        """
        flux, area = self.mesh_face_flux[faces], self._geo_data["face_area"][faces]
        normal = self._geo_data["face_area_vector"][faces] / area[:, np.newaxis]
        relative = self._wall_velocity[name] @ self.pose.rotation.T
        velocity = self._face_mesh_velocity(faces) + relative
        correction = flux / area - np.einsum("ij,ij->i", velocity, normal)
        return velocity + correction[:, np.newaxis] * normal, flux

    def move_to(self, time: float, pose: RigidPose | None = None) -> np.ndarray:
        """Place the mesh at ``time`` and return the face area vectors before the move.

        Collective in a partitioned run.
        """
        previous_surface = super().move_to(time, pose)
        self._geo_data[CELL_VOLUME_OLD] = self._volume_old
        self._geo_data[CELL_VOLUME_OLDER] = (
            self._volume_older if self.uses_bdf2() else self._volume_old
        )
        return previous_surface

    def accept(self, time: float) -> None:
        """Accept the current placement and shift the volumes by one time level."""
        previous_time = self.accepted_time
        super().accept(time)
        if self.accepted_time > previous_time:
            self._volume_older = self._volume_old
            self._volume_old = np.array(self._geo_data["cell_volume"])
            self._previous_swept_volume = np.array(self.swept_volume)
            self._accepted_points = np.array(self._mesh_data["vertex_position"])
        self.swept_volume[:] = 0.0

    # Restart
    def state_arrays(self) -> dict[str, np.ndarray]:
        """Return the arrays a backup needs beside the pose: the volumes one step back."""
        return {
            **super().state_arrays(),
            "deformation_swept_volume_previous": np.array(self._previous_swept_volume),
            "deformation_cell_volume_older": np.array(self._volume_older),
        }

    def restore(
        self,
        time: float,
        rotation: np.ndarray,
        translation: np.ndarray,
        state: dict[str, np.ndarray] | None = None,
    ) -> None:
        """Place the mesh at the accepted time of a backup, with its volumes one step back."""
        super().restore(time, rotation, translation, state)
        self._accepted_points = np.array(self._mesh_data["vertex_position"])
        self._volume_old = self._volume_older = np.array(self._geo_data["cell_volume"])
        self._previous_swept_volume = np.zeros(self._n_faces)
        if state:
            self._volume_older = np.array(state["deformation_cell_volume_older"])
            self._previous_swept_volume = np.array(state["deformation_swept_volume_previous"])
        self._geo_data[CELL_VOLUME_OLD] = self._volume_old
        self._geo_data[CELL_VOLUME_OLDER] = self._volume_older

    # Walls and solid, in the axes of the placed mesh
    def wall_elements(self, time: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the triangles of the deforming walls at ``time``, before the rigid motion.

        Every rank holds the triangles of all ranks.

        Returns
        -------
        centre : numpy.ndarray
            Centres in m, shape ``(n, 3)``.
        area_vector : numpy.ndarray
            Area vectors in m^2 that point out of the fluid.
        velocity : numpy.ndarray
            Velocities in m/s of the centres.
        """
        reference, kinematics = self._wall_points, self.deformation.kinematics
        corners = self._wall_corners.reshape(-1, 3)
        points = (reference + kinematics.displacement(reference, time))[corners]
        velocity = kinematics.velocity(reference, time)[corners].mean(axis=1)
        area = 0.5 * np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        return points.mean(axis=1), area, velocity

    def wall_volume_rate(self, time: float) -> float:
        """Return the rate in m^3/s at which the body loses volume at ``time``.

        The normals of the walls point out of the fluid, and a rigid motion
        sweeps no net volume.
        """
        _, area, velocity = self.wall_elements(time)
        return float(np.einsum("ij,ij->", velocity, area))

    def wall_span(self) -> float:
        """Return the extent in m of the deforming walls along z."""
        return float(np.ptp(self.wall_triangles[..., 2]))

    def _undeformed(self, points: np.ndarray, time: float) -> np.ndarray:
        """Solve ``X + d(X, time) = x`` for deformed points by fixed-point steps."""
        reference = points
        for _ in range(4):
            reference = points - self.deformation.kinematics.displacement(reference, time)
        return reference

    def advance_wall_points(self, points: np.ndarray, time: float, later: float) -> np.ndarray:
        """Return where wall points in m of the time ``time`` are at ``later``."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        reference = self._undeformed(points, time)
        displacement = self.deformation.kinematics.displacement
        return points + displacement(reference, later) - displacement(reference, time)

    def solid_velocity(self, points: np.ndarray, time: float) -> np.ndarray:
        """Return the velocity in m/s of points in the deformed solid at ``time``.

        The solid takes the deformation without blending.
        """
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        return self.deformation.kinematics.velocity(self._undeformed(points, time), time)

    def maximum_patch_weight(self, patch: str) -> float:
        """Return the largest weight of the deformation on a patch, collectively.

        It is zero on a patch that stays rigid, as a coupling patch must.
        """
        weight = np.zeros(len(self._reference["vertex_position"]))
        weight[self.zone.points] = self._weight[:, 0]
        largest = 0.0
        for boundary in self._boundaries:
            if boundary["name"] == patch:
                faces, _ = patch_slices(boundary, self._mesh_data)
                nodes = self.face_nodes[
                    self.face_offset[faces.start] : self.face_offset[faces.stop]
                ]
                largest = float(np.max(weight[nodes], initial=0.0))
        return self._parallel.global_max(largest)
