"""Arbitrary Lagrangian–Eulerian (ALE) motion of a deforming finite-volume mesh.

The mesh takes the rigid motion of :class:`~.rigid.RigidMeshMotion` and, on
top of it, the deformation of :class:`~.mesh_motion.MeshDeformation`: every
point ``X`` of the placed mesh moves to ``pose(X + w(X) d(X, t))``, with the
deformation ``d`` of the wall patches blended to zero away from them.

Cells change shape and volume, so the geometry is recomputed from the moved
points at every placement and the discrete geometric (space) conservation law
is imposed exactly:

* The cell volume is the volume of the polyhedron bounded by the fan
  triangles of its faces (each face split about the mean of its points), so
  that it changes exactly by the volume its faces sweep.
* A face sweeps, between two placements whose points move on straight lines,
  the volume ``d_c . (S_0 + 4 S_1/2 + S_1) / 6`` of each fan triangle, with
  ``d_c`` the mean displacement of its corners and ``S`` its area vector at
  the start, the middle and the end of the motion. Summed over the faces of a
  cell it equals the change of the cell volume to round-off.
* The mesh face flux combines the swept volumes with the coefficients of the
  time scheme: ``phi_mesh = dV_f / dt`` for implicit Euler and
  ``(a0 dV_f^n - a2 dV_f^(n-1)) / dt`` for BDF2, so that
  ``sum_f phi_mesh = (a0 V^(n+1) - a1 V^n + a2 V^(n-1)) / dt`` in every cell,
  which is the volume change the momentum time term sees. A uniform flow
  then stays uniform on any deforming mesh.

Wall patches move with the mean velocity of their points; the normal
component of that velocity is corrected so that the wall flux equals the
swept mesh flux, as OpenFOAM's ``movingWallVelocity`` does, and no fluid
crosses a wall.

A partitioned run recomputes the geometry of its owned cells and takes that
of its halo cells from their owners. Cyclic patches keep their pairing; the
deformation must be periodic across them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

from openonda.core._numba import cacheable_njit as njit
from openonda.core.kinematics import RigidPose

from ..assemble.time_integration import backward_coefficients
from ..mesh.geometry import compute_geometry
from ..mesh.topology import build_cell_face_csr, pack_face_nodes
from .elastic import ElasticMount
from .mesh_motion import MeshMotion
from .rigid import RigidMeshMotion

if TYPE_CHECKING:
    from ..core.solver import FVMSolver

# Geometry arrays recomputed from the points and written in place.
_RECOMPUTED = (
    "face_centre",
    "face_area_vector",
    "face_area",
    "cell_centre",
    "cell_volume",
    "face_interpolation_weight",
    "cell_connection_vector",
    "wall_distance",
)
_LSQ_KEYS = (
    "least_squares_neighbour_field_index",
    "least_squares_owner_cell",
    "least_squares_neighbour_weighted_displacement",
    "least_squares_normal_matrix_inverse",
    "least_squares_gradient_operator",
    "lsq_condition",
    "lsq_rank",
    "lsq_solver_method",
)
_BOUNDARY_STENCIL_CACHES = ("_boundary_owner_lsq_with_ghosts", "_boundary_owner_lsq_real")
MINIMUM_VOLUME_RATIO = 0.1
"""Smallest volume a cell may deform to, as a fraction of its initial volume."""
CELL_VOLUME_OLD = "_cell_volume_old"
"""``geo_data`` key of the cell volumes at the last accepted time, ``V^n``."""
CELL_VOLUME_OLDER = "_cell_volume_older"
"""``geo_data`` key of the cell volumes one accepted step earlier, ``V^(n-1)``."""


@njit(cache=True, fastmath=False)
def _swept_volumes(faces, counts, old_points, new_points, swept):
    """Volume swept by each face as its points move on straight lines, in m³.

    Positive along the face area vector, out of the owner cell.
    """
    for face in range(faces.shape[0]):
        count = counts[face]
        old_mean = np.zeros(3)
        new_mean = np.zeros(3)
        for k in range(count):
            for axis in range(3):
                old_mean[axis] += old_points[faces[face, k], axis]
                new_mean[axis] += new_points[faces[face, k], axis]
        for axis in range(3):
            old_mean[axis] /= count
            new_mean[axis] /= count
        total = 0.0
        for k in range(count):
            first = faces[face, k]
            second = faces[face, (k + 1) % count]
            # Corner positions relative to the face mean, at start, middle and end.
            a0 = np.empty(3)
            b0 = np.empty(3)
            a1 = np.empty(3)
            b1 = np.empty(3)
            displacement = np.empty(3)
            for axis in range(3):
                a0[axis] = old_points[first, axis] - old_mean[axis]
                b0[axis] = old_points[second, axis] - old_mean[axis]
                a1[axis] = new_points[first, axis] - new_mean[axis]
                b1[axis] = new_points[second, axis] - new_mean[axis]
                displacement[axis] = (
                    (new_mean[axis] - old_mean[axis])
                    + (new_points[first, axis] - old_points[first, axis])
                    + (new_points[second, axis] - old_points[second, axis])
                ) / 3.0
            am = 0.5 * (a0 + a1)
            bm = 0.5 * (b0 + b1)
            s0 = np.cross(a0, b0)
            sm = np.cross(am, bm)
            s1 = np.cross(a1, b1)
            # Each cross product is twice the triangle area vector.
            area = (s0 + 4.0 * sm + s1) / 12.0
            total += (
                displacement[0] * area[0] + displacement[1] * area[1] + displacement[2] * area[2]
            )
        swept[face] = total


@njit(cache=True, fastmath=False)
def _face_means(faces, counts, points, means):
    """Mean of the points of each face, the fan centre of its triangles, in m."""
    for face in range(faces.shape[0]):
        count = counts[face]
        for axis in range(3):
            value = 0.0
            for k in range(count):
                value += points[faces[face, k], axis]
            means[face, axis] = value / count


def exact_cell_volumes(
    face_mean: np.ndarray,
    face_area_vector: np.ndarray,
    cell_centre: np.ndarray,
    owners: np.ndarray,
    neighbours: np.ndarray,
    n_cells: int,
    n_interior: int,
) -> np.ndarray:
    """Volume of each cell bounded by the fan triangles of its faces, in m³.

    Each fan triangle ``(m, p_i, p_i+1)`` of a face has its area vector normal
    to ``p_i - m`` and ``p_i+1 - m``, so ``S_t . (c_t - m) = 0`` and the
    divergence theorem reduces to ``V = sum_f +-S_f . (m_f - x_P) / 3`` with the
    face mean ``m_f`` in place of the area-weighted face centre. This equals
    the cell volume of :func:`~openonda.fvm.mesh.geometry.compute_geometry` for
    planar faces.
    """
    contribution_owner = np.einsum(
        "ij,ij->i", face_area_vector, face_mean - cell_centre[owners[: len(face_mean)]]
    )
    volume = np.bincount(owners, weights=contribution_owner, minlength=n_cells)
    interior_neighbours = neighbours[:n_interior]
    contribution_neighbour = np.einsum(
        "ij,ij->i",
        face_area_vector[:n_interior],
        face_mean[:n_interior] - cell_centre[interior_neighbours],
    )
    volume -= np.bincount(interior_neighbours, weights=contribution_neighbour, minlength=n_cells)
    return volume / 3.0


def _secondary_geometry(
    geometry: dict[str, np.ndarray],
    owners: np.ndarray,
    neighbours: np.ndarray,
    n_interior: int,
    n_faces: int,
) -> None:
    """Recompute the face quantities that use cell centres, as compute_geometry does."""
    face_centre = geometry["face_centre"]
    cell_centre = geometry["cell_centre"]
    normals = geometry["face_area_vector"] / geometry["face_area"][:, np.newaxis]
    own = owners[:n_interior]
    nei = neighbours[:n_interior]
    owner_normal = np.einsum(
        "ij,ij->i", face_centre[:n_interior] - cell_centre[own], normals[:n_interior]
    )
    neighbour_normal = np.einsum(
        "ij,ij->i", face_centre[:n_interior] - cell_centre[nei], normals[:n_interior]
    )
    denominator = owner_normal - neighbour_normal
    weights = np.full(n_interior, 0.5)
    np.divide(owner_normal, denominator, out=weights, where=np.abs(denominator) >= 1e-20)
    geometry["face_interpolation_weight"][:n_interior] = weights
    geometry["cell_connection_vector"][:n_interior] = cell_centre[nei] - cell_centre[own]
    vector = face_centre[n_interior:n_faces] - cell_centre[owners[n_interior:n_faces]]
    geometry["cell_connection_vector"][n_interior:n_faces] = vector
    geometry["face_interpolation_weight"][n_interior:n_faces] = 1.0
    geometry["wall_distance"][n_interior:n_faces] = np.einsum(
        "ij,ij->i", vector, normals[n_interior:n_faces]
    )


def _cyclic_geometry(
    geometry: dict[str, np.ndarray],
    mesh_data: dict,
    faces: np.ndarray,
    paired_faces: np.ndarray,
    translation: np.ndarray,
    *,
    time: float,
) -> None:
    """Redo the cyclic face quantities that compute_geometry writes as boundary faces.

    As :func:`~openonda.fvm.mesh.coupled.configure_cyclic_boundaries`, with the
    pairing and translation of the undeformed mesh, which the deformation must
    keep.
    """
    face_centre = geometry["face_centre"]
    centres = geometry["cell_centre"]
    mismatch = np.linalg.norm(face_centre[paired_faces] + translation - face_centre[faces], axis=1)
    scale = max(float(np.max(np.linalg.norm(translation, axis=1))), 1.0)
    if np.any(mismatch > 1.0e-8 * scale):
        raise RuntimeError(
            f"The mesh deformation at t = {time:.6g} s moves paired cyclic faces apart by "
            f"{float(np.max(mismatch)):.3g} m; it must be periodic across cyclic patches"
        )
    owners = np.asarray(mesh_data["owners"])
    paired_cells = owners[paired_faces]
    vectors = centres[paired_cells] + translation - centres[owners[faces]]
    geometry["cell_connection_vector"][faces] = vectors
    normal = geometry["face_area_vector"][faces] / geometry["face_area"][faces, np.newaxis]
    owner_distance = np.einsum("ij,ij->i", face_centre[faces] - centres[owners[faces]], normal)
    geometry["face_interpolation_weight"][faces] = owner_distance / np.einsum(
        "ij,ij->i", vectors, normal
    )


class DeformingMeshMotion(RigidMeshMotion):
    """Move a solver mesh rigidly and deform its walls and the cells around them.

    Parameters
    ----------
    motion : MeshMotion
        Placement, rigid kinematics and :class:`~.mesh_motion.MeshDeformation`.
    solver : FVMSolver
        Solver whose ``mesh_data``/``geo_data`` arrays are updated in place.

    Attributes
    ----------
    swept_volume : ndarray, shape (n_faces,)
        Volume in m³ each face swept from the accepted placement to the
        current one.
    carries_absolute_flux : bool
        Tells the solver to carry the absolute face flux onto the moved faces
        as the first guess of a step; a carried relative flux would not be
        divergence free once the cell volumes change.
    """

    carries_absolute_flux = True

    def __init__(self, motion: MeshMotion, solver: FVMSolver) -> None:
        if motion.deformation is None:
            raise ValueError("DeformingMeshMotion needs a MeshMotion with a deformation")
        if isinstance(motion.kinematics, ElasticMount):
            raise ValueError("A deforming mesh cannot be elastically mounted yet")
        self._ready = False
        self._solver = solver
        self.deformation = motion.deformation
        super().__init__(motion, solver)

        mesh_data = self._mesh_data
        geo_data = self._geo_data
        self._n_faces = int(mesh_data["n_faces"])
        if "cell_face_indices" not in mesh_data or "cell_face_offset" not in mesh_data:
            indices, offsets = build_cell_face_csr(
                mesh_data["owners"], mesh_data["neighbours"], self._n_cells, self._n_faces
            )
            mesh_data["cell_face_indices"] = indices
            mesh_data["cell_face_offset"] = offsets
        faces = mesh_data["faces"]
        if isinstance(faces, np.ndarray) and faces.ndim == 2:
            self._faces = np.ascontiguousarray(faces, dtype=np.int64)
            self._counts = np.full(len(faces), faces.shape[1], dtype=np.int64)
        else:
            nodes, offsets = pack_face_nodes(faces)
            lengths = np.diff(offsets)
            self._faces = np.zeros((len(lengths), int(lengths.max())), dtype=np.int64)
            rows = np.repeat(np.arange(len(lengths)), lengths)
            columns = np.arange(len(nodes)) - np.repeat(offsets[:-1], lengths)
            self._faces[rows, columns] = nodes
            self._counts = lengths.astype(np.int64)

        # Blending weight of every point from its distance to the deforming walls.
        patches = {boundary["name"]: boundary for boundary in self._boundaries}
        known = mesh_data.get("global_boundary_names", tuple(patches))
        missing = [name for name in self.deformation.patches if name not in known]
        if missing:
            raise ValueError(f"MeshDeformation names unknown patches {missing}")
        # A partition holds only the patches with faces on it.
        wall_faces = [np.zeros(0, dtype=np.int64)]
        for name in self.deformation.patches:
            boundary = patches.get(name)
            if boundary is None:
                continue
            start = int(boundary["start_face"])
            wall_faces.append(np.arange(start, start + int(boundary["n_faces"])))
        wall_faces = np.concatenate(wall_faces)
        wall_points = np.unique(
            np.concatenate(
                [np.zeros(0, dtype=np.int64)]
                + [self._faces[face, : self._counts[face]] for face in wall_faces]
            )
        )
        reference = self._reference["vertex_position"]
        wall_reference = reference[wall_points]
        parallel = solver.parallel
        if parallel.is_partitioned:
            # Every rank weighs its points by the walls of all ranks.
            wall_reference = np.concatenate(parallel.comm.allgather(wall_reference))
        if not len(wall_reference):
            raise ValueError(f"MeshDeformation patches {self.deformation.patches} have no faces")
        # The deforming walls as fan triangles in body coordinates, on every
        # rank: their velocity flux is the rate of change of the body volume.
        triangles = [np.zeros((0, 3), dtype=np.int64)]
        for face in wall_faces:
            nodes = self._faces[face, : self._counts[face]]
            triangles.append(
                np.column_stack((np.full(len(nodes) - 2, nodes[0]), nodes[1:-1], nodes[2:]))
            )
        wall_triangles = reference[np.concatenate(triangles)]
        if parallel.is_partitioned:
            wall_triangles = np.concatenate(parallel.comm.allgather(wall_triangles))
        self._wall_triangles = wall_triangles.reshape(-1, 3, 3)
        tree = cKDTree(wall_reference)
        distance, _ = tree.query(reference, distance_upper_bound=self.deformation.outer_distance)
        weight = self.deformation.weight(np.where(np.isfinite(distance), distance, np.inf))
        self._moving_points = np.flatnonzero(weight > 0.0)
        self._weight = weight[self._moving_points]
        self._visualization_moving = None
        if "visualization_vertex_position" in self._reference:
            visual = self._reference["visualization_vertex_position"]
            distance, _ = tree.query(visual, distance_upper_bound=self.deformation.outer_distance)
            visual_weight = self.deformation.weight(
                np.where(np.isfinite(distance), distance, np.inf)
            )
            moving = np.flatnonzero(visual_weight > 0.0)
            self._visualization_moving = (moving, visual_weight[moving])

        self._lsq = "least_squares_normal_matrix_inverse" in geo_data
        # Cyclic pairs keep their pairing and translation; the deformation must
        # move the paired faces alike.
        paired = np.asarray(mesh_data["boundary_neighbour_cell"])
        coupled = np.flatnonzero(paired >= 0)
        self._cyclic = (
            None
            if not len(coupled)
            else (
                coupled,
                np.asarray(mesh_data["boundary_pair_face"])[coupled],
                np.array(geo_data["boundary_translation"][coupled]),
            )
        )
        self.swept_volume = np.zeros(self._n_faces)
        self._swept_volume_previous = np.zeros(self._n_faces)
        self._face_mean = np.empty((self._n_faces, 3))
        self._ready = True
        # A run that starts later than the deformation's zero time starts deformed.
        self._accepted_points = self.points_at(self.time, self.pose)
        self._recompute_geometry(self._accepted_points)
        self._volume_old = np.array(geo_data["cell_volume"])
        self._volume_older = np.array(geo_data["cell_volume"])
        self._reference_volume = np.array(geo_data["cell_volume"])
        geo_data[CELL_VOLUME_OLD] = self._volume_old
        geo_data[CELL_VOLUME_OLDER] = self._volume_older
        self._update_mesh_flux()

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------
    def deformed_reference(self, time: float) -> np.ndarray:
        """Return the placed mesh points deformed to ``time``, before the rigid pose."""
        points = np.array(self._reference["vertex_position"])
        moving = self._moving_points
        if len(moving):
            points[moving] += self._weight[
                :, np.newaxis
            ] * self.deformation.kinematics.displacement(points[moving], time)
        return points

    def points_at(self, time: float, pose: RigidPose) -> np.ndarray:
        """Return the mesh points at ``time`` for the rigid ``pose`` in m."""
        return pose.apply(self.deformed_reference(time))

    def wall_volume_rate(self, time: float) -> float:
        """Velocity flux through the deforming walls at ``time``, in m³/s.

        The wall normals point out of the fluid, so this is minus the rate of
        change of the body volume; the closed outer boundary of an
        incompressible flow carries the same net outflow with the opposite
        sign. The rigid motion sweeps no net volume. Every rank holds all
        wall triangles; the call is local.
        """
        corners = self._wall_triangles.reshape(-1, 3)
        if not len(corners):
            return 0.0
        kinematics = self.deformation.kinematics
        points = (corners + kinematics.displacement(corners, time)).reshape(-1, 3, 3)
        velocity = kinematics.velocity(corners, time).reshape(-1, 3, 3)
        area = 0.5 * np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        return float(np.einsum("ij,ij->", velocity.mean(axis=1), area))

    def solid_vorticity(self, time: float) -> np.ndarray:
        """Integral of the curl of the deformation velocity over the solid, body axes, m³/s.

        It is the surface integral of ``n x v`` over the deforming walls, with
        ``n`` out of the solid; the walls of a body that spans cyclic or slip
        planes give the vorticity of that span.
        """
        corners = self._wall_triangles.reshape(-1, 3)
        if not len(corners):
            return np.zeros(3)
        kinematics = self.deformation.kinematics
        points = (corners + kinematics.displacement(corners, time)).reshape(-1, 3, 3)
        velocity = kinematics.velocity(corners, time).reshape(-1, 3, 3)
        area = 0.5 * np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        # The face area vectors point out of the fluid, into the solid.
        return -np.cross(area, velocity.mean(axis=1)).sum(axis=0)

    def wall_span(self) -> float:
        """Extent of the deforming walls along z in m."""
        corners = self._wall_triangles.reshape(-1, 3)
        return float(np.ptp(corners[:, 2])) if len(corners) else 0.0

    def wall_centroid(self, time: float) -> np.ndarray:
        """Area-weighted centre of the deformed deforming walls in body coordinates, m."""
        corners = self._wall_triangles.reshape(-1, 3)
        points = (corners + self.deformation.kinematics.displacement(corners, time)).reshape(
            -1, 3, 3
        )
        area = 0.5 * np.linalg.norm(
            np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1
        )
        return (points.mean(axis=1) * area[:, np.newaxis]).sum(axis=0) / max(
            float(area.sum()), np.finfo(float).tiny
        )

    def _undeformed(self, points: np.ndarray, time: float) -> np.ndarray:
        """Undeformed body coordinates of solid or wall points deformed to ``time``."""
        kinematics = self.deformation.kinematics
        reference = points.copy()
        for _ in range(4):
            reference = points - kinematics.displacement(reference, time)
        return reference

    def advance_wall_points(self, points: np.ndarray, time: float, later: float) -> np.ndarray:
        """Move deforming-wall points in body coordinates from ``time`` to ``later``, m."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        kinematics = self.deformation.kinematics
        reference = self._undeformed(points, time)
        return (
            points
            + kinematics.displacement(reference, later)
            - kinematics.displacement(reference, time)
        )

    def solid_velocity(self, points: np.ndarray, time: float) -> np.ndarray:
        """Deformation velocity, in body axes and m/s, of body points inside the deformed solid.

        The solid moves with the deformation itself, unblended. ``points``
        are deformed body coordinates, shape ``(n, 3)``; their undeformed
        positions follow from a few fixed-point steps ``X = x - d(X, t)``.
        """
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        return self.deformation.kinematics.velocity(self._undeformed(points, time), time)

    def maximum_patch_weight(self, patch: str) -> float:
        """Largest blending weight of the points of ``patch`` over all ranks (collective).

        A coupling patch must stay rigid: its weight must be zero.
        """
        weight = np.zeros(len(self._reference["vertex_position"]))
        weight[self._moving_points] = self._weight
        largest = 0.0
        for boundary in self._boundaries:
            if boundary["name"] != patch:
                continue
            start = int(boundary["start_face"])
            for face in range(start, start + int(boundary["n_faces"])):
                nodes = self._faces[face, : self._counts[face]]
                largest = max(largest, float(weight[nodes].max(initial=0.0)))
        parallel = self._solver.parallel
        if parallel.is_partitioned:
            largest = max(parallel.comm.allgather(largest))
        return largest

    def _point_deformation_velocity(self, time: float) -> np.ndarray:
        """Deformation velocity of every point in body axes, before the rotation, in m/s."""
        velocity = np.zeros_like(self._reference["vertex_position"])
        moving = self._moving_points
        if len(moving):
            velocity[moving] = self._weight[:, np.newaxis] * self.deformation.kinematics.velocity(
                self._reference["vertex_position"][moving], time
            )
        return velocity

    def _write_geometry(self, pose: RigidPose) -> None:
        if not self._ready:
            super()._write_geometry(pose)
            return
        self._recompute_geometry(self.points_at(self.time, pose))

    def _recompute_geometry(self, points: np.ndarray) -> None:
        """Write the geometry of the mesh with ``points`` into the solver arrays."""
        mesh_data = self._mesh_data
        geo_data = self._geo_data
        mesh_data["vertex_position"][...] = points
        if self._visualization_moving is not None:
            visual = np.array(self._reference["visualization_vertex_position"])
            moving, weight = self._visualization_moving
            visual[moving] += weight[:, np.newaxis] * self.deformation.kinematics.displacement(
                visual[moving], self.time
            )
            mesh_data["_visualization_mesh"]["vertex_position"][...] = self.pose.apply(visual)
        geometry = compute_geometry(
            points,
            mesh_data["faces"],
            mesh_data["owners"],
            mesh_data["neighbours"],
            self._n_cells,
            self._n_faces,
            self._n_interior,
            (mesh_data["cell_face_indices"], mesh_data["cell_face_offset"]),
        )
        _face_means(self._faces, self._counts, points, self._face_mean)
        geometry["cell_volume"] = exact_cell_volumes(
            self._face_mean,
            geometry["face_area_vector"],
            geometry["cell_centre"],
            np.asarray(mesh_data["owners"]),
            np.asarray(mesh_data["neighbours"]),
            self._n_cells,
            self._n_interior,
        )
        if self._parallel.is_partitioned:
            # Halo cells lack some of their faces locally: take their centres
            # and volumes from the owning ranks, then redo the face quantities
            # that use them.
            for key in ("cell_centre", "cell_volume"):
                values = np.ascontiguousarray(geometry[key])
                self._parallel.exchange_halo(values)
                geometry[key] = values
            _secondary_geometry(
                geometry,
                np.asarray(mesh_data["owners"]),
                np.asarray(mesh_data["neighbours"]),
                self._n_interior,
                self._n_faces,
            )
        if self._cyclic is not None:
            _cyclic_geometry(geometry, mesh_data, *self._cyclic, time=self.time)
        for key in _RECOMPUTED:
            geo_data[key][...] = geometry[key]
        if self._lsq:
            from ..fields.gradients import compute_lsq_geometry

            lsq = compute_lsq_geometry(mesh_data, geo_data)
            for key in _LSQ_KEYS:
                if key in lsq:
                    current = geo_data.get(key)
                    if isinstance(current, np.ndarray) and current.shape == np.shape(lsq[key]):
                        current[...] = lsq[key]
                    else:
                        geo_data[key] = lsq[key]
        for key in _BOUNDARY_STENCIL_CACHES:
            geo_data.pop(key, None)
        self._written_rotation = None
        solver = self._solver
        solver._geometry = None
        turbulence = getattr(solver, "turbulence", None)
        if turbulence is not None and hasattr(turbulence, "filter_width"):
            from ..turbulence.smagorinsky import _filter_width

            turbulence.filter_width = _filter_width(mesh_data, geo_data)
        self._check_quality()

    def _check_quality(self) -> None:
        """Stop before a deformation folds a cell or a wall pyramid; collective."""
        geo_data = self._geo_data
        parallel = self._parallel
        n_owned = parallel.n_owned if parallel.is_partitioned else self._n_cells
        volume = geo_data["cell_volume"][:n_owned]
        reference = getattr(self, "_reference_volume", None)
        n_interior = self._n_interior
        orientation = np.einsum(
            "ij,ij->i",
            geo_data["cell_connection_vector"][:n_interior],
            geo_data["face_area_vector"][:n_interior],
        )
        counts = [
            parallel.global_sum(float(np.sum(volume <= 0.0))),
            parallel.global_sum(float(np.sum(orientation <= 0.0))),
            parallel.global_sum(float(np.sum(geo_data["wall_distance"][n_interior:] <= 0.0))),
        ]
        smallest_ratio = parallel.global_min(
            float(np.min(volume / reference[:n_owned], initial=np.inf))
            if reference is not None
            else np.inf
        )
        problems = []
        if counts[0]:
            problems.append(f"{int(counts[0])} cells with non-positive volume")
        if smallest_ratio < MINIMUM_VOLUME_RATIO:
            problems.append(f"cells compressed to {smallest_ratio:.3g} of their volume")
        if counts[1]:
            problems.append(f"{int(counts[1])} inverted interior faces")
        if counts[2]:
            problems.append(f"{int(counts[2])} boundary faces whose owner centre crossed the face")
        if problems:
            raise RuntimeError(
                f"The mesh deformation at t = {self.time:.6g} s breaks the mesh: "
                + "; ".join(problems)
                + ". Reduce the deformation or widen MeshDeformation.blend_distance."
            )

    def _time_scheme(self) -> tuple[bool, float]:
        """Return whether the next step uses BDF2, and the earlier accepted step size."""
        solver = self._solver
        configuration = getattr(solver, "_configuration", None)
        scheme = None if configuration is None else configuration.numerics.schemes.time_scheme
        bdf2 = scheme == "backward" and int(getattr(solver, "_n_committed_time_steps", 0)) >= 1
        return bdf2, float(getattr(solver, "_previous_time_step_size", 0.0))

    def _update_mesh_flux(self) -> None:
        if not self._ready:
            super()._update_mesh_flux()
            return
        time_step_size = self.time - self.accepted_time
        if time_step_size <= 0.0:
            # At the accepted placement: the instantaneous normal mesh velocity.
            self.swept_volume[:] = 0.0
            face_velocity = self._face_mesh_velocity()
            self.mesh_face_flux[:] = np.einsum(
                "ij,ij->i", face_velocity, self._geo_data["face_area_vector"]
            )
            return
        _swept_volumes(
            self._faces,
            self._counts,
            self._accepted_points,
            self._mesh_data["vertex_position"],
            self.swept_volume,
        )
        bdf2, previous_step = self._time_scheme()
        if bdf2:
            coefficient_new, _, coefficient_older = backward_coefficients(
                time_step_size, previous_step
            )
            self.mesh_face_flux[:] = (
                coefficient_new * self.swept_volume
                - coefficient_older * self._swept_volume_previous
            ) / time_step_size
        else:
            self.mesh_face_flux[:] = self.swept_volume / time_step_size

    def _face_mesh_velocity(self) -> np.ndarray:
        """Mesh velocity of every face, the mean velocity of its points, in m/s."""
        rotation = self.pose.rotation
        point_velocity = self._point_deformation_velocity(self.time) @ rotation.T
        point_velocity += self.mesh_velocity(self._mesh_data["vertex_position"])
        faces, counts = self._faces, self._counts
        total = np.zeros((self._n_faces, 3))
        for k in range(faces.shape[1]):
            present = counts > k
            total[present] += point_velocity[faces[present, k]]
        return total / counts[:, np.newaxis]

    def move_to(self, time: float, pose: RigidPose | None = None) -> np.ndarray:
        """Place the mesh at ``time`` and return the previous face area vectors."""
        previous_surface = super().move_to(time, pose)
        geo_data = self._geo_data
        bdf2, _ = self._time_scheme()
        geo_data[CELL_VOLUME_OLD] = self._volume_old
        geo_data[CELL_VOLUME_OLDER] = self._volume_older if bdf2 else self._volume_old
        return previous_surface

    def accept(self, time: float, solver: FVMSolver | None = None) -> None:
        """Commit the current placement and roll the volume and swept-volume history."""
        previous_time = self.accepted_time
        super().accept(time, solver)
        if self.accepted_time > previous_time:
            self._volume_older = self._volume_old
            self._volume_old = np.array(self._geo_data["cell_volume"])
            self._swept_volume_previous = np.array(self.swept_volume)
            self._accepted_points = np.array(self._mesh_data["vertex_position"])
        self.swept_volume[:] = 0.0

    def state_arrays(self) -> dict[str, np.ndarray]:
        """History a restart needs: the swept volumes and cell volumes one step back."""
        state = super().state_arrays()
        state["deformation_swept_volume_previous"] = np.array(self._swept_volume_previous)
        state["deformation_cell_volume_older"] = np.array(self._volume_older)
        return state

    def restore(
        self,
        time: float,
        rotation: np.ndarray,
        translation: np.ndarray,
        state: dict[str, np.ndarray] | None = None,
    ) -> None:
        """Place the mesh at a restarted accepted time with its volume history."""
        self.accepted_time = float(time)
        self.accepted_pose = RigidPose(
            np.array(rotation, dtype=np.float64), np.array(translation, dtype=np.float64)
        )
        self.pose = self.accepted_pose
        self.time = self.accepted_time
        points = self.points_at(self.time, self.pose)
        self._recompute_geometry(points)
        self._accepted_points = np.array(points)
        self._volume_old = np.array(self._geo_data["cell_volume"])
        if state is not None and "deformation_cell_volume_older" in state:
            self._volume_older = np.array(state["deformation_cell_volume_older"])
            self._swept_volume_previous = np.array(state["deformation_swept_volume_previous"])
        else:
            self._volume_older = np.array(self._volume_old)
            self._swept_volume_previous = np.zeros(self._n_faces)
        self._update_mesh_flux()
        self._geo_data[CELL_VOLUME_OLD] = self._volume_old
        self._geo_data[CELL_VOLUME_OLDER] = self._volume_older
        self._check_empty_patches()

    # ------------------------------------------------------------------
    # Boundaries
    # ------------------------------------------------------------------
    def update_boundaries(self, solver: FVMSolver) -> None:
        """Impose the mesh motion on walls and slip planes, walls with the swept flux.

        Each wall face takes the mean velocity of its points plus its configured
        velocity relative to the mesh; the normal component is then set so that
        the wall flux equals the mesh flux.
        """
        super().update_boundaries(solver)
        if not self._wall_velocity:
            return
        surface = self._geo_data["face_area_vector"]
        area = self._geo_data["face_area"]
        face_velocity = None
        for boundary in self._boundaries:
            name = boundary["name"]
            if name not in self._wall_velocity:
                continue
            start = int(boundary["start_face"])
            count = int(boundary["n_faces"])
            if not count:
                continue
            if face_velocity is None:
                face_velocity = self._face_mesh_velocity()
            faces = slice(start, start + count)
            relative = self._wall_velocity[name] @ self.pose.rotation.T
            wall_velocity = face_velocity[faces] + relative
            normal = surface[faces] / area[faces, np.newaxis]
            normal_speed = self.mesh_face_flux[faces] / area[faces]
            wall_velocity += (normal_speed - np.einsum("ij,ij->i", wall_velocity, normal))[
                :, np.newaxis
            ] * normal
            boundary["velocity_value_field"] = wall_velocity
            ghosts = slice(
                self._n_cells + start - self._n_interior,
                self._n_cells + start - self._n_interior + count,
            )
            solver.velocity[ghosts] = wall_velocity
            solver.volumetric_face_flux[faces] = self.mesh_face_flux[faces]
