"""Arbitrary Lagrangian-Eulerian (ALE) motion of a deforming finite-volume mesh.

The mesh takes the rigid motion of :class:`~.rigid.RigidMeshMotion` and, on
top of it, the deformation of :class:`~.mesh_motion.MeshDeformation`: every
point ``X`` of the placed mesh moves to ``pose(X + w(X) d(X, t))``, with the
deformation ``d`` of the wall patches blended to zero away from them.

Cells change shape and volume, so the geometry of the deforming zone (the
faces with a moving point and the cells they bound) is recomputed from the
moved points at every placement, and the discrete geometric (space)
conservation law is imposed exactly:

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

from dataclasses import dataclass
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


@dataclass(frozen=True)
class DeformingZone:
    """The part of a mesh the deformation changes, as index arrays of the local mesh.

    Attributes
    ----------
    cells : ndarray
        Cells bounded by a face with a moving point.
    cell_faces : ndarray
        Every face of those cells.
    faces : ndarray
        Faces with a moving point.
    points : ndarray
        Points with a non-zero blending weight.
    face_nodes : ndarray, shape (n_faces, m)
        Point indices of every face, padded with zeros.
    face_node_counts : ndarray, shape (n_faces,)
        Number of points of every face.
    reference_volume : ndarray
        Cell volumes in m^3 of the undeformed mesh.
    wall_corners : ndarray, shape (n, 3)
        Corners in m of the deforming wall triangles, in mesh coordinates.
    """

    cells: np.ndarray
    cell_faces: np.ndarray
    faces: np.ndarray
    points: np.ndarray
    face_nodes: np.ndarray
    face_node_counts: np.ndarray
    reference_volume: np.ndarray
    wall_corners: np.ndarray


@njit(cache=True, fastmath=False)
def _swept_volumes(faces, counts, selected, old_points, new_points, swept):
    """Volume swept by the ``selected`` faces as their points move on straight lines, in m^3.

    Positive along the face area vector, out of the owner cell.
    """
    for index in range(selected.shape[0]):
        face = selected[index]
        count = counts[face]
        ox = oy = oz = nx = ny = nz = 0.0
        for k in range(count):
            node = faces[face, k]
            ox += old_points[node, 0]
            oy += old_points[node, 1]
            oz += old_points[node, 2]
            nx += new_points[node, 0]
            ny += new_points[node, 1]
            nz += new_points[node, 2]
        ox /= count
        oy /= count
        oz /= count
        nx /= count
        ny /= count
        nz /= count
        total = 0.0
        for k in range(count):
            first = faces[face, k]
            second = faces[face, (k + 1) % count]
            # Corners relative to the face mean at the start (0) and the end (1).
            a0x = old_points[first, 0] - ox
            a0y = old_points[first, 1] - oy
            a0z = old_points[first, 2] - oz
            b0x = old_points[second, 0] - ox
            b0y = old_points[second, 1] - oy
            b0z = old_points[second, 2] - oz
            a1x = new_points[first, 0] - nx
            a1y = new_points[first, 1] - ny
            a1z = new_points[first, 2] - nz
            b1x = new_points[second, 0] - nx
            b1y = new_points[second, 1] - ny
            b1z = new_points[second, 2] - nz
            amx = 0.5 * (a0x + a1x)
            amy = 0.5 * (a0y + a1y)
            amz = 0.5 * (a0z + a1z)
            bmx = 0.5 * (b0x + b1x)
            bmy = 0.5 * (b0y + b1y)
            bmz = 0.5 * (b0z + b1z)
            # Each cross product is twice the triangle area vector; Simpson's rule in time.
            sx = (a0y * b0z - a0z * b0y) + 4.0 * (amy * bmz - amz * bmy) + (a1y * b1z - a1z * b1y)
            sy = (a0z * b0x - a0x * b0z) + 4.0 * (amz * bmx - amx * bmz) + (a1z * b1x - a1x * b1z)
            sz = (a0x * b0y - a0y * b0x) + 4.0 * (amx * bmy - amy * bmx) + (a1x * b1y - a1y * b1x)
            dx = (
                (nx - ox)
                + (new_points[first, 0] - old_points[first, 0])
                + (new_points[second, 0] - old_points[second, 0])
            ) / 3.0
            dy = (
                (ny - oy)
                + (new_points[first, 1] - old_points[first, 1])
                + (new_points[second, 1] - old_points[second, 1])
            ) / 3.0
            dz = (
                (nz - oz)
                + (new_points[first, 2] - old_points[first, 2])
                + (new_points[second, 2] - old_points[second, 2])
            ) / 3.0
            total += (dx * sx + dy * sy + dz * sz) / 12.0
        swept[face] = total


@njit(cache=True, fastmath=False)
def _zone_face_geometry(faces, counts, selected, points, centre, area_vector, area, mean):
    """Centre, area vector, area and point mean of the ``selected`` faces.

    The fan triangles about the point mean, as compute_geometry builds them.
    """
    for index in range(selected.shape[0]):
        face = selected[index]
        count = counts[face]
        mx = my = mz = 0.0
        for k in range(count):
            node = faces[face, k]
            mx += points[node, 0]
            my += points[node, 1]
            mz += points[node, 2]
        mx /= count
        my /= count
        mz /= count
        cx = cy = cz = 0.0
        sx = sy = sz = 0.0
        total = 0.0
        for k in range(count):
            first = faces[face, k]
            second = faces[face, (k + 1) % count]
            ax = points[first, 0] - mx
            ay = points[first, 1] - my
            az = points[first, 2] - mz
            bx = points[second, 0] - mx
            by = points[second, 1] - my
            bz = points[second, 2] - mz
            tx = 0.5 * (ay * bz - az * by)
            ty = 0.5 * (az * bx - ax * bz)
            tz = 0.5 * (ax * by - ay * bx)
            triangle = np.sqrt(tx * tx + ty * ty + tz * tz)
            cx += (mx + points[first, 0] + points[second, 0]) / 3.0 * triangle
            cy += (my + points[first, 1] + points[second, 1]) / 3.0 * triangle
            cz += (mz + points[first, 2] + points[second, 2]) / 3.0 * triangle
            sx += tx
            sy += ty
            sz += tz
            total += triangle
        safe = 1.0 if total == 0.0 else total
        centre[face, 0] = cx / safe
        centre[face, 1] = cy / safe
        centre[face, 2] = cz / safe
        area_vector[face, 0] = sx
        area_vector[face, 1] = sy
        area_vector[face, 2] = sz
        area[face] = total
        mean[face, 0] = mx
        mean[face, 1] = my
        mean[face, 2] = mz


@njit(cache=True, fastmath=False)
def _zone_cell_geometry(
    selected, face_indices, face_offset, owners, face_centre, area_vector, mean, centre, volume
):
    """Centre and exact fan-triangle volume of the ``selected`` cells.

    The centre is the volume-weighted centre of the face pyramids about the
    mean of the face centres, as compute_geometry takes it; the volume is that
    of :func:`exact_cell_volumes`.
    """
    for index in range(selected.shape[0]):
        cell = selected[index]
        first = face_offset[cell]
        last = face_offset[cell + 1]
        px = py = pz = 0.0
        for entry in range(first, last):
            face = face_indices[entry]
            px += face_centre[face, 0]
            py += face_centre[face, 1]
            pz += face_centre[face, 2]
        n = last - first
        px /= n
        py /= n
        pz /= n
        wx = wy = wz = 0.0
        total = 0.0
        for entry in range(first, last):
            face = face_indices[entry]
            sign = 1.0 if owners[face] == cell else -1.0
            pyramid = (
                sign
                * (
                    area_vector[face, 0] * (face_centre[face, 0] - px)
                    + area_vector[face, 1] * (face_centre[face, 1] - py)
                    + area_vector[face, 2] * (face_centre[face, 2] - pz)
                )
                / 3.0
            )
            wx += (0.75 * face_centre[face, 0] + 0.25 * px) * pyramid
            wy += (0.75 * face_centre[face, 1] + 0.25 * py) * pyramid
            wz += (0.75 * face_centre[face, 2] + 0.25 * pz) * pyramid
            total += pyramid
        safe = 1.0 if total == 0.0 else total
        cx = wx / safe
        cy = wy / safe
        cz = wz / safe
        centre[cell, 0] = cx
        centre[cell, 1] = cy
        centre[cell, 2] = cz
        exact = 0.0
        for entry in range(first, last):
            face = face_indices[entry]
            sign = 1.0 if owners[face] == cell else -1.0
            exact += sign * (
                area_vector[face, 0] * (mean[face, 0] - cx)
                + area_vector[face, 1] * (mean[face, 1] - cy)
                + area_vector[face, 2] * (mean[face, 2] - cz)
            )
        volume[cell] = exact / 3.0


@njit(cache=True, fastmath=False)
def _zone_face_secondary(
    selected,
    owners,
    neighbours,
    n_interior,
    face_centre,
    area_vector,
    area,
    cell_centre,
    weight,
    connection,
    wall_distance,
):
    """Interpolation weight, owner-to-neighbour vector and wall distance of ``selected`` faces."""
    for index in range(selected.shape[0]):
        face = selected[index]
        owner = owners[face]
        nx = area_vector[face, 0] / area[face]
        ny = area_vector[face, 1] / area[face]
        nz = area_vector[face, 2] / area[face]
        ox = face_centre[face, 0] - cell_centre[owner, 0]
        oy = face_centre[face, 1] - cell_centre[owner, 1]
        oz = face_centre[face, 2] - cell_centre[owner, 2]
        if face < n_interior:
            neighbour = neighbours[face]
            owner_normal = ox * nx + oy * ny + oz * nz
            neighbour_normal = (
                (face_centre[face, 0] - cell_centre[neighbour, 0]) * nx
                + (face_centre[face, 1] - cell_centre[neighbour, 1]) * ny
                + (face_centre[face, 2] - cell_centre[neighbour, 2]) * nz
            )
            denominator = owner_normal - neighbour_normal
            weight[face] = 0.5 if abs(denominator) < 1e-20 else owner_normal / denominator
            for axis in range(3):
                connection[face, axis] = cell_centre[neighbour, axis] - cell_centre[owner, axis]
        else:
            weight[face] = 1.0
            connection[face, 0] = ox
            connection[face, 1] = oy
            connection[face, 2] = oz
            wall_distance[face] = ox * nx + oy * ny + oz * nz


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
    """Volume of each cell bounded by the fan triangles of its faces, in m^3.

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
        Volume in m^3 each face swept from the accepted placement to the
        current one.
    carries_absolute_flux : bool
        Tells the solver to carry the absolute face flux onto the moved faces
        as the first guess of a step; a carried relative flux would not be
        divergence free once the cell volumes change.
    """

    carries_absolute_flux = True
    enforce_quality = True
    """Stop the run at a placement that folds a cell; a mesh check sets it to ``False``."""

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
        # The deforming zone: faces with a moving point, the cells they bound and
        # every face of those cells. Elsewhere the geometry keeps its placed values.
        moving = np.zeros(len(reference), dtype=bool)
        moving[self._moving_points] = True
        present = np.arange(self._faces.shape[1])[np.newaxis, :] < self._counts[:, np.newaxis]
        self._zone_faces = np.flatnonzero(np.any(moving[self._faces] & present, axis=1))
        owners = np.asarray(mesh_data["owners"])
        neighbours = np.asarray(mesh_data["neighbours"])
        inner = self._zone_faces[self._zone_faces < self._n_interior]
        self._zone_cells = np.unique(np.concatenate((owners[self._zone_faces], neighbours[inner])))
        face_indices = np.asarray(mesh_data["cell_face_indices"], dtype=np.int64)
        face_offset = np.asarray(mesh_data["cell_face_offset"], dtype=np.int64)
        self._cell_faces = (face_indices, face_offset)
        lengths = face_offset[self._zone_cells + 1] - face_offset[self._zone_cells]
        entries = np.repeat(face_offset[self._zone_cells], lengths) + (
            np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
        )
        self._zone_cell_faces = np.unique(face_indices[entries])
        self._all_faces = np.arange(self._n_faces, dtype=np.int64)
        self._body = None
        self._written_pose = None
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
        self._ready = True
        # No volume to compare with before the first placement.
        self._reference_volume = None
        # A run that starts later than the deformation's zero time starts deformed.
        self._accepted_points = self._recompute_geometry(self.pose)
        self._volume_old = np.array(geo_data["cell_volume"])
        self._volume_older = np.array(geo_data["cell_volume"])
        self._reference_volume = np.array(geo_data["cell_volume"])
        geo_data[CELL_VOLUME_OLD] = self._volume_old
        geo_data[CELL_VOLUME_OLDER] = self._volume_older
        self._update_mesh_flux()

    # Geometry
    def zone(self) -> DeformingZone:
        """Return the cells, faces and points the deformation changes."""
        return DeformingZone(
            cells=self._zone_cells,
            cell_faces=self._zone_cell_faces,
            faces=self._zone_faces,
            points=self._moving_points,
            face_nodes=self._faces,
            face_node_counts=self._counts,
            reference_volume=self._reference_volume,
            wall_corners=self._wall_triangles.reshape(-1, 3),
        )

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

    def wall_elements(self, time: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Centres, area vectors and velocities of the deforming-wall triangles at ``time``.

        Body coordinates and axes, before the rigid pose: centres in m, area
        vectors in m^2 pointing out of the fluid into the solid, velocities in
        m/s at the centres. Every rank holds all wall triangles; the call is
        local.
        """
        corners = self._wall_triangles.reshape(-1, 3)
        kinematics = self.deformation.kinematics
        points = (corners + kinematics.displacement(corners, time)).reshape(-1, 3, 3)
        velocity = kinematics.velocity(corners, time).reshape(-1, 3, 3).mean(axis=1)
        area = 0.5 * np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        return points.mean(axis=1), area, velocity

    def wall_volume_rate(self, time: float) -> float:
        """Velocity flux through the deforming walls at ``time``, in m^3/s.

        The wall normals point out of the fluid, so this is minus the rate of
        change of the body volume; the closed outer boundary of an
        incompressible flow carries the same net outflow with the opposite
        sign. The rigid motion sweeps no net volume.
        """
        _, area, velocity = self.wall_elements(time)
        return float(np.einsum("ij,ij->", velocity, area))

    def wall_span(self) -> float:
        """Extent of the deforming walls along z in m."""
        corners = self._wall_triangles.reshape(-1, 3)
        return float(np.ptp(corners[:, 2])) if len(corners) else 0.0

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
        self._recompute_geometry(pose)

    def _body_geometry(self, points: np.ndarray) -> dict[str, np.ndarray]:
        """Geometry of the deformed mesh before the rigid pose, from its ``points``.

        The first call computes every cell; later calls only the deforming zone.
        """
        mesh_data = self._mesh_data
        owners = np.asarray(mesh_data["owners"])
        neighbours = np.asarray(mesh_data["neighbours"])
        if self._body is None:
            body = compute_geometry(
                points,
                mesh_data["faces"],
                owners,
                neighbours,
                self._n_cells,
                self._n_faces,
                self._n_interior,
                (mesh_data["cell_face_indices"], mesh_data["cell_face_offset"]),
            )
            body["face_mean"] = np.empty((self._n_faces, 3))
            _face_means(self._faces, self._counts, points, body["face_mean"])
            body["cell_volume"] = exact_cell_volumes(
                body["face_mean"],
                body["face_area_vector"],
                body["cell_centre"],
                owners,
                neighbours,
                self._n_cells,
                self._n_interior,
            )
            self._body = body
            return body
        body = self._body
        _zone_face_geometry(
            self._faces,
            self._counts,
            self._zone_faces,
            points,
            body["face_centre"],
            body["face_area_vector"],
            body["face_area"],
            body["face_mean"],
        )
        _zone_cell_geometry(
            self._zone_cells,
            *self._cell_faces,
            owners,
            body["face_centre"],
            body["face_area_vector"],
            body["face_mean"],
            body["cell_centre"],
            body["cell_volume"],
        )
        _zone_face_secondary(
            self._zone_cell_faces,
            owners,
            neighbours,
            self._n_interior,
            body["face_centre"],
            body["face_area_vector"],
            body["face_area"],
            body["cell_centre"],
            body["face_interpolation_weight"],
            body["cell_connection_vector"],
            body["wall_distance"],
        )
        return body

    def _recompute_geometry(self, pose: RigidPose) -> np.ndarray:
        """Write the geometry of the mesh deformed to ``self.time`` and placed by ``pose``.

        Returns the mesh points in m.
        """
        mesh_data = self._mesh_data
        geo_data = self._geo_data
        body_points = self.deformed_reference(self.time)
        points = pose.apply(body_points)
        mesh_data["vertex_position"][...] = points
        if self._visualization_moving is not None:
            visual = np.array(self._reference["visualization_vertex_position"])
            moving, weight = self._visualization_moving
            visual[moving] += weight[:, np.newaxis] * self.deformation.kinematics.displacement(
                visual[moving], self.time
            )
            mesh_data["_visualization_mesh"]["vertex_position"][...] = self.pose.apply(visual)
        same_pose = self._written_pose is not None and (
            np.array_equal(pose.rotation, self._written_pose.rotation)
            and np.array_equal(pose.translation, self._written_pose.translation)
        )
        body = self._body_geometry(body_points)
        # Outside the zone the placed geometry stays as written while the pose stays.
        faces = self._zone_cell_faces if same_pose else self._all_faces
        cells = self._zone_cells if same_pose else slice(None)
        rotation = pose.rotation.T
        for key in ("face_area", "face_interpolation_weight", "wall_distance"):
            geo_data[key][faces] = body[key][faces]
        geo_data["cell_volume"][cells] = body["cell_volume"][cells]
        geo_data["face_centre"][faces] = body["face_centre"][faces] @ rotation + pose.translation
        geo_data["cell_centre"][cells] = body["cell_centre"][cells] @ rotation + pose.translation
        for key in ("face_area_vector", "cell_connection_vector"):
            geo_data[key][faces] = body[key][faces] @ rotation
        self._written_pose = RigidPose(np.array(pose.rotation), np.array(pose.translation))
        if self._parallel.is_partitioned:
            # Halo cells lack some of their faces locally: take their centres
            # and volumes from the owning ranks, then redo the face quantities
            # that use them.
            for key in ("cell_centre", "cell_volume"):
                values = np.ascontiguousarray(geo_data[key])
                self._parallel.exchange_halo(values)
                geo_data[key][...] = values
            _secondary_geometry(
                geo_data,
                np.asarray(mesh_data["owners"]),
                np.asarray(mesh_data["neighbours"]),
                self._n_interior,
                self._n_faces,
            )
        if self._cyclic is not None:
            _cyclic_geometry(geo_data, mesh_data, *self._cyclic, time=self.time)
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
        return points

    def _check_quality(self) -> None:
        """Stop before a deformation folds a cell or a wall pyramid; collective."""
        if not self.enforce_quality:
            return
        geo_data = self._geo_data
        parallel = self._parallel
        n_owned = parallel.n_owned if parallel.is_partitioned else self._n_cells
        volume = geo_data["cell_volume"][:n_owned]
        reference = self._reference_volume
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
            # Take the instantaneous normal mesh velocity at the accepted placement.
            self.swept_volume[:] = 0.0
            face_velocity = self._face_mesh_velocity()
            self.mesh_face_flux[:] = np.einsum(
                "ij,ij->i", face_velocity, self._geo_data["face_area_vector"]
            )
            return
        # With the pose of the accepted placement only the deforming zone sweeps volume.
        if np.array_equal(self.pose.rotation, self.accepted_pose.rotation) and np.array_equal(
            self.pose.translation, self.accepted_pose.translation
        ):
            selected = self._zone_faces
            self.swept_volume[:] = 0.0
        else:
            selected = self._all_faces
        _swept_volumes(
            self._faces,
            self._counts,
            selected,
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
        self._accepted_points = np.array(self._recompute_geometry(self.pose))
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

    # Boundaries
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
