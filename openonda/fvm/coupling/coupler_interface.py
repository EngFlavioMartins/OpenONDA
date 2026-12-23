"""Fields and boundary conditions that a driver of the FVM solver exchanges with it."""

from __future__ import annotations

import numpy as np

from ..config.configuration import FVMConfiguration
from ..core.global_rows import GlobalRows
from ..core.parallel import ParallelContext
from ..fields.mixed_velocity_boundary import update_mixed_velocity_boundary
from ..mesh.data import BoundaryPatchData, GeometryData, MeshData
from ..mesh.topology import pack_face_nodes, packed_entries


def _fan_triangles(points: np.ndarray, nodes: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Return the triangles between the edges and the mean vertex of each polygon.

    ``nodes[offsets[i] : offsets[i + 1]]`` are the vertices of polygon ``i``. The
    result has shape ``(n, 3, 3)``, without triangles of zero area.
    """
    if not len(nodes):
        return np.empty((0, 3, 3))
    n_vertices = np.diff(offsets)
    following = np.arange(1, len(nodes) + 1)
    following[offsets[1:] - 1] = offsets[:-1]
    first = points[nodes]
    second = first[following]
    centres = np.add.reduceat(first, offsets[:-1]) / n_vertices[:, np.newaxis]
    centre = np.repeat(centres, n_vertices, axis=0)
    has_area = np.linalg.norm(np.cross(first - centre, second - centre), axis=1) > 0.0
    return np.stack((centre, first, second), axis=1)[has_area]


class CouplerInterfaceMixin:
    """Fields of the whole mesh and boundary conditions of :class:`~openonda.fvm.FVMSolver`.

    All methods are collective. The ``gather_...`` methods return ``float64``
    fields in the order of the cells or faces of the whole mesh on rank 0, and
    arrays without rows on the other ranks. In a serial run they can be views
    of the fields of the solver. The setters take such fields from rank 0.
    """

    parallel: ParallelContext
    mesh_data: MeshData
    geo_data: GeometryData
    boundaries: list[BoundaryPatchData]
    velocity: np.ndarray
    kinematic_pressure: np.ndarray
    _configuration: FVMConfiguration
    _global_rows: dict[str | None, GlobalRows]

    def _velocity_gradient(self) -> np.ndarray:
        raise NotImplementedError

    def _fields_changed(self) -> None:
        raise NotImplementedError

    @property
    def n_ranks(self) -> int:
        """Number of MPI ranks of the FVM solver."""
        return self.parallel.size

    # Patches
    def _local_patch(self, patch_name: str) -> BoundaryPatchData | None:
        """Return the faces of a patch on this rank, or ``None`` when it has none.

        Raises
        ------
        KeyError
            If the mesh has no such patch.
        """
        for patch in self.boundaries:
            if patch["name"] == patch_name:
                return patch
        if patch_name not in self.mesh_data.get("global_boundary_names", ()):
            raise KeyError(f"The mesh has no boundary patch {patch_name!r}")
        return None

    def _patch_faces(self, patch_name: str) -> slice:
        """Return the faces of a patch on this rank."""
        patch = self._local_patch(patch_name)
        if patch is None:
            return slice(0, 0)
        return slice(patch["start_face"], patch["start_face"] + patch["n_faces"])

    def _patch_ghosts(self, patch_name: str) -> slice:
        """Return the rows of the cell fields that hold the values on a patch on this rank."""
        faces = self._patch_faces(patch_name)
        if faces.start == faces.stop:
            return faces
        shift = self.mesh_data["n_cells"] - self.mesh_data["n_interior_faces"]
        return slice(faces.start + shift, faces.stop + shift)

    # Exchange with rank 0
    def _rows(self, patch_name: str | None) -> GlobalRows:
        """Return the faces of a patch of a partitioned run, or its cells for ``None``."""
        rows = self._global_rows.get(patch_name)
        if rows is None:
            if patch_name is None:
                ids = self.parallel.partition.owned_global_ids
            else:
                ids = self.mesh_data["global_face_id"][self._patch_faces(patch_name)]
            rows = self._global_rows[patch_name] = GlobalRows(self.parallel.comm, ids)
        return rows

    def _gather(self, values: np.ndarray, patch_name: str | None = None) -> np.ndarray:
        """Return a field of the faces of a patch, or by default of the cells, on rank 0."""
        if self.parallel.is_partitioned:
            if patch_name is None:
                values = values[: self.parallel.n_owned]
            return self._rows(patch_name).gather(values)
        return self.parallel.root_view(values, trailing_shape=values.shape[1:])

    def _scatter(
        self, patch_name: str, values: np.ndarray | None, *, row_shape: tuple[int, ...] = ()
    ) -> np.ndarray:
        """Return the rows of this rank of a field that rank 0 holds for the faces of a patch.

        Raises
        ------
        ValueError
            On all ranks, if the field has another shape or values that are not finite.
        """
        parallel = self.parallel
        faces = self._patch_faces(patch_name)
        rows = self._rows(patch_name) if parallel.is_partitioned else None
        error = None
        if parallel.is_root:
            values = np.ascontiguousarray(values, dtype=np.float64)
            shape = (faces.stop - faces.start if rows is None else rows.count, *row_shape)
            if values.shape != shape or not np.all(np.isfinite(values)):
                error = (
                    f"Values on patch {patch_name!r} must be finite with shape {shape}; "
                    f"got shape {values.shape}"
                )
        error = parallel.bcast(error)
        if error is not None:
            raise ValueError(error)
        return parallel.bcast(values) if rows is None else rows.scatter(values)

    # Fields of the cells
    def _cells(self, values: np.ndarray) -> np.ndarray:
        """Return the rows of a field that belong to cells."""
        return values[: self.mesh_data["n_cells"]]

    def gather_cell_centre_coordinates(self) -> np.ndarray:
        """Return the cell centres in m, shape ``(n_cells, 3)``."""
        return self._gather(self._cells(self.geo_data["cell_centre"]))

    def gather_cell_volume(self) -> np.ndarray:
        """Return the cell volumes in m^3, shape ``(n_cells,)``."""
        return self._gather(self._cells(self.geo_data["cell_volume"]))

    def gather_velocity_field(self) -> np.ndarray:
        """Return the velocity of the cells in m/s, shape ``(n_cells, 3)``."""
        return self._gather(self._cells(self.velocity))

    def gather_pressure_field(self) -> np.ndarray:
        """Return the pressure over density of the cells in m^2/s^2, shape ``(n_cells,)``."""
        return self._gather(self._cells(self.kinematic_pressure))

    def gather_velocity_gradient_field(self) -> np.ndarray:
        """Return the velocity gradient of the cells in 1/s, shape ``(n_cells, 3, 3)``."""
        if not self.parallel.is_partitioned and not self.parallel.is_root:
            return np.empty((0, 3, 3))
        return self._gather(self._cells(self._velocity_gradient()))

    # Geometry of the boundary
    def gather_wall_surface_triangles(self) -> np.ndarray:
        """Return the wall faces as triangles in m, shape ``(n, 3, 3)``.

        The triangles of a face join its edges to the mean of its vertices.
        Their normals point out of the fluid.
        """
        walls = {
            condition.name
            for condition in self._configuration.boundaries
            if condition.mesh_type == "wall"
        }
        ranges = [
            np.arange(patch["start_face"], patch["start_face"] + patch["n_faces"])
            for patch in self.boundaries
            if patch["name"] in walls
        ]
        nodes, offsets = pack_face_nodes(self.mesh_data["faces"])
        entries, offsets = packed_entries(offsets, np.concatenate((np.empty(0, int), *ranges)))
        triangles = _fan_triangles(self.mesh_data["vertex_position"], nodes[entries], offsets)
        if not self.parallel.is_partitioned:
            return self.parallel.root_view(triangles, trailing_shape=(3, 3))
        triangles_of_ranks = self.parallel.comm.gather(triangles, root=0)
        return np.concatenate(triangles_of_ranks or [np.empty((0, 3, 3))])

    def gather_boundary_face_centre_coordinates(self, patch_name: str) -> np.ndarray:
        """Return the face centres of a patch in m, shape ``(n_faces, 3)``."""
        faces = self._patch_faces(patch_name)
        return self._gather(self.geo_data["face_centre"][faces], patch_name)

    def gather_boundary_face_area(self, patch_name: str) -> np.ndarray:
        """Return the face areas of a patch in m^2, shape ``(n_faces,)``."""
        vectors = self.geo_data["face_area_vector"][self._patch_faces(patch_name)]
        return self._gather(np.linalg.norm(vectors, axis=1), patch_name)

    def gather_boundary_face_normal(self, patch_name: str) -> np.ndarray:
        """Return the unit normals of the faces of a patch out of the fluid, ``(n_faces, 3)``."""
        vectors = self.geo_data["face_area_vector"][self._patch_faces(patch_name)]
        return self._gather(vectors / np.linalg.norm(vectors, axis=1, keepdims=True), patch_name)

    def gather_boundary_face_owner_offset(self, patch_name: str) -> np.ndarray:
        """Return the vectors in m from the owner centres to the face centres of a patch.

        A boundary condition extrapolates across its owner cell over the
        tangential part of this vector. The shape is ``(n_faces, 3)``.
        """
        faces = self._patch_faces(patch_name)
        return self._gather(self.geo_data["cell_connection_vector"][faces], patch_name)

    def gather_boundary_face_velocity(self, patch_name: str) -> np.ndarray:
        """Return the velocity on the faces of a patch in m/s, shape ``(n_faces, 3)``."""
        return self._gather(self.velocity[self._patch_ghosts(patch_name)], patch_name)

    # Boundary conditions
    def set_dirichlet_velocity_boundary_condition(
        self, prescribed_velocity: np.ndarray, patch_name: str
    ) -> None:
        """Prescribe the velocity on a patch.

        Parameters
        ----------
        prescribed_velocity : numpy.ndarray
            Velocity on each face in m/s, shape ``(n_faces, 3)``.
        patch_name : str
            Patch of the mesh.
        """
        velocity = self._scatter(patch_name, prescribed_velocity, row_shape=(3,))
        patch = self._local_patch(patch_name)
        if patch is not None:
            patch["velocity_type"] = "fixed_value"
            patch["velocity_value_field"] = velocity
            patch.pop("_freestream_pressure_outflow", None)
            patch.pop("_freestream_outflow", None)
            self.velocity[self._patch_ghosts(patch_name)] = velocity
        # The other ranks have to forget their derived fields too: all ranks
        # compute these together.
        self._fields_changed()

    def set_mixed_velocity_boundary_condition(
        self,
        normal_velocity: np.ndarray,
        tangential_velocity_normal_gradient: np.ndarray,
        patch_name: str,
    ) -> None:
        """Prescribe the normal velocity and the normal gradient of the tangential velocity.

        The condition holds on inflow and outflow faces alike. The tangential
        velocity follows from the owner cells (see
        :mod:`~openonda.fvm.fields.mixed_velocity_boundary`).

        Parameters
        ----------
        normal_velocity : numpy.ndarray
            Velocity out of the domain on each face in m/s, shape ``(n_faces,)``.
        tangential_velocity_normal_gradient : numpy.ndarray
            Gradient in 1/s, shape ``(n_faces, 3)``. A normal component is removed.
        patch_name : str
            Patch of the mesh.
        """
        normal_velocity = self._scatter(patch_name, normal_velocity)
        gradient = self._scatter(patch_name, tangential_velocity_normal_gradient, row_shape=(3,))
        patch = self._local_patch(patch_name)
        if patch is not None:
            vectors = self.geo_data["face_area_vector"][self._patch_faces(patch_name)]
            normals = vectors / np.linalg.norm(vectors, axis=1)[:, np.newaxis]
            normal_part = np.einsum("ij,ij->i", gradient, normals)
            patch["velocity_type"] = "mixed_velocity"
            patch["normal_velocity_field"] = normal_velocity
            patch["tangential_velocity_normal_gradient_field"] = (
                gradient - normal_part[:, np.newaxis] * normals
            )
            patch.pop("velocity_value_field", None)
            patch.pop("_freestream_pressure_outflow", None)
            patch.pop("_freestream_outflow", None)
            update_mixed_velocity_boundary(self.velocity, patch, self.mesh_data, self.geo_data)
        self._fields_changed()

    def set_flux_consistent_pressure_boundary_condition(self, patch_name: str) -> None:
        """Give a patch the pressure gradient that belongs to its prescribed flux.

        A patch that has this condition already keeps its pressure difference for
        the next momentum predictor; the pressure correction then renews it.
        """
        patch = self._local_patch(patch_name)
        if patch is not None and patch["pressure_type"] != "fixed_flux_pressure":
            patch["pressure_type"] = "fixed_flux_pressure"
            patch.pop("fixed_flux_pressure_delta", None)


__all__ = ["CouplerInterfaceMixin"]
