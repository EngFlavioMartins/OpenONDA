"""Cell and face geometry of a native FVM mesh: volumes, centres, areas and weights."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import GeometryData, MeshData
from .topology import pack_face_nodes


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.ascontiguousarray(values, dtype=np.float64).view()
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class MeshGeometry:
    """Immutable geometric quantities computed from a static mesh.

    Holds the cell centres, volumes, face centres, area vectors,
    interpolation weights, wall distance, and optional least-squares
    condition numbers.  All arrays are read-only and should be constructed
    once through the :meth:`from_data` factory.

    Attributes
    ----------
    vertex_position : np.ndarray
        Vertex coordinates, shape ``(n_points, 3)``.
    face_centre : np.ndarray
        Face centre coordinates, shape ``(n_faces, 3)``.
    face_area_vector : np.ndarray
        Face area normal vectors, shape ``(n_faces, 3)``.
    face_area : np.ndarray
        Face area magnitudes, shape ``(n_faces,)``.
    cell_centre : np.ndarray
        Cell centre coordinates, shape ``(n_cells, 3)``.
    cell_volume : np.ndarray
        Cell volumes, shape ``(n_cells,)``.
    face_interpolation_weight : np.ndarray
        Face interpolation weights (cell-to-face), shape ``(n_faces,)``.
    cell_connection_vector : np.ndarray
        Cell-centre-to-face-centre vectors, shape ``(n_faces, 3)``.
    wall_distance : np.ndarray
        Owner-cell-centre to boundary-face distance [mesh length unit], stored
        per face with shape ``(n_faces,)``. Interior-face entries are zero.
    lsq_condition : np.ndarray or None
        Least-squares gradient stencil condition numbers (optional).
    """

    vertex_position: np.ndarray
    face_centre: np.ndarray
    face_area_vector: np.ndarray
    face_area: np.ndarray
    cell_centre: np.ndarray
    cell_volume: np.ndarray
    face_interpolation_weight: np.ndarray
    cell_connection_vector: np.ndarray
    wall_distance: np.ndarray
    lsq_condition: np.ndarray | None = None

    @classmethod
    def from_data(cls, mesh_data: MeshData, geo_data: GeometryData) -> MeshGeometry:
        """Create read-only geometry views from native mesh and derived data.

        Parameters
        ----------
        mesh_data : mapping
            Native mesh containing ``vertex_position``.
        geo_data : mapping
            Output of :func:`compute_mesh_geometry` containing the derived
            centres, areas, volumes, weights, and wall distances.

        Returns
        -------
        MeshGeometry
            Typed read-only views. Coordinate/length fields are in m, area
            fields in m^2, and volume fields in m^3.

        Notes
        -----
        The facade shares memory with already-contiguous ``float64`` source
        arrays, so later source updates remain visible. Only writes through the
        facade are prohibited.
        """
        condition = geo_data.get("lsq_condition")
        return cls(
            vertex_position=_readonly(mesh_data["vertex_position"]),
            face_centre=_readonly(geo_data["face_centre"]),
            face_area_vector=_readonly(geo_data["face_area_vector"]),
            face_area=_readonly(geo_data["face_area"]),
            cell_centre=_readonly(geo_data["cell_centre"]),
            cell_volume=_readonly(geo_data["cell_volume"]),
            face_interpolation_weight=_readonly(geo_data["face_interpolation_weight"]),
            cell_connection_vector=_readonly(geo_data["cell_connection_vector"]),
            wall_distance=_readonly(geo_data["wall_distance"]),
            lsq_condition=None if condition is None else _readonly(condition),
        )


def _secondary_geometry(
    n_interior_faces,
    secondary_chunk,
    owners,
    neighbours,
    face_area_vector,
    face_area,
    cell_centre,
    face_centre,
    cell_connection_vector,
    face_interpolation_weight,
    n_faces,
    wall_distance,
):
    """Fill interpolation weights, cell connection vectors and wall distances, in chunks."""
    for start in range(0, n_interior_faces, secondary_chunk):
        stop = min(start + secondary_chunk, n_interior_faces)
        face_slice = slice(start, stop)
        own = owners[face_slice]
        nei = neighbours[face_slice]
        normals = face_area_vector[face_slice] / face_area[face_slice, np.newaxis]
        owner_centres = cell_centre[own]
        neighbour_centres = cell_centre[nei]
        owner_to_face = face_centre[face_slice] - owner_centres
        neighbour_to_face = face_centre[face_slice] - neighbour_centres
        cell_connection_vector[face_slice] = neighbour_centres - owner_centres
        owner_normal = np.sum(owner_to_face * normals, axis=1)
        neighbour_normal = np.sum(neighbour_to_face * normals, axis=1)
        denominator = owner_normal - neighbour_normal
        weights = np.full(stop - start, 0.5, dtype=np.float64)
        np.divide(
            owner_normal,
            denominator,
            out=weights,
            where=np.abs(denominator) >= 1e-20,
        )
        face_interpolation_weight[face_slice] = weights

    # Boundary faces use a virtual neighbour at the face centre.
    for start in range(n_interior_faces, n_faces, secondary_chunk):
        stop = min(start + secondary_chunk, n_faces)
        face_slice = slice(start, stop)
        own = owners[face_slice]
        vector = face_centre[face_slice] - cell_centre[own]
        normals = face_area_vector[face_slice] / face_area[face_slice, np.newaxis]
        cell_connection_vector[face_slice] = vector
        face_interpolation_weight[face_slice] = 1.0
        # Keep the signed projection visible to validation.  Clamping a
        # non-positive owner-to-wall distance here hides inverted wall
        # pyramids and lets boundary diffusion divide by an artificial floor.
        wall_distance[face_slice] = np.sum(vector * normals, axis=1)


def _cell_centres_and_volumes(
    cell_face_csr, n_cells, face_centre, face_area_vector, owners, cell_centre, cell_volume
):
    """Fill cell centres and volumes from the face pyramids, in chunks."""
    csr_cell_face_indices, raw_cell_face_offset = cell_face_csr
    cell_face_offset = np.asarray(raw_cell_face_offset)
    cell_counts = np.diff(cell_face_offset).astype(np.int32, copy=False)
    max_faces = int(np.max(cell_counts, initial=0))

    cell_chunk = 50_000
    for start in range(0, n_cells, cell_chunk):
        stop = min(start + cell_chunk, n_cells)
        count_block = cell_counts[start:stop]
        padded = np.full((stop - start, max_faces), -1, dtype=np.int32)
        first_entry = int(cell_face_offset[start])
        last_entry = int(cell_face_offset[stop])
        if last_entry > first_entry:
            rows = np.repeat(np.arange(stop - start, dtype=np.int32), count_block)
            relative_offsets = cell_face_offset[start:stop] - first_entry
            columns = np.arange(last_entry - first_entry) - np.repeat(relative_offsets, count_block)
            padded[rows, columns] = csr_cell_face_indices[first_entry:last_entry]

        safe_faces = padded.copy()
        safe_faces[safe_faces < 0] = 0
        valid = padded >= 0
        cell_face_centre = face_centre[safe_faces]
        provisional_cell_centre = (
            np.sum(cell_face_centre * valid[:, :, np.newaxis], axis=1) / count_block[:, np.newaxis]
        )
        cell_face_area_vector = face_area_vector[safe_faces]
        face_owners = owners[safe_faces]
        cell_ids = np.arange(start, stop)[:, np.newaxis]
        signs = np.where(cell_ids == face_owners, 1.0, -1.0)
        local_volumes = (
            np.sum(
                cell_face_area_vector
                * signs[:, :, np.newaxis]
                * (cell_face_centre - provisional_cell_centre[:, np.newaxis, :]),
                axis=2,
            )
            / 3.0
        )
        local_volumes *= valid
        local_sum = np.sum(local_volumes, axis=1)
        local_cell_centres = (
            0.75 * cell_face_centre + 0.25 * provisional_cell_centre[:, np.newaxis, :]
        )
        weighted = np.sum(local_cell_centres * local_volumes[:, :, np.newaxis], axis=1)
        safe_volume = np.where(local_sum == 0.0, 1.0, local_sum)
        cell_centre[start:stop] = weighted / safe_volume[:, np.newaxis]
        cell_volume[start:stop] = local_sum


def _face_centres_and_areas(
    vertex_position,
    n_faces,
    padded_faces,
    counts,
    max_nodes,
    face_centre,
    face_area_vector,
    face_area,
):
    """Fill face centres and area vectors from the face triangles, in chunks."""
    vertex_position_array = np.asarray(vertex_position, dtype=np.float64)
    face_chunk = 100_000
    for start in range(0, n_faces, face_chunk):
        stop = min(start + face_chunk, n_faces)
        face_block = padded_faces[start:stop]
        count_block = counts[start:stop]
        safe_faces = face_block.copy()
        safe_faces[safe_faces < 0] = 0
        face_coords = vertex_position_array[safe_faces]
        valid_nodes = face_block >= 0
        local_centre = np.sum(face_coords * valid_nodes[:, :, np.newaxis], axis=1)
        local_centre /= count_block[:, np.newaxis]

        face_centre_sum = np.zeros((stop - start, 3), dtype=np.float64)
        sf_sum = np.zeros((stop - start, 3), dtype=np.float64)
        area_sum = np.zeros(stop - start, dtype=np.float64)
        for index in range(max_nodes):
            point1 = face_coords[:, index, :]
            is_last = np.equal(index, count_block - 1)
            point2_raw = (
                face_coords[:, index + 1, :] if index + 1 < max_nodes else face_coords[:, 0, :]
            )
            point2 = np.where(is_last[:, np.newaxis], face_coords[:, 0, :], point2_raw)
            valid_triangle = np.less(index, count_block)[:, np.newaxis]
            local_sf = 0.5 * np.cross(point1 - local_centre, point2 - local_centre)
            local_area = np.linalg.norm(local_sf, axis=1)
            face_centre_sum += (
                ((local_centre + point1 + point2) / 3.0)
                * local_area[:, np.newaxis]
                * valid_triangle
            )
            sf_sum += local_sf * valid_triangle
            area_sum += local_area * valid_triangle[:, 0]

        safe_area = np.where(area_sum == 0.0, 1.0, area_sum)
        face_centre[start:stop] = face_centre_sum / safe_area[:, np.newaxis]
        face_area_vector[start:stop] = sf_sum
        face_area[start:stop] = area_sum


def compute_geometry(
    vertex_position: np.ndarray,
    faces: list[np.ndarray] | np.ndarray,
    owners: np.ndarray,
    neighbours: np.ndarray,
    n_cells: int,
    n_faces: int,
    n_interior_faces: int,
    cell_face_csr: tuple[np.ndarray, np.ndarray],
) -> GeometryData:
    """Compute centres, oriented areas, volumes, and interpolation geometry.

       Parameters
       ----------
       vertex_position : numpy.ndarray
           Vertex coordinates with shape ``(n_vertices, 3)`` in m.
       faces : sequence[numpy.ndarray] or numpy.ndarray
           Face vertex indices. A ragged sequence is accepted; a rectangular
           array represents fixed-width faces.
       owners : numpy.ndarray
           Owner cell index for every face, shape ``(n_faces,)``.
       neighbours : numpy.ndarray
           Neighbour cell index for interior faces, shape at least
           ``(n_interior_faces,)``.
       n_cells, n_faces, n_interior_faces : int
           Native mesh counts. Boundary faces occupy
           ``[n_interior_faces, n_faces)``.
       cell_face_csr : tuple[numpy.ndarray, numpy.ndarray]
           Cell-to-face incidence as a CSR ``(indices, offsets)`` pair.

       Returns
       -------
       dict[str, numpy.ndarray]
           ``face_centre``/``cell_centre`` in m, ``face_area_vector``/``face_area``
    in m^2, ``cell_volume`` in m^3, interpolation weights (dimensionless),
           cell-connection vectors in m, and signed boundary wall distances in m.

       Notes
       -----
       Face area vectors point out of the owner cell. Interior connection vectors
       point from owner centre to neighbour centre. Boundary faces use the face
       centre as a virtual neighbour and retain signed owner-to-wall distance;
       invalid orientation is left visible for mesh validation rather than
       clamped away.
    """

    # --- Initialize Arrays ---
    face_centre = np.zeros((n_faces, 3), dtype=np.float64)
    face_area_vector = np.zeros((n_faces, 3), dtype=np.float64)
    face_area = np.zeros(n_faces, dtype=np.float64)

    cell_centre = np.zeros((n_cells, 3), dtype=np.float64)
    cell_volume = np.zeros(n_cells, dtype=np.float64)

    face_interpolation_weight = np.zeros(n_faces, dtype=np.float64)
    cell_connection_vector = np.zeros(
        (n_faces, 3), dtype=np.float64
    )  # faceCF in uFVM (owner to neighbour)
    wall_distance = np.zeros(n_faces, dtype=np.float64)

    # --- Process Basic Face Geometry ---
    # 1. Convert faces to a compact padded array.  Rectilinear meshes already
    # store fixed-width quads contiguously, so avoid rebuilding them through a
    # Python loop.
    face_array = faces if isinstance(faces, np.ndarray) else None
    if face_array is not None and face_array.ndim == 2:
        padded_faces = np.ascontiguousarray(face_array, dtype=np.int32)
        max_nodes = padded_faces.shape[1]
        counts = np.full(n_faces, max_nodes, dtype=np.int32)
    else:
        nodes, face_offsets = pack_face_nodes(faces)
        face_lengths = np.diff(face_offsets)
        max_nodes = int(face_lengths.max())
        padded_faces = np.full((n_faces, max_nodes), -1, dtype=np.int32)
        counts = np.zeros(n_faces, dtype=np.int32)
        counts[: len(faces)] = face_lengths
        rows = np.repeat(np.arange(len(faces)), face_lengths)
        columns = np.arange(len(nodes)) - np.repeat(face_offsets[:-1], face_lengths)
        padded_faces[rows, columns] = nodes

    # Vectorizing every face at once creates several ``(n_faces, n_nodes, 3)``
    # temporaries.  At reference-mesh scale their simultaneous peak is larger
    # than the final geometry itself.  Work in bounded blocks while retaining
    # the same fan-triangulation arithmetic.
    _face_centres_and_areas(
        vertex_position,
        n_faces,
        padded_faces,
        counts,
        max_nodes,
        face_centre,
        face_area_vector,
        face_area,
    )

    # --- Process Element Geometry ---
    # Only the counts persist globally; padded connectivity and all gathered
    # face tensors are bounded to one block.
    _cell_centres_and_volumes(
        cell_face_csr, n_cells, face_centre, face_area_vector, owners, cell_centre, cell_volume
    )

    # Evaluate interior-face owner/neighbour geometry in bounded vectorized blocks.
    secondary_chunk = 200_000
    _secondary_geometry(
        n_interior_faces,
        secondary_chunk,
        owners,
        neighbours,
        face_area_vector,
        face_area,
        cell_centre,
        face_centre,
        cell_connection_vector,
        face_interpolation_weight,
        n_faces,
        wall_distance,
    )

    return {
        "face_centre": face_centre,
        "face_area_vector": face_area_vector,
        "face_area": face_area,
        "cell_centre": cell_centre,
        "cell_volume": cell_volume,
        "face_interpolation_weight": face_interpolation_weight,
        "cell_connection_vector": cell_connection_vector,
        "wall_distance": wall_distance,
    }


def compute_mesh_geometry(
    mesh_data: MeshData,
    gradient_scheme: str = "gauss",
    *,
    compute_lsq: bool = True,
) -> GeometryData:
    """Compute cell and face geometry for a validated native mesh dictionary.

    ``compute_lsq=False`` is an initialization ordering tool.  It lets the
    caller install cyclic neighbour topology before constructing LSQ stencils,
    avoiding a discarded pre-periodic LSQ pass.

    Parameters
    ----------
    mesh_data : dict
        Native face-based mesh. Required arrays are updated with compact
        cell-to-face CSR connectivity when absent.
    gradient_scheme : {'gauss', 'lsq'}
        Gradient geometry requested for downstream field reconstruction.
    compute_lsq : bool, default=True
        Whether to build least-squares stencil geometry when selected.

    Returns
    -------
    dict[str, numpy.ndarray]
        Geometry arrays described by :func:`compute_geometry`, plus LSQ
        conditioning/stencil data when requested.
    """
    # Build and retain compact cell-to-face CSR connectivity.  It is shared by
    # the typed topology and VTK exporter, and avoids repeatedly materialising
    # a Python list for every cell.
    from . import topology

    cell_face_indices = mesh_data.get("cell_face_indices")
    cell_face_offset = mesh_data.get("cell_face_offset")
    if cell_face_indices is None or cell_face_offset is None:
        cell_face_indices, cell_face_offset = topology.build_cell_face_csr(
            mesh_data["owners"],
            mesh_data["neighbours"],
            mesh_data["n_cells"],
            mesh_data["n_faces"],
        )
        mesh_data["cell_face_indices"] = cell_face_indices
        mesh_data["cell_face_offset"] = cell_face_offset

    geo_data: GeometryData = compute_geometry(
        mesh_data["vertex_position"],
        mesh_data["faces"],
        mesh_data["owners"],
        mesh_data["neighbours"],
        mesh_data["n_cells"],
        mesh_data["n_faces"],
        mesh_data["n_interior_faces"],
        (cell_face_indices, cell_face_offset),
    )

    # Pre-compute LSQ gradient geometry if requested
    if gradient_scheme == "lsq" and compute_lsq:
        from ..fields.gradients import add_lsq_geometry

        add_lsq_geometry(mesh_data, geo_data)
    else:
        geo_data["gradient_scheme"] = "gauss"

    return geo_data
