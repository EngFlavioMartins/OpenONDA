"""Gradients of cell fields with the Gauss theorem or least squares."""

from __future__ import annotations

import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..mesh.data import GeometryData, MeshData, patch_slices
from ..schemes.boundaries import BoundaryStrategy, boundary_strategy

# Passes that move the Gauss face values to the face centroids. On Kuhn tetrahedra
# the gradient after two passes is within 1 % of the converged one.
GAUSS_SKEW_CORRECTIONS = 2


@njit(cache=True)
def _add_gauss_faces(
    start: int,
    stop: int,
    values: np.ndarray,
    owners: np.ndarray,
    neighbours: np.ndarray,
    paired: np.ndarray,
    weights: np.ndarray,
    areas: np.ndarray,
    n_cells: int,
    n_interior: int,
    result: np.ndarray,
) -> None:
    """Add ``phi_f S`` of the faces ``start`` to ``stop`` to the sums of their cells.

    The face value is linear between two cells and the ghost value on the other
    boundary faces.
    """
    for face in range(start, stop):
        owner = owners[face]
        other = neighbours[face] if face < n_interior else paired[face]
        weight = weights[face]
        for component in range(values.shape[1]):
            if other >= 0:
                value = weight * values[other, component] + (1 - weight) * values[owner, component]
            else:
                value = values[n_cells + face - n_interior, component]
            for axis in range(3):
                contribution = value * areas[face, axis]
                result[owner, axis, component] += contribution
                if face < n_interior:
                    result[other, axis, component] -= contribution


@njit(cache=True)
def _skewed_faces(
    owners: np.ndarray,
    paired: np.ndarray,
    weights: np.ndarray,
    connections: np.ndarray,
    face_centres: np.ndarray,
    cell_centres: np.ndarray,
    n_interior: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the faces between two cells whose centroid lies off their line, and the offsets.

    The offset ``x_f - x_P - w d`` starts at the point where the line between the
    cell centres crosses the face. Offsets below ``1e-12 |d|`` are round-off.
    """
    faces = np.empty(len(owners), dtype=np.int64)
    offsets = np.empty((len(owners), 3))
    count = 0
    for face in range(len(owners)):
        if face >= n_interior and paired[face] < 0:
            continue
        offset_squared = 0.0
        distance_squared = 0.0
        for axis in range(3):
            connection = connections[face, axis]
            offset = (
                face_centres[face, axis]
                - cell_centres[owners[face], axis]
                - weights[face] * connection
            )
            offsets[count, axis] = offset
            offset_squared += offset * offset
            distance_squared += connection * connection
        if np.sqrt(offset_squared) > 1e-12 * np.sqrt(distance_squared):
            faces[count] = face
            count += 1
    return faces[:count], offsets[:count]


@njit(cache=True)
def _correct_skewed_faces(
    cell_gradient: np.ndarray,
    uncorrected: np.ndarray,
    correction: np.ndarray,
    faces: np.ndarray,
    offsets: np.ndarray,
    owners: np.ndarray,
    neighbours: np.ndarray,
    paired: np.ndarray,
    weights: np.ndarray,
    areas: np.ndarray,
    volumes: np.ndarray,
    n_interior: int,
) -> None:
    """Set the gradient in place to ``uncorrected`` plus the effect of the face offsets.

    The face values change by the current gradient at the face times the offset.
    ``correction`` is work space of the shape of the gradient.
    """
    n_components = cell_gradient.shape[2]
    correction[:] = 0.0
    for index in range(len(faces)):
        face = faces[index]
        owner = owners[face]
        other = neighbours[face] if face < n_interior else paired[face]
        weight = weights[face]
        for component in range(n_components):
            increment = 0.0
            for axis in range(3):
                increment += offsets[index, axis] * (
                    weight * cell_gradient[other, axis, component]
                    + (1.0 - weight) * cell_gradient[owner, axis, component]
                )
            for axis in range(3):
                contribution = increment * areas[face, axis]
                correction[owner, axis, component] += contribution
                if face < n_interior:
                    correction[other, axis, component] -= contribution
    for cell in range(len(volumes)):
        for axis in range(3):
            for component in range(n_components):
                cell_gradient[cell, axis, component] = (
                    uncorrected[cell, axis, component]
                    + correction[cell, axis, component] / volumes[cell]
                )


def _gauss_gradient(values: np.ndarray, mesh_data: MeshData, geo_data: GeometryData) -> np.ndarray:
    """Return the Gauss gradient of the cells, with zero rows for the boundary faces.

    Linear interpolation gives the value where the line between the cell centres
    crosses the face, which on a skewed face is not its centroid; the sum is then
    not exact even for a linear field. Each correction pass adds the change of
    the field over that offset, with the gradient of the previous pass.
    """
    n_cells, n_interior = mesh_data["n_cells"], mesh_data["n_interior_faces"]
    owners, neighbours = mesh_data["owners"], mesh_data["neighbours"]
    paired = mesh_data["boundary_neighbour_cell"]
    weights, areas = geo_data["face_interpolation_weight"], geo_data["face_area_vector"]
    volumes = geo_data["cell_volume"]

    result = np.zeros((len(values), 3, values.shape[1]))
    ranges = [slice(0, n_interior)]
    for patch in mesh_data["boundary"]:
        if boundary_strategy(patch["velocity_type"], "velocity") is not BoundaryStrategy.EMPTY:
            ranges.append(patch_slices(patch, mesh_data)[0])
    for faces in ranges:
        _add_gauss_faces(
            faces.start,
            faces.stop,
            values,
            owners,
            neighbours,
            paired,
            weights,
            areas,
            n_cells,
            n_interior,
            result,
        )
    cells = result[:n_cells]
    cells /= volumes[:, np.newaxis, np.newaxis]

    # A deforming mesh can become skewed at any step.
    skewed, offsets = _skewed_faces(
        owners,
        paired,
        weights,
        geo_data["cell_connection_vector"],
        geo_data["face_centre"],
        geo_data["cell_centre"],
        n_interior,
    )
    parallel = mesh_data.get("_parallel_context")
    any_skewed = len(skewed) > 0
    if parallel is not None:
        # The passes exchange halo values, so all ranks run them or none does.
        any_skewed = parallel.global_max(float(any_skewed)) > 0.0
    if any_skewed:
        uncorrected, work = cells.copy(), np.empty_like(cells)
        for _ in range(GAUSS_SKEW_CORRECTIONS):
            if parallel is not None:
                parallel.exchange_halo(cells)
            _correct_skewed_faces(
                cells,
                uncorrected,
                work,
                skewed,
                offsets,
                owners,
                neighbours,
                paired,
                weights,
                areas,
                volumes,
                n_interior,
            )
    return result


@njit(cache=True)
def _set_boundary_gradient(
    field_gradient: np.ndarray,
    values: np.ndarray,
    start: int,
    stop: int,
    empty: bool,
    owners: np.ndarray,
    paired: np.ndarray,
    areas: np.ndarray,
    connections: np.ndarray,
    n_cells: int,
    n_interior: int,
) -> None:
    """Set the gradient on the boundary faces ``start`` to ``stop``.

    A periodic face takes the gradient of its paired cell and an ``empty`` face
    that of its cell. Elsewhere the normal part of the cell gradient is replaced
    such that the linear extrapolation from the cell centre meets the face
    value: at a wall, where the velocity vanishes over half a cell, the normal
    derivative of the cell alone would be far too small.
    """
    for face in range(start, stop):
        owner, other = owners[face], paired[face]
        ghost = n_cells + face - n_interior
        source = other if other >= 0 else owner
        for axis in range(3):
            for component in range(values.shape[1]):
                field_gradient[ghost, axis, component] = field_gradient[source, axis, component]
        if other >= 0 or empty:
            continue
        area_squared = 0.0
        projection = 0.0
        for axis in range(3):
            area_squared += areas[face, axis] * areas[face, axis]
            projection += areas[face, axis] * connections[face, axis]
        for component in range(values.shape[1]):
            jump = values[ghost, component] - values[owner, component]
            for axis in range(3):
                jump -= connections[face, axis] * field_gradient[owner, axis, component]
            # With the unit normal n = S / |S|: n jump / (n . d) = S jump / (S . d).
            for axis in range(3):
                field_gradient[ghost, axis, component] += areas[face, axis] * jump / projection


def gradient(field_values: np.ndarray, mesh_data: MeshData, geo_data: GeometryData) -> np.ndarray:
    """Return the gradient of a scalar or vector field in cells and on boundary faces.

    ``geo_data["gradient_scheme"]`` selects least squares (``"lsq"``) or the
    Gauss theorem with linear face values (``"gauss"``). On a partitioned mesh
    this is collective, and the halo rows hold the gradients of their owners.

    Parameters
    ----------
    field_values : numpy.ndarray, shape (n_cells + n_boundary_faces,) or (..., n_components)
        Cell and boundary-face values.
    mesh_data, geo_data : dict
        Mesh topology and geometry.

    Returns
    -------
    numpy.ndarray, shape (n_cells + n_boundary_faces, 3) or (..., 3, n_components)
        Field units per metre; ``result[i, j, k]`` is ``d(field_k)/d(x_j)``.
    """
    n_cells, n_interior = mesh_data["n_cells"], mesh_data["n_interior_faces"]
    values = field_values.reshape(len(field_values), -1)
    if geo_data["gradient_scheme"] == "lsq":
        # Halo cells miss some of their neighbours, so the operator covers the owned cells.
        operator = geo_data["least_squares_gradient_operator"]
        result = np.zeros((len(values), 3, values.shape[1]))
        owned = (operator @ values).reshape(-1, 3, values.shape[1])
        result[: len(owned)] = owned
    else:
        result = _gauss_gradient(values, mesh_data, geo_data)
    parallel = mesh_data.get("_parallel_context")
    if parallel is not None:
        parallel.exchange_halo(result[:n_cells])
    for patch in mesh_data["boundary"]:
        faces, _ = patch_slices(patch, mesh_data)
        _set_boundary_gradient(
            result,
            values,
            faces.start,
            faces.stop,
            boundary_strategy(patch["velocity_type"], "velocity") is BoundaryStrategy.EMPTY,
            mesh_data["owners"],
            mesh_data["boundary_neighbour_cell"],
            geo_data["face_area_vector"],
            geo_data["cell_connection_vector"],
            n_cells,
            n_interior,
        )
    return result[..., 0] if field_values.ndim == 1 else result
