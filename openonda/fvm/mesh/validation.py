"""Checks of the topology, geometry and quality of a mesh before the solver uses it."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from vtk import VTK_HEXAHEDRON, vtkCellValidator, vtkGenericCell
from vtk.util.numpy_support import vtk_to_numpy

from openonda.core._numba import cacheable_njit as njit

from ..fields.least_squares import QR_CONDITION_LIMIT
from .data import BoundaryPatchData, GeometryData, MeshData
from .geometry import between, cross, dot, row
from .topology import build_cell_face_csr, pack_face_nodes

if TYPE_CHECKING:
    import pyvista as pv

    from ..config.mesh_quality import MeshQualityConfig


class MeshQualityReport(TypedDict):
    """Mesh-quality extrema from :func:`validate_geometry`; angles in degrees.

    Definitions, with ``d`` the vector from the owner centre to the neighbour centre
    (to the face centre on a boundary face) and ``S`` the face area vector:

    - Non-orthogonality is the angle between ``S`` and ``d``, for every face.
    - Skewness is ``|x_f - (x_P + w (x_N - x_P))| / |x_N - x_P|`` for an interior face,
      with ``x_f`` the face centre, ``x_P`` and ``x_N`` the owner and neighbour centres
      and ``w`` the interpolation weight. It is not OpenFOAM's skewness, which measures
      the distance to the point where the line of centres meets the face plane, so
      limits are not interchangeable. Boundary faces have no skewness, and
      ``max_skewness_face`` is an interior face.
    - The aspect ratio of a cell is the largest over the smallest distance from its
      centre to its face centres.
    - The face-pyramid cosine is the cosine of the angle between ``S`` and the vector
      from the cell centre to the face centre; it is positive for a star-shaped cell.
    - The adjacent volume scale ratio is the larger over the smaller cube root of the
      volume of the two cells of an interior face.
    - The adjacent cell size ratio uses the nominal ``cell_sizes`` of the two cells and
      is ``None`` without them.
    """

    min_volume: float
    max_volume: float
    min_face_area: float
    max_non_orthogonality_deg: float
    p99_non_orthogonality_deg: float
    mean_non_orthogonality_deg: float
    out_of_bounds_interpolation_weights: int
    max_skewness: float
    p99_internal_face_skewness: float
    max_skewness_face: int
    max_aspect_ratio: float
    min_owner_face_pyramid_cosine: float
    min_neighbour_face_pyramid_cosine: float
    inverted_owner_face_pyramids: int
    inverted_neighbour_face_pyramids: int
    max_adjacent_volume_scale_ratio: float
    max_adjacent_cell_size_ratio: float | None
    max_lsq_condition: float | None
    rank_deficient_lsq_cells: int
    svd_lsq_cells: int


_TINY = np.finfo(np.float64).tiny


class MeshValidationError(ValueError):
    """The mesh cannot enter the finite-volume solver; the message names the fault."""


def _require(condition: bool | np.bool_, message: str) -> None:
    if not condition:
        raise MeshValidationError(message)


# Topology
@njit(cache=True)
def _first_invalid_face(nodes: np.ndarray, offsets: np.ndarray, n_points: int) -> tuple[int, int]:
    """Return the first face that is no polygon of the mesh and its fault, or ``(-1, 0)``.

    The faults are 0 for fewer than three vertices, 1 for a repeated vertex and
    2 for a vertex that does not exist.
    """
    for face in range(len(offsets) - 1):
        first, last = offsets[face], offsets[face + 1]
        if last - first < 3:
            return face, 0
        for position in range(first, last):
            for earlier in range(first, position):
                if nodes[earlier] == nodes[position]:
                    return face, 1
        for position in range(first, last):
            if not 0 <= nodes[position] < n_points:
                return face, 2
    return -1, 0


@njit(cache=True)
def _open_cells(
    nodes: np.ndarray,
    offsets: np.ndarray,
    cell_faces: np.ndarray,
    cell_offsets: np.ndarray,
    n_points: int,
) -> tuple[int, int, int]:
    """Return the numbers of open cells and open edges, and the first open cell.

    An edge is open when it does not belong to two faces of its cell.
    """
    n_cells = n_edges = 0
    first_cell = -1
    for cell in range(len(cell_offsets) - 1):
        faces = cell_faces[cell_offsets[cell] : cell_offsets[cell + 1]]
        size = 0
        for face in faces:
            size += offsets[face + 1] - offsets[face]
        edges = np.empty(size, dtype=np.int64)
        entry = 0
        for face in faces:
            first, last = offsets[face], offsets[face + 1]
            previous = nodes[last - 1]
            for position in range(first, last):
                node = nodes[position]
                edges[entry] = min(previous, node) * n_points + max(previous, node)
                previous = node
                entry += 1
        edges.sort()
        n_open = 0
        start = 0
        for entry in range(1, size + 1):
            if entry == size or edges[entry] != edges[start]:
                n_open += entry - start != 2
                start = entry
        if n_open:
            n_cells += 1
            n_edges += n_open
            if first_cell < 0:
                first_cell = cell
    return n_cells, n_edges, first_cell


def _validate_patches(patches: list[BoundaryPatchData], n_interior: int, n_faces: int) -> None:
    """Require uniquely named patches that cover the boundary faces one after the other."""
    expected_start = n_interior
    names = set()
    for patch in patches:
        name = str(patch.get("name", ""))
        _require(bool(name) and name not in names, f"Invalid or duplicate boundary name {name!r}")
        names.add(name)
        start, count = patch.get("start_face", -1), patch.get("n_faces", -1)
        _require(count >= 0, f"Boundary {name!r} has a negative face count")
        _require(
            start == expected_start,
            f"Boundary {name!r} starts at {start}; expected contiguous start {expected_start}",
        )
        expected_start += count
    _require(
        expected_start == n_faces,
        f"Boundary patches cover through face {expected_start}, expected {n_faces}",
    )


def validate_topology(mesh_data: MeshData) -> dict[str, int]:
    """Require a closed mesh of polygonal faces with contiguous patches.

    Returns
    -------
    dict
        Numbers of points, cells, faces, interior faces and patches, and of the
        cells and edges that :func:`validate_cell_edge_incidence` found open.

    Raises
    ------
    MeshValidationError
        If the connectivity is incomplete, inconsistent or leaves a cell open.
    """
    missing = sorted(
        {
            "vertex_position",
            "faces",
            "owners",
            "neighbours",
            "boundary",
            "n_cells",
            "n_faces",
            "n_interior_faces",
        }
        - set(mesh_data)
    )
    _require(not missing, f"Mesh is missing required keys: {missing}")
    points = np.asarray(mesh_data["vertex_position"])
    owners, neighbours = np.asarray(mesh_data["owners"]), np.asarray(mesh_data["neighbours"])
    faces, n_cells = mesh_data["faces"], int(mesh_data["n_cells"])
    n_faces, n_interior = int(mesh_data["n_faces"]), int(mesh_data["n_interior_faces"])

    _require(points.ndim == 2 and points.shape[1] == 3, "Mesh points must have shape (n, 3)")
    _require(np.all(np.isfinite(points)), "Mesh points contain non-finite coordinates")
    _require(n_cells > 0, "Mesh must contain at least one cell")
    _require(0 <= n_interior <= n_faces, "Invalid interior/total face counts")
    _require(len(faces) == n_faces, "Face list length does not match n_faces")
    _require(owners.shape == (n_faces,), "Owner array length does not match n_faces")
    _require(
        neighbours.shape == (n_interior,),
        "Neighbour array length does not match n_interior_faces",
    )
    _require(np.all((owners >= 0) & (owners < n_cells)), "Owner index outside cell range")
    _require(
        np.all((neighbours >= 0) & (neighbours < n_cells)), "Neighbour index outside cell range"
    )
    _require(
        np.all(owners[:n_interior] != neighbours), "An interior face connects a cell to itself"
    )
    face, fault = _first_invalid_face(*pack_face_nodes(faces), len(points))
    problem = (
        "has fewer than three nodes",
        "repeats a node",
        f"contains a point index outside [0, {len(points)})",
    )[fault]
    _require(face < 0, f"Face {face} {problem}")
    _validate_patches(mesh_data["boundary"], n_interior, n_faces)
    edge_report = validate_cell_edge_incidence(mesh_data)

    arrays: dict[str, Any] = dict(mesh_data)
    for name, expected in (
        ("cell_type_code", n_cells),
        ("boundary_layer_index", n_cells),
        ("global_cell_id", n_cells),
        ("global_face_id", n_faces),
    ):
        _require(
            name not in arrays or np.shape(arrays[name]) == (expected,),
            f"Mesh metadata {name!r} must have shape ({expected},)",
        )
    for name in ("global_cell_id", "global_face_id"):
        _require(
            name not in arrays or len(np.unique(arrays[name])) == len(arrays[name]),
            f"Mesh metadata {name!r} is not unique",
        )
    return {
        "n_points": len(points),
        "n_cells": n_cells,
        "n_faces": n_faces,
        "n_internal_faces": n_interior,
        "n_boundary_patches": len(mesh_data["boundary"]),
        **edge_report,
    }


def validate_cell_edge_incidence(mesh_data: MeshData) -> dict[str, int]:
    """Require that every edge of a cell belongs to two of its faces.

    The area vectors of a cell can add up to zero although it is open: a coarse
    face may lack the vertices that finer neighbours put in the middle of its edges.

    Returns
    -------
    dict
        Numbers of open cells and edges, zero for a mesh that passes.
    """
    cell_faces = build_cell_face_csr(
        mesh_data["owners"], mesh_data["neighbours"], mesh_data["n_cells"], mesh_data["n_faces"]
    )
    n_cells, n_edges, first_cell = _open_cells(
        *pack_face_nodes(mesh_data["faces"]), *cell_faces, len(mesh_data["vertex_position"])
    )
    _require(
        n_cells == 0,
        f"Mesh contains cells with non-closed polygon edges: {n_cells} cells, {n_edges} "
        f"unmatched/overused edges; first cell {first_cell}",
    )
    return {"cells_with_unclosed_edges": n_cells, "unclosed_cell_edges": n_edges}


def validate_single_fluid_component(mesh_data: MeshData) -> dict[str, int]:
    """Require that interior faces connect all cells.

    Returns
    -------
    dict
        Numbers of components, one, and of cells.
    """
    n_cells, neighbours = mesh_data["n_cells"], mesh_data["neighbours"]
    owners = mesh_data["owners"][: len(neighbours)]
    graph = coo_matrix(
        (np.ones(len(owners), dtype=np.int8), (owners, neighbours)), shape=(n_cells, n_cells)
    )
    count, component = connected_components(graph, directed=False)
    _require(
        count == 1,
        f"Fluid mesh has {count} disconnected parts; the first cell outside that of cell 0 is "
        f"{int(np.argmax(component != component[0]))}",
    )
    return {"fluid_components": 1, "fluid_cells": n_cells}


# Geometry
@njit(cache=True)
def _face_quality(
    owners: np.ndarray,
    neighbours: np.ndarray,
    face_centre: np.ndarray,
    area_vector: np.ndarray,
    area: np.ndarray,
    weight: np.ndarray,
    connection: np.ndarray,
    cell_centre: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the measures of :class:`MeshQualityReport` of all faces and cells.

    They are the non-orthogonality in degrees, the cosine of the pyramids of
    owner and neighbour (2 where a face has no neighbour), the skewness of the
    interior faces, and the smallest and largest distance from each cell centre
    to its face centres.
    """
    n_cells, n_faces, n_interior = len(cell_centre), len(owners), len(neighbours)
    angle = np.empty(n_faces)
    cosine = np.full((n_faces, 2), 2.0)
    skewness = np.empty(n_interior)
    nearest, farthest = np.full(n_cells, np.inf), np.zeros(n_cells)
    for face in range(n_faces):
        surface, line = row(area_vector, face), row(connection, face)
        projection = dot(surface, line) / (area[face] * np.sqrt(dot(line, line)))
        angle[face] = np.degrees(np.arccos(min(max(projection, -1.0), 1.0)))
        for side in range(2 if face < n_interior else 1):
            cell = neighbours[face] if side else owners[face]
            arm = between(cell_centre, cell, face_centre, face)
            distance = np.sqrt(dot(arm, arm))
            height = -dot(surface, arm) if side else dot(surface, arm)
            cosine[face, side] = height / max(area[face] * distance, _TINY)
            nearest[cell] = min(nearest[cell], distance)
            farthest[cell] = max(farthest[cell], distance)
        if face < n_interior:
            start, end = row(cell_centre, owners[face]), row(cell_centre, neighbours[face])
            squared_offset = squared_length = 0.0
            for axis in range(3):
                foot = (1.0 - weight[face]) * start[axis] + weight[face] * end[axis]
                squared_offset += (face_centre[face, axis] - foot) ** 2
                squared_length += (end[axis] - start[axis]) ** 2
            skewness[face] = np.sqrt(squared_offset) / (np.sqrt(squared_length) + 1.0e-30)
    return angle, cosine, skewness, nearest, farthest


def _largest_ratio(first: np.ndarray, second: np.ndarray) -> float:
    """Return the largest ratio of the larger to the smaller value of each pair."""
    ratio = np.maximum(first, second) / np.maximum(np.minimum(first, second), _TINY)
    return float(np.max(ratio, initial=1.0))


def validate_geometry(mesh_data: MeshData, geo_data: GeometryData) -> MeshQualityReport:
    """Require cells of positive volume around their centres and return their quality.

    Raises
    ------
    MeshValidationError
        If a value is not finite, a volume, area or distance between centres is
        not positive, or a face normal does not point from its owner to its
        neighbour as seen from the line of centres and from both cell centres.
    """
    n_cells, n_faces = mesh_data["n_cells"], mesh_data["n_faces"]
    owners, neighbours = mesh_data["owners"], mesh_data["neighbours"]
    volume, area = geo_data["cell_volume"], geo_data["face_area"]
    area_vector, connection = geo_data["face_area_vector"], geo_data["cell_connection_vector"]
    weight = geo_data["face_interpolation_weight"]
    _require(volume.shape == (n_cells,), "Cell-volume array has the wrong shape")
    _require(area.shape == (n_faces,), "Face-area array has the wrong shape")
    _require(np.all(np.isfinite(volume)), "Mesh cell volumes contain non-finite values")
    _require(np.all(np.isfinite(geo_data["cell_centre"])), "Mesh cell centres are not finite")
    _require(np.all(volume > 0.0), "Mesh contains non-positive cell volumes")
    face_arrays = (area, area_vector, connection, weight, geo_data["face_centre"])
    _require(
        all(np.all(np.isfinite(values)) for values in face_arrays),
        "Mesh face geometry contains non-finite values",
    )
    _require(np.all(area > 0.0), "Mesh contains zero-area faces")
    _require(np.all(np.any(connection, axis=1)), "Mesh contains zero cell-to-cell/face distances")
    # A boundary face with its cell centre on the wrong side would make the
    # diffusion through it negative, so it is checked like an interior face.
    _require(
        np.all(np.einsum("ij,ij->i", area_vector, connection) > 0.0),
        "Face orientation is inconsistent with owner-neighbour/boundary direction",
    )
    angle, cosine, skewness, nearest, farthest = _face_quality(
        owners,
        neighbours,
        geo_data["face_centre"],
        area_vector,
        area,
        weight,
        connection,
        geo_data["cell_centre"],
    )
    _require(np.all(np.isfinite(nearest)), "Mesh cell has no adjacent face")
    inverted = np.count_nonzero(cosine <= 0.0, axis=0)
    for side, count in zip(("owner", "neighbour"), inverted, strict=True):
        _require(count == 0, f"Mesh contains non-positive {side} face pyramids: {count} faces")

    n_interior = len(neighbours)
    owner = owners[:n_interior]
    size = np.cbrt(volume)
    nominal_size = np.asarray(mesh_data.get("cell_sizes", ()), dtype=np.float64)
    # These arrays cover the owned cells, so every cell counts on one rank only.
    condition = geo_data.get("lsq_condition", np.empty(0))
    rank = geo_data.get("lsq_rank", np.empty(0))
    finite_condition = condition[np.isfinite(condition)]
    return {
        "min_volume": float(np.min(volume)),
        "max_volume": float(np.max(volume)),
        "min_face_area": float(np.min(area)),
        "max_non_orthogonality_deg": float(np.max(angle)),
        "p99_non_orthogonality_deg": float(np.quantile(angle, 0.99)),
        "mean_non_orthogonality_deg": float(np.mean(angle)),
        "out_of_bounds_interpolation_weights": int(
            np.count_nonzero((weight[:n_interior] < 0.0) | (weight[:n_interior] > 1.0))
        ),
        "max_skewness": float(np.max(skewness, initial=0.0)),
        "p99_internal_face_skewness": float(np.quantile(skewness, 0.99)) if n_interior else 0.0,
        "max_skewness_face": int(np.argmax(skewness)) if np.any(skewness) else -1,
        "max_aspect_ratio": float(np.max(farthest / np.maximum(nearest, 1.0e-30))),
        "min_owner_face_pyramid_cosine": min(1.0, float(np.min(cosine[:, 0]))),
        "min_neighbour_face_pyramid_cosine": min(1.0, float(np.min(cosine[:, 1]))),
        "inverted_owner_face_pyramids": int(inverted[0]),
        "inverted_neighbour_face_pyramids": int(inverted[1]),
        "max_adjacent_volume_scale_ratio": _largest_ratio(size[owner], size[neighbours]),
        "max_adjacent_cell_size_ratio": (
            _largest_ratio(nominal_size[owner], nominal_size[neighbours])
            if nominal_size.shape == (n_cells,)
            else None
        ),
        "max_lsq_condition": float(np.max(finite_condition)) if finite_condition.size else None,
        "rank_deficient_lsq_cells": int(np.count_nonzero(rank < 3)),
        "svd_lsq_cells": int(np.count_nonzero((rank < 3) | (condition > QR_CONDITION_LIMIT))),
    }


def enforce_quality_thresholds(report: MeshQualityReport, mesh_config: MeshQualityConfig) -> None:
    """Reject a mesh that exceeds one of the configured limits.

    Raises
    ------
    MeshValidationError
        With all exceeded limits.
    """
    measured: dict[str, Any] = dict(report)
    violations = [
        f"{name}={measured[name]:.6g} exceeds configured limit {limit:.6g}"
        for name, limit in asdict(mesh_config).items()
        if limit is not None and measured[name] is not None and measured[name] > limit
    ]
    _require(not violations, "Mesh quality rejection: " + "; ".join(violations))


def validate_cell_area_closure(
    mesh_data: MeshData, geo_data: GeometryData, *, tolerance: float = 1.0e-10
) -> dict[str, float]:
    """Require that the outward area vectors of every cell add up to zero.

    Parameters
    ----------
    mesh_data, geo_data : MeshData, GeometryData
        Mesh and its geometry.
    tolerance : float, default=1e-10
        Largest sum, as a fraction of the area of the cell.

    Returns
    -------
    dict
        The largest fraction found.
    """
    owners, neighbours, n_cells = mesh_data["owners"], mesh_data["neighbours"], mesh_data["n_cells"]
    vectors = geo_data["face_area_vector"]
    columns = np.column_stack((vectors, np.linalg.norm(vectors, axis=1)))
    signs = (-1.0, -1.0, -1.0, 1.0)
    *closure, surface = (
        np.bincount(owners, weights=column, minlength=n_cells)
        + sign * np.bincount(neighbours, weights=column[: len(neighbours)], minlength=n_cells)
        for column, sign in zip(columns.T, signs, strict=True)
    )
    error = np.linalg.norm(closure, axis=0) / np.maximum(surface, _TINY)
    maximum = float(np.max(error, initial=0.0))
    _require(
        maximum <= tolerance,
        f"Cell area-vector closure error {maximum:.6g} exceeds tolerance {tolerance:.6g}",
    )
    return {"max_normalized_area_closure_error": maximum}


# Corners of the faces of a VTK hexahedron, counterclockwise seen from outside.
_HEXAHEDRON_FACES = np.array(
    [(0, 4, 7, 3), (1, 2, 6, 5), (0, 1, 5, 4), (3, 7, 6, 2), (0, 3, 2, 1), (4, 5, 6, 7)]
)
# Smallest height, in m, of a hexahedron that needs no check by VTK, whose own
# tolerance is an absolute distance of 1.2e-7.
_CLEAR_HEIGHT = 1.0e-5
# State bits of VTK's cell validator for intersecting edges and intersecting faces.
_CROSSING = 0x02 | 0x04


@njit(cache=True)
def _hexahedra_are_clear(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Return which hexahedra cannot have crossing edges or faces.

    When the mean of the corners sees every corner triangle of every face from
    inside, the faces cover each direction once, however they are triangulated.
    """
    is_clear = np.zeros(len(corners), dtype=np.bool_)
    for cell in range(len(corners)):
        centre = np.zeros(3)
        for corner in corners[cell]:
            centre += points[corner]
        centre /= 8.0
        height = np.inf
        for face in _HEXAHEDRON_FACES:
            for i in range(4):
                middle = corners[cell, face[i]]
                first = between(points, corners[cell, face[i - 1]], points, middle)
                second = between(points, middle, points, corners[cell, face[(i + 1) % 4]])
                normal = cross(first, second)
                area, length = np.sqrt(dot(normal, normal)), np.sqrt(dot(first, first))
                if area == 0.0 or length == 0.0:
                    height = 0.0
                    break
                outward = (
                    points[middle, 0] - centre[0],
                    points[middle, 1] - centre[1],
                    points[middle, 2] - centre[2],
                )
                height = min(height, dot(normal, outward) / area, area / length, length)
        is_clear[cell] = height > _CLEAR_HEIGHT
    return is_clear


def find_intersecting_cells(grid: pv.UnstructuredGrid) -> np.ndarray:
    """Return the cells whose edges or faces cross, as VTK's cell validator finds them.

    Positive volumes do not exclude such cells. Concave cells are legitimate.

    Parameters
    ----------
    grid : pyvista.UnstructuredGrid
        Cells to check, coordinates in m.

    Returns
    -------
    numpy.ndarray
        Numbers of the cells, ascending.
    """
    is_unsettled = np.ones(grid.n_cells, dtype=bool)
    hexahedra = np.flatnonzero(grid.celltypes == VTK_HEXAHEDRON)
    first_corner = vtk_to_numpy(grid.GetCells().GetOffsetsArray())[hexahedra]
    corners = grid.cell_connectivity[first_corner[:, np.newaxis] + np.arange(8)]
    points = np.ascontiguousarray(grid.points, dtype=np.float64)
    is_unsettled[hexahedra] = ~_hexahedra_are_clear(points, corners.astype(np.int64))

    # The filter interface of the validator evaluates every cell twice in recent VTK versions.
    validator = vtkCellValidator()
    tolerance = validator.GetTolerance()
    cell = vtkGenericCell()
    intersecting = []
    for number in np.flatnonzero(is_unsettled).tolist():
        grid.GetCell(number, cell)
        if int(vtkCellValidator.Check(cell, tolerance)) & _CROSSING:
            intersecting.append(number)
    return np.array(intersecting, dtype=np.int64)


# Body surface
def validate_wall_vertex_conformance(
    mesh_data: MeshData, surface_triangles: np.ndarray, wall_patch_name: str
) -> dict[str, float | int]:
    """Require that every vertex of a wall patch lies on the surface of the body.

    A wall left as a staircase of Cartesian cells has valid volumes, so only
    this check finds it.

    Parameters
    ----------
    mesh_data : MeshData
        Mesh with the patch.
    surface_triangles : numpy.ndarray
        Triangles of the body surface in m, shape ``(n, 3, 3)``.
    wall_patch_name : str
        Patch to check.

    Returns
    -------
    dict
        Number of vertices, their largest and mean distance to the surface and
        the accepted distance, ``1e-8`` times the larger of the body size and 1 m.
    """
    from .surface_classification import SurfaceIndex

    patch = next((item for item in mesh_data["boundary"] if item["name"] == wall_patch_name), None)
    if patch is None:
        raise MeshValidationError(f"Wall patch {wall_patch_name!r} is missing")
    start = patch["start_face"]
    faces = mesh_data["faces"][start : start + patch["n_faces"]]
    _require(len(faces) > 0, f"Wall patch {wall_patch_name!r} has no faces")
    vertices = np.unique(pack_face_nodes(faces)[0])
    triangles = np.asarray(surface_triangles, dtype=np.float64)
    limit = 1.0e-8 * max(float(np.ptp(triangles, axis=(0, 1)).max()), 1.0)
    points = np.asarray(mesh_data["vertex_position"], dtype=np.float64)[vertices]
    _, distances, _ = SurfaceIndex.build(triangles).nearest_points(points)
    maximum = float(distances.max())
    _require(
        maximum <= limit,
        f"Wall patch {wall_patch_name!r} is not conformal to the input surface: maximum vertex "
        f"distance {maximum:.6g} exceeds tolerance {limit:.6g} "
        f"(worst vertex {vertices[np.argmax(distances)]})",
    )
    return {
        "vertex_count": len(vertices),
        "max_vertex_distance": maximum,
        "mean_vertex_distance": float(distances.mean()),
        "tolerance": limit,
    }


def validate_no_fluid_cell_centres_inside_surface(
    cell_centres: np.ndarray, surface_triangles: np.ndarray, tolerance: float = 0.0
) -> dict[str, int | float]:
    """Require that no cell centre lies deeper than ``tolerance`` inside a closed surface.

    The wall faces are flat, so where the surface curves within one of them,
    such as at a rounded leading edge, they cut into the body and a thin wall
    cell can have its centre inside it.

    Parameters
    ----------
    cell_centres : numpy.ndarray
        Centres in m, shape ``(n, 3)``.
    surface_triangles : numpy.ndarray
        Triangles of the surface in m, shape ``(m, 3, 3)``.
    tolerance : float, default=0
        Accepted depth in m.

    Returns
    -------
    dict
        Numbers of centres, of refused and of accepted ones inside, the depth
        in m of the deepest one and the tolerance.
    """
    from .surface_classification import SurfaceIndex

    centres = np.asarray(cell_centres, dtype=np.float64)
    _require(
        centres.ndim == 2 and centres.shape[1] == 3 and np.all(np.isfinite(centres)),
        "cell_centres must have shape (n, 3) and contain finite values",
    )
    _require(
        np.isfinite(tolerance) and tolerance >= 0.0, "tolerance must be finite and non-negative"
    )
    surface = SurfaceIndex.build(np.asarray(surface_triangles, dtype=np.float64))
    inside = np.flatnonzero(surface.is_inside(centres))
    _, depth = surface.indexed_nearest_points(centres[inside])
    deepest = float(np.max(depth, initial=0.0))
    refused = inside[depth > tolerance]
    _require(
        len(refused) == 0,
        f"{len(refused)} fluid-cell centres are inside the input surface by more than "
        f"{tolerance:.3g} m (deepest {deepest:.3g} m); first cell ids {refused[:10].tolist()}",
    )
    return {
        "cell_count": len(centres),
        "inside_count": 0,
        "accepted_inside_count": len(inside),
        "max_accepted_inside_depth": deepest,
        "inside_tolerance": float(tolerance),
    }
