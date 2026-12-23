"""Typed layouts of the native FVM mesh, boundary patch and geometry dictionaries.

The mesh builders create these dictionaries; the solver, assembly and output
layers consume them.  Topology indices (owners, neighbours, cell-face CSR and the
cyclic pairing) are ``int32``; global identifiers keep the width of their
producer and are typed as plain ``np.ndarray``.  Geometric quantities are always
``float64``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NotRequired, TypeAlias, TypedDict

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from scipy import sparse

    from ..core.parallel import ParallelContext
    from ..fields.least_squares import BoundaryStencil
    from .partition import CellPartition

FloatArray: TypeAlias = npt.NDArray[np.float64]

# Cell, face and point indices of a mesh are stored as 32-bit integers.
IndexArray: TypeAlias = npt.NDArray[np.int32]

# ``cell_type_code`` of an 8-node hexahedron (the Gmsh element number)
HEXAHEDRON_CODE = 5

# Face-to-vertex connectivity: a rectangular array for fixed-width faces or one
# index array per face for polyhedral meshes.
FaceVertices: TypeAlias = np.ndarray | list[np.ndarray]


class BoundaryPatchData(TypedDict, total=False):
    """One boundary patch of a native mesh, with its boundary conditions.

    The mesh layer sets the patch range and type; the solver adds the velocity
    and pressure boundary conditions.
    """

    name: str
    start_face: int
    n_faces: int
    type: str
    neighbour_patch: str
    transform: str

    # Velocity boundary condition.
    velocity_type: str
    velocity_value: FloatArray
    velocity_value_field: FloatArray
    normal_velocity_field: FloatArray
    tangential_velocity_normal_gradient_field: FloatArray
    max_removed_normal_gradient_normal_component: float

    # Pressure boundary condition.
    pressure_type: str
    kinematic_pressure_value: float
    fixed_flux_pressure_delta: FloatArray  # ghost minus owner value

    # Outflow faces of freestream and inlet_outlet patches, selected by the solver.
    _freestream_outflow: npt.NDArray[np.bool_]
    _freestream_pressure_outflow: npt.NDArray[np.bool_]


class MeshData(TypedDict):
    """Native face-based FVM mesh.

    Interior faces occupy ``[0, n_interior_faces)``; boundary faces follow,
    grouped by patch.  Vertex coordinates are in mesh length units. Index arrays
    hold ``int32``.
    """

    vertex_position: FloatArray
    faces: FaceVertices
    owners: IndexArray
    neighbours: IndexArray
    boundary: list[BoundaryPatchData]
    n_cells: int
    n_faces: int
    n_interior_faces: int
    n_points: NotRequired[int]

    # Paired cell of every face (cyclic faces only), ``-1`` where a face has none.
    boundary_neighbour_cell: IndexArray

    # Cell-to-face CSR connectivity and cell descriptions.
    cell_face_indices: NotRequired[IndexArray]
    cell_face_offset: NotRequired[IndexArray]
    cell_vertex_indices: NotRequired[np.ndarray]
    cell_type_code: NotRequired[np.ndarray]
    cell_levels: NotRequired[np.ndarray]
    cell_sizes: NotRequired[np.ndarray]
    boundary_layer_index: NotRequired[np.ndarray]

    # Numbers of the local cells, faces and vertices in the whole mesh.
    global_cell_id: NotRequired[np.ndarray]
    global_face_id: NotRequired[np.ndarray]
    global_point_ids: NotRequired[np.ndarray]

    # Coupled (cyclic) boundary pairing.
    boundary_pair_face: NotRequired[IndexArray]

    # Mesh generation record and cache keys (JSON-like metadata).
    mesh_generation: NotRequired[dict[str, Any]]
    meshing_input_hash: NotRequired[str]
    meshing_specification_hash: NotRequired[str]
    global_mesh_hash: NotRequired[str]

    # Partitioned (local rank) mesh.
    global_boundary_names: NotRequired[tuple[str, ...]]
    global_boundary_ranges: NotRequired[dict[str, tuple[int, int]]]
    partition: NotRequired[CellPartition]
    _n_owned: NotRequired[int]
    _visualization_mesh: NotRequired[MeshData]
    _parallel_context: NotRequired[ParallelContext]

    # State of the Cartesian mesher between its stages: the points of the first mesh, the faces
    # of all cells in the order of cfMesh with the position of each cell, and per patch its
    # points with their inner partners.
    _first_points: NotRequired[FloatArray]
    _cell_face_order: NotRequired[tuple[IndexArray, IndexArray]]
    _wrapper_columns: NotRequired[dict[str, tuple[IndexArray, IndexArray]]]

    # Sparsity pattern of the assembled matrices, kept while the topology is unchanged.
    _fvm_csr_pattern: NotRequired[Any]


class GeometryData(TypedDict):
    """Cell and face geometry derived from a :class:`MeshData`.

    Lengths are in mesh units, areas in units^2, volumes in units^3.
    """

    face_centre: FloatArray
    face_area_vector: FloatArray
    face_area: FloatArray
    cell_centre: FloatArray
    cell_volume: FloatArray
    face_interpolation_weight: FloatArray
    cell_connection_vector: FloatArray
    wall_distance: FloatArray

    boundary_translation: NotRequired[FloatArray]

    # Gradient scheme and, for ``lsq``, its operator and the quality of its stencils.
    gradient_scheme: NotRequired[str]
    least_squares_gradient_operator: NotRequired[sparse.csr_matrix]
    lsq_condition: NotRequired[FloatArray]
    lsq_rank: NotRequired[np.ndarray]

    # Stencils of the cells next to boundary faces, kept until the mesh moves.
    _boundary_stencils: NotRequired[dict[tuple[bytes, bool], BoundaryStencil]]


def patch_slices(boundary: BoundaryPatchData, mesh_data: MeshData) -> tuple[slice, slice]:
    """Return the slices of a patch in the face arrays and in the ghost cells of a field."""
    start = boundary["start_face"]
    stop = start + boundary["n_faces"]
    offset = mesh_data["n_cells"] - mesh_data["n_interior_faces"]
    return slice(start, stop), slice(start + offset, stop + offset)
