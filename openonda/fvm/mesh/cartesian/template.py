# SPDX-License-Identifier: GPL-3.0-or-later
"""First mesh of the Cartesian mesher: the octree cells that no surface touches.

As in cfMesh, the leaves that a surface crosses are left out, so that the
boundary of this template lies about one cell away from the box sides and the
bodies. The later steps move it onto them and add a layer of cells. They depend
on the order of the points, the faces and the faces of each cell, which is
therefore the order in which cfMesh creates them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

from numba import prange
import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..data import HEXAHEDRON_CODE, MeshData
from ..progress import mesh_stage
from ..surface_classification import SurfaceIndex
from ..topology import pack_rows, unpack_faces
from ..triangulated_surface import SurfaceBounds, TriangulatedSurface
from .automatic_refinement import refine_automatically
from .boundary_faces import BoundaryFaces
from .config import BoxRefinement, PatchRefinement
from .octree import (
    CHILD_CORNERS,
    FLUID,
    MAX_LEVEL,
    OUTSIDE,
    SURFACE,
    LeafTree,
    Octree,
    halvings_below,
    halvings_in_box,
    leaf_at,
)
from .surface import box_triangles

# Corners x + 2 y + 4 z of each side of a leaf, xmin, xmax, ymin and so on. They run
# around the axis of the side, so that the face vector points along it.
_SIDE_CORNERS = np.array(
    [(0, 2, 6, 4), (1, 3, 7, 5), (0, 4, 5, 1), (2, 6, 7, 3), (0, 1, 3, 2), (4, 5, 7, 6)]
)
# Corners of a hexahedron in the order of VTK.
_HEXAHEDRON_CORNERS = np.array([0, 1, 3, 2, 4, 5, 7, 6])


class _Levels(NamedTuple):
    """Octree levels of the background, the surfaces, the refinements and the finest cells."""

    background: int
    boundary: int
    automatic: int
    patches: dict[str, int]
    boxes: list[int]
    finest: int


def _root_cube(
    domain: SurfaceBounds, cell_size: float, lattice_origin: Sequence[float] | None
) -> tuple[SurfaceBounds, int]:
    """Return the bounds of the root cube in m and the level at which it has the cell size.

    The cube is at least 1.5 times as wide as the box and has its centre. With
    a ``lattice_origin`` it moves down by less than one cell, so that the sides
    of its cells lie on the lattice of cells through that point.
    """
    bounds = np.asarray(domain, dtype=np.float64).reshape(3, 2)
    size = 1.5 * float(np.ptp(bounds, axis=1).max()) + 0.5 * cell_size
    level = 0
    while size / 2**level >= cell_size * (1.0 - 1.0e-15):
        level += 1
    size = cell_size * 2**level
    centre = 0.5 * (bounds[:, 0] + bounds[:, 1])
    lower, upper = centre - 0.5 * size, centre + 0.5 * size
    if lattice_origin is not None:
        origin = np.asarray(lattice_origin, dtype=np.float64)
        lower = origin + cell_size * np.floor((lower - origin) / cell_size + 1.0e-9)
        upper = lower + size
    return tuple(np.column_stack((lower, upper)).ravel().tolist()), level


def _find_levels(
    background: int,
    max_cell_size: float,
    boundary_cell_size: float,
    min_cell_size: float | None,
    box_refinements: Sequence[BoxRefinement],
    patch_refinements: Sequence[PatchRefinement],
    exact_cell_sizes: bool,
) -> _Levels:
    """Return the octree level of each requested cell size."""
    boundary = background + halvings_below(max_cell_size, boundary_cell_size)
    patches = {
        request.patch: background + halvings_below(max_cell_size, request.cell_size)
        for request in patch_refinements
    }
    boxes = [
        background + halvings_in_box(max_cell_size, request.cell_size, exact_cell_sizes)
        for request in box_refinements
    ]
    finest = max([boundary, *patches.values(), *boxes])
    automatic = 0
    if min_cell_size is not None:
        automatic = background + halvings_below(max_cell_size, min_cell_size)
        if automatic > boundary:
            # The automatic refinement also splits leaves of its own level beside the chosen ones.
            finest = max(finest, automatic) + 1
    if finest > MAX_LEVEL:
        raise ValueError(
            f"The requested sizes need {finest} octree levels below the root cube, more than "
            f"the {MAX_LEVEL} that the lattice numbers hold. Raise the finest cell size or "
            "lower the background size"
        )
    return _Levels(background, boundary, automatic, patches, boxes, finest)


class _FluidRegion:
    """The box without the bodies.

    Parameters
    ----------
    domain : tuple of float
        Bounds of the box in m.
    bodies : sequence of SurfaceIndex
        Surfaces of the bodies.
    """

    def __init__(self, domain: SurfaceBounds, bodies: Sequence[SurfaceIndex]) -> None:
        self.lower, self.upper = np.asarray(domain, dtype=np.float64).reshape(3, 2).T
        self.bodies = bodies

    def is_near(self, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        """Return which boxes reach into the box."""
        return np.all((upper > self.lower) & (lower < self.upper), axis=1)

    def meets_surface(self, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        """Return which boxes meet or touch a side of the box or a body."""
        overlaps = np.all((lower <= self.upper) & (upper >= self.lower), axis=1)
        is_across = ((lower <= self.lower) & (upper >= self.lower)) | (
            (lower <= self.upper) & (upper >= self.upper)
        )
        meets = overlaps & np.any(is_across, axis=1)
        for body in self.bodies:
            others = np.flatnonzero(~meets)
            meets[others] = body.meets_boxes(lower[others], upper[others])
        return meets

    def kinds(self, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        """Return the kinds of octree leaves; the centre tells fluid from outside."""
        kind = np.where(self.meets_surface(lower, upper), SURFACE, OUTSIDE)
        centre = 0.5 * (lower + upper)
        is_inside = np.all((centre > self.lower) & (centre < self.upper), axis=1)
        kind[is_inside & (kind == OUTSIDE)] = FLUID
        for body in self.bodies:
            fluid = np.flatnonzero(kind == FLUID)
            kind[fluid[body.contains(centre[fluid])]] = OUTSIDE
        return kind


# Faces
@njit(cache=True, parallel=True)
def _leaves_across(tree: LeafTree) -> np.ndarray:
    """Return, for each side of each leaf, the leaf across if a face is created there, else -1.

    Each face separates a fluid leaf from a fluid or a surface leaf. It is a
    whole side of the finer one. Between leaves of one size it is created from
    the fluid one, or from the first of two fluid ones.
    """
    leaves = tree.leaves
    across = np.full((len(leaves), 6), -1, dtype=np.int32)
    for leaf in prange(len(leaves)):
        level, is_fluid = leaves[leaf, 4], leaves[leaf, 5] == FLUID
        for side in range(6):
            x, y, z, width = leaves[leaf, 0], leaves[leaf, 1], leaves[leaf, 2], leaves[leaf, 3]
            step = width if side % 2 else -1
            if side < 2:
                x += step
            elif side < 4:
                y += step
            else:
                z += step
            other = leaf_at(tree, x, y, z)
            if other < 0 or leaves[other, 4] > level:
                continue
            is_other_fluid = leaves[other, 5] == FLUID
            is_first = leaves[other, 4] < level or not is_other_fluid or other > leaf
            if (is_fluid and is_first) or (is_other_fluid and leaves[other, 4] < level):
                across[leaf, side] = other
    return across


class _Faces(NamedTuple):
    """Faces in the order of their creation.

    Attributes
    ----------
    leaf, side : numpy.ndarray
        Leaf and its side that form each face.
    other : numpy.ndarray
        Leaf across that side.
    below, above : numpy.ndarray
        Cell on the lower and on the upper side along the axis, -1 for none.
    order : numpy.ndarray
        Faces in the order of the mesh, the interior ones first.
    n_interior : int
        Number of faces between two cells.
    """

    leaf: np.ndarray
    side: np.ndarray
    other: np.ndarray
    below: np.ndarray
    above: np.ndarray
    order: np.ndarray
    n_interior: int


def _create_faces(tree: LeafTree) -> _Faces:
    """Return the faces between the fluid leaves and around them."""
    is_fluid = tree.leaves[:, 5] == FLUID
    cell = np.where(is_fluid, np.cumsum(is_fluid) - 1, -1)
    across = _leaves_across(tree)
    leaf, side = np.nonzero(across >= 0)
    other = across[leaf, side].astype(np.int64)
    is_upper = side % 2 == 1
    below = np.where(is_upper, cell[leaf], cell[other])
    above = np.where(is_upper, cell[other], cell[leaf])

    # The interior faces follow the owner, the axis and the neighbour.
    is_interior = (below >= 0) & (above >= 0)
    interior = np.flatnonzero(is_interior)
    interior = interior[np.lexsort((above[interior], side[interior] // 2, below[interior]))]
    # cfMesh brings the interior faces to the front by exchanging the first boundary face
    # there with the first interior face behind, and so on. The boundary faces end up in
    # this order.
    n_interior = len(interior)
    created = np.arange(len(leaf))
    behind = n_interior + np.flatnonzero(is_interior[n_interior:])
    created[behind] = np.flatnonzero(~is_interior[:n_interior])
    order = np.concatenate((interior, created[n_interior:]))
    return _Faces(leaf, side, other, below, above, order, n_interior)


def _node_numbers(tree: LeafTree, leaves: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Return the lattice numbers of corners ``x + 2 y + 4 z`` of leaves, one row per leaf."""
    position = tree.leaves[leaves, np.newaxis, :3]
    position = position + CHILD_CORNERS[corners] * tree.leaves[leaves, 3][:, None, None]
    stride = 2**tree.max_level + 1
    return position[..., 0] + stride * (position[..., 1] + stride * position[..., 2])


def _face_nodes(tree: LeafTree, faces: _Faces) -> tuple[np.ndarray, np.ndarray]:
    """Return the lattice numbers of the vertices of the faces in mesh order, and their number.

    A vertex of a smaller face in the middle of an edge is a vertex of the
    larger face too.
    """
    corners = _SIDE_CORNERS[faces.side[faces.order]]
    # The boundary faces point out of the fluid. A turned face keeps its first vertex.
    is_turned = faces.below[faces.order] < 0
    corners[is_turned] = corners[is_turned][:, [0, 3, 2, 1]]
    nodes = _node_numbers(tree, faces.leaf[faces.order], corners)
    # The sum of the numbers is odd at the ends of an edge of the finest length.
    double_middle = nodes + np.roll(nodes, -1, axis=1)
    middle = double_middle // 2
    is_vertex = np.isin(middle, nodes) & (double_middle % 2 == 0)
    rows = np.stack((nodes, np.where(is_vertex, middle, -1)), axis=2).reshape(len(nodes), 8)
    return rows[rows >= 0], 4 + np.count_nonzero(is_vertex, axis=1)


# Points
def _number_points(
    tree: LeafTree, root_box: SurfaceBounds, faces: _Faces, nodes: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Number the vertices of the faces and return their coordinates.

    cfMesh numbers them leaf after leaf, and computes them anew in each leaf,
    with its corners moved outward by a rounding error. The last leaf counts.

    Returns
    -------
    sorted_nodes : numpy.ndarray
        Lattice numbers of the vertices, ascending.
    number : numpy.ndarray
        Number of the point at each of these.
    points : numpy.ndarray
        Coordinates of the points in m.
    """
    has_vertices = tree.leaves[:, 5] == FLUID
    has_vertices[faces.leaf] = has_vertices[faces.other] = True
    leaves = np.flatnonzero(has_vertices)
    corner_nodes = _node_numbers(tree, leaves, np.arange(8)[np.newaxis]).ravel()
    sorted_nodes = np.unique(nodes)
    place = np.minimum(np.searchsorted(sorted_nodes, corner_nodes), len(sorted_nodes) - 1)
    used = np.flatnonzero(sorted_nodes[place] == corner_nodes)
    first, last = np.empty((2, len(sorted_nodes)), dtype=np.int64)
    first[place[used[::-1]]] = used[::-1]
    last[place[used]] = used
    order = np.argsort(first)
    number = np.empty_like(order)
    number[order] = np.arange(len(order))

    rows = tree.leaves[leaves[last[order] // 8]]
    lower, upper = np.asarray(root_box).reshape(3, 2).T
    width = (upper - lower) / 2.0 ** rows[:, 4:5]
    tolerance = 1.0e-15 * (upper - lower)
    corner = lower + width * (rows[:, :3] // rows[:, 3:4])
    is_upper = CHILD_CORNERS[last[order] % 8] == 1
    points = np.where(is_upper, corner + width + tolerance, corner - tolerance)
    return sorted_nodes, number, points


def _extract_mesh(tree: LeafTree, root_box: SurfaceBounds) -> MeshData:
    """Return the mesh of the fluid leaves, with one boundary patch."""
    faces = _create_faces(tree)
    nodes, n_nodes = _face_nodes(tree, faces)
    sorted_nodes, number, points = _number_points(tree, root_box, faces, nodes)

    def point_numbers(nodes: np.ndarray) -> np.ndarray:
        return number[np.searchsorted(sorted_nodes, nodes)].astype(np.int32)

    below, above = faces.below[faces.order], faces.above[faces.order]
    position = np.empty_like(faces.order)
    position[faces.order] = np.arange(len(position))
    fluid = np.flatnonzero(tree.leaves[:, 5] == FLUID)
    # Each cell lists its faces in the order of their creation.
    cells = np.column_stack((faces.below, faces.above)).ravel()
    sides = np.flatnonzero(cells >= 0)
    face_points = point_numbers(nodes)
    level = tree.leaves[fluid, 4].astype(np.int8)
    return {
        "vertex_position": points,
        "faces": unpack_faces(face_points, np.concatenate(([0], np.cumsum(n_nodes)))),
        "owners": np.where(below >= 0, below, above).astype(np.int32),
        "neighbours": above[: faces.n_interior].astype(np.int32),
        "boundary": [
            {
                "name": "defaultFaces",
                "start_face": faces.n_interior,
                "n_faces": len(faces.order) - faces.n_interior,
                "type": "patch",
            }
        ],
        "n_cells": len(fluid),
        "n_faces": len(faces.order),
        "n_interior_faces": faces.n_interior,
        "n_points": len(points),
        "cell_levels": level,
        "cell_sizes": (root_box[1] - root_box[0]) / np.power(2.0, level),
        "cell_vertex_indices": point_numbers(
            _node_numbers(tree, fluid, _HEXAHEDRON_CORNERS[np.newaxis])
        ),
        "cell_type_code": np.full(len(fluid), HEXAHEDRON_CODE, dtype=np.int32),
        "_cell_face_order": pack_rows(cells[sides], position[sides // 2], len(fluid)),
        "mesh_generation": {
            "coarse_faces_with_hanging_perimeter_points": int(np.count_nonzero(n_nodes > 4)),
        },
    }


def validate_first_boundary(mesh_data: MeshData) -> None:
    """Require a boundary of the first mesh to which a layer of cells can be added.

    Raises
    ------
    ValueError
        If two parts of the boundary touch at an edge, or two of its faces
        share more than one edge.
    """
    boundary = BoundaryFaces.of(mesh_data)
    pairs = np.sort(np.column_stack(boundary.faces_beside_edges()), axis=1)
    pairs, n_edges = np.unique(pairs, axis=0, return_counts=True)
    if np.any(n_edges > 1):
        face = pairs[n_edges > 1][0, 0]
        centre = mesh_data["vertex_position"][boundary.nodes_of(face)].mean(axis=0)
        raise ValueError(
            f"Two boundary faces of the first mesh share several edges near {centre}; "
            "use smaller cells there"
        )


def build_template(
    *,
    domain: SurfaceBounds,
    side_names: Sequence[str],
    bodies: Sequence[TriangulatedSurface],
    body_names: Sequence[str],
    max_cell_size: float,
    boundary_cell_size: float,
    min_cell_size: float | None = None,
    box_refinements: Sequence[BoxRefinement] = (),
    patch_refinements: Sequence[PatchRefinement] = (),
    exact_cell_sizes: bool = False,
    lattice_origin: Sequence[float] | None = None,
) -> tuple[MeshData, LeafTree]:
    """Build the octree and the mesh of its fluid leaves.

    Parameters
    ----------
    domain : tuple of float
        Bounds of the box in m.
    side_names : sequence of str
        Patch of each side of the box, in the order xmin, xmax, ymin, ymax, zmin, zmax.
    bodies : sequence of TriangulatedSurface
        Closed surfaces of the bodies.
    body_names : sequence of str
        Patch of each body.
    max_cell_size : float
        Size of the background cells in m.
    boundary_cell_size : float
        Largest size of the leaves that a surface crosses, in m.
    min_cell_size : float, optional
        Smallest size in m of the automatic refinement, which there is none of by default.
    box_refinements : sequence of BoxRefinement
        Boxes with smaller cells.
    patch_refinements : sequence of PatchRefinement
        Patches with their own cell size at the surface.
    exact_cell_sizes : bool, default=False
        Whether the cells in a box may have the requested size. By default they
        are smaller, as in cfMesh.
    lattice_origin : sequence of float, optional
        Point in m on the lattice of background cells with which the octree is
        aligned. By default the centre of the box is the centre of the octree.

    Returns
    -------
    mesh_data : MeshData
        The mesh of the fluid leaves.
    tree : LeafTree
        All leaves of the octree.
    """
    root_box, background = _root_cube(domain, max_cell_size, lattice_origin)
    levels = _find_levels(
        background,
        max_cell_size,
        boundary_cell_size,
        min_cell_size,
        box_refinements,
        patch_refinements,
        exact_cell_sizes,
    )
    body_indices = [SurfaceIndex(body.triangles) for body in bodies]
    region = _FluidRegion(domain, body_indices)
    thickness = {request.patch: request.thickness for request in patch_refinements}
    patch_surfaces = [
        *zip(side_names, box_triangles(domain), strict=True),
        *zip(body_names, body_indices, strict=True),
    ]
    refined_patches = [
        (
            surface if isinstance(surface, SurfaceIndex) else SurfaceIndex(surface),
            levels.patches[name],
            thickness[name],
        )
        for name, surface in patch_surfaces
        if name in levels.patches
    ]

    def first_level(lower: np.ndarray, upper: np.ndarray, level: np.ndarray) -> np.ndarray:
        """Return the level of the background, the surfaces and the patch layers."""
        is_near = region.is_near(lower, upper)
        target = np.where(is_near, levels.background, -1)
        fine = np.flatnonzero(is_near & (level >= levels.background))
        meets = region.meets_surface(lower[fine], upper[fine])
        target[fine[meets]] = levels.boundary
        for surface, patch_level, reach in refined_patches:
            tested = fine if reach > 0.0 else fine[meets]
            is_local = surface.meets_boxes(lower[tested] - reach, upper[tested] + reach)
            target[tested[is_local]] = np.maximum(target[tested[is_local]], patch_level)
        return target

    history: dict[str, list[int]] = {}
    with mesh_stage("octree refinement") as progress:
        lower = np.array(root_box[::2])
        octree = Octree(lower, root_box[1] - root_box[0], levels.finest, region.kinds, first_level)
        octree.balance()
        progress.details(leaves=len(octree.leaves), maximum_level=levels.finest)
    if levels.automatic > levels.boundary:
        with mesh_stage("automatic surface refinement") as progress:
            groups = [
                *patch_surfaces[:6],
                *zip(body_names, (body.triangles for body in bodies), strict=True),
            ]
            history = refine_automatically(octree, groups, levels.automatic)
            progress.details(leaves=len(octree.leaves))
    with mesh_stage("box and near-surface refinement") as progress:
        octree.refine_boxes([request.bounds for request in box_refinements], levels.boxes)
        n_refined = octree.refine_at_surface()
        progress.details(leaves=len(octree.leaves), refined=n_refined)
    if not np.any(octree.leaves[:, 5] == FLUID):
        raise ValueError(
            "No octree leaf lies in the fluid without touching a surface; lower max_cell_size"
        )
    with mesh_stage("template extraction") as progress:
        mesh_data = _extract_mesh(octree.tree, root_box)
        progress.details(
            cells=mesh_data["n_cells"], faces=mesh_data["n_faces"], points=mesh_data["n_points"]
        )
    mesh_data["mesh_generation"].update(
        {
            "root_box": root_box,
            "global_refinement_level": levels.background,
            "boundary_refinement_level": levels.boundary,
            "surface_patch_refinement_levels": levels.patches,
            "surface_patch_layer_thickness": {
                name: value for name, value in thickness.items() if value > 0.0
            },
            "finest_cell_size": octree.tree.size,
            "near_data_coarse_leaves_refined": n_refined,
            "automatic_refinement": history,
        }
    )
    return mesh_data, octree.tree
