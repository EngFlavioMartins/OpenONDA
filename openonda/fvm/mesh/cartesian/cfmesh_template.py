# SPDX-License-Identifier: GPL-3.0-or-later
"""cfMesh-compatible Cartesian template generation.

The first cfMesh workflow checkpoint is not body-conformal.  It is extracted
from the octree after every leaf intersected by the input surface has been
classified as a data box and excluded.  Consequently its temporary boundary
lies one leaf away from the real geometry.  Later workflow stages project that
boundary and add wrapper cells.

This module reproduces that deliberately intermediate topology.  It is kept
separate from projection and optimisation so differential tests can stop at
the first stage that disagrees.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence

import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..data import HEXAHEDRON_CODE, BoundaryPatchData, MeshData
from ..progress import mesh_stage
from ..surface_classification import SurfaceIndex
from ..topology import last_key_matches
from ..triangulated_surface import SurfaceBounds, TriangulatedSurface
from .cfmesh_automatic_refinement import AutomaticSurface, automatic_refinement
from .cfmesh_octree import (
    _find_leaf,
    balance_leaves,
    object_additional_level,
    refine_near_data,
    refine_objects,
    split_leaves,
)
from .config import BoxRefinement, PatchRefinement
from .surface import box_triangles

# The lattice position of a leaf is packed into one int64 as ``x + n * (y + n * z)`` with
# ``n`` at most ``2**level + 1``; three such factors fit in 63 bits up to level 20.
MAX_OCTREE_LEVEL = 20

# Kinds of leaves: outside the fluid, a cell of the mesh, and one that a surface
# crosses. A leaf that may still be split has none yet.
_OUTSIDE, _FLUID, _SURFACE, _UNDECIDED = 0, 1, 2, -1


def _additional_level(max_cell_size: float, requested: float) -> int:
    """Return cfMesh's first dyadic level whose size does not exceed a request."""
    level = 0
    while max_cell_size / (2**level) > requested:
        level += 1
    return level


def _root_cube(
    domain: SurfaceBounds,
    max_cell_size: float,
    lattice_spacing: float | None = None,
    lattice_origin: Sequence[float] | None = None,
) -> tuple[SurfaceBounds, int]:
    """Reproduce ``setRootCubeSizeAndRefParameters`` for the outer surface.

    cfMesh first creates a cube 1.5 times wider than the surface bounds, adds
    half a requested cell to that sizing calculation, and then chooses a
    power-of-two cube whose level cell size is exactly ``max_cell_size``.

    With ``lattice_spacing`` (m), the cube's lower corner is moved down onto the
    lattice ``lattice_origin + k * lattice_spacing`` (origin zero by default), so
    that every leaf face at or below the global level lies on such a plane. The
    cube keeps its size and still contains the domain: the shift is below one
    spacing while the cube exceeds the domain by a quarter of its extent on each
    side.
    """
    lower = np.asarray(domain[::2], dtype=np.float64)
    upper = np.asarray(domain[1::2], dtype=np.float64)
    centre = 0.5 * (lower + upper)
    size = 1.5 * float((upper - lower).max()) + 0.5 * max_cell_size
    global_level = 0
    while size / (2**global_level) >= max_cell_size * (1.0 - 1.0e-15):
        global_level += 1
    root_size = max_cell_size * (2**global_level)
    root_lower = centre - 0.5 * root_size
    root_upper = centre + 0.5 * root_size
    if lattice_spacing is not None:
        origin = np.zeros(3) if lattice_origin is None else np.asarray(lattice_origin, float)
        root_lower = origin + lattice_spacing * np.floor(
            (root_lower - origin) / lattice_spacing + 1.0e-9
        )
        root_upper = root_lower + root_size
    bounds = tuple(
        float(value) for axis in range(3) for value in (root_lower[axis], root_upper[axis])
    )
    return bounds, global_level


def _boxes_touch_domain_sides(
    lower: np.ndarray,
    upper: np.ndarray,
    domain_lower: np.ndarray,
    domain_upper: np.ndarray,
) -> np.ndarray:
    """Whether each box, given by the corners ``(n, 3)``, meets or touches a side of the domain."""
    result = np.zeros(len(lower), dtype=bool)
    for axis in range(3):
        touches = (
            (lower[:, axis] <= domain_lower[axis]) & (domain_lower[axis] <= upper[:, axis])
        ) | ((lower[:, axis] <= domain_upper[axis]) & (domain_upper[axis] <= upper[:, axis]))
        for other in range(3):
            if other != axis:
                touches &= (upper[:, other] >= domain_lower[other]) & (
                    lower[:, other] <= domain_upper[other]
                )
        result |= touches
    return result


def _seed_leaves(
    root_lower: np.ndarray,
    finest_size: float,
    domain: tuple[np.ndarray, np.ndarray],
    surfaces: Sequence[SurfaceIndex],
    local: Sequence[tuple[SurfaceIndex, int, float]],
    levels: tuple[int, int, int],
    classify: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Split the root cube to the level that each place asks for.

    Parameters
    ----------
    root_lower : numpy.ndarray
        Lower corner of the root cube in m.
    finest_size : float
        Edge length of the finest cells in m.
    domain : tuple of numpy.ndarray
        Lower and upper corner of the box in m.
    surfaces : sequence of SurfaceIndex
        Surfaces of the bodies.
    local : sequence of tuple
        Surface, level and thickness in m of each layer of a patch with its own
        size. All leaves within the thickness get the level.
    levels : tuple of int
        Level of the background, of the leaves that a surface crosses, and of
        the finest cells.
    classify : callable
        Adds the kind to leaves ``(x, y, z, width, level)``.

    Returns
    -------
    numpy.ndarray
        Rows ``(x, y, z, width, level, kind)`` in Morton order. Leaves outside
        the box are not split.
    """
    background, boundary, finest = levels
    records = np.array([[0, 0, 0, 2**finest, 0, _UNDECIDED]], dtype=np.int64)
    while len(pending := np.flatnonzero(records[:, 5] == _UNDECIDED)):
        leaves = records[pending, :5]
        lower = root_lower + finest_size * leaves[:, :3]
        upper = root_lower + finest_size * (leaves[:, :3] + leaves[:, 3:4])
        is_near = np.all((upper > domain[0]) & (lower < domain[1]), axis=1)
        target = np.full(len(leaves), background)
        fine = np.flatnonzero(is_near & (leaves[:, 4] >= background))
        meets = _boxes_touch_domain_sides(lower[fine], upper[fine], *domain)
        for surface in surfaces:
            meets |= surface.meets_boxes(lower[fine], upper[fine])
        target[fine[meets]] = boundary
        for surface, level, thickness in local:
            tested = fine if thickness > 0.0 else fine[meets]
            is_local = surface.meets_boxes(lower[tested] - thickness, upper[tested] + thickness)
            target[tested[is_local]] = np.maximum(target[tested[is_local]], level)

        is_split = is_near & (leaves[:, 4] < target)
        is_done = is_near & ~is_split
        records[pending[~is_near], 5] = _OUTSIDE
        records[pending[is_done]] = classify(leaves[is_done])
        records = split_leaves(
            records,
            np.isin(np.arange(len(records)), pending[is_split]),
            lambda children: np.column_stack((children, np.full(len(children), _UNDECIDED))),
        )
    return records


def _classify_leaves(
    children: np.ndarray,
    *,
    root_lower: np.ndarray,
    finest_size: float,
    domain_lower: np.ndarray,
    domain_upper: np.ndarray,
    surface_indices: Sequence[SurfaceIndex],
) -> np.ndarray:
    """Append the kind to new leaves ``(x, y, z, width, level)``.

    A leaf touching a domain side or an input surface carries surface data
    (2); otherwise it is a mesh leaf (1) if its centre lies inside the domain
    and outside every surface, and an outside leaf (0) if not. The tests are
    those of one leaf at a time, applied to all leaves at once.
    """
    xyz = children[:, :3]
    lower = root_lower + finest_size * xyz.astype(np.float64)
    upper = root_lower + finest_size * (xyz + children[:, 3:4]).astype(np.float64)
    intersects = _boxes_touch_domain_sides(lower, upper, domain_lower, domain_upper)
    for index in surface_indices:
        pending = np.flatnonzero(~intersects)
        intersects[pending] = index.meets_boxes(lower[pending], upper[pending])
    centre = 0.5 * (lower + upper)
    in_domain = np.all(centre > domain_lower, axis=1) & np.all(centre < domain_upper, axis=1)
    in_object = np.zeros(len(children), dtype=bool)
    for index in surface_indices:
        pending = np.flatnonzero(~intersects & in_domain & ~in_object)
        in_object[pending] = index.contains(centre[pending])
    is_fluid = in_domain & ~in_object
    kind = np.where(intersects, _SURFACE, np.where(is_fluid, _FLUID, _OUTSIDE))
    return np.column_stack((children, kind)).astype(np.int64)


@njit(cache=True, fastmath=False)
def _write_face_ring(
    rings: np.ndarray,
    row: int,
    axis: int,
    coordinate: int,
    a0: int,
    a1: int,
    b0: int,
    b1: int,
    stride: int,
    positive: bool,
) -> None:
    """Encode one axis-aligned face ring with outward orientation into ``rings[row]``.

    Lattice points are coded ``x + stride * (y + stride * z)``. cfMesh
    reverses a negative face while retaining its first cube vertex. The
    starting vertex matters to its finite-iteration surface optimizer even
    though cyclic rotations are topologically equivalent.
    """
    if axis == 0:
        r0 = coordinate + stride * (a0 + stride * b0)
        r1 = coordinate + stride * (a1 + stride * b0)
        r2 = coordinate + stride * (a1 + stride * b1)
        r3 = coordinate + stride * (a0 + stride * b1)
    elif axis == 1:
        r0 = a0 + stride * (coordinate + stride * b0)
        r1 = a0 + stride * (coordinate + stride * b1)
        r2 = a1 + stride * (coordinate + stride * b1)
        r3 = a1 + stride * (coordinate + stride * b0)
    else:
        r0 = a0 + stride * (b0 + stride * coordinate)
        r1 = a1 + stride * (b0 + stride * coordinate)
        r2 = a1 + stride * (b1 + stride * coordinate)
        r3 = a0 + stride * (b1 + stride * coordinate)
    rings[row, 0] = r0
    rings[row, 2] = r2
    if positive:
        rings[row, 1] = r1
        rings[row, 3] = r3
    else:
        rings[row, 1] = r3
        rings[row, 3] = r1


@njit(cache=True, fastmath=False)
def _face_neighbours(
    lookup: dict,
    axis: int,
    coordinate: int,
    a0: int,
    b0: int,
    width: int,
    max_level: int,
    found: np.ndarray,
) -> int:
    """Distinct leaves across a face, sampled at its quarter points; their count.

    The leaves are stored in ``found`` in sampling order.
    """
    count = 0
    samples = 1 if width == 1 else 2
    for i in range(samples):
        a = a0 if width == 1 else (a0 + width // 4 if i == 0 else a0 + (3 * width) // 4)
        for j in range(samples):
            b = b0 if width == 1 else (b0 + width // 4 if j == 0 else b0 + (3 * width) // 4)
            if axis == 0:
                leaf = _find_leaf(lookup, coordinate, a, b, max_level, max_level)
            elif axis == 1:
                leaf = _find_leaf(lookup, a, coordinate, b, max_level, max_level)
            else:
                leaf = _find_leaf(lookup, a, b, coordinate, max_level, max_level)
            if leaf < 0:
                continue
            duplicate = False
            for k in range(count):
                if found[k] == leaf:
                    duplicate = True
            if not duplicate:
                found[count] = leaf
                count += 1
    return count


@njit(cache=True, fastmath=False)
def _face_frame(
    x0: int, y0: int, z0: int, width: int, axis: int
) -> tuple[int, int, int, int, int, int]:
    """Lower and upper face coordinates along ``axis`` and the tangential extents."""
    if axis == 0:
        return x0, x0 + width, y0, y0 + width, z0, z0 + width
    if axis == 1:
        return y0, y0 + width, x0, x0 + width, z0, z0 + width
    return z0, z0 + width, x0, x0 + width, y0, y0 + width


@njit(cache=True, fastmath=False)
def _grown(array: np.ndarray) -> np.ndarray:
    """Return a copy of ``array`` with more rows."""
    result = np.empty((2 * len(array) + 16,) + array.shape[1:], dtype=array.dtype)
    result[: len(array)] = array
    return result


@njit(cache=True, fastmath=False)
def _finer_data_leaves(
    octree_lookup: dict,
    octree_leaves: np.ndarray,
    axis: int,
    coordinate: int,
    a0: int,
    b0: int,
    width: int,
    level: int,
    fluid_count: int,
    fluid_level: int,
    max_level: int,
    found: np.ndarray,
) -> int:
    """Surface-data leaves finer than a fluid leaf's side, across it; their count.

    cfMesh creates a boundary face from each of them towards the coarser fluid
    leaf, so the side is covered by their faces, not by one face of its own.
    ``fluid_count`` fluid leaves were found across, the first of ``fluid_level``.
    """
    if width == 1 or fluid_count == 4 or (fluid_count == 1 and fluid_level <= level):
        return 0
    count = _face_neighbours(octree_lookup, axis, coordinate, a0, b0, width, max_level, found)
    n_data = 0
    for k in range(count):
        leaf = found[k]
        if octree_leaves[leaf, 4] > level and octree_leaves[leaf, 5] == 2:
            found[n_data] = leaf
            n_data += 1
    return n_data


@njit(cache=True, fastmath=False)
def _template_faces_kernel(
    leaves: np.ndarray, octree_leaves: np.ndarray, max_level: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Interior and boundary faces of the fluid leaves, in cfMesh's visiting order.

    Each leaf visits its xmin, xmax, ymin, ymax, zmin, zmax sides. A side with
    no fluid leaf across is a boundary face; the upper side of a leaf gives an
    interior face towards every leaf across, in increasing leaf order, each
    clipped to the smaller of the two leaves. Where finer surface-data leaves of
    ``octree_leaves`` lie across a side, each gives the boundary face clipped to
    it instead. The last array names the first leaf pair more than one level
    apart, or holds -1.
    """
    n_cells = len(leaves)
    lookup = {(leaves[i, 4], leaves[i, 0], leaves[i, 1], leaves[i, 2]): i for i in range(n_cells)}
    octree_lookup = {
        (octree_leaves[i, 4], octree_leaves[i, 0], octree_leaves[i, 1], octree_leaves[i, 2]): i
        for i in range(len(octree_leaves))
    }
    stride = (1 << max_level) + 1
    interior = np.empty((4 * n_cells + 16, 4), dtype=np.int64)
    owners = np.empty(len(interior), dtype=np.int64)
    neighbours = np.empty(len(interior), dtype=np.int64)
    boundary = np.empty((n_cells + 16, 4), dtype=np.int64)
    boundary_owners = np.empty(len(boundary), dtype=np.int64)
    unbalanced = np.full(2, -1, dtype=np.int64)
    found = np.empty(4, dtype=np.int64)
    across = np.empty(4, dtype=np.int64)
    n_interior = 0
    n_boundary = 0
    for owner in range(n_cells):
        x0, y0, z0, width, level = leaves[owner, :5]
        for axis in range(3):
            lower, upper, a0, a1, b0, b1 = _face_frame(x0, y0, z0, width, axis)
            for positive in (False, True):
                side = upper if positive else lower
                query = upper if positive else lower - 1
                count = _face_neighbours(lookup, axis, query, a0, b0, width, max_level, found)
                n_data = _finer_data_leaves(
                    octree_lookup,
                    octree_leaves,
                    axis,
                    query,
                    a0,
                    b0,
                    width,
                    level,
                    count,
                    leaves[found[0], 4] if count else level,
                    max_level,
                    across,
                )
                for k in range(n_data):
                    nx0, ny0, nz0, n_width = octree_leaves[across[k], :4]
                    _n_lower, _n_upper, c0, c1, d0, d1 = _face_frame(nx0, ny0, nz0, n_width, axis)
                    if n_boundary == len(boundary):
                        boundary = _grown(boundary)
                        boundary_owners = _grown(boundary_owners)
                    _write_face_ring(
                        boundary, n_boundary, axis, side, c0, c1, d0, d1, stride, positive
                    )
                    boundary_owners[n_boundary] = owner
                    n_boundary += 1
                if count == 0 and n_data == 0:
                    if n_boundary == len(boundary):
                        boundary = _grown(boundary)
                        boundary_owners = _grown(boundary_owners)
                    _write_face_ring(
                        boundary, n_boundary, axis, side, a0, a1, b0, b1, stride, positive
                    )
                    boundary_owners[n_boundary] = owner
                    n_boundary += 1
            # ``count`` and ``found`` still hold the fluid leaves across the upper side.
            if count == 0:
                continue
            ordered = np.sort(found[:count])
            for neighbour in ordered:
                nx0, ny0, nz0, n_width, n_level = leaves[neighbour, :5]
                if abs(level - n_level) > 1:
                    unbalanced[0] = owner
                    unbalanced[1] = neighbour
                    return (
                        interior[:n_interior],
                        owners[:n_interior],
                        neighbours[:n_interior],
                        boundary[:n_boundary],
                        boundary_owners[:n_boundary],
                        unbalanced,
                    )
                _n_lower, _n_upper, c0, c1, d0, d1 = _face_frame(nx0, ny0, nz0, n_width, axis)
                if n_interior == len(interior):
                    interior = _grown(interior)
                    owners = _grown(owners)
                    neighbours = _grown(neighbours)
                _write_face_ring(
                    interior,
                    n_interior,
                    axis,
                    upper,
                    max(a0, c0),
                    min(a1, c1),
                    max(b0, d0),
                    min(b1, d1),
                    stride,
                    True,
                )
                owners[n_interior] = owner
                neighbours[n_interior] = neighbour
                n_interior += 1
    return (
        interior[:n_interior],
        owners[:n_interior],
        neighbours[:n_interior],
        boundary[:n_boundary],
        boundary_owners[:n_boundary],
        unbalanced,
    )


def _extract_topology(
    leaves: np.ndarray, octree_leaves: np.ndarray, max_level: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[BoundaryPatchData], np.ndarray]:
    """Native faces of the already-classified fluid leaves.

    cfMesh extracts the template in its root cube, not the requested fluid
    box: its outer sides and the faces towards excluded surface leaves all
    form the one temporary ``defaultFaces`` patch. ``octree_leaves`` holds every
    classified leaf, so that finer surface-data leaves across a fluid side
    give their own faces.
    """
    limit = 2**max_level
    max_point_code = (limit + 1) ** 3 - 1
    code_dtype = np.int32 if max_point_code <= np.iinfo(np.int32).max else np.int64
    records = np.ascontiguousarray(leaves, dtype=np.int64)
    interior, owners, neighbours, boundary_faces, boundary_owners, unbalanced = (
        _template_faces_kernel(
            records, np.ascontiguousarray(octree_leaves, dtype=np.int64), max_level
        )
    )
    if unbalanced[0] >= 0:
        owner, neighbour = (int(value) for value in unbalanced)
        raise RuntimeError(
            "Refinement transition is not 2:1 balanced between cells "
            f"{owner} (level {int(records[owner, 4])}) and {neighbour} "
            f"(level {int(records[neighbour, 4])})"
        )
    boundary: list[BoundaryPatchData] = [
        {
            "name": "defaultFaces",
            "start_face": len(interior),
            "n_faces": len(boundary_faces),
            "type": "patch",
        }
    ]
    return (
        np.ascontiguousarray(np.vstack((interior, boundary_faces)), dtype=code_dtype),
        np.ascontiguousarray(np.concatenate((owners, boundary_owners)), dtype=np.int32),
        np.ascontiguousarray(neighbours, dtype=np.int32),
        boundary,
        np.asarray(records[:, 4], dtype=np.int8),
    )


@njit(cache=True, fastmath=False)
def _octree_face_order_kernel(
    octree_leaves: np.ndarray, max_level: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Faces in the order cfMesh creates them while visiting every octree leaf.

    A face is created across a side with exactly one leaf of the same or a
    coarser level: between two fluid leaves once, and between a fluid leaf
    and a finer or equal surface-data leaf as a boundary face. Returns the
    sorted vertex codes of each face, whether it is internal, its one or two
    fluid cells (else -1), and the leaves that own octree vertices: every
    fluid leaf and every leaf across one of its sides.
    """
    n_leaves = len(octree_leaves)
    lookup = {
        (octree_leaves[i, 4], octree_leaves[i, 0], octree_leaves[i, 1], octree_leaves[i, 2]): i
        for i in range(n_leaves)
    }
    cell_ids = np.full(n_leaves, -1, dtype=np.int64)
    next_cell = 0
    for leaf_id in range(n_leaves):
        if octree_leaves[leaf_id, 5] == 1:
            cell_ids[leaf_id] = next_cell
            next_cell += 1
    participating = octree_leaves[:, 5] == 1
    stride = (1 << max_level) + 1
    signatures = np.empty((3 * n_leaves + 16, 4), dtype=np.int64)
    internal = np.empty(len(signatures), dtype=np.bool_)
    attached = np.empty((len(signatures), 2), dtype=np.int64)
    ring = np.empty((1, 4), dtype=np.int64)
    found = np.empty(4, dtype=np.int64)
    n_faces = 0
    for leaf_id in range(n_leaves):
        x0, y0, z0, width, level, kind = octree_leaves[leaf_id]
        for axis in range(3):
            lower, upper, a0, a1, b0, b1 = _face_frame(x0, y0, z0, width, axis)
            for positive in (False, True):
                query = upper if positive else lower - 1
                count = _face_neighbours(lookup, axis, query, a0, b0, width, max_level, found)
                if kind == 1:
                    for k in range(count):
                        participating[found[k]] = True
                if count != 1:
                    continue
                neighbour = found[0]
                neighbour_level = octree_leaves[neighbour, 4]
                neighbour_kind = octree_leaves[neighbour, 5]
                emitted_boundary = (kind == 1 and neighbour_kind == 2) or (
                    kind == 2 and neighbour_kind == 1 and neighbour_level < level
                )
                emitted_internal = (
                    kind == 1
                    and neighbour_kind == 1
                    and (neighbour > leaf_id or neighbour_level < level)
                )
                if not emitted_boundary and not emitted_internal:
                    continue
                if n_faces == len(signatures):
                    signatures = _grown(signatures)
                    internal = _grown(internal)
                    attached = _grown(attached)
                coordinate = upper if positive else lower
                _write_face_ring(ring, 0, axis, coordinate, a0, a1, b0, b1, stride, positive)
                signatures[n_faces] = np.sort(ring[0])
                internal[n_faces] = emitted_internal
                if emitted_internal:
                    attached[n_faces, 0] = cell_ids[leaf_id]
                    attached[n_faces, 1] = cell_ids[neighbour]
                elif kind == 1:
                    attached[n_faces, 0] = cell_ids[leaf_id]
                    attached[n_faces, 1] = -1
                else:
                    attached[n_faces, 0] = cell_ids[neighbour]
                    attached[n_faces, 1] = -1
                n_faces += 1
    return signatures[:n_faces], internal[:n_faces], attached[:n_faces], participating


_QUAD_KEY = np.dtype([(f"vertex_{index}", np.int64) for index in range(4)])


def _quad_keys(faces: np.ndarray) -> np.ndarray:
    """One sortable key per quad, its sorted vertex codes."""
    return (
        np.ascontiguousarray(np.sort(np.asarray(faces, dtype=np.int64), axis=1))
        .view(_QUAD_KEY)
        .reshape(-1)
    )


@njit(cache=True)
def _expand_lattice_faces(
    encoded_faces: np.ndarray, sx: int, sy: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Split lattice edges at existing nodes without Python polygon scans."""
    available = set(encoded_faces.reshape(-1))
    flat = []
    offsets = np.empty(len(encoded_faces) + 1, dtype=np.int64)
    offsets[0] = 0
    expanded_count = 0
    for face_id in range(len(encoded_faces)):
        face = encoded_faces[face_id]
        for position in range(len(face)):
            first = face[position]
            second = face[(position + 1) % len(face)]
            flat.append(first)
            x, y, z = first % sx, (first // sx) % sy, first // (sx * sy)
            dx = second % sx - x
            dy = (second // sx) % sy - y
            dz = second // (sx * sy) - z
            length = max(abs(dx), abs(dy), abs(dz))
            if length <= 1:
                continue
            dx, dy, dz = dx // length, dy // length, dz // length
            for step in range(1, length):
                candidate = x + step * dx + sx * (y + step * dy + sy * (z + step * dz))
                if candidate in available:
                    flat.append(candidate)
        offsets[face_id + 1] = len(flat)
        if offsets[face_id + 1] - offsets[face_id] > len(face):
            expanded_count += 1
    return np.asarray(flat, dtype=np.int64), offsets, expanded_count


def _octree_cell_face_order(encoded_faces, signatures, attached, leaves):
    """Return each leaf's faces in cfMesh's octree order."""
    face_ids, matched = last_key_matches(_quad_keys(encoded_faces), _quad_keys(signatures))
    if not np.all(matched):
        raise RuntimeError("cfMesh cell-face ordering references an absent octree face")
    cells = attached.reshape(-1)
    cell_faces = np.repeat(face_ids, 2)[cells >= 0]
    cells = cells[cells >= 0]
    counts = np.bincount(cells, minlength=len(leaves))
    if np.any(counts == 0):
        raise RuntimeError("cfMesh cell-face ordering left an empty mesh cell")
    flat_cell_faces = cell_faces[np.argsort(cells, kind="stable")].tolist()
    offsets = np.concatenate(([0], np.cumsum(counts))).tolist()
    cfmesh_cell_face_order = [
        flat_cell_faces[start:stop] for start, stop in zip(offsets[:-1], offsets[1:], strict=True)
    ]
    return (cfmesh_cell_face_order,)


def _lattice_points_and_faces(limits, encoded_faces, root_size, max_level, root_bounds):
    """Return the lattice strides, the unique points in m and the faces as point indices."""
    sx = limits[0] + 1
    sy = limits[1] + 1
    # Retain hanging edge vertices with compiled integer lattice arithmetic.
    flat_face_codes, face_offsets, expanded_face_count = _expand_lattice_faces(
        encoded_faces, sx, sy
    )
    point_codes = np.unique(flat_face_codes)
    flat_face_indices = np.searchsorted(point_codes, flat_face_codes).astype(np.int32)
    face_widths = np.diff(face_offsets)
    faces: list[np.ndarray] | np.ndarray = (
        np.ascontiguousarray(flat_face_indices.reshape(-1, int(face_widths[0])), dtype=np.int32)
        if len(face_widths) and np.all(face_widths == face_widths[0])
        else [
            flat_face_indices[start:stop]
            for start, stop in zip(face_offsets[:-1], face_offsets[1:], strict=True)
        ]
    )
    px = point_codes % sx
    yz = point_codes // sx
    py = yz % sy
    pz = yz // sy
    points = np.column_stack((px, py, pz)).astype(np.float64)
    finest_size = root_size / (2**max_level)
    points *= finest_size
    points += np.asarray(root_bounds[::2], dtype=np.float64)
    return sx, sy, expanded_face_count, point_codes, faces, points, finest_size


def _extract_mesh(
    root_bounds: SurfaceBounds,
    root_size: float,
    leaves: np.ndarray,
    octree_leaves: np.ndarray,
    max_level: int,
    global_level: int,
    boundary_level: int,
) -> MeshData:
    limits = (2**max_level, 2**max_level, 2**max_level)
    encoded_faces, owners, neighbours, boundary, levels = _extract_topology(
        leaves, octree_leaves, max_level
    )

    # cfMesh creates octree faces while visiting every Morton-ordered leaf,
    # including excluded surface-data leaves.  A fine excluded leaf therefore
    # emits the boundary face towards a coarser fluid leaf at its own position
    # in that traversal.  Reproduce that ordering: its finite-iteration
    # surface optimiser constructs local triangle simplexes in face order.
    signatures, internal, attached, participating = _octree_face_order_kernel(
        np.ascontiguousarray(octree_leaves, dtype=np.int64), max_level
    )

    # ``reorderBoundaryFaces`` swaps misplaced boundary and internal faces in
    # pairs; it is intentionally not a stable partition.  Simulating those
    # swaps recovers the boundary order seen by all later cfMesh stages.
    n_internal = len(neighbours)
    internal_to_change = np.flatnonzero(~internal[:n_internal])
    boundary_to_change = n_internal + np.flatnonzero(internal[n_internal:])
    if len(internal_to_change) != len(boundary_to_change):
        raise RuntimeError("cfMesh octree face-order reconstruction is inconsistent")
    reordered = np.arange(len(signatures))
    reordered[internal_to_change] = boundary_to_change
    reordered[boundary_to_change] = internal_to_change
    final_boundary = reordered[n_internal:]
    final_boundary = final_boundary[~internal[final_boundary]]
    # Each boundary signature takes the position of its last occurrence there.
    face_order_keys = _quad_keys(signatures[final_boundary])
    face_order_entries = len(np.unique(face_order_keys))
    matched_boundary_order = 0
    if len(encoded_faces) > n_internal:
        position, matched = last_key_matches(
            face_order_keys, _quad_keys(encoded_faces[n_internal:])
        )
        matched_boundary_order = int(np.count_nonzero(matched))
        boundary_order = np.where(
            matched, position, face_order_entries + np.arange(len(matched), dtype=np.int64)
        )
        permutation = np.argsort(boundary_order, kind="stable")
        encoded_faces[n_internal:] = encoded_faces[n_internal:][permutation]
        owners[n_internal:] = owners[n_internal:][permutation]

    # Each cell lists its octree faces in creation order; a signature repeated
    # by several faces names the last of them.
    (cfmesh_cell_face_order,) = _octree_cell_face_order(encoded_faces, signatures, attached, leaves)

    sx, sy, expanded_face_count, point_codes, faces, points, finest_size = (
        _lattice_points_and_faces(limits, encoded_faces, root_size, max_level, root_bounds)
    )
    # meshOctreeCubeCoordinates::vertices expands EACH leaf by SMALL*span.
    # createOctreePoints writes shared nodes in leaf order, so the last
    # participating leaf determines each vertex's signed perturbation. It is
    # not a root-box expansion or a uniformly shifted Cartesian lattice.
    root_lower = np.asarray(root_bounds[::2], dtype=np.float64)
    root_span = np.asarray(root_bounds[1::2], dtype=np.float64) - root_lower
    vertex_tolerance = 1.0e-15 * root_span
    records = np.asarray(octree_leaves, dtype=np.int64)[participating]
    lower_lattice = records[:, :3]
    widths = records[:, 3]
    corners = ((np.arange(8)[:, None] >> np.arange(3)) & 1).astype(np.int64)
    lattice = lower_lattice[:, None, :] + widths[:, None, None] * corners[None, :, :]
    codes = lattice[:, :, 0] + sx * (lattice[:, :, 1] + sy * lattice[:, :, 2])
    flat_codes = codes.ravel()

    # ``dict.setdefault`` above encoded first occurrence order while the
    # point coordinates were overwritten by the last participating leaf.
    # Recover both orders with vectorized unique operations; this removes an
    # 8-corner Python loop over every reference-grid leaf.
    _unique_codes, first_positions = np.unique(flat_codes, return_index=True)
    first_order_codes = _unique_codes[np.argsort(first_positions, kind="stable")]
    ordered_labels = np.searchsorted(point_codes, first_order_codes)
    ordered_valid = (ordered_labels < len(point_codes)) & (
        point_codes[np.minimum(ordered_labels, len(point_codes) - 1)] == first_order_codes
    )
    point_order = ordered_labels[ordered_valid].astype(np.int32)
    reversed_codes, reverse_positions = np.unique(flat_codes[::-1], return_index=True)
    last_positions = len(flat_codes) - 1 - reverse_positions
    last_labels = np.searchsorted(point_codes, reversed_codes)
    last_valid = (last_labels < len(point_codes)) & (
        point_codes[np.minimum(last_labels, len(point_codes) - 1)] == reversed_codes
    )
    last_labels = last_labels[last_valid].astype(np.int32)
    last_positions = last_positions[last_valid]
    last_leaf = last_positions // 8
    last_corner = last_positions % 8
    last_records = records[last_leaf]
    last_lower = root_lower + (
        root_span / np.power(2.0, last_records[:, 4].astype(np.int64))[:, None]
    ) * (last_records[:, :3] // last_records[:, 3, None])
    last_upper = (
        last_lower + root_span / np.power(2.0, last_records[:, 4].astype(np.int64))[:, None]
    )
    last_lower -= vertex_tolerance
    last_upper += vertex_tolerance
    points[last_labels] = np.where(corners[last_corner].astype(bool), last_upper, last_lower)
    cell_vertex_indices = np.empty((len(leaves), 8), dtype=np.int32)
    lower_x, lower_y, lower_z, leaf_width = (
        leaves[:, index].astype(np.int64) for index in range(4)
    )
    upper_x, upper_y, upper_z = lower_x + leaf_width, lower_y + leaf_width, lower_z + leaf_width

    def encode(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return x + sx * (y + sy * z)

    cell_codes = np.column_stack(
        (
            encode(lower_x, lower_y, lower_z),
            encode(upper_x, lower_y, lower_z),
            encode(upper_x, upper_y, lower_z),
            encode(lower_x, upper_y, lower_z),
            encode(lower_x, lower_y, upper_z),
            encode(upper_x, lower_y, upper_z),
            encode(upper_x, upper_y, upper_z),
            encode(lower_x, upper_y, upper_z),
        )
    )
    indices = np.searchsorted(point_codes, cell_codes)
    if np.any(indices >= len(point_codes)) or not np.array_equal(point_codes[indices], cell_codes):
        raise RuntimeError("A cfMesh-template cell corner is absent from the face points")
    cell_vertex_indices[:] = indices.astype(np.int32)
    # Native createNodeLabels visits participating leaves and their corners
    # in order, then unused vertices are compacted without reordering. Later
    # boundary-edge/corner traversal uses these labels, so retain that order.
    if len(point_order) != len(points):
        raise RuntimeError("A template vertex has no participating octree corner")
    old_to_new = np.empty(len(points), dtype=np.int32)
    old_to_new[point_order] = np.arange(len(points), dtype=np.int32)
    points = points[point_order]
    faces = (
        old_to_new[faces] if isinstance(faces, np.ndarray) else [old_to_new[face] for face in faces]
    )
    cell_vertex_indices = old_to_new[cell_vertex_indices]
    return {
        "vertex_position": np.ascontiguousarray(points),
        "faces": faces,
        "owners": owners,
        "neighbours": neighbours,
        "boundary": boundary,
        "n_cells": len(leaves),
        "n_faces": len(faces),
        "n_interior_faces": len(neighbours),
        "n_points": len(points),
        "cell_levels": levels,
        "cell_sizes": np.asarray(root_size / np.power(2.0, levels), dtype=np.float64),
        "cell_vertex_indices": cell_vertex_indices,
        "cell_type_code": np.full(len(leaves), HEXAHEDRON_CODE, dtype=np.int32),
        "_cfmesh_cell_face_order": cfmesh_cell_face_order,
        "mesh_generation": {
            "method": "cfmesh_template_octree",
            "root_box": root_bounds,
            "global_refinement_level": global_level,
            "boundary_refinement_level": boundary_level,
            "surface_patch_refinement_levels": {},
            "finest_cell_size": finest_size,
            "ordered_boundary_faces": matched_boundary_order,
            "octree_boundary_face_order_entries": face_order_entries,
            "coarse_faces_with_hanging_perimeter_points": expanded_face_count,
            "workflow_checkpoint": "templateGeneration",
        },
    }


def _template_levels(
    domain,
    max_cell_size,
    root_lattice_spacing,
    root_lattice_origin,
    boundary_cell_size,
    min_cell_size,
    patch_refinements,
    exact_cell_sizes,
    box_refinements,
):
    """Return the root cube and the boundary, automatic, patch, object and finest octree levels."""
    root_bounds, global_level = _root_cube(
        domain, max_cell_size, root_lattice_spacing, root_lattice_origin
    )
    boundary_level = global_level + _additional_level(max_cell_size, boundary_cell_size)
    automatic_level = (
        global_level + _additional_level(max_cell_size, min_cell_size * (1.0 + 1.0e-15))
        if min_cell_size is not None
        else 0
    )
    needs_automatic = automatic_level > boundary_level
    patch_levels = {
        request.patch: global_level + _additional_level(max_cell_size, request.cell_size)
        for request in patch_refinements
    }
    object_level = _additional_level if exact_cell_sizes else object_additional_level
    max_level = max(
        [
            boundary_level,
            *patch_levels.values(),
            *(
                global_level + object_level(max_cell_size, request.cell_size)
                for request in box_refinements
            ),
        ]
    )
    if needs_automatic:
        # Automatic refinement adds a full neighbour layer, including finer
        # leaves, and can therefore exceed its selected-leaf level by one.
        max_level = max(max_level, automatic_level) + 1
    if max_level > MAX_OCTREE_LEVEL:
        raise ValueError(
            f"The requested sizes need {max_level} octree levels below the root cube; the "
            f"integer lattice codes of the template hold at most {MAX_OCTREE_LEVEL}. Raise "
            "the finest cell size or lower the background size"
        )
    return (
        root_bounds,
        global_level,
        boundary_level,
        automatic_level,
        needs_automatic,
        patch_levels,
        max_level,
    )


def build_cfmesh_template(
    *,
    domain: SurfaceBounds,
    surfaces: Sequence[TriangulatedSurface],
    max_cell_size: float,
    boundary_cell_size: float,
    min_cell_size: float | None = None,
    box_refinements: Sequence[BoxRefinement] = (),
    patch_refinements: Sequence[PatchRefinement] = (),
    domain_patch_names: Sequence[str] = (),
    surface_patch_names: Sequence[str] = (),
    exact_cell_sizes: bool = False,
    root_lattice_spacing: float | None = None,
    root_lattice_origin: Sequence[float] | None = None,
) -> MeshData:
    """Build the cfMesh template, optionally preserving an exact size lattice.

    ``root_lattice_spacing`` and ``root_lattice_origin`` align the octree with the
    planes ``origin + k * spacing`` (see :func:`_root_cube`); exact Cartesian
    coupling sides require it.
    """
    (
        root_bounds,
        global_level,
        boundary_level,
        automatic_level,
        needs_automatic,
        patch_levels,
        max_level,
    ) = _template_levels(
        domain,
        max_cell_size,
        root_lattice_spacing,
        root_lattice_origin,
        boundary_cell_size,
        min_cell_size,
        patch_refinements,
        exact_cell_sizes,
        box_refinements,
    )
    root_lower = np.asarray(root_bounds[::2], dtype=np.float64)
    root_upper = np.asarray(root_bounds[1::2], dtype=np.float64)
    root_size = float(root_upper[0] - root_lower[0])
    finest_size = root_size / (2**max_level)
    domain_lower = np.asarray(domain[::2], dtype=np.float64)
    domain_upper = np.asarray(domain[1::2], dtype=np.float64)
    surface_indices = tuple(SurfaceIndex(surface.triangles) for surface in surfaces)
    patch_thickness = {request.patch: request.thickness for request in patch_refinements}
    local_indices: list[tuple[SurfaceIndex, int, float]] = []
    if patch_levels:
        domain_triangles = box_triangles(domain)
        for side, name in enumerate(domain_patch_names):
            if name in patch_levels:
                local_indices.append(
                    (
                        SurfaceIndex(domain_triangles[side]),
                        patch_levels[name],
                        patch_thickness[name],
                    )
                )
        for index, name in zip(surface_indices, surface_patch_names, strict=True):
            if name in patch_levels:
                local_indices.append((index, patch_levels[name], patch_thickness[name]))

    def classify(children: np.ndarray) -> np.ndarray:
        return _classify_leaves(
            children,
            root_lower=root_lower,
            finest_size=finest_size,
            domain_lower=domain_lower,
            domain_upper=domain_upper,
            surface_indices=surface_indices,
        )

    with mesh_stage("octree seed refinement") as progress:
        records = _seed_leaves(
            root_lower,
            finest_size,
            (domain_lower, domain_upper),
            surface_indices,
            local_indices,
            (global_level, boundary_level, max_level),
            classify,
        )
        progress.details(leaves=len(records), maximum_level=max_level)

    with mesh_stage("octree balancing") as progress:
        records = balance_leaves(records, max_level, classify)
        progress.details(leaves=len(records))
    automatic_diagnostics: dict[str, list[int]] = {}
    if needs_automatic:
        groups: dict[str, list[np.ndarray]] = defaultdict(list)
        triangles = box_triangles(domain)
        names = tuple(domain_patch_names) or tuple(f"domain_{i}" for i in range(6))
        for side, name in enumerate(names):
            groups[name].extend(triangles[side])
        names = tuple(surface_patch_names) or tuple(f"surface_{i}" for i in range(len(surfaces)))
        for surface, name in zip(surfaces, names, strict=True):
            groups[name].extend(surface.triangles)
        automatic_surface = AutomaticSurface(
            {name: np.asarray(triangles) for name, triangles in groups.items()}
        )
        with mesh_stage("automatic surface refinement") as progress:
            records, automatic_diagnostics = automatic_refinement(
                records,
                automatic_surface,
                root_lower=root_lower,
                root_size=root_size,
                max_level=max_level,
                automatic_level=automatic_level,
                classify=classify,
            )
            progress.details(leaves=len(records))
    with mesh_stage("object refinement") as progress:
        records = refine_objects(
            records,
            box_refinements,
            root_lower=root_lower,
            root_size=root_size,
            max_cell_size=max_cell_size,
            global_level=global_level,
            max_level=max_level,
            exact_cell_sizes=exact_cell_sizes,
            classify=classify,
        )
        progress.details(leaves=len(records))
    with mesh_stage("near-surface refinement") as progress:
        records, near_data_refined = refine_near_data(records, max_level, classify)
        progress.details(leaves=len(records), refined=near_data_refined)
    leaves = records[records[:, 5] == _FLUID, :5]
    if not len(leaves):
        raise ValueError("cfMesh template classification removed every fluid leaf")
    with mesh_stage("template topology extraction") as progress:
        mesh_data = _extract_mesh(
            root_bounds,
            root_size,
            np.ascontiguousarray(leaves, dtype=np.int32),
            np.ascontiguousarray(records, dtype=np.int32),
            max_level,
            global_level,
            boundary_level,
        )
        progress.details(
            cells=mesh_data.get("n_cells"),
            faces=mesh_data.get("n_faces"),
            points=mesh_data.get("n_points"),
        )
    mesh_data["_cfmesh_octree_leaves"] = np.ascontiguousarray(records, dtype=np.int32)
    mesh_data["mesh_generation"]["near_data_coarse_leaves_refined"] = near_data_refined
    mesh_data["mesh_generation"]["automatic_refinement"] = automatic_diagnostics
    mesh_data["mesh_generation"]["surface_patch_refinement_levels"] = dict(patch_levels)
    mesh_data["mesh_generation"]["surface_patch_layer_thickness"] = {
        name: thickness for name, thickness in patch_thickness.items() if thickness > 0.0
    }
    return mesh_data
