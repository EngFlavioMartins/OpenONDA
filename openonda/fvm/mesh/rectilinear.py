"""Meshes of hexahedra on a rectilinear grid, optionally with a box-shaped body cut out.

:func:`box_mesh_3d` has one patch per outer side; :func:`coupling_box_mesh`
joins the sides into the patch that a coupled run drives; :func:`plane_mesh`
is one cell deep and has the patches that the caller names. The cells inside
the body are removed, so its wall is a patch of mesh faces.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np

from .data import HEXAHEDRON_CODE, BoundaryPatchData, MeshData
from .topology import unpaired_boundary_cells

Bounds = tuple[float, float, float, float, float, float]
PatchRule = Callable[[np.ndarray, np.ndarray], np.ndarray]

# The sides at the start and the end of the x, y and z axes.
OUTER_PATCH_NAMES = ("inlet", "outlet", "ymin", "ymax", "zmin", "zmax")
# Corners of a face normal to x, y and z as steps along the axes from its lowest
# corner, counterclockwise seen from the positive side of the face.
_FACE_CORNERS = (
    ((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)),
    ((0, 0, 1), (1, 0, 1), (1, 0, 0), (0, 0, 0)),
    ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)),
)
_CELL_CORNERS = (
    (0, 0, 0),
    (1, 0, 0),
    (1, 1, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 0, 1),
    (1, 1, 1),
    (0, 1, 1),
)


class _Grid:
    """Numbering of the points and cells of a rectilinear grid, x fastest and z slowest.

    Parameters
    ----------
    nodes : sequence of numpy.ndarray
        Coordinates in m of the grid planes along x, y and z.
    """

    def __init__(self, nodes: Sequence[np.ndarray]) -> None:
        self.nodes = [np.asarray(axis, dtype=np.float64) for axis in nodes]
        for name, axis in zip("xyz", self.nodes, strict=True):
            if axis.ndim != 1 or len(axis) < 2 or not np.all(np.diff(axis) > 0.0):
                raise ValueError(f"The {name} nodes of a box mesh must increase strictly")
        self.shape = np.array([len(axis) - 1 for axis in self.nodes])
        nx, ny, _ = self.shape
        self.cell_stride = np.array([1, nx, nx * ny])
        self.point_stride = np.array([1, nx + 1, (nx + 1) * (ny + 1)])

    def points(self) -> np.ndarray:
        """Return the grid points in m, shape ``(n, 3)``."""
        z, y, x = np.meshgrid(*reversed(self.nodes), indexing="ij")
        return np.column_stack((x.ravel(), y.ravel(), z.ravel()))

    def corners(self, lowest: np.ndarray, steps: Sequence[tuple[int, int, int]]) -> np.ndarray:
        """Return the points ``steps`` away from the grid indices ``lowest``, shape ``(3, n)``."""
        first = self.point_stride @ lowest
        return first[:, np.newaxis] + np.array(steps) @ self.point_stride

    def faces(self, axis: int, planes: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """Return the faces on some grid planes, seen from above, and the cell above each."""
        ranges = [np.arange(n) for n in self.shape]
        ranges[axis] = np.asarray(planes, dtype=np.int64)
        order = [axis, *(other for other in (2, 1, 0) if other != axis)]
        lowest = np.empty((3, len(planes) * np.prod(np.delete(self.shape, axis))), dtype=np.int64)
        for other, indices in zip(
            order, np.meshgrid(*(ranges[other] for other in order), indexing="ij"), strict=True
        ):
            lowest[other] = indices.ravel()
        return self.corners(lowest, _FACE_CORNERS[axis]), self.cell_stride @ lowest

    def interior_faces(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the faces between two cells with the cells below and above them."""
        families = [self.faces(axis, range(1, self.shape[axis])) for axis in range(3)]
        above = [cells for _, cells in families]
        below = [cells - self.cell_stride[axis] for axis, cells in enumerate(above)]
        return np.vstack([faces for faces, _ in families]), *map(np.concatenate, (below, above))

    def outer_faces(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Return the outward-facing faces and their cells for each side of the box."""
        sides = []
        for axis in range(3):
            faces, above = self.faces(axis, [0])
            sides.append((faces[:, ::-1], above))
            faces, above = self.faces(axis, [self.shape[axis]])
            sides.append((faces, above - self.cell_stride[axis]))
        return dict(zip(OUTER_PATCH_NAMES, sides, strict=True))

    def cells_outside(self, box: Bounds | None, name: str) -> np.ndarray:
        """Return for each cell whether it lies outside ``box``, whose sides are grid planes."""
        outside = np.ones(self.shape[::-1], dtype=bool)
        if box is not None:
            planes = []
            for side, value in enumerate(box):
                axis = self.nodes[side // 2]
                plane = int(np.argmin(np.abs(axis - value)))
                if abs(axis[plane] - value) > 1.0e-6 * max(abs(value), 1.0):
                    raise ValueError(
                        f"{name} {'xyz'[side // 2]}-{('min', 'max')[side % 2]} face at {value:g} "
                        f"is not on a mesh plane (closest {axis[plane]:g})"
                    )
                planes.append(plane)
            i0, i1, j0, j1, k0, k1 = planes
            if i0 >= i1 or j0 >= j1 or k0 >= k1:
                raise ValueError(f"hole_box {box} has empty extent on the grid.")
            outside[k0:k1, j0:j1, i0:i1] = False
        return outside.ravel()

    def fluid_faces(
        self, axis: int, is_fluid: np.ndarray
    ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
        """Return the faces normal to an axis inside the fluid and on its edge.

        The first tuple holds the faces between two fluid cells with the cells
        below and above them, the second the edge faces, seen from outside the
        fluid, with their cells. Both follow the order of the grid planes.
        """
        n_planes = self.shape[axis] + 1
        faces, above = self.faces(axis, range(n_planes))
        if axis == 1:
            # The first vertex is the lowest corner, as in the faces normal to x and z.
            faces = np.roll(faces, 1, axis=1)
        below = above - self.cell_stride[axis]
        plane = np.repeat(np.arange(n_planes), len(faces) // n_planes)
        fluid_below, fluid_above = plane > 0, plane < n_planes - 1
        fluid_below[fluid_below] = is_fluid[below[fluid_below]]
        fluid_above[fluid_above] = is_fluid[above[fluid_above]]
        inside, edge = fluid_below & fluid_above, fluid_below ^ fluid_above
        outward = np.where(fluid_below[:, np.newaxis], faces, faces[:, ::-1])
        cells = np.where(fluid_below, below, above)
        return (faces[inside], below[inside], above[inside]), (outward[edge], cells[edge])

    def mesh(
        self,
        is_fluid: np.ndarray,
        blocks: Sequence[np.ndarray],
        owners: Sequence[np.ndarray],
        neighbours: np.ndarray,
        patches: list[BoundaryPatchData],
    ) -> MeshData:
        """Return the mesh of the fluid cells.

        Parameters
        ----------
        is_fluid : numpy.ndarray
            Whether each cell of the grid belongs to the mesh.
        blocks, owners : sequence of numpy.ndarray
            Vertices and grid cell of the interior faces and then of each patch.
        neighbours : numpy.ndarray
            Second grid cell of the interior faces.
        patches : list of BoundaryPatchData
            Patches in the order of their blocks.
        """
        cells = np.flatnonzero(is_fluid)
        number = np.cumsum(is_fluid, dtype=np.int32) - 1
        faces = np.ascontiguousarray(np.vstack(blocks), dtype=np.int32)
        points = self.points()
        lowest = np.stack(np.unravel_index(cells, tuple(self.shape), order="F"))
        return {
            "vertex_position": points,
            "faces": faces,
            "owners": number[np.concatenate(owners)],
            "neighbours": number[neighbours],
            "boundary": patches,
            "n_cells": len(cells),
            "n_faces": len(faces),
            "n_interior_faces": len(neighbours),
            "n_points": len(points),
            "boundary_neighbour_cell": unpaired_boundary_cells(len(faces)),
            "cell_vertex_indices": self.corners(lowest, _CELL_CORNERS).astype(np.int32),
            "cell_type_code": np.full(len(cells), HEXAHEDRON_CODE, dtype=np.int32),
        }


def box_mesh_3d(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    hole_box: Bounds | None = None,
    wall_patch_name: str = "cube",
    merge_outer_patch: str | None = None,
    empty_spanwise: bool = False,
    separate_outer: tuple[str, ...] = (),
) -> MeshData:
    """Return the mesh of a rectilinear grid, optionally with a box-shaped body cut out.

    The patches are ``inlet`` (x-min), ``outlet`` (x-max), ``ymin``, ``ymax``,
    ``zmin``, ``zmax`` and then the wall of the body.

    Parameters
    ----------
    xs, ys, zs : numpy.ndarray
        Strictly increasing coordinates in m of the grid planes.
    hole_box : tuple of float, optional
        Bounds ``(xmin, xmax, ymin, ymax, zmin, zmax)`` in m of the body, on
        grid planes.
    wall_patch_name : str, default="cube"
        Name of the wall patch of the body.
    merge_outer_patch : str, optional
        Name of one patch that takes the place of the outer sides, except
        those of ``separate_outer`` and ``empty_spanwise``.
    empty_spanwise : bool, default=False
        Make ``zmin`` and ``zmax`` ``empty`` patches of their own, for a plane flow.
    separate_outer : tuple of str, default=()
        Sides that keep their own patch, after the merged one.

    Returns
    -------
    MeshData
        Mesh with the eight vertices of each cell in VTK order.

    Raises
    ------
    ValueError
        If the coordinates do not increase, the body does not fit the grid
        planes or ``separate_outer`` names no side.
    """
    unknown = [name for name in separate_outer if name not in OUTER_PATCH_NAMES]
    if unknown:
        raise ValueError(
            f"separate_outer names {unknown} are not outer faces; "
            f"expected any of {list(OUTER_PATCH_NAMES)}"
        )
    grid = _Grid((xs, ys, zs))
    is_fluid = grid.cells_outside(hole_box, wall_patch_name)
    faces, below, above = grid.interior_faces()
    below_is_fluid, above_is_fluid = is_fluid[below], is_fluid[above]
    interior = below_is_fluid & above_is_fluid
    blocks = [faces[interior]]
    owners = [below[interior]]

    patches: list[BoundaryPatchData] = []

    def add_patch(name: str, kind: str, parts: list[tuple[np.ndarray, np.ndarray]]) -> None:
        start = sum(map(len, blocks))
        for quads, cells in parts:
            blocks.append(quads)
            owners.append(cells)
        size = sum(len(quads) for quads, _ in parts)
        patches.append({"name": name, "start_face": start, "n_faces": size, "type": kind})

    sides = {
        name: (quads[is_fluid[cells]], cells[is_fluid[cells]])
        for name, (quads, cells) in grid.outer_faces().items()
    }
    empty = ("zmin", "zmax") if empty_spanwise else ()
    if merge_outer_patch is not None:
        own_patch = {*separate_outer, *empty}
        merged = [side for name, side in sides.items() if name not in own_patch]
        sides = {name: side for name, side in sides.items() if name in own_patch}
        if any(len(quads) for quads, _ in merged):
            add_patch(merge_outer_patch, "patch", merged)
    for name, side in sides.items():
        add_patch(name, "empty" if name in empty else "patch", [side])
    if hole_box is not None:
        # The normal of a wall face points from the fluid cell into the body.
        lower, upper = below_is_fluid & ~above_is_fluid, above_is_fluid & ~below_is_fluid
        wall = [(faces[lower], below[lower]), (faces[upper][:, ::-1], above[upper])]
        add_patch(wall_patch_name, "wall", wall)

    return grid.mesh(is_fluid, blocks, owners, above[interior], patches)


def graded_nodes(start: float, end: float, first_size: float, growth: float) -> np.ndarray:
    """Return node coordinates from ``start`` to ``end`` whose spacing grows by a constant factor.

    The last cell ends at ``end``; when it would be shorter than 0.3 times the
    cell before it, the two are joined.

    Parameters
    ----------
    start, end : float
        First and last coordinate in m; ``end`` may lie below ``start``.
    first_size : float
        Size in m of the cell at ``start``.
    growth : float
        Size of a cell over that of the cell before it.

    Raises
    ------
    ValueError
        If ``first_size`` is not positive or ``growth`` is below 1.
    """
    if not first_size > 0.0 or not growth >= 1.0:
        raise ValueError("Graded nodes need a positive first_size and a growth of at least 1")
    direction = 1.0 if end >= start else -1.0
    sizes = [0.0]
    position, size = start, first_size
    while (remaining := (end - position) * direction) > 1.0e-12:
        step = min(size, remaining)
        if step < remaining and remaining - step < 0.3 * step:
            step = remaining
        sizes.append(step)
        position += direction * step
        size *= growth
    return start + direction * np.cumsum(sizes)


def plane_mesh(
    xs: np.ndarray,
    ys: np.ndarray,
    depth: float,
    patches: Mapping[str, str],
    patch_of_face: PatchRule,
    hole: tuple[float, float, float, float] | None = None,
) -> MeshData:
    """Return a mesh of one cell across the span for a plane flow, with patches of the caller.

    The span planes at z = 0 and z = ``depth`` are the ``empty`` patches
    ``front`` and ``back``.

    Parameters
    ----------
    xs, ys : numpy.ndarray
        Strictly increasing coordinates in m of the grid planes.
    depth : float
        Size in m of the cell across the span.
    patches : Mapping[str, str]
        Kind, ``"patch"`` or ``"wall"``, of each patch in the order of the mesh.
    patch_of_face : callable
        Function that gets the coordinates x and y in m of the centres of the
        boundary faces and returns their patch names, for example with
        :func:`numpy.select`. A face on a grid plane has exactly its coordinate.
    hole : tuple of float, optional
        Bounds ``(xmin, xmax, ymin, ymax)`` in m of a solid box, on grid
        planes. It may touch the edge of the domain, as below a step.

    Returns
    -------
    MeshData
        Mesh with the eight vertices of each cell in VTK order.

    Raises
    ------
    ValueError
        If the coordinates do not increase, the box does not fit the grid
        planes or a face gets a name that is not in ``patches``.
    """
    grid = _Grid((xs, ys, np.array([0.0, depth])))
    is_fluid = grid.cells_outside(None if hole is None else (*hole, 0.0, depth), "hole")
    families = [grid.fluid_faces(axis, is_fluid) for axis in range(3)]
    quads, below, above = map(np.concatenate, zip(*(family[0] for family in families), strict=True))

    edges, edge_cells = map(
        np.concatenate, zip(*(family[1] for family in families[:2]), strict=True)
    )
    points = grid.points()
    x, y, _ = 0.5 * (points[edges[:, 0]] + points[edges[:, 2]]).T
    names = np.asarray(patch_of_face(x, y))
    if names.shape != x.shape or not np.isin(names, list(patches)).all():
        raise ValueError(f"patch_of_face must return one of {list(patches)} for each face")
    sides = [
        (name, kind, edges[names == name], edge_cells[names == name])
        for name, kind in patches.items()
    ]
    span_faces, span_cells = families[2][1]
    n_cells = len(span_faces) // 2
    sides.append(("front", "empty", span_faces[:n_cells], span_cells[:n_cells]))
    sides.append(("back", "empty", span_faces[n_cells:], span_cells[n_cells:]))

    blocks, owners = [quads], [below]
    boundary: list[BoundaryPatchData] = []
    for name, kind, faces, cells in sides:
        start = sum(map(len, blocks))
        boundary.append({"name": name, "start_face": start, "n_faces": len(faces), "type": kind})
        blocks.append(faces)
        owners.append(cells)
    return grid.mesh(is_fluid, blocks, owners, above, boundary)


def _uniform_nodes(low: float, high: float, spacing: float, axis: str) -> np.ndarray:
    """Return grid planes ``spacing`` apart, which must fit the extent a whole number of times."""
    if high <= low:
        raise ValueError(f"fvm_domain_bounds has non-positive extent along {axis}: {high - low}")
    n_cells = (high - low) / spacing
    n = round(n_cells)
    if n < 1 or abs(n_cells - n) > 1.0e-6 * max(n_cells, 1.0):
        raise ValueError(
            f"fvm_domain_bounds extent along {axis} ({high - low:g}) is not an integer "
            f"multiple of grid_spacing ({spacing:g}): {n_cells:g} cells."
        )
    return low + (high - low) / n * np.arange(n + 1)


def coupling_box_mesh(
    fvm_domain_bounds: Bounds,
    spacing: float,
    patch_name: str = "numericalBoundary",
    hole_box: Bounds | None = None,
    wall_patch_name: str = "cube",
    nodes: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    empty_spanwise: bool = False,
    separate_outer: tuple[str, ...] = (),
) -> MeshData:
    """Return a box mesh whose outer sides form one patch, as a coupled run needs.

    Parameters
    ----------
    fvm_domain_bounds : tuple of float
        Bounds ``(xmin, xmax, ymin, ymax, zmin, zmax)`` in m.
    spacing : float
        Cell size in m of a uniform grid, ignored with ``nodes``.
    patch_name : str, default="numericalBoundary"
        Name of the patch of the outer sides.
    hole_box, wall_patch_name, empty_spanwise : optional
        See :func:`box_mesh_3d`.
    nodes : tuple of numpy.ndarray, optional
        Grid planes along x, y and z in m, for example graded towards a wall.
    separate_outer : tuple of str, default=()
        Sides with a patch of their own. A fully meshed reference case passes
        ``("outlet",)`` and gives it an outlet condition.

    Raises
    ------
    ValueError
        If the extent is not a whole number of cells or ``nodes`` do not start
        and end at the bounds, and as :func:`box_mesh_3d`.
    """
    bounds = np.asarray(fvm_domain_bounds, dtype=np.float64).reshape(3, 2)
    if nodes is None:
        nodes = tuple(
            _uniform_nodes(float(low), float(high), float(spacing), axis)
            for (low, high), axis in zip(bounds, "xyz", strict=True)
        )
    elif not all(
        abs(axis[0] - low) < 1.0e-9 and abs(axis[-1] - high) < 1.0e-9
        for axis, (low, high) in zip(nodes, bounds, strict=True)
    ):
        raise ValueError("nodes endpoints must equal fvm_domain_bounds")
    return box_mesh_3d(
        *nodes,
        hole_box=hole_box,
        wall_patch_name=wall_patch_name,
        merge_outer_patch=patch_name,
        empty_spanwise=empty_spanwise,
        separate_outer=separate_outer,
    )
