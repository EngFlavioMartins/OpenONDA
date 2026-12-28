# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact box sides for the interface between the FVM and the VPM.

The mesher fits the cells at the outer box as it does at a body, which leaves
thin and skewed cells and rounded edges there. The coupling needs plane sides
with rectangular cells: its mixed velocity condition extrapolates across the
outer cells, and the particle-mesh interpolation assumes a plane interface.

For a box with coupling patches, every side that no surface crosses is exact:

1. The mesher works on a box with :data:`MARGIN_CELLS` more background cells
   beyond each exact side, on the same lattice.
2. :meth:`CouplingBox.restore` moves the points near the exact sides back to
   their places in the first mesh, on the lattice.
3. :meth:`CouplingBox.clip` removes the cells outside the box. The faces that
   appear lie on lattice planes and join the patch of their side.
4. :meth:`CouplingBox.validate` checks that the sides are plane and that the
   first two layers consist of rectangular cells.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..data import GeometryData, MeshData
from ..topology import pack_face_nodes, packed_entries, unpack_faces

# Background cells added beyond each exact side while the mesh is made.
MARGIN_CELLS = 3
# Background cells inside an exact side whose points return to the lattice, and further
# cells over which the return fades out.
EXACT_LAYERS = 2
BLEND_LAYERS = 4
# Least distance between a surface and an exact side in background cells.
SURFACE_CLEARANCE_CELLS = EXACT_LAYERS + BLEND_LAYERS + 2

# Distance from a crossed side, in background cells, over which the return to the lattice
# along its normal grows from zero to full.
_CROSSED_TAPER_CELLS = (1, 3)
# Distance from a crossed side, in background cells, within which an exact side need only be plane.
_JUNCTION_CELLS = _CROSSED_TAPER_CELLS[1] + 1
# Largest relative deviation of an exact side and of its cells from planes and boxes.
_TOLERANCE = 1.0e-9

SIDE_NAMES = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")


def _distance_inside(points: np.ndarray, bounds: np.ndarray, sides: Sequence[int]) -> np.ndarray:
    """Return the distance of each point to the nearest of some sides, negative outside them."""
    distance = np.full(len(points), np.inf)
    for side in sides:
        coordinate = points[:, side // 2]
        inside = bounds[side] - coordinate if side % 2 else coordinate - bounds[side]
        distance = np.minimum(distance, inside)
    return distance


def _smooth_step(values: np.ndarray) -> np.ndarray:
    """Return a smooth step from 0 at 0 to 1 at 1."""
    t = np.clip(values, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@njit(cache=True)
def _cell_boxes(
    points: np.ndarray,
    nodes: np.ndarray,
    offsets: np.ndarray,
    owners: np.ndarray,
    neighbours: np.ndarray,
    n_cells: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the lower and the upper corner of the box around each cell."""
    lower, upper = np.full((n_cells, 3), np.inf), np.full((n_cells, 3), -np.inf)
    for face in range(len(owners)):
        for node in nodes[offsets[face] : offsets[face + 1]]:
            for axis in range(3):
                value = points[node, axis]
                for side in range(2 if face < len(neighbours) else 1):
                    cell = neighbours[face] if side else owners[face]
                    lower[cell, axis] = min(lower[cell, axis], value)
                    upper[cell, axis] = max(upper[cell, axis], value)
    return lower, upper


class CouplingBox(NamedTuple):
    """Box with exact sides around the cells of a coupled FVM domain.

    Sides are numbered as in :data:`SIDE_NAMES`.

    Attributes
    ----------
    bounds : numpy.ndarray
        Bounds ``(xmin, xmax, ymin, ymax, zmin, zmax)`` in m.
    cell_size : float
        Background cell size in m.
    exact_sides, crossed_sides : tuple of int
        Sides that no surface reaches, and the others.
    patches : tuple of str
        Patch of each side.
    """

    bounds: np.ndarray
    cell_size: float
    exact_sides: tuple[int, ...]
    crossed_sides: tuple[int, ...]
    patches: tuple[str, ...]

    @classmethod
    def around(
        cls,
        bounds: Sequence[float],
        cell_size: float,
        patches: tuple[str, ...],
        coupling_sides: Sequence[int],
        surface_bounds: Sequence[Sequence[float]],
    ) -> CouplingBox:
        """Find the exact sides of a box around some surfaces.

        Raises
        ------
        ValueError
            If a surface crosses a coupling side, or is closer to an exact side
            than :data:`SURFACE_CLEARANCE_CELLS` background cells.
        """
        sign = np.tile((-1.0, 1.0), 3)
        gaps = np.min((np.asarray(bounds) - np.asarray(surface_bounds)) * sign, axis=0)
        crossed = tuple(np.flatnonzero(gaps <= 0.0).tolist())
        exact = tuple(np.flatnonzero(gaps > 0.0).tolist())
        wrong = [SIDE_NAMES[side] for side in coupling_sides if side in crossed]
        if wrong:
            raise ValueError(
                f"Coupling box sides {wrong} are crossed by a surface. A coupling interface "
                "must lie in the fluid; move the surface or the box face."
            )
        clearance = SURFACE_CLEARANCE_CELLS * cell_size
        for side in exact:
            if gaps[side] < clearance * (1.0 - _TOLERANCE):
                raise ValueError(
                    f"A surface lies {gaps[side]:.6g} m from the exact box side "
                    f"{SIDE_NAMES[side]}; coupling meshes need at least "
                    f"{SURFACE_CLEARANCE_CELLS} background cells ({clearance:.6g} m). "
                    "Enlarge the box."
                )
        return cls(np.array(bounds, dtype=np.float64), cell_size, exact, crossed, patches)

    @property
    def enlarged_bounds(self) -> tuple[float, ...]:
        """Bounds in m of the box in which the mesh is made."""
        bounds = self.bounds.copy()
        for side in self.exact_sides:
            sign = 1.0 if side % 2 else -1.0
            bounds[side] += sign * MARGIN_CELLS * self.cell_size
        return tuple(bounds.tolist())

    def restore(self, mesh_data: MeshData) -> dict[str, float]:
        """Move the points near the exact sides back to their places in the first mesh.

        The weight of the old place is one outside the box and within
        :data:`EXACT_LAYERS` cells of an exact side, and falls to zero over
        :data:`BLEND_LAYERS` cells. Towards a crossed side it also falls to zero
        for the coordinate normal to it, which keeps the cells fitted there. The
        points of the wall layer on a box side have no old place and follow
        their inner partners, so that the exact sides stay plane there too.

        Parameters
        ----------
        mesh_data : dict
            Finished mesh with the points of the first mesh and the columns of the wall layer.

        Returns
        -------
        dict
            Numbers of restored, blended and following points, and the largest
            displacement in m.
        """
        points, h = mesh_data["vertex_position"].copy(), self.cell_size
        # The points of the first mesh keep their numbers.
        first_points = mesh_data["_first_points"]
        n_first = len(first_points)
        depth = _distance_inside(first_points, self.bounds, self.exact_sides)
        weight = 1.0 - _smooth_step((depth - EXACT_LAYERS * h) / (BLEND_LAYERS * h))
        weights = np.repeat(weight[:, np.newaxis], 3, axis=1)
        start, stop = _CROSSED_TAPER_CELLS
        for side in self.crossed_sides:
            depth = _distance_inside(first_points, self.bounds, (side,))
            weights[:, side // 2] *= _smooth_step((depth - start * h) / ((stop - start) * h))
        moved = np.abs(points[:n_first] - first_points).max(axis=1)
        points[:n_first] = weights * first_points + (1.0 - weights) * points[:n_first]

        n_following = 0
        for outer, inner in mesh_data["_wrapper_columns"].values():
            follows = (outer >= n_first) & (inner < n_first)
            outer, inner = outer[follows], inner[follows]
            n_following += len(outer)
            w = weights[inner]
            for side in self.crossed_sides:
                # A point on a crossed side stays in its plane.
                axis = side // 2
                w[np.abs(points[outer, axis] - self.bounds[side]) <= 0.5 * h, axis] = 0.0
            points[outer] = w * first_points[inner] + (1.0 - w) * points[outer]
        mesh_data["vertex_position"] = points
        return {
            "restored_points": int(np.count_nonzero(weight >= 1.0)),
            "blended_points": int(np.count_nonzero((weight > 0.0) & (weight < 1.0))),
            "wrapper_column_points": n_following,
            "max_restored_displacement": float(moved[weight > 0.0].max(initial=0.0)),
        }

    def clip(self, mesh_data: MeshData) -> MeshData:
        """Return the mesh without the cells outside the box.

        The faces that appear join the patch of their side after its other faces,
        and their points move exactly into its plane. All other faces, cells and
        points keep their order.

        Raises
        ------
        ValueError
            If a face that appears does not lie on one exact side.
        """
        points = mesh_data["vertex_position"].copy()
        nodes, offsets = pack_face_nodes(mesh_data["faces"])
        owners, neighbours = mesh_data["owners"], mesh_data["neighbours"]
        n_interior, n_corners = len(neighbours), np.diff(offsets)
        keep = self._holds_cells(mesh_data, nodes, offsets)

        owner_stays, neighbour_stays = keep[owners[:n_interior]], keep[neighbours]
        interior = np.flatnonzero(owner_stays & neighbour_stays)
        exposed = np.flatnonzero(owner_stays != neighbour_stays)
        side = self._side_of_faces(points, nodes, offsets, exposed)
        entries, starts = packed_entries(offsets, exposed)
        axis = np.repeat(side // 2, np.diff(starts))
        points[nodes[entries], axis] = np.repeat(self.bounds[side], np.diff(starts))

        # Patches in their old order, and new ones as their first face appears.
        old = mesh_data["boundary"]
        new_names = [self.patches[i] for i in side]
        names = list(dict.fromkeys([str(patch["name"]) for patch in old] + new_names))
        old_patch = np.repeat(np.arange(len(old)), [patch["n_faces"] for patch in old])
        stays = np.flatnonzero(keep[owners[n_interior:]])
        patch_of_side = np.array([names.index(n) if n in names else -1 for n in self.patches])
        patch = np.concatenate((old_patch[stays], patch_of_side[side]))
        boundary = np.concatenate((n_interior + stays, exposed))[np.argsort(patch, kind="stable")]
        faces = np.concatenate((interior, boundary))

        # A face whose owner disappears turns to its neighbour.
        is_turned = np.zeros(len(owners), dtype=bool)
        is_turned[exposed] = ~owner_stays[exposed]
        entries, starts = packed_entries(offsets, faces)
        last = np.repeat(starts[1:] - 1 + starts[:-1], n_corners[faces])
        turned_entries = entries[last - np.arange(len(entries))]
        corners = nodes[
            np.where(np.repeat(is_turned[faces], n_corners[faces]), turned_entries, entries)
        ]
        used = np.unique(corners)
        new_point = np.empty(len(points), dtype=np.int32)
        new_point[used] = np.arange(len(used))
        new_cell = np.cumsum(keep, dtype=np.int32) - 1
        new_owners = owners[faces]
        new_owners[is_turned[faces]] = neighbours[faces[is_turned[faces]]]

        n_faces = np.bincount(patch, minlength=len(names))
        first_faces = len(interior) + np.cumsum(n_faces) - n_faces
        data = [*old, *({"type": "patch"} for _ in names[len(old) :])]
        result: MeshData = {
            "vertex_position": points[used],
            "faces": unpack_faces(new_point[corners], starts),
            "owners": new_cell[new_owners],
            "neighbours": new_cell[neighbours[interior]],
            "boundary": [
                {**data[i], "name": name, "start_face": int(first_faces[i]), "n_faces": int(n)}
                for i, (name, n) in enumerate(zip(names, n_faces, strict=True))
            ],
            "n_cells": int(np.count_nonzero(keep)),
            "n_faces": len(faces),
            "n_interior_faces": len(interior),
            "n_points": len(used),
            "mesh_generation": mesh_data["mesh_generation"],
        }
        for name in ("cell_levels", "cell_sizes", "boundary_layer_index"):
            result[name] = mesh_data[name][keep]
        return result

    def _holds_cells(
        self, mesh_data: MeshData, nodes: np.ndarray, offsets: np.ndarray
    ) -> np.ndarray:
        """Return a mask of the cells whose centre lies between the exact sides."""
        points, n_cells = mesh_data["vertex_position"], mesh_data["n_cells"]
        n_interior = mesh_data["n_interior_faces"]
        cells = np.concatenate((mesh_data["owners"], mesh_data["neighbours"]))
        n_sides, n_corners = np.bincount(cells, minlength=n_cells), np.diff(offsets)
        keep = np.ones(n_cells, dtype=bool)
        for side in self.exact_sides:
            mean = np.add.reduceat(points[nodes, side // 2], offsets[:-1]) / n_corners
            total = np.bincount(cells, np.concatenate((mean, mean[:n_interior])), n_cells)
            centre = total / n_sides
            keep &= centre < self.bounds[side] if side % 2 else centre > self.bounds[side]
        if not np.any(keep):
            raise ValueError("The box holds no cell of the mesh")
        return keep

    def _side_of_faces(
        self, points: np.ndarray, nodes: np.ndarray, offsets: np.ndarray, faces: np.ndarray
    ) -> np.ndarray:
        """Return the exact side on which each face lies, within a quarter of a cell."""
        entries, starts = packed_entries(offsets, faces)
        corners = points[nodes[entries]]
        lies_on = np.zeros((len(faces), 6), dtype=bool)
        for side in self.exact_sides:
            distance = np.abs(corners[:, side // 2] - self.bounds[side])
            lies_on[:, side] = np.maximum.reduceat(distance, starts[:-1]) <= 0.25 * self.cell_size
        wrong = np.flatnonzero(np.count_nonzero(lies_on, axis=1) != 1)
        if len(wrong):
            centre = corners[starts[wrong[0]] : starts[wrong[0] + 1]].mean(axis=0)
            raise ValueError(
                "Exact coupling side clip exposed a face that is not on one box plane "
                f"(face centre {np.array2string(centre, precision=6)}); a surface or "
                "refinement transition is too close to the box."
            )
        return np.argmax(lies_on, axis=1)

    def validate(self, mesh_data: MeshData, geometry: GeometryData) -> dict[str, Any]:
        """Check the faces of the exact sides and the first two layers of cells there.

        Every face has to lie in the plane of its side. The cells of both layers
        have to be rectangular boxes, so that the vector from the centre of a cell
        to that of its face is normal to the face. Close to a crossed side the
        exact sides only have to be plane.

        Returns
        -------
        dict
            Measured deviations per side, under ``"sides"``.

        Raises
        ------
        ValueError
            If a side does not meet these conditions.
        """
        nodes, offsets = pack_face_nodes(mesh_data["faces"])
        owners, neighbours = mesh_data["owners"], mesh_data["neighbours"]
        lower, upper = _cell_boxes(
            mesh_data["vertex_position"], nodes, offsets, owners, neighbours, mesh_data["n_cells"]
        )
        box_volume = np.prod(upper - lower, axis=1)
        deviation = np.abs(box_volume - geometry["cell_volume"])
        is_distorted = deviation > _TOLERANCE * box_volume
        if self.crossed_sides:
            # Cells at a junction may be distorted.
            depth = _distance_inside(geometry["cell_centre"], self.bounds, self.crossed_sides)
            is_junction = depth < _JUNCTION_CELLS * self.cell_size
        else:
            is_junction = np.zeros(mesh_data["n_cells"], dtype=bool)
        return {
            "sides": {
                SIDE_NAMES[side]: self._validate_side(
                    side, mesh_data, geometry, (nodes, offsets), is_distorted, is_junction
                )
                for side in self.exact_sides
            }
        }

    def _validate_side(
        self,
        side: int,
        mesh_data: MeshData,
        geometry: GeometryData,
        packed_faces: tuple[np.ndarray, np.ndarray],
        is_distorted: np.ndarray,
        is_junction: np.ndarray,
    ) -> dict[str, float]:
        """Measure one exact side, and raise ``ValueError`` if it is not plane and rectangular."""
        axis, plane, name = side // 2, self.bounds[side], self.patches[side]
        nodes, offsets = packed_faces
        patch = next(patch for patch in mesh_data["boundary"] if patch["name"] == name)
        faces = np.arange(patch["start_face"], patch["start_face"] + patch["n_faces"])
        entries, starts = packed_entries(offsets, faces)
        distance = np.abs(mesh_data["vertex_position"][nodes[entries], axis] - plane)
        # Several sides can share the patch.
        tolerance = _TOLERANCE * max(1.0, abs(plane))
        faces = faces[np.maximum.reduceat(distance, starts[:-1]) <= tolerance]
        if not len(faces):
            raise ValueError(f"Exact box side {SIDE_NAMES[side]} has no faces")

        area = np.linalg.norm(geometry["face_area_vector"][faces], axis=1)
        normal = geometry["face_area_vector"][faces] / area[:, np.newaxis]
        outward = np.zeros(3)
        outward[axis] = 1.0 if side % 2 else -1.0
        side_area = np.prod(np.delete(self.bounds[1::2] - self.bounds[::2], axis))
        area_fraction = float(np.sum(area) / side_area)
        normal_error = float(np.linalg.norm(normal - outward, axis=1).max())

        first_layer = mesh_data["owners"][faces]
        is_strict = ~is_junction[first_layer]
        first_layer, normal = first_layer[is_strict], normal[is_strict]
        to_face = geometry["cell_connection_vector"][faces[is_strict]]
        height = np.einsum("ij,ij->i", to_face, normal)
        offset = np.linalg.norm(to_face - height[:, np.newaxis] * normal, axis=1)
        offset_ratio = float((offset / height).max(initial=0.0))
        owners, neighbours = (
            mesh_data["owners"][: len(mesh_data["neighbours"])],
            mesh_data["neighbours"],
        )
        is_first = np.zeros(len(is_junction), dtype=bool)
        is_first[first_layer] = True
        is_second = np.zeros(len(is_junction), dtype=bool)
        is_second[neighbours[is_first[owners]]] = True
        is_second[owners[is_first[neighbours]]] = True
        is_second &= ~is_first & ~is_junction
        distorted = [
            first_layer[is_distorted[first_layer]],
            np.flatnonzero(is_second & is_distorted),
        ]

        problems = []
        if abs(area_fraction - 1.0) > _TOLERANCE and not self.crossed_sides:
            problems.append(f"covers {area_fraction:.9f} of the box face")
        if normal_error > _TOLERANCE:
            problems.append(f"face normals deviate by {normal_error:.3e}")
        if offset_ratio > _TOLERANCE:
            problems.append(f"owner-to-face offset ratio {offset_ratio:.3e}")
        for layer, cells in zip(("first", "second"), distorted, strict=True):
            if len(cells):
                centre = geometry["cell_centre"][cells[0]]
                problems.append(f"{len(cells)} distorted {layer}-layer cells (e.g. at {centre})")
        if problems:
            raise ValueError(
                f"Coupling box side {SIDE_NAMES[side]} ({name!r}) is not coupling-grade: "
                + "; ".join(problems)
            )
        return {
            "faces": len(faces),
            "area_fraction": area_fraction,
            "max_normal_error": normal_error,
            "max_tangential_offset_ratio": offset_ratio,
            "non_box_first_layer_cells": len(distorted[0]),
            "non_box_second_layer_cells": len(distorted[1]),
            "junction_faces_near_crossed_sides": int(np.count_nonzero(~is_strict)),
        }
