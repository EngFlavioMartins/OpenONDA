# SPDX-License-Identifier: GPL-3.0-or-later
"""Meshes of prisms, extruded from a plane section of a Cartesian mesh."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from vtk.util.numpy_support import vtk_to_numpy

from ...io.vtk_exporter import build_grid
from ..data import MeshData
from ..geometry import compute_mesh_geometry
from ..progress import mesh_stage
from ..surface_classification import SurfaceIndex
from ..topology import packed_entries, unpack_faces, unpaired_boundary_cells
from ..validation import validate_wall_vertex_conformance
from .boundary_faces import next_in_row
from .config import BoxDomain, STLSurface
from .mesher import CartesianMesher
from .report import measure_quality
from .surface import number_rows

# Smallest doubled area of a polygon in m^2.
_LEAST_AREA = 1.0e-14
# Distance in m within which points of the section are one point.
_MERGE_DISTANCE = 1.0e-10
_METHOD = "cartesian_cfmesh_extruded_section"


class _Section(NamedTuple):
    """Counterclockwise polygons in a plane normal to z.

    Attributes
    ----------
    points : numpy.ndarray
        Coordinates in m, shape ``(n_points, 3)``.
    nodes, offsets : numpy.ndarray
        Points of all polygons, and the position of each polygon in them.
    cells : numpy.ndarray
        Cell of the volume mesh in which each polygon lies.
    """

    points: np.ndarray
    nodes: np.ndarray
    offsets: np.ndarray
    cells: np.ndarray

    @classmethod
    def of(cls, mesh_data: MeshData, coordinate: float) -> _Section:
        """Cut a mesh at a height ``coordinate`` in m."""
        height = mesh_data["vertex_position"][:, 2]
        if not height.min() < coordinate < height.max():
            raise ValueError("Section coordinate must lie inside the source mesh")
        grid = build_grid(mesh_data)
        grid.cell_data["cell"] = np.arange(mesh_data["n_cells"])
        cut = grid.slice(normal="z", origin=(0.0, 0.0, coordinate))
        cut = cut.clean(tolerance=_MERGE_DISTANCE, absolute=True)
        points = np.array(cut.points, dtype=np.float64)
        if not np.all(np.abs(points[:, 2] - coordinate) <= 1.0e-7 * max(1.0, abs(coordinate))):
            raise ValueError("The section of the source mesh is not plane")
        points[:, 2] = coordinate
        polygons = cut.GetPolys()
        nodes = vtk_to_numpy(polygons.GetConnectivityArray()).astype(np.int64)
        offsets = vtk_to_numpy(polygons.GetOffsetsArray()).astype(np.int64)
        section = cls(points, nodes, offsets, np.asarray(cut.cell_data["cell"]))
        if not len(section.cells) or len(section.cells) != len(offsets) - 1:
            raise ValueError("The section of the source mesh does not consist of polygons")
        if np.any(np.abs(section._doubled_areas()) <= _LEAST_AREA):
            raise ValueError("The section of the source mesh contains a degenerate polygon")
        return section._counterclockwise()

    def _doubled_areas(self) -> np.ndarray:
        """Return twice the area in m^2 of each polygon, negative for clockwise ones."""
        x, y = self.points[self.nodes, :2].T
        following = next_in_row(self.offsets)
        return np.add.reduceat(x * y[following] - y * x[following], self.offsets[:-1])

    def _counterclockwise(self) -> _Section:
        """Return the section with the clockwise polygons turned."""
        is_clockwise = np.repeat(self._doubled_areas() < 0.0, np.diff(self.offsets))
        nodes = np.where(is_clockwise, self.reversed_nodes(), self.nodes)
        return self._replace(nodes=nodes)

    def reversed_nodes(self) -> np.ndarray:
        """Return the points of each polygon in the opposite order."""
        ends = np.repeat(self.offsets[1:] - 1 + self.offsets[:-1], np.diff(self.offsets))
        return self.nodes[ends - np.arange(len(self.nodes))]

    def edges(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the edges in the order in which they appear in the polygons.

        Returns
        -------
        ends : numpy.ndarray
            Start and end point of each edge in its first polygon.
        polygons : numpy.ndarray
            First and second polygon at each edge, -1 for no second one.

        Raises
        ------
        ValueError
            If more than two polygons meet at an edge, or two of them overlap.
        """
        sides = np.column_stack((self.nodes, self.nodes[next_in_row(self.offsets)]))
        polygon = np.repeat(np.arange(len(self.cells)), np.diff(self.offsets))
        first, edge = number_rows(np.sort(sides, axis=1))
        if np.bincount(edge).max() > 2:
            raise ValueError("More than two polygons of the section meet at an edge")
        second = np.setdiff1d(np.arange(len(sides)), first)
        if np.any(sides[second] != sides[first[edge[second]], ::-1]):
            raise ValueError("Two polygons of the section overlap")
        polygons = np.column_stack((polygon[first], np.full(len(first), -1)))
        polygons[edge[second], 1] = polygon[second]
        return sides[first], polygons

    def nearest_side(
        self, ends: np.ndarray, domain: BoxDomain, surfaces: Sequence[SurfaceIndex]
    ) -> np.ndarray:
        """Return the side of the box or the surface to which each edge of the boundary belongs.

        ``ends`` are the end points of the edges. 0 to 3 are the sides xmin to
        ymax, and 4 is the first surface. An edge belongs to the nearest side or,
        if this is nearer to the middle of the edge, to the nearest surface.
        """
        corners = self.points[ends]
        distances = [
            np.abs(corners[:, :, side // 2] - domain.bounds[side]).max(axis=1) for side in range(4)
        ]
        distances += [surface.nearest_points(corners.mean(axis=1))[1] for surface in surfaces]
        return np.argmin(distances, axis=0)

    def fitted(self, domain: BoxDomain, surfaces: Sequence[SurfaceIndex]) -> _Section:
        """Return the section with its boundary moved onto the box and the surfaces.

        Points that then coincide are merged, and collapsed polygons removed.
        """
        points = self.points.copy()
        ends, polygons = self.edges()
        ends = ends[polygons[:, 1] < 0]
        nearest_side = self.nearest_side(ends, domain, surfaces)
        for side in dict.fromkeys(nearest_side.tolist()):
            ids = np.unique(ends[nearest_side == side])
            if side < 4:
                points[ids, side // 2] = domain.bounds[side]
                continue
            nearest = surfaces[side - 4].nearest_triangles(points[ids])[0]
            if np.any(np.abs(nearest[:, 2] - points[ids, 2]) > 1.0e-8):
                raise ValueError("The projection onto the surface leaves the section plane")
            points[ids, :2] = nearest[:, :2]
        return self._replace(points=points)._merged()

    def _merged(self) -> _Section:
        """Return the section with coincident points merged and without collapsed polygons."""
        first, number = number_rows(np.rint(self.points[:, :2] / _MERGE_DISTANCE) + 0.0)
        nodes = number[self.nodes]
        stays = nodes != nodes[next_in_row(self.offsets)]
        n_nodes = np.add.reduceat(stays, self.offsets[:-1], dtype=np.int64)
        offsets = np.concatenate(([0], np.cumsum(n_nodes)))
        section = _Section(self.points[first], nodes[stays], offsets, self.cells)
        section = section._select(n_nodes >= 3)
        section = section._select(np.abs(section._doubled_areas()) > _LEAST_AREA)
        return section._counterclockwise()

    def _select(self, is_selected: np.ndarray) -> _Section:
        """Return the section with some of its polygons."""
        if not np.any(is_selected):
            raise ValueError("The projection onto the surfaces collapsed the whole section")
        rows = np.flatnonzero(is_selected)
        entries, offsets = packed_entries(self.offsets, rows)
        return self._replace(nodes=self.nodes[entries], offsets=offsets, cells=self.cells[rows])


def _checked_levels(levels: Sequence[float] | np.ndarray, domain: BoxDomain) -> np.ndarray:
    """Return the heights of the layers after checking that they increase and span the domain."""
    values = np.asarray(levels, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.all(np.isfinite(values)):
        raise ValueError("Extrusion levels must be a finite increasing sequence")
    if np.any(np.diff(values) <= 0.0):
        raise ValueError("Extrusion levels must be strictly increasing")
    if not np.allclose(values[[0, -1]], domain.bounds[4:6], rtol=0.0, atol=1.0e-12):
        raise ValueError("Extrusion levels must span the requested domain")
    return values


def _in_layers(values: np.ndarray, step: int, layers: np.ndarray) -> np.ndarray:
    """Return numbers of points or cells repeated in each layer, ``step`` higher per layer."""
    return (values + step * layers[:, np.newaxis]).ravel()


def _extruded_faces(
    section: _Section, n_layers: int, domain: BoxDomain, surfaces: dict[str, SurfaceIndex]
) -> MeshData:
    """Return the faces of the prisms on all polygons, without their points."""
    n_points, n_polygons = len(section.points), len(section.cells)
    side_names = domain.patches.as_tuple()
    names = list(dict.fromkeys((*side_names, *surfaces)))
    ends, polygons = section.edges()
    is_inner = polygons[:, 1] >= 0
    # A side face runs along its edge at the bottom and back at the top.
    sides = np.column_stack((ends, ends[:, ::-1] + n_points))
    lengths = np.diff(section.offsets)
    layers, inner = np.arange(n_layers), np.arange(1, n_layers)
    cells = np.arange(n_polygons)
    patch_of_side = np.array([names.index(name) for name in (*side_names[:4], *surfaces)])
    outer_side = section.nearest_side(ends[~is_inner], domain, tuple(surfaces.values()))

    nodes = np.concatenate(
        (
            _in_layers(sides[is_inner].ravel(), n_points, layers),
            _in_layers(section.nodes, n_points, inner),
            _in_layers(sides[~is_inner].ravel(), n_points, layers),
            section.reversed_nodes(),
            section.nodes + n_layers * n_points,
        )
    )
    n_inner = n_layers * np.count_nonzero(is_inner)
    n_interior = n_inner + len(inner) * n_polygons
    n_nodes = np.concatenate(
        (
            np.full(n_inner, 4),
            np.tile(lengths, len(inner)),
            np.full(n_layers * np.count_nonzero(~is_inner), 4),
            lengths,
            lengths,
        )
    )
    owners = np.concatenate(
        (
            _in_layers(polygons[is_inner, 0], n_polygons, layers),
            _in_layers(cells, n_polygons, inner - 1),
            _in_layers(polygons[~is_inner, 0], n_polygons, layers),
            cells,
            cells + (n_layers - 1) * n_polygons,
        )
    )
    neighbours = np.concatenate(
        (
            _in_layers(polygons[is_inner, 1], n_polygons, layers),
            _in_layers(cells, n_polygons, inner),
        )
    )
    patch = np.concatenate(
        (
            np.tile(patch_of_side[outer_side], n_layers),
            np.full(n_polygons, names.index(side_names[4])),
            np.full(n_polygons, names.index(side_names[5])),
        )
    )
    order = np.arange(len(owners))
    order[n_interior:] = n_interior + np.argsort(patch, kind="stable")
    entries, offsets = packed_entries(np.concatenate(([0], np.cumsum(n_nodes))), order)
    n_faces = np.bincount(patch, minlength=len(names))
    first_face = n_interior + np.cumsum(n_faces) - n_faces
    return {
        "faces": unpack_faces(nodes[entries].astype(np.int32), offsets),
        "owners": owners[order].astype(np.int32),
        "neighbours": neighbours.astype(np.int32),
        "boundary": [
            {
                "name": name,
                "type": "wall" if name in surfaces else "patch",
                "start_face": int(first_face[i]),
                "n_faces": int(n_faces[i]),
            }
            for i, name in enumerate(names)
            if n_faces[i]
        ],
        "n_cells": n_layers * n_polygons,
        "n_faces": len(owners),
        "n_interior_faces": n_interior,
        "boundary_neighbour_cell": unpaired_boundary_cells(len(owners)),
    }


def extrude_mesh_section(
    mesh: MeshData,
    *,
    coordinate: float,
    levels: Sequence[float] | np.ndarray,
    domain: BoxDomain,
    surfaces: Sequence[STLSurface] = (),
) -> MeshData:
    """Extrude the section of a mesh at a constant z.

    The boundary of the section moves onto the sides of the box and the surfaces
    first. The bodies must have the same section at all heights.

    Parameters
    ----------
    mesh : MeshData
        Volume mesh.
    coordinate : float
        Height z of the section in m.
    levels : sequence of float
        Heights in m of the planes between the layers of cells, from the lower
        to the upper side of ``domain``.
    domain : BoxDomain
        Box of the new mesh.
    surfaces : sequence of STLSurface
        Surfaces of the bodies.

    Raises
    ------
    ValueError
        If the section or the levels are not valid, or the wall points at any
        height do not lie on the surfaces.
    """
    levels = _checked_levels(levels, domain)
    indices = {surface.patch: SurfaceIndex(surface.triangles) for surface in surfaces}
    section = _Section.of(mesh, coordinate).fitted(domain, tuple(indices.values()))
    n_layers, n_points = len(levels) - 1, len(section.points)
    result = _extruded_faces(section, n_layers, domain, indices)
    result["vertex_position"] = np.column_stack(
        (np.tile(section.points[:, :2], (len(levels), 1)), np.repeat(levels, n_points))
    )
    result["n_points"] = len(result["vertex_position"])
    for name in ("cell_sizes", "cell_levels", "boundary_layer_index"):
        if name in mesh:
            result[name] = np.tile(mesh[name][section.cells], n_layers)
    quality = measure_quality(result, compute_mesh_geometry(result))
    for surface in surfaces:
        validate_wall_vertex_conformance(result, surface.triangles, surface.patch)
    result["mesh_generation"] = {
        "method": _METHOD,
        "domain": list(domain.bounds),
        "section_coordinate": float(coordinate),
        "section_cells": len(section.cells),
        "extrusion_levels": levels.tolist(),
        "quality": quality,
        "source_cells": mesh["n_cells"],
        "source_workflow": mesh.get("mesh_generation", {}),
    }
    return result


@dataclass
class ExtrudedCartesianMesher:
    """Mesher for bodies with the same section at all heights z.

    It meshes a slab around the plane ``z = 0``, takes the section at half the
    finest cell size of the patch refinements above this plane, and extrudes it.

    Parameters
    ----------
    source : CartesianMesher
        Mesher of the slab, with a patch refinement at the bodies.
    domain : BoxDomain
        Box of the extruded mesh.
    levels : tuple of float
        Heights in m of the planes between the layers of cells, from the lower
        to the upper side of ``domain``.
    """

    source: CartesianMesher
    domain: BoxDomain
    levels: tuple[float, ...]

    def build(self, *, on_generated: Callable[[MeshData], object] | None = None) -> MeshData:
        """Mesh the slab, extrude its section and check the result.

        Parameters
        ----------
        on_generated : callable, optional
            Receives the finished mesh.

        Returns
        -------
        MeshData
            Mesh with coordinates in m.

        Raises
        ------
        ValueError
            If the slab has no patch refinement, or no valid section.
        """
        if not self.source.patch_refinements:
            raise ValueError(
                "The source mesher of an extrusion needs a PatchRefinement: the section "
                "plane lies half the finest patch cell size inside the slab"
            )
        _checked_levels(self.levels, self.domain)
        with mesh_stage("source mesh generation"):
            slab = self.source.build(stop_after="meshOptimisation")
        # Halfway up the finest cells, the section cuts no plane between cells.
        coordinate = 0.5 * min(item.cell_size for item in self.source.patch_refinements)
        with mesh_stage("section extrusion") as progress:
            result = extrude_mesh_section(
                slab,
                coordinate=coordinate,
                levels=self.levels,
                domain=self.domain,
                surfaces=self.source.surfaces,
            )
            progress.details(
                cells=result["n_cells"], faces=result["n_faces"], points=result["n_points"]
            )
        if on_generated is not None:
            on_generated(result)
        return result


__all__ = ["ExtrudedCartesianMesher"]
