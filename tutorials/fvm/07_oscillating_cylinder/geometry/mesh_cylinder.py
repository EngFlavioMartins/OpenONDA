"""Polar O-grid around a circular cylinder, one cell across the span.

The radial lines are evenly spaced in angle; the radial spacing grows by a
constant factor from the cylinder to the circular far-field boundary.
"""

import numpy as np

from openonda.fvm.mesh.data import HEXAHEDRON_CODE, MeshData


def radial_nodes(
    inner_radius: float, outer_radius: float, n_radial: int, wall_spacing: float
) -> np.ndarray:
    """Return the radii in m of the grid circles, ``wall_spacing`` apart at the inner one."""

    def length(growth: float) -> float:
        return wall_spacing * (growth**n_radial - 1.0) / (growth - 1.0)

    low, high = 1.0, 2.0
    while length(high) < outer_radius - inner_radius:
        high *= 2.0
    for _ in range(200):
        growth = 0.5 * (low + high)
        if length(growth) < outer_radius - inner_radius:
            low = growth
        else:
            high = growth
    radii = inner_radius + np.concatenate(
        ([0.0], np.cumsum(wall_spacing * growth ** np.arange(n_radial)))
    )
    radii[-1] = outer_radius
    return radii


def _quads(*corners: np.ndarray) -> np.ndarray:
    """Return faces, one per row, from the arrays of their corner points."""
    return np.stack(corners, axis=-1).reshape(-1, len(corners))


def _turn_outward(faces: np.ndarray, points: np.ndarray, origin: np.ndarray, target: np.ndarray):
    """Reverse the faces, in place, whose normal does not point from ``origin`` to ``target``."""
    corners = points[faces]
    normal = np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    reverse = np.einsum("ij,ij->i", normal, target - origin) < 0.0
    faces[reverse] = faces[reverse][:, ::-1]


def cylinder_o_grid(
    diameter: float,
    outer_diameter: float,
    n_circumference: int,
    n_radial: int,
    wall_spacing: float,
    depth: float,
) -> MeshData:
    """Return the mesh around a cylinder at the origin with its axis along z.

    The patches are the wall ``cylinder``, the halves ``inlet`` (x < 0) and
    ``outlet`` of the outer circle and the span planes ``front`` (z = 0) and
    ``back``.

    Parameters
    ----------
    diameter, outer_diameter : float
        Diameter in m of the cylinder and of the far-field boundary.
    n_circumference, n_radial : int
        Number of cells around the cylinder and from the wall outwards.
    wall_spacing : float
        Radial size in m of the cells at the wall.
    depth : float
        Size in m of the cell across the span.
    """
    radii = radial_nodes(0.5 * diameter, 0.5 * outer_diameter, n_radial, wall_spacing)
    angles = 2.0 * np.pi * np.arange(n_circumference) / n_circumference
    z, radius, angle = np.meshgrid([0.0, depth], radii, angles, indexing="ij")
    points = np.column_stack(
        ((radius * np.cos(angle)).ravel(), (radius * np.sin(angle)).ravel(), z.ravel())
    )

    # Point numbers by span plane, circle and angle; the last angle is the first again.
    node = np.arange(len(points)).reshape(z.shape)
    front, back = np.concatenate((node, node[:, :, :1]), axis=2)
    cell = np.arange(n_radial * n_circumference).reshape(n_radial, n_circumference)
    front_quads = (front[:-1, :-1], front[1:, :-1], front[1:, 1:], front[:-1, 1:])
    back_quads = (back[:-1, :-1], back[1:, :-1], back[1:, 1:], back[:-1, 1:])
    cell_vertices = _quads(*front_quads, *back_quads)

    # Faces between neighbouring angles, then between neighbouring circles
    interior = np.vstack(
        (
            _quads(front[:-1, 1:], front[1:, 1:], back[1:, 1:], back[:-1, 1:]),
            _quads(front[1:-1, :-1], back[1:-1, :-1], back[1:-1, 1:], front[1:-1, 1:]),
        )
    )
    first = np.concatenate((cell.ravel(), cell[:-1].ravel()))
    second = np.concatenate((np.roll(cell, -1, axis=1).ravel(), cell[1:].ravel()))
    neighbours = np.maximum(first, second)

    upstream = np.cos(2.0 * np.pi * (np.arange(n_circumference) + 0.5) / n_circumference) < 0.0
    far_field = _quads(front[-1, :-1], back[-1, :-1], back[-1, 1:], front[-1, 1:])
    patches = {
        "cylinder": (
            "wall",
            _quads(front[0, :-1], front[0, 1:], back[0, 1:], back[0, :-1]),
            cell[0],
        ),
        "inlet": ("patch", far_field[upstream], cell[-1, upstream]),
        "outlet": ("patch", far_field[~upstream], cell[-1, ~upstream]),
        "front": ("empty", _quads(*front_quads)[:, [0, 3, 2, 1]], cell.ravel()),
        "back": ("empty", _quads(*back_quads), cell.ravel()),
    }
    boundary, start = [], len(interior)
    for name, (kind, quads, _) in patches.items():
        boundary.append({"name": name, "start_face": start, "n_faces": len(quads), "type": kind})
        start += len(quads)
    faces = np.vstack((interior, *(quads for _, quads, _ in patches.values())))
    owners = np.concatenate(
        (np.minimum(first, second), *(cells for _, _, cells in patches.values()))
    )

    centres = points[cell_vertices].mean(axis=1)
    target = points[faces].mean(axis=1)
    target[: len(interior)] = centres[neighbours]
    _turn_outward(faces, points, centres[owners], target)

    return {
        "vertex_position": points,
        "faces": faces.astype(np.int32),
        "owners": owners.astype(np.int32),
        "neighbours": neighbours.astype(np.int32),
        "boundary": boundary,
        "n_cells": cell.size,
        "n_faces": len(faces),
        "n_interior_faces": len(interior),
        "n_points": len(points),
        "cell_vertex_indices": cell_vertices.astype(np.int32),
        "cell_type_code": np.full(cell.size, HEXAHEDRON_CODE, dtype=np.int32),
    }
