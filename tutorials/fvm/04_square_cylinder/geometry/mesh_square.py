"""Mesh of a square cylinder at the origin, one cell across the span.

The cells are square around the cylinder and in the near wake, and grow towards
the outer boundary.
"""

import numpy as np

import openonda.fvm.mesher as msh


def nodes_with_core(
    bounds: tuple[float, float], core: tuple[float, float], spacing: float, growth: float
) -> np.ndarray:
    """Return coordinates in m with a uniform ``spacing`` in ``core`` that grows outside it."""
    n_core = max(round((core[1] - core[0]) / spacing), 1)
    below = msh.graded_nodes(core[0], bounds[0], growth * spacing, growth)[:0:-1]
    above = msh.graded_nodes(core[1], bounds[1], growth * spacing, growth)[1:]
    return np.concatenate((below, np.linspace(*core, n_core + 1), above))


def square_cylinder_mesh(
    side_length: float,
    spacing: float,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    core_x: tuple[float, float],
    core_y: tuple[float, float],
    growth: float,
) -> msh.MeshData:
    """Return the mesh around the cylinder, whose wall is the patch ``cube``.

    Parameters
    ----------
    side_length : float
        Side of the square in m.
    spacing : float
        Size in m of the square cells and of the cell across the span.
    x_bounds, y_bounds : tuple of float
        Outer boundary, in side lengths.
    core_x, core_y : tuple of float
        Region of the square cells, in side lengths.
    growth : float
        Size of a cell outside that region over that of the cell before it.
    """
    x_nodes, y_nodes = (
        nodes_with_core(
            tuple(side_length * value for value in bounds),
            tuple(side_length * value for value in core),
            spacing,
            growth,
        )
        for bounds, core in ((x_bounds, core_x), (y_bounds, core_y))
    )

    def patch_of_face(x, y):
        return np.select(
            [x == x_nodes[0], x == x_nodes[-1], y == y_nodes[0], y == y_nodes[-1]],
            ["inlet", "outlet", "bottom", "top"],
            default="cube",
        )

    return msh.plane_mesh(
        x_nodes,
        y_nodes,
        depth=spacing,
        patches={
            "inlet": "patch",
            "outlet": "patch",
            "bottom": "patch",
            "top": "patch",
            "cube": "wall",
        },
        patch_of_face=patch_of_face,
        hole=tuple(side_length * half for half in (-0.5, 0.5, -0.5, 0.5)),
    )
