"""Mesh of the flat plate, one cell across the span.

The bottom is split at the leading edge x = 0 into a frictionless run-in, the
patch ``floor``, and the no-slip ``plate``, so that the boundary layer starts at
x = 0 as in the Blasius solution.
"""

import numpy as np

import openonda.fvm.mesher as msh


def flat_plate_mesh(
    x_upstream: float,
    plate_length: float,
    height: float,
    n_upstream: int,
    n_plate: int,
    wall_cell_height: float,
    growth: float,
) -> msh.MeshData:
    """Return the mesh of a plate on y = 0 from x = 0 to ``plate_length``.

    Parameters
    ----------
    x_upstream : float
        Position in m of the inlet, below zero.
    plate_length, height : float
        Length of the plate and height of the domain in m.
    n_upstream, n_plate : int
        Number of equal cells along the run-in and along the plate.
    wall_cell_height : float
        Height in m of the first cell at the wall.
    growth : float
        Height of a cell over that of the cell below it.
    """
    run_in = np.linspace(x_upstream, 0.0, n_upstream + 1)
    x_nodes = np.concatenate((run_in[:-1], np.linspace(0.0, plate_length, n_plate + 1)))
    y_nodes = msh.graded_nodes(0.0, height, wall_cell_height, growth)

    def patch_of_face(x, y):
        return np.select(
            [x == x_nodes[0], x == x_nodes[-1], y == y_nodes[-1], x < 0.0],
            ["inlet", "outlet", "top", "floor"],
            default="plate",
        )

    return msh.plane_mesh(
        x_nodes,
        y_nodes,
        depth=plate_length / n_plate,
        patches={
            "inlet": "patch",
            "outlet": "patch",
            "floor": "patch",
            "plate": "wall",
            "top": "patch",
        },
        patch_of_face=patch_of_face,
    )
