"""Mesh of a channel with a backward-facing step, one cell across the span."""

import numpy as np

import openonda.fvm.mesher as msh


def backward_facing_step_mesh(
    step_height: float,
    upstream_length: float,
    downstream_length: float,
    n_upstream: int,
    n_downstream: int,
    n_height: int,
) -> msh.MeshData:
    """Return the mesh of a channel whose height doubles at x = 0.

    The channel spans one to two step heights in y before the step and zero to
    two behind it.

    Parameters
    ----------
    step_height : float
        Height of the step in m.
    upstream_length, downstream_length : float
        Length of the channel before and behind the step, in step heights.
    n_upstream, n_downstream : int
        Number of equal cells along the channel before and behind the step.
    n_height : int
        Number of equal cells across the channel behind the step; must be even.
    """
    upstream = np.linspace(-upstream_length * step_height, 0.0, n_upstream + 1)
    downstream = np.linspace(0.0, downstream_length * step_height, n_downstream + 1)
    x_nodes = np.concatenate((upstream[:-1], downstream))
    y_nodes = np.linspace(0.0, 2.0 * step_height, n_height + 1)

    def patch_of_face(x, y):
        return np.select([x == x_nodes[0], x == x_nodes[-1]], ["inlet", "outlet"], default="walls")

    return msh.plane_mesh(
        x_nodes,
        y_nodes,
        depth=min(np.diff(x_nodes).min(), np.diff(y_nodes).min()),
        patches={"inlet": "patch", "outlet": "patch", "walls": "wall"},
        patch_of_face=patch_of_face,
        hole=(x_nodes[0], 0.0, 0.0, step_height),
    )
