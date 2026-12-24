"""Surface of a NACA 0012 airfoil section, extruded along the span."""

from pathlib import Path

import numpy as np

import openonda.fvm.mesher as msh


def section_outline(chord: float, n_chord: int, thickness_ratio: float) -> np.ndarray:
    """Return the outline of the symmetric section in m, clockwise from the leading edge.

    The quarter chord is at the origin. The ``n_chord`` intervals along the
    chord are shorter near both edges.
    """
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_chord + 1)))
    y = (
        5.0
        * thickness_ratio
        * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    )
    upper = np.column_stack((x, y))
    lower = np.column_stack((x, -y))[-2:0:-1]
    return chord * np.concatenate((upper, lower)) - [0.25 * chord, 0.0]


def create_airfoil_surface(
    path: Path, chord: float, depth: float, n_chord: int, thickness_ratio: float
) -> Path:
    """Write the closed STL surface of the section over ``|z| <= depth / 2``, all in m."""
    outline = section_outline(chord, n_chord, thickness_ratio)
    following = np.roll(outline, -1, axis=0)
    centre = np.broadcast_to([column.mean() for column in outline.T], outline.shape)

    def at(points: np.ndarray, side: int) -> np.ndarray:
        return np.column_stack((points, np.full(len(points), side * depth / 2)))

    # Two triangles of the side and one of each end cap per outline segment
    triangles = np.stack(
        [
            [at(outline, -1), at(following, -1), at(following, 1)],
            [at(outline, -1), at(following, 1), at(outline, 1)],
            [at(centre, -1), at(following, -1), at(outline, -1)],
            [at(centre, 1), at(outline, 1), at(following, 1)],
        ]
    )
    return msh.write_stl(
        path, triangles.transpose(2, 0, 1, 3).reshape(-1, 3, 3), "openonda_naca0012"
    )
