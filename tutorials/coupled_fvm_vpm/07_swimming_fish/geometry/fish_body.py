"""Analytic fish body: elliptic cross-sections under NACA four-digit width and height profiles.

The body runs along x from the snout at ``head`` over the length ``length``. Its half-width
and half-height follow the closed-trailing-edge NACA four-digit thickness law, scaled to
the maximum width and height, so the body has a round snout and a sharp tail.
"""

import math
from pathlib import Path

import numpy as np

from openonda.core.file_output import write_text_once


def naca_thickness(xi: np.ndarray, ratio: float) -> np.ndarray:
    """Return the half-thickness of a closed NACA four-digit section at the chord fraction xi.

    ``ratio`` is the largest thickness; both are fractions of the chord.
    """
    xi = np.clip(xi, 0.0, 1.0)
    return (
        5.0
        * ratio
        * (0.2969 * np.sqrt(xi) - 0.1260 * xi - 0.3516 * xi**2 + 0.2843 * xi**3 - 0.1036 * xi**4)
    )


def surface_triangles(
    length: float,
    width: float,
    height: float,
    head: tuple[float, float, float],
    n_axial: int = 96,
    n_round: int = 48,
) -> np.ndarray:
    """Return the closed body surface in m as triangles, shape (n, 3, 3), normals outward.

    ``width`` and ``height`` are the largest full width (y) and height (z). Axial stations
    are cosine-spaced, so the snout and the tail are resolved.
    """
    xi = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n_axial + 1)))
    # The half-thickness peaks at ratio / 2, so the full width and height are as given
    half_width = naca_thickness(xi, width / length) * length
    half_height = naca_thickness(xi, height / length) * length
    angle = np.linspace(0.0, 2.0 * math.pi, n_round, endpoint=False)
    rings = np.empty((n_axial + 1, n_round, 3))
    rings[:, :, 0] = (head[0] + xi * length)[:, None]
    rings[:, :, 1] = head[1] + half_width[:, None] * np.cos(angle)
    rings[:, :, 2] = head[2] + half_height[:, None] * np.sin(angle)

    triangles = []
    for i in range(n_axial):
        for j in range(n_round):
            k = (j + 1) % n_round
            a, b, c, d = rings[i, j], rings[i + 1, j], rings[i + 1, k], rings[i, k]
            # The first and the last ring are points
            if i > 0:
                triangles.append((a, d, b))
            if i < n_axial - 1:
                triangles.append((b, d, c))
    return np.array(triangles)


def write_fish_stl(
    path: Path, length: float, width: float, height: float, head: tuple[float, float, float]
) -> Path:
    """Write the body of :func:`surface_triangles` as an STL file and return its path."""
    lines = ["solid fish"]
    for triangle in surface_triangles(length, width, height, head):
        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        normal /= np.linalg.norm(normal)
        lines.append("  facet normal " + " ".join(f"{value:.9e}" for value in normal))
        lines.append("    outer loop")
        lines += ["      vertex " + " ".join(f"{x:.12e}" for x in corner) for corner in triangle]
        lines += ["    endloop", "  endfacet"]
    lines.append("endsolid fish")
    return write_text_once(path, "\n".join(lines) + "\n", keep_existing=True)
