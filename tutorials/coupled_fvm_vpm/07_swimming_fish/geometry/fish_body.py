"""Analytic fish body: elliptic cross-sections under NACA four-digit width and height profiles.

The body runs along x from the snout at ``head`` over the length ``length``. Its half-width
and half-height follow the closed-trailing-edge NACA four-digit thickness law, scaled to
the maximum width and height, so the body has a round snout and a sharp tail.
"""

import math
from pathlib import Path

import numpy as np


def naca_thickness(xi: np.ndarray, ratio: float) -> np.ndarray:
    """Half-thickness of a closed NACA four-digit section of thickness ``ratio`` at chord fraction xi."""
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
    head: tuple[float, float, float] = (0.0, 0.0, 0.0),
    n_axial: int = 96,
    n_round: int = 48,
) -> np.ndarray:
    """Return the closed body surface as triangles, shape (n, 3, 3), normals outward, in m.

    ``width`` and ``height`` are the largest full width (y) and height (z). Axial stations
    are cosine-spaced, so the snout and the tail are resolved.
    """
    xi = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n_axial + 1)))
    # The NACA half-thickness peaks at ratio / 2, so the full width and height are as given
    half_width = naca_thickness(xi, width / length) * length
    half_height = naca_thickness(xi, height / length) * length
    angle = np.linspace(0.0, 2.0 * math.pi, n_round, endpoint=False)
    x = head[0] + xi * length
    rings = np.stack(
        (
            np.repeat(x[:, None], n_round, axis=1),
            head[1] + half_width[:, None] * np.cos(angle)[None],
            head[2] + half_height[:, None] * np.sin(angle)[None],
        ),
        axis=-1,
    )
    triangles = []
    for i in range(n_axial):
        for j in range(n_round):
            k = (j + 1) % n_round
            a, b, c, d = rings[i, j], rings[i + 1, j], rings[i + 1, k], rings[i, k]
            if i > 0:
                triangles.append((a, d, b))
            if i < n_axial - 1:
                triangles.append((b, d, c))
    return np.asarray(triangles)


def write_stl(path: Path, triangles: np.ndarray) -> Path:
    """Write ``triangles`` to an ASCII STL file and return its path."""
    lines = ["solid fish"]
    for triangle in triangles:
        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        normal = normal / max(float(np.linalg.norm(normal)), np.finfo(float).tiny)
        lines.append(f"  facet normal {normal[0]:.9e} {normal[1]:.9e} {normal[2]:.9e}")
        lines.append("    outer loop")
        lines.extend(f"      vertex {p[0]:.12e} {p[1]:.12e} {p[2]:.12e}" for p in triangle)
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid fish")
    path = Path(path)
    path.write_text("\n".join(lines) + "\n")
    return path
