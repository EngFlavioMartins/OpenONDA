"""The flat-plate wing of Chen et al. (2020) as a closed triangulated surface."""

import math
from pathlib import Path

import numpy as np

from openonda.core.file_output import write_text_once


def wing_corners(
    chord: float, span: float, root_radius: float, thickness: float, angle_of_attack: float
) -> np.ndarray:
    """Return the corners of the plate in m, shape (2, 2, 2, 3).

    The first three axes run along the span, the chord and the thickness. The span lies along +x
    from ``root_radius``. The leading edge is on the x axis; the chord points back (-y) and down
    (-z) at ``angle_of_attack`` degrees for a wing moving towards +y.
    """
    angle = math.radians(angle_of_attack)
    along_chord = np.array([0.0, -math.cos(angle), -math.sin(angle)])
    normal = np.array([0.0, -math.sin(angle), math.cos(angle)])  # out of the suction side
    corners = np.empty((2, 2, 2, 3))
    for i, radius in enumerate((root_radius, root_radius + span)):
        for j, distance in enumerate((0.0, chord)):
            for k, height in enumerate((-0.5 * thickness, 0.5 * thickness)):
                corners[i, j, k] = [radius, 0.0, 0.0] + distance * along_chord + height * normal
    return corners


def write_wing_stl(path: Path, *dimensions: float) -> Path:
    """Write the plate with outward normals; ``dimensions`` as in :func:`wing_corners`."""
    corners = wing_corners(*dimensions)
    centre = corners.reshape(-1, 3).mean(axis=0)
    lines = ["solid wing"]
    for axis in range(3):
        for side in range(2):
            face = np.take(corners, side, axis=axis)
            ring = [face[0, 0], face[1, 0], face[1, 1], face[0, 1]]
            normal = np.cross(ring[1] - ring[0], ring[2] - ring[0])
            if np.dot(normal, np.mean(ring, axis=0) - centre) < 0.0:
                ring, normal = ring[::-1], -normal
            normal /= np.linalg.norm(normal)
            for triangle in ((ring[0], ring[1], ring[2]), (ring[0], ring[2], ring[3])):
                lines.append("  facet normal " + " ".join(f"{v:.12e}" for v in normal))
                lines.append("    outer loop")
                lines += ["      vertex " + " ".join(f"{v:.12e}" for v in p) for p in triangle]
                lines += ["    endloop", "  endfacet"]
    lines.append("endsolid wing")
    return write_text_once(path, "\n".join(lines) + "\n")
