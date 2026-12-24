"""Closed NACA four-digit wing with flat end caps, written as an STL surface."""

from pathlib import Path

import numpy as np

import openonda.fvm.mesher as msh

# The section is cut at this chord fraction and closed by a round trailing edge. A mesh leaves
# fluid-cell centres inside an edge thinner than its wall cells; the cut leaves a base of 20 mm.
TRAILING_EDGE_CUT = 0.927
TRAILING_EDGE_ARC_POINTS = 8  # outline points on the round trailing edge, its ends excluded


def naca4_section(code: str, chord: float, n_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the lower and upper surface points (x, y) from the leading to the trailing edge.

    The chord lies along x, centred on the origin. Cosine spacing clusters the
    points at both edges; the surfaces end at ``TRAILING_EDGE_CUT`` of the chord.
    """
    camber = int(code[0]) / 100.0
    camber_position = int(code[1]) / 10.0
    thickness = int(code[2:]) / 100.0
    x = TRAILING_EDGE_CUT * 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_points)))

    half_thickness = (
        5.0
        * thickness
        * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    )
    front = x < camber_position
    camber_line = np.where(
        front,
        camber / camber_position**2 * (2.0 * camber_position * x - x**2),
        camber
        / (1.0 - camber_position) ** 2
        * (1.0 - 2.0 * camber_position + 2.0 * camber_position * x - x**2),
    )
    slope = np.where(
        front,
        2.0 * camber / camber_position**2 * (camber_position - x),
        2.0 * camber / (1.0 - camber_position) ** 2 * (camber_position - x),
    )

    # The thickness is laid off normal to the camber line.
    angle = np.arctan(slope)
    lower = np.column_stack(
        (x + half_thickness * np.sin(angle), camber_line - half_thickness * np.cos(angle))
    )
    upper = np.column_stack(
        (x - half_thickness * np.sin(angle), camber_line + half_thickness * np.cos(angle))
    )
    centre = np.array([0.5, 0.0])
    return chord * (lower - centre), chord * (upper - centre)


def section_outline(code: str, chord: float, n_points: int, angle_of_attack: float) -> np.ndarray:
    """Return the outline: lower surface, round trailing edge, upper surface back.

    It runs counter-clockwise and holds the leading edge once. The trailing edge is a half
    circle on the segment between the two cut points, which meets both surfaces almost
    tangentially. The section is pitched nose-up by ``angle_of_attack`` in degrees about the
    mid-chord.
    """
    lower, upper = naca4_section(code, chord, n_points)
    centre = 0.5 * (lower[-1] + upper[-1])
    radial = lower[-1] - centre
    aft = np.array([-radial[1], radial[0]])  # the radius turned by a quarter turn towards +x
    theta = np.linspace(0.0, np.pi, TRAILING_EDGE_ARC_POINTS + 2)[1:-1]
    arc = centre + np.outer(np.cos(theta), radial) + np.outer(np.sin(theta), aft)
    alpha = np.radians(angle_of_attack)
    rotation = np.array([[np.cos(alpha), -np.sin(alpha)], [np.sin(alpha), np.cos(alpha)]])
    return np.vstack((lower, arc, upper[:0:-1])) @ rotation


def write_wing_stl(
    path: Path, code: str, chord: float, span: float, n_points: int, angle_of_attack: float
) -> Path:
    """Write the section extruded along z over the span and closed by flat tip caps.

    Every edge is shared by exactly two triangles and every normal points out
    of the solid, so the surface is watertight and consistently oriented.
    """
    outline = section_outline(code, chord, n_points, angle_of_attack)
    n_outline = len(outline)
    vertices = np.vstack(
        [np.column_stack((outline, np.full(n_outline, z))) for z in (-0.5 * span, 0.5 * span)]
    )
    after = [(i + 1) % n_outline for i in range(n_outline)]
    side = []
    for i, j in enumerate(after):
        side += [(i, j, n_outline + j), (i, n_outline + j, n_outline + i)]

    # Tip caps: strips between the lower point i and the upper point at the same chord position,
    # then a fan from the lower trailing-edge point over the round trailing edge
    upper = [(n_outline - i) % n_outline for i in range(n_points)]
    cap = [(i, i + 1, upper[i + 1]) for i in range(n_points - 1)]
    cap += [(i, upper[i + 1], upper[i]) for i in range(1, n_points - 1)]
    cap += [(n_points - 1, n_points + k, n_points + k + 1) for k in range(TRAILING_EDGE_ARC_POINTS)]
    tips = [(n_outline + a, n_outline + b, n_outline + c) for a, b, c in cap]
    tips += [(a, c, b) for a, b, c in cap]
    return msh.write_stl(path, vertices[np.asarray(side + tips)], name=f"naca{code}")
