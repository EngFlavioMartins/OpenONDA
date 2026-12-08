"""Closed STL surfaces of the three blades of the NTNU "Blind Test" model wind turbine.

The planform is Table C.1 of the Blind Test 5 invitation (Sætran et al. 2017, Zenodo 1218555;
the same blade as Table 3 of the Blind Test 1 report, ``assets/references/ntnu_bt_blade_geometry.csv``):
chord and twist at 30 radial stations; the section is the NREL S826 airfoil
(``assets/references/s826_coordinates.csv``), joined to the root cylinder of
13.5 mm diameter by a linear transition between r = 0.049 and 0.055 m. The twist is measured
from the rotor plane; the cylinder rows carry the flag value 120°, which this builder does not
use (a circle has no orientation).

Choices the published geometry does not fix, all named here and in the README:

- the sections are stacked on a straight radial line through their quarter chord (the
  cylinder through its centre);
- the blade ends at the hub radius, r = 0.045 m, in a flat cap: the hub and nacelle are not
  meshed; it ends at R = 0.447 m in a flat cap, with the chord and twist of the last row of
  Table 3 (r = 0.4425 m) from there to the tip;
- the trailing edge, sharp in the S826 coordinates, has a flat base: thickness is added
  linearly in chord, half on each side of the camber line, up to ``TRAILING_EDGE_BASE``
  (0.9 mm on the outer blade, about 1.2 times the trailing-edge cells of the mesh; the mesher's
  wall projection inverts the wall layer over a base narrower than its cells) and to
  ``ROOT_TRAILING_EDGE_BASE`` inboard, wider than the blade cells, where no trailing-edge
  refinement runs.

Coordinates: x along the rotor axis, downstream; blade 0 along +y; the rotor turns about -x,
so blade 0 moves towards -z; the suction side faces downstream.
"""

import csv
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from openonda.core.file_output import write_text_atomic

ASSETS = Path(__file__).resolve().parent
GEOMETRY_FILE = ASSETS / "references" / "ntnu_bt_blade_geometry.csv"
AIRFOIL_FILE = ASSETS / "references" / "s826_coordinates.csv"

HUB_RADIUS = 0.045  # m, hub cover and nacelle diameter 90 mm (blades mount on a 68 mm hub inside it): the blade starts here
TIP_RADIUS = 0.447  # m, D = 0.894 m
CYLINDER_DIAMETER = 0.0135  # m
CYLINDER_END = 0.049  # m, last cylinder row of Table 3
AIRFOIL_START = 0.055  # m, first S826 row of Table 3 (end of the linear transition)
STACKING_CHORD_FRACTION = 0.25  # sections stacked on their quarter chord (not published)
TRAILING_EDGE_BASE = 0.9e-3  # m, flat base of the outer blade
ROOT_TRAILING_EDGE_BASE = 2.4e-3  # m, flat base inboard of TRAILING_EDGE_REFINEMENT_START
TRAILING_EDGE_REFINEMENT_START = 0.075  # m, refinement boxes along the base from here outward
TRAILING_EDGE_AFT_FRACTION = 0.85  # the refinement boxes cover the chord from here to the base
LEADING_EDGE_FRACTION = 0.05  # boxes of the same cells cover the chord from the leading edge to here
TRAILING_EDGE_BOX_MARGIN = 3.0  # cells by which a box reaches past the strip it covers
BASE_BLEND_END = 0.10  # m, the base narrows linearly from the root value to the outer value
N_SECTION_POINTS = 97  # points per surface (lower and upper) of a section
SPANWISE_SPACING = 0.004  # m, largest distance between lofted stations


def read_planform(path=GEOMETRY_FILE):
    """Radius, chord and twist (deg) of Table 3, and the section kind of each row."""
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    radius = np.array([float(row["r_m"]) for row in rows])
    chord = np.array([float(row["chord_m"]) for row in rows])
    twist = np.array([float(row["twist_deg"]) for row in rows])
    kind = [row["section"] for row in rows]
    return radius, chord, twist, kind


def read_airfoil(path=AIRFOIL_FILE):
    """Upper and lower surface of the S826, each (x/c, y/c) from leading to trailing edge."""
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    surfaces = {}
    for name in ("upper", "lower"):
        points = np.array(
            [(float(row["x_over_c"]), float(row["y_over_c"])) for row in rows if row["surface"] == name]
        )
        surfaces[name] = points[np.argsort(points[:, 0], kind="stable")]
    return surfaces["upper"], surfaces["lower"]


def _surface_spline(points):
    """y/c of one surface as a smooth function of the angle b, x/c = (1 - cos b)/2."""
    angle = np.arccos(np.clip(1.0 - 2.0 * points[:, 0], -1.0, 1.0))
    angle, keep = np.unique(angle, return_index=True)
    return CubicSpline(angle, points[keep, 1])


def airfoil_section(chord, base, n_points=N_SECTION_POINTS):
    """Lower and upper surface (x/c, y/c), leading to trailing edge, with a flat base.

    The S826 is resampled with cosine spacing; ``base`` (m) is added to its thickness in
    proportion to x/c, half on each side of the camber line, which stays unchanged.
    """
    upper, lower = read_airfoil()
    angle = np.linspace(0.0, np.pi, n_points)
    x = 0.5 * (1.0 - np.cos(angle))
    y_upper = _surface_spline(upper)(angle)
    y_lower = _surface_spline(lower)(angle)
    y_upper[0] = y_lower[0] = 0.0
    opening = 0.5 * base / chord * x
    return np.column_stack((x, y_lower - opening)), np.column_stack((x, y_upper + opening))


def circle_section(base, diameter=CYLINDER_DIAMETER, n_points=N_SECTION_POINTS):
    """Circle of ``diameter`` in chord coordinates (x/d from 0 to 1, centre at 0.5), with the
    same parametrisation as the airfoil and a flat base of width ``base`` at its aft end."""
    half_angle = np.arcsin(min(base / diameter, 0.9))
    angle = np.linspace(0.0, np.pi - half_angle, n_points)
    x = 0.5 * (1.0 - np.cos(angle))
    y = 0.5 * np.sin(angle)
    return np.column_stack((x, -y)), np.column_stack((x, y))


def base_width(radius, base_scale=1.0):
    """Width of the flat trailing-edge base at ``radius``, m; ``base_scale`` widens it for the
    coarse check meshes of ``setup.py --coarse``."""
    fraction = np.clip((radius - TRAILING_EDGE_REFINEMENT_START) / (BASE_BLEND_END - TRAILING_EDGE_REFINEMENT_START), 0.0, 1.0)
    return base_scale * (ROOT_TRAILING_EDGE_BASE + fraction * (TRAILING_EDGE_BASE - ROOT_TRAILING_EDGE_BASE))


def section_outline(radius, base_scale=1.0, thickness_scale=1.0):
    """Closed outline of the blade section at ``radius`` in blade-0 coordinates, shape (n, 3).

    Lower surface from the leading edge to the base, then upper surface from the base back to
    the point after the leading edge. ``thickness_scale`` thickens the airfoil about its camber
    line, for the coarse check meshes of ``setup.py --coarse`` only.
    """
    table_radius, table_chord, table_twist, kind = read_planform()
    airfoil_rows = [index for index, name in enumerate(kind) if name != "cylinder"]
    first = airfoil_rows[0]
    base = float(base_width(radius, base_scale))

    def placed(lower, upper, chord, twist_degrees, pivot):
        twist = np.radians(twist_degrees)
        tangent = np.array([np.sin(twist), 0.0, np.cos(twist)])  # leading to trailing edge
        normal = np.array([np.cos(twist), 0.0, -np.sin(twist)])  # towards the suction side
        outline = np.vstack((lower, upper[-1:0:-1]))
        return (
            radius * np.array([0.0, 1.0, 0.0])
            + np.outer((outline[:, 0] - pivot) * chord, tangent)
            + np.outer(outline[:, 1] * chord, normal)
        )

    def airfoil_at(r):
        chord = np.interp(r, table_radius[airfoil_rows], table_chord[airfoil_rows])
        twist = np.interp(r, table_radius[airfoil_rows], table_twist[airfoil_rows])
        lower, upper = airfoil_section(chord, base)
        if thickness_scale != 1.0:
            camber = 0.5 * (lower[:, 1] + upper[:, 1])
            lower[:, 1] = camber + thickness_scale * (lower[:, 1] - camber)
            upper[:, 1] = camber + thickness_scale * (upper[:, 1] - camber)
        return placed(lower, upper, chord, twist, STACKING_CHORD_FRACTION)

    def cylinder_at():
        lower, upper = circle_section(base)
        # The circle has no orientation: it takes the twist of the first airfoil row, so the
        # transition does not turn
        return placed(lower, upper, CYLINDER_DIAMETER, table_twist[first], 0.5)

    if radius <= CYLINDER_END:
        return cylinder_at()
    if radius >= AIRFOIL_START:
        return airfoil_at(radius)
    fraction = (radius - CYLINDER_END) / (AIRFOIL_START - CYLINDER_END)
    start, end = cylinder_at(), airfoil_at(AIRFOIL_START)
    start[:, 1] = end[:, 1] = radius
    return (1.0 - fraction) * start + fraction * end


def station_radii():
    """Lofted stations: the rows of Table 3 inside the blade, the transition ends, the hub and
    tip radii and the start of the trailing-edge refinement, filled to ``SPANWISE_SPACING``."""
    table_radius = read_planform()[0]
    marks = np.unique(
        np.concatenate(
            (
                [HUB_RADIUS, CYLINDER_END, AIRFOIL_START, TRAILING_EDGE_REFINEMENT_START, BASE_BLEND_END, TIP_RADIUS],
                table_radius[(table_radius > HUB_RADIUS) & (table_radius < TIP_RADIUS)],
            )
        )
    )
    radii = [marks[0]]
    for start, end in zip(marks[:-1], marks[1:]):
        n = max(1, int(np.ceil((end - start) / SPANWISE_SPACING)))
        radii.extend(np.linspace(start, end, n + 1)[1:])
    return np.array(radii)


def rotate_about_axis(points, azimuth_degrees):
    """Rotate points about +x by ``azimuth_degrees`` (right-hand rule)."""
    angle = np.radians(azimuth_degrees)
    cos, sin = np.cos(angle), np.sin(angle)
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, cos, -sin], [0.0, sin, cos]])
    return points @ rotation.T


def blade_triangles(azimuth_degrees=0.0, base_scale=1.0, thickness_scale=1.0):
    """Triangles, shape (n, 3, 3), of one closed blade, outward oriented."""
    rings = [
        rotate_about_axis(section_outline(r, base_scale, thickness_scale), azimuth_degrees)
        for r in station_radii()
    ]
    n_outline = len(rings[0])
    n_chord = (n_outline + 1) // 2  # lower-surface points, the lower base point included
    vertices = np.vstack(rings)
    triangles = []
    for k in range(len(rings) - 1):
        root, tip = k * n_outline, (k + 1) * n_outline
        for i in range(n_outline):
            j = (i + 1) % n_outline
            triangles += [(root + i, root + j, tip + j), (root + i, tip + j, tip + i)]

    # Flat caps: strips between lower point i and upper point i at the same chord position; the
    # last strip ends on the base edge
    def upper_point(i):
        return (n_outline - i) % n_outline

    cap = [(i, i + 1, upper_point(i + 1)) for i in range(n_chord - 1)]
    cap += [(i, upper_point(i + 1), upper_point(i)) for i in range(1, n_chord - 1)]
    last = (len(rings) - 1) * n_outline
    triangles += [(last + a, last + b, last + c) for a, b, c in cap]
    triangles += [(a, c, b) for a, b, c in cap]
    faces = vertices[np.asarray(triangles)]
    volume = np.einsum("ij,ij->i", faces[:, 0], np.cross(faces[:, 1], faces[:, 2])).sum() / 6.0
    return faces[:, ::-1] if volume < 0.0 else faces


def check_closed(faces, tolerance=1.0e-12):
    """Check that a triangulation is a closed, consistently oriented, outward surface.

    Returns the enclosed volume (m³) and the smallest triangle area; raises when an edge is not
    shared by exactly two triangles in opposite directions or when a triangle is degenerate.
    """
    points = faces.reshape(-1, 3)
    unique, index = np.unique(np.round(points / tolerance ** 0.5).astype(np.int64), axis=0, return_inverse=True)
    triangles = index.reshape(-1, 3)
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    forward = {tuple(edge) for edge in edges}
    if len(forward) != len(edges):
        raise ValueError("an oriented edge appears twice: the orientation is not consistent")
    unmatched = [edge for edge in forward if (edge[1], edge[0]) not in forward]
    if unmatched:
        raise ValueError(f"{len(unmatched)} edges have no opposite edge: the surface is open")
    area = 0.5 * np.linalg.norm(np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]), axis=1)
    if area.min() <= 0.0:
        raise ValueError("degenerate triangle")
    volume = np.einsum("ij,ij->i", faces[:, 0], np.cross(faces[:, 1], faces[:, 2])).sum() / 6.0
    if volume <= 0.0:
        raise ValueError("the surface encloses a negative volume: it faces inward")
    return float(volume), float(area.min())


def write_blade_stl(path, azimuth_degrees=0.0, base_scale=1.0, thickness_scale=1.0):
    """Write one blade as an ASCII STL and return its path."""
    faces = blade_triangles(azimuth_degrees, base_scale, thickness_scale)
    check_closed(faces)
    name = f"blade{azimuth_degrees:g}"
    lines = [f"solid {name}"]
    for triangle in faces:
        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        normal /= np.linalg.norm(normal)
        lines += [f"  facet normal {normal[0]:.9e} {normal[1]:.9e} {normal[2]:.9e}", "    outer loop"]
        lines += [f"      vertex {x:.9e} {y:.9e} {z:.9e}" for x, y, z in triangle]
        lines += ["    endloop", "  endfacet"]
    lines.append(f"endsolid {name}")
    write_text_atomic(Path(path), "\n".join(lines) + "\n")
    return Path(path)


def trailing_edge_boxes(azimuth_degrees, cell_size, base_scale=1.0, thickness_scale=1.0):
    """Axis-aligned boxes that together cover the thin aft part of one blade, from
    ``TRAILING_EDGE_AFT_FRACTION`` of the chord to the flat base, from
    ``TRAILING_EDGE_REFINEMENT_START`` to the tip.

    The S826 is less than two blade cells thick over its last fifth of chord, not at the base
    alone: boxes along the base only left irregular wall connections where that wedge meets the
    base. Boxes of the same cells cover the first ``LEADING_EDGE_FRACTION`` of the chord too:
    with blade cells alone, single fluid cells along the leading edge kept their centre inside
    the blade. The strip between two stations is cut into pieces no longer than eight cells along
    the span; each box bounds one piece and reaches ``TRAILING_EDGE_BOX_MARGIN`` cells past it.
    Boxes stop short of the root cap.
    """
    radii = station_radii()
    radii = radii[radii >= TRAILING_EDGE_REFINEMENT_START]
    rings = [
        rotate_about_axis(section_outline(r, base_scale, thickness_scale), azimuth_degrees) for r in radii
    ]
    n_outline = len(rings[0])
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, N_SECTION_POINTS)))
    boxes = []
    for part in (x >= TRAILING_EDGE_AFT_FRACTION, x <= LEADING_EDGE_FRACTION):
        # Lower-surface points of the part and the upper-surface points at the same chord positions
        lower = np.flatnonzero(part)
        upper = (n_outline - lower) % n_outline
        strips = np.array([np.vstack((ring[lower], ring[upper])) for ring in rings])
        boxes.extend(_strip_boxes(strips, cell_size))
    return tuple(boxes)


def _strip_boxes(strips, cell_size):
    """Boxes covering a chordwise strip between consecutive stations, in pieces of at most eight
    cells along the span, each reaching ``TRAILING_EDGE_BOX_MARGIN`` cells past its piece."""
    margin = TRAILING_EDGE_BOX_MARGIN * cell_size
    boxes = []
    for root, tip in zip(strips[:-1], strips[1:]):
        n_pieces = max(1, int(np.ceil(np.linalg.norm(tip[-1] - root[-1]) / (8.0 * cell_size))))
        for piece in range(n_pieces):
            corners = np.vstack(
                [root + (tip - root) * fraction for fraction in (piece / n_pieces, (piece + 1) / n_pieces)]
            )
            lower_corner, upper_corner = corners.min(axis=0) - margin, corners.max(axis=0) + margin
            boxes.append(tuple(float(value) for pair in zip(lower_corner, upper_corner) for value in pair))
    return boxes


def blade_summary():
    """Section properties used by the README: chord, thickness and base at a few radii."""
    rows = []
    for radius in (0.0675, 0.1, 0.2, 0.25, 0.3, 0.4, 0.4425):
        outline = section_outline(radius)
        n_chord = (len(outline) + 1) // 2
        lower = outline[:n_chord]
        upper = np.vstack((outline[:1], outline[-1 : n_chord - 1 : -1]))
        thickness = float(np.max(np.linalg.norm(upper[: len(lower)] - lower[: len(upper)], axis=1)))
        chord = float(np.linalg.norm(0.5 * (lower[-1] + outline[n_chord]) - lower[0]))
        rows.append((radius, chord, thickness, float(base_width(radius))))
    return rows


if __name__ == "__main__":
    for azimuth in (0.0,):
        faces = blade_triangles(azimuth)
        volume, smallest = check_closed(faces)
        print(f"blade at {azimuth:g} deg: {len(faces)} triangles, closed, volume {volume * 1e6:.2f} cm^3")
    for radius, chord, thickness, base in blade_summary():
        print(f"r = {radius:.4f} m: chord {chord * 1e3:.1f} mm, thickness {thickness * 1e3:.2f} mm, base {base * 1e3:.2f} mm")
