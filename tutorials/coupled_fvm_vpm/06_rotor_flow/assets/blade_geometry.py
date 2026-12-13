"""Closed STL surfaces of the three blades of the NTNU "Blind Test" model wind turbine.

The planform is Table C.1 of the Blind Test 5 invitation (Sætran et al. 2017, Zenodo 1218555;
the same blade as Table 3 of the Blind Test 1 report, ``assets/references/ntnu_bt_blade_geometry.csv``):
chord and twist at 30 radial stations; the section is the NREL S826 airfoil
(``assets/references/s826_coordinates.csv``), joined to the root cylinder of
13.5 mm diameter by a transition that the table places between r = 0.049 and 0.055 m. The twist is measured
from the rotor plane; the cylinder rows carry the flag value 120 deg, which this builder does not
use (a circle has no orientation).

Choices the published geometry does not fix, all named here and in the README:

- the sections are stacked on a straight radial line through their quarter chord (the
  cylinder through its centre);
- the transition from the cylinder to the airfoil is a smoothstep blend between r = 0.046 and
  0.058 m, centred on the published linear one (0.049 to 0.055 m): the linear blend swept the
  trailing edge 24 mm aft over 6 mm of span between two kinks, and the mesh left sliver cells
  with their centres inside the blade there; the smooth blend sweeps it less steeply (at
  most 3.4 mm per mm of span against 4) and has no kink. It lies within 13 mm of the hub,
  where the blade carries no measurable load;
- the blade ends at the hub radius, r = 0.045 m, in a flat cap: the hub and nacelle are not
  meshed; it ends at R = 0.447 m in a flat cap, with the chord and twist of the last row of
  Table 3 (r = 0.4425 m) from there to the tip;
- the trailing edge, sharp in the S826 coordinates, has a flat base: thickness is added
  linearly in chord, half on each side of the camber line, up to ``TRAILING_EDGE_BASE``
  (0.9 mm on the outer blade, about 1.2 times the 0.75 mm blade cells; the mesher's wall
  projection inverts the wall layer over a base narrower than its cells) and to
  ``ROOT_TRAILING_EDGE_BASE`` (2.4 mm) inboard of r = 0.075 m, narrowing linearly to 0.9 mm
  at r = 0.10 m. With the 0.75 mm cells a root base of 1.5 mm inverted the wall layer at the
  root, and of 0.9 mm left a fluid-cell centre 0.22 mm inside the blade there (README, mesh).

Coordinates: x along the rotor axis, downstream; blade 0 along +y; the rotor turns about -x,
so blade 0 moves towards -z; the suction side faces downstream.
"""

import csv
import os
import time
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
AIRFOIL_START = 0.055  # m, first S826 row of Table 3 (end of the published linear transition)
ROOT_BLEND = (0.046, 0.058)  # m, smoothstep blend from the cylinder to the airfoil (not published)
ROOT_SPANWISE_SPACING = 0.001  # m, lofted stations through the blend
STACKING_CHORD_FRACTION = 0.25  # sections stacked on their quarter chord (not published)
TRAILING_EDGE_BASE = 0.9e-3  # m, flat base of the outer blade
ROOT_TRAILING_EDGE_BASE = 2.4e-3  # m, flat base inboard of BASE_BLEND_START
BASE_BLEND_START = 0.075  # m, the base narrows from the root value from here outward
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
    fraction = np.clip((radius - BASE_BLEND_START) / (BASE_BLEND_END - BASE_BLEND_START), 0.0, 1.0)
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

    if radius <= ROOT_BLEND[0]:
        return cylinder_at()
    if radius >= ROOT_BLEND[1]:
        return airfoil_at(radius)
    # Smoothstep in radius: no kink in the trailing edge at either end of the blend
    s = (radius - ROOT_BLEND[0]) / (ROOT_BLEND[1] - ROOT_BLEND[0])
    fraction = s * s * (3.0 - 2.0 * s)
    start, end = cylinder_at(), airfoil_at(max(radius, AIRFOIL_START))
    start[:, 1] = end[:, 1] = radius
    return (1.0 - fraction) * start + fraction * end


# Spinner and nacelle of the T2 turbine (BT5 invitation Fig. A.2, references/ntnu_bt_geometry.json):
# one body of revolution of diameter 90 mm about the rotor axis, the nose 0.097 m ahead of the rotor
# plane, an "almost semi-spherical" hub cover (a hemisphere here; the exact contour is not
# published), the cylinder to 0.527 m and a rounded rear end of radius 45 mm to 0.572 m. No tower
NACELLE_RADIUS = 0.045  # m
NACELLE_NOSE = -0.097  # m, x of the hub-cover nose
NACELLE_REAR = 0.572  # m, x of the end of the rounded rear
# With the nacelle the blades end 6 mm off its surface. Overlapping closed surfaces left irregular
# wall edges at the junction, and with 3 mm nacelle cells the gap could not hold the change from
# the 0.75 mm blade cells (faces sharing two edges beside the roots, mesher tests of 11 Dec). The
# nacelle now takes 1.5 mm cells, and 6 mm holds two cells of each size. The root cylinder of
# 13.5 mm there carries no measurable load
NACELLE_ROOT_RADIUS = 0.051  # m
N_NACELLE_AZIMUTHS = 256
NACELLE_AXIAL_SPACING = 0.004  # m


def nacelle_profile():
    """(x, r) of the nacelle outline from the nose to the rear, ends on the axis."""
    radius = NACELLE_RADIUS
    nose_centre = NACELLE_NOSE + radius
    rear_centre = NACELLE_REAR - radius
    angles = np.linspace(0.5 * np.pi, 0.0, 33)[:-1]
    nose = np.column_stack((nose_centre - radius * np.sin(angles), radius * np.cos(angles)))
    n = max(1, int(np.ceil((rear_centre - nose_centre) / NACELLE_AXIAL_SPACING)))
    body = np.column_stack((np.linspace(nose_centre, rear_centre, n + 1), np.full(n + 1, radius)))
    angles = np.linspace(0.0, 0.5 * np.pi, 33)[1:]
    rear = np.column_stack((rear_centre + radius * np.sin(angles), radius * np.cos(angles)))
    profile = np.vstack((nose, body, rear))
    profile[0, 1] = profile[-1, 1] = 0.0
    return profile


def nacelle_triangles(n_azimuths=N_NACELLE_AZIMUTHS):
    """Triangles, shape (n, 3, 3), of the closed nacelle, outward oriented."""
    profile = nacelle_profile()
    theta = np.linspace(0.0, 2.0 * np.pi, n_azimuths, endpoint=False)
    inner = profile[1:-1]
    rings = [np.column_stack((np.full(n_azimuths, x), r * np.cos(theta), r * np.sin(theta))) for x, r in inner]
    vertices = np.vstack([[[profile[0, 0], 0.0, 0.0]], *rings, [[profile[-1, 0], 0.0, 0.0]]])
    nose, tail = 0, len(vertices) - 1
    triangles = []
    for i in range(n_azimuths):
        j = (i + 1) % n_azimuths
        triangles.append((nose, 1 + j, 1 + i))
    for k in range(len(rings) - 1):
        a, b = 1 + k * n_azimuths, 1 + (k + 1) * n_azimuths
        for i in range(n_azimuths):
            j = (i + 1) % n_azimuths
            triangles += [(a + i, a + j, b + j), (a + i, b + j, b + i)]
    last = 1 + (len(rings) - 1) * n_azimuths
    for i in range(n_azimuths):
        j = (i + 1) % n_azimuths
        triangles.append((last + i, last + j, tail))
    faces = vertices[np.asarray(triangles)]
    volume = np.einsum("ij,ij->i", faces[:, 0], np.cross(faces[:, 1], faces[:, 2])).sum() / 6.0
    return faces[:, ::-1] if volume < 0.0 else faces


def station_radii(root_radius=HUB_RADIUS):
    """Lofted stations: the rows of Table 3 inside the blade, the transition ends, the hub and
    tip radii and the ends of the base blend, filled to ``SPANWISE_SPACING``
    (``ROOT_SPANWISE_SPACING`` through the root blend)."""
    table_radius = read_planform()[0]
    marks = np.unique(
        np.concatenate(
            (
                [root_radius, *ROOT_BLEND, AIRFOIL_START, BASE_BLEND_START, BASE_BLEND_END, TIP_RADIUS],
                table_radius[(table_radius > root_radius) & (table_radius < TIP_RADIUS)],
            )
        )
    )
    marks = marks[marks >= root_radius]
    radii = [marks[0]]
    for start, end in zip(marks[:-1], marks[1:]):
        spacing = ROOT_SPANWISE_SPACING if end <= ROOT_BLEND[1] + 1e-12 else SPANWISE_SPACING
        n = max(1, int(np.ceil((end - start) / spacing)))
        radii.extend(np.linspace(start, end, n + 1)[1:])
    return np.array(radii)


def rotate_about_axis(points, azimuth_degrees):
    """Rotate points about +x by ``azimuth_degrees`` (right-hand rule)."""
    angle = np.radians(azimuth_degrees)
    cos, sin = np.cos(angle), np.sin(angle)
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, cos, -sin], [0.0, sin, cos]])
    return points @ rotation.T


def blade_triangles(azimuth_degrees=0.0, base_scale=1.0, thickness_scale=1.0, root_radius=HUB_RADIUS):
    """Triangles, shape (n, 3, 3), of one closed blade, outward oriented."""
    rings = [
        rotate_about_axis(section_outline(r, base_scale, thickness_scale), azimuth_degrees)
        for r in station_radii(root_radius)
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

    Returns the enclosed volume (m^3) and the smallest triangle area; raises when an edge is not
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


def write_blade_stl(path, azimuth_degrees=0.0, base_scale=1.0, thickness_scale=1.0, root_radius=HUB_RADIUS):
    """Write one blade as an ASCII STL and return its path."""
    faces = blade_triangles(azimuth_degrees, base_scale, thickness_scale, root_radius)
    return write_stl(path, faces, f"blade{azimuth_degrees:g}")


def write_nacelle_stl(path):
    """Write the nacelle as an ASCII STL and return its path."""
    return write_stl(path, nacelle_triangles(), "nacelle")


def write_stl(path, faces, name):
    """Write a closed triangulation as an ASCII STL, keeping an existing file (below)."""
    check_closed(faces)
    lines = [f"solid {name}"]
    for triangle in faces:
        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        normal /= np.linalg.norm(normal)
        lines += [f"  facet normal {normal[0]:.9e} {normal[1]:.9e} {normal[2]:.9e}", "    outer loop"]
        lines += [f"      vertex {x:.9e} {y:.9e} {z:.9e}" for x, y, z in triangle]
        lines += ["    endloop", "  endfacet"]
    lines.append(f"endsolid {name}")
    text = "\n".join(lines) + "\n"
    path = Path(path)
    # An existing STL is kept: its last printed digits differ between machines (floating-point
    # round-off), and rewriting it would change the mesh-cache hash and remesh. OPENONDA_REMESH=1
    # rewrites it. Every MPI rank of a run executes setup.py, and replacing the same file from all
    # ranks raced on a parallel file system, so only the first rank writes; the others wait for it.
    remesh = os.environ.get("OPENONDA_REMESH", "").strip() not in ("", "0")
    existing = _read_text(path)
    if existing is not None and (existing == text or not remesh):
        return path
    if _mpi_rank() == 0:
        write_text_atomic(path, text)
        return path
    deadline = time.monotonic() + 300.0
    while time.monotonic() < deadline:
        current = _read_text(path)
        if current == text or (current is not None and not remesh and current.endswith("endsolid " + name + "\n")):
            return path
        time.sleep(0.5)
    raise RuntimeError(f"{path} was not written by rank 0 within 300 s")


def _read_text(path):
    try:
        return path.read_text()
    except (FileNotFoundError, OSError, UnicodeDecodeError):
        return None


def _mpi_rank():
    """Rank of this process from the launcher's environment (Open MPI, MPICH/PMI, Slurm), 0 if none."""
    for name in ("OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK", "SLURM_PROCID"):
        value = os.environ.get(name)
        if value is not None and value.strip().isdigit():
            return int(value)
    return 0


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
