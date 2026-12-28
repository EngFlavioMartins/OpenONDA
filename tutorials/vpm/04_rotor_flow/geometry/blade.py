#!/usr/bin/env python3
"""Lifting surface of one blade of the NTNU "Blind Test" model turbine.

    python -m geometry.blade    writes geometry/blade.json

Chord and twist come from ``reference_data/ntnu_bt_blade_geometry.csv``. The sections are stacked on
their quarter chord along +y, with x along the rotor axis downstream; the rotor turns about -x. The
surface runs from the first airfoil row of the table to the tip, because the root inboard of it is a
cylinder that carries no lift.

The surface is flat along the chord. The camber of the NREL S826 enters as its zero-lift angle of
-6.6 deg: every section is turned by it about the quarter chord, which gives the flat section the
lift of the cambered one at small incidence.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline

GEOMETRY_DIR = Path(__file__).resolve().parent
REFERENCE_DIR = GEOMETRY_DIR.parent / "reference_data"
PLANFORM_FILE = REFERENCE_DIR / "ntnu_bt_blade_geometry.csv"
AIRFOIL_FILE = REFERENCE_DIR / "s826_coordinates.csv"
OUTPUT_FILE = GEOMETRY_DIR / "blade.json"

ROOT_RADIUS = 0.055  # m, first airfoil row of the table
TIP_RADIUS = 0.447  # m
STACKING_FRACTION = 0.25  # of the chord, from the leading edge
SPANWISE_STRIPS = 32  # of 12.3 mm, about one particle spacing
CHORDWISE_PANELS = 6
CAMBER_POINTS = 20001  # of the integral over the camber line


def read_planform(path: Path = PLANFORM_FILE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return radius (m), chord (m) and twist (deg) of the airfoil rows of the table."""
    with path.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["section"] != "cylinder"]
    radius, chord, twist = (
        np.array([float(row[key]) for row in rows]) for key in ("r_m", "chord_m", "twist_deg")
    )
    return radius, chord, twist


def zero_lift_angle(path: Path = AIRFOIL_FILE) -> float:
    """Return the zero-lift angle in rad of the camber line of a section, by thin-airfoil theory."""
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    angle = np.linspace(0.0, np.pi, CAMBER_POINTS)
    x = 0.5 * (1.0 - np.cos(angle))
    camber = np.zeros_like(x)
    for surface in ("upper", "lower"):
        points = np.array(
            [
                (float(row["x_over_c"]), float(row["y_over_c"]))
                for row in rows
                if row["surface"] == surface
            ]
        )
        station = np.arccos(np.clip(1.0 - 2.0 * points[:, 0], -1.0, 1.0))
        station, first = np.unique(station, return_index=True)
        camber += 0.5 * CubicSpline(station, points[first, 1])(angle)
    slope = np.gradient(camber, x)
    inner = slice(1, -1)  # the slope is singular at both ends, the integrand is not
    integrand = slope[inner] * (np.cos(angle[inner]) - 1.0)
    return float(-np.trapezoid(integrand, angle[inner]) / np.pi)


def section_edges(radius: float, chord: float, twist: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the leading and trailing edge in m of the flat section at a radius in m.

    ``twist`` is the angle in rad between the chord and the rotor plane.
    """
    direction = np.array([np.sin(twist), 0.0, np.cos(twist)])  # from leading to trailing edge
    centre = np.array([0.0, radius, 0.0])
    leading = centre - STACKING_FRACTION * chord * direction
    trailing = centre + (1.0 - STACKING_FRACTION) * chord * direction
    return leading, trailing


def blade_surface() -> dict[str, Any]:
    """Return the surface of one blade as the solver reads it from JSON."""
    table_radius, table_chord, table_twist = read_planform()
    alpha_zero = zero_lift_angle()
    radii = np.linspace(ROOT_RADIUS, TIP_RADIUS, SPANWISE_STRIPS + 1)
    chord = np.interp(radii, table_radius, table_chord)
    # The incidence is the inflow angle minus the twist, so the camber takes from the twist
    twist = np.radians(np.interp(radii, table_radius, table_twist)) + alpha_zero
    stations = [section_edges(*section) for section in zip(radii, chord, twist, strict=True)]
    segments = []
    for index, ((a, d), (b, c)) in enumerate(zip(stations[:-1], stations[1:], strict=True)):
        corners = {"a": a.tolist(), "b": b.tolist(), "c": c.tolist(), "d": d.tolist()}
        segments.append(
            {
                "uid": f"ntnu_bt_blade_segment_{index}",
                "vertex_position": corners,
                "n_chordwise_panels": CHORDWISE_PANELS,
                "n_spanwise_panels": 1,
            }
        )
    area = float(np.trapezoid(chord, radii))
    return {
        "uid": "ntnu_bt_blade",
        "alpha_zero_lift_degrees": np.degrees(alpha_zero),
        "wings": [{"uid": "ntnu_bt_blade_0", "symmetry": 0, "segments": segments}],
        "refs": {
            "area": area,
            "chord": area / (TIP_RADIUS - ROOT_RADIUS),
            "span": TIP_RADIUS - ROOT_RADIUS,
            "geometry_centre": [0.0, 0.0, 0.0],
            "reference_point": [0.0, 0.0, 0.0],
        },
    }


def main() -> None:
    """Write the surface."""
    surface = blade_surface()
    OUTPUT_FILE.write_text(json.dumps(surface, indent=1) + "\n", encoding="utf-8")
    angle = surface["alpha_zero_lift_degrees"]
    print(f"  Saved: {OUTPUT_FILE}, {SPANWISE_STRIPS} strips, S826 zero-lift angle {angle:.2f} deg")


if __name__ == "__main__":
    main()
