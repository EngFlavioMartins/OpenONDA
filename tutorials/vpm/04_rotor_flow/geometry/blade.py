#!/usr/bin/env python3
"""Lifting surface of one blade of the NTNU "Blind Test" model turbine, for the VLM.

The planform is the one of the coupled rotor (``tutorials/coupled_fvm_vpm/06_rotor_flow``):
chord and twist of Table C.1 of the Blind Test 5 invitation (Saetran et al. 2017, Zenodo 1218555,
``reference_data/ntnu_bt_blade_geometry.csv``), sections stacked on their quarter chord, x along the
rotor axis downstream, blade 0 along +y, the rotor turning about -x. The VLM surface is flat in
the chordwise direction, so the camber of the NREL S826 (``reference_data/s826_coordinates.csv``)
enters as its thin-airfoil zero-lift angle: every section is turned about its quarter chord by
alpha_L0 = -6.6 deg, which gives a flat plate the lift of the cambered section at small incidence.

The blade starts at the first airfoil row of the table, r = 0.055 m (inboard of it the root is a
cylinder that carries no lift), and ends at the tip, R = 0.447 m, with the chord and twist of the
last row. The span is split into strips of nearly one particle spacing.

Run from the case directory: python -m geometry.blade   (writes geometry/blade.json)
"""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

GEOMETRY_DIR = Path(__file__).resolve().parent
REFERENCE_DIR = GEOMETRY_DIR.parent / "reference_data"
GEOMETRY_FILE = REFERENCE_DIR / "ntnu_bt_blade_geometry.csv"
AIRFOIL_FILE = REFERENCE_DIR / "s826_coordinates.csv"
OUTPUT_FILE = GEOMETRY_DIR / "blade.json"

ROOT_RADIUS = 0.055  # m, first airfoil row of the table
TIP_RADIUS = 0.447  # m, D = 0.894 m
STACKING_CHORD_FRACTION = 0.25
SPANWISE_STRIPS = 32  # 12.3 mm each, about one particle spacing (12 mm)
CHORDWISE_PANELS = 6


def read_planform(path=GEOMETRY_FILE):
    """Radius, chord and twist (deg) of the airfoil rows of the table."""
    with open(path, newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["section"] != "cylinder"]
    return tuple(np.array([float(row[key]) for row in rows]) for key in ("r_m", "chord_m", "twist_deg"))


def zero_lift_angle(path=AIRFOIL_FILE):
    """Thin-airfoil zero-lift angle of the S826 camber line, rad (negative: positive camber)."""
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    angle = np.linspace(0.0, np.pi, 20001)
    x = 0.5 * (1.0 - np.cos(angle))
    camber = 0.0
    for name in ("upper", "lower"):
        points = np.array([(float(r["x_over_c"]), float(r["y_over_c"])) for r in rows if r["surface"] == name])
        b = np.arccos(np.clip(1.0 - 2.0 * points[:, 0], -1.0, 1.0))
        b, keep = np.unique(b, return_index=True)
        camber = camber + 0.5 * CubicSpline(b, points[keep, 1])(angle)
    slope = np.gradient(camber, x)
    inner = slice(1, -1)  # dz/dx is singular at both ends, the integrand is not
    return float(-np.trapezoid(slope[inner] * (np.cos(angle[inner]) - 1.0), angle[inner]) / np.pi)


def edges(radius, chord, twist):
    """Leading and trailing edge of the flat section at ``radius`` (blade 0, before rotation)."""
    tangent = np.array([np.sin(twist), 0.0, np.cos(twist)])  # leading to trailing edge
    centre = np.array([0.0, radius, 0.0])
    return (centre - STACKING_CHORD_FRACTION * chord * tangent,
            centre + (1.0 - STACKING_CHORD_FRACTION) * chord * tangent)


def blade_surface():
    table_radius, table_chord, table_twist = read_planform()
    alpha_zero = zero_lift_angle()
    radii = np.linspace(ROOT_RADIUS, TIP_RADIUS, SPANWISE_STRIPS + 1)
    chord = np.interp(radii, table_radius, table_chord)
    # The twist is measured from the rotor plane; the incidence is the inflow angle minus it, so
    # the camber (alpha_L0 < 0) adds to the incidence as a twist smaller by |alpha_L0|
    twist = np.radians(np.interp(radii, table_radius, table_twist)) + alpha_zero
    stations = [edges(r, c, t) for r, c, t in zip(radii, chord, twist)]
    segments = []
    for index in range(SPANWISE_STRIPS):
        (a, d), (b, c) = stations[index], stations[index + 1]
        segments.append({
            "uid": f"ntnu_bt_blade_segment_{index}",
            "vertex_position": {"a": a.tolist(), "b": b.tolist(), "c": c.tolist(), "d": d.tolist()},
            "n_chordwise_panels": CHORDWISE_PANELS,
            "n_spanwise_panels": 1,
        })
    area = float(np.trapezoid(chord, radii))
    # Reference values of one blade; moments refer to the rotor centre
    refs = {"area": area, "chord": area / (TIP_RADIUS - ROOT_RADIUS),
            "span": TIP_RADIUS - ROOT_RADIUS, "geometry_centre": [0.0, 0.0, 0.0],
            "reference_point": [0.0, 0.0, 0.0]}
    return {"uid": "ntnu_bt_blade", "alpha_zero_lift_degrees": np.degrees(alpha_zero),
            "wings": [{"uid": "ntnu_bt_blade_0", "symmetry": 0, "segments": segments}],
            "refs": refs}


def main():
    surface = blade_surface()
    OUTPUT_FILE.write_text(json.dumps(surface, indent=1) + "\n", encoding="utf-8")
    print(f"{OUTPUT_FILE}: {SPANWISE_STRIPS} strips x {CHORDWISE_PANELS} chordwise panels, "
          f"r = {ROOT_RADIUS}-{TIP_RADIUS} m, S826 zero-lift angle {surface['alpha_zero_lift_degrees']:.2f} deg")


if __name__ == "__main__":
    main()
