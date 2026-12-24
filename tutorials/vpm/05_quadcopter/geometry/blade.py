"""Lifting surface of one quadcopter blade: flat, tapered and twisted.

The quarter chord lies on the +y axis. A blade that turns counter-clockwise about z moves towards
-x there, so its leading edge is at -x; the clockwise blade is its mirror image. A positive pitch
raises the leading edge and gives upward thrust.
"""

from __future__ import annotations

import numpy as np

from openonda.vpm.vlm.geometry import Aircraft, Wing, WingSegment

QUARTER_CHORD = 0.25


def rotor_blade(
    radii: tuple[float, float],
    chords: tuple[float, float],
    pitches: tuple[float, float],
    n_chordwise_panels: int,
    n_spanwise_panels: int,
    *,
    clockwise: bool,
) -> Aircraft:
    """Return a blade.

    Parameters
    ----------
    radii, chords : tuple of float
        Radius and chord in m at the hub and at the tip.
    pitches : tuple of float
        Pitch in degrees at the hub and at the tip.
    n_chordwise_panels, n_spanwise_panels : int
        Number of panels.
    clockwise : bool
        Sense of rotation seen from +z.
    """
    leading_side = 1.0 if clockwise else -1.0

    def edge_point(end: int, chord_fraction: float) -> np.ndarray:
        """Point at the hub (0) or tip (1), a fraction of the chord ahead of the quarter chord."""
        pitch = np.radians(pitches[end])
        ahead = chord_fraction * chords[end]
        return np.array([leading_side * ahead * np.cos(pitch), radii[end], ahead * np.sin(pitch)])

    leading = [edge_point(end, QUARTER_CHORD) for end in (0, 1)]
    trailing = [edge_point(end, QUARTER_CHORD - 1.0) for end in (0, 1)]
    if not clockwise:  # keep the normal of the mirrored panel upwards
        leading.reverse()
        trailing.reverse()
    corners = {"a": leading[0], "b": leading[1], "c": trailing[1], "d": trailing[0]}
    wing = Wing(uid="blade_0", symmetry=0)
    wing.add_segment(WingSegment("blade_segment", corners, n_chordwise_panels, n_spanwise_panels))
    aircraft = Aircraft(uid="rotor_blade")
    aircraft.add_wing(wing)
    return aircraft
