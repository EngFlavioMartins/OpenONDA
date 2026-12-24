"""Pressure coefficient on the airfoil at the end of the run."""

import openonda.fvm as fvm

COLUMNS = ("position_x_over_chord", "position_y_over_chord", "pressure_coefficient")


def surface_pressure(
    fields: fvm.AnalysisSnapshot, chord: float, freestream_velocity: float
) -> list[tuple[float, ...]]:
    """Return x/c from the leading edge, y/c and C_p of the wall faces, sorted along the chord."""
    patch = fields.boundaries["airfoil"]
    x, y, _ = patch.face_centre.T
    # The quarter chord is at the origin; the pressure is per unit density.
    pressure_coefficient = patch.kinematic_pressure / (0.5 * freestream_velocity**2)
    return sorted(zip(x / chord + 0.25, y / chord, pressure_coefficient, strict=True))
