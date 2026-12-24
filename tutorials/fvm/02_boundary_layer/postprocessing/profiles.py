"""Velocity profiles and skin friction of the plate at the end of the run."""

import numpy as np

import openonda.fvm as fvm

PROFILE_COLUMNS = ("station", "position_x", "position_y", "velocity_x", "velocity_y")
FRICTION_COLUMNS = (
    "position_x",
    "reynolds_number",
    "skin_friction_coefficient",
    "skin_friction_coefficient_blasius",
    "kinematic_pressure_wall",
    "velocity_x_top",
)


def velocity_profiles(
    fields: fvm.AnalysisSnapshot, stations: tuple[float, ...]
) -> list[list[float]]:
    """Return the velocity in the column of cells nearest to each station x in m."""
    x, y = fields.cell_centre[:, 0], fields.cell_centre[:, 1]
    # The cells along the plate have equal lengths.
    column_x = np.unique(np.round(x[x > 0], 12))
    spacing = np.min(np.diff(column_x))

    rows = []
    for station in stations:
        centre = column_x[np.argmin(np.abs(column_x - station))]
        column = np.flatnonzero(np.abs(x - centre) < 0.5 * spacing)
        for cell in column[np.argsort(y[column])]:
            rows.append([station, centre, y[cell], *fields.velocity[cell, :2]])
    return rows


def skin_friction(
    fields: fvm.AnalysisSnapshot, kinematic_viscosity: float, freestream_velocity: float
) -> list[tuple[float, ...]]:
    """Return the friction along the plate from the velocity u in the first cells at the wall.

    The wall shear stress is mu u / y with the height y of the cell centre;
    0.664 / sqrt(Re_x) is the Blasius friction coefficient.
    """
    x, y = fields.cell_centre[:, 0], fields.cell_centre[:, 1]
    velocity = fields.velocity[:, 0]
    wall_height = y.min()
    wall = np.flatnonzero((np.abs(y - wall_height) < 1e-12) & (x > 0.0))
    wall = wall[np.argsort(x[wall])]
    top = np.flatnonzero(np.abs(y - y.max()) < 1e-12)
    top = top[np.argsort(x[top])]

    reynolds_number = freestream_velocity * x[wall] / kinematic_viscosity
    friction = 2.0 * kinematic_viscosity * velocity[wall] / (wall_height * freestream_velocity**2)
    return list(
        zip(
            x[wall],
            reynolds_number,
            friction,
            0.664 / np.sqrt(reynolds_number),
            fields.kinematic_pressure[wall],
            np.interp(x[wall], x[top], velocity[top]),
            strict=True,
        )
    )
