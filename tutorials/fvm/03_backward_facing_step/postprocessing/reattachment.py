"""Reattachment length behind the step and the fields at the end of the run."""

import numpy as np

import openonda.fvm as fvm

HISTORY_COLUMNS = (
    "time",
    "reattachment_position_over_height",
    "min_near_wall_velocity",
    "max_continuity_error",
    "max_courant_number",
)
FIELD_COLUMNS = (
    "position_x_over_height",
    "position_y_over_height",
    "velocity_x",
    "velocity_y",
    "kinematic_pressure",
)


def reattachment(fields: fvm.AnalysisSnapshot, step_height: float) -> tuple[float, float]:
    """Return x/h of the reattachment point and the lowest velocity in m/s beside the wall.

    The flow reattaches where the velocity u in the row of cells at the lower
    wall turns positive for the last time, interpolated between two cells; NaN
    when it does not change sign.
    """
    x, y = fields.cell_centre[:, 0], fields.cell_centre[:, 1]
    downstream = x > 0.0
    row = np.flatnonzero(downstream & np.isclose(y, y[downstream].min(), atol=1e-10))
    row = row[np.argsort(x[row])]
    x, u = x[row], fields.velocity[row, 0]

    reversed_cells = np.flatnonzero(u < 0.0)
    if not len(reversed_cells) or reversed_cells[-1] + 1 == len(u):
        return np.nan, float(u.min())
    i = reversed_cells[-1]
    position = x[i] - u[i] * (x[i + 1] - x[i]) / (u[i + 1] - u[i])
    return float(position / step_height), float(u.min())


def history_row(fields: fvm.AnalysisSnapshot, step_height: float) -> list[float]:
    """Return one row of ``reattachment_history.csv``."""
    return [
        fields.time,
        *reattachment(fields, step_height),
        fields.max_continuity_error,
        fields.max_courant_number,
    ]


def field_table(fields: fvm.AnalysisSnapshot, step_height: float) -> np.ndarray:
    """Return position, velocity and kinematic pressure of every cell, one per row."""
    return np.column_stack(
        (
            fields.cell_centre[:, :2] / step_height,
            fields.velocity[:, :2],
            fields.kinematic_pressure,
        )
    )
