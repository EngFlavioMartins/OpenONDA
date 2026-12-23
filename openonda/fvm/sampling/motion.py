"""Sampler of the rigid motion of a moving FVM mesh."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from openonda.core.file_output import append_csv_rows
from openonda.core.schedules import EverySteps, Schedule

from .base import FVMSampler

if TYPE_CHECKING:
    from ..core.solver import FVMSolver

_VECTORS = ("position", "displacement", "velocity", "angular_velocity")
MOTION_SAMPLE_COLUMNS = (
    "time",
    "time_step_size",
    *(f"{name}_{axis}" for name in _VECTORS for axis in "xyz"),
)
"""CSV columns: time and step size in s, position and displacement in m, velocity
in m/s and angular velocity in rad/s."""


class MotionSampler(FVMSampler):
    """Record the position and velocity of the rotation centre of a moving mesh.

    Every sampled state adds one row to ``samples/<name>.csv`` with the columns
    :data:`MOTION_SAMPLE_COLUMNS`; the displacement is counted from the position
    at which the mesh was built. For an elastically mounted body this is the
    structural response.

    Parameters
    ----------
    file_name : str or None, default='motion_history'
        Stem of the CSV file.
    schedule : EverySteps, EveryTime or FinalOnly, default=EverySteps(1)
        Accepted states that are sampled.
    initial : bool, default=True
        Sample the initial state.
    """

    def __init__(
        self,
        *,
        file_name: str | None = "motion_history",
        schedule: Schedule = EverySteps(1),
        initial: bool = True,
    ) -> None:
        super().__init__(file_name=file_name, schedule=schedule, initial=initial)

    def sample(self, solver: FVMSolver) -> dict[str, np.ndarray]:
        """Return the position, displacement, velocity and angular velocity, shape ``(3,)`` each."""
        motion = solver.mesh_motion
        if motion is None:
            raise ValueError("MotionSampler needs a case with mesh_motion")
        kinematics = motion.kinematics
        position = motion.rotation_centre()
        return {
            "position": position,
            "displacement": position - np.asarray(kinematics.rotation_centre),
            "velocity": np.asarray(kinematics.get_velocity(solver.time)),
            "angular_velocity": np.asarray(kinematics.get_angular_velocity(solver.time)),
        }

    def write(self, solver: FVMSolver, directory: Path) -> None:
        """Append the row of the accepted state to the CSV file."""
        motion = self.sample(solver)
        if not solver.parallel.is_root:
            return
        row = [solver.time, solver._accepted_time_step_size]
        for name in _VECTORS:
            row.extend(float(value) for value in motion[name])
        append_csv_rows(directory / f"{self.name}.csv", MOTION_SAMPLE_COLUMNS, [row])
