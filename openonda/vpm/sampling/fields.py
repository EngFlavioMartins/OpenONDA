"""Velocity and vorticity of the VPM flow sampled on lines and planes.

The samplers evaluate the whole velocity (particles, freestream, sources and vortex lattice) and
its gradient at fixed points; the vorticity is the curl of that gradient. The CSV columns start
with :data:`~openonda.core.sampling.FIELD_SAMPLE_COLUMNS`, which the samplers of the FVM write too.
"""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from openonda.core.file_output import append_csv_rows
from openonda.core.sampling import FIELD_SAMPLE_COLUMNS, Sampler, line_points, surface_points
from openonda.core.schedules import EverySteps, Schedule
from openonda.core.vtk_output import write_surface_frame
from openonda.core.write_precision import cast_for_write

from ..physics.target_fields import compute_velocity_and_gradient_at_points

if TYPE_CHECKING:
    from ..core.solver import VPMSolver
    from .manager import SamplingContext

__all__ = ["DERIVATIVE_SAMPLE_COLUMNS", "LineSampler", "SurfaceSampler", "field_sample_columns"]

_TENSOR_COMPONENTS = ("xx", "xy", "xz", "yx", "yy", "yz", "zx", "zy", "zz")

#: Columns after those that every solver writes: strain rate and velocity gradient
#: ``du_i / dx_j``, both in 1/s.
DERIVATIVE_SAMPLE_COLUMNS = (
    *(f"strain_rate_{component}" for component in ("xx", "xy", "xz", "yy", "yz", "zz")),
    *(f"velocity_gradient_{component}" for component in _TENSOR_COMPONENTS),
)


# Field data of a frame that holds the record of its grid.
_GRID_RECORD = "openonda_sampling_grid"


def field_sample_columns(include_derivatives: bool) -> tuple[str, ...]:
    """Return the CSV columns of a VPM field sample."""
    if include_derivatives:
        return (*FIELD_SAMPLE_COLUMNS, *DERIVATIVE_SAMPLE_COLUMNS)
    return FIELD_SAMPLE_COLUMNS


def _sample_fields(
    solver: VPMSolver, points: np.ndarray, spacing: float, include_derivatives: bool
) -> dict[str, np.ndarray]:
    """Return the columns of a sample at ``points`` in m.

    With ``solver.output_frame`` the points and the velocity are those of the inertial frame, in
    which the particle frame moves.
    """
    points = np.asarray(points, dtype=np.float64)
    origin, frame_velocity = solver.output_frame or (np.zeros(3), np.zeros(3))
    velocity, gradient = compute_velocity_and_gradient_at_points(
        solver.physics,
        solver.particles,
        solver.vlm_solver,
        solver.time,
        points - np.asarray(origin),
        particle_spacing=spacing,
    )
    velocity = np.asarray(velocity).reshape(-1, 3)
    if solver.output_frame is not None:
        velocity = velocity + np.asarray(frame_velocity)
    gradient = np.asarray(gradient).reshape(-1, 3, 3)
    vorticity = np.column_stack(
        [gradient[:, k, j] - gradient[:, j, k] for j, k in ((1, 2), (2, 0), (0, 1))]
    )
    data = {
        f"{name}_{axis}": values[:, column]
        for name, values in (("position", points), ("velocity", velocity), ("vorticity", vorticity))
        for column, axis in enumerate("xyz")
    }
    if include_derivatives:
        strain_rate = 0.5 * (gradient + gradient.swapaxes(1, 2))
        for name in DERIVATIVE_SAMPLE_COLUMNS:
            tensor = strain_rate if name.startswith("strain") else gradient
            data[name] = tensor[:, "xyz".index(name[-2]), "xyz".index(name[-1])]
    return data


def _csv_rows(data: dict[str, np.ndarray], columns: tuple[str, ...], time: float) -> list[list]:
    """Return one CSV row per sample point with the time in the first column."""
    values = [np.asarray(data[name], dtype=np.float64) for name in columns[1:]]
    return [[time, *row] for row in np.column_stack(values).tolist()]


class _FieldSampler(Sampler):
    """Sampler of velocity and vorticity, and on request of their derivatives, at fixed points."""

    include_derivatives: bool

    def sample(self, solver: VPMSolver) -> dict[str, np.ndarray]:
        """Return the columns of one sample, in SI units."""
        raise NotImplementedError

    def _append_rows(self, solver: VPMSolver, path: Path, time: float) -> Path:
        """Append one row per point to a CSV file."""
        columns = field_sample_columns(self.include_derivatives)
        return append_csv_rows(path, columns, _csv_rows(self.sample(solver), columns, time))

    def write_csv(self, solver: VPMSolver, path: str | Path, time: float) -> Path:
        """Write the present state to a CSV file, which is replaced.

        Parameters
        ----------
        solver : VPMSolver
            Solver at the state to sample.
        path : str or pathlib.Path
            File to write.
        time : float
            Time in s of the column ``time``.
        """
        path = Path(path)
        path.unlink(missing_ok=True)
        return self._append_rows(solver, path, time)


class SurfaceSampler(_FieldSampler):
    """Sample the flow on a uniform grid on an axis-aligned plane.

    Every sampled state is written as a VTK structured grid
    ``<name>_{step:06d}.vts`` listed in ``<name>.pvd``.

    Parameters
    ----------
    point : array-like
        A point on the plane in m, shape ``(3,)``.
    normal : array-like
        Plane normal, shape ``(3,)``; the plane is normal to the coordinate
        axis of its largest component.
    bounds : array-like
        ``(lower_1, upper_1, lower_2, upper_2)`` in m on the in-plane axes:
        (y, z) for an x-normal, (x, z) for a y-normal and (x, y) for a
        z-normal plane.
    spacing : float
        Largest grid spacing in m; both bounds are grid points.
    include_derivatives : bool, default=False
        Also write the velocity gradient.
    file_name, schedule, initial
        Output arguments of :class:`~openonda.core.sampling.Sampler`.
    """

    vtk_extension = ".vts"

    def __init__(
        self,
        point: Sequence[float] | np.ndarray,
        normal: Sequence[float] | np.ndarray,
        bounds: Sequence[float] | np.ndarray,
        spacing: float,
        include_derivatives: bool = False,
        *,
        file_name: str | None = None,
        schedule: Schedule = EverySteps(1),
        initial: bool = True,
    ) -> None:
        super().__init__(file_name=file_name, schedule=schedule, initial=initial)
        self.grid_points, self._grid_shape, axes = surface_points(point, normal, bounds, spacing)
        self.point = np.asarray(point, dtype=np.float64)
        normal = np.asarray(normal, dtype=np.float64)
        self.normal = normal / np.linalg.norm(normal)
        self.bounds = np.asarray(bounds, dtype=np.float64)
        self.spacing = float(spacing)
        self.include_derivatives = bool(include_derivatives)
        self._axis1_name, self._axis2_name = axes

    def config_dict(self) -> dict[str, Any]:
        """Return the JSON-compatible constructor arguments."""
        return {
            **self._plane(),
            "include_derivatives": self.include_derivatives,
            **super().config_dict(),
        }

    def _plane(self) -> dict[str, Any]:
        """Return the arguments that define the grid, as JSON values."""
        return {
            "point": self.point.tolist(),
            "normal": self.normal.tolist(),
            "bounds": self.bounds.tolist(),
            "spacing": self.spacing,
        }

    def _grid_metadata(self) -> dict[str, object]:
        """Return the record of the grid that a frame carries."""
        points = [
            self.grid_points[:, i].reshape(self._grid_shape).ravel(order="F") for i in range(3)
        ]
        coordinates = np.ascontiguousarray(np.column_stack(points), dtype="<f8")
        return {
            "configuration": self._plane(),
            "dimensions": [*self._grid_shape, 1],
            "coordinates_sha256": hashlib.sha256(coordinates.tobytes()).hexdigest(),
        }

    def validate_existing_vtk(self, path: Path) -> None:
        """Reject continuing a frame series written on a different grid."""
        import pyvista as pv

        previous = pv.read(path)
        record = previous.field_data.get(_GRID_RECORD)
        if record is None or json.loads(str(np.asarray(record)[0])) != self._grid_metadata():
            raise ValueError(
                f"sampling grid differs from existing frame {path}; "
                "use a new case variant or the original sampling geometry"
            )

    def sample(self, solver: VPMSolver) -> dict[str, np.ndarray]:
        """Return the columns at every grid point, in SI units."""
        return _sample_fields(solver, self.grid_points, self.spacing, self.include_derivatives)

    def write_vtk(self, solver: VPMSolver, path: str | Path, time: float) -> Path:
        """Write one sample of the current state as a VTK structured grid.

        Parameters
        ----------
        solver : VPMSolver
            Solver at the sampled state.
        path : str or pathlib.Path
            Destination ``.vts`` file.
        time : float
            Solution time in s, stored in the ``time`` and ``TimeValue``
            field data.
        """
        data = self.sample(solver)

        def table(name: str, components: Sequence[str]) -> np.ndarray:
            return np.column_stack([data[f"{name}_{component}"] for component in components])

        fields = {name: table(name, "xyz") for name in ("velocity", "vorticity")}
        if self.include_derivatives:
            fields["velocity_gradient"] = table("velocity_gradient", _TENSOR_COMPONENTS)
        point_data = {
            name: cast_for_write(values, solver.write_precision) for name, values in fields.items()
        }
        field_data = {
            _GRID_RECORD: np.array(
                [json.dumps(self._grid_metadata(), sort_keys=True, separators=(",", ":"))]
            ),
            "time": np.array([float(time)], dtype=np.float64),
            "TimeValue": np.array([float(time)], dtype=np.float64),
        }
        return write_surface_frame(
            path,
            [data[f"position_{axis}"] for axis in "xyz"],
            self._grid_shape,
            point_data,
            field_data,
            compression=solver.case.output.compression,
        )


class LineSampler(_FieldSampler):
    """Sample the flow at equally spaced points on a line.

    Every sampled state appends one row per point to ``<name>.csv``.

    Parameters
    ----------
    start, end : array-like
        End points of the line in m, shape ``(3,)``; both are sample points.
    n_points : int or None, default=None
        Number of points, at least two.
    spacing : float or None, default=None
        Largest point spacing in m. Give exactly one of ``n_points`` and
        ``spacing``.
    include_derivatives : bool, default=False
        Also write the strain rate and velocity gradient columns.
    file_name, schedule, initial
        Output arguments of :class:`~openonda.core.sampling.Sampler`.
    """

    def __init__(
        self,
        start: Sequence[float] | np.ndarray,
        end: Sequence[float] | np.ndarray,
        n_points: int | None = None,
        spacing: float | None = None,
        include_derivatives: bool = False,
        *,
        file_name: str | None = None,
        schedule: Schedule = EverySteps(1),
        initial: bool = True,
    ) -> None:
        super().__init__(file_name=file_name, schedule=schedule, initial=initial)
        self.line_points = line_points(start, end, n_points=n_points, spacing=spacing)
        self.start = np.asarray(start, dtype=np.float64)
        self.end = np.asarray(end, dtype=np.float64)
        self.n_points = len(self.line_points)
        self.spacing = spacing
        self.include_derivatives = bool(include_derivatives)

    def config_dict(self) -> dict[str, Any]:
        """Return the JSON-compatible constructor arguments."""
        return {
            "start": self.start.tolist(),
            "end": self.end.tolist(),
            "n_points": None if self.spacing is not None else self.n_points,
            "spacing": self.spacing,
            "include_derivatives": self.include_derivatives,
            **super().config_dict(),
        }

    def sample(self, solver: VPMSolver) -> dict[str, np.ndarray]:
        """Return the columns at every point of the line, in SI units."""
        point_spacing = float(np.linalg.norm(self.end - self.start)) / (self.n_points - 1)
        return _sample_fields(solver, self.line_points, point_spacing, self.include_derivatives)

    def write(self, context: SamplingContext) -> None:
        """Append the present state to the time series ``<name>.csv``."""
        path = context.output_directory / f"{self.name}.csv"
        if not context.continuing_output:
            path.unlink(missing_ok=True)
        self._append_rows(context.solver, path, context.time)
