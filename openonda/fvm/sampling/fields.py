"""Samplers of velocity, vorticity and pressure on lines and planes."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.spatial import cKDTree

from openonda.core.file_output import append_csv_rows
from openonda.core.sampling import FIELD_SAMPLE_COLUMNS, line_points, surface_points
from openonda.core.schedules import EverySteps, Schedule
from openonda.core.vtk_output import add_frame, write_surface_frame
from openonda.core.write_precision import cast_for_write

from .base import FVMSampler

if TYPE_CHECKING:
    from ..core.solver import FVMSolver

COINCIDENT_DISTANCE = 1e-12
"""Distance in m below which a sample point takes the value of its nearest cell centre."""

MAX_AFFINE_WEIGHT_SUM = 10.0
"""Largest sum of the absolute affine weights; a larger one amplifies the field noise."""

LINE_SAMPLE_COLUMNS = (*FIELD_SAMPLE_COLUMNS, "kinematic_pressure")


def _global_cell_fields(solver: FVMSolver) -> tuple[np.ndarray, ...] | None:
    """Return the centre, velocity, pressure and vorticity of all cells of the mesh.

    A partitioned run gathers the owned cells on rank 0; the other ranks return ``None``.
    """
    parallel = solver.parallel
    n_cells = parallel.n_owned if parallel.is_partitioned else solver.mesh_data["n_cells"]
    fields = (
        solver.geo_data["cell_centre"][:n_cells],
        solver.velocity[:n_cells],
        solver.kinematic_pressure[:n_cells],
        solver._vorticity_field()[:n_cells],
    )
    if not parallel.is_partitioned:
        return fields
    parts = parallel.comm.gather(fields, root=0)
    if parts is None:
        return None
    return tuple(np.concatenate(field_parts) for field_parts in zip(*parts, strict=True))


def _affine_weights(offsets: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return least-squares weights that reproduce a linear field at the sample points.

    ``offsets`` in m, shape ``(n, k, 3)``, run from each point to its ``k`` cells
    and ``weights`` are the inverse distance weights of the fit. A stencil that
    is too flat for a stable fit keeps the inverse distance weights.
    """
    scale = np.max(np.abs(offsets), axis=1)
    scale[scale < COINCIDENT_DISTANCE] = 1.0
    basis = np.concatenate(
        (np.ones((*offsets.shape[:2], 1)), offsets / scale[:, np.newaxis, :]), axis=2
    )
    normal_matrix = np.einsum("nki,nk,nkj->nij", basis, weights, basis)
    inverse = np.linalg.pinv(normal_matrix, rcond=1.0e-12)
    affine = weights * np.einsum("nki,ni->nk", basis, inverse[:, :, 0])
    total = np.sum(affine, axis=1)
    valid = (
        np.all(np.isfinite(affine), axis=1)
        & (np.abs(total) > 1.0e-12)
        & (np.sum(np.abs(affine), axis=1) < MAX_AFFINE_WEIGHT_SUM)
    )
    affine[valid] /= total[valid, np.newaxis]
    affine[~valid] = weights[~valid]
    return affine


class _FieldSampler(FVMSampler):
    """Sampler that interpolates the cell values to fixed points.

    The interpolation stencil is kept until the cell centres move.
    """

    def __init__(
        self,
        points: np.ndarray,
        n_neighbours: int,
        inverse_distance_power: float,
        reconstruction: str,
        *,
        file_name: str | None,
        schedule: Schedule,
        initial: bool,
    ) -> None:
        super().__init__(file_name=file_name, schedule=schedule, initial=initial)
        if reconstruction not in {"idw", "affine"}:
            raise ValueError("reconstruction must be 'idw' or 'affine'")
        self.points = points
        self.n_neighbours = int(n_neighbours)
        if self.n_neighbours < 1:
            raise ValueError("n_neighbours must be at least 1")
        self.inverse_distance_power = float(inverse_distance_power)
        self.reconstruction = reconstruction
        self._stencil: tuple[np.ndarray, np.ndarray] | None = None
        self._stencil_centres: np.ndarray | None = None

    def config_dict(self) -> dict[str, Any]:
        """Return the JSON-compatible constructor arguments."""
        return {
            **super().config_dict(),
            "n_neighbours": self.n_neighbours,
            "inverse_distance_power": self.inverse_distance_power,
            "reconstruction": self.reconstruction,
        }

    def _interpolation_stencil(self, cell_centre: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the cells of every sample point and their weights, shape ``(n_points, k)``."""
        if self._stencil is None or not np.array_equal(self._stencil_centres, cell_centre):
            self._stencil = self._build_stencil(cell_centre)
            self._stencil_centres = np.array(cell_centre)
        return self._stencil

    def _build_stencil(self, cell_centre: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Find the nearest cells of every sample point and compute their weights."""
        n_neighbours = min(self.n_neighbours, len(cell_centre))
        # A list of neighbour numbers keeps the neighbour axis also for a single one.
        distances, cells = cKDTree(cell_centre).query(
            self.points, k=list(range(1, n_neighbours + 1))
        )
        weights = 1.0 / (distances + COINCIDENT_DISTANCE) ** self.inverse_distance_power
        weights /= np.sum(weights, axis=1, keepdims=True)
        if self.reconstruction == "affine":
            weights = _affine_weights(cell_centre[cells] - self.points[:, np.newaxis], weights)
            coincident = distances[:, 0] <= COINCIDENT_DISTANCE
            weights[coincident] = 0.0
            weights[coincident, 0] = 1.0
        return cells, weights

    def sample(self, solver: FVMSolver) -> dict[str, np.ndarray] | None:
        """Return the fields at the sample points.

        Collective in a partitioned run, where only rank 0 returns the sample.

        Returns
        -------
        dict[str, numpy.ndarray] or None
            The columns of :data:`LINE_SAMPLE_COLUMNS` after the time, one value
            per point: position in m, velocity in m/s, vorticity in 1/s and
            kinematic pressure in m^2/s^2.
        """
        fields = _global_cell_fields(solver)
        if fields is None:
            return None
        cell_centre, velocity, kinematic_pressure, vorticity = fields
        cells, weights = self._interpolation_stencil(cell_centre)
        vectors = {
            "position": self.points,
            "velocity": np.sum(weights[:, :, np.newaxis] * velocity[cells], axis=1),
            "vorticity": np.sum(weights[:, :, np.newaxis] * vorticity[cells], axis=1),
        }
        sample = {
            f"{name}_{axis}": values[:, column]
            for name, values in vectors.items()
            for column, axis in enumerate("xyz")
        }
        sample["kinematic_pressure"] = np.sum(weights * kinematic_pressure[cells], axis=1)
        return sample


class LineSampler(_FieldSampler):
    """Sample the fields at equally spaced points on a line segment.

    Every sampled state appends one row per point to ``samples/<name>.csv``
    with the columns :data:`LINE_SAMPLE_COLUMNS`.

    Parameters
    ----------
    start, end : sequence of float
        End points in m, shape ``(3,)``; both are sample points.
    n_points : int or None
        Number of points. Give exactly one of ``n_points`` and ``spacing``.
    spacing : float or None
        Largest point spacing in m.
    n_neighbours : int, default=5
        Nearest cell centres of each interpolation stencil.
    inverse_distance_power : float, default=2.0
        Exponent of the inverse distance weights.
    reconstruction : {'idw', 'affine'}, default='idw'
        Inverse distance weights, or a weighted least-squares fit that is exact
        for a linear field.
    file_name : str or None, default=None
        Output file stem; ``None`` uses ``line``.
    schedule : EverySteps, EveryTime or FinalOnly, default=EverySteps(1)
        Accepted states that are sampled.
    initial : bool, default=True
        Sample the initial state.
    """

    def __init__(
        self,
        start: Sequence[float] | np.ndarray,
        end: Sequence[float] | np.ndarray,
        n_points: int | None = None,
        spacing: float | None = None,
        n_neighbours: int = 5,
        inverse_distance_power: float = 2.0,
        reconstruction: str = "idw",
        *,
        file_name: str | None = None,
        schedule: Schedule = EverySteps(1),
        initial: bool = True,
    ) -> None:
        super().__init__(
            line_points(start, end, n_points=n_points, spacing=spacing),
            n_neighbours,
            inverse_distance_power,
            reconstruction,
            file_name=file_name,
            schedule=schedule,
            initial=initial,
        )
        self.start = np.asarray(start, dtype=np.float64)
        self.end = np.asarray(end, dtype=np.float64)
        self.n_points = None if n_points is None else int(n_points)
        self.spacing = None if spacing is None else float(spacing)

    def config_dict(self) -> dict[str, Any]:
        """Return the JSON-compatible constructor arguments."""
        return {
            **super().config_dict(),
            "start": self.start.tolist(),
            "end": self.end.tolist(),
            "n_points": self.n_points,
            "spacing": self.spacing,
        }

    def write(self, solver: FVMSolver, directory: Path) -> None:
        """Append the sample of the accepted state to the CSV file."""
        sample = self.sample(solver)
        if sample is None:
            return
        times = np.full(len(self.points), float(solver.time))
        columns = (times, *(sample[name] for name in LINE_SAMPLE_COLUMNS[1:]))
        append_csv_rows(
            directory / f"{self.name}.csv", LINE_SAMPLE_COLUMNS, zip(*columns, strict=True)
        )


class SurfaceSampler(_FieldSampler):
    """Sample the fields on a uniform grid on an axis-aligned plane.

    Every sampled state writes the frame ``samples/<name>_{step:06d}.vts``,
    listed in ``samples/<name>.pvd``, with the point data ``velocity``,
    ``vorticity``, ``kinematic_pressure`` and ``vtkValidPointMask`` and the
    field data ``time``, at the precision and compression of the case output.

    Parameters
    ----------
    point : sequence of float
        A point on the plane in m.
    normal : sequence of float
        Plane normal; the plane is normal to the axis of its largest
        component.
    bounds : sequence of float
        ``(lower_1, upper_1, lower_2, upper_2)`` in m on the two in-plane
        axes in coordinate order; both bounds are grid points.
    spacing : float
        Largest grid spacing in m.
    n_neighbours : int, default=5
        Nearest cell centres of each interpolation stencil.
    inverse_distance_power : float, default=2.0
        Exponent of the inverse distance weights.
    reconstruction : {'idw', 'affine'}, default='idw'
        Inverse distance weights, or a weighted least-squares fit that is exact
        for a linear field.
    body_bounds : sequence of float or None, default=None
        Solid box ``(xmin, xmax, ymin, ymax, zmin, zmax)`` in m whose interior
        points are marked invalid and blanked.
    file_name : str or None, default=None
        Output file stem; ``None`` uses ``surface``.
    schedule : EverySteps, EveryTime or FinalOnly, default=EverySteps(1)
        Accepted states that are sampled.
    initial : bool, default=True
        Sample the initial state.
    """

    def __init__(
        self,
        point: Sequence[float] | np.ndarray,
        normal: Sequence[float] | np.ndarray,
        bounds: Sequence[float] | np.ndarray,
        spacing: float,
        n_neighbours: int = 5,
        inverse_distance_power: float = 2.0,
        reconstruction: str = "idw",
        body_bounds: Sequence[float] | np.ndarray | None = None,
        *,
        file_name: str | None = None,
        schedule: Schedule = EverySteps(1),
        initial: bool = True,
    ) -> None:
        points, self.grid_shape, _ = surface_points(point, normal, bounds, spacing)
        super().__init__(
            points,
            n_neighbours,
            inverse_distance_power,
            reconstruction,
            file_name=file_name,
            schedule=schedule,
            initial=initial,
        )
        self.point = np.asarray(point, dtype=np.float64)
        self.normal = np.asarray(normal, dtype=np.float64)
        self.bounds = np.asarray(bounds, dtype=np.float64)
        self.spacing = float(spacing)
        self.body_bounds = None
        self._is_inside_body = np.zeros(len(points), dtype=bool)
        if body_bounds is not None:
            self.body_bounds = np.asarray(body_bounds, dtype=np.float64)
            if self.body_bounds.shape != (6,):
                raise ValueError("body_bounds must contain six coordinates")
            lower, upper = self.body_bounds[::2], self.body_bounds[1::2]
            self._is_inside_body = np.all((points > lower) & (points < upper), axis=1)

    def config_dict(self) -> dict[str, Any]:
        """Return the JSON-compatible constructor arguments."""
        return {
            **super().config_dict(),
            "point": self.point.tolist(),
            "normal": self.normal.tolist(),
            "bounds": self.bounds.tolist(),
            "spacing": self.spacing,
            "body_bounds": None if self.body_bounds is None else self.body_bounds.tolist(),
        }

    def write(self, solver: FVMSolver, directory: Path) -> None:
        """Write the frame of the accepted state and list it in the collection."""
        sample = self.sample(solver)
        if sample is None:
            return
        output = solver.case.output
        point_data = {
            "velocity": np.column_stack([sample[f"velocity_{axis}"] for axis in "xyz"]),
            "vorticity": np.column_stack([sample[f"vorticity_{axis}"] for axis in "xyz"]),
            "kinematic_pressure": sample["kinematic_pressure"],
        }
        for name, values in point_data.items():
            values[self._is_inside_body] = np.nan
            point_data[name] = cast_for_write(values, output.precision)
        point_data["vtkValidPointMask"] = (~self._is_inside_body).astype(np.uint8)
        file_name = f"{self.name}_{solver.step:06d}.vts"
        write_surface_frame(
            directory / file_name,
            [sample[f"position_{axis}"] for axis in "xyz"],
            self.grid_shape,
            point_data,
            {"time": np.asarray([solver.time], dtype=np.float64)},
            compression=output.compression,
        )
        add_frame(directory / f"{self.name}.pvd", solver.time, file_name)
