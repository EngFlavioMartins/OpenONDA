"""Common part of the subgrid-scale eddy-viscosity models."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from openonda.core.errors import NonFiniteSolutionError

from ..mesh.data import GeometryData, MeshData


class EddyViscosityModel(ABC):
    """Algebraic eddy viscosity from the velocity gradient and the filter width.

    The filter width is the cube root of the cell volume. There is no wall
    model and no damping function: next to a wall the eddy viscosity follows
    the resolved gradient of the wall cell.

    Parameters
    ----------
    mesh_data, geo_data : dict
        Mesh and geometry of the solver; the cell volumes set the filter width.

    Raises
    ------
    ValueError
        If the mesh has an ``empty`` patch: a subgrid model needs the resolved
        spanwise scale of a three-dimensional mesh.
    """

    def __init__(self, mesh_data: MeshData, geo_data: GeometryData) -> None:
        empty = [
            patch["name"]
            for patch in mesh_data["boundary"]
            if patch.get("velocity_type") == "empty"
        ]
        if empty:
            raise ValueError(
                f"A subgrid-scale model needs a three-dimensional mesh; patches {empty} are empty"
            )
        self.update_filter_width(geo_data)

    def update_filter_width(self, geo_data: GeometryData) -> None:
        """Take the filter width from the current cell volumes, which a deforming mesh changes."""
        self.filter_width = np.asarray(geo_data["cell_volume"], dtype=np.float64) ** (1.0 / 3.0)

    @abstractmethod
    def _evaluate(self, velocity_gradient: np.ndarray) -> np.ndarray:
        """Return the eddy viscosity in m^2/s of the cells of ``velocity_gradient``."""

    def compute_eddy_viscosity(self, velocity_gradient: np.ndarray) -> np.ndarray:
        """Return the eddy viscosity of every cell.

        Parameters
        ----------
        velocity_gradient : numpy.ndarray
            Gradient ``G[cell, i, j] = d u_j / d x_i`` in 1/s, shape ``(n, 3, 3)``;
            rows after the cells, such as boundary faces, are ignored.

        Returns
        -------
        numpy.ndarray
            Eddy viscosity in m^2/s, shape ``(n_cells,)``.

        Raises
        ------
        NonFiniteSolutionError
            If the gradient of a cell is not finite.
        """
        eddy_viscosity = self._evaluate(velocity_gradient[: len(self.filter_width)])
        if not np.all(np.isfinite(eddy_viscosity)):
            raise NonFiniteSolutionError(
                f"{type(self).__name__}: the eddy viscosity holds non-finite values"
            )
        return eddy_viscosity


def non_negative_coefficient(name: str, value: float) -> float:
    """Return a model coefficient as a finite, non-negative float."""
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and non-negative; got {value!r}")
    return float(value)
