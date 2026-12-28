"""Closed body surfaces from an implicit field, for bodies that have no CAD model."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pyvista as pv

# Pass band of the Taubin filter: it removes the steps of the grid and keeps the volume.
_PASS_BAND = 0.1


def implicit_surface(
    field: Callable[[np.ndarray], np.ndarray],
    lower: tuple[float, float, float],
    upper: tuple[float, float, float],
    spacing: float,
    *,
    smoothing: int = 12,
) -> pv.PolyData:
    """Return the closed surface on which a field is zero, with outward normals.

    Parameters
    ----------
    field : callable
        ``field(points)`` returns one value per point of shape ``(n, 3)`` in m, negative
        inside the body and about the distance in m to its surface.
    lower, upper : tuple of float
        Corners in m of a box that holds the body.
    spacing : float
        Spacing in m of the grid on which the field is sampled.
    smoothing : int, default=12
        Number of passes of the filter that smooths the surface.

    Returns
    -------
    pyvista.PolyData
        Triangulated surface; its ``save`` method writes an STL file.
    """
    import pyvista as pv

    low, high = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    shape = np.ceil((high - low) / spacing).astype(int) + 1
    x, y, z = (start + spacing * np.arange(count) for start, count in zip(low, shape, strict=True))
    y_plane, z_plane = (values.ravel() for values in np.meshgrid(y, z, indexing="ij"))
    values = np.empty(shape, dtype=np.float32)
    for i, position in enumerate(x):
        plane = np.column_stack((np.full(y_plane.size, position), y_plane, z_plane))
        values[i] = field(plane).reshape(shape[1:])

    grid = pv.ImageData(dimensions=tuple(shape), spacing=(spacing,) * 3, origin=tuple(low))
    grid.point_data["field"] = values.ravel(order="F")
    contour = grid.contour([0.0], scalars="field").clean().triangulate()
    # A new data set: the filter keeps no arrays of the contour.
    surface = pv.PolyData(contour.points, faces=contour.faces)
    surface = surface.smooth_taubin(n_iter=smoothing, pass_band=_PASS_BAND)
    return surface.compute_normals(
        auto_orient_normals=True, consistent_normals=True, cell_normals=False
    )


__all__ = ["implicit_surface"]
