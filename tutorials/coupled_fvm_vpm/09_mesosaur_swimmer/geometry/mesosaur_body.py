"""Slender swimming reptile: head, neck, trunk and a long deep tail, as one closed surface.

The body runs along x from the snout at ``head`` over the length ``length``. A smooth loft of
elliptic sections follows width and height profiles along the body, with swellings at the
shoulders and the hips for the limbs held against the flanks. The surface is the zero level
set of the signed field.
"""

from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.interpolate import PchipInterpolator

# Body fraction xi from the snout, full width (y) and full height (z) per body length
_XI = (0.0, 0.03, 0.07, 0.12, 0.17, 0.24, 0.32, 0.45, 0.55, 0.60, 0.68, 0.78, 0.90, 1.0)
_WIDTH = (
    0.012,
    0.024,
    0.034,
    0.052,
    0.042,
    0.080,
    0.080,
    0.094,
    0.092,
    0.100,
    0.070,
    0.040,
    0.022,
    0.012,
)
_HEIGHT = (
    0.012,
    0.026,
    0.036,
    0.052,
    0.048,
    0.090,
    0.092,
    0.104,
    0.100,
    0.104,
    0.090,
    0.074,
    0.050,
    0.030,
)
_NOSE_FRACTION = 0.03  # body fraction over which the snout closes in an ellipse
_TAIL_FRACTION = 0.02  # body fraction over which the tail tip closes


def _profiles() -> tuple[PchipInterpolator, PchipInterpolator]:
    """Return the half-width and half-height profiles over the body fraction."""
    return (
        PchipInterpolator(_XI, 0.5 * np.asarray(_WIDTH)),
        PchipInterpolator(_XI, 0.5 * np.asarray(_HEIGHT)),
    )


def _closing(xi: np.ndarray) -> np.ndarray:
    """Return the factor that rounds the snout and the tail tip, 1 along the rest of the body."""
    nose = np.clip(xi / _NOSE_FRACTION, 0.0, 1.0)
    tail = np.clip((1.0 - xi) / _TAIL_FRACTION, 0.0, 1.0)
    return np.sqrt(1.0 - (1.0 - nose) ** 2) * np.sqrt(1.0 - (1.0 - tail) ** 2)


def _loft(points: np.ndarray, length: float, head: tuple[float, float, float]) -> np.ndarray:
    """Return the implicit value of the lofted body, negative inside, about in m."""
    half_width, half_height = _profiles()
    xi = (points[:, 0] - head[0]) / length
    inside = (xi > 0.0) & (xi < 1.0)
    clipped = np.clip(xi, 0.0, 1.0)
    factor = _closing(clipped)
    a = np.maximum(half_width(clipped) * length * factor, 1e-4)
    b = np.maximum(half_height(clipped) * length * factor, 1e-4)
    rho = np.sqrt(((points[:, 1] - head[1]) / a) ** 2 + ((points[:, 2] - head[2]) / b) ** 2)
    value = (rho - 1.0) * np.maximum(np.minimum(a, b), 0.01 * length)
    outside = np.where(xi <= 0.0, -xi, xi - 1.0) * length
    return np.where(inside, value, np.maximum(value, 0.0) + outside + 1e-6)


def field(
    points: np.ndarray, length: float = 1.0, head: tuple[float, float, float] = (0.0, 0.0, 0.0)
) -> np.ndarray:
    """Return the implicit value of the body at ``points``, negative inside."""
    return _loft(points, length, head)


def surface(
    length: float = 1.0,
    head: tuple[float, float, float] = (0.0, 0.0, 0.0),
    spacing: float = 0.003,
    smoothing: int = 12,
) -> pv.PolyData:
    """Return the closed body surface, outward normals, on a grid of the given spacing in m."""
    low = np.array(head) + np.array([-0.02, -0.12, -0.12]) * length
    high = np.array(head) + np.array([1.02, 0.12, 0.12]) * length
    shape = np.ceil((high - low) / spacing).astype(int) + 1
    grid = pv.ImageData(dimensions=tuple(shape), spacing=(spacing,) * 3, origin=tuple(low))
    values = np.empty(shape, dtype=np.float32)
    ys, zs = np.meshgrid(
        low[1] + spacing * np.arange(shape[1]),
        low[2] + spacing * np.arange(shape[2]),
        indexing="ij",
    )
    for i in range(shape[0]):
        plane = np.column_stack((np.full(ys.size, low[0] + spacing * i), ys.ravel(), zs.ravel()))
        values[i] = field(plane, length, head).reshape(ys.shape)
    grid.point_data["field"] = values.ravel(order="F")
    mesh = grid.contour([0.0], scalars="field").clean().triangulate()
    mesh = pv.PolyData(mesh.points, faces=mesh.faces)
    mesh = mesh.smooth_taubin(n_iter=smoothing, pass_band=0.1)
    return mesh.compute_normals(
        auto_orient_normals=True, consistent_normals=True, cell_normals=False
    )


def write_stl(path: Path, mesh: pv.PolyData) -> Path:
    """Write ``mesh`` to a binary STL file and return its path."""
    path = Path(path)
    mesh.save(path)
    return path
