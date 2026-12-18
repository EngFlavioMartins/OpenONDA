"""Bat-like flyer: torso and head with a wing slab through the shoulders, as one closed surface.

Lengths are in units of the root chord. The torso and the head are ellipsoids. The wings are
one thin slab across the symmetry plane y = 0 whose elliptic sections follow a swept,
tapering planform with camber; the slab behind the torso stands for the membrane between the
legs. The union is smooth, and the surface is the zero level set of the signed field.
"""

from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.interpolate import PchipInterpolator

ROOT_OFFSET = 0.12  # y where the free wing starts, m per root chord
SEMI_SPAN = 2.12  # distance from the shoulder to the wing tip
TIP_CAP_START = 0.97  # span fraction where the tip closes in a rounded cap
CAMBER = 0.07  # largest camber height per local chord
THICKNESS = (0.025, 0.03)  # section thickness: constant part, part per local chord
BLEND = 0.04  # smoothing length of the union

# span fraction, leading-edge x and chord of the planform
_ETA = (0.0, 0.25, 0.5, 0.75, 1.0)
_LEADING_EDGE = PchipInterpolator(_ETA, (0.0, -0.14, -0.10, 0.15, 0.62))
_CHORD = PchipInterpolator((0.0, 0.2, 0.5, 0.75, 0.93, 1.0), (1.0, 0.95, 0.62, 0.38, 0.22, 0.05))

TORSO = {"centre": (0.30, 0.0, 0.0), "radii": (0.55, 0.17, 0.19)}
HEAD = {"centre": (-0.28, 0.0, 0.03), "radii": (0.17, 0.10, 0.11)}


def planform(eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the leading-edge x and the chord at span fraction ``eta`` in [0, 1]."""
    return _LEADING_EDGE(eta), _CHORD(eta)


def _ellipsoid(points: np.ndarray, centre: tuple, radii: tuple) -> np.ndarray:
    """Return the scaled implicit value of an ellipsoid, negative inside, about in m."""
    scaled = (points - np.asarray(centre)) / np.asarray(radii)
    return (np.sqrt(np.sum(scaled * scaled, axis=1)) - 1.0) * min(radii)


def _wing(points: np.ndarray) -> np.ndarray:
    """Return the implicit value of the wing slab, negative inside, about in m."""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    eta_raw = (np.abs(y) - ROOT_OFFSET) / SEMI_SPAN
    eta = np.clip(eta_raw, 0.0, 1.0)
    leading, chord = planform(eta)
    closing = np.clip((eta_raw - TIP_CAP_START) / (1.0 - TIP_CAP_START), 0.0, 1.0)
    cap = np.sqrt(np.clip(1.0 - closing * closing, 0.0, 1.0))
    s = np.clip((x - leading) / chord, 0.0, 1.0)
    camber = CAMBER * chord * 4.0 * s * (1.0 - s)
    half_chord = 0.5 * chord * cap
    half_thick = 0.5 * (THICKNESS[0] + THICKNESS[1] * chord) * cap
    along = np.abs(x - leading - 0.5 * chord) / np.maximum(half_chord, 1e-9)
    profile = half_thick * np.sqrt(np.clip(1.0 - along * along, 0.0, 1.0))
    beyond = np.maximum(along - 1.0, 0.0) * half_chord
    return np.abs(z - camber) - profile + beyond + np.where(cap > 1e-6, 0.0, 1.0)


def _smooth_min(a: np.ndarray, b: np.ndarray, blend: float) -> np.ndarray:
    """Return the smooth minimum of two implicit fields over the length ``blend``."""
    weight = np.maximum(blend - np.abs(a - b), 0.0) / blend
    return np.minimum(a, b) - 0.25 * blend * weight * weight


def field(points: np.ndarray) -> np.ndarray:
    """Return the implicit value of the whole body at ``points``, negative inside."""
    torso = _ellipsoid(points, **TORSO)
    head = _ellipsoid(points, **HEAD)
    body = _smooth_min(torso, head, BLEND)
    return _smooth_min(body, _wing(points), BLEND)


def surface(spacing: float = 0.006, smoothing: int = 12) -> pv.PolyData:
    """Return the closed body surface, outward normals, on a grid of the given spacing in m."""
    low = np.array([-0.5, -2.4, -0.5])
    high = np.array([1.15, 2.4, 0.5])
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
        values[i] = field(plane).reshape(ys.shape)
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
