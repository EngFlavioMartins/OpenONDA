"""Slender swimming reptile: head, neck, trunk and a long deep tail, as one closed surface.

The body runs along x from the snout at ``head`` over the length ``length``. A smooth loft of
elliptic sections follows width and height profiles along the body, with swellings at the
shoulders and the hips for the limbs held against the flanks. The surface is the zero level
set of an implicit field.
"""

import numpy as np
import pyvista as pv
from scipy.interpolate import PchipInterpolator

import openonda.fvm.mesher as msh

# Fraction xi of the body length from the snout, full width (y) and full height (z) per body length
SECTIONS = np.array(
    [
        (0.00, 0.012, 0.012),
        (0.03, 0.024, 0.026),
        (0.07, 0.034, 0.036),
        (0.12, 0.052, 0.052),  # head
        (0.17, 0.042, 0.048),  # neck
        (0.24, 0.080, 0.090),  # shoulders
        (0.32, 0.080, 0.092),
        (0.45, 0.094, 0.104),
        (0.55, 0.092, 0.100),
        (0.60, 0.100, 0.104),  # hips
        (0.68, 0.070, 0.090),
        (0.78, 0.040, 0.074),
        (0.90, 0.022, 0.050),
        (1.00, 0.012, 0.030),
    ]
)
HALF_WIDTH = PchipInterpolator(SECTIONS[:, 0], 0.5 * SECTIONS[:, 1])
HALF_HEIGHT = PchipInterpolator(SECTIONS[:, 0], 0.5 * SECTIONS[:, 2])
NOSE_FRACTION = 0.03  # of the body length, over which the snout closes in an ellipse
TAIL_FRACTION = 0.02  # of the body length, over which the tail tip closes


def closing(xi: np.ndarray) -> np.ndarray:
    """Return the factor that rounds the snout and the tail tip, 1 along the rest of the body."""
    nose = np.clip(xi / NOSE_FRACTION, 0.0, 1.0)
    tail = np.clip((1.0 - xi) / TAIL_FRACTION, 0.0, 1.0)
    return np.sqrt(1.0 - (1.0 - nose) ** 2) * np.sqrt(1.0 - (1.0 - tail) ** 2)


def field(points: np.ndarray, length: float, head: tuple[float, float, float]) -> np.ndarray:
    """Return the implicit value of the body at ``points``, negative inside, about in m."""
    xi = (points[:, 0] - head[0]) / length
    inside = (xi > 0.0) & (xi < 1.0)
    clipped = np.clip(xi, 0.0, 1.0)
    factor = closing(clipped)
    a = np.maximum(HALF_WIDTH(clipped) * length * factor, 1e-4)
    b = np.maximum(HALF_HEIGHT(clipped) * length * factor, 1e-4)
    rho = np.sqrt(((points[:, 1] - head[1]) / a) ** 2 + ((points[:, 2] - head[2]) / b) ** 2)
    value = (rho - 1.0) * np.maximum(np.minimum(a, b), 0.01 * length)
    outside = np.where(xi <= 0.0, -xi, xi - 1.0) * length
    return np.where(inside, value, np.maximum(value, 0.0) + outside + 1e-6)


def body_surface(length: float, head: tuple[float, float, float], spacing: float) -> pv.PolyData:
    """Return the closed body surface, contoured on a grid of the given spacing in m."""
    low = np.array(head) + np.array([-0.02, -0.12, -0.12]) * length
    high = np.array(head) + np.array([1.02, 0.12, 0.12]) * length
    return msh.implicit_surface(lambda points: field(points, length, head), low, high, spacing)
