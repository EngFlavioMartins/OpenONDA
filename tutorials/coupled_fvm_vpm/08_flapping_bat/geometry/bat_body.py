"""Bat-like flyer: torso and head with a wing slab through the shoulders, as one closed surface.

Lengths are in units of the root chord. The torso and the head are ellipsoids. The wings are
one thin slab across the symmetry plane y = 0 whose elliptic sections follow a swept,
tapering planform with camber; the slab behind the torso stands for the membrane between the
legs. The union is smooth, and the surface is the zero level set of an implicit field.
"""

import numpy as np
import pyvista as pv
from scipy.interpolate import PchipInterpolator

import openonda.fvm.mesher as msh

ROOT_OFFSET = 0.12  # y where the free wing starts, m per root chord
SEMI_SPAN = 2.12  # distance from the shoulder to the wing tip
TIP_CAP_START = 0.97  # span fraction where the tip closes in a rounded cap
CAMBER = 0.07  # largest camber height per local chord
THICKNESS = (0.025, 0.03)  # section thickness: constant part, part per local chord
BLEND = 0.04  # smoothing length of the union

# Leading-edge x and local chord of the planform over the span fraction
LEADING_EDGE = PchipInterpolator((0.0, 0.25, 0.5, 0.75, 1.0), (0.0, -0.14, -0.10, 0.15, 0.62))
LOCAL_CHORD = PchipInterpolator(
    (0.0, 0.2, 0.5, 0.75, 0.93, 1.0), (1.0, 0.95, 0.62, 0.38, 0.22, 0.05)
)

TORSO = {"centre": (0.30, 0.0, 0.0), "radii": (0.55, 0.17, 0.19)}
HEAD = {"centre": (-0.28, 0.0, 0.03), "radii": (0.17, 0.10, 0.11)}


def ellipsoid(
    points: np.ndarray, centre: tuple[float, float, float], radii: tuple[float, float, float]
) -> np.ndarray:
    """Return the scaled implicit value of an ellipsoid, negative inside, about in m."""
    scaled = (points - np.asarray(centre)) / np.asarray(radii)
    return (np.sqrt(np.sum(scaled * scaled, axis=1)) - 1.0) * min(radii)


def wing(points: np.ndarray) -> np.ndarray:
    """Return the implicit value of the wing slab, negative inside, about in m."""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    eta_raw = (np.abs(y) - ROOT_OFFSET) / SEMI_SPAN
    eta = np.clip(eta_raw, 0.0, 1.0)
    leading, chord = LEADING_EDGE(eta), LOCAL_CHORD(eta)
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


def smooth_minimum(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the smooth minimum of two implicit fields over the length BLEND."""
    weight = np.maximum(BLEND - np.abs(a - b), 0.0) / BLEND
    return np.minimum(a, b) - 0.25 * BLEND * weight * weight


def field(points: np.ndarray) -> np.ndarray:
    """Return the implicit value of the whole body at ``points``, negative inside."""
    body = smooth_minimum(ellipsoid(points, **TORSO), ellipsoid(points, **HEAD))
    return smooth_minimum(body, wing(points))


def body_surface(spacing: float) -> pv.PolyData:
    """Return the closed body surface, contoured on a grid of the given spacing in m."""
    return msh.implicit_surface(field, (-0.5, -2.4, -0.5), (1.15, 2.4, 0.5), spacing)
