"""Crevalle jack with its dorsal, anal and forked caudal fin, as one closed surface.

The body runs along x from the snout at ``head`` over the length ``length``; y is lateral and z
points up. The trunk is a loft of elliptic sections between an upper and a lower profile. One
thin plate in the plane y = 0 carries the three fins; its outline is
``reference_data/median_fins.csv``. Rounded fillets join the two. All lengths in this file are
fractions of the body length. The surface is the zero level set of an implicit field.
"""

from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d

import openonda.fvm.mesher as msh

# Distance xi from the snout, full width (y), upper and lower edge (z)
SECTIONS = np.array(
    [
        (0.000, 0.000, -0.0205, -0.0205),
        (0.004, 0.026, -0.0070, -0.0340),
        (0.010, 0.041, 0.0050, -0.0480),
        (0.020, 0.058, 0.0195, -0.0615),
        (0.035, 0.074, 0.0425, -0.0735),
        (0.055, 0.092, 0.0720, -0.0835),
        (0.080, 0.104, 0.0965, -0.0935),
        (0.110, 0.117, 0.1180, -0.1020),
        (0.150, 0.133, 0.1380, -0.1110),
        (0.200, 0.143, 0.1525, -0.1190),
        (0.260, 0.142, 0.1605, -0.1255),
        (0.320, 0.134, 0.1645, -0.1290),
        (0.380, 0.126, 0.1640, -0.1310),
        (0.440, 0.118, 0.1595, -0.1325),
        (0.480, 0.111, 0.1520, -0.1330),
        (0.520, 0.102, 0.1395, -0.1280),
        (0.560, 0.092, 0.1230, -0.1150),
        (0.600, 0.082, 0.1050, -0.0980),
        (0.640, 0.072, 0.0850, -0.0780),
        (0.680, 0.064, 0.0625, -0.0560),
        (0.710, 0.058, 0.0435, -0.0385),
        (0.740, 0.051, 0.0285, -0.0255),
        (0.770, 0.044, 0.0205, -0.0190),
        (0.800, 0.036, 0.0190, -0.0180),
        (0.830, 0.026, 0.0155, -0.0150),
        (0.850, 0.015, 0.0090, -0.0090),
        (0.858, 0.000, 0.0000, 0.0000),
    ]
)
TRUNK_END = SECTIONS[-1, 0]
PROFILE_POINTS = 401
PROFILE_SMOOTHING = 5  # points, standard deviation of the filter that rounds the profiles


def smooth_profiles() -> CubicSpline:
    """Return width, upper and lower edge over the square root of xi, which rounds the snout."""
    root = np.linspace(0.0, np.sqrt(TRUNK_END), PROFILE_POINTS)
    values = PchipInterpolator(np.sqrt(SECTIONS[:, 0]), SECTIONS[:, 1:])(root)
    # The odd reflection keeps the values at the snout and at the end of the trunk
    margin = 4 * PROFILE_SMOOTHING
    padded = np.pad(values, ((margin, margin), (0, 0)), mode="reflect", reflect_type="odd")
    smooth = gaussian_filter1d(padded, PROFILE_SMOOTHING, axis=0)[margin:-margin]
    return CubicSpline(root, smooth)


PROFILES = smooth_profiles()

FIN_OUTLINE = np.loadtxt(
    Path(__file__).parents[1] / "reference_data/median_fins.csv", delimiter=",", skiprows=1
)
FIN_THICKNESS = 0.008
FILLET = 0.008  # blending distance between the fins and the trunk
CAUDAL_FIN_START = 0.79  # the narrowest section of the peduncle
PART_MARGIN = 0.002  # above and below the trunk, where the surface still counts as trunk
PARTS = ("trunk", "dorsal_fin", "anal_fin", "caudal_fin")


def trunk_field(points: np.ndarray) -> np.ndarray:
    """Return the implicit value of the trunk, negative inside."""
    clipped = np.clip(points[:, 0], 0.0, TRUNK_END)
    width, upper, lower = PROFILES(np.sqrt(clipped)).T
    half_width = np.maximum(0.5 * width, 1e-4)
    half_height = np.maximum(0.5 * (upper - lower), 1e-4)
    y, z = points[:, 1], points[:, 2] - 0.5 * (upper + lower)
    radius = np.sqrt((y / half_width) ** 2 + (z / half_height) ** 2)
    # Dividing by the gradient turns the value into about a distance
    gradient = np.sqrt((y / half_width**2) ** 2 + (z / half_height**2) ** 2)
    smallest = np.minimum(half_width, half_height)
    value = np.where(
        radius > 0.5,
        (radius - 1.0) * radius / np.maximum(gradient, 1e-9),
        -0.5 * smallest,
    )
    outside = np.abs(points[:, 0] - clipped)
    return np.where(outside > 0.0, np.hypot(np.maximum(value, 0.0), outside) + 1e-6, value)


def outline_distance(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Return the signed distance of plane points to a closed outline, negative inside."""
    squared = np.full(len(points), np.inf)
    inside = np.zeros(len(points), dtype=bool)
    for start, end in zip(corners, np.roll(corners, -1, axis=0), strict=True):
        edge = end - start
        offset = points - start
        along = np.clip(offset @ edge / (edge @ edge), 0.0, 1.0)
        squared = np.minimum(squared, ((offset - along[:, None] * edge) ** 2).sum(axis=1))
        spans = (start[1] <= points[:, 1]) != (end[1] <= points[:, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            crossing = start[0] + (points[:, 1] - start[1]) * edge[0] / edge[1]
        inside ^= spans & (points[:, 0] < crossing)
    return np.where(inside, -1.0, 1.0) * np.sqrt(squared)


def fin_field(points: np.ndarray) -> np.ndarray:
    """Return the distance to the plate of the fins, which has a round edge, negative inside."""
    half = 0.5 * FIN_THICKNESS
    value = np.full(len(points), 1.0)
    near = (np.abs(points[:, 1]) < 0.03) & (points[:, 0] > FIN_OUTLINE[:, 0].min() - 0.03)
    if near.any():
        edge = np.maximum(outline_distance(points[near][:, [0, 2]], FIN_OUTLINE) + half, 0.0)
        value[near] = np.hypot(edge, points[near, 1]) - half
    return value


def smooth_minimum(first: np.ndarray, second: np.ndarray, distance: float) -> np.ndarray:
    """Return the minimum of two fields, rounded where they differ by less than ``distance``."""
    overlap = np.maximum(distance - np.abs(first - second), 0.0) / distance
    return np.minimum(first, second) - 0.25 * distance * overlap**2


def field(points: np.ndarray, length: float, head: tuple[float, float, float]) -> np.ndarray:
    """Return the implicit value of the body at ``points``, negative inside, about in m."""
    scaled = (points - np.asarray(head)) / length
    return length * smooth_minimum(trunk_field(scaled), fin_field(scaled), FILLET)


def is_part(
    points: np.ndarray, part: str, length: float, head: tuple[float, float, float]
) -> np.ndarray:
    """Return which points of the surface in m belong to one of the :data:`PARTS`.

    The lateral motion of the body changes neither x nor z, on which the answer depends.
    """
    xi, _, z = ((points - np.asarray(head)) / length).T
    _, upper, lower = PROFILES(np.sqrt(np.clip(xi, 0.0, TRUNK_END))).T
    above, below = z > upper + PART_MARGIN, z < lower - PART_MARGIN
    tail = xi > CAUDAL_FIN_START
    on_fin = (above | below | (xi > TRUNK_END)) & (xi > FIN_OUTLINE[:, 0].min())
    return {
        "trunk": ~on_fin,
        "dorsal_fin": on_fin & above & ~tail,
        "anal_fin": on_fin & below & ~tail,
        "caudal_fin": on_fin & tail,
    }[part]


def body_surface(length: float, head: tuple[float, float, float], spacing: float) -> pv.PolyData:
    """Return the closed body surface, contoured on a grid of the given spacing in m."""
    low = np.array(head) + np.array([-0.02, -0.09, -0.19]) * length
    high = np.array(head) + np.array([1.02, 0.09, 0.19]) * length
    return msh.implicit_surface(lambda points: field(points, length, head), low, high, spacing)
