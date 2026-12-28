"""Slender swimming reptile with webbed hands and feet, as one closed surface.

The body runs along x from the snout at ``head`` over the length ``length``; y is lateral and z
points up. A smooth loft of elliptic sections follows width and height profiles from the snout to
the tip of a deep, flat tail. Each limb is two tapered segments and a webbed paddle with five
digits. The limbs stand away from the flanks and trail, and rounded fillets join them to the body.
All lengths in this file are fractions of the body length. The surface is the zero level set of
an implicit field.
"""

from dataclasses import dataclass

import numpy as np
import pyvista as pv
from scipy.interpolate import PchipInterpolator

import openonda.fvm.mesher as msh

# Distance xi from the snout, full width (y) and full height (z)
SECTIONS = np.array(
    [
        (0.000, 0.012, 0.012),
        (0.030, 0.020, 0.020),
        (0.070, 0.028, 0.027),
        (0.110, 0.044, 0.042),
        (0.135, 0.050, 0.048),  # back of the skull
        (0.165, 0.042, 0.046),
        (0.210, 0.042, 0.050),  # neck
        (0.270, 0.068, 0.076),  # shoulders
        (0.340, 0.084, 0.098),
        (0.410, 0.088, 0.104),  # chest
        (0.470, 0.076, 0.094),
        (0.510, 0.064, 0.084),  # hips
        (0.570, 0.044, 0.078),
        (0.690, 0.030, 0.084),  # deepest part of the tail
        (0.800, 0.024, 0.070),
        (0.900, 0.018, 0.050),
        (0.960, 0.015, 0.034),
        (1.000, 0.012, 0.020),
    ]
)
HALF_WIDTH = PchipInterpolator(SECTIONS[:, 0], 0.5 * SECTIONS[:, 1])
HALF_HEIGHT = PchipInterpolator(SECTIONS[:, 0], 0.5 * SECTIONS[:, 2])
NOSE_FRACTION = 0.03  # over which the snout closes in an ellipse
TAIL_FRACTION = 0.02  # over which the tail tip closes

FILLET = 0.016  # blending distance between a limb and the body
DIGIT_FILLET = 0.006  # blending distance between the digits, the web and the limb segments
FLANK_CLEARANCE = 0.012  # between the flank and the box of fine cells round a limb
WEB_REACH = 0.97  # of the digit length, reached by the web along a digit
WEB_NOTCH = 0.92  # of the digit length, reached by the web between two digits


@dataclass(frozen=True)
class Limb:
    """One limb of the side y > 0; the other side is its mirror image."""

    joints: tuple[tuple[float, float, float], ...]  # shoulder, elbow, wrist, or hip, knee, ankle
    radii: tuple[float, float, float]  # of the limb at the joints
    paddle_axis: tuple[float, float, float]  # direction in which the paddle points
    paddle_roll: float  # rad, by which the outer edge of the paddle is lower than the inner one
    digit_lengths: tuple[float, ...]  # from the last joint to the tip, inner to outer digit
    digit_angles: tuple[float, ...]  # degrees from the paddle axis, positive outwards
    digit_radius: float
    web_half_thickness: float


FORE_LIMB = Limb(
    joints=((0.285, 0.018, -0.012), (0.306, 0.057, -0.026), (0.322, 0.072, -0.031)),
    radii=(0.0120, 0.0082, 0.0055),
    paddle_axis=(0.86, 0.48, -0.12),
    paddle_roll=0.25,
    digit_lengths=(0.0245, 0.0300, 0.0307, 0.0290, 0.0245),
    digit_angles=(-39.0, -20.0, 0.0, 20.0, 39.0),
    digit_radius=0.0043,
    web_half_thickness=0.0038,
)
HIND_LIMB = Limb(
    joints=((0.505, 0.016, -0.012), (0.519, 0.059, -0.024), (0.542, 0.078, -0.030)),
    radii=(0.0145, 0.0110, 0.0080),
    paddle_axis=(0.95, 0.30, -0.10),
    paddle_roll=0.25,
    digit_lengths=(0.0275, 0.0350, 0.0430, 0.0520, 0.0580),
    digit_angles=(-51.0, -28.0, -5.0, 18.0, 41.0),
    digit_radius=0.0048,
    web_half_thickness=0.0040,
)


def closing(xi: np.ndarray) -> np.ndarray:
    """Return the factor that rounds the snout and the tail tip, 1 along the rest of the body."""
    nose = np.clip(xi / NOSE_FRACTION, 0.0, 1.0)
    tail = np.clip((1.0 - xi) / TAIL_FRACTION, 0.0, 1.0)
    return np.sqrt(1.0 - (1.0 - nose) ** 2) * np.sqrt(1.0 - (1.0 - tail) ** 2)


def trunk_field(points: np.ndarray) -> np.ndarray:
    """Return the implicit value of the body without limbs, negative inside."""
    xi = points[:, 0]
    inside = (xi > 0.0) & (xi < 1.0)
    clipped = np.clip(xi, 0.0, 1.0)
    factor = closing(clipped)
    a = np.maximum(HALF_WIDTH(clipped) * factor, 1e-4)
    b = np.maximum(HALF_HEIGHT(clipped) * factor, 1e-4)
    rho = np.sqrt((points[:, 1] / a) ** 2 + (points[:, 2] / b) ** 2)
    value = (rho - 1.0) * np.maximum(np.minimum(a, b), 0.01)
    outside = np.where(xi <= 0.0, -xi, xi - 1.0)
    return np.where(inside, value, np.maximum(value, 0.0) + outside + 1e-6)


def smooth_minimum(first: np.ndarray, second: np.ndarray, distance: float) -> np.ndarray:
    """Return the minimum of two fields, rounded where they differ by less than ``distance``."""
    overlap = np.maximum(distance - np.abs(first - second), 0.0) / distance
    return np.minimum(first, second) - 0.25 * distance * overlap**2


def tapered_segment(
    points: np.ndarray, start: np.ndarray, end: np.ndarray, start_radius: float, end_radius: float
) -> np.ndarray:
    """Return the distance to a rod with round ends whose radius changes from end to end."""
    axis = end - start
    along = np.clip((points - start) @ axis / (axis @ axis), 0.0, 1.0)
    distance = np.linalg.norm(points - start - along[:, None] * axis, axis=1)
    return distance - (start_radius + along * (end_radius - start_radius))


def polygon_distance(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Return the signed distance of plane points to a polygon, negative inside."""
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


def paddle_frame(limb: Limb) -> np.ndarray:
    """Return the unit vectors of the paddle as rows: along it, outwards across it, normal."""
    along = np.asarray(limb.paddle_axis) / np.linalg.norm(limb.paddle_axis)
    level = np.cross((0.0, 0.0, 1.0), along)
    level /= np.linalg.norm(level)
    upright = np.cross(along, level)
    across = np.cos(limb.paddle_roll) * level - np.sin(limb.paddle_roll) * upright
    return np.array([along, across, np.cross(along, across)])


def paddle_field(points: np.ndarray, limb: Limb) -> np.ndarray:
    """Return the distance to the webbed hand or foot of a limb, negative inside."""
    wrist = np.asarray(limb.joints[-1])
    local = (points - wrist) @ paddle_frame(limb).T
    angles = np.radians(limb.digit_angles)
    lengths = np.asarray(limb.digit_lengths)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))

    between = 0.5 * (angles[1:] + angles[:-1])
    notches = WEB_NOTCH * 0.5 * (lengths[1:] + lengths[:-1])
    rim = np.empty((2 * len(lengths) - 1, 2))
    rim[::2] = WEB_REACH * lengths[:, None] * directions
    rim[1::2] = notches[:, None] * np.column_stack((np.cos(between), np.sin(between)))
    heel = 0.6 * limb.radii[-1]
    corners = np.vstack(((0.0, -heel), rim, (0.0, heel)))

    half = limb.web_half_thickness
    edge = np.maximum(polygon_distance(local[:, :2], corners) + half, 0.0)
    value = np.sqrt(edge**2 + local[:, 2] ** 2) - half
    for direction, length in zip(directions, lengths, strict=True):
        tip = np.append((length - limb.digit_radius) * direction, 0.0)
        digit = tapered_segment(
            local, np.zeros(3), tip, 1.15 * limb.digit_radius, 0.95 * limb.digit_radius
        )
        value = smooth_minimum(value, digit, DIGIT_FILLET)
    return value


def limb_field(points: np.ndarray, limb: Limb) -> np.ndarray:
    """Return the distance to both limbs of a pair, negative inside, large far from them."""
    mirrored = np.column_stack((points[:, 0], np.abs(points[:, 1]), points[:, 2]))
    joints = np.asarray(limb.joints)
    reach = max(limb.digit_lengths) + 0.03
    low, high = joints.min(axis=0) - reach, joints.max(axis=0) + reach
    near = np.all((mirrored > low) & (mirrored < high), axis=1)
    value = np.full(len(points), 1.0)
    if near.any():
        close = mirrored[near]
        upper = tapered_segment(close, joints[0], joints[1], limb.radii[0], limb.radii[1])
        lower = tapered_segment(close, joints[1], joints[2], limb.radii[1], limb.radii[2])
        arm = smooth_minimum(upper, lower, 2.0 * DIGIT_FILLET)
        value[near] = smooth_minimum(arm, paddle_field(close, limb), 2.0 * DIGIT_FILLET)
    return value


def field(points: np.ndarray, length: float, head: tuple[float, float, float]) -> np.ndarray:
    """Return the implicit value of the body at ``points``, negative inside, about in m."""
    scaled = (points - np.asarray(head)) / length
    value = trunk_field(scaled)
    for limb in (FORE_LIMB, HIND_LIMB):
        value = smooth_minimum(value, limb_field(scaled, limb), FILLET)
    return value * length


def limb_boxes(
    length: float, head: tuple[float, float, float], margin: float
) -> dict[str, tuple[float, ...]]:
    """Return the bounds in m of a box round each limb, from near the flank outwards.

    ``margin`` is the distance in m kept round the limb.
    """
    boxes = {}
    for name, limb in (("fore", FORE_LIMB), ("hind", HIND_LIMB)):
        joints = np.asarray(limb.joints)
        frame = paddle_frame(limb)
        angles = np.radians(limb.digit_angles)
        tips = np.asarray(limb.digit_lengths)[:, None] * (
            np.cos(angles)[:, None] * frame[0] + np.sin(angles)[:, None] * frame[1]
        )
        extent = np.vstack((joints, joints[-1] + tips))
        radius = max(limb.radii) + margin / length
        low, high = extent.min(axis=0) - radius, extent.max(axis=0) + radius
        low[1] = HALF_WIDTH(np.linspace(low[0], high[0], 50)).max() + FLANK_CLEARANCE
        for side, sign in (("left", 1.0), ("right", -1.0)):
            across = sorted((sign * low[1], sign * high[1]))
            corners = ((low[0], high[0]), across, (low[2], high[2]))
            boxes[f"{name}_{side}"] = tuple(
                float(head[axis] + length * value) for axis in range(3) for value in corners[axis]
            )
    return boxes


def body_surface(length: float, head: tuple[float, float, float], spacing: float) -> pv.PolyData:
    """Return the closed body surface, contoured on a grid of the given spacing in m."""
    low = np.array(head) + np.array([-0.02, -0.15, -0.09]) * length
    high = np.array(head) + np.array([1.02, 0.15, 0.09]) * length
    return msh.implicit_surface(lambda points: field(points, length, head), low, high, spacing)
