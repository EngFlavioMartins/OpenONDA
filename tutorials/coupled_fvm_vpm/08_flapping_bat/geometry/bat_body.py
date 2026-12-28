"""Bat with membrane wings on an arm and three finger bones, as one closed surface.

Lengths are in units of the root chord, the distance from the shoulder to the ankle; x points
downstream, y to the side and z up. The wings are drawn in the mean pose of ``wing_skeleton``: a
thin membrane through the joints, rods along the bones, and scalloped edges between the finger
tips. The body follows a plan view of the same animal. The surface is the zero level set of an
implicit field.
"""

import numpy as np
import pyvista as pv
from scipy.interpolate import PchipInterpolator

import openonda.fvm.mesher as msh

from geometry.wing_skeleton import (
    BONE_ENDS,
    MEAN_POSE,
    SHOULDER_OFFSET,
    bone_points,
    spline_kernel,
    spline_weights,
)

# Distance x from the shoulder, half width (y), half height (z) and height of the axis
BODY = np.array(
    [
        (-0.605, 0.000, 0.000, -0.045),
        (-0.590, 0.040, 0.038, -0.044),
        (-0.550, 0.066, 0.062, -0.040),
        (-0.500, 0.108, 0.088, -0.030),
        (-0.440, 0.140, 0.118, -0.018),
        (-0.370, 0.160, 0.135, -0.010),
        (-0.300, 0.160, 0.134, -0.012),
        (-0.220, 0.162, 0.134, -0.022),
        (-0.130, 0.190, 0.158, -0.036),
        (0.000, 0.232, 0.195, -0.050),
        (0.150, 0.249, 0.212, -0.056),
        (0.350, 0.249, 0.208, -0.056),
        (0.550, 0.247, 0.186, -0.050),
        (0.750, 0.236, 0.152, -0.042),
        (0.830, 0.215, 0.130, -0.040),
        (0.900, 0.158, 0.098, -0.040),
        (0.950, 0.088, 0.062, -0.040),
        (0.985, 0.000, 0.000, -0.040),
    ]
)
BODY_START, BODY_END = BODY[0, 0], BODY[-1, 0]
# Profiles over an angle that opens both ends like a circle
BODY_PROFILES = PchipInterpolator(
    np.arccos(1.0 - 2.0 * (BODY[:, 0] - BODY_START) / (BODY_END - BODY_START)), BODY[:, 1:]
)
EARS = (((-0.365, 0.095, 0.070), 0.050), ((-0.340, 0.130, 0.165), 0.030))  # base and tip, radii

MEMBRANE_THICKNESS = 0.025
MEMBRANE_INNER_EDGE = -0.08  # y of its inner edge, inside the body
SAG = {"front": 0.05, "tail": 0.055, "digit5": 0.040, "digit4": 0.025}  # depth of the free edges
FILLET = 0.03  # blending distance between the parts
SHOULDER = np.zeros(3)
# Radius at both ends of the bones of ``BONE_ENDS``, and of the leg from the hip to the ankle
BONE_RADII = (
    (0.045, 0.032),  # shoulder to elbow
    (0.032, 0.024),  # elbow to wrist
    (0.024, 0.019),  # third digit
    (0.019, 0.015),
    (0.022, 0.019),  # fourth digit
    (0.019, 0.017),
    (0.017, 0.015),
    (0.022, 0.019),  # fifth digit
    (0.019, 0.017),
    (0.017, 0.015),
)
LEG_RADII = (0.045, 0.026)
BONES = tuple(
    (*ends, *radii)
    for ends, radii in zip((*BONE_ENDS, ("hip", "ankle")), (*BONE_RADII, LEG_RADII), strict=True)
)
JOINTS = {"shoulder": SHOULDER, **MEAN_POSE}
# The membrane passes through the axes of the bones and through the leg
SUPPORTS = np.vstack((SHOULDER, bone_points(MEAN_POSE), JOINTS["hip"], JOINTS["ankle"]))
HEIGHT_WEIGHTS = spline_weights(SUPPORTS[:, :2], SUPPORTS[:, 2:])


def free_edge(start: np.ndarray, end: np.ndarray, depth: float) -> np.ndarray:
    """Return points of a parabola between two joints that sags to the right of its direction."""
    along = np.linspace(0.0, 1.0, 13)[1:-1, None]
    chord = (end - start)[:2]
    normal = np.array((chord[1], -chord[0])) / np.linalg.norm(chord)
    return start[:2] + along * chord + 4.0 * depth * along * (1.0 - along) * normal


def membrane_outline() -> np.ndarray:
    """Return the outline of the membrane in the plan view, shape ``(n, 2)``."""
    joint = JOINTS
    tips = [joint[name] for name in ("digit3_tip", "digit4_tip", "digit5_tip", "ankle")]
    return np.vstack(
        (
            (0.05, MEMBRANE_INNER_EDGE),
            SHOULDER[:2],
            free_edge(SHOULDER, joint["wrist"], SAG["front"]),
            joint["wrist"][:2],
            joint["digit3_middle"][:2],
            tips[0][:2],
            free_edge(tips[0], tips[1], SAG["digit4"]),
            tips[1][:2],
            free_edge(tips[1], tips[2], SAG["digit5"]),
            tips[2][:2],
            free_edge(tips[2], tips[3], SAG["tail"]),
            tips[3][:2],
            joint["hip"][:2],
            (0.75, MEMBRANE_INNER_EDGE),
        )
    )


MEMBRANE_OUTLINE = membrane_outline()


def smooth_minimum(first: np.ndarray, second: np.ndarray, distance: float) -> np.ndarray:
    """Return the minimum of two fields, rounded where they differ by less than ``distance``."""
    overlap = np.maximum(distance - np.abs(first - second), 0.0) / distance
    return np.minimum(first, second) - 0.25 * distance * overlap**2


def rod_distance(
    points: np.ndarray, start: np.ndarray, end: np.ndarray, start_radius: float, end_radius: float
) -> np.ndarray:
    """Return the distance to a rod with round ends whose radius changes from end to end."""
    axis = end - start
    along = np.clip((points - start) @ axis / (axis @ axis), 0.0, 1.0)
    distance = np.linalg.norm(points - start - along[:, None] * axis, axis=1)
    return distance - (start_radius + along * (end_radius - start_radius))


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


def membrane_height(plan: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the height of the membrane at plane points and the cosine of its slope."""
    step = 1.0e-3
    height, beside, outside = (
        (spline_kernel(plan + shift, SUPPORTS[:, :2]) @ HEIGHT_WEIGHTS)[:, 0]
        for shift in ((0.0, 0.0), (step, 0.0), (0.0, step))
    )
    slope = np.hypot((beside - height) / step, (outside - height) / step)
    return height, 1.0 / np.hypot(1.0, slope)


def wing_field(points: np.ndarray) -> np.ndarray:
    """Return the implicit value of a wing with the leg, from points relative to the shoulder."""
    half = 0.5 * MEMBRANE_THICKNESS
    # The points above each other share the plan position, so the membrane is computed once for them
    plan, column = np.unique(points[:, 0] + 1j * points[:, 1], return_inverse=True)
    plan = np.column_stack((plan.real, plan.imag))
    height, cosine = (values[column] for values in membrane_height(plan))
    edge = np.maximum(outline_distance(plan, MEMBRANE_OUTLINE)[column] + half, 0.0)
    value = np.hypot(edge, (points[:, 2] - height) * cosine) - half
    for start, end, start_radius, end_radius in BONES:
        bone = rod_distance(points, JOINTS[start], JOINTS[end], start_radius, end_radius)
        value = smooth_minimum(value, bone, FILLET)
    return value


def body_field(points: np.ndarray) -> np.ndarray:
    """Return the implicit value of the body with its ears, negative inside."""
    x = np.clip(points[:, 0], BODY_START, BODY_END)
    angle = np.arccos(1.0 - 2.0 * (x - BODY_START) / (BODY_END - BODY_START))
    half_width, half_height, axis = BODY_PROFILES(angle).T
    half_width, half_height = np.maximum(half_width, 1e-4), np.maximum(half_height, 1e-4)
    y, z = points[:, 1], points[:, 2] - axis
    radius = np.hypot(y / half_width, z / half_height)
    gradient = np.hypot(y / half_width**2, z / half_height**2)
    value = np.where(
        radius > 0.5,
        (radius - 1.0) * radius / np.maximum(gradient, 1e-9),
        -0.5 * np.minimum(half_width, half_height),
    )
    outside = np.abs(points[:, 0] - x)
    value = np.where(outside > 0.0, np.hypot(np.maximum(value, 0.0), outside) + 1e-6, value)
    (base, base_radius), (tip, tip_radius) = EARS
    mirrored = np.column_stack((points[:, 0], np.abs(points[:, 1]), points[:, 2]))
    ear = rod_distance(mirrored, np.array(base), np.array(tip), base_radius, tip_radius)
    return smooth_minimum(value, ear, FILLET)


def field(points: np.ndarray) -> np.ndarray:
    """Return the implicit value of the whole bat at ``points``, negative inside."""
    from_shoulder = np.column_stack(
        (points[:, 0], np.abs(points[:, 1]) - SHOULDER_OFFSET, points[:, 2])
    )
    value = np.full(len(points), 1.0)
    near = (points[:, 0] < 1.1) & (np.abs(points[:, 2] - 0.2) < 0.6)
    value[near] = smooth_minimum(body_field(points[near]), wing_field(from_shoulder[near]), FILLET)
    return value


def body_surface(spacing: float) -> pv.PolyData:
    """Return the closed body surface, contoured on a grid of the given spacing in m."""
    return msh.implicit_surface(field, (-0.65, -2.08, -0.35), (1.05, 2.08, 0.65), spacing)
