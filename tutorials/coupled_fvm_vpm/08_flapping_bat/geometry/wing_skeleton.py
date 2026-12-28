"""Joints of a bat wing over the wing beat, and the smooth surface motion that follows them.

``reference_data/wing_joints.csv`` holds the positions of the joints at five equally spaced
instants of the beat, in root chords from the shoulder: x downstream, y outwards along the wing,
z up. A Fourier series with two harmonics passes through the five instants. Between the joints the motion is a thin-plate
spline over the plan view, so that a point of the membrane follows the joints around it. Points
beyond the outline that spans the finger tips move as the nearest point of that outline.
"""

import csv
import math
from pathlib import Path

from numba import njit, prange
import numpy as np
from scipy.spatial import ConvexHull

SHOULDER_OFFSET = 0.243  # distance of the shoulder from the symmetry plane, root chords
ROOT_FADE = 0.12  # distance outside the shoulder over which the motion rises from zero
BONE_ENDS = (
    ("shoulder", "elbow"),
    ("elbow", "wrist"),
    ("wrist", "digit3_middle"),
    ("digit3_middle", "digit3_tip"),
    ("wrist", "digit4_knuckle"),
    ("digit4_knuckle", "digit4_middle"),
    ("digit4_middle", "digit4_tip"),
    ("wrist", "digit5_knuckle"),
    ("digit5_knuckle", "digit5_middle"),
    ("digit5_middle", "digit5_tip"),
)
POINTS_PER_BONE = 3  # equally spaced points of a bone that the spline follows, its end included
ROOT_ANCHORS = (-0.6, -0.3, 0.0, 0.25, 0.5, 0.75, 1.0, 1.3)  # x of points at rest along the root


def read_joints() -> tuple[list[str], np.ndarray]:
    """Return the names of the joints and their positions, shape ``(instants, joints, 3)``."""
    with open(Path(__file__).parents[1] / "reference_data/wing_joints.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    names = list(dict.fromkeys(row["joint"] for row in rows))
    values = np.array([[float(row[axis]) for axis in "xyz"] for row in rows])
    return names, values.reshape(-1, len(names), 3)


def bone_points(joints: dict[str, np.ndarray]) -> np.ndarray:
    """Return equally spaced points on the straight bones between the joints."""
    along = np.arange(1, POINTS_PER_BONE + 1)[:, None] / POINTS_PER_BONE
    joints = {"shoulder": np.zeros(3), **joints}
    return np.vstack(
        [joints[start] + along * (joints[end] - joints[start]) for start, end in BONE_ENDS]
    )


def fourier_basis(phase: float) -> np.ndarray:
    """Return the factors of the four Fourier terms at a fraction of the beat."""
    angles = 2.0 * math.pi * phase * np.array([1.0, 2.0])
    return np.concatenate((np.cos(angles), np.sin(angles)))


def spline_kernel(points: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Return the thin-plate kernel and the linear terms at plane points."""
    squared = ((points[:, None, :] - centres[None]) ** 2).sum(axis=2)
    kernel = 0.5 * squared * np.log(np.maximum(squared, 1e-24))
    return np.column_stack((kernel, np.ones(len(points)), points))


def spline_weights(centres: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Return the weights of the thin-plate spline through ``values`` at ``centres``."""
    n = len(centres)
    matrix = np.zeros((n + 3, n + 3))
    matrix[:n] = spline_kernel(centres, centres)
    matrix[n:, :n] = np.column_stack((np.ones(n), centres)).T
    return np.linalg.solve(matrix, np.concatenate((values, np.zeros((3, values.shape[1])))))


NAMES, POSITIONS = read_joints()
PHASES = np.arange(len(POSITIONS)) / len(POSITIONS)
MEAN_POSE = dict(zip(NAMES, POSITIONS.mean(axis=0), strict=True))
# Fourier terms of the points on the bones, shape (4, points, 3)
TERMS = np.tensordot(
    np.array([fourier_basis(phase) for phase in PHASES]).T * 2.0 / len(PHASES),
    np.array([bone_points(dict(zip(NAMES, instant, strict=True))) for instant in POSITIONS]),
    (1, 0),
)
CENTRES = np.vstack((bone_points(MEAN_POSE)[:, :2], [(x, 0.0) for x in ROOT_ANCHORS]))
WEIGHTS = spline_weights(
    CENTRES,
    np.vstack(
        (
            TERMS.transpose(1, 0, 2).reshape(TERMS.shape[1], -1),
            np.zeros((len(ROOT_ANCHORS), 3 * len(TERMS))),
        )
    ),
)


OUTLINE = CENTRES[ConvexHull(CENTRES).vertices]  # corners of the outline, counter-clockwise


@njit
def nearest_in_outline(x: float, y: float, outline: np.ndarray) -> tuple[float, float]:
    """Return a plane point, or its nearest point of the outline if it lies outside."""
    nearest, closest, outside = (x, y), np.inf, False
    for corner in range(len(outline)):
        start, end = outline[corner], outline[(corner + 1) % len(outline)]
        edge_x, edge_y = end[0] - start[0], end[1] - start[1]
        arm_x, arm_y = x - start[0], y - start[1]
        outside |= edge_x * arm_y - edge_y * arm_x < 0.0
        along = (arm_x * edge_x + arm_y * edge_y) / (edge_x**2 + edge_y**2)
        along = min(max(along, 0.0), 1.0)
        offset_x, offset_y = along * edge_x - arm_x, along * edge_y - arm_y
        distance = offset_x**2 + offset_y**2
        if distance < closest:
            nearest, closest = (x + offset_x, y + offset_y), distance
    return nearest if outside else (x, y)


@njit(parallel=True)
def spline(
    points: np.ndarray, centres: np.ndarray, weights: np.ndarray, outline: np.ndarray
) -> np.ndarray:
    """Return the thin-plate spline at plane points, held constant beyond the outline."""
    n = len(centres)
    values = np.empty((len(points), 3))
    for point in prange(len(points)):
        x, y = nearest_in_outline(points[point, 0], points[point, 1], outline)
        a = weights[n, 0] + weights[n + 1, 0] * x + weights[n + 2, 0] * y
        b = weights[n, 1] + weights[n + 1, 1] * x + weights[n + 2, 1] * y
        c = weights[n, 2] + weights[n + 1, 2] * x + weights[n + 2, 2] * y
        for centre in range(n):
            squared = (x - centres[centre, 0]) ** 2 + (y - centres[centre, 1]) ** 2
            kernel = 0.5 * squared * np.log(max(squared, 1e-24))
            a += kernel * weights[centre, 0]
            b += kernel * weights[centre, 1]
            c += kernel * weights[centre, 2]
        values[point, 0], values[point, 1], values[point, 2] = a, b, c
    return values


def smooth_step(value: np.ndarray) -> np.ndarray:
    """Return a step that rises from 0 at 0 to 1 at 1 with two continuous derivatives."""
    s = np.clip(value, 0.0, 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def displacement(points: np.ndarray, phase: float) -> np.ndarray:
    """Return the displacement from the mean pose at a fraction of the beat, in root chords.

    Both wings move alike. The body between the shoulders stays at rest.
    """
    outwards = np.abs(points[:, 1]) - SHOULDER_OFFSET
    moved = np.zeros_like(points)
    wing = outwards > 0.0
    plan = np.column_stack((points[wing, 0], outwards[wing]))
    weights = np.tensordot(fourier_basis(phase), WEIGHTS.reshape(-1, 4, 3), (0, 1))
    moved[wing] = spline(plan, CENTRES, weights, OUTLINE)
    moved[wing] *= smooth_step(outwards[wing] / ROOT_FADE)[:, None]
    moved[:, 1] *= np.where(points[:, 1] < 0.0, -1.0, 1.0)
    return moved
