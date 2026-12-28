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
BLOCK_SIZE = 50_000  # points for which the spline is evaluated at once, to limit the memory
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


def nearest_in_outline(points: np.ndarray) -> np.ndarray:
    """Return the plane points, those outside the outline moved to its nearest point."""
    edges = np.roll(OUTLINE, -1, axis=0) - OUTLINE
    arms = points[:, None, :] - OUTLINE[None]
    outside = (edges[:, 0] * arms[..., 1] - edges[:, 1] * arms[..., 0] < 0.0).any(axis=1)
    arms, nearest = arms[outside], points.copy()
    along = np.clip(np.einsum("nek,ek->ne", arms, edges) / (edges**2).sum(axis=1), 0.0, 1.0)
    offsets = along[..., None] * edges - arms  # from a point to the nearest point of each edge
    closest = (offsets**2).sum(axis=2).argmin(axis=1)
    nearest[outside] += offsets[np.arange(len(closest)), closest]
    return nearest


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
    moved[wing] = np.vstack(
        [
            spline_kernel(nearest_in_outline(block), CENTRES) @ weights
            for block in np.array_split(plan, len(plan) // BLOCK_SIZE + 1)
        ]
    )
    moved[wing] *= smooth_step(outwards[wing] / ROOT_FADE)[:, None]
    moved[:, 1] *= np.where(points[:, 1] < 0.0, -1.0, 1.0)
    return moved
