# SPDX-License-Identifier: GPL-3.0-or-later
"""Best position of a vertex among the tetrahedra around it, after cfMesh.

The tetrahedra are given by the triangles opposite to the vertex, an array of
shape ``(n, 3, 3)``. A tetrahedron has a positive volume when the vertex lies on
the side of the normal of its triangle. The arithmetic keeps the operation order
of cfMesh, because the last digit chooses between mirrored solutions.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from openonda.core._numba import cacheable_njit as njit

from ..geometry import Vector, along, cross, dot, minus, plus, row

_SMALL = 1.0e-15
_TINY = 1.0e-300

# Largest change of the quality, relative to its value, at which the search ends.
_QUALITY_TOLERANCE = 1.0e-5
_SEARCH_STEPS = 100
_POWER = 2.0 / 3.0
_POWER_FACTOR = _POWER * math.pow(0.5, _POWER)

# Largest squared step of the search for the inner side, relative to the squared size.
_STEP_TOLERANCE = 2.0e-15 * 2.0e-15


class _Fan(NamedTuple):
    """Tetrahedra around a vertex; volumes and lengths belong to the last position measured.

    Attributes
    ----------
    triangles : numpy.ndarray
        Triangles opposite to the vertex, shape ``(n, 3, 3)``.
    normals : numpy.ndarray
        Normals of the triangles with twice their area as length.
    volumes, lengths : numpy.ndarray
        Volume and summed squared length of the three edges at the vertex.
    """

    triangles: np.ndarray
    normals: np.ndarray
    volumes: np.ndarray
    lengths: np.ndarray


@njit(cache=True)
def _triangle_normal(triangle: np.ndarray) -> Vector:
    """Return the normal of a triangle with twice its area as length."""
    a, b, c = row(triangle, 0), row(triangle, 1), row(triangle, 2)
    return cross(minus(b, a), minus(c, a))


@njit(cache=True)
def _measure(point: Vector, fan: _Fan) -> float:
    """Write the volumes and lengths of a fan for one position of its vertex.

    Returns the squared volume that keeps the quality finite when a tetrahedron
    is inverted, zero when none is.
    """
    smallest_volume, largest_length = 1.0e300, 0.0
    for i in range(len(fan.triangles)):
        a = minus(point, row(fan.triangles[i], 0))
        b = minus(point, row(fan.triangles[i], 1))
        c = minus(point, row(fan.triangles[i], 2))
        volume = (1.0 / 6.0) * dot(row(fan.normals, i), a)
        length = dot(a, a) + dot(b, b) + dot(c, c)
        fan.volumes[i], fan.lengths[i] = volume, length
        smallest_volume = min(smallest_volume, volume)
        largest_length = max(largest_length, length)
    return _SMALL * largest_length if smallest_volume < _SMALL * largest_length else 0.0


@njit(cache=True)
def _quality(point: Vector, fan: _Fan) -> float:
    """Return the sum of squared edge length over volume**(2/3); small for regular tetrahedra."""
    stabilisation = _measure(point, fan)
    quality = 0.0
    for i in range(len(fan.volumes)):
        volume = fan.volumes[i]
        stable = 0.5 * (volume + math.sqrt(volume * volume + stabilisation))
        if stable <= 0.0:
            return math.inf
        quality += fan.lengths[i] / math.pow(stable, _POWER)
    return quality


@njit(cache=True)
def _determinant(matrix: np.ndarray) -> float:
    """Return the determinant of a symmetric matrix ``(xx, xy, xz, yy, yz, zz)``."""
    xx, xy, xz, yy, yz, zz = matrix
    return xx * yy * zz + xy * yz * xz + xz * xy * yz - xx * yz * yz - xy * xy * zz - xz * yy * xz


@njit(cache=True)
def _solve(matrix: np.ndarray, determinant: float, source: Vector) -> Vector:
    """Return the product of the inverse of a symmetric matrix and a vector."""
    xx, xy, xz, yy, yz, zz = matrix
    first = (yy * zz - yz * yz) / determinant
    second = (xz * yz - xy * zz) / determinant
    third = (xy * yz - xz * yy) / determinant
    fourth = (xx * zz - xz * xz) / determinant
    fifth = (xy * xz - xx * yz) / determinant
    sixth = (xx * yy - xy * xy) / determinant
    return (
        dot((first, second, third), source),
        dot((second, fourth, fifth), source),
        dot((third, fifth, sixth), source),
    )


@njit(cache=True)
def _quality_step(point: Vector, fan: _Fan) -> tuple[bool, Vector]:
    """Return the Newton step of the quality, and whether the second derivatives allow one."""
    stabilisation = _measure(point, fan)
    gradient, matrix = np.zeros(3), np.zeros(6)
    d_volume, d_stable, d_power, d_length = np.empty(3), np.empty(3), np.empty(3), np.empty(3)
    for i in range(len(fan.triangles)):
        a, b, c = fan.triangles[i]
        volume, length = fan.volumes[i], fan.lengths[i]
        root = math.sqrt(volume * volume + stabilisation)
        stable = 0.5 * (volume + root)
        if stable < _TINY:
            return False, (0.0, 0.0, 0.0)
        cube_root = math.pow(2.0 * stable, 1.0 / 3.0)
        power = math.pow(stable, _POWER)
        squared = power * power
        for axis in range(3):
            d_volume[axis] = (1.0 / 6.0) * fan.normals[i, axis]
            d_stable[axis] = 0.5 * (d_volume[axis] + volume * d_volume[axis] / root)
            d_power[axis] = _POWER_FACTOR * (2.0 * d_stable[axis]) / cube_root
            d_length[axis] = 2.0 * (3.0 * point[axis] - a[axis] - b[axis] - c[axis])
            gradient[axis] += d_length[axis] / power - length * d_power[axis] / squared
        root_cubed, cube_root_power = math.pow(root, 3.0), math.pow(cube_root, 4.0)
        for entry, (j, k) in enumerate(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))):
            product = d_volume[j] * d_volume[k]
            dd_stable = product / root - volume * volume * product / root_cubed
            dd_power = (
                _POWER_FACTOR * (dd_stable / cube_root)
                - _POWER_FACTOR / 3.0 * 4.0 * (d_stable[j] * d_stable[k]) / cube_root_power
            )
            mixed = d_length[j] * (d_power[k] / squared) + d_length[k] * (d_power[j] / squared)
            matrix[entry] += (
                (6.0 if j == k else 0.0) / power
                - mixed
                - length * dd_power / squared
                + 2.0 * length * (d_power[j] * d_power[k]) / (squared * power)
            )
    determinant = _determinant(matrix)
    if not determinant > _SMALL:
        return False, (0.0, 0.0, 0.0)
    return True, _solve(matrix, determinant, (gradient[0], gradient[1], gradient[2]))


@njit(cache=True)
def _search_in_box(fan: _Fan, lower: Vector, upper: Vector) -> tuple[Vector, float]:
    """Return the best position in ever smaller eighths of a box, and its quality."""
    x, y, z = along((0.0, 0.0, 0.0), plus(upper, lower), 0.5)
    half = along((0.0, 0.0, 0.0), minus(upper, lower), 0.5)
    quality = _quality((x, y, z), fan)
    for _ in range(_SEARCH_STEPS):
        before, centre = quality, (x, y, z)
        x, y, z, quality = 0.0, 0.0, 0.0, 1.0e300
        for side_z in (-0.5, 0.5):
            for side_y in (-0.5, 0.5):
                for side_x in (-0.5, 0.5):
                    trial = (
                        centre[0] + side_x * half[0],
                        centre[1] + side_y * half[1],
                        centre[2] + side_z * half[2],
                    )
                    trial_quality = _quality(trial, fan)
                    if trial_quality < quality:
                        (x, y, z), quality = trial, trial_quality
        half = along((0.0, 0.0, 0.0), half, 0.5)
        if abs(quality - before) / quality < _QUALITY_TOLERANCE:
            break
    return (x, y, z), quality


@njit(cache=True)
def _push_inwards(point: Vector, fan: _Fan) -> Vector:
    """Move a vertex by one hundredth along the unit normals of its flat and inverted tetrahedra.

    The volumes of the fan have to be those at ``point``.
    """
    step = (0.0, 0.0, 0.0)
    for i in range(len(fan.volumes)):
        normal = along((0.0, 0.0, 0.0), row(fan.normals, i), 0.5)
        length = math.sqrt(dot(normal, normal))
        if fan.volumes[i] < _SMALL and length > _TINY:
            unit = normal[0] / length, normal[1] / length, normal[2] / length
            step = along(step, unit, 0.01)
    return plus(point, step)


@njit(cache=True)
def _bounds(triangles: np.ndarray) -> tuple[Vector, Vector]:
    """Return the lower and the upper corner of the box around all triangles."""
    lower = upper = row(triangles[0], 0)
    for triangle in triangles:
        for corner in range(3):
            x, y, z = row(triangle, corner)
            lower = min(lower[0], x), min(lower[1], y), min(lower[2], z)
            upper = max(upper[0], x), max(upper[1], y), max(upper[2], z)
    return lower, upper


@njit(cache=True)
def best_position(triangles: np.ndarray, start: Vector) -> Vector:
    """Return the position of a vertex with the best tetrahedra.

    A search over ever smaller eighths of the box around the triangles gives the
    start of a Newton iteration. The better of the two results is returned.

    Parameters
    ----------
    triangles : numpy.ndarray
        Triangles opposite to the vertex, shape ``(n, 3, 3)``; scaled to size 1 in place.
    start : tuple of float
        Present position, returned when the triangles have no extent.
    """
    lower, upper = _bounds(triangles)
    diagonal = minus(upper, lower)
    size = math.sqrt(dot(diagonal, diagonal))
    if size <= _TINY:
        return start
    scale = 1.0 / size
    triangles *= scale
    normals = np.empty((len(triangles), 3))
    for i in range(len(triangles)):
        normals[i] = _triangle_normal(triangles[i])
    fan = _Fan(triangles, normals, np.empty(len(triangles)), np.empty(len(triangles)))

    zero = (0.0, 0.0, 0.0)
    searched, searched_quality = _search_in_box(
        fan, along(zero, lower, scale), along(zero, upper, scale)
    )
    point, quality = searched, searched_quality
    for _ in range(_SEARCH_STEPS):
        before, origin = quality, point
        has_step, step = _quality_step(point, fan)
        if not has_step:
            point = _push_inwards(point, fan)
            quality = _quality(point, fan)
            continue
        point = minus(point, step)
        quality = _quality(point, fan)
        fraction = 0.8
        for trial in range(5):
            if not quality > before:
                break
            point = along(origin, step, -fraction)
            fraction *= 0.5
            quality = _quality(point, fan)
            if trial == 4 and not quality < before:
                point, quality = origin, before
        if abs(before - quality) / before < _QUALITY_TOLERANCE:
            break
    if quality > searched_quality:
        point = searched
    return point[0] / scale, point[1] / scale, point[2] / scale


@njit(cache=True)
def _depth_penalty(point: Vector, normals: np.ndarray, centres: np.ndarray, depth: float) -> float:
    """Return four times the summed squared distance that a point lacks to ``depth`` in m.

    The distance to a triangle is positive on the side of its unit normal.
    """
    penalty = 0.0
    for i in range(len(normals)):
        distance = dot(row(normals, i), minus(point, row(centres, i))) - depth
        lacking = abs(distance) - distance
        penalty += lacking * lacking
    return penalty


@njit(cache=True)
def _depth_step(point: Vector, normals: np.ndarray, centres: np.ndarray, depth: float) -> Vector:
    """Return the Newton step of the penalty, zero when it has no unique minimum."""
    gradient, matrix = (0.0, 0.0, 0.0), np.zeros(6)
    for i in range(len(normals)):
        distance = dot(row(normals, i), minus(point, row(centres, i))) - depth
        if distance >= 0.0:
            continue
        slope = along((0.0, 0.0, 0.0), row(normals, i), -2.0)
        gradient = along(gradient, slope, abs(distance) - distance)
        for entry, (j, k) in enumerate(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))):
            matrix[entry] += slope[j] * slope[k]
    determinant = _determinant(matrix)
    if not determinant > _SMALL:
        return 0.0, 0.0, 0.0
    step = _solve(matrix, determinant, gradient)
    is_finite = math.isfinite(step[0]) and math.isfinite(step[1]) and math.isfinite(step[2])
    return step if is_finite else (0.0, 0.0, 0.0)


@njit(cache=True)
def _reduce_penalty(
    point: Vector, normals: np.ndarray, centres: np.ndarray, depth: float, tolerance: float
) -> tuple[Vector, float]:
    """Return the position after up to ten Newton steps, and its penalty.

    The iteration ends when the squared step is below ``tolerance``. The penalty
    is zero when no fraction of a step lowers it.
    """
    penalty = _depth_penalty(point, normals, centres, depth)
    for _ in range(10):
        origin = point
        step = _depth_step(point, normals, centres, depth)
        point = minus(point, step)
        if step != (0.0, 0.0, 0.0):
            present = _depth_penalty(point, normals, centres, depth)
            fraction = 0.8
            for trial in range(5):
                if not present > penalty:
                    break
                point = along(origin, step, -fraction)
                fraction *= 0.5
                present = _depth_penalty(point, normals, centres, depth)
                if trial == 4 and not present < penalty:
                    point, step, present = origin, (0.0, 0.0, 0.0), 0.0
            penalty = present
        if dot(step, step) <= tolerance:
            break
    return point, penalty


@njit(cache=True)
def position_inside(triangles: np.ndarray, start: Vector) -> Vector:
    """Return a position at which all tetrahedra around a vertex have a positive volume.

    The vertex shall lie deeper than one hundredth of the size of the box around
    the triangles on the inner side of each of them. The depth is halved, up to
    five times, when the search ends before the vertex is inside.

    Parameters
    ----------
    triangles : numpy.ndarray
        Triangles opposite to the vertex, shape ``(n, 3, 3)``.
    start : tuple of float
        Present position of the vertex.
    """
    lower, upper = _bounds(triangles)
    normals, centres = np.empty((len(triangles), 3)), np.empty((len(triangles), 3))
    count = 0
    for triangle in triangles:
        normal = along((0.0, 0.0, 0.0), _triangle_normal(triangle), 0.5)
        length = math.sqrt(dot(normal, normal))
        if length > _TINY:
            normals[count] = normal[0] / length, normal[1] / length, normal[2] / length
            total = plus(plus(row(triangle, 0), row(triangle, 1)), row(triangle, 2))
            centres[count] = along((0.0, 0.0, 0.0), total, 1.0 / 3.0)
            count += 1
    normals, centres = normals[:count], centres[:count]

    point, is_in_box = start, True
    for axis in range(3):
        is_in_box = is_in_box and lower[axis] <= start[axis] <= upper[axis]
    if not is_in_box:
        point = along((0.0, 0.0, 0.0), plus(lower, upper), 0.5)
    diagonal = minus(upper, lower)
    size_squared = dot(diagonal, diagonal)
    depth = 0.01 * math.sqrt(size_squared)
    for _ in range(5):
        point, penalty = _reduce_penalty(
            point, normals, centres, depth, _STEP_TOLERANCE * size_squared
        )
        is_outside = _depth_penalty(point, normals, centres, 0.0) > _TINY
        if not (penalty < _TINY and is_outside):
            break
        depth /= 2.0
    return point
