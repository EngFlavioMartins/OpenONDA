"""FVM vortex strength of the lattice cubes, from the velocity on their faces."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .geometry import SolidBoundary
from .interpolation import FVMVelocityInterpolator, InterpolationStencil
from .transfer_lattice import TransferLattice, smoothstep
from .vortex_moments import cross


@dataclass(frozen=True, eq=False)
class _FaceStencil:
    """The lattice-cube faces normal to one axis, each shared by the cubes on its two sides."""

    upper_face: np.ndarray
    """Face on the upper side of each cube."""
    lower_face: np.ndarray
    """Face on the lower side of each cube."""
    in_fluid: np.ndarray
    """Mask of the faces that take the FVM velocity."""
    fluid_velocity: InterpolationStencil
    """Interpolation of the FVM velocity at these faces."""
    fluid_weight: np.ndarray
    """Weight of the FVM velocity at these faces, below one within a spacing of a wall."""
    near_solid: np.ndarray
    """Mask of the faces that take the velocity of the solid."""
    solid_points: np.ndarray
    """Midpoints in m of these faces."""
    solid_weight: np.ndarray
    """Weight of the solid velocity at these faces."""
    is_reflected: np.ndarray
    """Mask of the faces beyond a slip plane, which take the mirrored velocity."""

    def velocity(
        self,
        velocity: np.ndarray,
        gradient: np.ndarray,
        solid_velocity: Callable[[np.ndarray], np.ndarray] | None,
    ) -> np.ndarray:
        """Return the velocity in m/s at the midpoint of each face."""
        result = np.zeros((len(self.in_fluid), 3))
        result[self.in_fluid] = (
            self.fluid_velocity.sample(velocity, gradient) * self.fluid_weight[:, None]
        )
        if solid_velocity is not None and len(self.solid_points):
            result[self.near_solid] += self.solid_weight[:, None] * solid_velocity(
                self.solid_points
            )
        result[self.is_reflected, 2] *= -1.0
        return result


class FVMTargetStrength:
    """FVM vortex strength of each lattice cube, by Stokes' theorem.

    The strength of a cube is the integral of ``n x u`` over its six faces, with one
    velocity sample at each face midpoint. Two neighbouring cubes share the sample, so
    the strengths of any set of cubes sum to the integral over its surface.

    Parameters
    ----------
    lattice : TransferLattice
        Transfer lattice.
    interpolator : FVMVelocityInterpolator
        Interpolator of the FVM velocity, in the coordinates of the lattice.
    walls : SolidBoundary or None
        Walls of the FVM domain. Within a spacing of them the sampled velocity goes over to
        that of the solid.
    """

    def __init__(
        self,
        lattice: TransferLattice,
        interpolator: FVMVelocityInterpolator,
        walls: SolidBoundary | None,
    ) -> None:
        self._lattice = lattice
        # Cubes in the solid hold strength where the solid deforms.
        self._cubes = np.flatnonzero((lattice.in_fluid & lattice.in_fvm_domain) | lattice.in_solid)
        self._faces = [self._face_stencil(axis, interpolator, walls) for axis in range(3)]

    def _face_stencil(
        self, axis: int, interpolator: FVMVelocityInterpolator, walls: SolidBoundary | None
    ) -> _FaceStencil:
        """Return the stencil of the faces normal to an axis."""
        box = self._lattice.box
        cube = box.indices(self._cubes)
        centre = self._lattice.positions[self._cubes]
        # The upper face of a cube is the lower face of the next one along the axis.
        face_shape = np.array(box.shape) + np.eye(3, dtype=int)[axis]
        upper = np.ravel_multi_index((cube + np.eye(3, dtype=int)[axis]).T, face_shape)
        lower = np.ravel_multi_index(cube.T, face_shape)
        cube_below, cube_above = (np.full(int(np.prod(face_shape)), -1) for _ in range(2))
        cube_below[upper] = cube_above[lower] = np.arange(len(centre))
        used = np.flatnonzero((cube_below >= 0) | (cube_above >= 0))
        cube_below, cube_above = cube_below[used], cube_above[used]
        # The midpoint of a face follows from the cube below it where there is one.
        points = centre[np.where(cube_below >= 0, cube_below, cube_above)]
        points[:, axis] += np.where(cube_below >= 0, 0.5, -0.5) * box.spacing
        row = np.empty(int(np.prod(face_shape)), dtype=np.int64)
        row[used] = np.arange(len(used))
        is_reflected = np.zeros(len(points), dtype=bool)
        if self._lattice.slip_planes is not None:
            z_min, z_max = self._lattice.slip_planes
            below, above = points[:, 2] < z_min, points[:, 2] > z_max
            points[below, 2] = 2.0 * z_min - points[below, 2]
            points[above, 2] = 2.0 * z_max - points[above, 2]
            is_reflected = below | above
        weight = np.ones(len(points))
        if walls is not None:
            distance = walls.signed_distance_near(points, box.spacing)
            weight = smoothstep(distance, 0.0, box.spacing)
        in_fluid, near_solid = weight > 0.0, weight < 1.0
        return _FaceStencil(
            upper_face=row[upper],
            lower_face=row[lower],
            in_fluid=in_fluid,
            fluid_velocity=interpolator.prepare(points[in_fluid]),
            fluid_weight=weight[in_fluid],
            near_solid=near_solid,
            solid_points=points[near_solid],
            solid_weight=1.0 - weight[near_solid],
            is_reflected=is_reflected,
        )

    def evaluate(
        self,
        velocity: np.ndarray,
        gradient: np.ndarray,
        solid_velocity: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> np.ndarray:
        """Return the strength in m^3/s of each lattice cube, shape ``(n, 3)``.

        Parameters
        ----------
        velocity : numpy.ndarray
            FVM cell velocities in m/s in body axes, shape ``(M, 3)``.
        gradient : numpy.ndarray
            FVM velocity gradients ``G[i, j] = d(u_j)/d(x_i)`` in 1/s, shape ``(M, 3, 3)``.
        solid_velocity : callable, optional
            Velocity in m/s of the solid at body points. Without it the solid is at rest in
            body coordinates.
        """
        strength = np.zeros((len(self._cubes), 3))
        for normal, faces in zip(np.eye(3), self._faces, strict=True):
            sampled = faces.velocity(velocity, gradient, solid_velocity)
            difference = sampled[faces.upper_face] - sampled[faces.lower_face]
            strength += self._lattice.box.spacing**2 * cross(normal, difference)
        target = np.zeros_like(self._lattice.positions)
        target[self._cubes] = strength
        return target


__all__ = ["FVMTargetStrength"]
