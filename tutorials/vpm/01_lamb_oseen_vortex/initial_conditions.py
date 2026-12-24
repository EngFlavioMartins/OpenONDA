"""Straight Gaussian vortex filaments along z on a triangular particle lattice."""

from dataclasses import dataclass
import math

import numpy as np

import openonda.vpm as vpm

Bounds = tuple[float, float]


def centred_coordinates(lower: float, upper: float, spacing: float) -> np.ndarray:
    """Return the coordinates with exactly this spacing that lie centred between two bounds."""
    count = max(1, math.floor((upper - lower) / spacing + 1.0e-12) + 1)
    start = 0.5 * (lower + upper - (count - 1) * spacing)
    return start + spacing * np.arange(count)


@dataclass(frozen=True)
class TriangularPrismDistribution:
    """Triangular lattice in the x-y plane, repeated along z with the same spacing.

    Each particle has the volume ``sqrt(3) h^2 / 2`` of its triangles times ``h``.

    Attributes
    ----------
    bounds : tuple of tuple of float
        Lower and upper bound in m along x, y and z; equal z bounds give one layer.
    spacing : float
        Distance h in m between neighbouring particles.
    core_radius_ratio : float
        Core radius of the particles over their spacing.
    """

    bounds: tuple[Bounds, Bounds, Bounds]
    spacing: float
    core_radius_ratio: float

    def build(self) -> vpm.ParticleDistribution:
        """Return the particles in columns along z, row by row in y."""
        h = self.spacing
        (x_min, x_max), y_bounds, z_bounds = self.bounds
        x = centred_coordinates(x_min, x_max, h)
        y = centred_coordinates(*y_bounds, math.sqrt(3.0) * h / 2.0)
        z = centred_coordinates(*z_bounds, h)
        # Every second row is shifted by half a spacing
        row_x = x + 0.5 * h * (np.arange(len(y)) % 2)[:, None]
        round_off = np.finfo(float).eps
        inside = (row_x >= x_min - round_off) & (row_x <= x_max + round_off)
        plane = np.column_stack((row_x[inside], np.broadcast_to(y[:, None], row_x.shape)[inside]))
        position = np.column_stack((np.repeat(plane, len(z), axis=0), np.tile(z, len(plane))))
        return vpm.ParticleDistribution(
            position=position,
            core_radius=np.full(len(position), self.core_radius_ratio * h),
            particle_volume=np.full(len(position), math.sqrt(3.0) * h**2 / 2.0 * h),
            spacing=h,
        )


@dataclass(frozen=True)
class VortexFilament:
    """Gaussian vortex filament along z.

    The particle cores widen the vortex, so the strengths follow a Gaussian of the squared radius
    ``a^2 - sigma^2``. Weak particles are dropped and the others scaled up to the circulation.

    Attributes
    ----------
    vortex_core_radius : float
        Radius a in m at which the vorticity has fallen to 1/e.
    circulation : float
        Circulation in m^2/s.
    kinematic_viscosity : float
        Viscosity in m^2/s that the particles carry.
    distribution : TriangularPrismDistribution
        Particle positions.
    represented_length : float
        Length in m of the filament that the particles stand for, the slab width of a planar flow.
    tail_minimum_relative_strength : float
        Smallest particle strength over the largest.
    centre : tuple of float
        Point in m on the axis.
    group_id : int
        Number that marks the particles of this filament.
    """

    vortex_core_radius: float
    circulation: float
    kinematic_viscosity: float
    distribution: TriangularPrismDistribution
    represented_length: float
    tail_minimum_relative_strength: float
    centre: tuple[float, float, float] = (0.0, 0.0, 0.0)
    group_id: int = 0

    def build(self) -> vpm.VortexParticleSet:
        """Return the particles of the filament."""
        lattice = self.distribution.build()
        core_squared = self.vortex_core_radius**2 - np.mean(lattice.core_radius) ** 2
        offset = lattice.position[:, :2] - self.centre[:2]
        vorticity = (
            self.circulation
            / (np.pi * core_squared)
            * np.exp(-np.einsum("ij,ij->i", offset, offset) / core_squared)
        )
        strength = vorticity * lattice.particle_volume
        kept = np.abs(strength) >= self.tail_minimum_relative_strength * np.abs(strength).max()
        represented = np.sum(strength[kept]) / self.represented_length
        strength = strength[kept] * self.circulation / represented
        count = len(strength)
        return vpm.VortexParticleSet(
            position=lattice.position[kept],
            velocity=np.zeros((count, 3)),
            vortex_strength=np.outer(strength, (0.0, 0.0, 1.0)),
            core_radius=lattice.core_radius[kept],
            particle_volume=lattice.particle_volume[kept],
            kinematic_viscosity=np.full(count, self.kinematic_viscosity),
            spacing=lattice.spacing,
            group_id=np.full(count, self.group_id, dtype=np.int32),
        )
