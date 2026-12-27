"""Gaussian vortex rings about the x axis, on toroidal particle lattices."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import openonda.vpm as vpm


@dataclass(frozen=True)
class WidnallDisturbance:
    """Radial and axial displacement of a ring centreline, a sum of azimuthal modes.

    The phases of the two directions are independent.

    Attributes
    ----------
    amplitude : float
        Amplitude of the modes up to ``rolloff_mode``, relative to the ring radius. Above it the
        amplitude falls as ``(rolloff_mode / m)**2``, so every mode bends the centreline by about
        the same curvature.
    number_of_modes : int
        The modes are 1 to ``number_of_modes``.
    rolloff_mode : int
        Last mode with the full amplitude.
    seed : int
        Seed of the radial phases; the axial ones take ``seed + 1``.
    band_modes : tuple[int, int]
        First and last mode of a band with extra amplitude, to seed the Widnall instability.
    band_amplitude : float, default=0
        Extra amplitude of each mode of the band, relative to the ring radius.
    """

    amplitude: float
    number_of_modes: int
    rolloff_mode: int
    seed: int
    band_modes: tuple[int, int]
    band_amplitude: float = 0.0

    def radial(self, azimuth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the radial displacement over the ring radius and its azimuthal derivative."""
        return self._sum_of_modes(azimuth, self.seed)

    def axial(self, azimuth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the axial displacement over the ring radius and its azimuthal derivative."""
        return self._sum_of_modes(azimuth, self.seed + 1)

    def _sum_of_modes(self, azimuth: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
        phases = 2.0 * np.pi * np.random.default_rng(seed).random(self.number_of_modes)
        displacement, slope = np.zeros_like(azimuth), np.zeros_like(azimuth)
        first, last = self.band_modes
        for mode, phase in enumerate(phases, start=1):
            amplitude = self.amplitude * min(1.0, (self.rolloff_mode / mode) ** 2)
            if first <= mode <= last:
                amplitude += self.band_amplitude
            displacement += amplitude * np.cos(mode * azimuth + phase)
            slope -= amplitude * mode * np.sin(mode * azimuth + phase)
        return displacement, slope


def ring_azimuth(y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Return the azimuth about the x axis in rad, from the z axis towards -y."""
    return np.arctan2(-y, z)


@dataclass(frozen=True)
class ToroidalDistribution:
    """Hexagonal lattice of the tube cross-section, revolved about the x axis.

    The tube follows the displaced centreline. The number of particles round the ring is a
    multiple of four, so an undisturbed ring keeps the symmetry of the Cartesian axes.

    Attributes
    ----------
    centre : tuple[float, float, float]
        Centre of the ring in m.
    ring_radius, tube_radius : float
        Radii of the centreline and of the tube in m.
    spacing : float
        Particle spacing in m.
    core_radius_ratio : float
        Particle core radius over the spacing.
    disturbance : WidnallDisturbance
        Displacement of the centreline.
    """

    centre: tuple[float, float, float]
    ring_radius: float
    tube_radius: float
    spacing: float
    core_radius_ratio: float
    disturbance: WidnallDisturbance

    def build(self) -> vpm.ParticleDistribution:
        """Return the particle positions, core radii and volumes."""
        axial_offset, radial_offset = self._cross_section().T
        circumference = 2.0 * np.pi * (self.ring_radius + self.tube_radius)
        count = 4 * max(2, int(np.ceil(np.ceil(circumference / self.spacing) / 4)))
        angle = np.tile(2.0 * np.pi * np.arange(count) / count, len(axial_offset))
        cosine, sine = np.cos(angle), np.sin(angle)
        azimuth = ring_azimuth(cosine, sine)
        radial_shift, _ = self.disturbance.radial(azimuth)
        axial_shift, _ = self.disturbance.axial(azimuth)
        axial = np.repeat(axial_offset, count) + self.ring_radius * axial_shift
        radius = np.repeat(radial_offset, count) + self.ring_radius * (1.0 + radial_shift)
        cell_area = 0.5 * np.sqrt(3.0) * self.spacing**2
        return vpm.ParticleDistribution(
            position=np.column_stack((axial, radius * cosine, radius * sine)) + self.centre,
            core_radius=np.full(len(radius), self.core_radius_ratio * self.spacing),
            particle_volume=cell_area * radius * 2.0 * np.pi / count,
            spacing=self.spacing,
        )

    def _cross_section(self) -> np.ndarray:
        """Return the axial and radial offsets of the lattice points inside the tube."""
        row_spacing = 0.5 * np.sqrt(3.0) * self.spacing
        rows = int(np.ceil(self.tube_radius / row_spacing))
        columns = int(np.ceil(self.tube_radius / self.spacing)) + rows
        row, column = np.meshgrid(
            np.arange(-rows, rows + 1), np.arange(-columns, columns + 1), indexing="ij"
        )
        offsets = np.column_stack(
            (self.spacing * (column + 0.5 * row).ravel(), (row_spacing * row).ravel())
        )
        inside = np.sum(offsets**2, axis=1) <= (self.tube_radius + 16.0 * np.finfo(float).eps) ** 2
        return offsets[inside]


@dataclass(frozen=True)
class VortexRing:
    """Vortex ring with a Gaussian core about a displaced centreline, normal to the x axis.

    The particle cores already smooth the field, so the strengths follow a Gaussian of squared
    radius ``vortex_core_radius**2 - core_radius**2``. They are scaled to the exact circulation.

    Attributes
    ----------
    centre : tuple[float, float, float]
        Centre of the ring in m.
    radius, vortex_core_radius : float
        Radius of the centreline and e-folding radius of the vorticity in m.
    circulation : float
        Circulation in m^2/s; a positive ring moves towards +x.
    kinematic_viscosity : float
        Molecular viscosity of the particles in m^2/s.
    disturbance : WidnallDisturbance
        Displacement of the centreline.
    distribution : ToroidalDistribution
        Particles that carry the ring.
    group_id : int
        Group of the particles.
    """

    centre: tuple[float, float, float]
    radius: float
    vortex_core_radius: float
    circulation: float
    kinematic_viscosity: float
    disturbance: WidnallDisturbance
    distribution: ToroidalDistribution
    group_id: int

    def build(self) -> vpm.VortexParticleSet:
        """Return the particles of the ring; the solver computes their velocity."""
        particles = self.distribution.build()
        count = len(particles)
        axial, y, z = (particles.position - self.centre).T
        distance = np.hypot(y, z)
        azimuth = ring_azimuth(y, z)
        radial_shift, radial_slope = self.disturbance.radial(azimuth)
        axial_shift, axial_slope = self.disturbance.axial(azimuth)

        core_squared = self.vortex_core_radius**2 - np.mean(particles.core_radius) ** 2
        distance_squared = (distance - self.radius * (1.0 + radial_shift)) ** 2 + (
            axial - self.radius * axial_shift
        ) ** 2
        vorticity = (
            self.circulation / (np.pi * core_squared) * np.exp(-distance_squared / core_squared)
        )
        # Vortex lines follow the displaced centreline, so they also have radial and axial parts
        cosine, sine, zero = np.cos(azimuth), np.sin(azimuth), np.zeros(count)
        tangential = np.column_stack((zero, -cosine, -sine))
        radial = np.column_stack((zero, -sine, cosine))
        slope = self.radius / distance
        direction = tangential + (radial_slope * slope)[:, None] * radial
        direction[:, 0] += axial_slope * slope
        strength = (vorticity * particles.particle_volume)[:, None] * direction

        # Circulation of the particles about the ring axis
        represented = np.sum(np.sum(strength * tangential, axis=1) / distance) / (2.0 * np.pi)
        return vpm.VortexParticleSet(
            position=particles.position,
            velocity=np.zeros_like(particles.position),
            vortex_strength=strength * self.circulation / represented,
            core_radius=particles.core_radius,
            particle_volume=particles.particle_volume,
            kinematic_viscosity=np.full(count, self.kinematic_viscosity),
            spacing=particles.spacing,
            group_id=np.full(count, self.group_id, dtype=np.int32),
        )
