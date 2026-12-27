"""Fourier transforms of the particle vorticity on a zero-padded lattice, and spectra from them.

The strengths are deposited on a lattice of the particle spacing with the M4' kernel, as in the
solver's flow integrals and grid diffusion. The Gaussian particle cores multiply the transform by
``exp(-sigma^2 k^2 / 4)``. Spectra are shell densities: their integrals over ``k`` are the totals
over the flow, per unit density.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import fft

from openonda.vpm.numerics.fourier_integrals import (
    CartesianGrid,
    deposit_vortex_strength_m4,
    grid_for_particles,
)

PADDING = 1.5  # size of the periodic box over that of the lattice

Vector = Sequence[np.ndarray]  # three components on the lattice or in wavenumber space


def cross(a: Vector, b: Vector) -> list[np.ndarray]:
    """Return the components of ``a x b``."""
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


class LatticeSpectra:
    """Lattice around the particles of one or more states, with its transforms.

    Parameters
    ----------
    states : sequence of dict[str, ndarray]
        Particle fields of the backups that share the lattice.
    reference : dict[str, ndarray]
        State that gives the particle spacing, the core radius and the viscosity.
    margin : int
        Lattice nodes beyond the outermost particles.

    Attributes
    ----------
    grid : CartesianGrid
        Lattice that carries the particle strengths.
    shape : tuple[int, int, int]
        Nodes of the periodic box.
    kinematic_viscosity : float
        Molecular viscosity in m^2/s.
    k : list[ndarray]
        Wavenumber components in 1/m, which broadcast against each other.
    k_squared, inverse_k_squared : ndarray
        Squared wavenumber in 1/m^2 and its inverse, zero for the mean.
    wavenumbers : ndarray
        Centres of the shells in 1/m.
    """

    def __init__(
        self,
        states: Sequence[dict[str, np.ndarray]],
        reference: dict[str, np.ndarray],
        *,
        margin: int,
    ) -> None:
        spacing = float(np.median(np.cbrt(reference["particle_volume"])))
        core_radius = float(np.median(reference["core_radius"]))
        self.kinematic_viscosity = float(np.median(reference["kinematic_viscosity"]))
        position = np.vstack([state["position"] for state in states])
        self.grid: CartesianGrid = grid_for_particles(position, spacing, padding=margin)
        self.shape = tuple(fft.next_fast_len(int(np.ceil(PADDING * n))) for n in self.grid.shape)
        frequencies = [fft.fftfreq(n, d=spacing) for n in self.shape[:2]]
        frequencies.append(fft.rfftfreq(self.shape[2], d=spacing))
        self.k = np.meshgrid(*(2.0 * np.pi * f for f in frequencies), indexing="ij", sparse=True)
        self.k_squared = self.k[0] ** 2 + self.k[1] ** 2 + self.k[2] ** 2
        self.inverse_k_squared = np.divide(
            1.0, self.k_squared, out=np.zeros_like(self.k_squared), where=self.k_squared > 0.0
        )
        self._core = np.exp(-0.25 * core_radius**2 * self.k_squared)
        # The real transform stores half of k_z: every plane but the first and last counts twice
        self._weight = np.full(self.shape[2] // 2 + 1, 2.0)
        self._weight[0] = 1.0
        if self.shape[2] % 2 == 0:
            self._weight[-1] = 1.0
        shell_width = 2.0 * np.pi / (min(self.shape) * spacing)
        self._shell = np.minimum(
            (np.sqrt(self.k_squared) / shell_width + 0.5).astype(np.int64),
            int(np.pi / spacing / shell_width) + 1,
        )
        self._density = spacing**3 / np.prod(self.shape) / shell_width
        self.wavenumbers = shell_width * np.arange(int(self._shell.max()) + 1)

    def lattice_vorticity(self, state: dict[str, np.ndarray]) -> np.ndarray:
        """Return the vorticity in 1/s that the strengths give the nodes, without the cores."""
        strength = deposit_vortex_strength_m4(state["position"], state["vortex_strength"], self.grid)
        return strength / self.grid.spacing**3

    def box_transform(self, values: np.ndarray) -> np.ndarray:
        """Return the transform of one component on the lattice, zero in the rest of the box."""
        return fft.rfftn(values, s=self.shape, workers=-1)

    def transform(self, field: np.ndarray) -> list[np.ndarray]:
        """Return the transform of a vector field on the lattice, seen through the cores."""
        return [self.box_transform(field[..., axis]) * self._core for axis in range(3)]

    def on_lattice(self, component: np.ndarray) -> np.ndarray:
        """Return one transformed component on the nodes of the lattice."""
        nx, ny, nz = self.grid.shape
        return fft.irfftn(component, s=self.shape, workers=-1)[:nx, :ny, :nz]

    def velocity(self, vorticity: Vector) -> list[np.ndarray]:
        """Return the transform of the velocity, ``i k x w / k^2``."""
        return [1j * component * self.inverse_k_squared for component in cross(self.k, vorticity)]

    def shell_density(self, values: np.ndarray) -> np.ndarray:
        """Sum a quantity over the modes of each shell and divide it by the shell width."""
        weighted = (self._weight * values).ravel()
        return np.bincount(self._shell.ravel(), weighted, len(self.wavenumbers)) * self._density

    def energy(self, vorticity: Vector) -> np.ndarray:
        """Return the kinetic-energy spectrum ``|u|^2 / 2`` in m^6/s^2."""
        # |k x w|^2 = k^2 |w|^2 - |k . w|^2
        longitudinal = np.abs(sum(k * w for k, w in zip(self.k, vorticity, strict=True))) ** 2
        transverse = (
            sum(np.abs(w) ** 2 for w in vorticity) - longitudinal * self.inverse_k_squared
        )
        return self.shell_density(0.5 * transverse * self.inverse_k_squared)

    def enstrophy(self, vorticity: Vector) -> np.ndarray:
        """Return the enstrophy spectrum ``|w|^2`` in m^4/s^2."""
        return self.shell_density(sum(np.abs(w) ** 2 for w in vorticity))
