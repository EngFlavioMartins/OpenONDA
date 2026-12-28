"""Energy, enstrophy and helicity of Gaussian particles, from the Fourier transform of a lattice."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import math

import numpy as np
from scipy import fft
from scipy.special import erf

from openonda.core._numba import cacheable_njit as njit
from openonda.core.m4_kernel import m4_axis_weights
from openonda.core.slip_slab_images import slab_period_images, slab_period_lattice

from .helmholtz import wave_numbers

# Lattice modes of one block of the spectral sums, to bound their work arrays.
_BLOCK_SHAPE = (16, 32, 128)


@dataclass(frozen=True)
class FourierIntegrals:
    """Integrals over the flow of a particle cloud, per unit density.

    Attributes
    ----------
    total_kinetic_energy : float
        ``0.5 * integral(|u|^2)`` in m^5/s^2.
    total_enstrophy, test_filtered_enstrophy : float
        ``integral(|omega|^2)`` in m^3/s^2, of the whole vorticity and of the vorticity behind a
        Gaussian filter of twice the lattice spacing.
    total_helicity : float
        ``integral(u . omega)`` in m^4/s^2.
    previous_order_total_kinetic_energy, previous_order_total_enstrophy : float
    previous_order_total_helicity : float
        The same integrals with one term less in the expansion of the core radii; the difference
        shows whether the expansion has converged.
    radius_expansion_order : int
        Order of that expansion.
    viscous_kinetic_energy_rate : float or None
        Rate at which the viscosity changes the energy, in m^5/s^3; None without a viscosity.
    energy_measurement : str
        ``"periodic_fourier_energy"`` or ``"unbounded_energy"``. Energies of different
        measurements must not be compared.
    """

    total_kinetic_energy: float
    total_enstrophy: float
    test_filtered_enstrophy: float
    total_helicity: float
    previous_order_total_kinetic_energy: float
    previous_order_total_enstrophy: float
    previous_order_total_helicity: float
    radius_expansion_order: int
    viscous_kinetic_energy_rate: float | None
    energy_measurement: str = "periodic_fourier_energy"


@dataclass(frozen=True)
class CartesianGrid:
    """Lattice that carries the strength of a particle cloud.

    With ``slip_slab`` planes the z axis is periodic and spans one image period: particles and
    reflections deposited on it carry the field of every image.

    Attributes
    ----------
    origin : ndarray, shape (3,)
        First node in m.
    spacing : float
        Lattice spacing in m.
    shape : tuple[int, int, int]
        Nodes per axis.
    slip_slab : tuple[float, float] or None
        Free-slip planes ``(z_min, z_max)`` in m.
    """

    origin: np.ndarray
    spacing: float
    shape: tuple[int, int, int]
    slip_slab: tuple[float, float] | None = None


def _grid_for_particles(
    position: np.ndarray,
    spacing: float,
    padding: int = 3,
    slip_slab: tuple[float, float] | None = None,
) -> CartesianGrid:
    """Return a lattice with ``padding`` nodes around the particles, or one slab period in z."""
    position = np.asarray(position, dtype=np.float64)
    if position.ndim != 2 or position.shape[1] != 3 or len(position) == 0:
        raise ValueError("position must have shape (N, 3) with N > 0")
    if spacing <= 0.0:
        raise ValueError("spacing must be positive")
    lower = np.floor(position.min(axis=0) / spacing).astype(np.int64) - padding
    upper = np.ceil(position.max(axis=0) / spacing).astype(np.int64) + padding
    shape = [int(value) for value in upper - lower + 1]
    origin = lower.astype(np.float64) * spacing
    if slip_slab is not None:
        slip_slab = (float(slip_slab[0]), float(slip_slab[1]))
        origin[2], shape[2] = slab_period_lattice(spacing, slip_slab)
    return CartesianGrid(origin, float(spacing), tuple(shape), slip_slab)


@njit(cache=True)
def _deposit(
    base: np.ndarray,
    weights: tuple[np.ndarray, np.ndarray, np.ndarray],
    strength: np.ndarray,
    periodic_z: bool,
    nodes: np.ndarray,
) -> None:
    """Add particle strengths to the 4 x 4 x 4 nodes around ``base``, on the lattice only."""
    nx, ny, nz, _ = nodes.shape
    for particle in range(len(base)):
        for i in range(4):
            ix = base[particle, 0] + i - 1
            if not 0 <= ix < nx:
                continue
            for j in range(4):
                iy = base[particle, 1] + j - 1
                if not 0 <= iy < ny:
                    continue
                weight_xy = weights[0][particle, i] * weights[1][particle, j]
                for k in range(4):
                    iz = base[particle, 2] + k - 1
                    if periodic_z:
                        iz %= nz
                    if 0 <= iz < nz:
                        weight = weight_xy * weights[2][particle, k]
                        for axis in range(3):
                            nodes[ix, iy, iz, axis] += weight * strength[particle, axis]


def _scatter_vortex_strength_m4(
    position: np.ndarray, vortex_strength: np.ndarray, grid: CartesianGrid
) -> np.ndarray:
    """Return the M4' deposit of particle strengths in m^3/s, shape ``(*grid.shape, 3)``.

    Deposits beyond the lattice are dropped. A slab lattice also takes the reflection of every
    particle and is periodic in z.
    """
    position = np.asarray(position, dtype=np.float64)
    vortex_strength = np.asarray(vortex_strength, dtype=np.float64)
    if position.shape != vortex_strength.shape or position.ndim != 2 or position.shape[1] != 3:
        raise ValueError("position and vortex_strength must both have shape (N, 3)")
    if grid.slip_slab is not None:
        position, vortex_strength = slab_period_images(position, vortex_strength, grid.slip_slab)
    coordinates = (position - grid.origin) / grid.spacing
    base = np.floor(coordinates).astype(np.int64)
    nodes = np.zeros((*grid.shape, 3), dtype=np.float64)
    weights = m4_axis_weights(coordinates - base)
    _deposit(base, weights, vortex_strength, grid.slip_slab is not None, nodes)
    return nodes


def _add_transform(
    spectrum: list[np.ndarray],
    deposit: np.ndarray,
    multiplier: np.ndarray,
    padded_shape: tuple[int, int, int],
) -> None:
    """Add the filtered transform of a deposit to ``spectrum``, component by component."""
    for axis in range(3):
        component = fft.rfftn(deposit[..., axis], s=padded_shape, workers=-1)
        component *= multiplier
        spectrum[axis] += component


def _spectral_blocks(shape: tuple[int, int, int]) -> Iterator[tuple[slice, slice, slice]]:
    """Yield the blocks of a spectrum."""
    (nx, ny, nz), (bx, by, bz) = shape, _BLOCK_SHAPE
    for i in range(0, nx, bx):
        for j in range(0, ny, by):
            for k in range(0, nz, bz):
                yield slice(i, i + bx), slice(j, j + by), slice(k, k + bz)


def _spectral_integrals(
    spectrum: Sequence[np.ndarray],
    waves: Sequence[np.ndarray],
    padded_shape: tuple[int, int, int],
    spacing: float,
    viscosity_spectrum: Sequence[np.ndarray] | None = None,
) -> np.ndarray:
    """Return the integrals of a periodic field from its half spectrum.

    Parameters
    ----------
    spectrum, waves : sequence of ndarray
        Transform of the three strength components and the wave numbers in rad/m.
    padded_shape : tuple[int, int, int]
        Nodes per axis of the transformed lattice.
    spacing : float
        Lattice spacing in m.
    viscosity_spectrum : sequence of ndarray or None
        Transform of strength times viscosity.

    Returns
    -------
    ndarray, shape (5,)
        Energy, enstrophy, test-filtered enstrophy, helicity and viscous energy rate.
    """
    # The half spectrum holds one of each pair of conjugate modes
    multiplicity = np.full(spectrum[0].shape[2], 2.0)
    multiplicity[0] = 1.0
    if padded_shape[2] % 2 == 0:
        multiplicity[-1] = 1.0
    totals = np.zeros(5, dtype=np.float64)
    for block in _spectral_blocks(spectrum[0].shape):
        wave = tuple(component[block] for component in waves)
        norm_sq = sum(component * component for component in wave)
        inverse = np.divide(1.0, norm_sq, out=np.zeros_like(norm_sq), where=norm_sq > 0.0)
        test_filter = np.exp(-(spacing**2) * norm_sq)
        weight = multiplicity[block[2]][None, None, :]
        vorticity = tuple(component[block] for component in spectrum)
        for axis in range(3):
            first, second = (axis + 1) % 3, (axis + 2) % 3
            curl = wave[first] * vorticity[second] - wave[second] * vorticity[first]
            velocity = 1j * curl * inverse
            squared = np.abs(vorticity[axis]) ** 2
            totals[0] += np.sum(weight * np.abs(velocity) ** 2)
            totals[1] += np.sum(weight * squared)
            totals[2] += np.sum(weight * squared * test_filter)
            totals[3] += np.sum(weight * np.real(velocity * vorticity[axis].conj()))
            if viscosity_spectrum is not None:
                viscous = viscosity_spectrum[axis][block].conj()
                totals[4] -= np.sum(weight * np.real(vorticity[axis] * viscous))
    totals /= float(np.prod(padded_shape) * spacing**3)
    totals[0] *= 0.5
    return totals


def _gaussian_pair_tensors(
    radius_sq: np.ndarray, sigma: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the tensors that give the energy and the dissipation of a pair of Gaussian blobs.

    ``sigma`` is the convolved width of both blobs in m. Each tensor is ``a I + b r r``; the
    result is a and b of the energy in 1/m and 1/m^3, then of the dissipation in 1/m^3 and 1/m^5.
    """
    rho_sq = radius_sq / sigma**2
    rho = np.sqrt(rho_sq)
    # Taylor series near the center, where the closed forms cancel
    near = rho < 0.05
    rho = np.where(near, 1.0, rho)
    green = erf(rho) / (4.0 * np.pi * rho)
    gaussian = np.exp(-rho_sq) / np.pi**1.5
    part = ((2.0 * rho**2 - 1.0) * green + 0.5 * gaussian) / (4.0 * rho**2)
    energy_isotropic = (green - part) / sigma
    energy_radial = (-green + 3.0 * part) / (rho**2 * sigma**3)
    enclosed = (erf(rho) - 2.0 / np.sqrt(np.pi) * rho * np.exp(-(rho**2))) / (4.0 * np.pi * rho**3)
    loss_isotropic = (gaussian - enclosed) / sigma**3
    loss_radial = (-gaussian + 3.0 * enclosed) / (sigma**5 * rho**2)

    c, x = 1.0 / np.pi**1.5, rho_sq[near]
    energy_isotropic[near] = c / sigma * (1 / 3 - 2 / 15 * x + 3 / 70 * x**2)
    energy_radial[near] = c / sigma**3 * (1 / 15 - 1 / 35 * x + 1 / 126 * x**2)
    loss_isotropic[near] = c / sigma**3 * (2 / 3 - 4 / 5 * x + 3 / 7 * x**2)
    loss_radial[near] = c / sigma**5 * (2 / 5 - 2 / 7 * x + 1 / 9 * x**2)
    return energy_isotropic, energy_radial, loss_isotropic, loss_radial


def _free_space_energy(
    deposit: np.ndarray, spacing: float, core_radius: float, viscosity: float
) -> tuple[float, float]:
    """Return the energy and the viscous energy rate of equal Gaussian blobs in unbounded space.

    The strengths are correlated with the tensors of a pair of blobs. The box is wide enough that
    no pair wraps around, so the result holds the far field also for a cloud whose total strength
    is not zero, which a division by k^2 in a periodic box does not.
    """
    shape = tuple(fft.next_fast_len(2 * n - 1) for n in deposit.shape[:3])
    offsets = [fft.fftfreq(n) * n * spacing for n in shape]
    r = np.meshgrid(*offsets, indexing="ij", sparse=True)
    energy_isotropic, energy_radial, loss_isotropic, loss_radial = _gaussian_pair_tensors(
        sum(component**2 for component in r), np.sqrt(2.0) * core_radius
    )
    active = [axis for axis in range(3) if np.any(deposit[..., axis])]
    spectra = {axis: fft.rfftn(deposit[..., axis], s=shape, workers=-1) for axis in active}
    energy = power = 0.0
    for i in active:
        for j in active:
            if j < i:
                continue
            correlation = fft.irfftn(spectra[i] * spectra[j].conj(), s=shape, workers=-1)
            energy_tensor = energy_radial * r[i] * r[j]
            loss_tensor = loss_radial * r[i] * r[j]
            if i == j:
                energy_tensor = energy_tensor + energy_isotropic
                loss_tensor = loss_tensor + loss_isotropic
            pairs = 1 if i == j else 2
            energy += 0.5 * pairs * float(np.sum(correlation * energy_tensor))
            power -= viscosity * pairs * float(np.sum(correlation * loss_tensor))
    return energy, power


def _checked_particles(
    position: np.ndarray, vortex_strength: np.ndarray, **scalars: np.ndarray | None
) -> list[np.ndarray | None]:
    """Return the particle arrays in double precision after a check of shapes and signs."""
    position = np.asarray(position, dtype=np.float64)
    vortex_strength = np.asarray(vortex_strength, dtype=np.float64)
    if position.shape != vortex_strength.shape or position.ndim != 2 or position.shape[1] != 3:
        raise ValueError("position and vortex_strength must both have shape (N, 3)")
    checked: list[np.ndarray | None] = [position, vortex_strength]
    for name, values in scalars.items():
        if values is not None:
            values = np.asarray(values, dtype=np.float64)
            if values.shape != (len(position),):
                raise ValueError(f"{name} must have shape (N,)")
            zero_allowed = name == "effective_viscosity"
            if not np.all(values >= 0.0 if zero_allowed else values > 0.0):
                raise ValueError(f"{name} must be {'non-negative' if zero_allowed else 'positive'}")
        checked.append(values)
    return checked


def gaussian_fourier_integrals(
    position: np.ndarray,
    vortex_strength: np.ndarray,
    core_radius: np.ndarray,
    particle_volume: np.ndarray,
    effective_viscosity: np.ndarray | None = None,
    *,
    spacing: float | None = None,
    grid: CartesianGrid | None = None,
    radius_expansion_order: int = 3,
    free_space: bool = False,
    slip_slab: tuple[float, float] | None = None,
) -> FourierIntegrals:
    """Return the energy, enstrophy and helicity of a cloud of Gaussian particles.

    The strengths are deposited on a lattice and transformed. Particles of different core radii
    are taken together by an expansion about the middle ``s`` of the range of ``sigma^2``:

    ``exp(-sigma^2 k^2/4) = exp(-s k^2/4) sum_n [-(sigma^2 - s) k^2/4]^n / n!``

    The middle does not depend on the strengths, so the energy is a quadratic form of them.

    Parameters
    ----------
    position, vortex_strength : ndarray, shape (N, 3)
        Particle centers in m and strengths in m^3/s.
    core_radius, particle_volume : ndarray, shape (N,)
        Core radii in m and volumes in m^3.
    effective_viscosity : ndarray, shape (N,), or None
        Viscosity of each particle in m^2/s, for the viscous energy rate.
    spacing : float or None
        Lattice spacing in m; the median of ``V^(1/3)`` by default.
    grid : CartesianGrid or None
        Lattice to use instead of one that is fitted to the particles.
    radius_expansion_order : int, default=3
        Order of the expansion of the core radii.
    free_space : bool, default=False
        Take the energy and the viscous rate of the unbounded flow instead of the periodic box.
        All particles then need the same core radius and the same viscosity.
    slip_slab : tuple[float, float] or None
        Free-slip planes ``(z_min, z_max)`` in m: the integrals cover the slab only, with the
        field of every image. A given ``grid`` carries its own planes.

    Returns
    -------
    FourierIntegrals
        The integrals per unit density.
    """
    if radius_expansion_order < 1:
        raise ValueError("radius_expansion_order must be at least one")
    position, vortex_strength, core_radius, particle_volume, viscosity = _checked_particles(
        position,
        vortex_strength,
        core_radius=core_radius,
        particle_volume=particle_volume,
        effective_viscosity=effective_viscosity,
    )
    if grid is None:
        if spacing is None:
            spacing = float(np.median(np.cbrt(particle_volume)))
        grid = _grid_for_particles(position, spacing, slip_slab=slip_slab)
    elif spacing is not None and not np.isclose(spacing, grid.spacing):
        raise ValueError("spacing must match the supplied Cartesian grid")
    radius_sq = core_radius * core_radius
    mean_radius_sq = 0.5 * (float(radius_sq.min()) + float(radius_sq.max()))
    radius_sq_offset = radius_sq - mean_radius_sq
    common_radius = not np.any(radius_sq_offset)
    uniform_viscosity = viscosity is not None and bool(np.all(viscosity == viscosity[0]))
    if free_space and (grid.slip_slab or not (common_radius and uniform_viscosity)):
        raise ValueError(
            "free-space integrals require one core radius, one viscosity and no slip planes"
        )

    # Zeros separate the periodic copies; the z axis of a slab lattice is periodic by itself
    padded_shape = (
        2 * grid.shape[0],
        2 * grid.shape[1],
        grid.shape[2] if grid.slip_slab else 2 * grid.shape[2],
    )
    waves = np.broadcast_arrays(*wave_numbers(padded_shape, grid.spacing))
    norm_sq = waves[0] * waves[0] + waves[1] * waves[1] + waves[2] * waves[2]
    mean_gaussian = np.exp(-0.25 * mean_radius_sq * norm_sq)

    spectrum = [np.zeros(norm_sq.shape, dtype=np.complex128) for _ in range(3)]
    viscosity_spectrum = None
    if viscosity is not None and not uniform_viscosity:
        viscosity_spectrum = [np.zeros_like(component) for component in spectrum]
    previous = None
    for order in range(1 if common_radius else radius_expansion_order + 1):
        weight = radius_sq_offset[:, None] ** order
        multiplier = mean_gaussian * (-0.25 * norm_sq) ** order / math.factorial(order)
        deposit = _scatter_vortex_strength_m4(position, vortex_strength * weight, grid)
        _add_transform(spectrum, deposit, multiplier, padded_shape)
        if viscosity_spectrum is not None:
            deposit = _scatter_vortex_strength_m4(
                position, vortex_strength * viscosity[:, None] * weight, grid
            )
            _add_transform(viscosity_spectrum, deposit, multiplier, padded_shape)
        if not common_radius and order == radius_expansion_order - 1:
            previous = _spectral_integrals(spectrum, waves, padded_shape, grid.spacing)
    del multiplier, mean_gaussian, norm_sq

    totals = _spectral_integrals(spectrum, waves, padded_shape, grid.spacing, viscosity_spectrum)
    if previous is None:
        previous = totals.copy()
    if grid.slip_slab is not None:
        # One image period holds the slab and its reflection
        totals *= 0.5
        previous *= 0.5
    energy, enstrophy, test_filtered_enstrophy, helicity, power = totals.tolist()
    previous_energy, previous_enstrophy, _, previous_helicity, _ = previous.tolist()
    if viscosity is None:
        power = None
    elif uniform_viscosity:
        power = -float(viscosity[0]) * enstrophy
    if free_space:
        energy, power = _free_space_energy(
            deposit, grid.spacing, float(core_radius[0]), float(viscosity[0])
        )
        previous_energy = energy
    return FourierIntegrals(
        total_kinetic_energy=energy,
        total_enstrophy=enstrophy,
        test_filtered_enstrophy=test_filtered_enstrophy,
        total_helicity=helicity,
        previous_order_total_kinetic_energy=previous_energy,
        previous_order_total_enstrophy=previous_enstrophy,
        previous_order_total_helicity=previous_helicity,
        radius_expansion_order=radius_expansion_order,
        viscous_kinetic_energy_rate=power,
        energy_measurement="unbounded_energy" if free_space else "periodic_fourier_energy",
    )


__all__ = ["CartesianGrid", "FourierIntegrals", "gaussian_fourier_integrals"]
