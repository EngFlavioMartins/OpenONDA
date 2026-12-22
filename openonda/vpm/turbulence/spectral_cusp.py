"""Spectral eddy viscosity with the Kraichnan cusp, applied to the GBD vorticity lattice.

Each GBD step holds the vorticity on a uniform lattice between the explicit Laplacian and
the regeneration of the particles. The closure transforms that lattice field and multiplies
every Fourier mode by

    exp(-nu_t(k | k_c) k^2 dt),
    nu_t(k | k_c) = C_K^(-3/2) [0.441 + 15.2 exp(-3.03 k_c / k)] sqrt(E(k_c) / k_c),

the eddy viscosity of the eddy-damped quasi-normal Markovian theory for the energy transfer
across a sharp cut-off (Kraichnan 1976; Chollet & Lesieur 1981). E(k_c) is the shell-averaged
kinetic-energy spectrum of the lattice field over 0.9 k_c <= k <= k_c, per unit volume of the
vortical region (the nodes that hold strength), so the closure acts only as far as energy has
reached the cut-off: a field with no content there is unchanged.

Between slip planes the closure transforms one image period in z; next to walls it keeps the
solid nodes empty, and it leaves the solid and any excluded region (the FVM replacement region
of a coupled run) out of E(k_c).

A real multiplier of |k| leaves k . w_hat proportional to w_hat, so it creates no vorticity
divergence; it leaves the total vorticity (k = 0) and the linear impulse (its gradient vanishes
at k = 0) unchanged. Its energy sink is known mode by mode: the multiplier f removes
(1 - f(k)^2) of the energy of each mode. The recorded sink is that of the particle field, whose
Gaussian cores of radius sigma scale the energy of a mode of the lattice by exp(-sigma^2 k^2 / 2).
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math

import numpy as np
from scipy import fft as scipy_fft

from openonda.core.slip_slab_images import AXIAL_PARITY, slab_image_lattice

LOGGER = logging.getLogger("openonda.vpm")

__all__ = ["SpectralCuspClosure"]

PLATEAU = 0.441
CUSP_AMPLITUDE = 15.2
CUSP_RATE = 3.03
CUTOFF_BAND = 0.9  # E(k_c) averages the shells 0.9 k_c <= k <= k_c
MARGIN_CELLS = 8  # zero cells around the vorticity support, on the lattice and in the transform
TAPER_CELLS = 4  # cells over which the weight of the E(k_c) estimate rises outside an excluded box
# An empty node stays empty below this fraction of the largest node: the transform leaves
# about one float32 epsilon of round-off on every node of the box, the damping far more.
ROUNDOFF_FLOOR = 8.0 * float(np.finfo(np.float32).eps)


@dataclass
class SpectralCuspStatistics:
    """Diagnostics of the last application, in SI units (energy per unit density).

    ``subgrid_kinetic_energy_rate`` is the energy per unit time that the closure takes from the
    particle field, with the cores included as in the total kinetic energy of the flow integrals.
    """

    cutoff_wavenumber: float = 0.0
    cutoff_energy_spectrum: float = 0.0
    plateau_eddy_viscosity: float = 0.0
    cutoff_eddy_viscosity: float = 0.0
    subgrid_kinetic_energy_rate: float = 0.0

    def as_row(self) -> dict[str, float]:
        return {
            "spectral_cutoff_wavenumber": self.cutoff_wavenumber,
            "spectral_cutoff_energy_spectrum": self.cutoff_energy_spectrum,
            "spectral_plateau_eddy_viscosity": self.plateau_eddy_viscosity,
            "spectral_cutoff_eddy_viscosity": self.cutoff_eddy_viscosity,
            "subgrid_kinetic_energy_rate": -self.subgrid_kinetic_energy_rate,
        }


class SpectralCuspClosure:
    """Apply the cusp eddy viscosity to a GBD vorticity lattice of spacing ``h``.

    Parameters
    ----------
    kolmogorov_constant : float
        Kolmogorov constant ``C_K`` of the assumed inertial range.
    cutoff_wavenumber : float or None
        Cut-off ``k_c`` in rad/m; None uses the lattice Nyquist wavenumber ``pi/h``.
    use_cuda : bool
        Transform on the GPU with CuPy (cuFFT); otherwise with SciPy on the host.
    """

    def __init__(
        self,
        kolmogorov_constant: float = 1.4,
        cutoff_wavenumber: float | None = None,
        *,
        use_cuda: bool = False,
    ) -> None:
        self.kolmogorov_constant = float(kolmogorov_constant)
        self.cutoff_wavenumber = cutoff_wavenumber
        self.use_cuda = bool(use_cuda)
        if self.use_cuda:
            import cupy
            import cupyx.scipy.fft as cufft

            self._xp, self._fft = cupy, cufft
            self._fft_plan_cache = cupy.fft.config.get_plan_cache()
            self._device_errors = (cupy.cuda.memory.OutOfMemoryError, cupy.cuda.cufft.CuFFTError)
        else:
            self._xp, self._fft = np, scipy_fft
        # Steps transformed on the host because the device had no memory left for the box
        self.host_fallbacks = 0
        self.statistics = SpectralCuspStatistics()

    def report_rows(self) -> list[tuple[str, str]]:
        cutoff = "pi / h" if self.cutoff_wavenumber is None else f"{self.cutoff_wavenumber:g} rad/m"
        return [
            ("model", "spectral eddy viscosity with Kraichnan cusp (Chollet-Lesieur)"),
            ("Kolmogorov constant", f"{self.kolmogorov_constant:g}"),
            ("cut-off wavenumber", cutoff),
            ("transform", "cuFFT" if self.use_cuda else "SciPy FFT"),
        ]

    def _wavenumbers(self, shape: tuple[int, int, int], spacing: float):
        xp = self._xp
        k = [2.0 * math.pi * scipy_fft.fftfreq(n, d=spacing) for n in shape[:2]]
        k.append(2.0 * math.pi * scipy_fft.rfftfreq(shape[2], d=spacing))
        kx = xp.asarray(k[0], dtype=xp.float32)[:, None, None]
        ky = xp.asarray(k[1], dtype=xp.float32)[None, :, None]
        kz = xp.asarray(k[2], dtype=xp.float32)[None, None, :]
        return kx, ky, kz

    def apply(
        self,
        grid: np.ndarray,
        spacing: float,
        time_step_size: float,
        *,
        core_radius: float = 0.0,
        origin: np.ndarray | None = None,
        slab_bounds: tuple[float, float] | None = None,
        solid: np.ndarray | None = None,
        excluded_bounds: tuple[tuple[float, ...], ...] | None = None,
    ) -> SpectralCuspStatistics:
        """Damp ``grid``, the vortex strength per node in m^3/s, shape (nx, ny, nz, 3), in place.

        ``core_radius`` is that of the particles the lattice regenerates, in m. It enters only the
        recorded energy sink; zero gives the sink of the lattice field itself.
        ``origin`` is the position in m of node (0, 0, 0); it places ``slab_bounds`` and
        ``excluded_bounds``. With ``slab_bounds``, the slip planes, the closure transforms
        one image period in z, twice the slab width, built from the slab nodes with the
        axial parity of the images. ``solid`` (nx, ny, nz) marks nodes inside walls: they
        stay empty and do not enter E(k_c). ``excluded_bounds`` lists boxes (x0, x1, y0, y1,
        z0, z1) left out of E(k_c), with a cosine taper of TAPER_CELLS outside them: the
        regions whose vorticity the coupler replaces from the FVM after every interval.
        """
        if (slab_bounds is not None or excluded_bounds) and origin is None:
            raise ValueError(
                "the spectral closure needs the lattice origin with slip planes or excluded regions"
            )
        arguments = (
            grid,
            spacing,
            time_step_size,
            core_radius,
            origin,
            slab_bounds,
            solid,
            excluded_bounds,
        )
        if not self.use_cuda:
            return self._damp(*arguments)
        try:
            statistics = self._damp(*arguments)
        except self._device_errors as error:
            # The particle solver holds most of the device, and another job may hold the rest.
            # ``grid`` is written only after the transforms, so the step is redone on the host.
            self._release_device_memory()
            self.host_fallbacks += 1
            if self.host_fallbacks == 1:
                LOGGER.warning(
                    "Spectral closure: no device memory for the transform (%s); this step, and any "
                    "later one that finds none, is transformed on the host",
                    error,
                )
            device = self._xp, self._fft
            self._xp, self._fft = np, scipy_fft
            try:
                statistics = self._damp(*arguments)
            finally:
                self._xp, self._fft = device
        self._release_device_memory()
        return statistics

    def _release_device_memory(self) -> None:
        # The transform box changes size from step to step, so CuPy's pool and cuFFT's plan
        # cache would keep the blocks of every earlier size. The leapfrogging rings of
        # tutorial 08 grew to 3.2 GB at 412,000 particles that way; one step needs 0.25 GB.
        self._fft_plan_cache.clear()
        self._xp.get_default_memory_pool().free_all_blocks()

    def _modal_energy(self, spectrum, kx, ky, kz, k2, nz: int):
        """Energy of each mode of the half spectrum, both halves counted."""
        xp = self._xp
        # |u_hat|^2 = (|w_hat|^2 - |k . w_hat|^2 / k^2) / k^2 for the induced velocity
        longitudinal = kx * spectrum[..., 0] + ky * spectrum[..., 1] + kz * spectrum[..., 2]
        modal_energy = (
            xp.sum(xp.abs(spectrum) ** 2, axis=-1) - xp.abs(longitudinal) ** 2 / k2
        ) / k2
        modal_energy[0, 0, 0] = 0.0
        # The half spectrum stores the modes 0 < k_z < Nyquist once for two
        weight = xp.full(nz // 2 + 1, 2.0, dtype=xp.float32)
        weight[0] = 1.0
        if nz % 2 == 0:
            weight[-1] = 1.0
        return modal_energy * weight[None, None, :]

    def _estimate_weight(self, box, z_nodes, spacing, origin, solid, excluded_bounds):
        """Weight of each transformed node in the E(k_c) estimate, or None for all ones."""
        if solid is None and not excluded_bounds:
            return None
        h = float(spacing)
        x = origin[0] + h * np.arange(box[0].start, box[0].stop)
        y = origin[1] + h * np.arange(box[1].start, box[1].stop)
        z = origin[2] + h * np.asarray(z_nodes, dtype=np.float64)
        weight = np.ones((len(x), len(y), len(z)), dtype=np.float32)
        for bounds in excluded_bounds or ():
            outside = [
                np.maximum(np.maximum(bounds[2 * a] - c, c - bounds[2 * a + 1]), 0.0) / h
                for a, c in enumerate((x, y, z))
            ]
            distance = np.sqrt(
                outside[0][:, None, None] ** 2
                + outside[1][None, :, None] ** 2
                + outside[2][None, None, :] ** 2
            )
            taper = 0.5 - 0.5 * np.cos(np.pi * np.minimum(distance / TAPER_CELLS, 1.0))
            weight *= taper.astype(np.float32)
        if solid is not None:
            weight[solid[box[0], box[1]][:, :, z_nodes]] = 0.0
        return weight

    def _damp(
        self,
        grid: np.ndarray,
        spacing: float,
        time_step_size: float,
        core_radius: float,
        origin: np.ndarray | None,
        slab_bounds: tuple[float, float] | None,
        solid: np.ndarray | None,
        excluded_bounds: tuple[tuple[float, ...], ...] | None,
    ) -> SpectralCuspStatistics:
        xp, fft = self._xp, self._fft
        h = float(spacing)
        cutoff = math.pi / h if self.cutoff_wavenumber is None else float(self.cutoff_wavenumber)
        statistics = SpectralCuspStatistics(cutoff_wavenumber=cutoff)
        occupied = np.any(grid != 0.0, axis=-1)
        if not occupied.any():
            self.statistics = statistics
            return statistics
        # The support with a margin of zeros: the damping spreads a little vorticity into
        # the margin, and a further margin of transform padding keeps the periodic images
        # apart.
        lower, upper = [], []
        for axis in range(3):
            filled = np.flatnonzero(occupied.any(axis=tuple(a for a in range(3) if a != axis)))
            lower.append(max(int(filled[0]) - MARGIN_CELLS, 0))
            upper.append(min(int(filled[-1]) + 1 + MARGIN_CELLS, grid.shape[axis]))
        box = tuple(slice(a, b) for a, b in zip(lower, upper, strict=True))
        shape = [
            scipy_fft.next_fast_len(b - a + MARGIN_CELLS, real=True)
            for a, b in zip(lower, upper, strict=True)
        ]
        if slab_bounds is None:
            z_nodes = np.arange(lower[2], upper[2])
            parity = None
            # Energies of the transform box are those of the flow
            image_share = 1.0
        else:
            # Between slip planes the field of all images is periodic in z with twice the slab
            # width. One period, nodes start .. start + period - 1, comes from the slab nodes:
            # a node beyond the upper plane takes its mirror node with the axial parity.
            twice_lower, period = slab_image_lattice(float(origin[2]), h, slab_bounds)
            start = -(-twice_lower // 2)
            window = start + np.arange(period)
            reflected = 2 * window > twice_lower + period
            z_nodes = np.where(reflected, twice_lower + period - window, window)
            if z_nodes.min() < 0 or z_nodes.max() >= grid.shape[2]:
                raise ValueError("the GBD lattice does not hold the whole slab")
            parity = np.where(reflected[:, None], AXIAL_PARITY[None, :], 1.0).astype(np.float32)
            shape[2] = period
            # The period holds the slab twice
            image_share = 0.5
        shape = tuple(shape)

        values = grid[box[0], box[1]][:, :, z_nodes]
        if parity is not None:
            values = values * parity[None, None, :, :]
        field = xp.asarray(values, dtype=xp.float32)
        kx, ky, kz = self._wavenumbers(shape, h)
        k2 = kx * kx + ky * ky + kz * kz
        k2[0, 0, 0] = 1.0
        magnitude = xp.sqrt(k2)
        band = (magnitude >= CUTOFF_BAND * cutoff) & (magnitude <= cutoff)
        # Parseval for the vorticity w = Gamma / h^3 of nodes on cells of volume h^3: the
        # kinetic energy (per unit density) of the transform box
        energy_scale = 0.5 / (h**3 * float(np.prod(shape)))

        spectrum = fft.rfftn(field, s=shape, axes=(0, 1, 2))
        modal_energy = self._modal_energy(spectrum, kx, ky, kz, k2, shape[2])
        occupied_box = occupied[box[0], box[1]][:, :, z_nodes]
        weight = self._estimate_weight(box, z_nodes, h, origin, solid, excluded_bounds)
        if weight is None:
            estimate_energy = modal_energy
            estimate_volume = float(np.count_nonzero(occupied_box)) * h**3
        else:
            weighted = fft.rfftn(field * xp.asarray(weight)[..., None], s=shape, axes=(0, 1, 2))
            estimate_energy = self._modal_energy(weighted, kx, ky, kz, k2, shape[2])
            estimate_volume = float(np.sum(weight * occupied_box)) * h**3
        # E(k_c) per unit volume of the vortical region (nodes that hold strength), averaged
        # over the shells 0.9 k_c <= k <= k_c: the spectrum of the theory is per unit mass,
        # m^3/s^2, so that nu_t comes out in m^2/s.
        band_energy = float(xp.sum(estimate_energy[band])) * energy_scale
        cutoff_spectrum = (
            band_energy / estimate_volume / ((1.0 - CUTOFF_BAND) * cutoff)
            if estimate_volume > 0.0
            else 0.0
        )
        amplitude = self.kolmogorov_constant**-1.5 * math.sqrt(max(cutoff_spectrum, 0.0) / cutoff)
        safe = xp.maximum(magnitude, xp.float32(1e-30))
        eddy_viscosity = amplitude * (PLATEAU + CUSP_AMPLITUDE * xp.exp(-CUSP_RATE * cutoff / safe))
        exponent = eddy_viscosity * k2 * xp.float32(time_step_size)
        exponent[0, 0, 0] = 0.0
        multiplier = xp.exp(-exponent)
        # 1 - f^2 without cancellation: the damping per step is often below 1e-6
        modal_energy *= xp.exp(-0.5 * float(core_radius) ** 2 * k2)
        removed = float(xp.sum(modal_energy * -xp.expm1(-2.0 * exponent))) * energy_scale
        spectrum *= multiplier[..., None]
        damped = fft.irfftn(spectrum, s=shape, axes=(0, 1, 2))
        result = damped[: upper[0] - lower[0], : upper[1] - lower[1], : len(z_nodes)]
        # Without the floor, every empty node of the box would carry round-off, and the
        # regeneration and the moment redistribution would handle all of them each step.
        node_magnitude = xp.max(xp.abs(result), axis=-1)
        floor = ROUNDOFF_FLOOR * float(xp.max(node_magnitude))
        kept = xp.asarray(occupied_box) | (node_magnitude > floor)
        result = result * kept[..., None]
        result = np.asarray(result) if xp is np else result.get()
        if slab_bounds is None:
            grid[box] = result
        else:
            # Every lattice node lies a whole number of periods from one node of the period
            node = np.arange(grid.shape[2])
            grid[box[0], box[1]] = result[:, :, (node - start) % period]
        if solid is not None:
            # Walls keep their nodes empty; the strength the damping spread there is dropped
            grid[solid] = 0.0

        statistics.cutoff_energy_spectrum = cutoff_spectrum
        statistics.plateau_eddy_viscosity = amplitude * PLATEAU
        statistics.cutoff_eddy_viscosity = amplitude * (
            PLATEAU + CUSP_AMPLITUDE * math.exp(-CUSP_RATE)
        )
        statistics.subgrid_kinetic_energy_rate = image_share * removed / float(time_step_size)
        self.statistics = statistics
        return statistics
