"""Spectral eddy viscosity with the Kraichnan cusp, applied to the GBD vorticity lattice.

Each GBD step holds the vorticity on a uniform lattice between the explicit Laplacian and
the regeneration of the particles. The closure transforms that lattice field and multiplies
every Fourier mode by

    exp(-nu_t(k | k_c) k^2 dt),
    nu_t(k | k_c) = C_K^(-3/2) [0.441 + 15.2 exp(-3.03 k_c / k)] sqrt(E(k_c) / k_c),

the eddy viscosity of the eddy-damped quasi-normal Markovian theory for the energy transfer
across a sharp cut-off (Chollet & Lesieur 1981). E(k_c) is the shell-averaged kinetic-energy
spectrum of the lattice field over 0.9 k_c <= k <= k_c, per unit volume of the vortical region
(the nodes that hold strength), so the closure acts only as far as energy has reached the
cut-off: a field with no content there is unchanged.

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
import math
from typing import Any

import numpy as np

from ..numerics.lattice_transform import FourierArrays, LatticeTransform, TransformBox

__all__ = ["SpectralCuspClosure"]

PLATEAU = 0.441
CUSP_AMPLITUDE = 15.2
CUSP_RATE = 3.03
CUTOFF_BAND = 0.9  # E(k_c) averages the shells 0.9 k_c <= k <= k_c
TAPER_CELLS = 4  # cells over which the weight of the E(k_c) estimate rises outside an excluded box
# An empty node stays empty below this fraction of the largest node: the transform leaves
# about one float32 epsilon of round-off on every node of the box, the damping far more.
ROUNDOFF_FLOOR = 8.0 * float(np.finfo(np.float32).eps)


@dataclass
class SpectralCuspStatistics:
    """Diagnostics of the last application, in SI units (energy per unit density)."""

    cutoff_wavenumber: float = 0.0
    """Cut-off k_c in rad/m."""
    cutoff_energy_spectrum: float = 0.0
    """Kinetic-energy spectrum E(k_c) in m^3/s^2."""
    plateau_eddy_viscosity: float = 0.0
    """Eddy viscosity of the modes far below the cut-off, in m^2/s."""
    cutoff_eddy_viscosity: float = 0.0
    """Eddy viscosity at the cut-off, in m^2/s."""
    subgrid_kinetic_energy_rate: float = 0.0
    """Energy that the closure takes from the particle field per unit time, in m^5/s^3.

    The cores are included, as in the total kinetic energy of the flow integrals.
    """

    def as_row(self) -> dict[str, float]:
        """Return the columns of the flow-integral log; the energy rate of the flow is negative."""
        return {
            "spectral_cutoff_wavenumber": self.cutoff_wavenumber,
            "spectral_cutoff_energy_spectrum": self.cutoff_energy_spectrum,
            "spectral_plateau_eddy_viscosity": self.plateau_eddy_viscosity,
            "spectral_cutoff_eddy_viscosity": self.cutoff_eddy_viscosity,
            "subgrid_kinetic_energy_rate": -self.subgrid_kinetic_energy_rate,
        }


def _distance_from_box(
    coordinates: list[np.ndarray], bounds: tuple[float, ...], spacing: float
) -> np.ndarray:
    """Return the distance in cells of every node from a box (x0, x1, y0, y1, z0, z1)."""
    outside = [
        np.maximum(np.maximum(bounds[2 * axis] - nodes, nodes - bounds[2 * axis + 1]), 0.0)
        / spacing
        for axis, nodes in enumerate(coordinates)
    ]
    return np.sqrt(
        outside[0][:, None, None] ** 2
        + outside[1][None, :, None] ** 2
        + outside[2][None, None, :] ** 2
    )


def _estimate_weight(
    box: TransformBox,
    spacing: float,
    origin: np.ndarray | None,
    solid: np.ndarray | None,
    excluded_bounds: tuple[tuple[float, ...], ...] | None,
) -> np.ndarray | None:
    """Return the weight of each transformed node in the E(k_c) estimate, or None for all ones."""
    if solid is None and not excluded_bounds:
        return None
    weight = None
    if excluded_bounds:
        nodes = (
            np.arange(box.region[0].start, box.region[0].stop),
            np.arange(box.region[1].start, box.region[1].stop),
            np.r_[box.z_nodes],
        )
        coordinates = [start + spacing * n for start, n in zip(origin, nodes, strict=True)]
        for bounds in excluded_bounds:
            distance = _distance_from_box(coordinates, bounds, spacing)
            taper = 0.5 - 0.5 * np.cos(np.pi * np.minimum(distance / TAPER_CELLS, 1.0))
            taper = taper.astype(np.float32)
            weight = taper if weight is None else weight * taper
    if solid is not None:
        fluid = ~box.scalar(solid)
        weight = fluid.astype(np.float32) if weight is None else weight * fluid
    return weight


def _modal_energy(
    arrays: FourierArrays, spectrum: Any, waves: tuple[Any, Any, Any], k2: Any, n_z: int
) -> Any:
    """Return |u_hat|^2 of the induced velocity for each mode, both halves counted."""
    xp = arrays.xp
    kx, ky, kz = waves
    # |u_hat|^2 = (|w_hat|^2 - |k . w_hat|^2 / k^2) / k^2
    longitudinal = kx * spectrum[..., 0] + ky * spectrum[..., 1] + kz * spectrum[..., 2]
    energy = (xp.sum(xp.abs(spectrum) ** 2, axis=-1) - xp.abs(longitudinal) ** 2 / k2) / k2
    energy[0, 0, 0] = 0.0
    return energy * arrays.mode_weight(n_z)


def _without_roundoff(xp: Any, field: Any, occupied: Any) -> Any:
    """Return ``field`` with the empty nodes that hold only round-off set to zero.

    The regeneration and the moment redistribution would otherwise handle every node of the box.
    """
    magnitude = xp.max(xp.abs(field), axis=-1)
    kept = xp.asarray(occupied) | (magnitude > ROUNDOFF_FLOOR * float(xp.max(magnitude)))
    return field * kept[..., None]


class SpectralCuspClosure:
    """Apply the cusp eddy viscosity to a GBD vorticity lattice.

    Parameters
    ----------
    kolmogorov_constant : float, default=1.4
        Kolmogorov constant ``C_K`` of the assumed inertial range.
    cutoff_wavenumber : float or None, default=None
        Cut-off ``k_c`` in rad/m; None uses the lattice Nyquist wavenumber ``pi/h``.
    use_cuda : bool, default=False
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
        self.transform = LatticeTransform(use_cuda=use_cuda)
        self.statistics = SpectralCuspStatistics()

    def report_rows(self) -> list[tuple[str, str]]:
        """Return the rows of the configuration report."""
        cutoff = "pi / h" if self.cutoff_wavenumber is None else f"{self.cutoff_wavenumber:g} rad/m"
        return [
            ("model", "spectral eddy viscosity with Kraichnan cusp (Chollet-Lesieur)"),
            ("Kolmogorov constant", f"{self.kolmogorov_constant:g}"),
            ("cut-off wavenumber", cutoff),
            ("transform", str(self.transform)),
        ]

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
        """Damp the lattice in place.

        Parameters
        ----------
        grid : numpy.ndarray
            Vortex strength of the nodes in m^3/s, shape (nx, ny, nz, 3).
        spacing : float
            Node spacing in m.
        time_step_size : float
            Time over which the eddy viscosity acts, in s.
        core_radius : float, default=0.0
            Core radius in m of the particles that the lattice regenerates. It enters only the
            recorded energy sink; zero gives the sink of the lattice field itself.
        origin : numpy.ndarray or None, default=None
            Position in m of node (0, 0, 0); slip planes and excluded regions need it.
        slab_bounds : tuple[float, float] or None, default=None
            z of the slip planes in m.
        solid : numpy.ndarray or None, default=None
            Boolean lattice of the nodes inside walls. They stay empty and do not enter E(k_c).
        excluded_bounds : tuple or None, default=None
            Boxes (x0, x1, y0, y1, z0, z1) in m left out of E(k_c), with a cosine taper outside
            them: the regions whose vorticity the FVM replaces after every interval.

        Returns
        -------
        SpectralCuspStatistics
            Diagnostics of this application.
        """
        if (slab_bounds is not None or excluded_bounds) and origin is None:
            raise ValueError(
                "the spectral closure needs the lattice origin with slip planes or excluded regions"
            )
        spacing = float(spacing)
        cutoff = math.pi / spacing
        if self.cutoff_wavenumber is not None:
            cutoff = float(self.cutoff_wavenumber)
        self.statistics = SpectralCuspStatistics(cutoff_wavenumber=cutoff)
        occupied = np.any(grid != 0.0, axis=-1)
        if not occupied.any():
            return self.statistics

        origin_z = None if origin is None else float(origin[2])
        box = TransformBox.around(occupied, spacing, origin_z, slab_bounds)
        damped, spectrum_level, removed = self.transform.run(
            "Spectral closure",
            self._damp,
            box,
            box.vector(grid),
            box.scalar(occupied),
            _estimate_weight(box, spacing, origin, solid, excluded_bounds),
            spacing,
            float(time_step_size),
            float(core_radius),
        )
        grid[box.region] = box.on_region(damped)
        if solid is not None:
            grid[solid] = 0.0  # the strength that the damping spread into walls is dropped

        amplitude = self._viscosity_scale(spectrum_level)
        self.statistics.cutoff_energy_spectrum = spectrum_level
        self.statistics.plateau_eddy_viscosity = amplitude * PLATEAU
        self.statistics.cutoff_eddy_viscosity = amplitude * (
            PLATEAU + CUSP_AMPLITUDE * math.exp(-CUSP_RATE)
        )
        self.statistics.subgrid_kinetic_energy_rate = (
            removed / box.slab_copies / float(time_step_size)
        )
        return self.statistics

    def _viscosity_scale(self, spectrum_level: float) -> float:
        """Return C_K^(-3/2) sqrt(E(k_c) / k_c) in m^2/s."""
        scale = math.sqrt(max(spectrum_level, 0.0) / self.statistics.cutoff_wavenumber)
        return self.kolmogorov_constant**-1.5 * scale

    def _damp(
        self,
        arrays: FourierArrays,
        box: TransformBox,
        field: np.ndarray,
        occupied: np.ndarray,
        weight: np.ndarray | None,
        spacing: float,
        time_step_size: float,
        core_radius: float,
    ) -> tuple[np.ndarray, float, float]:
        """Return the damped field, E(k_c) in m^3/s^2 and the energy removed from the box."""
        xp = arrays.xp
        cutoff = self.statistics.cutoff_wavenumber
        field = xp.asarray(field, dtype=xp.float32)
        waves = arrays.wave_numbers(box.shape, spacing)
        k2 = waves[0] * waves[0] + waves[1] * waves[1] + waves[2] * waves[2]
        k2[0, 0, 0] = 1.0
        magnitude = xp.sqrt(k2)
        # Parseval for the vorticity w = Gamma / h^3 of nodes on cells of volume h^3: the
        # kinetic energy (per unit density) of the transform box
        energy_scale = 0.5 / (spacing**3 * float(np.prod(box.shape)))

        spectrum = arrays.forward(field, box.shape)
        modal_energy = _modal_energy(arrays, spectrum, waves, k2, box.shape[2])
        if weight is None:
            estimate, n_nodes = modal_energy, float(np.count_nonzero(occupied))
        else:
            weighted = arrays.forward(field * xp.asarray(weight)[..., None], box.shape)
            estimate = _modal_energy(arrays, weighted, waves, k2, box.shape[2])
            n_nodes = float(np.sum(weight * occupied))
        # The spectrum of the theory is per unit mass, m^3/s^2, so that nu_t comes out in m^2/s
        spectrum_level = 0.0
        if n_nodes > 0.0:
            band = (magnitude >= CUTOFF_BAND * cutoff) & (magnitude <= cutoff)
            band_energy = float(xp.sum(estimate[band])) * energy_scale
            spectrum_level = band_energy / (n_nodes * spacing**3) / ((1.0 - CUTOFF_BAND) * cutoff)

        eddy_viscosity = self._viscosity_scale(spectrum_level) * (
            PLATEAU + CUSP_AMPLITUDE * xp.exp(-CUSP_RATE * cutoff / magnitude)
        )
        exponent = eddy_viscosity * k2 * xp.float32(time_step_size)
        exponent[0, 0, 0] = 0.0
        # 1 - f^2 without cancellation: the damping per step is often below 1e-6
        modal_energy *= xp.exp(-0.5 * core_radius**2 * k2)
        removed = float(xp.sum(modal_energy * -xp.expm1(-2.0 * exponent))) * energy_scale
        spectrum *= xp.exp(-exponent)[..., None]
        damped = box.crop(arrays.inverse(spectrum, box.shape))
        return arrays.to_host(_without_roundoff(xp, damped, occupied)), spectrum_level, removed
