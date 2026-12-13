"""Helmholtz projection of the GBD vorticity lattice onto its divergence-free part.

Between the explicit Laplacian and the regeneration, GBD holds the vortex strength on a
uniform lattice. Remeshing an advected particle set onto that lattice leaves a longitudinal
part, which the stretching term then amplifies. The projection removes it mode by mode on the
zero-padded support of the field,

    w_hat <- w_hat - k (k . w_hat) / k^2.

The transverse part k x w_hat is unchanged mode by mode, and with it the induced velocity and
the kinetic energy; so is the total vorticity (k = 0). The particle cores multiply every mode
by the same real factor, so the projected node field also makes the Gaussian blob field
divergence-free. The correction is not compact: it decays like a dipole field, r^-3, outside
the support. It is kept only on the nodes that hold vorticity, so the projection adds no
particles. On a single lattice of the leapfrogging rings of tutorial 08 (h = R_0/40, t = 10)
this leaves 21 % of the divergence, against 9 % when the correction is also kept two cells
beyond the support. Repeated every step, the two agree: from t = 0 to 12.5 both hold the
vorticity-divergence error of the run below 0.003, against up to 0.12 without the projection,
and their energies differ by less than 0.04 %. The band of two cells regenerated 17-37 % more
particles and made the run 40 % slower.

Between slip planes the field of all images is periodic in z with twice the slab width, and the
projection commutes with the reflections: it transforms one image period, built from the slab
nodes with the axial parity of the images as for the spectral cusp, without padding in z.
Next to walls the solid nodes hold no vorticity, so the correction leaves them empty; the field
it projects ends at the wall, as the regenerated particles do.

GBD holds the lattice on the host. The transform runs on the GPU with CuPy where it works,
and otherwise with SciPy on the cores the process may use. On those lattices one projection takes 0.7 s at t = 1 and 3.3 s at t = 12 on
two cores, and no GPU memory.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os

import numpy as np
from scipy import fft as scipy_fft

from openonda.core.slip_slab_images import AXIAL_PARITY, slab_image_lattice

__all__ = ["SolenoidalLatticeProjection"]

MARGIN_CELLS = 8  # zero cells around the vorticity support, on the lattice and in the transform


@dataclass
class SolenoidalProjectionStatistics:
    """Diagnostics of the last projection."""

    longitudinal_fraction: float = 0.0
    """Share of sum |w_hat|^2 that the projection removed."""

    def as_row(self) -> dict[str, float]:
        return {"solenoidal_projection_longitudinal_fraction": self.longitudinal_fraction}


def _usable_cupy():
    """CuPy when it can run an FFT on a GPU here, else ``None``; OPENONDA_PROJECTION_DEVICE=cpu keeps it off."""
    if os.environ.get("OPENONDA_PROJECTION_DEVICE", "").strip().lower() == "cpu":
        return None
    try:
        import cupy
        import cupyx.scipy.fft  # noqa: F401

        if cupy.cuda.runtime.getDeviceCount() < 1:
            return None
        cupy.fft.rfft(cupy.zeros(8, dtype=cupy.float32))
        return cupy
    except Exception:
        return None


def _correction_within_node(old: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Nodes whose correction is no larger than the vorticity they hold.

    The longitudinal part lives where the vorticity is; far from it the correction is the
    dipole tail of the projection, which would only add weak strength to the diffusion tail.
    """
    correction = np.linalg.norm(new - old, axis=-1)
    return correction <= np.linalg.norm(old, axis=-1)


class SolenoidalLatticeProjection:
    """Project a GBD vorticity lattice of spacing ``h`` onto its divergence-free part."""

    def __init__(self) -> None:
        self.workers = len(os.sched_getaffinity(0))
        self.statistics = SolenoidalProjectionStatistics()
        self._cupy = _usable_cupy()

    def report_rows(self) -> list[tuple[str, str]]:
        where = "CuPy FFT on the GPU" if self._cupy else f"SciPy FFT on {self.workers} cores"
        return [("solenoidal projection", f"lattice Helmholtz projection, {where}")]

    def _transform(self, values: np.ndarray, shape: tuple[int, int, int], h: float):
        """Project ``values`` spectrally; return the projected lattice and the removed share.

        On the GPU when CuPy works there, else on the host; a GPU without room falls back.
        """
        if self._cupy is not None:
            try:
                return self._project(self._cupy, values, shape, h)
            except self._cupy.cuda.memory.OutOfMemoryError:
                self._cupy.get_default_memory_pool().free_all_blocks()
        return self._project(None, values, shape, h)

    def _project(self, cp, values: np.ndarray, shape: tuple[int, int, int], h: float):
        xp = np if cp is None else cp
        if cp is None:
            spectrum = scipy_fft.rfftn(
                values.astype(np.float32, copy=False), s=shape, axes=(0, 1, 2), workers=self.workers
            )
        else:
            import cupyx.scipy.fft as cupy_fft

            spectrum = cupy_fft.rfftn(cp.asarray(values, dtype=cp.float32), s=shape, axes=(0, 1, 2))
        kx, ky, kz = (xp.asarray(k) for k in self._wavenumbers(shape, h))
        k2 = kx * kx + ky * ky + kz * kz
        k2[0, 0, 0] = 1.0  # k . w_hat vanishes at k = 0: the total vorticity is kept
        divergence = (kx * spectrum[..., 0] + ky * spectrum[..., 1] + kz * spectrum[..., 2]) / k2
        # The half spectrum stores the modes 0 < k_z < Nyquist once for two
        weight = xp.full(shape[2] // 2 + 1, 2.0, dtype=xp.float32)
        weight[0] = 1.0
        if shape[2] % 2 == 0:
            weight[-1] = 1.0
        total = float(xp.sum(xp.sum(xp.abs(spectrum) ** 2, axis=-1) * weight))
        removed = float(xp.sum(xp.abs(divergence) ** 2 * k2 * weight))
        spectrum[..., 0] -= kx * divergence
        spectrum[..., 1] -= ky * divergence
        spectrum[..., 2] -= kz * divergence
        if cp is None:
            projected = scipy_fft.irfftn(spectrum, s=shape, axes=(0, 1, 2), workers=self.workers)
        else:
            import cupyx.scipy.fft as cupy_fft

            projected = cp.asnumpy(cupy_fft.irfftn(spectrum, s=shape, axes=(0, 1, 2)))
            del spectrum, divergence
        return projected, (removed / total if total > 0.0 else 0.0)

    @staticmethod
    def _wavenumbers(shape: tuple[int, int, int], spacing: float):
        k = [2.0 * math.pi * scipy_fft.fftfreq(n, d=spacing) for n in shape[:2]]
        k.append(2.0 * math.pi * scipy_fft.rfftfreq(shape[2], d=spacing))
        kx = k[0].astype(np.float32)[:, None, None]
        ky = k[1].astype(np.float32)[None, :, None]
        kz = k[2].astype(np.float32)[None, None, :]
        return kx, ky, kz

    def apply(
        self,
        grid: np.ndarray,
        spacing: float,
        origin_z: float | None = None,
        slab_bounds: tuple[float, float] | None = None,
        support: np.ndarray | None = None,
    ) -> SolenoidalProjectionStatistics:
        """Project ``grid``, the vortex strength per node in m^3/s, shape (nx, ny, nz, 3), in place.

        With ``slab_bounds``, the slip planes, ``origin_z`` is the z of node 0 in m; the
        projection then transforms one image period in z and refreshes every node of the
        lattice, halo images included, from it.

        ``support``, a boolean lattice, limits the correction to its nodes; every other node
        keeps its value. GBD passes the nodes at or above the regeneration threshold: the
        correction decays only like a dipole field, and added to the weak diffusion tail it
        lifted those nodes above the threshold, so the support grew by the diffusion padding
        every step until weak particles filled the domain (a rotor run held 6 M particles
        against 0.25 M without the projection).
        """
        statistics = SolenoidalProjectionStatistics()
        occupied = np.any(grid != 0.0, axis=-1)
        if not occupied.any():
            self.statistics = statistics
            return statistics
        if slab_bounds is not None and origin_z is None:
            raise ValueError("slab_bounds need origin_z, the z of lattice node 0")
        h = float(spacing)
        # The support with a margin of zeros for the correction field, and a further margin of
        # transform padding that keeps the periodic images apart.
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
            values = grid[box]
        else:
            # One image period, nodes start .. start + period - 1, from the slab nodes: a node
            # beyond the upper plane takes its mirror node with the axial parity.
            twice_lower, period = slab_image_lattice(float(origin_z), h, slab_bounds)
            start = -(-twice_lower // 2)
            window = start + np.arange(period)
            reflected = 2 * window > twice_lower + period
            z_nodes = np.where(reflected, twice_lower + period - window, window)
            if z_nodes.min() < 0 or z_nodes.max() >= grid.shape[2]:
                raise ValueError("the GBD lattice does not hold the whole slab")
            parity = np.where(reflected[:, None], AXIAL_PARITY[None, :], 1.0).astype(np.float32)
            values = grid[box[0], box[1]][:, :, z_nodes] * parity[None, None]
            occupied_period = occupied[box[0], box[1]][:, :, z_nodes]
            shape[2] = period
        shape = tuple(shape)

        projected, removed_share = self._transform(values, shape, h)
        if slab_bounds is None:
            window = tuple(slice(0, b - a) for a, b in zip(lower, upper, strict=True))
            kept = occupied[box] if support is None else occupied[box] & support[box]
            new = projected[window]
            if support is not None:
                kept &= _correction_within_node(grid[box], new)
            grid[box] = np.where(kept[..., None], new, grid[box])
        else:
            result = projected[: upper[0] - lower[0], : upper[1] - lower[1]]
            result = result * occupied_period[..., None]
            # Every lattice node lies a whole number of periods from one node of the period
            node = np.arange(grid.shape[2])
            mapped = result[:, :, (node - start) % period]
            if support is None:
                grid[box[0], box[1]] = mapped
            else:
                old = grid[box[0], box[1]]
                kept = support[box[0], box[1]] & _correction_within_node(old, mapped)
                grid[box[0], box[1]] = np.where(kept[..., None], mapped, old)

        statistics.longitudinal_fraction = removed_share
        self.statistics = statistics
        return statistics
