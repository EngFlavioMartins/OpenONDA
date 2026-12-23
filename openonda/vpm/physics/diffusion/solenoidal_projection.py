"""Helmholtz projection of the GBD vorticity lattice onto its divergence-free part.

Between the explicit Laplacian and the regeneration, GBD holds the vortex strength on a
uniform lattice. Remeshing an advected particle set onto that lattice leaves a longitudinal
part, which the stretching term then amplifies. The projection removes it mode by mode on the
zero-padded support of the field,

    w_hat <- w_hat - k (k . w_hat) / k^2.

The transverse part k x w_hat is unchanged mode by mode, and with it the induced velocity and
the kinetic energy; so is the total vorticity (k = 0). The particle cores multiply every mode
by the same real factor, so the projected node field also makes the Gaussian blob field
divergence-free.

The correction is not compact: it decays like a dipole field, r^-3, outside the support. It is
kept only on the nodes that hold vorticity, so the projection adds no particles. This leaves
part of the divergence in one step, and repeated every step it keeps the divergence small.

Between slip planes the projection commutes with the reflections, so it acts on one image
period in z. Next to walls the solid nodes hold no vorticity, so the correction leaves them
empty; the field it projects ends at the wall, as the regenerated particles do.
"""

from __future__ import annotations

from dataclasses import dataclass
import os

import numpy as np

from ...numerics.lattice_transform import FourierArrays, LatticeTransform, TransformBox

__all__ = ["SolenoidalLatticeProjection"]


@dataclass
class SolenoidalProjectionStatistics:
    """Diagnostics of the last projection."""

    longitudinal_fraction: float = 0.0
    """Share of sum |w_hat|^2 that the projection removed."""

    def as_row(self) -> dict[str, float]:
        """Return the columns of the flow-integral log."""
        return {"solenoidal_projection_longitudinal_fraction": self.longitudinal_fraction}


def _gpu_transform_works() -> bool:
    """Whether CuPy can transform here; ``OPENONDA_PROJECTION_DEVICE=cpu`` keeps the GPU free."""
    if os.environ.get("OPENONDA_PROJECTION_DEVICE", "").strip().lower() == "cpu":
        return False
    try:
        import cupy
        import cupyx.scipy.fft  # noqa: F401

        if cupy.cuda.runtime.getDeviceCount() < 1:
            return False
        cupy.fft.rfft(cupy.zeros(8, dtype=cupy.float32))
    except Exception:
        return False
    return True


def _project(
    arrays: FourierArrays, field: np.ndarray, shape: tuple[int, int, int], spacing: float
) -> tuple[np.ndarray, float]:
    """Return the divergence-free part of ``field`` and the removed share of sum |w_hat|^2."""
    xp = arrays.xp
    spectrum = arrays.forward(xp.asarray(field, dtype=xp.float32), shape)
    kx, ky, kz = arrays.wave_numbers(shape, spacing)
    k2 = kx * kx + ky * ky + kz * kz
    k2[0, 0, 0] = 1.0  # k . w_hat vanishes at k = 0: the total vorticity is kept
    divergence = (kx * spectrum[..., 0] + ky * spectrum[..., 1] + kz * spectrum[..., 2]) / k2
    weight = arrays.mode_weight(shape[2])
    total = float(xp.sum(xp.sum(xp.abs(spectrum) ** 2, axis=-1) * weight))
    removed = float(xp.sum(xp.abs(divergence) ** 2 * k2 * weight))
    for axis, wave in enumerate((kx, ky, kz)):
        spectrum[..., axis] -= wave * divergence
    projected = arrays.to_host(arrays.inverse(spectrum, shape))
    return projected, (removed / total if total > 0.0 else 0.0)


def _correction_within_node(old: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Return the nodes whose correction is no larger than the vorticity they hold.

    The longitudinal part lives where the vorticity is; far from it the correction is the
    dipole tail of the projection, which would only add weak strength to the diffusion tail.
    """
    correction = np.linalg.norm(new - old, axis=-1)
    return correction <= np.linalg.norm(old, axis=-1)


class SolenoidalLatticeProjection:
    """Project a GBD vorticity lattice onto its divergence-free part.

    The transform runs on the GPU with CuPy where that works, and otherwise with SciPy.
    """

    def __init__(self) -> None:
        self.transform = LatticeTransform(use_cuda=_gpu_transform_works())
        self.statistics = SolenoidalProjectionStatistics()

    def report_rows(self) -> list[tuple[str, str]]:
        """Return the rows of the configuration report."""
        return [("solenoidal projection", f"lattice Helmholtz projection, {self.transform}")]

    def apply(
        self,
        grid: np.ndarray,
        spacing: float,
        origin_z: float | None = None,
        slab_bounds: tuple[float, float] | None = None,
        support: np.ndarray | None = None,
    ) -> SolenoidalProjectionStatistics:
        """Project the lattice in place.

        Parameters
        ----------
        grid : numpy.ndarray
            Vortex strength of the nodes in m^3/s, shape (nx, ny, nz, 3).
        spacing : float
            Node spacing in m.
        origin_z : float or None, default=None
            z of node 0 in m; slip planes need it.
        slab_bounds : tuple[float, float] or None, default=None
            z of the slip planes in m. Every node of the lattice, halo images included, is then
            refreshed from the projected image period.
        support : numpy.ndarray or None, default=None
            Boolean lattice of the nodes to correct; None corrects every node that holds strength.
            GBD passes the nodes it regenerates: on the weak diffusion tail the correction would
            lift nodes above the threshold, and the support would grow every step.

        Returns
        -------
        SolenoidalProjectionStatistics
            Diagnostics of this projection.
        """
        self.statistics = SolenoidalProjectionStatistics()
        occupied = np.any(grid != 0.0, axis=-1)
        if not occupied.any():
            return self.statistics
        spacing = float(spacing)
        box = TransformBox.around(occupied, spacing, origin_z, slab_bounds)
        projected, self.statistics.longitudinal_fraction = self.transform.run(
            "Solenoidal projection", _project, box.vector(grid), box.shape, spacing
        )
        projected = box.on_region(box.crop(projected) * box.scalar(occupied)[..., None])
        if support is None:
            grid[box.region] = projected
        else:
            old = grid[box.region]
            kept = support[box.region] & _correction_within_node(old, projected)
            np.copyto(old, projected, where=kept[..., None])
        return self.statistics
