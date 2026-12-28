"""Fourier transforms of the vorticity lattice, on the host with SciPy or on a GPU with CuPy.

The spectral closure and the solenoidal projection both filter the lattice vorticity mode by
mode. :class:`TransformBox` picks the nodes to transform, and :class:`LatticeTransform` runs a
filter on the chosen device.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
import logging
from types import ModuleType
from typing import Any, NamedTuple

import numpy as np
from scipy import fft as scipy_fft

from openonda.core.slip_slab_images import AXIAL_PARITY, slab_image_lattice
from openonda.runtime import worker_thread_count

from .helmholtz import wave_numbers

LOGGER = logging.getLogger("openonda.vpm")

MARGIN_CELLS = 8  # zero cells around the vorticity support, on the lattice and in the transform


class TransformBox(NamedTuple):
    """Nodes of a lattice, shape (nx, ny, nz), that a transform reads and writes.

    In free space the box is the vorticity support with a margin of zeros, into which a filter
    spreads a little vorticity, and a further margin of zero padding that keeps the periodic
    images apart. Between slip planes the field of all images is periodic in z with twice the
    slab width: the box then holds one such period, built from the slab nodes.
    """

    region: tuple[slice, slice, slice]
    """Lattice nodes that take the filtered field."""
    shape: tuple[int, int, int]
    """Nodes of the transform, zero padding included."""
    z_nodes: slice | np.ndarray
    """Lattice node that each transform plane is read from."""
    planes: slice | np.ndarray
    """Transform plane that each z node of ``region`` is written from."""
    parity: np.ndarray | None
    """Sign of each vector component on each transform plane, shape (n_planes, 3); None is one."""

    @classmethod
    def around(
        cls,
        occupied: np.ndarray,
        spacing: float,
        origin_z: float | None = None,
        slab_bounds: tuple[float, float] | None = None,
    ) -> TransformBox:
        """Return the box of the ``occupied`` nodes, a boolean lattice with at least one of them.

        ``slab_bounds`` are the z of the slip planes and ``origin_z`` that of node 0, all in m.
        """
        region, shape = [], []
        for axis, size in enumerate(occupied.shape):
            other_axes = tuple(other for other in range(3) if other != axis)
            filled = np.flatnonzero(occupied.any(axis=other_axes))
            lower = max(int(filled[0]) - MARGIN_CELLS, 0)
            upper = min(int(filled[-1]) + 1 + MARGIN_CELLS, size)
            region.append(slice(lower, upper))
            shape.append(scipy_fft.next_fast_len(upper - lower + MARGIN_CELLS, real=True))
        if slab_bounds is None:
            planes = slice(0, region[2].stop - region[2].start)
            return cls(tuple(region), tuple(shape), region[2], planes, None)

        if origin_z is None:
            raise ValueError("slip planes need the z of lattice node 0")
        n_z = occupied.shape[2]
        twice_lower, period = slab_image_lattice(float(origin_z), spacing, slab_bounds)
        start = -(-twice_lower // 2)
        window = start + np.arange(period)
        reflected = 2 * window > twice_lower + period  # beyond the upper plane
        z_nodes = np.where(reflected, twice_lower + period - window, window)
        if z_nodes.min() < 0 or z_nodes.max() >= n_z:
            raise ValueError("the diffusion lattice does not hold the whole slab")
        parity = np.where(reflected[:, None], AXIAL_PARITY[None, :], 1.0).astype(np.float32)
        return cls(
            (region[0], region[1], slice(0, n_z)),
            (shape[0], shape[1], period),
            z_nodes,
            (np.arange(n_z) - start) % period,
            parity,
        )

    @property
    def slab_copies(self) -> int:
        """Number of times the box holds the flow: twice between slip planes."""
        return 1 if self.parity is None else 2

    def scalar(self, lattice: np.ndarray) -> np.ndarray:
        """Return the nodes of a scalar lattice that the transform reads."""
        return lattice[self.region[0], self.region[1]][:, :, self.z_nodes]

    def vector(self, lattice: np.ndarray) -> np.ndarray:
        """Return the nodes of an axial vector lattice, shape (nx, ny, nz, 3), with the images."""
        values = self.scalar(lattice)
        return values if self.parity is None else values * self.parity

    def crop(self, transformed: Any) -> Any:
        """Return ``transformed`` without the zero padding, on the nodes of :meth:`scalar`."""
        x, y, z = self.region
        n_z = self.shape[2] if self.parity is not None else z.stop - z.start
        return transformed[: x.stop - x.start, : y.stop - y.start, :n_z]

    def on_region(self, values: np.ndarray) -> np.ndarray:
        """Return cropped ``values`` on every node of :attr:`region`, slab images included."""
        return values[:, :, self.planes]


@dataclass(frozen=True)
class FourierArrays:
    """Array functions and single-precision real transforms of one device."""

    xp: ModuleType
    """NumPy or CuPy."""
    rfftn: Callable
    irfftn: Callable
    to_host: Callable[[Any], np.ndarray]

    def forward(self, field: Any, shape: tuple[int, int, int]) -> Any:
        """Return the half spectrum of a vector field, padded with zeros to ``shape``."""
        return self.rfftn(field, s=shape, axes=(0, 1, 2))

    def inverse(self, spectrum: Any, shape: tuple[int, int, int]) -> Any:
        """Return the real field of a half spectrum."""
        return self.irfftn(spectrum, s=shape, axes=(0, 1, 2))

    def wave_numbers(self, shape: tuple[int, int, int], spacing: float) -> tuple[Any, Any, Any]:
        """Return the wave numbers of the half spectrum in rad/m."""
        waves = wave_numbers(shape, spacing)
        return tuple(self.xp.asarray(wave, dtype=self.xp.float32) for wave in waves)

    def mode_weight(self, n_z: int) -> Any:
        """Return how many modes each k_z plane of the half spectrum stands for."""
        weight = self.xp.full(n_z // 2 + 1, 2.0, dtype=self.xp.float32)
        weight[0] = 1.0
        if n_z % 2 == 0:
            weight[-1] = 1.0
        return weight


class LatticeTransform:
    """Device that runs a filter of the lattice, with the host as a fallback for a full GPU.

    Parameters
    ----------
    use_cuda : bool
        Transform on the GPU with CuPy (cuFFT); otherwise with SciPy on the host.
    """

    def __init__(self, use_cuda: bool) -> None:
        self.workers = worker_thread_count()
        self._host = FourierArrays(
            np,
            partial(scipy_fft.rfftn, workers=self.workers),
            partial(scipy_fft.irfftn, workers=self.workers),
            np.asarray,
        )
        self._cuda: FourierArrays | None = None
        self.host_fallbacks = 0
        """Filters run on the host because the GPU had no memory left for them."""
        if use_cuda:
            import cupy
            import cupyx.scipy.fft as cufft

            self._cuda = FourierArrays(cupy, cufft.rfftn, cufft.irfftn, cupy.asnumpy)
            self._memory_errors = (cupy.cuda.memory.OutOfMemoryError, cupy.cuda.cufft.CuFFTError)

    def __str__(self) -> str:
        if self._cuda is not None:
            return "cuFFT on the GPU"
        return f"SciPy FFT on {self.workers} CPU threads"

    def run(self, name: str, lattice_filter: Callable[..., Any], *arguments: Any) -> Any:
        """Return ``lattice_filter(arrays, *arguments)``, with host arrays in and out.

        The particle solver holds most of the GPU, and another job may hold the rest. A filter
        that finds no memory there runs again on the host; ``name`` is its name in the log.
        """
        if self._cuda is None:
            return lattice_filter(self._host, *arguments)
        failure = None
        try:
            return lattice_filter(self._cuda, *arguments)
        except self._memory_errors as error:
            failure = str(error)  # the exception itself would keep the arrays of the filter
        finally:
            self._release_device_memory()
        self.host_fallbacks += 1
        if self.host_fallbacks == 1:
            LOGGER.warning(
                "%s: no GPU memory for the transform (%s); this step, and any later one that "
                "finds none, is transformed on the host",
                name,
                failure,
            )
        return lattice_filter(self._host, *arguments)

    def _release_device_memory(self) -> None:
        """Return the memory to the GPU.

        The box changes size from step to step, and the memory pool of CuPy and its plan cache
        would keep the blocks of every earlier size.
        """
        cupy = self._cuda.xp
        cupy.fft.config.get_plan_cache().clear()
        cupy.get_default_memory_pool().free_all_blocks()
