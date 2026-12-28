"""Wave numbers of a periodic lattice and the projection onto divergence-free fields."""

from __future__ import annotations

import numpy as np
from scipy import fft


def wave_numbers(
    shape: tuple[int, int, int], spacing: float, *, zero_nyquist: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the wave numbers in rad/m of a real FFT, in shapes that broadcast to its result.

    Parameters
    ----------
    shape : tuple[int, int, int]
        Lattice nodes per axis; the last axis holds the half spectrum.
    spacing : float
        Lattice spacing in m.
    zero_nyquist : bool, default=False
        Set the highest wave number of an even axis to zero, as first derivatives need: its sign is
        undefined on a real lattice. Filters and quadratic sums need the value itself.
    """
    axes = [2.0 * np.pi * fft.fftfreq(size, d=spacing) for size in shape[:2]]
    axes.append(2.0 * np.pi * fft.rfftfreq(shape[2], d=spacing))
    if zero_nyquist:
        for size, axis in zip(shape, axes, strict=True):
            if size % 2 == 0:
                axis[size // 2] = 0.0
    return axes[0][:, None, None], axes[1][None, :, None], axes[2][None, None, :]


def projection_padding(
    shape: tuple[int, int, int], *, periodic_z: bool = False
) -> list[tuple[int, int]]:
    """Return the padding that doubles each free-space axis of a periodic projection lattice.

    Outside a compact field the gradient part of its projection decays like a dipole field, r^-3,
    so the periodic images of the doubled box perturb it eight times less than those of the bare
    box. The z axis of a slab lattice is one image period and is not padded.
    """
    padding = [(size // 2, size - size // 2) for size in shape]
    if periodic_z:
        padding[2] = (0, 0)
    return padding


def helmholtz_project(field: np.ndarray, spacing: float) -> np.ndarray:
    """Return the divergence-free part of a periodic vector field, shape (nx, ny, nz, 3).

    A Gaussian convolution commutes with this projection. Pad free-space axes with
    :func:`projection_padding` first.
    """
    shape = field.shape[:3]
    spectrum = [fft.rfftn(field[..., axis], workers=-1) for axis in range(3)]
    waves = wave_numbers(shape, spacing, zero_nyquist=True)
    norm_sq = sum(wave * wave for wave in waves)
    norm_sq[norm_sq == 0.0] = 1.0  # the divergence of these modes is zero
    divergence = sum(wave * component for wave, component in zip(waves, spectrum, strict=True))
    for wave, component in zip(waves, spectrum, strict=True):
        component -= wave * divergence / norm_sq
    return np.stack([fft.irfftn(component, s=shape, workers=-1) for component in spectrum], axis=-1)
