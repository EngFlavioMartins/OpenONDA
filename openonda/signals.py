"""Periods of a sampled signal, such as the lift on a body that sheds vortices."""

from __future__ import annotations

import numpy as np


def upward_crossings(time: np.ndarray, signal: np.ndarray) -> np.ndarray:
    """Return the times in s at which a signal rises through its mean value.

    A crossing is interpolated linearly between two samples. The periods
    between crossings resolve the frequency of a record of a few periods much
    better than its Fourier transform.

    Parameters
    ----------
    time : numpy.ndarray
        Increasing sample times in s.
    signal : numpy.ndarray
        Value at each time.
    """
    time = np.asarray(time, dtype=np.float64)
    fluctuation = np.asarray(signal, dtype=np.float64) - np.mean(signal)
    before = np.flatnonzero((fluctuation[:-1] < 0.0) & (fluctuation[1:] >= 0.0))
    step = time[before + 1] - time[before]
    rise = fluctuation[before + 1] - fluctuation[before]
    return time[before] - fluctuation[before] * step / rise


__all__ = ["upward_crossings"]
