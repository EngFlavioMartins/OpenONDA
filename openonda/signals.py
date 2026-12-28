"""Sample histories: reading them, and the periods of a sampled signal such as a lift force."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def read_history(path: str | Path, patch: str | None = None) -> np.ndarray:
    """Return a CSV history as a structured array with one row for each time.

    A run that continues from a backup writes some times again; of rows with equal times
    the last one counts. The rows are in the order of their times.

    Parameters
    ----------
    path : str or pathlib.Path
        CSV file with a header row and a ``time`` column in s.
    patch : str, optional
        Patch or part of a patch whose rows to read from a force history that holds several.
    """
    data = np.atleast_1d(
        np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    )
    if patch is not None:
        data = data[data["patch"] == patch]
    _, last = np.unique(data["time"][::-1], return_index=True)
    return data[len(data) - 1 - last]


def upward_crossings(
    time: np.ndarray, signal: np.ndarray, *, start: float | None = None
) -> np.ndarray:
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
    start : float, optional
        Time in s from which the samples count, to leave out a start-up. A crossing between
        the last sample before it and the first one after it still counts.
    """
    time = np.asarray(time, dtype=np.float64)
    signal = np.asarray(signal, dtype=np.float64)
    if start is not None:
        first = int(np.count_nonzero(time < start))
        if first == len(time):
            return np.empty(0)
        level = np.mean(signal[first:])
        time, signal = time[max(first - 1, 0) :], signal[max(first - 1, 0) :]
    else:
        level = np.mean(signal)
    fluctuation = signal - level
    before = np.flatnonzero((fluctuation[:-1] < 0.0) & (fluctuation[1:] >= 0.0))
    step = time[before + 1] - time[before]
    rise = fluctuation[before + 1] - fluctuation[before]
    return time[before] - fluctuation[before] * step / rise


__all__ = ["read_history", "upward_crossings"]
