"""Averages and error norms for comparisons of solver results with references."""

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import trapezoid


def time_mean(times: ArrayLike, values: ArrayLike, start: float, end: float) -> np.ndarray:
    """Return the trapezoidal time mean of a history over a window.

    Parameters
    ----------
    times : array-like, shape (N,)
        Strictly increasing times in s.
    values : array-like, shape (N, ...)
        Scalar, vector or field value at each time.
    start, end : float
        Window in s. The history must cover it; the values at its ends are interpolated.

    Returns
    -------
    numpy.ndarray
        Mean value, with the shape of one record.

    Raises
    ------
    ValueError
        If the history is not finite, not increasing, or does not cover the window.
    """
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    if (
        times.ndim != 1
        or len(times) < 2
        or values.ndim < 1
        or values.shape[0] != len(times)
        or not np.isfinite(times).all()
        or not np.isfinite(values).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("time mean requires finite values at strictly increasing times")
    if not np.isfinite([start, end]).all() or end <= start:
        raise ValueError("time mean requires a finite window with end > start")
    if times[0] > start or times[-1] < end:
        raise ValueError("history does not cover the averaging window")
    clock = np.r_[start, times[(times > start) & (times < end)], end]
    columns = values.reshape(len(times), -1).T
    sampled = np.column_stack([np.interp(clock, times, column) for column in columns])
    return (trapezoid(sampled, clock, axis=0) / (end - start)).reshape(values.shape[1:])


def profile_error(actual: ArrayLike, reference: ArrayLike, floor: float) -> float:
    """Return the relative root-mean-square error of a profile.

    Parameters
    ----------
    actual, reference : array-like
        Values at the same points. Points where either is NaN are left out.
    floor : float
        Smallest reference magnitude to divide by, in the unit of the profile.

    Returns
    -------
    float
        Error over the compared points; NaN if there are none.
    """
    actual, reference = np.asarray(actual, float), np.asarray(reference, float)
    if actual.shape != reference.shape or not np.isfinite(floor) or floor <= 0:
        raise ValueError("profile comparison requires equal shapes and a positive floor")
    valid = np.isfinite(actual) & np.isfinite(reference)
    if not np.any(valid):
        return float("nan")
    scale = np.maximum(np.abs(reference[valid]), floor)
    return float(np.sqrt(np.mean(((actual[valid] - reference[valid]) / scale) ** 2)))
