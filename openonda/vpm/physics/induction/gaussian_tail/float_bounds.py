"""Rounding margins of the truncation bounds.

The bounds are sums, products and quotients of positive float64 numbers. A chain of n
operations has a relative error below 1.2 n u with u = 2**-53; the longest chain, the
exponential series, has fewer than 400, and ``positive_sum`` stays below 4100 u. Multiplying a
bound by ``UPPER_SAFETY`` therefore keeps it above its exact value.

A distance is a difference and loses relative accuracy, so lower bounds of distances subtract
``COORDINATE_SLACK`` times the largest coordinate they come from. Taichi sets results below
2.2e-308 to zero on the host thread; ``UNDERFLOW_ALLOWANCE`` exceeds what that can change for
lengths between 1 nm and 1e6 km.
"""

import math

import numpy as np

UNIT_ROUNDOFF = 2.0**-53
UPPER_SAFETY = 1.0 + 1e-10
COORDINATE_SLACK = 32 * UNIT_ROUNDOFF
UNDERFLOW_ALLOWANCE = 2.0**-700
_SUM_BLOCK = 4096
_EXPONENT_LIMIT = 64.0
_SERIES_TERMS = 128


def upper_bound(value: float | np.ndarray) -> float | np.ndarray:
    """Return a positive bound raised by the rounding margins."""
    return value * UPPER_SAFETY + UNDERFLOW_ALLOWANCE


def positive_sum(values: np.ndarray) -> float:
    """Return the sum of nonnegative numbers with a relative error below 4100 u.

    numpy sums blocks of 4096 in an order of its choice; ``math.fsum`` adds the block sums
    exactly.
    """
    flat = np.asarray(values, dtype=np.float64).ravel()
    blocks = [flat[start : start + _SUM_BLOCK].sum() for start in range(0, len(flat), _SUM_BLOCK)]
    return math.fsum(blocks)


def exponential_upper(squared_lower: np.ndarray) -> np.ndarray:
    """Return an upper bound of exp(-q) from a lower bound of q.

    It is the inverse of the exponential series to 128 terms, with q limited to 64. All
    terms are positive, so the rounding margin applies.
    """
    q = np.minimum(squared_lower, _EXPONENT_LIMIT)
    total = term = np.ones_like(q)
    for index in range(1, _SERIES_TERMS + 1):
        term = term * q / float(index)
        total = total + term
    return 1.0 / total
