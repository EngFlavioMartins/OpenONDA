"""Precision of the fields that OpenONDA writes to disk.

It does not depend on the precision of the solver: a run may compute in ``f64`` and write
``f32``. ``f64`` and ``f32`` are stored at their own width. ``f16`` rounds to half precision
but stores 32-bit numbers, since ParaView cannot read 16-bit ones; the zeros at the end of each
number compress well. Integers, such as particle and cell numbers, are never rounded.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

WritePrecision = Literal["f16", "f32", "f64"]

DEFAULT_WRITE_PRECISION: WritePrecision = "f32"
"""Precision of the written fields unless a case sets another one."""

_STORAGE_DTYPE: dict[str, np.dtype] = {
    "f16": np.dtype(np.float32),
    "f32": np.dtype(np.float32),
    "f64": np.dtype(np.float64),
}


def validate_write_precision(value: str, *, field_name: str = "write_precision") -> str:
    """Return ``value`` if it names a write precision, and raise ``ValueError`` otherwise."""
    if value not in _STORAGE_DTYPE:
        raise ValueError(f"{field_name} must be one of {', '.join(_STORAGE_DTYPE)}, got {value!r}")
    return value


def cast_for_write(values: ArrayLike, precision: str) -> np.ndarray:
    """Return values as a contiguous array at a write precision.

    Arrays of other types pass unchanged. A value beyond the range of ``f32`` becomes an
    infinity. Half precision is clamped to its finite limits, so that ParaView can still
    scale the colours of a diverging field.
    """
    validate_write_precision(precision)
    array = np.asarray(values)
    if not np.issubdtype(array.dtype, np.floating):
        return np.ascontiguousarray(array)

    if precision == "f16":
        limit = np.finfo(np.float16)
        with np.errstate(over="ignore"):
            half = array.astype(np.float16, order="C")
        single = half.astype(np.float32)
        np.clip(single, float(limit.min), float(limit.max), out=single)
        return single

    target = _STORAGE_DTYPE[precision]
    if array.dtype == target:
        return np.ascontiguousarray(array)
    with np.errstate(over="ignore"):
        return array.astype(target, order="C")
