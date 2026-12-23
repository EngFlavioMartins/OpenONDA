"""Lossless encoding that lets the fields of a restart file compress well.

Deflate finds almost nothing in raw ``float64`` values, whose mantissa bytes
look like noise. The bytes of an array are therefore stored plane by plane,
which puts the exponents next to each other, and an earlier time level is
stored as its bit difference to the current one, which is mostly zeros. Both
steps invert exactly.
"""

from __future__ import annotations

from collections.abc import Mapping
import json

import numpy as np

# Time levels stored as the bit difference to another field.
_REFERENCE_FIELD = {
    "velocity_old": "velocity",
    "velocity_older": "velocity",
    "volumetric_face_flux_old": "volumetric_face_flux",
    "volumetric_face_flux_older": "volumetric_face_flux",
}
# Smaller arrays, in bytes, are stored as they are.
_PLANE_THRESHOLD = 4096


def _contiguous(values: np.ndarray) -> np.ndarray:
    """Return a contiguous array; a scalar keeps its empty shape."""
    array = np.asarray(values)
    return array if array.ndim == 0 else np.ascontiguousarray(array)


def _bits(values: np.ndarray) -> np.ndarray:
    """View ``float64`` values as unsigned integers."""
    return _contiguous(values).view(np.uint64)


def encode_state(arrays: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return the stored form of named arrays.

    The entry ``storage_layout`` of the result holds the data type and shape
    of the arrays that are stored as byte planes.
    """
    encoded: dict[str, np.ndarray] = {}
    layout: dict[str, list] = {}
    for name, value in arrays.items():
        array = _contiguous(value)
        if name in _REFERENCE_FIELD:
            array = _bits(array) ^ _bits(arrays[_REFERENCE_FIELD[name]])
        if array.ndim and array.nbytes >= _PLANE_THRESHOLD:
            layout[name] = [str(array.dtype), list(array.shape)]
            array = array.view(np.uint8).reshape(-1, array.dtype.itemsize).T.copy()
        encoded[name] = array
    encoded["storage_layout"] = np.asarray(json.dumps(layout, sort_keys=True))
    return encoded


def decode_state(stored: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return the arrays that :func:`encode_state` stored."""
    decoded = {name: value for name, value in stored.items() if name != "storage_layout"}
    for name, (dtype, shape) in json.loads(str(stored["storage_layout"])).items():
        decoded[name] = np.ascontiguousarray(decoded[name].T).view(dtype).reshape(shape)
    for name, reference in _REFERENCE_FIELD.items():
        if name in decoded:
            values = decoded[name].view(np.uint64) ^ _bits(decoded[reference])
            decoded[name] = values.view(decoded[reference].dtype)
    return decoded
