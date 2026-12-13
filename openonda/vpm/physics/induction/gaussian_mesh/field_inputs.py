"""Validated host inputs and settings shared by the Gaussian image fields."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np

from .coordinates import finite_images, image_tail_edges
from .runtime import positive_integer

_PRECISIONS = (np.dtype("float32"), np.dtype("float64"))


def host_snapshot(values: object, name: str, *, vector: bool = True) -> np.ndarray:
    """Return a bytes-backed float64 copy of finite host values, shape (N, 3) or (N,)."""
    if hasattr(values, "__cuda_array_interface__") or np.iscomplexobj(values):
        raise ValueError(f"{name} requires real host values")
    array = np.array(values, dtype=np.float64, copy=True, order="C")
    if (
        array.ndim != (2 if vector else 1)
        or (vector and array.shape[1:] != (3,))
        or not np.isfinite(array).all()
    ):
        raise ValueError(f"{name} requires finite matching host values")
    # A write-disabled ndarray can be made writable again; a bytes buffer cannot,
    # so cached fields and the correction always see the same sources.
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def check_field_settings(
    *,
    dtype: str,
    correction_dtype: str,
    order: int,
    tau: float,
    spacing: float,
    cutoff: float,
    source_only_primary: bool,
    complete_image_tail: bool,
) -> None:
    """Check the precisions, cardinal order, lengths and image switches of a field."""
    if np.dtype(dtype) not in _PRECISIONS or np.dtype(correction_dtype) not in _PRECISIONS:
        raise ValueError("float32/float64 field and correction precision required")
    if isinstance(order, bool) or order not in (4, 6, 8, 10):
        raise ValueError("even cardinal order4..10 required")
    if not all(math.isfinite(v) and v > 0 for v in (tau, spacing, cutoff)):
        raise ValueError("positive finite tau, spacing and cutoff required")
    if type(source_only_primary) is not bool or type(complete_image_tail) is not bool:
        raise ValueError("source-only primary and image tail completion must be explicit booleans")


@dataclass(frozen=True)
class FieldLimits:
    """Memory caps in bytes and the image and query-point counts of one field."""

    max_scratch_bytes: int
    max_correction_bytes: int
    max_plan_bytes: int
    max_total_bytes: int
    max_images: int
    max_query_points: int

    @classmethod
    def checked(cls, **limits: int) -> FieldLimits:
        """Return the limits after checking that they are positive and consistent."""
        result = cls(**{name: positive_integer(value, name) for name, value in limits.items()})
        if result.max_scratch_bytes + result.max_correction_bytes > result.max_total_bytes:
            raise MemoryError("combined array-pool limits exceed total cap")
        if result.max_plan_bytes >= result.max_scratch_bytes:
            raise ValueError("plan reserve must be smaller than smooth pool")
        if result.max_query_points > 2**30:
            raise ValueError("query count exceeds index range")
        return result

    def assign_to(self, field: object) -> None:
        """Set each limit as an attribute of ``field``."""
        for name, value in asdict(self).items():
            setattr(field, name, value)


def host_sources(
    source_x: object,
    source_gamma: object,
    source_sigma: object,
    *,
    tau: float,
    zmin: float,
    zmax: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return host snapshots of the source positions, strengths and cores.

    Cores must lie in (0, tau] and positions inside the slip slab [zmin, zmax].
    """
    host_x = host_snapshot(source_x, "source")
    host_gamma = host_snapshot(source_gamma, "strength")
    host_sigma = host_snapshot(source_sigma, "core", vector=False)
    if (
        not 1 <= len(host_x) <= np.iinfo(np.int32).max
        or host_gamma.shape != host_x.shape
        or host_sigma.shape != (len(host_x),)
        or np.any(host_sigma <= 0)
        or np.any(host_sigma > tau)
    ):
        raise ValueError("matching nonempty sources and 0<core<=tau required")
    if np.any(host_x[:, 2] < zmin) or np.any(host_x[:, 2] > zmax):
        raise ValueError("physical sources must lie within the slip slab")
    return host_x, host_gamma, host_sigma


def host_targets(targets: object, max_query_points: int) -> np.ndarray:
    """Return a host snapshot of at most ``max_query_points`` target points."""
    query = host_snapshot(targets, "target")
    if len(query) > max_query_points:
        raise ValueError("target count exceeds explicit capacity")
    return query


def image_descriptors(
    images: object,
    field: object,
) -> tuple[tuple, tuple, tuple, dict[bool, tuple[int, int]]]:
    """Return the saved, world and integer image descriptors and the tail edges of ``field``.

    ``field`` supplies the slab, cell count, image cap and the two image switches.
    """
    saved, world, integer = finite_images(
        images,
        field.zmin,
        field.zmax,
        field.cells,
        field.max_images,
        include_primary=field.source_only_primary,
    )
    tail_edges = (
        image_tail_edges(integer, field.cells, include_primary=field.source_only_primary)
        if field.complete_image_tail
        else {}
    )
    return saved, world, integer, tail_edges
