"""Copies between NumPy arrays and the leading entries of Taichi fields.

On Vulkan and Metal, Taichi caches one device buffer for every distinct shape of an
external array. The particle count changes at every regeneration, so arrays of shape
``(N, ...)`` would fill the device memory over a long run. Every copy therefore goes
through one host array of a fixed chunk shape per field and direction, and the kernel
receives the live count as a scalar.
"""

import numpy as np
import taichi as ti

TRANSFER_CHUNK_SIZE = 65_536
"""Field entries moved by one kernel call."""

_NUMPY_DTYPES = {ti.f32: np.float32, ti.f64: np.float64, ti.i32: np.int32}


@ti.kernel
def _upload_scalars(source: ti.types.ndarray(), field: ti.template(), start: ti.i32, count: ti.i32):
    for i in range(count):
        field[start + i] = source[i]


@ti.kernel
def _upload_vectors(source: ti.types.ndarray(), field: ti.template(), start: ti.i32, count: ti.i32):
    for i in range(count):
        for a in ti.static(range(3)):
            field[start + i][a] = source[i, a]


@ti.kernel
def _upload_matrices(
    source: ti.types.ndarray(), field: ti.template(), start: ti.i32, count: ti.i32
):
    for i in range(count):
        for a in ti.static(range(3)):
            for b in ti.static(range(3)):
                field[start + i][a, b] = source[i, a, b]


@ti.kernel
def _download_scalars(
    field: ti.template(), target: ti.types.ndarray(), start: ti.i32, count: ti.i32
):
    for i in range(count):
        target[i] = field[start + i]


@ti.kernel
def _download_vectors(
    field: ti.template(), target: ti.types.ndarray(), start: ti.i32, count: ti.i32
):
    for i in range(count):
        for a in ti.static(range(3)):
            target[i, a] = field[start + i][a]


@ti.kernel
def _download_matrices(
    field: ti.template(), target: ti.types.ndarray(), start: ti.i32, count: ti.i32
):
    for i in range(count):
        for a in ti.static(range(3)):
            for b in ti.static(range(3)):
                target[i, a, b] = field[start + i][a, b]


_UPLOAD_KERNELS = {(): _upload_scalars, (3,): _upload_vectors, (3, 3): _upload_matrices}
_DOWNLOAD_KERNELS = {(): _download_scalars, (3,): _download_vectors, (3, 3): _download_matrices}


def entry_shape(field: ti.Field) -> tuple[int, ...]:
    """Return the shape of one field entry: ``()``, ``(n,)`` or ``(n, m)``."""
    if isinstance(field, ti.ScalarField):
        return ()
    return (field.n,) if field.m == 1 else (field.n, field.m)


class HostTransfers:
    """Chunked copies between host arrays and Taichi fields, with their staging arrays.

    A field and direction always use the same staging array. Taichi caches the binding
    of an external array to a kernel, and one array shared by several fields can return
    the data of another field.
    """

    def __init__(self, chunk_size: int = TRANSFER_CHUNK_SIZE) -> None:
        self.chunk_size = chunk_size
        self._buffers: dict[tuple[int, str, tuple[int, ...]], np.ndarray] = {}

    def buffer(
        self, field: ti.Field, direction: str, shape: tuple[int, ...] | None = None
    ) -> np.ndarray:
        """Return the staging array of ``field`` for one direction.

        ``shape`` is the shape of one entry, that of the field by default; it differs
        where a kernel moves a quantity derived from the field.
        """
        entry = entry_shape(field) if shape is None else shape
        key = (id(field), direction, entry)
        if key not in self._buffers:
            self._buffers[key] = np.empty(
                (self.chunk_size, *entry), dtype=_NUMPY_DTYPES[field.dtype]
            )
        return self._buffers[key]

    def upload(
        self, values: np.ndarray, field: ti.Field, count: int | None = None, start: int = 0
    ) -> None:
        """Write the first ``count`` rows of ``values`` into ``field`` from entry ``start``.

        Without ``count`` every row is written. The values are cast to the field precision.
        """
        entry = entry_shape(field)
        if values.shape[1:] != entry:
            raise ValueError(f"expected an array of shape {('N', *entry)}, got {values.shape}")
        count = len(values) if count is None else count
        buffer = self.buffer(field, "upload")
        for low in range(0, count, self.chunk_size):
            size = min(self.chunk_size, count - low)
            buffer[:size] = values[low : low + size]
            _UPLOAD_KERNELS[entry](buffer, field, start + low, size)
            ti.sync()

    def download(self, field: ti.Field, count: int) -> np.ndarray:
        """Return a copy of the first ``count`` entries in the field precision."""
        entry = entry_shape(field)
        values = np.empty((count, *entry), dtype=_NUMPY_DTYPES[field.dtype])
        buffer = self.buffer(field, "download")
        for low in range(0, count, self.chunk_size):
            size = min(self.chunk_size, count - low)
            _DOWNLOAD_KERNELS[entry](field, buffer, low, size)
            ti.sync()
            values[low : low + size] = buffer[:size]
        return values
