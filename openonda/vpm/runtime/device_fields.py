"""Disposable groups of Taichi fields and copies between the leading entries of fields."""

from typing import Any

import taichi as ti

# Taichi fields and data types are dynamic objects of its DSL.
TaichiField = Any
TaichiDataType = Any


class DeviceFields:
    """Fields placed in one Taichi SNode tree, which releases them together.

    Fields made by ``ti.field`` live until Taichi is reset; scratch storage that grows with
    the particle count is placed here instead, so that a replacement frees the old one.
    """

    def __init__(self) -> None:
        # Taichi FieldsBuilder until finalized, then the built SNode tree.
        self.builder: TaichiField = ti.FieldsBuilder()
        self.tree: TaichiField = None

    def _place(self, field: TaichiField, shape: int | tuple[int, ...]) -> TaichiField:
        """Place ``field`` with ``shape`` in the tree and return it."""
        if shape == ():
            self.builder.place(field)
        else:
            dimensions = (shape,) if isinstance(shape, int) else tuple(shape)
            axes = (ti.i, ti.ij, ti.ijk)[len(dimensions) - 1]
            self.builder.dense(axes, dimensions).place(field)
        return field

    def scalar(self, *, dtype: TaichiDataType, shape: int | tuple[int, ...]) -> TaichiField:
        """Add a scalar field."""
        return self._place(ti.field(dtype=dtype), shape)

    def vector(self, n: int, *, dtype: TaichiDataType, shape: int | tuple[int, ...]) -> TaichiField:
        """Add a field of vectors with ``n`` components."""
        return self._place(ti.Vector.field(n, dtype=dtype), shape)

    def matrix(
        self, n: int, m: int, *, dtype: TaichiDataType, shape: int | tuple[int, ...]
    ) -> TaichiField:
        """Add a field of ``n`` by ``m`` matrices."""
        return self._place(ti.Matrix.field(n, m, dtype=dtype), shape)

    def finalize(self) -> None:
        """Allocate the storage of every field added so far; no field can be added after."""
        self.tree = self.builder.finalize()
        self.builder = None

    def destroy(self) -> None:
        """Release the storage."""
        if self.tree is not None:
            self.tree.destroy()
            self.tree = None


@ti.kernel
def copy_entries(source: ti.template(), target: ti.template(), count: ti.i32):
    """Copy the first ``count`` entries of one field into another."""
    for i in range(count):
        target[i] = source[i]


@ti.kernel
def zero_vectors(target: ti.template(), count: ti.i32):
    """Set the first ``count`` vectors of a field to zero."""
    for i in range(count):
        target[i] = ti.Vector([0.0, 0.0, 0.0])
