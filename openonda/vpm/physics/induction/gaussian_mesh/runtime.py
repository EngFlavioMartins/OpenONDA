"""Capped CuPy memory pool and FFT plans of one field, for one thread, device and stream.

CuPy's global allocator and FFT plan cache are left alone: the plans are built directly with
``PlanNd``. When cuFFT runs out of memory while planning, CuPy itself may still empty its
default pool. Memory of the CUDA context and compiler is outside the cap.
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import math
from numbers import Integral
import threading
from typing import Any

import numpy as np

from openonda.core.cleanup import note_cleanup_failure, on_failure
from openonda.core.profiling import Stopwatch

# CuPy has no type information; its arrays, pools and plans are typed as Any.
CuPyArray = Any
CuPyMemoryPool = Any

# Counters, timings, sizes and settings of one evaluation.
Diagnostics = dict[str, Any]


def positive_integer(value: object, name: str, maximum: int | None = None) -> int:
    """Return ``value`` as an int after checking that it is positive and at most ``maximum``."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or value <= 0
        or (maximum is not None and value > maximum)
    ):
        limit = "" if maximum is None else f" no larger than {maximum}"
        raise ValueError(f"{name} must be a positive integer{limit} (got {value!r})")
    return int(value)


class CUDAMemoryPool:
    """Memory pool with a cap in bytes, tied to the device, stream and thread that made it."""

    def __init__(self, max_bytes: int) -> None:
        import cupy as cp

        self.cp = cp
        self.device_id = int(cp.cuda.runtime.getDevice())
        self.stream = cp.cuda.get_current_stream()
        self.thread_id = threading.get_ident()
        self.closed = False
        self.max_bytes = positive_integer(max_bytes, "max_bytes")
        self.pool = cp.cuda.MemoryPool()
        self.pool.set_limit(size=self.max_bytes)

    def check_context(self) -> None:
        """Raise unless the pool is open and its thread, device and stream are current."""
        if self.closed:
            raise RuntimeError("Gaussian mesh memory_pool is closed")
        if threading.get_ident() != self.thread_id:
            raise RuntimeError("Gaussian mesh requires its creating thread")
        if (
            int(self.cp.cuda.runtime.getDevice()) != self.device_id
            or self.cp.cuda.get_current_stream().ptr != self.stream.ptr
        ):
            raise RuntimeError("Gaussian mesh requires its original device and stream")

    @contextmanager
    def allocation_scope(self) -> Iterator[None]:
        """Route CuPy allocations to this pool inside a ``with`` block."""
        self.check_context()
        with self.cp.cuda.using_allocator(self.pool.malloc):
            yield

    def close(self) -> None:
        """Wait for the stream and free the pool's blocks; idempotent."""
        if self.closed:
            return
        self.check_context()
        self.stream.synchronize()
        self.closed = True
        # Free only the unused blocks of this pool. Arrays that a caller still holds keep their
        # memory after the pool is closed.
        self.pool.free_all_blocks()


class FFTPlanPair:
    """Forward and inverse cuFFT plans whose workspaces share one memory cap.

    With ``single_workspace`` only one direction exists at a time.
    """

    def __init__(
        self,
        memory_pool: "CUDAMemoryPool",
        shape: Sequence[int],
        dtype: np.dtype | str,
        max_plan_bytes: int,
        *,
        single_workspace: bool = False,
    ) -> None:
        memory_pool.check_context()
        self.memory_pool = memory_pool
        self.cp = memory_pool.cp
        # cuFFT plans, None until built.
        self.forward: Any = None
        self.inverse: Any = None
        self.closed = False
        self.shape = tuple(positive_integer(n, "FFT dimension") for n in shape)
        if len(self.shape) != 3 or any(n > np.iinfo(np.int32).max for n in self.shape):
            raise ValueError("three bounded FFT dimensions required")
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("float32/float64 FFT required")
        self.complex_dtype = np.dtype("complex64" if self.dtype.itemsize == 4 else "complex128")
        self.spectrum_shape = (*self.shape[:2], self.shape[2] // 2 + 1)
        self.max_plan_bytes = positive_integer(max_plan_bytes, "max_plan_bytes")
        self.work_bytes = 0
        self.single_workspace = bool(single_workspace)
        self._release_idle_workspaces = False
        self.plan_builds = 0
        self.peak_work_bytes = 0
        self.plan_build_seconds = 0.0
        self.alignment_copies = 0
        self.alignment_copy_bytes = 0
        # The PlanNd constructor never takes a plan from CuPy's global cache, whereas
        # get_fft_plan does.
        from cupy.cuda import cufft

        self.cufft = cufft
        with on_failure(lambda _: self.close()), memory_pool.allocation_scope():
            self._ensure_direction(True)
            if not self.single_workspace:
                self._ensure_direction(False)

    def _check_work(self) -> None:
        """Raise MemoryError when the plan workspaces exceed their cap."""
        self.work_bytes = sum(
            int(plan.work_area.mem.size)
            for plan in (self.forward, self.inverse)
            if plan is not None
        )
        if self.work_bytes > self.max_plan_bytes:
            raise MemoryError("explicit FFT workspaces exceed plan cap")
        self.peak_work_bytes = max(self.peak_work_bytes, self.work_bytes)

    def _ensure_direction(self, forward: bool) -> None:
        """Build the plan of one direction, first releasing the other in single-workspace mode."""
        if self.closed:
            raise RuntimeError("FFT plans are closed")
        if (self.forward if forward else self.inverse) is not None:
            return
        if self.single_workspace:
            # A cuFFT plan cannot give its workspace to another plan. Wait for the stream and
            # release the opposite plan, so that both never exist under one cap.
            self.memory_pool.stream.synchronize()
            self.forward = self.inverse = None
            self.work_bytes = 0
            if self._release_idle_workspaces:
                self.memory_pool.pool.free_all_blocks()
        started = Stopwatch()
        try:
            with on_failure(lambda _: self.close()):
                if forward:
                    kind = (
                        self.cufft.CUFFT_R2C if self.dtype.itemsize == 4 else self.cufft.CUFFT_D2Z
                    )
                    self.forward = self.cufft.PlanNd(
                        self.shape,
                        self.shape,
                        1,
                        1,
                        self.spectrum_shape,
                        1,
                        1,
                        kind,
                        1,
                        "C",
                        2,
                        self.spectrum_shape[2],
                    )
                else:
                    kind = (
                        self.cufft.CUFFT_C2R if self.dtype.itemsize == 4 else self.cufft.CUFFT_Z2D
                    )
                    self.inverse = self.cufft.PlanNd(
                        self.shape,
                        self.spectrum_shape,
                        1,
                        1,
                        self.shape,
                        1,
                        1,
                        kind,
                        1,
                        "C",
                        2,
                        self.shape[2],
                    )
                self.plan_builds += 1
                self._check_work()
        finally:
            self.plan_build_seconds += started.seconds

    def measure_directional_work(self) -> tuple[int, int]:
        """Build each direction once and record its workspace; the inverse plan stays."""
        if not self.single_workspace:
            raise ValueError("directional measurement requires a single workspace")
        self._release_idle_workspaces = True
        with self.memory_pool.allocation_scope():
            self._ensure_direction(True)
            forward_bytes = self.work_bytes
            self._ensure_direction(False)
            inverse_bytes = self.work_bytes
        return forward_bytes, inverse_bytes

    def retain_both_directions(self) -> None:
        """Keep both directions from now on; the caller has checked that they fit together."""
        self.single_workspace = False
        with self.memory_pool.allocation_scope():
            self._ensure_direction(True)

    def _array(
        self,
        array: CuPyArray,
        shape: tuple[int, ...],
        dtype: np.dtype,
        *,
        require_complex_alignment: bool = True,
    ) -> None:
        """Check shape, layout, precision and alignment of a transform array."""
        self.memory_pool.check_context()
        if (
            not isinstance(array, self.cp.ndarray)
            or array.shape != shape
            or array.dtype != dtype
            or not array.flags.c_contiguous
            or array.device.id != self.memory_pool.device_id
        ):
            raise ValueError("FFT array shape/dtype/layout/device mismatch")
        # cuFFT needs complex alignment for real arrays too. One channel of a grid with an odd
        # number of cells is only aligned to a real number, and cuFFT then fails.
        if require_complex_alignment and array.data.ptr % self.complex_dtype.itemsize:
            raise ValueError(
                "FFT pointer requires complex-element alignment: "
                f"pointer={array.data.ptr}, alignment={self.complex_dtype.itemsize}"
            )

    def _execution_failed(
        self, error: BaseException, *, direction: str, source: CuPyArray, destination: CuPyArray
    ) -> None:
        """Add the transform's settings to ``error`` and release both plans."""
        error.add_note(
            f"Owned CuFFT {direction}: shape={self.shape}, dtype={self.dtype}, "
            f"input_pointer={source.data.ptr}, output_pointer={destination.data.ptr}, "
            f"complex_alignment={self.complex_dtype.itemsize}, "
            f"plan_work_bytes={self.work_bytes}, single_workspace={self.single_workspace}"
        )
        note_cleanup_failure(error, self.close, "FFT cleanup")

    def rfft(self, array: CuPyArray, *, aligned_scratch: CuPyArray | None = None) -> CuPyArray:
        """Return the forward transform of a real array.

        ``aligned_scratch`` is a second real array of the same shape. It receives a copy when
        ``array`` lacks complex alignment, which happens for a channel of an odd-sized grid.
        """
        self._array(array, self.shape, self.dtype, require_complex_alignment=False)
        if aligned_scratch is not None:
            self._array(aligned_scratch, self.shape, self.dtype)
            # Both arrays are dense, so their address ranges decide whether they overlap. CuPy's
            # shares_memory compares every element on the GPU and allocates several grids for it.
            start, scratch_start = array.data.ptr, aligned_scratch.data.ptr
            if (
                start < scratch_start + aligned_scratch.nbytes
                and scratch_start < start + array.nbytes
            ):
                raise ValueError("FFT alignment scratch must not alias its input")
        with self.memory_pool.allocation_scope():
            if array.data.ptr % self.complex_dtype.itemsize:
                if aligned_scratch is None:
                    raise ValueError(
                        "misaligned real FFT input requires explicit aligned scratch: "
                        f"shape={self.shape}, pointer={array.data.ptr}, "
                        f"alignment={self.complex_dtype.itemsize}"
                    )
                self.cp.copyto(aligned_scratch, array)
                self.alignment_copies += 1
                self.alignment_copy_bytes += array.nbytes
                array = aligned_scratch
            self._ensure_direction(True)
            result = self.cp.empty(self.spectrum_shape, dtype=self.complex_dtype)
            with on_failure(
                lambda error: self._execution_failed(
                    error, direction="R2C", source=array, destination=result
                )
            ):
                self.forward.fft(array, result, self.cufft.CUFFT_FORWARD)
            return result

    def irfft(self, array: CuPyArray, output: CuPyArray) -> CuPyArray:
        """Write the normalized inverse transform of ``array`` into ``output`` and return it."""
        self._array(array, self.spectrum_shape, self.complex_dtype)
        self._array(output, self.shape, self.dtype)
        with self.memory_pool.allocation_scope():
            self._ensure_direction(False)
            with on_failure(
                lambda error: self._execution_failed(
                    error, direction="C2R", source=array, destination=output
                )
            ):
                self.inverse.fft(array, output, self.cufft.CUFFT_INVERSE)
            output /= math.prod(self.shape)
        return output

    def close(self) -> None:
        """Release both cuFFT plans; idempotent."""
        self.closed = True
        if self.forward is None and self.inverse is None:
            return
        self.memory_pool.check_context()
        self.memory_pool.stream.synchronize()
        self.forward = self.inverse = None
        self.work_bytes = 0
