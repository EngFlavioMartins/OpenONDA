"""Bounded, single-thread/device/stream CuPy memory pools; lazy dependency.

No process-global allocator or FFT-plan-cache settings are changed. Explicit
PlanNd objects avoid get_fft_plan's possible borrowing from the global cache.
This small adapter supports only dense C-order three-axis FFTs.
CuPy's PlanNd constructor itself may evict its DEFAULT unused memory pool on
an internal cuFFT planning allocation failure; that upstream failure-path
behaviour cannot be disabled through its public plan API. Normal execution,
our allocation failures and teardown never clear an unrelated pool/cache.
CUDA context/JIT driver allocations are outside the private array cap.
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

# CuPy is an optional GPU dependency without type information; its device
# arrays and cuFFT plans are dynamic values.
CuPyArray = Any
CuPyMemoryPool = Any

# Heterogeneous run report of counters, timings, sizes and settings.
Diagnostics = dict[str, Any]


def positive_integer(value: int, name: str) -> int:
    """Return ``value`` as an int, rejecting booleans and non-positive values."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


class CUDAMemoryPool:
    """Own a capped allocation pool without selecting a device or stream."""

    def __init__(self, max_bytes: int):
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
        """Require the pool's device, stream and an open pool before use."""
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
        """Free this pool's blocks after its stream drains; idempotent."""
        if self.closed:
            return
        self.check_context()
        self.stream.synchronize()
        self.closed = True
        # Only unused blocks belonging to THIS memory pool are released. Caller
        # results keep their own MemoryPointers valid after memory-pool teardown.
        self.pool.free_all_blocks()


class FFTPlanPair:
    """Owned FFT directions, simultaneous or streamed, under one work cap."""

    def __init__(
        self,
        memory_pool: "CUDAMemoryPool",
        shape: Sequence[int],
        dtype: np.dtype | str,
        max_plan_bytes: int,
        *,
        single_workspace: bool = False,
    ):
        memory_pool.check_context()
        self.memory_pool = memory_pool
        self.cp = memory_pool.cp
        # cuFFT PlanNd objects, None until the direction is built.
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
        # CuPy exposes PlanNd as its supported returned plan type; invoking
        # its constructor, unlike get_fft_plan, never borrows cached plans.
        from cupy.cuda import cufft

        self.cufft = cufft
        with on_failure(lambda _: self.close()), memory_pool.allocation_scope():
            self._ensure_direction(True)
            if not self.single_workspace:
                self._ensure_direction(False)

    def _check_work(self) -> None:
        self.work_bytes = sum(
            int(plan.work_area.mem.size)
            for plan in (self.forward, self.inverse)
            if plan is not None
        )
        if self.work_bytes > self.max_plan_bytes:
            raise MemoryError("explicit FFT workspaces exceed plan cap")
        self.peak_work_bytes = max(self.peak_work_bytes, self.work_bytes)

    def _ensure_direction(self, forward: bool) -> None:
        if self.closed:
            raise RuntimeError("FFT plans are closed")
        if (self.forward if forward else self.inverse) is not None:
            return
        if self.single_workspace:
            # PlanNd does not expose a public workspace-rebind API. Retire
            # only our opposite plan, after draining our stream, before
            # constructing the replacement under the same private cap.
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
        """Measure one owned direction at a time for low-memory validation.

        Configured plan bytes remain an upper bound. Retired idle workspaces
        are released only from this memory pool; unrelated caches are never
        touched. The inverse plan remains live for the selected execution.
        """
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
        """Retain both already-measured directions after sum-based validation."""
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
        self.memory_pool.check_context()
        if (
            not isinstance(array, self.cp.ndarray)
            or array.shape != shape
            or array.dtype != dtype
            or not array.flags.c_contiguous
            or array.device.id != self.memory_pool.device_id
        ):
            raise ValueError("FFT array shape/dtype/layout/device mismatch")
        # CuFFT R2C/C2R requires complex-element alignment even for REAL
        # pointers. A C-contiguous odd-volume channel slice only guarantees
        # scalar alignment and native cufftExecR2C then returns INVALID_VALUE.
        if require_complex_alignment and array.data.ptr % self.complex_dtype.itemsize:
            raise ValueError(
                "FFT pointer requires complex-element alignment: "
                f"pointer={array.data.ptr}, alignment={self.complex_dtype.itemsize}"
            )

    def _execution_failed(
        self, error: BaseException, *, direction: str, source: CuPyArray, destination: CuPyArray
    ) -> None:
        error.add_note(
            f"Owned CuFFT {direction}: shape={self.shape}, dtype={self.dtype}, "
            f"input_pointer={source.data.ptr}, output_pointer={destination.data.ptr}, "
            f"complex_alignment={self.complex_dtype.itemsize}, "
            f"plan_work_bytes={self.work_bytes}, single_workspace={self.single_workspace}"
        )
        note_cleanup_failure(error, self.close, "FFT cleanup")

    def rfft(self, array: CuPyArray, *, aligned_scratch: CuPyArray | None = None) -> CuPyArray:
        """Transform real data without allocating an implicit alignment copy.

        An odd-volume channel view may be scalar- but not complex-aligned.
        Its caller must supply a distinct, already-budgeted real workspace.
        Copying on the owned stream changes no bits or transform dimensions.
        The field's memory pool lends its inverse grid after the prior crop is done.
        """
        self._array(array, self.shape, self.dtype, require_complex_alignment=False)
        if aligned_scratch is not None:
            self._array(aligned_scratch, self.shape, self.dtype)
            # Both arrays have already passed exact dense C-order validation.
            # Their byte intervals therefore decide overlap exactly. CuPy's
            # general shares_memory enumerates element addresses on the GPU
            # and can allocate multiple full-grid temporaries here.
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
        """Inverse real FFT with the cached plan, into pool memory."""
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
