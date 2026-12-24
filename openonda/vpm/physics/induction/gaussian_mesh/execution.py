"""Run an image field on the CPU or the GPU, in smaller FFT blocks when GPU memory is short.

The blocks evaluate the same field. When not even one block fits, the run stops instead of
moving to the CPU, and only a failed allocation is treated this way.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from openonda.core.cleanup import note_cleanup_failure, on_failure

from .runtime import Diagnostics

if TYPE_CHECKING:
    from .blocked_fields import GaussianBlockedCUDAFields
    from .fields import GaussianImageFields
    from .host_fields import GaussianHostImageFields

    ImageFields = GaussianImageFields | GaussianBlockedCUDAFields | GaussianHostImageFields


class PortableGaussianImageFields:
    """Image field that switches to CUDA blocks when the GPU runs out of memory."""

    def __init__(self, *args: Any, execution_backend: str = "cpu", **kwargs: Any) -> None:
        self._implementation: ImageFields | None = None
        self._failed_implementation: ImageFields | None = None
        self._args, self._kwargs = args, kwargs
        self._images: tuple[tuple[int, bool], ...] | None = None
        self.closed = False
        self.subdivision_reason: str | None = None
        self._using_cuda_blocks = False
        self.execution_backend = execution_backend
        self._build_implementation(execution_backend)

    def _construct(self, backend: str) -> "ImageFields":
        """Return a field for ``backend``; release it when its construction fails."""
        field_class: type[Any]
        if backend == "cupy_cuda":
            from .fields import GaussianImageFields

            field_class = GaussianImageFields
        elif backend == "cupy_cuda_blocked":
            from .blocked_fields import GaussianBlockedCUDAFields

            field_class = GaussianBlockedCUDAFields
        else:
            from .host_fields import GaussianHostImageFields

            field_class = GaussianHostImageFields
        implementation = field_class.__new__(field_class)
        with on_failure(
            lambda error: self._release_or_retain(
                implementation, error, "Finite field construction cleanup"
            )
        ):
            implementation.__init__(*self._args, **self._kwargs)
        return implementation

    def _release_or_retain(self, implementation: Any, error: BaseException, label: str) -> None:
        """Close ``implementation``; keep it and chain the failure when closing fails."""
        cleanup_failure = note_cleanup_failure(error, implementation.close, label)
        if cleanup_failure is not None:
            self._failed_implementation = implementation
            raise error from cleanup_failure

    def _build_implementation(self, backend: str) -> None:
        """Build the field, retrying in CUDA blocks after a failed GPU allocation."""
        while True:
            try:
                self._implementation = self._construct(backend)
                return
            except MemoryError as error:
                backend = self._recover_memory(error)
            # The next allocation waits until the exception is gone, because its traceback keeps the
            # arrays of the failed field alive.

    def _recover_memory(self, error: BaseException) -> str:
        """Release the field after a failed allocation and return the backend to try next."""
        if self.execution_backend != "cupy_cuda" or self._failed_implementation is not None:
            raise error
        implementation, self._implementation = self._implementation, None
        if implementation is not None:
            self._release_or_retain(
                implementation, error, "Finite field cleanup after a GPU allocation failure"
            )
        if not self._using_cuda_blocks:
            self._using_cuda_blocks = True
            self.subdivision_reason = str(error)
            return "cupy_cuda_blocked"
        raise MemoryError(
            "The Gaussian slab field does not fit in GPU memory, even in CUDA blocks. Free "
            "the memory other processes hold on the GPU and resume the run, or pass "
            "gaussian_mesh_settings=GaussianSlabSettings(backend='cpu') to evaluate the "
            "slab images on the CPU."
        ) from error

    @property
    def _active(self) -> "ImageFields":
        """Current field."""
        if self._implementation is None:
            raise RuntimeError("Finite Gaussian field has no active implementation")
        return self._implementation

    def __getattr__(self, name: str) -> Any:
        # Delegates the remaining field attributes to the active implementation.
        implementation = self.__dict__.get("_implementation")
        if implementation is None:
            raise AttributeError(name)
        return getattr(implementation, name)

    def prepare(self, images: Sequence[tuple[int, bool]]) -> None:
        """Prepare ``images``, in CUDA blocks when GPU memory is short."""
        self._images = tuple(images)
        while True:
            try:
                self._active.prepare(self._images)
                return
            except MemoryError as error:
                backend = self._recover_memory(error)
            self._build_implementation(backend)

    def evaluate_prepared(self, targets: np.ndarray) -> tuple[Any, Any, Diagnostics]:
        """Evaluate the prepared field at ``targets``, in CUDA blocks when GPU memory is short."""
        while True:
            try:
                velocity, gradient, diagnostics = self._active.evaluate_prepared(targets)
                break
            except MemoryError as error:
                backend = self._recover_memory(error)
            self._build_implementation(backend)
            if self._images is not None:
                self.prepare(self._images)
        diagnostics["execution_backend"] = self.execution_backend
        # Kept for the run report; a field never moves to the CPU.
        diagnostics["memory_fallback"] = None
        diagnostics["memory_subdivision"] = self.subdivision_reason
        return velocity, gradient, diagnostics

    def close(self) -> None:
        """Close the current field; idempotent."""
        if self._failed_implementation is not None:
            raise RuntimeError("Finite Gaussian field cleanup remains uncertain")
        if self.closed:
            return
        if self._implementation is not None:
            self._implementation.close()
            self._implementation = None
        self.closed = True
