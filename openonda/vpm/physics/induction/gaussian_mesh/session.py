"""Settings and reuse of the slab image field.

A session keeps one image field for the last sources it was given. It chooses the number of
image shells and the correction cutoff so that the bounds on what both leave out meet the
tolerance, and only then computes the field. The error of the lattice and of floating-point
arithmetic is not part of these bounds; it follows from the mesh settings.
"""

from dataclasses import dataclass, field
import math
from threading import current_thread
from types import TracebackType
from typing import TYPE_CHECKING, Any

import numpy as np

from openonda.core.cleanup import FailureCollector, note_cleanup_failure, on_failure
from openonda.core.errors import NonFiniteSolutionError
from openonda.core.profiling import Stopwatch

from ....kernels.registry import kernel_definition
from ..gaussian_tail import prepare_tail_source, query_tail_bound, validate_source_values
from ..gaussian_tail.error_bounds import ImageTailSeparationError, axis_bounds
from ..gaussian_tail.float_bounds import upper_bound
from .error_bounds import finite_image_correction_bound, omitted_distance_lower
from .parameters import GaussianMeshParameters
from .runtime import Diagnostics, positive_integer

if TYPE_CHECKING:
    from ..gaussian_tail.error_bounds import PreparedTailSource
    from .execution import PortableGaussianImageFields
    from .fields import GaussianImageFields
    from .host_fields import GaussianHostImageFields

    SessionField = GaussianHostImageFields | PortableGaussianImageFields | GaussianImageFields

# The kernels with algebraic cores may need a wider correction than the Gaussian one. The
# cutoff grows by this factor up to this limit.
_CUTOFF_GROWTH = 1.25
_MAX_CUTOFF_GROWTH = 8.0


@dataclass(frozen=True, slots=True)
class GaussianSlabSettings:
    """Mesh resolution, device and memory limits of the slab image field.

    The limits decide how many blocks a field is divided into, never its resolution or its
    tolerance.

    Parameters
    ----------
    mesh : GaussianMeshParameters
        Broadening, spacing, correction radius and interpolation order of the
        auxiliary Gaussian mesh.
    tail_error_method : {'gaussian_interval_remainder_v1'}
        Name of the bound on the omitted image rows; one method exists.
    backend : {'auto', 'cpu', 'cupy_cuda'}, default='auto'
        Where the image fields run. ``'auto'`` follows the particles: CUDA
        particles use CuPy on the GPU and stop if it is missing; particles on
        another device use the CPU.
    max_sources, max_query_points : int
        Largest number of source particles and of evaluation points in one
        field, each at most 2**30. The default source limit is above the number of
        particles an 80 GB GPU holds; a run with more particles stops here.
    max_scratch_bytes : int, default=2 GiB
        Memory for the smooth (FFT) field; larger fields are split into blocks.
    max_correction_bytes : int, default=256 MiB
        Memory for the local core correction.
    max_plan_bytes : int, default=128 MiB
        FFT plan reserve, taken from ``max_scratch_bytes``.
    max_total_bytes : int, default=2.25 GiB
        Limit on ``max_scratch_bytes + max_correction_bytes``.
    """

    mesh: GaussianMeshParameters = field(default_factory=GaussianMeshParameters)
    tail_error_method: str = "gaussian_interval_remainder_v1"
    backend: str = "auto"
    max_sources: int = 50_000_000
    max_query_points: int = 50_000_000
    max_scratch_bytes: int = 2 * 1024**3
    max_correction_bytes: int = 256 * 1024**2
    max_plan_bytes: int = 128 * 1024**2
    max_total_bytes: int = 2304 * 1024**2

    def __post_init__(self) -> None:
        """Check the settings and store the limits as ints."""
        if type(self.mesh) is not GaussianMeshParameters:
            raise TypeError("an explicit GaussianMeshParameters value is required")
        if self.tail_error_method != "gaussian_interval_remainder_v1" or self.backend not in {
            "auto",
            "cpu",
            "cupy_cuda",
        }:
            raise ValueError(
                "GaussianSlabSettings needs tail_error_method='gaussian_interval_remainder_v1' "
                "and backend 'auto', 'cpu' or 'cupy_cuda' (got "
                f"{self.tail_error_method!r} and {self.backend!r})"
            )
        for name in (
            "max_sources",
            "max_query_points",
            "max_scratch_bytes",
            "max_correction_bytes",
            "max_plan_bytes",
            "max_total_bytes",
        ):
            maximum = 2**30 if name in ("max_sources", "max_query_points") else None
            object.__setattr__(self, name, positive_integer(getattr(self, name), name, maximum))
        if self.max_plan_bytes >= self.max_scratch_bytes:
            raise ValueError(
                f"max_plan_bytes ({self.max_plan_bytes}) must be smaller than "
                f"max_scratch_bytes ({self.max_scratch_bytes})"
            )
        if self.max_scratch_bytes + self.max_correction_bytes > self.max_total_bytes:
            raise ValueError(
                f"max_scratch_bytes + max_correction_bytes ({self.max_scratch_bytes} + "
                f"{self.max_correction_bytes}) exceeds max_total_bytes ({self.max_total_bytes})"
            )


def _query_snapshot(targets: np.ndarray, maximum: int) -> np.ndarray:
    """Return a read-only copy of finite float32 or float64 targets, shape (M, 3)."""
    raw = np.asarray(targets)
    if (
        raw.dtype.kind != "f"
        or raw.dtype.itemsize not in (4, 8)
        or raw.ndim != 2
        or raw.shape[1:] != (3,)
        or len(raw) > maximum
    ):
        raise ValueError("bounded binary32/binary64 target coordinates (M,3) required")
    # An array over a bytes object stays unchanged when the caller reuses its buffer.
    result = np.frombuffer(np.ascontiguousarray(raw).tobytes(), dtype=raw.dtype).reshape(raw.shape)
    if not np.isfinite(result).all():
        raise ValueError("finite query coordinates required")
    return result


def _source_arrays(snapshot: "PreparedTailSource") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the position, strength and core arrays stored in ``snapshot``."""
    position, strength, radius = (
        np.frombuffer(item.data_bytes, dtype=np.dtype(item.dtype)).reshape(item.shape)
        for item in snapshot.source_data.arrays
    )
    return position, strength, radius


class _FieldConstructionError(RuntimeError):
    """A field failed to build; carries the original error and the result of its release."""

    def __init__(
        self, failure: BaseException, field: object, cleanup_failure: BaseException | None = None
    ) -> None:
        super().__init__(str(failure))
        self.failure, self.field, self.cleanup_failure = failure, field, cleanup_failure


def _new_field(
    *args: Any, execution_backend: str = "cupy_cuda", portable: bool = False, **kwargs: Any
) -> "SessionField":
    """Build an image field; raise ``_FieldConstructionError`` when that fails.

    A ``portable`` field divides itself into blocks when GPU memory is short.
    """
    # CuPy is imported only with the class that needs it. The field exists before its
    # construction starts, so a failed construction can release what it allocated.
    field_class: type[Any]
    if portable:
        from .execution import PortableGaussianImageFields

        field_class = PortableGaussianImageFields
        kwargs["execution_backend"] = execution_backend
    elif execution_backend == "cpu":
        from .host_fields import GaussianHostImageFields

        field_class = GaussianHostImageFields
    else:
        from .fields import GaussianImageFields

        field_class = GaussianImageFields
    field = field_class.__new__(field_class)

    def release(failure: BaseException) -> None:
        cleanup_failure = FailureCollector().run(field.close)
        raise _FieldConstructionError(failure, field, cleanup_failure) from failure

    with on_failure(release):
        field.__init__(*args, **kwargs)
    return field


class GaussianSlabFieldSession:
    """One slab image field, reused while the sources stay the same.

    The particles are compared by value with those of the stored field. Other particles, a
    change between images only and particles plus images, or targets outside its lattice
    window release the field before a new one is built. A failed evaluation also releases
    it. A session belongs to the thread that made it.
    """

    def __init__(
        self,
        *,
        z_min: float,
        z_max: float,
        tail_tolerance: float,
        max_shells: int,
        velocity_scale: float = 1.0,
        gradient_scale: float = 1.0,
        dtype: str = "float32",
        settings: "GaussianSlabSettings | None" = None,
        execution_backend: str,
        kernel: str = "gaussian",
    ) -> None:
        if (
            not all(
                math.isfinite(value)
                for value in (z_min, z_max, tail_tolerance, velocity_scale, gradient_scale)
            )
            or z_max <= z_min
            or not 0 < tail_tolerance < 1
            or velocity_scale <= 0
            or gradient_scale <= 0
        ):
            raise ValueError("finite ordered slab, positive scales and tail tolerance required")
        self.max_shells = positive_integer(max_shells, "max_shells", 1024)
        if self.max_shells < 3 or dtype not in ("float32", "float64"):
            raise ValueError("at least three shells and float32/float64 outputs required")
        if settings is not None and type(settings) is not GaussianSlabSettings:
            raise TypeError("GaussianSlabSettings required")
        self.settings = GaussianSlabSettings() if settings is None else settings
        self.execution_backend = execution_backend
        if self.execution_backend not in {"cpu", "cupy_cuda"}:
            raise ValueError("finite field execution requires cpu or cupy_cuda")
        if self.settings.backend != "auto" and self.execution_backend != self.settings.backend:
            raise ValueError("explicit Gaussian execution backend differs from settings")
        self.z_min, self.z_max = float(z_min), float(z_max)
        self.tolerance = float(tail_tolerance)
        self.velocity_scale, self.gradient_scale = float(velocity_scale), float(gradient_scale)
        self.dtype = dtype
        # The mesh carries the Gaussian partner of the kernel. Sources come with their actual
        # cores and are evaluated with the partner widths.
        definition = kernel_definition(kernel)
        self.kernel, self._split = definition.name, definition.slab_split
        if self.settings.mesh.broadening_ratio < self._split.partner_ratio:
            raise ValueError(
                f"broadening_ratio must cover the {self.kernel} Gaussian partner width "
                f"({self._split.partner_ratio:.6g} cores)"
            )
        self._snapshot: PreparedTailSource | None = None
        self._field: SessionField | None = None
        self._role: bool | None = None
        self._bounds: tuple[np.ndarray, np.ndarray] | None = None
        self._shells: int | None = None
        self._cutoff: float | None = None
        self._cutoff_growth = 1.0
        self._failed_field: object = None
        self._cleanup_uncertain = False
        self.closed = False
        self._thread = current_thread()
        self._configuration = self._configuration_key()

    def _configuration_key(self) -> tuple:
        """Return every setting that changes the field."""
        return (
            self.z_min,
            self.z_max,
            self.tolerance,
            self.max_shells,
            self.velocity_scale,
            self.gradient_scale,
            self.dtype,
            self.settings,
            self.execution_backend,
            self.kernel,
        )

    def _check_thread(self) -> None:
        """Raise when called from a thread other than the one that made the session."""
        if current_thread() is not self._thread:
            raise RuntimeError("Gaussian slab field session belongs to another thread")

    @property
    def cleanup_uncertain(self) -> bool:
        """Whether a failed release may have left device memory in use."""
        return self._cleanup_uncertain

    def _close_field(self) -> None:
        """Release the stored field."""
        field, self._field = self._field, None
        self._role = self._bounds = None
        self._shells = self._cutoff = None
        if field is not None:
            with on_failure(lambda _: self._mark_cleanup_uncertain(field)):
                field.close()

    def _mark_cleanup_uncertain(self, field: object = None) -> None:
        """Refuse new fields after a failed release; keep the failed field for diagnosis."""
        if field is not None:
            self._failed_field = field
        self._cleanup_uncertain = True
        self.closed = True

    def _uncertain_unless_wrapped(self, error: BaseException) -> None:
        """Refuse new fields when construction failed without releasing its memory."""
        if not isinstance(error, _FieldConstructionError):
            self._mark_cleanup_uncertain()

    def _source(
        self, position: np.ndarray, strength: np.ndarray, radius: np.ndarray
    ) -> tuple["PreparedTailSource", bool]:
        """Return the snapshot of these sources and whether it is the stored one."""
        if self._snapshot is not None:
            try:
                validate_source_values(
                    self._snapshot, position, strength, radius, z_min=self.z_min, z_max=self.z_max
                )
            except ValueError:
                # Another particle count fails the shape check before the values are compared. The
                # new snapshot below checks every source.
                pass
            else:
                return self._snapshot, True
        self._close_field()
        self._snapshot = None
        snapshot = prepare_tail_source(
            position,
            strength,
            radius,
            z_min=self.z_min,
            z_max=self.z_max,
            max_sources=self.settings.max_sources,
        )
        self._snapshot = snapshot
        return snapshot, False

    def evaluate(
        self,
        position: np.ndarray,
        strength: np.ndarray,
        radius: np.ndarray,
        targets: np.ndarray,
        *,
        source_only: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, Diagnostics]:
        """Return velocity, gradient and a report of the images at ``targets``.

        With ``source_only`` the field also holds the particles themselves. The number of
        shells and the cutoff are raised until the bounds on the omitted rows and the omitted
        correction meet the tolerance; no field is computed before that.
        """
        self._check_thread()
        if self.closed:
            raise RuntimeError("Gaussian slab field session is closed")
        if self._configuration_key() != self._configuration:
            self._close_field()
            raise RuntimeError("Gaussian slab controls changed; construct a new session")
        if type(source_only) is not bool:
            raise TypeError("source-only role must be explicit boolean")
        started = Stopwatch()
        query = _query_snapshot(targets, self.settings.max_query_points)
        ratio = self._split.partner_ratio
        partner = radius if ratio == 1.0 else np.asarray(radius, dtype=np.float64) * ratio
        snapshot, source_hit = self._source(position, strength, partner)
        source_finished = started.seconds
        if not snapshot.source_count or not len(query):
            self._close_field()
            return (
                np.zeros((len(query), 3), dtype=self.dtype),
                np.zeros((len(query), 3, 3), dtype=self.dtype),
                {"empty_field": True, "source_snapshot_hit": source_hit},
            )
        source = _source_arrays(snapshot)
        lower, upper = axis_bounds(query)
        # Take the fewest shells whose bounds meet the tolerance, up to ``max_shells``.
        shells = min(3, self.max_shells - 1)
        if self._field is not None and self._role == source_only and self._shells is not None:
            shells = max(shells, self._shells)
        envelope = self._split.defect_envelope
        cutoff_growth = 1.0
        if self._field is not None and self._role == source_only:
            cutoff_growth = self._cutoff_growth
        while True:
            grow_cutoff = False
            images = tuple(
                (k, odd)
                for k in range(-shells, shells + 1)
                for odd in (False, True)
                if source_only or (k, odd) != (0, False)
            )
            try:
                # The broadening ratio refers to the actual cores, not to the partner widths.
                resolved = self.settings.mesh.resolve(
                    source[2] if ratio == 1.0 else source[2] / ratio
                )
                cutoff = resolved.correction_cutoff * cutoff_growth
                # The closed-form rows are smooth on the lattice only when they start a few
                # broadened cores beyond the stencils.
                separation = 3.0 * resolved.tau + resolved.order * resolved.spacing
                tail = query_tail_bound(
                    snapshot,
                    lower,
                    upper,
                    shells=shells,
                    minimum_separation=separation,
                    kernel_defect=envelope,
                )
                omitted_radius = omitted_distance_lower(
                    snapshot, lower, upper, cutoff=cutoff, images=images
                )
                correction = finite_image_correction_bound(
                    snapshot,
                    lower,
                    upper,
                    images=images,
                    tau=resolved.tau,
                    omitted_distance_lower=omitted_radius,
                    max_images=len(images),
                    kernel_defect=envelope,
                )
                velocity_error = float(upper_bound(tail.velocity_upper + correction.velocity_upper))
                gradient_error = float(upper_bound(tail.gradient_upper + correction.gradient_upper))
                # One unit in the last place lower, because the product above is rounded.
                velocity_limit = math.nextafter(self.tolerance * self.velocity_scale, 0.0)
                gradient_limit = math.nextafter(self.tolerance * self.gradient_scale, 0.0)
                if velocity_error <= velocity_limit and gradient_error <= gradient_limit:
                    break
                # A wider correction removes the near part of an algebraic core defect, which more
                # shells cannot. A Gaussian kernel never needs it.
                correction_share = max(
                    correction.velocity_upper / velocity_limit,
                    correction.gradient_upper / gradient_limit,
                )
                tail_share = max(
                    tail.velocity_upper / velocity_limit, tail.gradient_upper / gradient_limit
                )
                grow_cutoff = (
                    envelope is not None
                    and cutoff_growth < _MAX_CUTOFF_GROWTH
                    and correction_share >= tail_share
                )
                if not grow_cutoff and shells == self.max_shells - 1:
                    self._close_field()
                    raise RuntimeError(
                        "Gaussian slab truncation exceeds unchanged velocity/gradient budget: "
                        f"u={velocity_error}, J={gradient_error}, shells={shells}, "
                        f"correction cutoff={cutoff:.6g} m"
                    )
            except ImageTailSeparationError:
                if shells == self.max_shells - 1:
                    self._close_field()
                    raise
            if grow_cutoff:
                cutoff_growth *= _CUTOFF_GROWTH
            else:
                shells = min(2 * shells + 1, self.max_shells - 1)
        error_bound_finished = started.seconds
        field_reused = False
        field_close_seconds = field_build_seconds = field_prepare_seconds = 0.0
        field_rebuild_reason = None
        with on_failure(
            lambda failure: note_cleanup_failure(
                failure, self._close_field, "Gaussian field cleanup"
            )
        ):
            if self._field is None:
                field_rebuild_reason = "absent" if source_hit else "initial_or_changed_source"
            elif self._role != source_only:
                field_rebuild_reason = "role_changed"
            elif self._shells != shells:
                field_rebuild_reason = "image_shells_changed"
            elif self._cutoff != cutoff:
                field_rebuild_reason = "correction_cutoff_changed"
            elif not self._field.can_evaluate_targets(query):
                field_rebuild_reason = "outside_logical_stencil_domain"
            else:
                field_reused = True
            if not field_reused:
                phase_started = Stopwatch()
                self._close_field()
                field_close_seconds = phase_started.seconds
                try:
                    with on_failure(self._uncertain_unless_wrapped):
                        phase_started = Stopwatch()
                        self._field = _new_field(
                            *source,
                            query,
                            zmin=self.z_min,
                            zmax=self.z_max,
                            execution_backend=self.execution_backend,
                            portable=self.settings.backend == "auto",
                            tau=resolved.tau,
                            spacing=resolved.spacing,
                            cutoff=cutoff,
                            order=resolved.order,
                            dtype=self.dtype,
                            correction_dtype=self.dtype,
                            source_only_primary=source_only,
                            complete_image_tail=True,
                            max_images=len(images),
                            max_query_points=self.settings.max_query_points,
                            max_scratch_bytes=self.settings.max_scratch_bytes,
                            max_correction_bytes=self.settings.max_correction_bytes,
                            max_plan_bytes=self.settings.max_plan_bytes,
                            max_total_bytes=self.settings.max_total_bytes,
                            kernel=self.kernel,
                        )
                        field_build_seconds = phase_started.seconds
                except _FieldConstructionError as outcome:
                    if outcome.cleanup_failure is not None:
                        self._mark_cleanup_uncertain(outcome.field)
                        outcome.failure.add_note(
                            f"Gaussian field cleanup failed: {outcome.cleanup_failure!r}"
                        )
                    # Raise the original numerical error, not the wrapper, whose cause would point
                    # back to it, and not a later error of the release.
                    raise outcome.failure from outcome.failure.__cause__
                phase_started = Stopwatch()
                self._field.prepare(images)
                self._shells, self._cutoff = shells, cutoff
                self._cutoff_growth = cutoff_growth
                field_prepare_seconds = phase_started.seconds
                # The lattice window decides whether the field can be reused. The box of the first
                # targets is stored for the report only.
                self._role, self._bounds = source_only, (lower.copy(), upper.copy())
            field = self._field
            if field is None:
                raise RuntimeError("Gaussian slab field was not built")
            velocity, gradient, finite = field.evaluate_prepared(query)
            # Copy through the host; Taichi and CuPy share no documented pointer interface.
            velocity = field.cp.asnumpy(velocity)
            gradient = field.cp.asnumpy(gradient)
            if not np.isfinite(velocity).all() or not np.isfinite(gradient).all():
                raise NonFiniteSolutionError("nonfinite complete Gaussian slab query")
        return (
            velocity,
            gradient,
            {
                "source_sha256": snapshot.source_sha256,
                "source_snapshot_hit": source_hit,
                "field_reused": field_reused,
                "source_only_primary": source_only,
                "field_rebuild_reason": field_rebuild_reason,
                "query_count": len(query),
                "query_lower": lower.tolist(),
                "query_upper": upper.tolist(),
                "source_snapshot_seconds": source_finished,
                "tail_bound_seconds": error_bound_finished - source_finished,
                "field_close_seconds": field_close_seconds,
                "field_build_seconds": field_build_seconds,
                "field_prepare_seconds": field_prepare_seconds,
                "finite_images": len(images),
                "shell": shells,
                "velocity_tail_bound": tail.velocity_upper,
                "gradient_tail_bound": tail.gradient_upper,
                "velocity_correction_bound": correction.velocity_upper,
                "gradient_correction_bound": correction.gradient_upper,
                "omitted_distance_lower": omitted_radius,
                "correction_cutoff": cutoff,
                "kernel": self.kernel,
                "finite_evaluation": finite,
                "seconds": started.seconds,
                "error_bound_scope": "mathematical truncation only; not finite-grid/GPU error",
            },
        )

    def close(self) -> None:
        """Release the stored field and sources; idempotent."""
        self._check_thread()
        if self.cleanup_uncertain:
            raise RuntimeError(
                "Gaussian slab GPU cleanup remains uncertain; do not reset its runtime"
            )
        if not self.closed:
            self._close_field()
            self._snapshot = None
            self.closed = True

    def __enter__(self) -> "GaussianSlabFieldSession":
        """Return the open session."""
        if self.closed:
            raise RuntimeError("Gaussian slab field session is closed")
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        failure: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        """Close the session."""
        if failure is None:
            self.close()
        else:
            note_cleanup_failure(failure, self.close, "Gaussian session cleanup")
