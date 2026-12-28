"""Evaluation of the slab image field in blocks, for fields larger than the GPU memory."""

from collections.abc import Sequence
from dataclasses import asdict
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import psutil

from openonda.core.cleanup import FailureCollector, on_failure
from openonda.core.errors import NonFiniteSolutionError
from openonda.core.profiling import Stopwatch

from .coordinates import finite_images, slab_coordinates
from .field_inputs import FieldLimits, check_field_settings, host_sources, host_targets
from .runtime import Diagnostics

if TYPE_CHECKING:
    from .fields import GaussianImageFields


class GaussianBlockedCUDAFields:
    """Slab image field evaluated as a sum of smaller CUDA fields, one at a time.

    Each block pair is a complete field with its own core correction. Blocks of sources add
    up; blocks of targets fill separate rows. All blocks use one lattice origin, so the
    interpolation weights are those of the undivided field.
    """

    execution_backend = "cupy_cuda"

    def __init__(
        self,
        source_x: np.ndarray,
        source_gamma: np.ndarray,
        source_sigma: np.ndarray,
        initial_targets: np.ndarray,
        *,
        zmin: float,
        zmax: float,
        tau: float,
        spacing: float,
        cutoff: float,
        order: int = 10,
        dtype: str = "float32",
        correction_dtype: str = "float32",
        max_scratch_bytes: int = 2 * 1024**3,
        max_correction_bytes: int = 256 * 1024**2,
        max_plan_bytes: int = 128 * 1024**2,
        max_total_bytes: int = 2304 * 1024**2,
        max_images: int = 513,
        max_query_points: int = 1_000_000,
        source_only_primary: bool = False,
        complete_image_tail: bool = False,
        profile: bool = False,
        kernel: str = "gaussian",
    ) -> None:
        self.closed = False
        self._thread = threading.get_ident()
        self._leaf: GaussianImageFields | None = None
        self._failed_field: GaussianImageFields | None = None
        self._prepared_images: tuple[tuple[int, bool], ...] | None = None
        self._prepared_world_images: tuple[tuple[float, bool], ...] | None = None
        self._integer_images: tuple[tuple[int, bool], ...] | None = None
        self._cached_query: np.ndarray | None = None
        self._cached_values: np.ndarray | None = None
        self._cached_report: Diagnostics | None = None
        self.cp = SimpleNamespace(asnumpy=np.asarray)
        check_field_settings(
            dtype=dtype,
            correction_dtype=correction_dtype,
            order=order,
            tau=tau,
            spacing=spacing,
            cutoff=cutoff,
            source_only_primary=source_only_primary,
            complete_image_tail=complete_image_tail,
        )
        self.dtype = np.dtype(dtype)
        self.correction_dtype = np.dtype(correction_dtype)
        self.order, self.zmin, self.zmax = int(order), float(zmin), float(zmax)
        self.tau, self.spacing, self.cutoff = float(tau), float(spacing), float(cutoff)
        self.source_only_primary, self.profile = source_only_primary, bool(profile)
        limits = FieldLimits.checked(
            max_scratch_bytes=max_scratch_bytes,
            max_correction_bytes=max_correction_bytes,
            max_plan_bytes=max_plan_bytes,
            max_total_bytes=max_total_bytes,
            max_images=max_images,
            max_query_points=max_query_points,
        )
        limits.assign_to(self)
        self.host_x, self.host_gamma, self._host_sigma = host_sources(
            source_x, source_gamma, source_sigma, tau=self.tau, zmin=zmin, zmax=zmax
        )
        self.host_targets = self._query(initial_targets)
        if not len(self.host_targets):
            raise ValueError("nonempty initial target envelope required")
        self._lattice_x, self.steps, self.cells = slab_coordinates(
            self.host_x, self.zmin, self.zmax, self.spacing
        )
        # Settings shared by every block.
        self._options: dict[str, Any] = {
            "zmin": self.zmin,
            "zmax": self.zmax,
            "tau": self.tau,
            "spacing": self.spacing,
            "cutoff": self.cutoff,
            "order": self.order,
            "dtype": self.dtype.name,
            "correction_dtype": self.correction_dtype.name,
            "source_only_primary": self.source_only_primary,
            "complete_image_tail": complete_image_tail,
            "profile": self.profile,
            "kernel": kernel,
        }
        self._options.update(asdict(limits))
        self.snapshot_bytes = sum(
            a.nbytes
            for a in (
                self.host_x,
                self.host_gamma,
                self._host_sigma,
                self.host_targets,
                self._lattice_x,
            )
        )

    def _check_context(self) -> None:
        """Raise when the field is unusable or belongs to another thread."""
        if self._failed_field is not None:
            raise RuntimeError("Blocked Gaussian CUDA cleanup remains uncertain")
        if self.closed:
            raise RuntimeError("Blocked Gaussian CUDA solver is closed")
        if threading.get_ident() != self._thread:
            raise RuntimeError("Blocked Gaussian CUDA solver belongs to another thread")

    def _query(self, values: np.ndarray) -> np.ndarray:
        """Return a read-only copy of the targets."""
        return host_targets(values, self.max_query_points)

    def can_evaluate_targets(self, targets: np.ndarray) -> bool:
        """Return whether the prepared field covers ``targets``; new blocks cover every point."""
        self._check_context()
        if self._prepared_images is None:
            raise RuntimeError("no successfully prepared finite image field")
        query = self._query(targets)
        slab_coordinates(query, self.zmin, self.zmax, self.spacing)
        return True

    def prepare(self, images: Sequence[tuple[int, bool]]) -> Diagnostics:
        """Check and store the image rows to sum."""
        self._check_context()
        self._prepared_images = self._prepared_world_images = self._integer_images = None
        self._cached_query = self._cached_values = self._cached_report = None
        saved, world, integer = finite_images(
            images,
            self.zmin,
            self.zmax,
            self.cells,
            self.max_images,
            include_primary=self.source_only_primary,
        )
        self._prepared_images, self._prepared_world_images, self._integer_images = (
            saved,
            world,
            integer,
        )
        return {
            "backend": "cupy_cuda",
            "execution_plan": "blocked_linear_convolution",
            "finite_image_count": len(saved),
        }

    def _retire_leaf(self) -> None:
        """Release the current block; a failure makes the field unusable."""
        leaf, self._leaf = self._leaf, None
        if leaf is None:
            return
        failure = FailureCollector().run(leaf.close)
        if failure is not None:
            self._failed_field = leaf
            raise RuntimeError("Blocked Gaussian CUDA leaf cleanup remains uncertain") from failure

    def _forget_prepared_images(self, _error: BaseException | None = None) -> None:
        """Forget the prepared images after a failed evaluation."""
        self._prepared_images = self._prepared_world_images = self._integer_images = None

    @staticmethod
    def _split(
        source: np.ndarray, target: np.ndarray, source_points: np.ndarray, target_points: np.ndarray
    ) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
        """Halve a block pair along the longest axis of its more extended side."""
        sx, tq = source_points[source], target_points[target]
        se = np.ptp(sx, axis=0) if len(source) > 1 else np.full(3, -1.0)
        te = np.ptp(tq, axis=0) if len(target) > 1 else np.full(3, -1.0)
        split_source = len(source) > 1 and (
            len(target) == 1
            or se.max() > te.max()
            or (se.max() == te.max() and len(source) >= len(target))
        )
        ids, points = (source, sx) if split_source else (target, tq)
        if len(ids) < 2:
            raise MemoryError("CUDA cannot hold one unchanged cardinal source/query block")
        ordered = ids[np.argsort(points[:, int(np.argmax(np.ptp(points, axis=0)))], kind="stable")]
        left, right = ordered[: len(ids) // 2], ordered[len(ids) // 2 :]
        return (
            ((left, target), (right, target)) if split_source else ((source, left), (source, right))
        )

    def _evaluate_leaf(
        self, source: np.ndarray, target: np.ndarray, query: np.ndarray, origin: np.ndarray
    ) -> tuple[np.ndarray, Diagnostics]:
        """Return velocity and gradient, shape (M, 12), and the report of one block pair."""
        from .fields import GaussianImageFields

        if self._prepared_images is None:
            raise RuntimeError("no successfully prepared finite image field")
        leaf = GaussianImageFields.__new__(GaussianImageFields)
        self._leaf = leaf
        try:
            GaussianImageFields.__init__(
                leaf,
                self.host_x[source],
                self.host_gamma[source],
                self._host_sigma[source],
                query[target],
                **self._options,
                _lattice_origin=origin,
            )
            prepared = leaf.prepare(self._prepared_images)
            if leaf._prepared_world_images != self._prepared_world_images:
                raise RuntimeError("CUDA block image descriptors differ from the complete request")
            u, j, queried = leaf.evaluate_prepared(query[target])
            report = {**prepared, **queried}
            for key in (
                "inverse_transforms",
                "kernel_forward_transforms",
                "radial_kernel_launches",
            ):
                report[key] = int(prepared.get(key, 0)) + int(queried.get(key, 0))
            correction = queried.get("correction", {})
            report["correction_pairs"] = int(
                correction.get("accepted_pairs", queried.get("correction_pairs", 0))
            )
            report["correction_candidates"] = int(
                correction.get("candidate_pairs", queried.get("correction_candidates", 0))
            )
            report["pool_reserved_bytes"] = max(
                int(prepared.get("pool_reserved_bytes", 0)),
                int(queried.get("smooth_pool_reserved_bytes", 0)),
            )
            report["combined_pool_reserved_bytes"] = report["pool_reserved_bytes"] + int(
                queried.get("correction_pool_reserved_bytes", 0)
            )
            try:
                values = np.empty((len(target), 12), dtype=np.float64)
                values[:, :3] = leaf.cp.asnumpy(u)
                values[:, 3:] = leaf.cp.asnumpy(j).reshape(-1, 9)
            finally:
                del u, j
            if not np.isfinite(values).all():
                raise NonFiniteSolutionError("nonfinite complete Gaussian CUDA block")
            return values, report
        finally:
            self._retire_leaf()

    def evaluate_prepared(self, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray, Diagnostics]:
        """Return velocity, gradient and a report at ``targets``, block by block."""
        self._check_context()
        if self._prepared_images is None:
            raise RuntimeError("no successfully prepared finite image field")
        query = self._query(targets)
        started = Stopwatch()
        if (
            self._cached_query is not None
            and self._cached_values is not None
            and self._cached_report is not None
            and np.array_equal(query.view(np.uint64), self._cached_query.view(np.uint64))
        ):
            values = self._cached_values.copy()
            report: Diagnostics = {
                **self._cached_report,
                "query_seconds": started.seconds,
                "exact_query_output_hit": True,
                "fft_blocks": 0,
            }
            for key in (
                "block_splits",
                "memory_retries",
                "inverse_transforms",
                "kernel_forward_transforms",
                "radial_kernel_launches",
                "correction_pairs",
                "correction_candidates",
                "peak_pool_reserved_bytes",
                "peak_estimated_field_bytes",
                "peak_plan_work_bytes",
                "peak_combined_pool_reserved_bytes",
                "gather_seconds",
            ):
                report[key] = 0
            report["passes"] = {}
            return values[:, :3], values[:, 3:].reshape(-1, 3, 3), report
        self._cached_query = self._cached_values = self._cached_report = None
        lattice_q, _, _ = slab_coordinates(query, self.zmin, self.zmax, self.spacing)
        reflected_min = self._lattice_x.min(axis=0).copy()
        reflected_min[2] = min(reflected_min[2], -self._lattice_x[:, 2].max())
        minimum = np.minimum(reflected_min, lattice_q.min(axis=0)) if len(query) else reflected_min
        origin = np.floor(minimum) - self.order
        output = np.zeros((len(query), 12), dtype=np.float64)
        report = {
            "backend": "cupy_cuda",
            "execution_plan": "blocked_linear_convolution",
            "fft_blocks": 0,
            "block_splits": 0,
            "memory_retries": 0,
            "peak_pool_reserved_bytes": 0,
            "peak_estimated_field_bytes": 0,
            "peak_plan_work_bytes": 0,
            "peak_combined_pool_reserved_bytes": 0,
            "passes": {},
            "gather_seconds": 0.0,
            "target_count": len(query),
            "finite_image_count": len(self._prepared_images),
            "core_correction_included": True,
            "exact_query_output_hit": False,
            "snapshot_bytes": self.snapshot_bytes,
            "query_output_bytes": len(query) * 12 * self.dtype.itemsize,
        }
        stack = [(np.arange(len(self.host_x)), np.arange(len(query)))] if len(query) else []
        with on_failure(self._forget_prepared_images):
            while stack:
                source, target = stack.pop()
                try:
                    values, leaf_report = self._evaluate_leaf(source, target, query, origin)
                except MemoryError:
                    children = self._split(source, target, self._lattice_x, lattice_q)
                    stack.extend(reversed(children))
                    report["block_splits"] += 1
                    report["memory_retries"] += 1
                    continue
                output[target] += values
                del values
                report["fft_blocks"] += 1
                for label, key in (
                    ("peak_pool_reserved_bytes", "pool_reserved_bytes"),
                    ("peak_estimated_field_bytes", "estimated_field_bytes"),
                    ("peak_plan_work_bytes", "plan_peak_work_bytes"),
                    ("peak_combined_pool_reserved_bytes", "combined_pool_reserved_bytes"),
                ):
                    report[label] = max(report[label], int(leaf_report.get(key, 0)))
                for key in (
                    "inverse_transforms",
                    "kernel_forward_transforms",
                    "radial_kernel_launches",
                    "correction_pairs",
                    "correction_candidates",
                ):
                    report[key] = report.get(key, 0) + int(leaf_report.get(key, 0))
                for name, seconds in leaf_report.get("passes", {}).items():
                    report["passes"][name] = report["passes"].get(name, 0.0) + float(seconds)
                report["gather_seconds"] += float(leaf_report.get("gather_seconds", 0.0))
            values = output.astype(self.dtype, copy=False)
            if not np.isfinite(values).all():
                raise NonFiniteSolutionError("nonfinite complete blocked Gaussian CUDA field")
        report["query_seconds"] = started.seconds
        cache_bytes = query.nbytes + values.nbytes
        if (
            cache_bytes <= self.max_total_bytes
            and psutil.virtual_memory().available >= 2 * cache_bytes
        ):
            try:
                cached = np.frombuffer(values.tobytes(), dtype=values.dtype).reshape(values.shape)
            except MemoryError:
                pass
            else:
                self._cached_query, self._cached_values, self._cached_report = (
                    query,
                    cached,
                    dict(report),
                )
        return values[:, :3], values[:, 3:].reshape(-1, 3, 3), report

    def evaluate(
        self, images: Sequence[tuple[int, bool]]
    ) -> tuple[np.ndarray, np.ndarray, Diagnostics]:
        """Prepare ``images`` and evaluate them at the initial targets."""
        self.prepare(images)
        return self.evaluate_prepared(self.host_targets)

    def close(self) -> None:
        """Release the current block and refuse further use; idempotent."""
        if self._failed_field is not None:
            raise RuntimeError("Blocked Gaussian CUDA cleanup remains uncertain")
        if self.closed:
            return
        self._check_context()
        self._retire_leaf()
        self._prepared_images = self._prepared_world_images = self._integer_images = None
        self._cached_query = self._cached_values = self._cached_report = None
        self.closed = True

    def __enter__(self) -> "GaussianBlockedCUDAFields":
        """Return the open field."""
        self._check_context()
        return self

    def __exit__(self, *_: object) -> None:
        """Close the field."""
        self.close()
