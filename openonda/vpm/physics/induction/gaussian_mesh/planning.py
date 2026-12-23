"""Memory plans of the CUDA image field.

A field is a convolution on a padded grid of V real cells, with a half spectrum of S complex
cells and L retained target cells. The full plan keeps six source spectra, twelve result
spectra, nine kernel grids and one inverse grid, plus spare FFT memory. When that does not
fit, the streamed plan keeps three or six source spectra and builds the twelve results in
batches, recomputing kernel grids as needed. Every plan evaluates the same field on the same
grid; only memory, work and the order of additions differ.

The estimate counts temporary arrays as if all were alive at once. Fragmentation and the
memory of the CUDA context are not part of it, so an allocation can still fail.
"""

from collections.abc import Container
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class FieldExecutionPlan:
    """Memory and batches of one image-field evaluation."""

    mode: str
    output_batch: int
    source_families: int
    kernel_channels: int
    field_bytes: int
    metadata_bytes: int
    radial_grid_passes: int
    kernel_forward_transforms: int
    inverse_transforms: int


# (gradient axis, derivative axis) pairs of each kernel channel; -1 is the velocity.
CHANNEL_DERIVATIVES = (
    ((0, -1),),
    ((1, -1),),
    ((2, -1),),
    ((0, 0),),
    ((0, 1), (1, 0)),
    ((0, 2), (2, 0)),
    ((1, 1),),
    ((1, 2), (2, 1)),
    ((2, 2),),
)


def channel_routes(channel: int) -> tuple[tuple[int, int, int], ...]:
    """Return the (output column, strength component, sign) products of one kernel channel.

    Columns 0 to 2 are the velocity, column 3 + 3 i + j the derivative of component i in
    direction j.
    """
    routes = []
    for axis, derivative in CHANNEL_DERIVATIVES[channel]:
        for component, (a, b) in enumerate(((1, 2), (2, 0), (0, 1))):
            if axis in (a, b):
                source = b if axis == a else a
                sign = 1 if axis == a else -1
                column = component if derivative < 0 else 3 + 3 * component + derivative
                routes.append((column, source, sign))
    return tuple(routes)


def required_channels(columns: Container[int]) -> tuple[int, ...]:
    """Return the kernel channels that the output columns need."""
    return tuple(
        channel
        for channel in range(len(CHANNEL_DERIVATIVES))
        if any(column in columns for column, _, _ in channel_routes(channel))
    )


def field_execution_plan(
    shape: tuple[int, int, int],
    fft_shape: tuple[int, int, int],
    source_count: int,
    target_count: int,
    order: int,
    itemsize: int,
    pool_cap: int,
    plan_cap: int,
    *,
    retained_shape: tuple[int, int, int] | None = None,
    allow_all_channels: bool = True,
) -> "FieldExecutionPlan":
    """Choose the batches of a field that fits the memory limits."""
    retained = shape if retained_shape is None else retained_shape
    if len(retained) != 3 or any(
        type(n) is not int or not order <= n <= full
        for n, full in zip(retained, shape, strict=True)
    ):
        raise ValueError("retained query window must fit the logical field")
    v, logical = math.prod(fft_shape), math.prod(retained)
    spectrum = fft_shape[0] * fft_shape[1] * (fft_shape[2] // 2 + 1)
    metadata = (
        (2 * source_count + target_count) * (12 + 3 * order * itemsize)
        + (source_count + target_count) * 24
        + target_count * 12 * itemsize
    )
    compact = 12 * logical * itemsize
    full = (40 * spectrum + 10 * v) * itemsize + compact + metadata
    available = pool_cap - plan_cap
    if allow_all_channels and full <= available:
        return FieldExecutionPlan("all_channels", 12, 2, 9, full, metadata, 2, 18, 12)
    # Most of the time goes into the image sum of the kernel grids. Prefer the batches with
    # the fewest kernel passes, then the fewest forward and inverse transforms.
    candidates = []
    for families in (2, 1):
        for batch in range(12, 0, -1):
            spectra = 3 * families + batch + 3
            counts = [
                len(required_channels(range(first, min(first + batch, 12))))
                for first in range(0, 12, batch)
            ]
            for kernels in range(1, 10):
                field_bytes = (
                    (2 * spectra * spectrum + (kernels + 1) * v) * itemsize + compact + metadata
                )
                if field_bytes <= available:
                    passes = 2 * sum(math.ceil(count / kernels) for count in counts)
                    transforms, inverse = 2 * sum(counts), 12 if families == 2 else 24
                    plan = FieldExecutionPlan(
                        "streamed",
                        batch,
                        families,
                        kernels,
                        field_bytes,
                        metadata,
                        passes,
                        transforms,
                        inverse,
                    )
                    candidates.append(((passes, transforms, inverse, -families, field_bytes), plan))
    if candidates:
        return min(candidates, key=lambda item: item[0])[1]
    raise MemoryError(
        "Gaussian field memory exceeds the smooth FFT workspace limit even with streaming"
    )


def device_field_execution_plan(
    shape: tuple[int, int, int],
    fft_shape: tuple[int, int, int],
    source_count: int,
    target_count: int,
    order: int,
    itemsize: int,
    pool_cap: int,
    plan_cap: int,
    correction_cap: int,
    free_bytes: int,
    *,
    retained_shape: tuple[int, int, int] | None = None,
) -> tuple["FieldExecutionPlan", int]:
    """Return the plan and FFT memory cap that fit the settings and the free device memory.

    ``free_bytes`` is the memory left after the particle induction and the correction index
    have been allocated. ``correction_cap`` limits the additional memory of a correction
    query.
    """
    effective_cap = min(pool_cap, free_bytes - correction_cap)
    try:
        plan = field_execution_plan(
            shape,
            fft_shape,
            source_count,
            target_count,
            order,
            itemsize,
            effective_cap,
            plan_cap,
            retained_shape=retained_shape,
        )
    except MemoryError as error:
        raise MemoryError(
            "insufficient free device memory for exact Gaussian field execution: "
            f"free={free_bytes}, correction_reserve={correction_cap}, "
            f"smooth_cap={pool_cap}, available_smooth={effective_cap}, "
            f"plan_cap={plan_cap}, fft_shape={fft_shape}"
        ) from error
    return plan, effective_cap


def correction_query_reserve(target_count: int, itemsize: int) -> int:
    """Return the memory in bytes of a correction query, without the index it searches."""
    if type(target_count) is not int or target_count < 1 or itemsize not in (4, 8):
        raise ValueError("positive target count and float32/float64 item size required")
    return ((8192 + target_count * (24 + 12 * itemsize + 12) + 511) // 512) * 512


def query_batch_size(
    target_count: int,
    order: int,
    itemsize: int,
    correction_itemsize: int,
    *,
    smooth_cap: int,
    smooth_used: int,
    correction_cap: int,
    correction_used: int,
    device_available: int,
) -> int:
    """Return how many targets fit in one batch next to the stored fields and the output.

    The coordinates, stencils and corrections exist for one batch at a time, whereas the
    output exists for all targets. ``free_bytes`` counts free driver memory and the unused
    blocks of the field's own pool. An allocation can still fail through fragmentation;
    the caller then halves the batch.
    """
    if target_count == 0:
        return 0
    output = ((12 * target_count * itemsize + 511) // 512) * 512
    smooth_fixed, correction_fixed = 4096, 8192
    # Coordinates, stencil and a check for finite values. The correction works in its own
    # precision.
    smooth_per_target = 24 + 12 + 3 * order * itemsize + 12
    correction_per_target = 24 + 12 * correction_itemsize + 12
    smooth = smooth_cap - smooth_used - output - smooth_fixed
    correction = correction_cap - correction_used - correction_fixed
    device = device_available - output - smooth_fixed - correction_fixed
    batch = min(
        target_count,
        smooth // smooth_per_target,
        correction // correction_per_target,
        device // (smooth_per_target + correction_per_target),
    )
    if batch < 1:
        raise MemoryError(
            "insufficient memory for complete Gaussian query output and one exact batch: "
            f"targets={target_count}, output_bytes={output}, "
            f"smooth_available={smooth}, correction_available={correction}, "
            f"device_available={device}"
        )
    return int(batch)
