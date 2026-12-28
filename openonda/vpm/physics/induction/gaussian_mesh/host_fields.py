"""Evaluation of the slab image field with FFTs on the CPU.

Sources and targets are divided into blocks until the grids of one pair of blocks fit the
memory limit. Source and target blocks have separate lattice origins and the kernel carries
their offset, so the space between them is never allocated. The blocks change the order of
additions only. The session bounds the omitted image rows and the omitted correction.
"""

from collections.abc import Iterator, Sequence
import math
import threading
from types import SimpleNamespace
from typing import NamedTuple

from numba import prange
import numpy as np
import psutil
from scipy.fft import irfftn, next_fast_len, rfftn
from scipy.spatial import cKDTree  # pyrefly: ignore[missing-module-attribute]

from openonda.core._numba import cacheable_njit as njit
from openonda.core.cleanup import on_failure
from openonda.core.errors import NonFiniteSolutionError
from openonda.core.profiling import Stopwatch

from .coordinates import slab_coordinates
from .correction import _correction_factors, _possibly_near, _residual_factors, residual_family
from .field_inputs import (
    FieldLimits,
    check_field_settings,
    host_sources,
    host_targets,
    image_descriptors,
)
from .planning import CHANNEL_DERIVATIVES, channel_routes
from .runtime import Diagnostics

_COMPONENTS = tuple(pairs[0] for pairs in CHANNEL_DERIVATIVES)


class _Block(NamedTuple):
    """Sources and targets that share one FFT grid, as indices, and the lattice they need."""

    sources: np.ndarray
    targets: np.ndarray
    source_origin: np.ndarray
    target_origin: np.ndarray
    shape: tuple[int, ...]
    fft_shape: tuple[int, ...]


def _column_spectrum(
    column: int, strength_hats: list[np.ndarray], kernel_hats: list[np.ndarray]
) -> np.ndarray:
    """Return the spectrum of one output column: velocity 0 to 2, then the gradient by rows."""
    result = np.zeros_like(strength_hats[0])
    for channel, kernel_hat in enumerate(kernel_hats):
        for output, component, sign in channel_routes(channel):
            if output == column:
                product = kernel_hat * strength_hats[component]
                (np.add if sign > 0 else np.subtract)(result, product, out=result)
    return result


def _stencil(points: np.ndarray, order: int, dtype: np.dtype) -> tuple[np.ndarray, np.ndarray]:
    """Return the first lattice node and the Lagrange weights of every point per direction."""
    if not np.isfinite(points).all() or np.any(np.abs(points) > 2**52 - order):
        raise ValueError("normalized coordinates exceed exact lattice range")
    first = np.floor(points).astype(np.int64) - order // 2 + 1
    argument = points - first
    weights = np.empty((len(points), 3, order), dtype=dtype)
    for i in range(order):
        value = np.ones((len(points), 3), dtype=np.float64)
        for j in range(order):
            if i != j:
                value *= (argument - j) / (i - j)
        weights[:, :, i] = value
    if not np.isfinite(weights).all():
        raise NonFiniteSolutionError("nonfinite cardinal weights")
    return first, weights


def _geometry(points: np.ndarray, order: int) -> tuple[np.ndarray, tuple[int, ...]]:
    """Return the lowest first node of the stencils and the shape of the lattice they need."""
    if not np.isfinite(points).all() or np.any(np.abs(points) > 2**52 - order):
        raise ValueError("normalized coordinates exceed exact lattice range")
    first = np.floor(points).astype(np.int64) - order // 2 + 1
    origin = first.min(axis=0)
    shape = tuple((first.max(axis=0) - origin + order).tolist())
    return origin, shape


def _field_bytes(
    shape: tuple[int, ...], source_count: int, target_count: int, order: int, itemsize: int
) -> tuple[tuple[int, ...], int]:
    """Return the padded FFT shape and the memory in bytes of one block pair."""
    fft_shape = tuple(next_fast_len(2 * n - 1) for n in shape)
    volume = math.prod(fft_shape)
    spectrum = math.prod((*fft_shape[:2], fft_shape[2] // 2 + 1))
    # Three source and nine kernel spectra, one result and one product, and twelve real grids
    # for the kernel and the FFT workspace. The kernel itself is built plane by plane.
    grid_bytes = itemsize * (28 * spectrum + 12 * volume)
    plane_bytes = 8 * 32 * fft_shape[1] * fft_shape[2]
    # First nodes, coordinates and their copies, weights, and the temporaries of the transfer
    # between points and lattice.
    stencil_bytes = (source_count + target_count) * (24 * order + 192)
    query_bytes = target_count * 12 * 8
    return fft_shape, grid_bytes + plane_bytes + stencil_bytes + query_bytes


def _check_stencil_bounds(grid_shape: tuple[int, ...], first: np.ndarray, order: int) -> None:
    """Raise when a stencil leaves the grid; the compiled loops do not check their indices."""
    if len(first) and (
        first.min() < 0 or np.any(first.max(axis=0) + order > np.asarray(grid_shape[:3]))
    ):
        raise IndexError("cardinal stencil reaches outside the field grid")


def _scatter_into(
    grid: np.ndarray, first: np.ndarray, weights: np.ndarray, values: np.ndarray
) -> None:
    """Add ``values`` times the weights of their stencils to ``grid``."""
    _check_stencil_bounds(grid.shape, first, weights.shape[-1])
    _scatter_into_compiled(grid, first, weights, values)


@njit(cache=True)
def _scatter_into_compiled(
    grid: np.ndarray, first: np.ndarray, weights: np.ndarray, values: np.ndarray
) -> None:
    """Add the values in sequence, because the stencils overlap."""
    order = weights.shape[-1]
    for i in range(len(first)):
        x0, y0, z0 = first[i, 0], first[i, 1], first[i, 2]
        for a in range(order):
            for b in range(order):
                factor_ab = weights[i, 0, a] * weights[i, 1, b] * values[i]
                for c in range(order):
                    grid[x0 + a, y0 + b, z0 + c] += factor_ab * weights[i, 2, c]


def _gather(field: np.ndarray, first: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Interpolate ``field`` at the points of the stencils."""
    _check_stencil_bounds(field.shape, first, weights.shape[-1])
    return _gather_compiled(field, first, weights)


@njit(cache=True, parallel=True)
def _gather_compiled(field: np.ndarray, first: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Sum every stencil in one thread, so the result does not depend on the thread count."""
    values = np.zeros(len(first), dtype=np.float64)
    order = weights.shape[-1]
    for i in prange(len(first)):
        x0, y0, z0 = first[i, 0], first[i, 1], first[i, 2]
        total = 0.0
        for a in range(order):
            for b in range(order):
                for c in range(order):
                    factor = (
                        np.float64(weights[i, 0, a])
                        * np.float64(weights[i, 1, b])
                        * np.float64(weights[i, 2, c])
                    )
                    total += factor * field[x0 + a, y0 + b, z0 + c]
        values[i] = total
    return values


def _kernels(
    shape: tuple[int, ...],
    fft_shape: tuple[int, ...],
    offset: np.ndarray,
    steps: np.ndarray,
    shifts: list[int],
    tau: float,
    dtype: np.dtype,
    edges: tuple[int, int] | None = None,
    cells: int = 0,
) -> np.ndarray:
    """Return the nine kernel derivatives on the padded lattice, summed over the images.

    ``offset`` is the distance in nodes from the source to the target origin and ``shifts``
    are the image rows in lattice z cells. ``edges`` are the ends of the kept rows of this
    family; when given, the rows beyond them are added in closed form. The rows repeat
    every ``2 * cells``.
    """
    rows = (*shifts, *(edges or ()))
    if any(
        abs(int(delta)) + n - 1 > 2**53 for delta, n in zip(offset[:2], shape[:2], strict=True)
    ) or any(abs(int(offset[2]) - int(shift)) + shape[2] - 1 > 2**53 for shift in rows):
        raise ValueError("image lags exceed exact kernel-coordinate range")
    axes, valid = [], []
    for size, padded in zip(shape, fft_shape, strict=True):
        index = np.arange(padded)
        axes.append(np.where(index < size, index, index - padded))
        valid.append((index < size) | (index >= padded - size + 1))
    result = np.zeros((9, *fft_shape), dtype=dtype)
    lower_edge, upper_edge = edges or (0, 0)
    _kernel_channels(
        result,
        tuple(axes),
        tuple(valid),
        offset,
        steps,
        np.asarray(shifts, dtype=np.int64),
        tau,
        edges is not None,
        lower_edge,
        upper_edge,
        2 * cells * steps[2],
    )
    if not np.isfinite(result).all():
        raise NonFiniteSolutionError("nonfinite Gaussian radial grid")
    return result


@njit(cache=True)
def _image_tail_completion(
    values: np.ndarray, rx: float, ry: float, above: float, below: float, period: float
) -> None:
    """Add the omitted image rows of one family, at lags t >= above and t <= below.

    The rows t = s (z + (j + 1/2) period), j >= 0, on each side s are replaced by their
    integral and the first Euler-Maclaurin end correction, for the kernel without a core.
    ``gaussian_tail.query_tail_bound`` bounds the difference.
    """
    for z, s in ((above, 1.0), (-below, -1.0)):
        if z <= 0.0:
            continue
        r2 = rx * rx + ry * ry + z * z
        r = math.sqrt(r2)
        r3 = r2 * r
        r5 = r3 * r2
        r7 = r5 * r2
        rz = r + z
        # Integrals over u >= z of R^-3, u R^-3, R^-5, u R^-5 and u^2 R^-5
        a0, a1 = 1.0 / (r * rz), 1.0 / r
        b0 = (2.0 * r + z) / (3.0 * r3 * rz * rz)
        b1 = 1.0 / (3.0 * r3)
        b2 = (r2 + r * z + z * z) / (3.0 * r3 * rz)
        p = (rx, ry, s * z)
        for channel, (axis, derivative) in enumerate(_COMPONENTS):
            if derivative < 0:
                integral = -s * a1 if axis == 2 else -p[axis] * a0
                slope = 3.0 * p[axis] * p[2] / r5 - (1.0 / r3 if axis == 2 else 0.0)
            else:
                axial = (axis == 2) + (derivative == 2)
                if axial == 0:
                    integral = 3.0 * p[axis] * p[derivative] * b0 - (
                        a0 if axis == derivative else 0.0
                    )
                elif axial == 1:
                    integral = 3.0 * s * p[axis] * b1
                else:
                    integral = 3.0 * b2 - a0
                slope = (
                    3.0 * (p[axis] if derivative == 2 else 0.0) / r5
                    + 3.0 * (p[derivative] if axis == 2 else 0.0) / r5
                    - 15.0 * p[axis] * p[derivative] * p[2] / r7
                    + (3.0 * p[2] / r5 if axis == derivative else 0.0)
                )
            values[channel] += (integral / period + s * period * slope / 24.0) / (4.0 * math.pi)


@njit(cache=True, boundscheck=True, parallel=True)
def _kernel_channels(
    result: np.ndarray,
    axes: tuple[np.ndarray, ...],
    valid: tuple[np.ndarray, ...],
    offset: np.ndarray,
    steps: np.ndarray,
    shifts: np.ndarray,
    tau: float,
    complete: bool,
    lower_edge: int,
    upper_edge: int,
    period: float,
) -> None:
    """Fill the kernel grids with the image sum, one x plane after the other."""
    pi15 = math.pi**-1.5
    for ix in prange(len(axes[0])):
        lag_x = axes[0][ix]
        if not valid[0][ix]:
            continue
        values = np.zeros(9, dtype=np.float64)
        rx = float(lag_x + int(offset[0])) * steps[0]
        for iy, lag_y in enumerate(axes[1]):
            if not valid[1][iy]:
                continue
            ry = float(lag_y + int(offset[1])) * steps[1]
            for iz, lag_z in enumerate(axes[2]):
                if not valid[2][iz]:
                    continue
                values[:] = 0.0
                for shift in shifts:
                    rz = float(lag_z + int(offset[2]) - int(shift)) * steps[2]
                    r2 = rx * rx + ry * ry + rz * rz
                    rho2 = r2 / (tau * tau)
                    if rho2 < 1.0:
                        term, sa, sb = 1.0, 0.0, 0.0
                        for n in range(24):
                            sa += term / (2 * n + 3)
                            sb += 2 * term / (2 * n + 5)
                            term *= -rho2 / (n + 1)
                        a, b = pi15 * sa / tau**3, pi15 * sb / tau**5
                    else:
                        radius = math.sqrt(r2)
                        rho = radius / tau
                        e = math.exp(-rho * rho)
                        q = (math.erf(rho) - 2 * rho * e / math.sqrt(math.pi)) / (4 * math.pi)
                        a = q / (r2 * radius)
                        b = 3 * q / (r2 * r2 * radius) - pi15 * e / (tau**3 * r2)
                    coordinates = (rx, ry, rz)
                    for channel, (axis, derivative) in enumerate(_COMPONENTS):
                        value = (
                            -a * coordinates[axis]
                            if derivative < 0
                            else b * coordinates[axis] * coordinates[derivative]
                            - (a if axis == derivative else 0.0)
                        )
                        values[channel] += value
                if complete:
                    lag = lag_z + int(offset[2])
                    _image_tail_completion(
                        values,
                        rx,
                        ry,
                        float(lag - lower_edge) * steps[2],
                        float(lag - upper_edge) * steps[2],
                        period,
                    )
                for channel in range(9):
                    result[channel, ix, iy, iz] = values[channel]


@njit(cache=True, boundscheck=True)
def _accumulate_correction(
    output: np.ndarray,
    target: int,
    candidates: np.ndarray,
    source_start: int,
    position: np.ndarray,
    strength: np.ndarray,
    core: np.ndarray,
    query: np.ndarray,
    shift: float,
    odd: bool,
    tau: float,
    cutoff: float,
    single_precision: bool,
    residual: int,
) -> None:
    """Add the core correction of the candidate sources to one target.

    Only pairs strictly closer than ``cutoff`` count. ``odd`` images are reflected, which
    reverses the in-plane strength.
    """
    displacement = np.empty(3, dtype=np.float64)
    cross = np.zeros((3, 3), dtype=np.float64)
    for local in candidates:
        index = source_start + local
        displacement[0] = query[0] - position[index, 0]
        displacement[1] = query[1] - position[index, 1]
        image_z = shift - position[index, 2] if odd else position[index, 2] + shift
        displacement[2] = query[2] - image_z
        radius = math.sqrt(np.dot(displacement, displacement))
        if radius >= cutoff:
            continue
        gx = -strength[index, 0] if odd else strength[index, 0]
        gy = -strength[index, 1] if odd else strength[index, 1]
        gz = strength[index, 2]
        cross[0, 1], cross[0, 2] = -gz, gy
        cross[1, 0], cross[1, 2] = gz, -gx
        cross[2, 0], cross[2, 1] = -gy, gx
        a, b = _correction_factors(radius, core[index], tau)
        if residual:
            residual_a, residual_b = _residual_factors(residual, radius, core[index])
            a += residual_a
            b += residual_b
        for row in range(3):
            value = 0.0
            for k in range(3):
                value += cross[row, k] * displacement[k]
            value *= a
            if single_precision:
                output[target, row] += np.float32(value)
            else:
                output[target, row] += value
            for column in range(3):
                value = 0.0
                for k in range(3):
                    entry = (a if k == column else 0.0) - b * (
                        displacement[k] * displacement[column]
                    )
                    value += cross[row, k] * entry
                if single_precision:
                    output[target, 3 + 3 * row + column] += np.float32(value)
                else:
                    output[target, 3 + 3 * row + column] += value


def _candidates(
    tree: cKDTree, points: np.ndarray, radius: float, limit: int
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield the index of every point and the tree members within ``radius`` of it.

    The members are counted first and at most ``limit`` of them listed at a time, which
    limits the memory when many particles lie close together.
    """
    counts = tree.query_ball_point(points, radius, return_length=True)
    first = 0
    while first < len(points):
        last, total = first, 0
        while last < len(points) and total + counts[last] <= limit:
            total += int(counts[last])
            last += 1
        last = max(last, first + 1)
        members = tree.query_ball_point(points[first:last], radius)
        for index, member in enumerate(members, start=first):
            yield index, np.asarray(member, dtype=np.int64)
        first = last


class GaussianHostImageFields:
    """Slab image field of a fixed set of sources, evaluated on the CPU.

    ``max_scratch_bytes`` limits the grids and FFT workspace of one block pair. The copies
    of the sources and the returned arrays come on top of it. The lattice follows the
    targets of each evaluation, so ``initial_targets`` only have to be valid.
    """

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
        kernel: str = "gaussian",
    ) -> None:
        self.closed = False
        self._thread = threading.get_ident()
        # Image rows with their shifts in m and in lattice cells, set by ``prepare``.
        self._world_images: tuple[tuple[float, bool], ...] | None = None
        self._integer_images: tuple[tuple[int, bool], ...] = ()
        self._tail_edges: dict[bool, tuple[int, int]] = {}
        # The source cores are the widths of the kernel's Gaussian partner.
        self._residual = residual_family(kernel)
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
        self.order = int(order)
        self.zmin, self.zmax, self.tau = float(zmin), float(zmax), float(tau)
        self.spacing, self.cutoff = float(spacing), float(cutoff)
        FieldLimits.checked(
            max_scratch_bytes=max_scratch_bytes,
            max_correction_bytes=max_correction_bytes,
            max_plan_bytes=max_plan_bytes,
            max_total_bytes=max_total_bytes,
            max_images=max_images,
            max_query_points=max_query_points,
        ).assign_to(self)
        self.source_only_primary = source_only_primary
        self.complete_image_tail = complete_image_tail
        self._source_x, self._source_gamma, self._source_sigma = host_sources(
            source_x, source_gamma, source_sigma, tau=self.tau, zmin=zmin, zmax=zmax
        )
        host_targets(initial_targets, self.max_query_points)
        self._lattice_x, self.steps, self.cells = slab_coordinates(
            self._source_x, zmin, zmax, spacing
        )
        _, self._minimum_field_bytes = _field_bytes(
            (self.order,) * 3, 1, 1, self.order, self.dtype.itemsize
        )
        if self._minimum_field_bytes > self.max_scratch_bytes - self.max_plan_bytes:
            raise MemoryError("scratch cap cannot hold one unchanged cardinal FFT block")
        if self.max_correction_bytes < 1024:
            raise MemoryError("correction cap cannot hold one source neighborhood")

    def _check_context(self) -> None:
        """Raise when the field is closed or used from another thread."""
        if self.closed:
            raise RuntimeError("finite Gaussian host solver is closed")
        if threading.get_ident() != self._thread:
            raise RuntimeError("Gaussian host solver belongs to another thread")

    def _prepared_images(self) -> tuple[tuple[float, bool], ...]:
        """Return the image rows with their shifts in m; raise when none are prepared."""
        if self._world_images is None:
            raise RuntimeError("no successfully prepared finite image field")
        return self._world_images

    def can_evaluate_targets(self, targets: np.ndarray) -> bool:
        """Return whether the prepared field covers ``targets``.

        The lattice of the CPU field follows the targets, so only coordinates too large for
        exact lattice indices are refused.
        """
        self._check_context()
        self._prepared_images()
        query = host_targets(targets, self.max_query_points)
        lattice, _, _ = slab_coordinates(query, self.zmin, self.zmax, self.spacing)
        return bool(not len(lattice) or np.all(np.abs(lattice) <= 2**52 - self.order))

    def prepare(self, images: Sequence[tuple[int, bool]]) -> None:
        """Check and store the image rows to sum."""
        self._check_context()
        self._world_images = None
        _, world, self._integer_images, self._tail_edges = image_descriptors(images, self)
        self._world_images = world

    def _blocks(
        self, source_points: np.ndarray, query_points: np.ndarray, scratch_bytes: int
    ) -> Iterator[_Block]:
        """Yield pairs of source and target blocks whose grids fit into ``scratch_bytes``.

        A pair that does not fit is halved along the longest axis of its more extended side.
        Together the blocks hold every source and target pair once.
        """
        stack = [(np.arange(len(source_points)), np.arange(len(query_points)))]
        while stack:
            source, target = stack.pop()
            sx, tq = source_points[source], query_points[target]
            source_origin, source_shape = _geometry(sx, self.order)
            target_origin, target_shape = _geometry(tq, self.order)
            shape = tuple(max(a, b) for a, b in zip(source_shape, target_shape, strict=True))
            fft_shape, field_bytes = _field_bytes(
                shape, len(source), len(target), self.order, self.dtype.itemsize
            )
            if field_bytes <= scratch_bytes:
                yield _Block(source, target, source_origin, target_origin, shape, fft_shape)
                continue
            source_spread = np.ptp(sx, axis=0) if len(source) > 1 else np.full(3, -1.0)
            target_spread = np.ptp(tq, axis=0) if len(target) > 1 else np.full(3, -1.0)
            # Splitting by count also works for points that lie on top of each other.
            split_source = len(source) > 1 and (
                len(target) == 1
                or source_spread.max() > target_spread.max()
                or (source_spread.max() == target_spread.max() and len(source) >= len(target))
            )
            ids, points = (source, sx) if split_source else (target, tq)
            if len(ids) < 2:
                raise MemoryError("scratch cap cannot hold one unchanged cardinal FFT block")
            axis = int(np.argmax(np.ptp(points, axis=0)))
            sorted_ids = ids[np.argsort(points[:, axis], kind="stable")]
            middle = len(ids) // 2
            if split_source:
                stack.extend(((sorted_ids[middle:], target), (sorted_ids[:middle], target)))
            else:
                stack.extend(((source, sorted_ids[middle:]), (source, sorted_ids[:middle])))

    def _strength_spectra(self, block: _Block, points: np.ndarray, odd: bool) -> list[np.ndarray]:
        """Return the spectra of the three strength components on the grid of the block."""
        first, weights = _stencil(points[block.sources], self.order, self.dtype)
        first -= block.source_origin
        strengths = self._source_gamma[block.sources].copy()
        if odd:
            strengths[:, :2] *= -1
        spectra = []
        for component in range(3):
            grid = np.zeros(block.fft_shape, dtype=self.dtype)
            _scatter_into(grid, first, weights, strengths[:, component].astype(self.dtype))
            spectra.append(rfftn(grid, workers=1, overwrite_x=True))
        return spectra

    def _smooth(self, query: np.ndarray, scratch_bytes: int) -> np.ndarray:
        """Return velocity and gradient of the broadened image field at the targets."""
        lattice_q, _, _ = slab_coordinates(query, self.zmin, self.zmax, self.spacing)
        output = np.zeros((len(query), 12), dtype=self.dtype)
        for odd in (False, True):
            shifts = [shift for shift, parity in self._integer_images if parity == odd]
            if not shifts or not len(query):
                continue
            points = self._lattice_x.copy() if odd else self._lattice_x
            if odd:
                points[:, 2] *= -1
            for block in self._blocks(points, lattice_q, scratch_bytes):
                strength_hats = self._strength_spectra(block, points, odd)
                kernels = _kernels(
                    block.shape,
                    block.fft_shape,
                    block.target_origin - block.source_origin,
                    self.steps,
                    shifts,
                    self.tau,
                    self.dtype,
                    self._tail_edges.get(odd),
                    self.cells,
                )
                kernel_hats = [rfftn(kernel, workers=1) for kernel in kernels]
                del kernels
                first, weights = _stencil(lattice_q[block.targets], self.order, self.dtype)
                first -= block.target_origin
                for column in range(12):
                    field = irfftn(
                        _column_spectrum(column, strength_hats, kernel_hats),
                        s=block.fft_shape,
                        workers=1,
                        overwrite_x=True,
                    )
                    output[block.targets, column] += _gather(field, first, weights).astype(
                        self.dtype
                    )
                    del field
        return output

    def _correction(self, query: np.ndarray, correction_bytes: int) -> np.ndarray:
        """Return the core correction of velocity and gradient at the targets."""
        output = np.zeros((len(query), 12), dtype=self.correction_dtype)
        if not len(query):
            return output
        # One search tree and one candidate list exist at a time. 512 bytes per source cover the
        # tree nodes, the coordinates and the candidate indices.
        block_size = max(1, min(len(self._source_x), correction_bytes // 512))
        query_block_size = max(1, min(1024, correction_bytes // 512))
        target_min, target_max = query.min(axis=0), query.max(axis=0)
        for start in range(0, len(self._source_x), block_size):
            source = self._source_x[start : start + block_size]
            tree = cKDTree(source, copy_data=False)
            source_min, source_max = source.min(axis=0), source.max(axis=0)
            for shift, odd in self._prepared_images():
                if not _possibly_near(
                    source_min, source_max, target_min, target_max, shift, odd, self.cutoff
                ):
                    continue
                scale = max(1.0, abs(shift), np.abs(source).max(), np.abs(query).max())
                margin = 64 * np.finfo(float).eps * scale
                if margin > self.cutoff / 8:
                    raise ValueError("image correction coordinate resolution is insufficient")
                search_radius = np.nextafter(self.cutoff + margin, np.inf)
                for first_target in range(0, len(query), query_block_size):
                    points = query[first_target : first_target + query_block_size].copy()
                    points[:, 2] = shift - points[:, 2] if odd else points[:, 2] - shift
                    for index, candidates in _candidates(tree, points, search_radius, block_size):
                        target = first_target + index
                        _accumulate_correction(
                            output,
                            target,
                            candidates,
                            start,
                            self._source_x,
                            self._source_gamma,
                            self._source_sigma,
                            query[target],
                            shift,
                            odd,
                            self.tau,
                            self.cutoff,
                            self.correction_dtype == np.dtype("float32"),
                            self._residual,
                        )
        return output

    def evaluate_prepared(self, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray, Diagnostics]:
        """Return velocity, gradient and the time of the prepared images at ``targets``."""
        self._check_context()
        self._prepared_images()
        query = host_targets(targets, self.max_query_points)
        started = Stopwatch()
        # Source coordinates of both families, target coordinates, indices and the two output
        # arrays are outside the limit of the block grids.
        resident_bytes = len(self._source_x) * 32 + len(query) * (
            32 + 12 * self.dtype.itemsize + 12 * self.correction_dtype.itemsize
        )
        live_budget = max(0, psutil.virtual_memory().available // 2 - resident_bytes)
        scratch_bytes = min(self.max_scratch_bytes - self.max_plan_bytes, live_budget)
        correction_bytes = min(self.max_correction_bytes, live_budget // 2)
        if scratch_bytes < self._minimum_field_bytes or correction_bytes < 1024:
            raise MemoryError(
                "available host memory cannot hold one unchanged cardinal FFT block and outputs"
            )
        with on_failure(self._forget_prepared_images):
            while True:
                try:
                    output = self._smooth(query, scratch_bytes)
                    break
                except MemoryError:
                    if scratch_bytes <= self._minimum_field_bytes:
                        raise
                # Retry only after the exception is gone, because its traceback keeps the FFT grids
                # and the partial output alive. The new attempt starts from zero.
                scratch_bytes = max(self._minimum_field_bytes, scratch_bytes // 2)
            output += self._correction(query, correction_bytes).astype(self.dtype)
            if not np.isfinite(output).all():
                raise NonFiniteSolutionError("nonfinite complete Gaussian host field")
        report = {"query_seconds": started.seconds}
        return output[:, :3], output[:, 3:].reshape(-1, 3, 3), report

    def _forget_prepared_images(self, _error: BaseException | None = None) -> None:
        """Forget the prepared images after a failed evaluation."""
        self._world_images = None

    def close(self) -> None:
        """Refuse further use; the field holds no device storage."""
        if not self.closed:
            self._check_context()
            self._world_images = None
            self.closed = True
