"""Relaxation of the divergence of the vorticity field of Gaussian particles.

The particle vorticity ``B Gamma`` is a sum of Gaussian blobs and in general not divergence-free,
while the vorticity of the velocity it induces is its divergence-free part ``P B Gamma``. The
relaxation solves for the strength change that moves the first towards the second,

    K delta = G (P B Gamma - B Gamma),    K = G B,

with ``B`` the reconstruction on a lattice (M4' deposit and Gaussian convolution), ``G`` its
transpose and ``P`` the Helmholtz projection.

Overlapping blobs make ``K`` nearly singular, so the solution is regularized, and it is sought among
the changes that leave the total strength and both impulses as they are. A multiple of the
moment-preserving part of the strength then restores the kinetic energy. The remaining changes of
the flow integrals are checked against the limits of the configuration; a proposal that exceeds
one is repeated with a smaller amplitude.

Between free-slip planes the lattice spans one image period in z and holds every particle image.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from itertools import count
from math import prod

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse.linalg import LinearOperator, cg

from openonda.core.m4_kernel import m4_axis_weights
from openonda.core.slip_slab_images import AXIAL_PARITY, slab_period_images

from ..config.divergence_relaxation import DivergenceRelaxationConfig
from ..numerics.fourier_integrals import (
    FourierIntegrals,
    _grid_for_particles,
    gaussian_fourier_integrals,
)
from ..numerics.helmholtz import helmholtz_project, projection_padding
from ..numerics.moments import (
    MomentConstraint,
    ParticleMoments,
    impulse_scales,
    invariant_rows,
    particle_moments,
)

_EPS = np.finfo(float).eps
_TINY = np.finfo(float).tiny
# Halvings of the moment restoration, of the correction and of a sweep before a proposal fails.
_MAX_HALVINGS = 8
_MAX_CORE_RADIUS_SPREAD = 0.25  # of the mean core radius: the lattice has one blob width


class DivergenceRelaxationError(RuntimeError):
    """A relaxation that no admissible amplitude makes acceptable.

    Parameters
    ----------
    message : str
        Explanation for the user.
    check : str or None
        Name of the limit that rejected the proposal, or None for an error that a smaller
        amplitude cannot cure.
    """

    def __init__(self, message: str, *, check: str | None = None) -> None:
        super().__init__(message)
        self.check = check


@dataclass(frozen=True)
class DivergenceRelaxationResult:
    """Accepted strengths and the size of the change.

    Attributes
    ----------
    vortex_strength : ndarray, shape (N, 3)
        Relaxed strengths in m^3/s.
    projection_sweeps : int
        Number of successive relaxations.
    final_residual_ratio : float
        Norm of the divergence residual after the relaxation over that before it.
    correction_norm_relative : float
        Norm of the strength change over that of the strength.
    """

    vortex_strength: np.ndarray
    projection_sweeps: int
    final_residual_ratio: float
    correction_norm_relative: float


class GaussianParticleGridOperator:
    """Blob vorticity of particle strengths on a lattice, and its values at the particles.

    Parameters
    ----------
    position : ndarray, shape (N, 3)
        Particle centres in m.
    core_radius : ndarray, shape (N,)
        Core radii in m. The lattice field uses their root mean square, weighted with ``weight``.
    weight : ndarray, shape (N,)
        Weights of the particles in the common core radius, for instance ``|Gamma|``.
    spacing : float
        Lattice spacing in m.
    slip_slab : tuple[float, float] or None
        Free-slip planes ``(z_min, z_max)`` in m. The lattice then spans one image period in z.
        Deposits include the reflected particles; values are gathered at the particles alone.

    Raises
    ------
    DivergenceRelaxationError
        If the core radii differ by more than a quarter of their mean.
    """

    def __init__(
        self,
        position: np.ndarray,
        core_radius: np.ndarray,
        weight: np.ndarray,
        *,
        spacing: float,
        slip_slab: tuple[float, float] | None = None,
    ) -> None:
        spread = float(np.ptp(core_radius)) / max(float(core_radius.mean()), _TINY)
        if spread > _MAX_CORE_RADIUS_SPREAD:
            raise DivergenceRelaxationError(
                "divergence relaxation reconstructs all particles with one core radius, but the "
                f"core radii differ by {spread:.3g} of their mean, beyond the admissible "
                f"{_MAX_CORE_RADIUS_SPREAD}",
                check="heterogeneous core width",
            )
        weight_sum = float(weight.sum(dtype=np.float64))
        if weight_sum > 0.0:
            variance = np.sum(weight * core_radius * core_radius, dtype=np.float64) / weight_sum
        else:
            variance = np.mean(core_radius * core_radius)
        smoothing_radius = float(np.sqrt(variance))
        # The filter takes a standard deviation in cells; the blob exp(-r^2/sigma^2) has sigma/sqrt(2)
        self._filter_width = smoothing_radius / (np.sqrt(2.0) * spacing)
        self.spacing = spacing
        self.slip_slab = slip_slab
        self.count = len(position)

        padding = int(np.ceil(4.0 * smoothing_radius / spacing)) + 3
        lattice = _grid_for_particles(position, spacing, padding=padding, slip_slab=slip_slab)
        self.shape = lattice.shape
        if slip_slab is not None:
            position = slab_period_images(position, np.zeros_like(position), slip_slab)[0]
        coordinates = (position - lattice.origin) / spacing
        base = np.floor(coordinates).astype(np.int64)
        weight_x, weight_y, weight_z = m4_axis_weights(coordinates - base)
        # Node numbers and weights of the 4 x 4 x 4 nodes around every particle, shape (N, 64)
        ix, iy, iz = (base[:, axis, None] + np.arange(-1, 3) for axis in range(3))
        _, ny, nz = self.shape
        if slip_slab is not None:
            iz = np.mod(iz, nz)
        nodes = (ix[:, :, None, None] * ny + iy[:, None, :, None]) * nz + iz[:, None, None, :]
        weights = (weight_x[:, :, None] * weight_y[:, None, :])[..., None] * (
            weight_z[:, None, None, :]
        )
        self._nodes = nodes.reshape(-1, 64).astype(np.int32)
        self._weights = weights.reshape(-1, 64)

    def scatter(self, vortex_strength: np.ndarray) -> np.ndarray:
        """Return the M4' deposit of the strengths on the lattice, shape (nx, ny, nz, 3)."""
        if self.slip_slab is not None:
            vortex_strength = np.concatenate((vortex_strength, vortex_strength * AXIAL_PARITY))
        deposits = [
            np.bincount(
                self._nodes.ravel(),
                weights=(self._weights * vortex_strength[:, axis, None]).ravel(),
                minlength=prod(self.shape),
            )
            for axis in range(3)
        ]
        return np.stack([deposit.reshape(self.shape) for deposit in deposits], axis=-1)

    def smooth(self, field: np.ndarray) -> np.ndarray:
        """Return the blob vorticity in 1/s of a deposit in m^3/s."""
        mode = ["constant", "constant", "constant" if self.slip_slab is None else "grid-wrap"]
        components = [
            gaussian_filter(field[..., axis], self._filter_width, mode=mode, truncate=4.0)
            / self.spacing**3
            for axis in range(3)
        ]
        return np.stack(components, axis=-1)

    def gather(self, field: np.ndarray) -> np.ndarray:
        """Return a lattice field at the particles, with the weights of the deposit."""
        nodes, weights = self._nodes[: self.count], self._weights[: self.count]
        return np.stack(
            [np.sum(field[..., axis].ravel()[nodes] * weights, axis=1) for axis in range(3)],
            axis=1,
        )

    def apply(self, vortex_strength: np.ndarray) -> np.ndarray:
        """Return the blob vorticity in 1/s at the particles, shape (N, 3)."""
        return self.gather(self.smooth(self.scatter(vortex_strength)))

    def relaxation_residual(self, vortex_strength: np.ndarray) -> np.ndarray:
        """Return the divergence-free part minus the blob vorticity at the particles, in 1/s."""
        blob_field = self.smooth(self.scatter(vortex_strength))
        padding = projection_padding(self.shape, periodic_z=self.slip_slab is not None)
        projected = helmholtz_project(np.pad(blob_field, (*padding, (0, 0))), self.spacing)
        inner = tuple(
            slice(low, low + size) for (low, _), size in zip(padding, self.shape, strict=True)
        )
        return self.gather(projected[inner]) - self.gather(blob_field)


class _SweepState:
    """One strength field and the quantities that all proposals of a sweep share."""

    def __init__(
        self,
        position: np.ndarray,
        vortex_strength: np.ndarray,
        core_radius: np.ndarray,
        particle_volume: np.ndarray,
        *,
        spacing: float,
        slip_slab: tuple[float, float] | None,
    ) -> None:
        self.position = position
        self.vortex_strength = vortex_strength
        self.core_radius = core_radius
        self.particle_volume = particle_volume
        self.spacing = spacing
        self.slip_slab = slip_slab
        self.norm = max(float(np.linalg.norm(vortex_strength)), _TINY)
        self.moments = self.moments_of(vortex_strength)
        self.constraint = MomentConstraint(
            invariant_rows(position, core_radius, slip_slab=slip_slab is not None), particle_volume
        )
        self.operator = GaussianParticleGridOperator(
            position,
            core_radius,
            np.linalg.norm(vortex_strength, axis=1),
            spacing=spacing,
            slip_slab=slip_slab,
        )
        residual = self.operator.relaxation_residual(vortex_strength)
        self.residual_norm = float(np.linalg.norm(residual))
        self.blob_norm = float(np.linalg.norm(self.operator.apply(vortex_strength)))
        # Solutions of the linear system, by the number of halvings of the moment restoration
        self.divergence_corrections: dict[int, np.ndarray] = {}

    def moments_of(self, vortex_strength: np.ndarray) -> ParticleMoments:
        """Return the moments of other strengths on these particles."""
        return particle_moments(
            self.position,
            vortex_strength,
            self.core_radius,
            slip_slab=self.slip_slab is not None,
        )

    def integrals_of(self, vortex_strength: np.ndarray) -> FourierIntegrals:
        """Return energy, enstrophy and helicity of other strengths on these particles."""
        return gaussian_fourier_integrals(
            self.position,
            vortex_strength,
            self.core_radius,
            self.particle_volume,
            spacing=self.spacing,
            slip_slab=self.slip_slab,
        )

    @cached_property
    def integrals(self) -> FourierIntegrals:
        """Energy, enstrophy and helicity of this field."""
        return self.integrals_of(self.vortex_strength)

    @cached_property
    def energy_direction(self) -> np.ndarray | None:
        """Moment-preserving part of the strength in m^3/s, scaled to the norm of the strength.

        None when that part is round-off: the strength of a uniform ring, for instance, is a
        combination of its own moment rows, and no rescaling of it keeps the moments.
        """
        constraint, sqrt_volume = self.constraint, self.constraint.sqrt_volume
        direction = constraint.neutral_change(self.vortex_strength / sqrt_volume)
        direction_norm = float(np.linalg.norm(direction))
        if direction_norm <= np.sqrt(_EPS) * self.norm:
            return None
        # Scaling up amplifies the round-off left in the moments; projecting again removes it.
        direction *= self.norm / direction_norm
        return constraint.neutral_change(direction / sqrt_volume)

    def moment_change(self, target: ParticleMoments | None) -> np.ndarray:
        """Return the change of the nine invariants that leads to ``target``; None keeps them."""
        if target is None:
            return np.zeros(9)
        return target.invariants - self.moments.invariants

    def divergence_correction(
        self, vortex_strength: np.ndarray, config: DivergenceRelaxationConfig
    ) -> np.ndarray:
        """Return the regularized, moment-preserving change that reduces the residual of a field."""
        constraint, sqrt_volume = self.constraint, self.constraint.sqrt_volume

        def matrix_vector(flat: np.ndarray) -> np.ndarray:
            scaled = constraint.without_moments(flat.reshape(-1, 3))
            applied = sqrt_volume * self.operator.apply(sqrt_volume * scaled)
            return (constraint.without_moments(applied) + config.regularization * scaled).ravel()

        residual = self.operator.relaxation_residual(vortex_strength)
        size = residual.size
        solution, info = cg(
            LinearOperator((size, size), matvec=matrix_vector, dtype=np.float64),
            constraint.without_moments(sqrt_volume * residual).ravel(),
            rtol=config.solver_relative_tolerance,
            atol=0.0,
            maxiter=config.max_iterations,
        )
        if info != 0:
            raise DivergenceRelaxationError(
                "the linear solve of the divergence relaxation did not converge in "
                f"{config.max_iterations} iterations"
            )
        return constraint.neutral_change(solution.reshape(-1, 3))

    def restore_energy(self, candidate: np.ndarray, correction: np.ndarray) -> np.ndarray:
        """Return ``candidate`` with the kinetic energy of this field.

        The energy is quadratic in the strength, so along the direction d it is exactly
        E(c + m d) = E(c) + b m + a m^2. Without a direction the candidate returns as it is, and
        the energy limit judges it.
        """
        direction = self.energy_direction
        if direction is None:
            return candidate
        energy, plus, minus = (
            self.integrals_of(strength).total_kinetic_energy
            for strength in (candidate, candidate + direction, candidate - direction)
        )
        roots = np.roots(
            (
                0.5 * (plus + minus) - energy,
                0.5 * (plus - minus),
                energy - self.integrals.total_kinetic_energy,
            )
        )
        real_roots = [
            float(root.real) for root in roots if np.isfinite(root) and abs(root.imag) <= 1e-10
        ]
        if not real_roots:
            raise DivergenceRelaxationError(
                "no moment-preserving change restores the kinetic energy",
                check="kinetic-energy restoration",
            )
        return self.vortex_strength + (correction + min(real_roots, key=abs) * direction)


def _relative_transfers(
    before: FourierIntegrals, after: FourierIntegrals, order: str = ""
) -> list[float]:
    """Return the relative changes of energy, enstrophy and helicity.

    The scale of the helicity is its upper bound, the square root of 4 times energy times enstrophy.
    """
    names = [f"{order}total_{name}" for name in ("kinetic_energy", "enstrophy", "helicity")]
    energy, enstrophy, helicity = (getattr(before, name) for name in names)
    scales = (
        max(abs(energy), _TINY),
        max(abs(enstrophy), _TINY),
        np.sqrt(max(2.0 * abs(energy) * abs(enstrophy), _TINY)),
    )
    return [
        (getattr(after, name) - value) / scale
        for name, value, scale in zip(names, (energy, enstrophy, helicity), scales, strict=True)
    ]


def _check_moments(
    before: _SweepState, relaxed: np.ndarray, moment_change: np.ndarray
) -> ParticleMoments:
    """Return the moments of ``relaxed``; raise if they changed by other than ``moment_change``."""
    moments = before.moments_of(relaxed)
    errors = np.linalg.norm(
        (moments.invariants - (before.moments.invariants + moment_change)).reshape(3, 3), axis=1
    )
    scales = (
        before.moments.magnitude_sum,
        *impulse_scales(before.position, before.vortex_strength, before.core_radius),
    )
    names = ("total strength", "linear impulse", "angular impulse")
    for name, error, scale in zip(names, errors, scales, strict=True):
        allowance = 4096.0 * _EPS * max(scale, _TINY)
        if error > allowance:
            raise DivergenceRelaxationError(
                f"divergence relaxation changed the {name} by {error:.3e}, beyond its round-off "
                f"allowance {allowance:.3e}"
            )
    return moments


def _changes(
    before: _SweepState,
    relaxed: np.ndarray,
    moments: ParticleMoments,
    config: DivergenceRelaxationConfig,
    residual_limit: float,
) -> Iterator[tuple[str, float, float]]:
    """Yield the name, value and limit of every change, the cheapest to evaluate first."""
    yield (
        "correction norm",
        float(np.linalg.norm(relaxed - before.vortex_strength) / before.norm),
        config.max_correction_norm,
    )
    residual_ratio = 0.0
    if before.residual_norm > _TINY:
        residual = before.operator.relaxation_residual(relaxed)
        residual_ratio = float(np.linalg.norm(residual) / before.residual_norm)
    yield "residual ratio", residual_ratio, residual_limit

    after = before.integrals_of(relaxed)
    transfers = _relative_transfers(before.integrals, after)
    previous_transfers = _relative_transfers(before.integrals, after, order="previous_order_")
    names = ("kinetic-energy", "enstrophy", "helicity")
    limits = (
        config.total_kinetic_energy_tolerance,
        config.total_enstrophy_tolerance,
        config.total_helicity_tolerance,
    )
    for name, transfer, limit in zip(names, transfers, limits, strict=True):
        yield f"{name} transfer", abs(transfer), limit
    magnitude_sum = before.moments.magnitude_sum
    yield (
        "strength-magnitude transfer",
        abs(moments.magnitude_sum - magnitude_sum) / max(magnitude_sum, _TINY),
        config.variation_tolerance,
    )
    for name, transfer, previous, limit in zip(
        names, transfers, previous_transfers, limits, strict=True
    ):
        yield (
            f"{name} spectral convergence",
            abs(transfer - previous),
            config.spectral_convergence_fraction * limit,
        )


def _audit(
    before: _SweepState,
    relaxed: np.ndarray,
    moment_change: np.ndarray,
    config: DivergenceRelaxationConfig,
    residual_limit: float,
    *,
    sweeps: int = 1,
) -> DivergenceRelaxationResult:
    """Return ``relaxed`` as a result, or raise with the first limit that it exceeds."""
    moments = _check_moments(before, relaxed, moment_change)
    values = {}
    for name, value, limit in _changes(before, relaxed, moments, config, residual_limit):
        if not np.isfinite(value) or value > limit:
            raise DivergenceRelaxationError(
                f"divergence-relaxation {name} {value:.3e} exceeds the admissible {limit:.3e}",
                check=name,
            )
        values[name] = value
    return DivergenceRelaxationResult(
        vortex_strength=relaxed,
        projection_sweeps=sweeps,
        final_residual_ratio=values["residual ratio"],
        correction_norm_relative=values["correction norm"],
    )


def _moment_correction(
    state: _SweepState, target: ParticleMoments | None, moment_change: np.ndarray
) -> np.ndarray:
    """Return the smallest strength change with ``moment_change``, or raise if none exists."""
    correction = state.constraint.smallest_change(moment_change)
    goal = state.moments if target is None else target
    scale = max(
        float(np.linalg.norm(moment_change)),
        *np.linalg.norm(goal.invariants.reshape(3, 3), axis=1),
        _TINY,
    )
    achieved = np.einsum("mpa,pa->m", state.constraint.rows, correction)
    if not np.allclose(achieved, moment_change, rtol=0.0, atol=4096.0 * _EPS * scale):
        raise DivergenceRelaxationError(
            "the particles cannot represent the target moments: too few of them, or all on a line"
        )
    return correction


def _sweep(
    state: _SweepState,
    config: DivergenceRelaxationConfig,
    target: ParticleMoments | None,
    residual_limit: float,
    first_amplitude: float,
) -> tuple[DivergenceRelaxationResult, float]:
    """Relax ``state`` once, with the largest amplitudes that pass every check.

    Returns the relaxed field and the restored fraction of the way to the ``target`` moments.
    Halves first the amplitude of the divergence correction, then that of the moment restoration.
    """
    last: DivergenceRelaxationError | None = None
    for halvings in range(_MAX_HALVINGS):
        restoration = 0.5**halvings
        moment_change = restoration * state.moment_change(target)
        moment_correction = _moment_correction(state, target, moment_change)
        moment_correction_norm = float(np.linalg.norm(moment_correction))
        admissible_norm = 0.9 * config.max_correction_norm * state.norm
        if moment_correction_norm > admissible_norm:
            last = DivergenceRelaxationError(
                "the restoration of the moments alone changes the strength by "
                f"{moment_correction_norm / state.norm:.3e}, beyond the admissible "
                f"{0.9 * config.max_correction_norm:.3e}",
                check="moment restoration",
            )
            continue
        round_off = 128.0 * _EPS
        if (
            state.residual_norm <= round_off * state.blob_norm
            and moment_correction_norm <= round_off * state.norm
        ):
            unchanged = DivergenceRelaxationResult(state.vortex_strength.copy(), 1, 0.0, 0.0)
            return unchanged, restoration

        if halvings not in state.divergence_corrections:
            state.divergence_corrections[halvings] = state.divergence_correction(
                state.vortex_strength + moment_correction, config
            )
        divergence_correction = state.divergence_corrections[halvings]
        full_amplitude = min(
            1.0,
            (admissible_norm - moment_correction_norm)
            / max(float(np.linalg.norm(divergence_correction)), _TINY),
        )
        for amplitude_halvings in range(_MAX_HALVINGS):
            amplitude = full_amplitude * (first_amplitude * 0.5**amplitude_halvings)
            correction = moment_correction + amplitude * divergence_correction
            try:
                relaxed = state.restore_energy(state.vortex_strength + correction, correction)
                result = _audit(state, relaxed, moment_change, config, residual_limit)
                return result, restoration
            except DivergenceRelaxationError as error:
                if error.check is None:
                    raise
                last = error
                if error.check == "residual ratio":
                    break  # a smaller correction leaves a larger residual
    raise DivergenceRelaxationError(
        f"no admissible amplitude of the divergence relaxation passes every check; last: {last}",
        check=last.check,
    )


def constrained_divergence_relaxation(
    position: np.ndarray,
    vortex_strength: np.ndarray,
    core_radius: np.ndarray,
    particle_volume: np.ndarray,
    config: DivergenceRelaxationConfig,
    *,
    target_moments: ParticleMoments | None = None,
    slip_slab: tuple[float, float] | None = None,
) -> DivergenceRelaxationResult:
    """Return strengths with a smaller divergence of the vorticity and the same flow integrals.

    One sweep may not reach ``config.max_residual_ratio`` within the limits. Further sweeps then
    start from the last field, and their result is checked against the original one.

    Parameters
    ----------
    position, vortex_strength : ndarray, shape (N, 3)
        Particle centres in m and strengths in m^3/s.
    core_radius, particle_volume : ndarray, shape (N,)
        Core radii in m and volumes in m^3.
    config : DivergenceRelaxationConfig
        Lattice spacing and limits; the schedule is not read.
    target_moments : ParticleMoments or None
        Moments to restore; None keeps those of the given field.
    slip_slab : tuple[float, float] or None
        Free-slip planes ``(z_min, z_max)`` in m.

    Raises
    ------
    DivergenceRelaxationError
        If no amplitude passes every check of the configuration.
    """
    if config.grid_spacing is None:
        raise ValueError("divergence relaxation requires a grid_spacing")
    position = np.asarray(position, dtype=np.float64)
    core_radius = np.asarray(core_radius, dtype=np.float64)

    def sweep_state(strength: np.ndarray) -> _SweepState:
        return _SweepState(
            position,
            strength,
            core_radius,
            particle_volume,
            spacing=config.grid_spacing,
            slip_slab=slip_slab,
        )

    original = working = sweep_state(np.asarray(vortex_strength, dtype=np.float64))
    # Every sweep has to do its share of the reduction, or at least reduce the residual.
    sweep_limit = config.max_residual_ratio ** (1.0 / config.max_projection_sweeps)
    monotone_limit = np.nextafter(1.0, 0.0)
    unrestored = 1.0  # fraction of the way to the target moments still to go
    for sweep in count(1):
        full_sweep = last = None
        for halvings in range(_MAX_HALVINGS):
            try:
                candidate, restoration = _sweep(
                    working,
                    config,
                    target_moments,
                    sweep_limit if halvings == 0 else monotone_limit,
                    0.5**halvings,
                )
            except DivergenceRelaxationError as error:
                if error.check != "residual ratio":
                    raise
                last = error
                break
            if full_sweep is None:
                full_sweep = candidate, restoration
            if sweep == 1:
                if candidate.final_residual_ratio <= config.max_residual_ratio:
                    return candidate
                break
            restored = 1.0 - unrestored * (1.0 - restoration)
            try:
                return _audit(
                    original,
                    candidate.vortex_strength,
                    restored * original.moment_change(target_moments),
                    config,
                    config.max_residual_ratio,
                    sweeps=sweep,
                )
            except DivergenceRelaxationError as error:
                if error.check is None:
                    raise
                last = error
                if error.check == "residual ratio":
                    break
        if last is not None and (full_sweep is None or sweep == config.max_projection_sweeps):
            raise last
        candidate, restoration = full_sweep
        unrestored *= 1.0 - restoration
        working = sweep_state(candidate.vortex_strength)
