"""Global integrals of the particle flow: energy, enstrophy, helicity, strength and impulses."""

from collections import deque
import math
from typing import TYPE_CHECKING, Any, NamedTuple

import h5py
import numpy as np
import taichi as ti

from openonda.core.clock import time_tolerance
from openonda.core.log_style import StepLog

from ..kernels.base import make_device_vortex_kernels
from ..kernels.registry import kernel_definition
from ..numerics.fourier_integrals import (
    CartesianGrid,
    FourierIntegrals,
    _grid_for_particles,
    gaussian_fourier_integrals,
)
from ..numerics.moments import particle_moments
from ..numerics.pair_integrals import create_pair_integrals
from .induction.base import TaichiDataType

if TYPE_CHECKING:
    from ..particles.container import Particles

# Particle count above which Gaussian particles are integrated on a lattice instead of in pairs.
_DIRECT_INTEGRAL_PARTICLE_LIMIT = 10_000
# Host memory in bytes per node of the zero-padded lattice (complex vector spectra and their work
# arrays), and the share of the available memory they may take.
_FOURIER_BYTES_PER_NODE = 256
_FOURIER_MEMORY_SHARE = 0.25
# Room for growth in nodes per axis: of a new lattice, and the least before it grows by the factor.
_FOURIER_GRID_EXTRA_CELLS = 8
_FOURIER_GRID_MIN_SLACK = 4
_FOURIER_GRID_GROWTH = 1.25
_LATTICE_TOLERANCE = 1.0e-2  # cells; above the single-precision round-off of far positions
# Energies of two of these measurements have no common zero, so their difference is no rate.
_ENERGY_RATE_SOURCE = {
    "unbounded_energy": "free_space_fft_energy_backward_difference",
    "periodic_fourier_energy": "periodic_fourier_energy_backward_difference",
}


def _available_host_bytes() -> int:
    """Return the available host memory from /proc/meminfo, or 16 GiB where it cannot be read."""
    try:
        with open("/proc/meminfo") as stream:
            for line in stream:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 16 * 1024**3


class _EnergySample(NamedTuple):
    """Kinetic energy in m^5/s^2 at a time in s, and how it was measured."""

    time: float
    energy: float
    measurement: str


class _HostParticles(NamedTuple):
    """Particle fields in double precision on the host."""

    position: np.ndarray
    vortex_strength: np.ndarray
    core_radius: np.ndarray
    particle_volume: np.ndarray
    effective_viscosity: np.ndarray


class ParticleFieldEvaluation:
    """Integrals over the flow that the particles represent.

    Up to 10,000 particles are integrated in pairs, for the unbounded flow. More Gaussian particles
    are integrated on a lattice: for the unbounded flow when all have the same core radius and
    viscosity, else for a periodic box around them.

    Parameters
    ----------
    particle_kernel : str, default='gaussian'
        Vorticity distribution of a particle.
    accumulator_dtype : taichi data type, default=ti.f32
        Precision of the sums over pairs.
    logger : StepLog or None, default=None
        Receives the warning about a lattice that does not fit the memory.
    """

    def __init__(
        self,
        particle_kernel: str = "gaussian",
        accumulator_dtype: TaichiDataType = ti.f32,
        logger: StepLog | None = None,
    ) -> None:
        self.particle_kernel = particle_kernel.lower()
        self._logger = logger or StepLog.disabled()
        self._pair_integrals = create_pair_integrals(
            make_device_vortex_kernels(self.particle_kernel, accumulator_dtype),
            gaussian=self.particle_kernel == "gaussian",
            dtype=accumulator_dtype,
        )
        # The energy rate is the difference of the last two samples
        self._energy_samples: deque[_EnergySample] = deque(maxlen=2)
        # Lattice of the periodic box. It moves with the particles and keeps its spacing and shape
        # from sample to sample, because each lattice has its own discretization error.
        self._fourier_grid: CartesianGrid | None = None

    def compute_flow_integrals(self, particles: "Particles", time: float) -> dict[str, Any]:
        """Return the integrals of the present particles, all per unit density.

        Parameters
        ----------
        particles : Particles
            Particles with their effective viscosity.
        time : float
            Time in s of their state, for the energy rate.

        Returns
        -------
        dict[str, Any]
            ``total_kinetic_energy``
                ``0.5 integral(|u|^2)`` in m^5/s^2.
            ``energy_measurement``
                Definition of this energy: ``unbounded_energy``, ``periodic_fourier_energy``,
                ``empty_particle_field`` or ``not_evaluated_grid_too_large``.
            ``total_helicity``
                ``integral(u . omega)`` in m^4/s^2.
            ``total_enstrophy``, ``test_filtered_enstrophy``
                ``integral(|omega|^2)`` in m^3/s^2, without a factor 1/2, and the same behind a
                filter of twice the particle spacing.
            ``viscous_kinetic_energy_rate``, ``kinetic_energy_rate``
                Energy rate in m^5/s^3 from the viscosity, and from the last two samples.
            ``kinetic_energy_rate_source``
                How the second one was obtained.
            ``vortex_strength_magnitude_sum``, ``net_vortex_strength``
                ``sum(|Gamma|)`` and ``sum(Gamma)`` in m^3/s.
            ``linear_impulse``, ``angular_impulse``
                In m^4/s and m^5/s.
        """
        count = len(particles)
        moments = particle_moments(
            particles.position_cpu(),
            particles.vortex_strength_cpu(),
            particles.core_radius_cpu(),
            angular_core_coefficient=kernel_definition(
                self.particle_kernel
            ).angular_core_coefficient,
        )
        if count == 0:
            integrals = _unavailable_integrals(0.0, "empty_particle_field")
        elif count > _DIRECT_INTEGRAL_PARTICLE_LIMIT and self.particle_kernel == "gaussian":
            integrals = self._lattice_integrals(particles, time)
        else:
            integrals = self._direct_integrals(particles, time)
        return {
            **integrals,
            "vortex_strength_magnitude_sum": moments.magnitude_sum,
            "net_vortex_strength": moments.vortex_strength,
            "linear_impulse": moments.linear_impulse,
            "angular_impulse": moments.angular_impulse,
        }

    def _direct_integrals(self, particles: "Particles", time: float) -> dict[str, Any]:
        """Return the integrals from the sum over all pairs of particles."""
        energy, helicity, enstrophy, test_filtered_enstrophy, viscous_rate = (
            float(value)
            for value in self._pair_integrals(
                particles.position,
                particles.vortex_strength,
                particles.core_radius,
                particles.particle_volume,
                particles.effective_viscosity,
                len(particles),
            )
        )
        self._record_energy(time, energy, "unbounded_energy")
        rate, source = self._energy_rate(), "direct_energy_backward_difference"
        if rate is None:
            rate, source = viscous_rate, "direct_transition_viscous_rate"
        return {
            "total_kinetic_energy": energy,
            "energy_measurement": "unbounded_energy",
            "total_helicity": helicity,
            "total_enstrophy": enstrophy,
            "test_filtered_enstrophy": test_filtered_enstrophy,
            "viscous_kinetic_energy_rate": viscous_rate,
            "kinetic_energy_rate": rate,
            "kinetic_energy_rate_source": source,
        }

    # Lattice

    def _lattice_integrals(self, particles: "Particles", time: float) -> dict[str, Any]:
        """Return the integrals from the Fourier transform of a lattice."""
        cloud = _HostParticles(
            *(
                getattr(particles, f"{name}_cpu")().astype(np.float64)
                for name in _HostParticles._fields
            )
        )
        spacing = float(np.median(np.cbrt(cloud.particle_volume)))
        shape = _grid_for_particles(cloud.position, spacing).shape
        needed = math.prod(2.0 * size for size in shape) * _FOURIER_BYTES_PER_NODE
        allowed = _FOURIER_MEMORY_SHARE * _available_host_bytes()
        if needed > allowed:
            self._logger.warning(
                "Energy, helicity and enstrophy are not evaluated: the lattice of the flow "
                "integrals does not fit the host memory",
                ("needed", needed / 1024**3, "GiB"),
                ("allowed", allowed / 1024**3, "GiB"),
            )
            return _unavailable_integrals(math.nan, "not_evaluated_grid_too_large")

        uniform = np.ptp(cloud.core_radius) == 0.0 and np.ptp(cloud.effective_viscosity) == 0.0
        if uniform:
            grid = self._fit_fourier_grid(
                cloud.position, spacing, vortex_strength=cloud.vortex_strength
            )
            integrals = gaussian_fourier_integrals(*cloud, grid=grid, free_space=True)
            rate, source = self._continued_energy_rate(time, integrals)
        else:
            integrals, rate, source = self._periodic_integrals(cloud, spacing, time)
        if rate is None:
            rate, source = integrals.viscous_kinetic_energy_rate, "fourier_transition_viscous_rate"
        return {
            "total_kinetic_energy": integrals.total_kinetic_energy,
            "energy_measurement": integrals.energy_measurement,
            "total_helicity": integrals.total_helicity,
            "total_enstrophy": integrals.total_enstrophy,
            "test_filtered_enstrophy": integrals.test_filtered_enstrophy,
            "viscous_kinetic_energy_rate": integrals.viscous_kinetic_energy_rate,
            "kinetic_energy_rate": rate,
            "kinetic_energy_rate_source": source,
        }

    def _periodic_integrals(
        self, cloud: _HostParticles, spacing: float, time: float
    ) -> tuple[FourierIntegrals, float | None, str]:
        """Return the integrals of the periodic box, and the energy rate with its source.

        The rate is None when no earlier sample used the same lattice.
        """
        position, strength = cloud.position, cloud.vortex_strength
        previous, rate, source = self._fourier_grid, None, ""
        if previous is None:
            grid = self._fit_fourier_grid(position, spacing, vortex_strength=strength)
        else:
            spacing, shape = previous.spacing, np.array(previous.shape)
            required = np.array(_grid_for_particles(position, spacing).shape)
            growing = shape - required < _FOURIER_GRID_MIN_SLACK
            if np.all(required <= shape):
                grid = self._fit_fourier_grid(position, spacing, shape, strength)
                integrals = gaussian_fourier_integrals(*cloud, grid=grid)
                rate, source = self._continued_energy_rate(time, integrals)
                if not np.any(growing):
                    self._fourier_grid = grid
                    return integrals, rate, source
                # The rate up to this time is that of the old lattice, the next one starts from
                # the energy on the new lattice
                source = "fourier_grid_transition_backward_difference"
            # Only the axes along which the wake grows, to keep the memory small
            enlarged = np.maximum(
                required + _FOURIER_GRID_EXTRA_CELLS,
                np.ceil(_FOURIER_GRID_GROWTH * shape).astype(np.int64),
            )
            grid = self._fit_fourier_grid(
                position, spacing, np.where(growing, enlarged, shape), strength
            )
        integrals = gaussian_fourier_integrals(*cloud, grid=grid)
        self._fourier_grid = grid
        self._record_energy(time, integrals.total_kinetic_energy, integrals.energy_measurement)
        return integrals, rate, source

    @staticmethod
    def _fit_fourier_grid(
        position: np.ndarray,
        spacing: float,
        shape: np.ndarray | None = None,
        vortex_strength: np.ndarray | None = None,
    ) -> CartesianGrid:
        """Return a lattice around the particles, centered at the middle of their strength.

        ``shape`` keeps a given number of nodes per axis; by default the lattice has room to grow.
        """
        required_shape = np.asarray(_grid_for_particles(position, spacing).shape, dtype=np.int64)
        if shape is None:
            fitted_shape = required_shape + _FOURIER_GRID_EXTRA_CELLS
        else:
            fitted_shape = np.asarray(shape, dtype=np.int64)
            if np.any(fitted_shape < required_shape):
                raise ValueError("the lattice of the flow integrals is too small for the particles")
        if vortex_strength is None:
            center = 0.5 * (position.min(axis=0) + position.max(axis=0))
        else:
            weights = np.linalg.norm(vortex_strength, axis=1)
            center = (
                np.average(position, axis=0, weights=weights)
                if float(weights.sum()) > 0.0
                else position.mean(axis=0)
            )
        desired_origin = center - 0.5 * (fitted_shape - 1) * spacing
        # The deposit of every particle reaches one node before and two nodes after it
        lower_bound = position.max(axis=0) - (fitted_shape - 2.000001) * spacing
        upper_bound = position.min(axis=0) - spacing
        origin = np.minimum(np.maximum(desired_origin, lower_bound), upper_bound)
        # Particles regenerated on a lattice go onto the nodes: the deposit is then exact, while
        # between nodes it smooths the smallest scales by an amount that varies with the phase.
        cells = (position - position[0]) / spacing
        on_lattice = np.all(np.abs(cells - np.rint(cells)) < _LATTICE_TOLERANCE, axis=1)
        if 2 * np.count_nonzero(on_lattice) > len(position):
            phase = (position[0] - origin) / spacing
            origin = origin + (phase - np.rint(phase)) * spacing
            origin = np.where(origin > upper_bound, origin - spacing, origin)
            origin = np.where(origin < lower_bound, origin + spacing, origin)
        nx, ny, nz = (int(size) for size in fitted_shape)
        return CartesianGrid(origin.astype(np.float64), float(spacing), (nx, ny, nz))

    # Energy rate

    def _record_energy(self, time: float, energy: float, measurement: str) -> None:
        """Append an energy sample; a second one of the same time replaces the first."""
        samples = self._energy_samples
        if samples and abs(samples[-1].time - time) <= time_tolerance(time):
            samples.pop()
        samples.append(_EnergySample(time, energy, measurement))

    def _energy_rate(self) -> float | None:
        """Return the energy rate between the last two samples in m^5/s^3.

        The first sample has the rate zero. None when the two samples measure different energies.
        """
        if len(self._energy_samples) < 2:
            return 0.0
        first, last = self._energy_samples
        if first.measurement != last.measurement:
            return None
        interval = last.time - first.time
        return (last.energy - first.energy) / interval if interval > 0.0 else 0.0

    def _continued_energy_rate(
        self, time: float, integrals: FourierIntegrals
    ) -> tuple[float | None, str]:
        """Record an energy measured as the one before; return the rate and its source."""
        measurement = integrals.energy_measurement
        self._record_energy(time, integrals.total_kinetic_energy, measurement)
        return self._energy_rate(), _ENERGY_RATE_SOURCE[measurement]

    # Restart

    def write_restart(self, group: h5py.Group) -> None:
        """Store the energy samples and the lattice, on which the next energy rate depends."""
        samples = self._energy_samples
        group.create_dataset("time", data=np.array([s.time for s in samples], dtype=np.float64))
        group.create_dataset(
            "total_kinetic_energy", data=np.array([s.energy for s in samples], dtype=np.float64)
        )
        group.create_dataset(
            "measurement", data=[s.measurement for s in samples], dtype=h5py.string_dtype()
        )
        grid = self._fourier_grid
        if grid is not None:
            group.attrs["fourier_grid_origin"] = np.asarray(grid.origin, dtype=np.float64)
            group.attrs["fourier_grid_spacing"] = grid.spacing
            group.attrs["fourier_grid_shape"] = np.asarray(grid.shape, dtype=np.int64)

    def restore_restart(self, group: h5py.Group) -> None:
        """Continue from the state that :meth:`write_restart` has stored."""
        columns = (
            group["time"][()].tolist(),
            group["total_kinetic_energy"][()].tolist(),
            group["measurement"].asstr()[()].tolist(),
        )
        self._energy_samples.clear()
        self._energy_samples.extend(_EnergySample(*sample) for sample in zip(*columns, strict=True))
        self._fourier_grid = None
        if "fourier_grid_origin" in group.attrs:
            nx, ny, nz = (int(size) for size in group.attrs["fourier_grid_shape"])
            self._fourier_grid = CartesianGrid(
                origin=np.asarray(group.attrs["fourier_grid_origin"], dtype=np.float64),
                spacing=float(group.attrs["fourier_grid_spacing"]),
                shape=(nx, ny, nz),
            )


def _unavailable_integrals(value: float, reason: str) -> dict[str, Any]:
    """Return ``value`` for every integral that needs the velocity, with the reason."""
    return {
        "total_kinetic_energy": value,
        "energy_measurement": reason,
        "total_helicity": value,
        "total_enstrophy": value,
        "test_filtered_enstrophy": value,
        "viscous_kinetic_energy_rate": value,
        "kinetic_energy_rate": value,
        "kinetic_energy_rate_source": reason,
    }


__all__ = ["ParticleFieldEvaluation"]
