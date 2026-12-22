"""
On-particle field evaluation (ParticleFieldEvaluation): caches Taichi fields and
computes velocity/vorticity at particle and target points.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import taichi as ti

from ...core.clock import time_tolerance
from ..config.constants import MAX_N_PARTICLES
from ..kernels.registry import kernel_definition
from .induction.base import TaichiDataType

if TYPE_CHECKING:
    from ..numerics.fourier_integrals import CartesianGrid, FourierIntegrals
    from ..particles.container import Particles

_DIRECT_INTEGRAL_PARTICLE_LIMIT = 10_000
# Bytes of host memory per node of the zero-padded Fourier grid of the flow integrals (complex
# vector spectra and their work arrays), and the share of the available memory they may take
_FOURIER_BYTES_PER_NODE = 256
_FOURIER_MEMORY_SHARE = 0.25


def _available_host_bytes() -> int:
    """Available host memory in bytes from /proc/meminfo, or 16 GiB where it cannot be read."""
    try:
        with open("/proc/meminfo") as stream:
            for line in stream:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 16 * 1024**3


_FOURIER_GRID_EXTRA_CELLS = 8
_LATTICE_TOLERANCE = 1.0e-2  # cells; above the single-precision round-off of far positions
_FOURIER_GRID_MIN_SLACK = 4
# The helicity pair term divides by the cube of the separation (m); closer pairs add nothing.
_MINIMUM_SEPARATION = 1e-12
# Value of the Gaussian pair tensors at zero separation, times sigma^n.
_GAUSSIAN_TENSOR_ORIGIN = 1.0 / (np.pi**1.5)
# Taylor coefficients in rho^2 of the Gaussian energy and dissipation tensors, used
# for rho = r / sigma_e < 0.5 where the closed forms cancel.
_ENERGY_ISOTROPIC_SERIES = (
    1.0 / 3.0,
    -2.0 / 15.0,
    3.0 / 70.0,
    -2.0 / 189.0,
    5.0 / 2376.0,
    -1.0 / 2860.0,
    7.0 / 140400.0,
    -4307.0 / 691891200.0,
)
_ENERGY_RADIAL_SERIES = (
    1.0 / 15.0,
    -1.0 / 35.0,
    1.0 / 126.0,
    -1.0 / 594.0,
    1.0 / 3432.0,
    -1.0 / 23400.0,
    3769.0 / 691891200.0,
)
_DISSIPATION_ISOTROPIC_SERIES = (
    2.0 / 3.0,
    -4.0 / 5.0,
    3.0 / 7.0,
    -4.0 / 27.0,
    5.0 / 132.0,
    -1.0 / 130.0,
    7.0 / 5400.0,
    -1.0 / 5355.0,
)
_DISSIPATION_RADIAL_SERIES = (
    2.0 / 5.0,
    -2.0 / 7.0,
    1.0 / 9.0,
    -1.0 / 33.0,
    1.0 / 156.0,
    -1.0 / 900.0,
    1.0 / 6120.0,
)


@ti.func
def _series(x, coefficients: ti.template()):
    """Evaluate sum_k c_k x^k by Horner's rule."""
    value = coefficients[ti.static(len(coefficients) - 1)] * x
    for k in ti.static(range(len(coefficients) - 2, 0, -1)):
        value = x * (coefficients[k] + value)
    return coefficients[0] + value


@ti.func
def _gaussian_energy_tensor(r_sigma_e, sigma_e, g_val, zeta_val, accumulator: ti.template()):
    """Return the isotropic and radial parts of the Gaussian transverse Green tensor."""
    rho_sq = r_sigma_e * r_sigma_e
    isotropic = _GAUSSIAN_TENSOR_ORIGIN / (3.0 * sigma_e)
    radial = ti.cast(0.0, accumulator)
    if r_sigma_e < 0.5:
        isotropic = _GAUSSIAN_TENSOR_ORIGIN / sigma_e * _series(rho_sq, _ENERGY_ISOTROPIC_SERIES)
        radial = _GAUSSIAN_TENSOR_ORIGIN / (sigma_e**3) * _series(rho_sq, _ENERGY_RADIAL_SERIES)
    else:
        g_dimensionless = g_val * sigma_e
        zeta_dimensionless = zeta_val * sigma_e**3
        aux = (2.0 * rho_sq - 1.0) * g_dimensionless
        aux += 0.5 * zeta_dimensionless
        aux /= 4.0 * rho_sq
        isotropic = (g_dimensionless - aux) / sigma_e
        radial = (-g_dimensionless / rho_sq + 3.0 * aux / rho_sq) / (sigma_e * sigma_e * sigma_e)
    return isotropic, radial


@ti.func
def _gaussian_dissipation_tensor(r_sigma_e, sigma_e, zeta_val, q_val, accumulator: ti.template()):
    """Return the isotropic and radial parts of the projected Gaussian enstrophy tensor."""
    rho_sq = r_sigma_e * r_sigma_e
    isotropic = _GAUSSIAN_TENSOR_ORIGIN / (sigma_e**3) * (2.0 / 3.0)
    radial = ti.cast(0.0, accumulator)
    if r_sigma_e < 0.5:
        isotropic = (
            _GAUSSIAN_TENSOR_ORIGIN / (sigma_e**3) * _series(rho_sq, _DISSIPATION_ISOTROPIC_SERIES)
        )
        radial = (
            _GAUSSIAN_TENSOR_ORIGIN / (sigma_e**5) * _series(rho_sq, _DISSIPATION_RADIAL_SERIES)
        )
    else:
        zeta_dimensionless = zeta_val * sigma_e**3
        isotropic = (zeta_dimensionless - q_val / rho_sq / r_sigma_e) / (sigma_e**3)
        radial = (-zeta_dimensionless + 3.0 * q_val / (rho_sq * r_sigma_e)) / (sigma_e**5 * rho_sq)
    return isotropic, radial


@ti.data_oriented
class ParticleFieldEvaluation:
    """
    Manages all flow integral diagnostics for particle fields.

    This class provides GPU-accelerated computation of global flow quantities:
    - Energy metrics: kinetic energy and dissipation rates
    - Vorticity metrics: helicity, enstrophy, dissipation
    - Conservation quantities: total strength, impulses
    - Group analysis: vortex_centroids of vortex strength

    Direct pair integrals and uniform-core FFT energies use unbounded definitions.
    Variable-core Fourier audits carry a distinct periodic energy measurement tag.
    """

    def __init__(
        self,
        particle_kernel: str = "gaussian",
        max_n_particles: int = MAX_N_PARTICLES,
        accumulator_dtype: TaichiDataType = ti.f32,
    ):
        """
        Initialize particle field physics diagnostics.

        Parameters
        ----------
        particle_kernel
            Kernel type ("gaussian", "winckelmans", "super_gaussian")
        max_n_particles
            Maximum number of particles for field allocation
        accumulator_dtype
            Taichi dtype for accumulation (ti.f32 or ti.f64)
        """
        self.max_n_particles = max_n_particles
        self.particle_kernel = particle_kernel.lower()
        self.accumulator_dtype = accumulator_dtype

        self._initialize_result_fields()

        # Store (time, energy, measurement) triples
        self._energy_history: list[tuple[float, float, str]] = []
        # Retain a short audit trail.  dE/dt uses only the latest interval so
        # its sign is consistent with the two energy samples being reported.
        self._max_history_length = 7
        # Variable-core large clouds use a periodic Fourier diagnostic. Keep its lattice
        # spacing and particle-relative phase fixed between samples: rebuilding
        # a tight grid at every output makes the same particle field acquire a
        # different energy solely because the FFT box moved or changed shape.
        self._fourier_grid: CartesianGrid | None = None
        self._define_taichi_kernels()

    def _initialize_result_fields(self) -> None:
        """Initialize Taichi fields for storing diagnostic results on GPU."""
        # Results struct for flow integrals kernel - named fields eliminate
        # the 'Field index not int32' warning from integer literal indexing.
        _F = self.accumulator_dtype
        FlowIntegralsStruct = ti.types.struct(
            total_kinetic_energy=_F,
            total_helicity=_F,
            total_enstrophy=_F,
            test_filtered_enstrophy=_F,
            viscous_kinetic_energy_rate=_F,
            vortex_strength_magnitude_sum=_F,
            vortex_strength_x=_F,
            vortex_strength_y=_F,
            vortex_strength_z=_F,
            imp_x=_F,
            imp_y=_F,
            imp_z=_F,
            ang_x=_F,
            ang_y=_F,
            ang_z=_F,
        )
        self.total_quantities_results = FlowIntegralsStruct.field(shape=())

    def _resize_fields(self, required_size: int) -> None:
        """Validate that diagnostics fit the startup particle allocation."""
        if required_size <= 0:
            return
        if required_size > self.max_n_particles:
            raise ValueError(
                f"Diagnostics require {required_size} particles, but max_n_particles="
                f"{self.max_n_particles}. Increase Numerics.max_n_particles before "
                "constructing the solver."
            )

    # Taichi kernels

    def _define_taichi_kernels(self) -> None:
        """Define Taichi kernels based on the selected kernel type."""

        from ..kernels.base import make_device_vortex_kernels

        kernel_dict = make_device_vortex_kernels(self.particle_kernel, self.accumulator_dtype)

        kernel_functions = {
            "q_sigma": kernel_dict["q_"],
            "zeta_sigma": kernel_dict["zeta_"],
            "g_sigma": kernel_dict["g_"],
        }

        self._define_flow_integral_kernels(kernel_functions, kernel_dict)

    def _define_flow_integral_kernels(
        self, kernel_functions: dict[str, Callable], kernel_dict: dict[str, Callable]
    ) -> None:
        """Define the kernel of the total flow integrals."""

        g_ = kernel_functions["g_sigma"]
        q_ = kernel_functions["q_sigma"]
        zeta_ = kernel_functions["zeta_sigma"]
        angular_correction_func = kernel_dict["angular_impulse_correction_constant_"]
        use_physical_gaussian_energy = self.particle_kernel == "gaussian"
        _acc = self.accumulator_dtype

        @ti.func
        def reset_results(results: ti.template()):
            zero = ti.cast(0.0, _acc)
            results[None].total_kinetic_energy = zero
            results[None].total_helicity = zero
            results[None].total_enstrophy = zero
            results[None].test_filtered_enstrophy = zero
            results[None].viscous_kinetic_energy_rate = zero
            results[None].vortex_strength_magnitude_sum = zero
            results[None].vortex_strength_x = zero
            results[None].vortex_strength_y = zero
            results[None].vortex_strength_z = zero
            results[None].imp_x = zero
            results[None].imp_y = zero
            results[None].imp_z = zero
            results[None].ang_x = zero
            results[None].ang_y = zero
            results[None].ang_z = zero

        @ti.func
        def single_particle_integrals(
            position: ti.template(),
            vortex_strength: ti.template(),
            core_radius: ti.template(),
            results: ti.template(),
            i: ti.i32,
        ):
            """Add the strength, linear impulse and angular impulse of particle ``i``.

            The angular impulse carries the per-particle kernel correction
            A = (1/3) Sigma r_i x (r_i x Gamma_i) - (2/9) C Sigma sigma_i^2 Gamma_i, which
            stays inside the sum because the core radii vary.
            """
            str_i = vortex_strength[i]
            pos_i = position[i]
            # Sum of magnitudes Sigma |Gamma|, not |Sigma Gamma|.
            ti.atomic_add(results[None].vortex_strength_magnitude_sum, str_i.norm())
            ti.atomic_add(results[None].vortex_strength_x, str_i[ti.static(0)])
            ti.atomic_add(results[None].vortex_strength_y, str_i[ti.static(1)])
            ti.atomic_add(results[None].vortex_strength_z, str_i[ti.static(2)])
            # Linear impulse I = 0.5 Sigma r x Gamma.
            cross_product = pos_i.cross(str_i)
            ti.atomic_add(results[None].imp_x, cross_product[ti.static(0)] * 0.5)
            ti.atomic_add(results[None].imp_y, cross_product[ti.static(1)] * 0.5)
            ti.atomic_add(results[None].imp_z, cross_product[ti.static(2)] * 0.5)
            angular_contrib = pos_i.cross(pos_i.cross(str_i))
            correction_factor = ti.cast(
                (2.0 / 9.0) * angular_correction_func() * core_radius[i] ** 2, _acc
            )
            corrected = angular_contrib * (1.0 / 3.0) - correction_factor * str_i
            ti.atomic_add(results[None].ang_x, corrected[ti.static(0)])
            ti.atomic_add(results[None].ang_y, corrected[ti.static(1)])
            ti.atomic_add(results[None].ang_z, corrected[ti.static(2)])

        @ti.func
        def pair_integrals(
            position: ti.template(),
            vortex_strength: ti.template(),
            core_radius: ti.template(),
            particle_volume: ti.template(),
            viscosities_eff: ti.template(),
            i: ti.i32,
            j: ti.i32,
        ):
            """Return the energy, helicity, enstrophy, test-filtered enstrophy and
            viscous energy rate of the particle pair (i, j).

            Every quadratic integral of the blob field is a convolution of two blobs, so
            its kernel is evaluated at the convolved width sqrt(sigma_i^2 + sigma_j^2).
            This width is exact for the Gaussian and approximate for algebraic kernels.
            """
            str_i = vortex_strength[i]
            str_j = vortex_strength[j]
            r_ij = position[i] - position[j]
            r_mag = r_ij.norm()
            sigma_e = ti.sqrt(core_radius[i] * core_radius[i] + core_radius[j] * core_radius[j])
            r_sigma_e = r_mag / sigma_e
            zeta_val = zeta_(r_sigma_e) / sigma_e**3
            g_val = g_(r_sigma_e) / sigma_e
            q_val = q_(r_sigma_e)

            energy = ti.cast(0.0, _acc)
            if ti.static(use_physical_gaussian_energy):
                # Gaussian blobs use the transverse Green tensor, the norm of the
                # induced velocity; 1/2 omega psi also counts the longitudinal part.
                tensor = _gaussian_energy_tensor(r_sigma_e, sigma_e, g_val, zeta_val, _acc)
                energy = ti.cast(
                    0.5
                    * (
                        tensor[0] * str_i.dot(str_j) + tensor[1] * str_i.dot(r_ij) * str_j.dot(r_ij)
                    ),
                    _acc,
                )
            else:
                energy = ti.cast(g_val * str_j.dot(str_i) * 0.5, _acc)
            helicity = ti.cast(0.0, _acc)
            if r_mag > _MINIMUM_SEPARATION:
                helicity = ti.cast(q_val * r_ij.dot(str_i.cross(str_j)) / r_mag**3, _acc)
            # Test filter width 2 V^(1/3), twice the LES filter width, added to sigma_e.
            d_test = (
                2.0 * (particle_volume[i] ** (1.0 / 3.0) + particle_volume[j] ** (1.0 / 3.0)) * 0.5
            )
            sigma_t = ti.sqrt(sigma_e * sigma_e + d_test * d_test)
            zeta_test = zeta_(r_mag / sigma_t) / sigma_t**3
            enstrophy = ti.cast(zeta_val * str_i.dot(str_j), _acc)
            enstrophy_test = ti.cast(zeta_test * str_i.dot(str_j), _acc)
            pair_nu = ti.cast(0.5 * (viscosities_eff[i] + viscosities_eff[j]), _acc)
            dissipation = ti.cast(0.0, _acc)
            if ti.static(use_physical_gaussian_energy):
                # The viscous energy loss uses the projected vorticity |P omega|^2.
                tensor = _gaussian_dissipation_tensor(r_sigma_e, sigma_e, zeta_val, q_val, _acc)
                projected_enstrophy = tensor[0] * str_i.dot(str_j) + tensor[1] * str_i.dot(
                    r_ij
                ) * str_j.dot(r_ij)
                dissipation = -pair_nu * projected_enstrophy
            else:
                dissipation = -pair_nu * enstrophy
            return energy, helicity, enstrophy, enstrophy_test, dissipation

        @ti.kernel
        def compute_flow_integrals_kernel(
            position: ti.template(),
            vortex_strength: ti.template(),
            core_radius: ti.template(),
            particle_volume: ti.template(),
            viscosities_eff: ti.template(),
            results: ti.template(),
            n_particles_total: ti.i32,
        ):
            """Compute every flow integral of the unbounded particle field."""
            reset_results(results)
            for i in range(n_particles_total):
                single_particle_integrals(position, vortex_strength, core_radius, results, i)
            for i in range(n_particles_total):
                local = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0], dt=_acc)
                for j in range(n_particles_total):
                    local += ti.Vector(
                        pair_integrals(
                            position,
                            vortex_strength,
                            core_radius,
                            particle_volume,
                            viscosities_eff,
                            i,
                            j,
                        ),
                        dt=_acc,
                    )
                ti.atomic_add(results[None].total_kinetic_energy, local[0])
                ti.atomic_add(results[None].total_helicity, local[1])
                ti.atomic_add(results[None].total_enstrophy, local[2])
                ti.atomic_add(results[None].test_filtered_enstrophy, local[3])
                ti.atomic_add(results[None].viscous_kinetic_energy_rate, local[4])

        self.compute_flow_integrals_kernel = compute_flow_integrals_kernel

    @staticmethod
    def record_vortex_centroid_history(
        diagnostics_history: dict,
        position: np.ndarray,
        vortex_strength: np.ndarray,
    ) -> None:
        """Append the vortex-strength-magnitude-weighted particle vortex_centroid.

        Parameters
        ----------
        diagnostics_history
            Solver's ``_diagnostics_history`` dict (mutated in-place).
        position
            Particle position array of shape (N, 3).
        vortex_strength
            Particle vortex-strength array of shape (N, 3) [m^3/s].
        """
        if "vortex_centroid" not in diagnostics_history:
            return
        if position.size == 0 or vortex_strength.size == 0:
            vortex_centroid = np.array([0.0, 0.0, 0.0])
        else:
            vortex_strength_magnitude = np.linalg.norm(vortex_strength, axis=1)
            total_magnitude = vortex_strength_magnitude.sum()
            if total_magnitude > 0:
                vortex_centroid = (position * vortex_strength_magnitude[:, np.newaxis]).sum(
                    axis=0
                ) / total_magnitude
            else:
                vortex_centroid = np.array([0.0, 0.0, 0.0])
        diagnostics_history["vortex_centroid"].append(tuple(vortex_centroid.tolist()))

    def compute_flow_integrals(self, particles: "Particles", time: float) -> dict[str, object]:
        """Evaluate global unbounded-domain diagnostics for one particle state.

        Parameters
        ----------
        particles : Particles
            Active particle fields. Position is m, vortex strength ``Gamma``
            is m^3/s, core radius is m, and effective viscosity is m^2/s.
        time : float
            Physical time of this accepted or explicitly requested state in s.

        Returns
        -------
        dict[str, object]
            Detached scalar/vector diagnostics with these conditions:

            * ``total_kinetic_energy``: ``0.5 * integral(|u|^2) dV`` in m^5/s^2
              (energy per unit density);
            * ``total_helicity``: ``integral(u * omega) dV`` in m^4/s^2;
            * ``total_enstrophy``: ``integral(|omega|^2) dV`` in m^3/s^2 (the
              VPM convention has no one-half factor);
            * ``viscous_kinetic_energy_rate`` and ``kinetic_energy_rate`` in
              m^5/s^3;
            * ``vortex_strength_magnitude_sum`` and ``net_vortex_strength``
              (shape ``(3,)``) in m^3/s;
            * ``linear_impulse`` (shape ``(3,)``) in m^4/s;
            * ``angular_impulse`` (shape ``(3,)``) in m^5/s.

        Notes
        -----
        Small clouds use direct unbounded pair integrals. Large Gaussian clouds
        use the documented Fourier measurement path; its measurement tag is
        included in the result. The method updates diagnostic work fields and,
        when requested, energy history, but does not mutate particles.
        """
        N = len(particles)
        if N == 0:
            return self._get_zero_results()
        if _DIRECT_INTEGRAL_PARTICLE_LIMIT < N and self.particle_kernel == "gaussian":
            return self._compute_fourier_flow_integrals(particles, time)

        self._resize_fields(N)

        self.total_quantities_results.fill(0)

        self.compute_flow_integrals_kernel(
            particles.position,
            particles.vortex_strength,
            particles.core_radius,
            particles.particle_volume,
            particles.effective_viscosity,
            self.total_quantities_results,
            N,
        )

        r = self.total_quantities_results[None]
        total_kinetic_energy = float(r.total_kinetic_energy)
        self._update_energy_history(time, total_kinetic_energy, "unbounded_energy")

        # Compute kinetic energy dissipation rate using finite differences
        dE_dt = self._compute_energy_dissipation_rate()
        rate_source = "direct_energy_backward_difference"
        if not np.isfinite(dE_dt):
            dE_dt = float(r.viscous_kinetic_energy_rate)
            rate_source = "direct_transition_viscous_rate"

        return {
            "total_kinetic_energy": total_kinetic_energy,
            "energy_measurement": "unbounded_energy",
            "total_helicity": float(r.total_helicity),
            "total_enstrophy": float(r.total_enstrophy),
            "test_filtered_enstrophy": float(r.test_filtered_enstrophy),
            "viscous_kinetic_energy_rate": float(r.viscous_kinetic_energy_rate),
            "kinetic_energy_rate": dE_dt,
            "kinetic_energy_rate_source": rate_source,
            "vortex_strength_magnitude_sum": float(r.vortex_strength_magnitude_sum),
            "net_vortex_strength": np.array(
                [float(r.vortex_strength_x), float(r.vortex_strength_y), float(r.vortex_strength_z)]
            ),
            "linear_impulse": np.array([float(r.imp_x), float(r.imp_y), float(r.imp_z)]),
            "angular_impulse": np.array([float(r.ang_x), float(r.ang_y), float(r.ang_z)]),
        }

    def _compute_fourier_flow_integrals(
        self,
        particles: "Particles",
        time: float,
    ) -> dict:
        position = particles.position_cpu().astype(np.float64)
        vortex_strength = particles.vortex_strength_cpu().astype(np.float64)
        estimate = self._fourier_grid_bytes(position, particles)
        budget = _FOURIER_MEMORY_SHARE * _available_host_bytes()
        if estimate > budget:
            core_radius = particles.core_radius_cpu().astype(np.float64)
            return self._moment_only_integrals(
                position, vortex_strength, core_radius, estimate, budget
            )
        core_radius = particles.core_radius_cpu().astype(np.float64)
        particle_volume = particles.particle_volume_cpu().astype(np.float64)
        effective_viscosity = particles.effective_viscosity_cpu().astype(np.float64)
        spectral, continuity_preserved, transition_spectral = (
            self._fourier_integrals_on_persistent_grid(
                position,
                vortex_strength,
                core_radius,
                particle_volume,
                effective_viscosity,
            )
        )
        if spectral.viscous_kinetic_energy_rate is None:
            raise RuntimeError("Fourier flow diagnostics did not compute viscous dissipation")

        total_kinetic_energy = spectral.total_kinetic_energy
        measurement = spectral.energy_measurement
        same_measurement = not self._energy_history or self._energy_history[-1][2] == measurement
        if continuity_preserved and same_measurement:
            self._update_energy_history(time, total_kinetic_energy, measurement)
            dE_dt = self._compute_energy_dissipation_rate()
            rate_source = "fourier_energy_backward_difference"
            if measurement == "unbounded_energy":
                rate_source = "free_space_fft_energy_backward_difference"
            elif measurement == "periodic_fourier_energy":
                rate_source = "periodic_fourier_energy_backward_difference"
        else:
            # On grid growth, ``transition_spectral`` is the present cloud
            # evaluated on the old lattice. Compare it with the preceding
            # old-lattice sample, then seed history with the raw new-grid
            # energy so the following interval is continuous again.
            bridged_rate = (
                self._energy_rate_to(time, transition_spectral.total_kinetic_energy, measurement)
                if transition_spectral is not None
                else None
            )
            if bridged_rate is None or not np.isfinite(bridged_rate):
                # The first direct-to-Fourier switch has no spectral
                # predecessor. The Fourier enstrophy integral provides a
                # finite, physically defined transition estimate; its
                # The source label remains explicit in the CSV.
                dE_dt = float(spectral.viscous_kinetic_energy_rate)
                rate_source = "fourier_transition_viscous_rate"
            else:
                dE_dt = bridged_rate
                rate_source = "fourier_grid_transition_backward_difference"
            self._update_energy_history(time, total_kinetic_energy, measurement)
        if not np.isfinite(dE_dt):
            raise RuntimeError("Fourier flow diagnostics produced a non-finite kinetic-energy rate")
        total = vortex_strength.sum(axis=0, dtype=np.float64)
        impulse = 0.5 * np.cross(position, vortex_strength).sum(axis=0, dtype=np.float64)
        angular = np.cross(position, np.cross(position, vortex_strength)).sum(
            axis=0, dtype=np.float64
        ) / 3.0 - kernel_definition(self.particle_kernel).angular_core_coefficient * (
            core_radius[:, None] ** 2 * vortex_strength
        ).sum(axis=0)
        return {
            "total_kinetic_energy": total_kinetic_energy,
            "total_helicity": spectral.total_helicity,
            "total_enstrophy": spectral.total_enstrophy,
            "test_filtered_enstrophy": spectral.test_filtered_enstrophy,
            "viscous_kinetic_energy_rate": spectral.viscous_kinetic_energy_rate,
            "kinetic_energy_rate": dE_dt,
            "kinetic_energy_rate_source": rate_source,
            "energy_measurement": measurement,
            "vortex_strength_magnitude_sum": float(np.linalg.norm(vortex_strength, axis=1).sum()),
            "net_vortex_strength": total,
            "linear_impulse": impulse,
            "angular_impulse": angular,
        }

    @staticmethod
    def _fit_fourier_grid(
        position: np.ndarray,
        spacing: float,
        shape: np.ndarray | None = None,
        vortex_strength: np.ndarray | None = None,
    ) -> "CartesianGrid":
        """Return a translation-following grid centred around the particle support."""
        from ..numerics.fourier_integrals import CartesianGrid, _grid_for_particles

        required = _grid_for_particles(position, spacing)
        required_shape = np.asarray(required.shape, dtype=np.int64)
        if shape is None:
            fitted_shape = required_shape + _FOURIER_GRID_EXTRA_CELLS
        else:
            fitted_shape = np.asarray(shape, dtype=np.int64)
            if np.any(fitted_shape < required_shape):
                raise ValueError("Fourier diagnostic grid is too small for the particle support")
        if vortex_strength is None:
            centre = 0.5 * (position.min(axis=0) + position.max(axis=0))
        else:
            weights = np.linalg.norm(vortex_strength, axis=1)
            centre = (
                np.average(position, axis=0, weights=weights)
                if float(weights.sum()) > 0.0
                else position.mean(axis=0)
            )
        desired_origin = centre - 0.5 * (fitted_shape - 1) * spacing
        # Clamp the translating box only when the weighted centre would leave
        # too little room for the four-point M4 scatter stencil.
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
        return CartesianGrid(
            origin=origin.astype(np.float64),
            spacing=float(spacing),
            shape=(int(fitted_shape[0]), int(fitted_shape[1]), int(fitted_shape[2])),
        )

    def _fourier_integrals_on_persistent_grid(
        self,
        position: np.ndarray,
        vortex_strength: np.ndarray,
        core_radius: np.ndarray,
        particle_volume: np.ndarray,
        effective_viscosity: np.ndarray,
    ) -> tuple["FourierIntegrals", bool, "FourierIntegrals | None"]:
        """Use unbounded uniform-core integrals or a persistent periodic audit grid."""
        from ..numerics.fourier_integrals import _grid_for_particles, gaussian_fourier_integrals

        if np.all(core_radius == core_radius[0]) and np.all(
            effective_viscosity == effective_viscosity[0]
        ):
            # Uniform-core regeneration (DVH/GBD) accepts an unbounded linear
            # convolution. A periodic inverse Laplacian loses far-field energy
            # for open vortex columns, even after zero padding. Its box-size
            # error must not enter a physical energy history.
            spacing = float(np.median(np.cbrt(particle_volume)))
            grid = self._fit_fourier_grid(position, spacing, vortex_strength=vortex_strength)
            spectral = gaussian_fourier_integrals(
                position,
                vortex_strength,
                core_radius,
                particle_volume,
                effective_viscosity=effective_viscosity,
                grid=grid,
                free_space=True,
            )
            return spectral, True, None

        if self._fourier_grid is None:
            spacing = float(np.median(np.cbrt(particle_volume)))
            self._fourier_grid = self._fit_fourier_grid(
                position, spacing, vortex_strength=vortex_strength
            )
            spectral = gaussian_fourier_integrals(
                position,
                vortex_strength,
                core_radius,
                particle_volume,
                effective_viscosity=effective_viscosity,
                grid=self._fourier_grid,
            )
            return spectral, False, None

        old_grid = self._fourier_grid
        required = _grid_for_particles(position, old_grid.spacing)
        required_shape = np.asarray(required.shape, dtype=np.int64)
        old_shape = np.asarray(old_grid.shape, dtype=np.int64)
        fits = bool(np.all(required_shape <= old_shape))
        growing_axes = old_shape - required_shape < _FOURIER_GRID_MIN_SLACK
        needs_growth = bool(np.any(growing_axes))

        old_spectral = None
        if fits:
            # Follow rigid cloud translation continuously, keeping particles at
            # the same sub-cell phase instead of injecting grid-crossing noise.
            old_grid = self._fit_fourier_grid(
                position,
                old_grid.spacing,
                old_shape,
                vortex_strength,
            )
            self._fourier_grid = old_grid
            old_spectral = gaussian_fourier_integrals(
                position,
                vortex_strength,
                core_radius,
                particle_volume,
                effective_viscosity=effective_viscosity,
                grid=old_grid,
            )
            if not needs_growth:
                return old_spectral, True, None

        # A long wake normally grows along one axis. Expanding the other two
        # axes on every such event makes diagnostic memory grow cubically even
        # when their particle support has not changed.
        grown_shape = np.where(
            growing_axes,
            np.maximum(
                required_shape + _FOURIER_GRID_EXTRA_CELLS,
                np.ceil(old_shape * 1.25).astype(np.int64),
            ),
            old_shape,
        )
        new_grid = self._fit_fourier_grid(
            position,
            old_grid.spacing,
            grown_shape,
            vortex_strength,
        )
        new_spectral = gaussian_fourier_integrals(
            position,
            vortex_strength,
            core_radius,
            particle_volume,
            effective_viscosity=effective_viscosity,
            grid=new_grid,
        )
        self._fourier_grid = new_grid
        if old_spectral is None:
            return new_spectral, False, None

        # A resized lattice has a different quadrature error. Return the
        # simultaneous old-grid measurement as a one-interval derivative
        # bridge; the reported energy itself remains the raw new-grid value.
        return new_spectral, False, old_spectral

    # Restart state

    def write_restart(self, group) -> None:
        """Write the energy samples and the Fourier grid that later samples depend on.

        ``group`` is an empty HDF5 group. The next ``kinetic_energy_rate`` is a
        backward difference to the latest energy sample, and a variable-core
        Fourier energy is measured on the grid the earlier samples used.
        """
        import h5py

        group.create_dataset(
            "time", data=np.array([sample[0] for sample in self._energy_history], dtype=np.float64)
        )
        group.create_dataset(
            "total_kinetic_energy",
            data=np.array([sample[1] for sample in self._energy_history], dtype=np.float64),
        )
        group.create_dataset(
            "measurement",
            data=[sample[2] for sample in self._energy_history],
            dtype=h5py.string_dtype(),
        )
        if self._fourier_grid is not None:
            if self._fourier_grid.slip_slab is not None:
                raise ValueError("the persistent Fourier diagnostic grid has no slip slab")
            group.attrs["fourier_grid_origin"] = np.asarray(
                self._fourier_grid.origin, dtype=np.float64
            )
            group.attrs["fourier_grid_spacing"] = float(self._fourier_grid.spacing)
            group.attrs["fourier_grid_shape"] = np.asarray(self._fourier_grid.shape, dtype=np.int64)

    def restore_restart(self, group) -> None:
        """Restore the state written by :meth:`write_restart`."""
        from ..numerics.fourier_integrals import CartesianGrid

        times = np.asarray(group["time"][()], dtype=np.float64)
        energies = np.asarray(group["total_kinetic_energy"][()], dtype=np.float64)
        measurements = [
            value.decode("utf-8") if isinstance(value, bytes) else str(value)
            for value in group["measurement"][()]
        ]
        if not (len(times) == len(energies) == len(measurements) <= self._max_history_length):
            raise ValueError("flow-integral energy history has inconsistent lengths")
        self._energy_history = [
            (float(time), float(energy), measurement)
            for time, energy, measurement in zip(times, energies, measurements, strict=True)
        ]
        grid_attributes = {"fourier_grid_origin", "fourier_grid_spacing", "fourier_grid_shape"}
        present = grid_attributes & set(group.attrs.keys())
        if present and present != grid_attributes:
            raise ValueError("the Fourier diagnostic grid needs its origin, spacing and shape")
        self._fourier_grid = (
            CartesianGrid(
                origin=np.asarray(group.attrs["fourier_grid_origin"], dtype=np.float64),
                spacing=float(group.attrs["fourier_grid_spacing"]),
                shape=tuple(int(value) for value in group.attrs["fourier_grid_shape"]),
            )
            if present
            else None
        )

    # Energy dissipation rate

    def _update_energy_history(
        self,
        time: float,
        total_kinetic_energy: float,
        measurement: str,
    ) -> None:
        """Update the time history of kinetic energy."""
        # Replace the latest entry when callers request diagnostics multiple
        # times at the same physical time. This keeps dE/dt finite differences
        # well-posed and avoids zero-dt history pairs.
        if self._energy_history and abs(self._energy_history[-1][0] - time) <= time_tolerance(time):
            self._energy_history[-1] = (time, total_kinetic_energy, measurement)
            return

        self._energy_history.append((time, total_kinetic_energy, measurement))

        # Keep only the last N entries
        if len(self._energy_history) > self._max_history_length:
            self._energy_history.pop(0)

    def _compute_energy_dissipation_rate(self) -> float:
        """Return the energy change over the latest diagnostic interval.

        An endpoint derivative extrapolated from a higher-order polynomial can
        have the wrong sign even when every sampled energy decreases.  The
        backward secant is conservative, handles non-uniform output intervals,
        and makes the reported rate exactly consistent with the latest pair of
        diagnostic states. Unbounded and periodic energy histories carry
        different measurement tags; no secant crosses those definitions.
        """
        if len(self._energy_history) < 2:
            return 0.0

        previous_time, previous_energy, previous_measurement = self._energy_history[-2]
        current_time, current_energy, current_measurement = self._energy_history[-1]
        if previous_measurement != current_measurement or current_measurement not in {
            "unbounded_energy",
            "periodic_fourier_energy",
        }:
            return float("nan")
        interval = current_time - previous_time
        if interval <= 0.0:
            return 0.0
        return float((current_energy - previous_energy) / interval)

    def _energy_rate_to(
        self, time: float, energy: float, measurement: str = "unbounded_energy"
    ) -> float | None:
        """Compare ``energy`` with the latest compatible accepted sample."""
        if not self._energy_history:
            return None
        previous_time, previous_energy, previous_measurement = self._energy_history[-1]
        interval = time - previous_time
        if previous_measurement != measurement or interval <= 0.0:
            return None
        return float((energy - previous_energy) / interval)

    def _fourier_grid_bytes(self, position: np.ndarray, particles: "Particles") -> float:
        """Host bytes the zero-padded Fourier grid of the flow integrals would take."""
        from ..numerics.fourier_integrals import _grid_for_particles

        spacing = float(np.median(np.cbrt(particles.particle_volume_cpu())))
        shape = np.asarray(_grid_for_particles(position, spacing).shape, dtype=np.float64)
        return float(np.prod(2.0 * shape)) * _FOURIER_BYTES_PER_NODE

    def _moment_only_integrals(
        self,
        position: np.ndarray,
        vortex_strength: np.ndarray,
        core_radius: np.ndarray,
        estimate: float,
        budget: float,
    ) -> dict:
        """Return the strength and impulse moments alone, for a Fourier grid too large for memory.

        Energy, helicity and enstrophy are written as NaN; the run goes on.
        """
        import logging

        logging.getLogger("openonda.vpm").warning(
            "Flow integrals: the Fourier grid would need %.1f GiB of host memory, more than "
            "the %.1f GiB allowed; energy, helicity and enstrophy are not evaluated",
            estimate / 1024**3,
            budget / 1024**3,
        )
        result = self._get_zero_results()
        nan = float("nan")
        result.update(
            total_kinetic_energy=nan,
            energy_measurement="not_evaluated_grid_too_large",
            total_helicity=nan,
            total_enstrophy=nan,
            test_filtered_enstrophy=nan,
            viscous_kinetic_energy_rate=nan,
            kinetic_energy_rate=nan,
            kinetic_energy_rate_source="not_evaluated_grid_too_large",
            vortex_strength_magnitude_sum=float(np.linalg.norm(vortex_strength, axis=1).sum()),
            net_vortex_strength=vortex_strength.sum(axis=0),
            linear_impulse=0.5 * np.cross(position, vortex_strength).sum(axis=0),
            angular_impulse=np.cross(position, np.cross(position, vortex_strength)).sum(axis=0)
            / 3.0
            - kernel_definition(self.particle_kernel).angular_core_coefficient
            * (core_radius[:, None] ** 2 * vortex_strength).sum(axis=0),
        )
        return result

    def _get_zero_results(self) -> dict:
        """Return dictionary of zero values for empty particle system."""
        return {
            "total_kinetic_energy": 0.0,
            "energy_measurement": "empty_particle_field",
            "total_helicity": 0.0,
            "total_enstrophy": 0.0,
            "test_filtered_enstrophy": 0.0,
            "viscous_kinetic_energy_rate": 0.0,
            "kinetic_energy_rate": 0.0,
            "kinetic_energy_rate_source": "empty_particle_field",
            "vortex_strength_magnitude_sum": 0.0,
            "net_vortex_strength": np.array([0.0, 0.0, 0.0]),
            "linear_impulse": np.array([0.0, 0.0, 0.0]),
            "angular_impulse": np.array([0.0, 0.0, 0.0]),
        }


__all__ = ["ParticleFieldEvaluation"]
