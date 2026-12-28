"""Settings of a VPM case: numerics, run plan and the case itself."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from ..kernels.registry import kernel_definition, kernel_names
from ..numerics.rk_tableaux import SSPRK3, RKTableau
from ..physics.induction.base import InductionMethod
from ..physics.induction.direct import DirectInduction
from ..vlm.config import VLMConfig
from .constants import MAX_N_PARTICLES
from .logging_config import LoggingConfig
from .output import Backup, Output, Samplers
from .stabilization import StabilizationConfig
from .state_limits import ParticleStateLimits
from .turbulence import TurbulenceConfig
from .viscous import ViscousConfig

if TYPE_CHECKING:
    from ..initialization import InitialCondition

_COMPUTE_DEVICES = {"auto", "cpu", "vulkan", "cuda", "metal"}


@dataclass(frozen=True, slots=True)
class Numerics:
    """Numerical and physical settings of a VPM case.

    Attributes
    ----------
    time_step_size : float
        Time step in s.
    integrator : RKTableau
        Runge-Kutta scheme of the positions and the strengths.
    induction : InductionMethod
        Method that evaluates the velocity and the stretching.
    viscous : ViscousConfig
        Viscosity and diffusion scheme.
    turbulence : TurbulenceConfig
        Subgrid model.
    stabilization : StabilizationConfig
        Mechanisms that act on the particles between time steps.
    vlm : VLMConfig or None
        Vortex lattice of a lifting surface.
    particle_kernel : str
        Vorticity distribution of a particle.
    max_n_particles : int
        Particle capacity, for which the device memory is allocated.
    compute_device : str
        ``auto``, ``cpu``, ``vulkan``, ``cuda`` or ``metal``.
    precision : str
        Precision ``f32`` or ``f64`` of the particle fields.
    random_seed : int
        Seed of the random walk and of random initial conditions.
    state_limits : ParticleStateLimits
        Limits on the state after every time step.
    freestream_velocity : tuple[float, float, float]
        Uniform background velocity in m/s.
    domain_bounds : tuple[float, ...] or None
        Bounds ``(xmin, xmax, ymin, ymax, zmin, zmax)`` in m of the diffusion lattice.
    """

    time_step_size: float
    integrator: RKTableau = field(default_factory=SSPRK3)
    induction: InductionMethod = field(default_factory=DirectInduction)
    viscous: ViscousConfig = field(default_factory=ViscousConfig.cs)
    turbulence: TurbulenceConfig = field(default_factory=TurbulenceConfig.dns)
    stabilization: StabilizationConfig = field(default_factory=StabilizationConfig)
    vlm: VLMConfig | None = None
    particle_kernel: Literal["gaussian", "high_order_gaussian", "super_gaussian", "winckelmans"] = (
        "gaussian"
    )
    max_n_particles: int = MAX_N_PARTICLES
    compute_device: Literal["auto", "cpu", "vulkan", "cuda", "metal"] = "auto"
    precision: Literal["f32", "f64"] = "f32"
    random_seed: int = 42
    state_limits: ParticleStateLimits = field(default_factory=ParticleStateLimits)
    freestream_velocity: Sequence[float] = (0.0, 0.0, 0.0)
    domain_bounds: Sequence[float] | None = None

    def __post_init__(self) -> None:
        self._check_types()
        object.__setattr__(self, "stabilization", self.stabilization.resolved())
        if len(self.freestream_velocity) != 3:
            raise ValueError("freestream_velocity must contain three components")
        velocity = tuple(float(value) for value in self.freestream_velocity)
        object.__setattr__(self, "freestream_velocity", velocity)
        if self.domain_bounds is not None:
            if len(self.domain_bounds) != 6:
                raise ValueError("domain_bounds must contain (xmin, xmax, ymin, ymax, zmin, zmax)")
            bounds = tuple(float(value) for value in self.domain_bounds)
            object.__setattr__(self, "domain_bounds", bounds)
        self._check_kernel()
        self._check_device_and_precision()
        if self.turbulence.model == "spectral_cusp" and self.viscous.scheme != "gbd":
            raise ValueError(
                "TurbulenceConfig.spectral_cusp() acts on the lattice of the grid-based diffusion; "
                f"use ViscousConfig.gbd(), not scheme={self.viscous.scheme!r}."
            )
        if self.induction.method == "slip_slab":
            self._check_slip_slab()

    def _check_types(self) -> None:
        """Check the types of the parts, the time step and the capacity."""
        for name, kind in (
            ("integrator", RKTableau),
            ("viscous", ViscousConfig),
            ("turbulence", TurbulenceConfig),
            ("stabilization", StabilizationConfig),
        ):
            if not isinstance(getattr(self, name), kind):
                raise TypeError(f"{name} must be a {kind.__name__}")
        for method in ("evaluate_stage", "build", "configuration"):
            if not callable(getattr(self.induction, method, None)):
                raise TypeError(f"induction must implement {method}()")
        if isinstance(self.time_step_size, bool) or not isinstance(self.time_step_size, Real):
            raise TypeError("time_step_size must be a real number")
        if not math.isfinite(self.time_step_size) or self.time_step_size <= 0.0:
            raise ValueError(f"time_step_size must be positive (got {self.time_step_size})")
        if self.max_n_particles < 1:
            raise ValueError(f"max_n_particles must be at least one (got {self.max_n_particles})")

    def _check_kernel(self) -> None:
        """Check that the methods in use hold for the particle kernel."""
        kernel = self.particle_kernel
        if kernel not in kernel_names():
            raise ValueError(
                f"particle_kernel must be one of {sorted(kernel_names())} (got {kernel!r})"
            )
        if kernel != "gaussian" and (
            self.stabilization.regularization_interval_steps > 0
            or self.stabilization.divergence_relaxation.enabled
        ):
            raise ValueError(
                "Conservative regularization and divergence relaxation require "
                "particle_kernel='gaussian'; their reconstruction and invariants "
                f"do not hold for {kernel!r}."
            )
        supported = self.induction.supported_kernels
        if supported is not None and kernel not in supported:
            raise ValueError(
                f"{type(self.induction).__name__} does not support particle_kernel={kernel}; "
                f"supported kernels: {sorted(supported)}"
            )
        if self.viscous.scheme == "cs" and not kernel_definition(kernel).supports_core_spreading:
            spreading = sorted(
                name for name in kernel_names() if kernel_definition(name).supports_core_spreading
            )
            raise ValueError(
                "Core Spreading requires a kernel with a positive normalized second moment; "
                f"{kernel} cancels that moment, so use {'/'.join(spreading)} or DVH/GBD."
            )

    def _check_device_and_precision(self) -> None:
        """Check that the methods in use run on the device and in the precision."""
        device, method = self.compute_device, type(self.induction).__name__
        if device not in _COMPUTE_DEVICES:
            raise ValueError(
                f"compute_device must be one of {sorted(_COMPUTE_DEVICES)} (got {device!r})"
            )
        if self.precision not in {"f32", "f64"}:
            raise ValueError(f"precision must be 'f32' or 'f64' (got {self.precision!r})")
        if device not in self.induction.supported_devices:
            raise ValueError(
                f"{method} does not support compute_device={device}; "
                f"supported devices: {sorted(self.induction.supported_devices)}"
            )
        if self.precision == "f64" and not self.induction.supports_f64:
            raise ValueError(f"{method} does not support precision='f64'")
        if self.precision == "f64" and self.viscous.scheme in {"dvh", "gbd"}:
            raise ValueError(
                f"viscous scheme {self.viscous.scheme} uses an f32 diffusion grid; "
                "select precision='f32', or the scheme cs or rwm"
            )

    def _check_slip_slab(self) -> None:
        """Check that the diffusion, the lattices and the domain fit the slip planes."""
        z_min, z_max = float(self.induction.z_min), float(self.induction.z_max)
        viscous, stabilization = self.viscous, self.stabilization
        if (
            viscous.scheme == "dvh"
            and viscous.dvh_domain_padding < viscous.dvh_support_radius_ratio
        ):
            raise ValueError(
                "DVH between slip planes needs the whole support of the heat kernel beyond them: "
                "set dvh_domain_padding >= dvh_support_radius_ratio "
                f"({viscous.dvh_support_radius_ratio})"
            )
        if viscous.scheme == "gbd" and viscous.gbd_remeshing_kernel != "m4_prime":
            raise ValueError(
                "GBD between slip planes requires gbd_remeshing_kernel='m4_prime' "
                f"(got {viscous.gbd_remeshing_kernel!r})"
            )
        # The reflection maps nodes onto nodes when the planes lie on nodes or half way between
        relaxation = stabilization.divergence_relaxation
        lattices = {}
        if viscous.scheme == "gbd":
            lattices["GBD"] = viscous.gbd_grid_spacing
        if viscous.scheme == "dvh":
            lattices["DVH"] = viscous.dvh_grid_spacing
        if stabilization.regularization_interval_steps > 0:
            lattices["regularization"] = stabilization.regularization_grid_spacing
        if relaxation.enabled:
            lattices["divergence-relaxation"] = relaxation.grid_spacing
        for name, spacing in lattices.items():
            layers = 2.0 * (z_max - z_min) / spacing
            if abs(layers - round(layers)) > 1.0e-6 * max(1.0, layers):
                raise ValueError(
                    f"Slip-slab width {z_max - z_min:.6g} m must be a multiple of half "
                    f"the {name} grid spacing {spacing:.6g} m"
                )
        self._check_slab_bounds(z_min, z_max)

    def _check_slab_bounds(self, z_min: float, z_max: float) -> None:
        """Check the z faces of the domain, of the kept box and of the fringe."""
        tolerance = 1.0e-9 * max(1.0, abs(z_min), abs(z_max))
        domain = self.domain_bounds
        if domain is not None and (
            abs(domain[4] - z_min) > tolerance or abs(domain[5] - z_max) > tolerance
        ):
            raise ValueError(
                f"domain_bounds z {domain[4:6]} must equal the slip planes {(z_min, z_max)}"
            )
        kept = self.stabilization.remove_particles_by_bounds
        if kept is not None and (kept[4] > z_min + tolerance or kept[5] < z_max - tolerance):
            raise ValueError(
                f"remove_particles_by_bounds z ({kept[4]:.6g}, {kept[5]:.6g}) would remove "
                f"particles between the slip planes {(z_min, z_max)}"
            )
        fringe = self.stabilization.outflow_fringe_depth
        if fringe is not None and (fringe[4] > 0.0 or fringe[5] > 0.0):
            raise ValueError("outflow_fringe_depth must be zero on the slip-plane z faces")


@dataclass(frozen=True, slots=True)
class RunPlan:
    """End of the run, output at its ends and reaction to a state limit.

    Attributes
    ----------
    end_time : float
        End time in s, a whole number of time steps.
    initial_output, final_output : bool
        Write the initial and the final frame, with the samplers of ``initial=True`` and
        ``FinalOnly``.
    state_limit_action : {'raise', 'stop'}
        Reaction to a state beyond a limit. ``raise`` passes the error on. ``stop`` writes the
        final output and a backup and returns with the status ``resolution_lost``; a state with
        values that are not finite returns with ``unstable`` and writes neither.
    runtime_compute_device : {'auto', 'cpu', 'vulkan', 'cuda', 'metal'} or None
        Device of this process in place of ``Numerics.compute_device``. It does not enter the
        settings that tie a backup to its case.
    """

    end_time: float
    initial_output: bool = True
    final_output: bool = True
    state_limit_action: Literal["raise", "stop"] = "raise"
    runtime_compute_device: Literal["auto", "cpu", "vulkan", "cuda", "metal"] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.end_time, bool) or not isinstance(self.end_time, Real):
            raise TypeError("RunPlan.end_time must be a real number")
        if not math.isfinite(self.end_time) or self.end_time < 0.0:
            raise ValueError("RunPlan.end_time must be finite and non-negative")
        object.__setattr__(self, "end_time", float(self.end_time))
        for name in ("initial_output", "final_output"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"RunPlan.{name} must be a bool")
        if self.state_limit_action not in {"raise", "stop"}:
            raise ValueError("RunPlan.state_limit_action must be 'raise' or 'stop'")
        if self.runtime_compute_device is not None and (
            self.runtime_compute_device not in _COMPUTE_DEVICES
        ):
            raise ValueError(
                f"RunPlan.runtime_compute_device must be one of {sorted(_COMPUTE_DEVICES)} or None"
            )

    def n_steps(self, time_step_size: float) -> int:
        """Return the number of steps of size ``time_step_size`` (s) to ``end_time``.

        Raises
        ------
        ValueError
            If ``end_time`` is not a whole number of steps within round-off.
        """
        n_steps = round(self.end_time / time_step_size)
        if not math.isclose(n_steps * time_step_size, self.end_time, rel_tol=1.0e-9, abs_tol=0.0):
            raise ValueError(
                f"RunPlan.end_time {self.end_time!r} s is not a whole number of time steps "
                f"of {time_step_size!r} s"
            )
        return n_steps


@dataclass(frozen=True, slots=True, kw_only=True)
class VPMCase:
    """Complete description of a VPM run.

    Attributes
    ----------
    name : str
        Non-empty case name, recorded in ``solution/vpm_metadata.json``.
    directory : str or pathlib.Path, default='.'
        Case root; results go to ``solution/`` and ``samples/`` below it.
    variant : str or None, default=None
        Optional sub-directory of ``solution/`` and ``samples/`` for one
        variant of the case.
    numerics : Numerics
        Physical and numerical settings.
    initial_conditions : tuple[InitialCondition, ...]
        Particle builders, evaluated once when the run starts.
    run : RunPlan
        End time and run-control switches; the default has no steps.
    output : Output
        Particle visualization frames.
    samplers : Samplers
        Scientific samplers.
    backup : Backup
        Restart backups.
    logging : LoggingConfig
        Log verbosity and cadence.
    """

    name: str
    directory: str | Path = "."
    variant: str | None = None
    numerics: Numerics
    initial_conditions: tuple[InitialCondition, ...] = ()
    run: RunPlan = field(default_factory=lambda: RunPlan(end_time=0.0))
    output: Output = field(default_factory=Output)
    samplers: Samplers = field(default_factory=Samplers)
    backup: Backup = field(default_factory=Backup)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("VPMCase.name must be a non-empty string")
        directory = Path(self.directory)
        if not str(directory).strip():
            raise ValueError("VPMCase.directory must be a non-empty path")
        object.__setattr__(self, "directory", directory)
        if self.variant is not None:
            variant = Path(self.variant)
            if (
                not isinstance(self.variant, str)
                or not self.variant.strip()
                or variant.is_absolute()
                or any(part in {"", ".", ".."} for part in variant.parts)
            ):
                raise ValueError("VPMCase.variant must be None or a relative sub-directory name")
        for name, kind in (
            ("numerics", Numerics),
            ("run", RunPlan),
            ("output", Output),
            ("samplers", Samplers),
            ("backup", Backup),
            ("logging", LoggingConfig),
        ):
            if not isinstance(getattr(self, name), kind):
                raise TypeError(f"VPMCase.{name} must be a {kind.__name__} instance")
        object.__setattr__(self, "initial_conditions", tuple(self.initial_conditions))

    @property
    def n_steps(self) -> int:
        """Number of accepted steps from time zero to ``RunPlan.end_time``."""
        return self.run.n_steps(self.numerics.time_step_size)
